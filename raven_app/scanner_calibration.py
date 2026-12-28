"""Constant angle and range errors of a spinning LiDAR, and the file that stores them.

A beam reported 0.3 degrees too low puts a pole 20 m away 10 cm off, in a direction that turns with a tilted
handheld scanner. The errors are properties of one scanner, so a file estimated once can serve its other recordings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT, FORMAT_VERSION = 'lidarcamera360.scanner_calibration', 1
#: Elevation: constant, linear, quadratic, sine and cosine of the azimuth. Azimuth: linear in the elevation, sine and
#: cosine of the azimuth (a constant one is the same as turning the scanner). Radians, with elevation in units of
#: 30 degrees. Last: range in metres.
NAMES = ('elevation', 'elevation_linear', 'elevation_quadratic', 'elevation_sin', 'elevation_cos',
         'azimuth_linear', 'azimuth_sin', 'azimuth_cos', 'range_m')
PRIOR_SIGMA = np.r_[np.full(8, np.radians(.5)), .03]
#: Returns closer than this are the scanner's housing and its operator's hand; their direction is not corrected.
MIN_RANGE_M = .3


def error_jacobian(points):
    """Displacement of every point per unit of every error, shape (points, 3, errors)."""
    distance = np.linalg.norm(points, axis=1)
    flat = np.maximum(np.hypot(points[:, 0], points[:, 1]), 1e-6)
    elevation, azimuth = np.arctan2(points[:, 2], flat), np.arctan2(points[:, 1], points[:, 0])
    outward = points/np.maximum(distance, 1e-9)[:, None]
    sideways = np.column_stack([-np.sin(azimuth), np.cos(azimuth), np.zeros(len(points))])
    upward = np.cross(outward, sideways)
    u, sin, cos = elevation/np.radians(30), np.sin(azimuth), np.cos(azimuth)
    jacobian = np.empty((len(points), 3, len(NAMES)))
    for q, value in enumerate((np.ones_like(u), u, u*u, sin, cos)):
        jacobian[:, :, q] = upward*(distance*value)[:, None]
    for q, value in enumerate((u, sin, cos)):
        jacobian[:, :, 5+q] = sideways*(flat*value)[:, None]
    jacobian[:, :, 8] = outward
    return jacobian


def apply_errors(points, errors):
    """Points in scanner coordinates with the errors taken out."""
    return points+np.einsum('nij,j->ni', error_jacobian(points), errors)


def correct_payload(data: bytes, errors) -> bytes:
    """An engine cloud record (float32 x, y, z, intensity, time) with corrected coordinates."""
    record = np.frombuffer(data, '<f4').reshape(-1, 5).copy()
    points = record[:, :3].astype(float)
    ok = np.isfinite(points).all(axis=1)
    ok[ok] = np.linalg.norm(points[ok], axis=1) > MIN_RANGE_M
    record[ok, :3] = apply_errors(points[ok], errors)
    return record.tobytes()


def save(path, errors, **details):
    path = Path(path)
    data = {'format': FORMAT, 'version': FORMAT_VERSION,
            'errors': dict(zip(NAMES, map(float, errors))), **details}
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def load(path) -> np.ndarray:
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['format'] != FORMAT or data['version'] != FORMAT_VERSION:
            raise ValueError('unknown format')
        errors = np.array([float(data['errors'][name]) for name in NAMES])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{path} is not a scanner calibration file ({exc})') from exc
    if not np.isfinite(errors).all() or np.any(np.abs(errors) >= 4*PRIOR_SIGMA):
        raise ValueError(f'{path} holds errors too large for a working scanner')
    return errors


def digest(errors) -> str:
    return hashlib.sha256(np.round(np.asarray(errors, float), 9).tobytes()).hexdigest()[:20]
