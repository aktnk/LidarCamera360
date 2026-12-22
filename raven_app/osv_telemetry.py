"""Camera rotation rate from DJI Osmo 360 recordings (.OSV and its .LRF proxy).

The Osmo 360 writes no raw gyro. Its ``CAM meta`` data track (sample entry
``djmd``) holds one protobuf message per video frame (``dvtm_oq101.proto``)
with the frame's microsecond timestamp and the camera's fused attitude at
1 kHz: about ``1000 / fps`` quaternions per frame. The rotation between
consecutive quaternions gives the angular rate, and its norm is what the gyro
cross-correlation in ``raven_app.time_sync`` compares, so the IMU axes and
units never matter.

Field paths, from the sample root (written independently from the public
format notes, not from any implementation):

* ``1.1.1`` proto name, ``1.1.10`` product, ``1.11.1`` sensor fps (f32)
* ``3.1.2`` frame timestamp (varint, microseconds)
* ``3.3.2`` attitude; on the Osmo 360 wrapped once more in field 1.
  Quaternions are the repeated field 3 (``w, x, y, z`` as f32 fields 1-4);
  field 4 (f32) is the index of the frame instant inside the batch.

Sources: Spirula Studio ``docs/notes/imu-gps-for-sfm.md`` section 2.3
(https://github.com/harry7557558/spirula-studio), which cross-checks the
layout against telemetry-parser (https://github.com/AdrianEddy/telemetry-parser).
Checked on Osmo 360 firmware 10.00.25.29 against a Raven IMU: correlation
0.99 on two recordings, with the same offset from the .OSV and the .LRF.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

TELEMETRY_SUFFIXES = ('.osv', '.lrf')
META_HANDLER = 'CAM meta'

Field = Tuple[int, int, object]


def is_osv_telemetry_file(path) -> bool:
    return Path(path).suffix.lower() in TELEMETRY_SUFFIXES


# --------------------------------------------------------------------------
# Minimal protobuf reader (wire format only; no schema needed)
# --------------------------------------------------------------------------

def _varint(buf: bytes, i: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        if i >= len(buf) or shift > 63:
            raise ValueError('truncated varint')
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def pb_fields(buf) -> Optional[List[Field]]:
    """Top-level fields of one message as ``(number, wire, value)``; None if not a message."""
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        return None
    buf = bytes(buf)
    out: List[Field] = []
    i, n = 0, len(buf)
    try:
        while i < n:
            key, i = _varint(buf, i)
            number, wire = key >> 3, key & 7
            if number == 0:
                return None
            if wire == 0:
                value, i = _varint(buf, i)
            elif wire == 1:
                value, i = buf[i:i + 8], i + 8
            elif wire == 2:
                length, i = _varint(buf, i)
                value, i = buf[i:i + length], i + length
            elif wire == 5:
                value, i = buf[i:i + 4], i + 4
            else:
                return None
            if i > n:
                return None
            out.append((number, wire, value))
    except ValueError:
        return None
    return out


def _get(fields: Optional[List[Field]], number: int, wire: Optional[int] = None):
    for num, w, value in fields or ():
        if num == number and (wire is None or w == wire):
            return value
    return None


def _sub(fields: Optional[List[Field]], number: int) -> Optional[List[Field]]:
    return pb_fields(_get(fields, number, 2))


def _f32(value) -> Optional[float]:
    if isinstance(value, (bytes, bytearray)) and len(value) == 4:
        return struct.unpack('<f', value)[0]
    return None


# --------------------------------------------------------------------------
# djmd samples -> attitude samples
# --------------------------------------------------------------------------

def parse_djmd_samples(samples: Iterable[bytes]) -> Tuple[np.ndarray, np.ndarray]:
    """Attitude samples from per-frame djmd messages.

    Returns ``(t, q)``: times in seconds from the first frame's timestamp and
    quaternions as ``(x, y, z, w)`` rows, sorted by time.
    """
    times: List[float] = []
    quats: List[Tuple[float, float, float, float]] = []
    t0 = None
    fps = None
    for sample in samples:
        top = pb_fields(sample)
        if not top:
            continue
        if fps is None:
            fps = _f32(_get(_sub(_sub(top, 1), 11), 1, 5))
        frame = _sub(top, 3)
        stamp = _get(_sub(frame, 1), 2, 0)
        if stamp is None:
            continue
        attitude = _sub(_sub(frame, 3), 2)
        if attitude and attitude[0][0] == 1 and attitude[0][1] == 2:
            attitude = pb_fields(attitude[0][2])        # Osmo 360: current-frame wrapper
        batch = []
        for number, wire, value in attitude or ():
            if number == 3 and wire == 2:
                q = pb_fields(value)
                wxyz = [_f32(_get(q, k, 5)) for k in (1, 2, 3, 4)]
                if all(v is not None and np.isfinite(v) for v in wxyz):
                    batch.append(wxyz)
        if not batch:
            continue
        if t0 is None:
            t0 = stamp
        t_frame = (stamp - t0) * 1e-6
        offset = _f32(_get(attitude, 4, 5)) or 0.0
        frame_dt = 1.0 / fps if fps and fps > 0 else 0.0
        for i, (w, x, y, z) in enumerate(batch):
            times.append(t_frame + frame_dt * (i - offset) / len(batch))
            quats.append((x, y, z, w))
    if len(times) < 2:
        raise ValueError('no attitude samples in the djmd track')
    t = np.asarray(times, dtype=np.float64)
    q = np.asarray(quats, dtype=np.float64)
    order = np.argsort(t, kind='stable')
    return t[order], q[order]


def angular_rate_norm(t: np.ndarray, q: np.ndarray, bin_s: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Mean ``|omega|`` (rad/s) per ``bin_s`` from consecutive attitude quaternions.

    Averaging into bins keeps the 1 kHz derivative noise from aliasing when
    the sync resamples to 100 Hz.  Returned times are strictly increasing.
    """
    from scipy.spatial.transform import Rotation

    keep = np.r_[True, np.diff(t) > 1e-6]
    t, q = t[keep], q[keep]
    norms = np.linalg.norm(q, axis=1)
    valid = norms > 0.5
    t, q = t[valid], q[valid] / norms[valid, None]
    if t.size < 2:
        raise ValueError('not enough attitude samples for an angular rate')
    rot = Rotation.from_quat(q)
    rate = (rot[:-1].inv() * rot[1:]).magnitude() / np.diff(t)
    mid = 0.5 * (t[:-1] + t[1:])
    edges = np.arange(mid[0], mid[-1] + bin_s, bin_s)
    idx = np.clip(np.searchsorted(edges, mid, side='right') - 1, 0, len(edges) - 1)
    sums = np.bincount(idx, rate, minlength=len(edges))
    counts = np.bincount(idx, minlength=len(edges))
    filled = counts > 0
    return edges[filled] + bin_s / 2.0, sums[filled] / counts[filled]


# --------------------------------------------------------------------------
# File access
# --------------------------------------------------------------------------

def _djmd_streams(container):
    data = [s for s in container.streams if s.type == 'data']
    named = [s for s in data if s.metadata.get('handler_name') == META_HANDLER]
    return named or data


def read_osv_attitude(path) -> Tuple[np.ndarray, np.ndarray]:
    """``(t, q)`` attitude samples from an Osmo 360 ``.OSV`` or ``.LRF``.

    The file holds two djmd tracks; only the first carries sensor fields, so
    each candidate track is tried in order.
    """
    import av

    path = Path(path)
    with av.open(str(path)) as container:
        candidates = [s.index for s in _djmd_streams(container)]
    if not candidates:
        raise ValueError(f'{path.name} has no DJI metadata track')
    last_error = None
    for index in candidates:
        with av.open(str(path)) as container:
            stream = container.streams[index]
            samples = (bytes(packet) for packet in container.demux(stream) if packet.size)
            try:
                return parse_djmd_samples(samples)
            except ValueError as exc:
                last_error = exc
    raise ValueError(f'{path.name}: {last_error}')


def extract_osv_gyro(path, bin_s: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Camera rotation-rate norm for gyro sync, like ``workflow.extract_insv_gyro``.

    Times are seconds from the first video frame.
    """
    t, q = read_osv_attitude(path)
    return angular_rate_norm(t, q, bin_s=bin_s)
