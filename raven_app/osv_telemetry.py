"""Camera rotation rate from DJI Osmo 360 recordings (.OSV and its .LRF proxy).

The Osmo 360 writes no raw gyro. Its ``CAM meta`` data track (sample entry
``djmd``) holds one protobuf record per video frame (``dvtm_oq101.proto``)
with the frame's timestamp on the camera clock and a block of the camera's
fused attitude sampled at about 1 kHz. The rotation between consecutive
quaternions gives the angular rate, and its norm is what the gyro
cross-correlation in ``raven_app.time_sync`` compares, so the IMU axes and
units never matter.

Field paths, from the record root (written from the public format notes
below, not from any implementation):

* ``1.10.1`` nominal IMU rate in Hz (1000)
* ``3.1.2`` frame timestamp, microseconds on the camera clock
* ``3.3.2.1`` the frame's attitude block: ``1`` time of its first sample
  (microseconds, camera clock), ``2`` block sequence number, ``3`` repeated
  quaternions (``w, x, y, z`` as f32 fields 1-4). ``3.3.2.2`` is a start-up
  leftover in the first record and is ignored.

Timing rules from the same notes:

* Samples are timed from their block's start plus the local IMU period; the
  IMU rate wanders by about 100 ppm, so it is measured from the block starts.
* The frame clock runs about 29 ppm off the container's nominal frame
  period, and extracted frames are timed from the container timestamps, so
  camera-clock times are mapped onto the container timeline through each
  record's own timestamp.
* The .LRF keeps every other block of the .OSV; timing from the block starts
  handles the gaps.
* A trailing top-level ``camd`` box holds the same ``djmd`` tracks as a small
  standalone MP4, so the telemetry is read without demuxing the video.

Sources: OSVplat ``docs/osmo360-telemetry.md`` (MIT, Copyright (c) 2026
Piotr Godlewski, https://github.com/pgodlews/OSVplat) and Spirula Studio
``docs/notes/imu-gps-for-sfm.md`` section 2.3
(https://github.com/harry7557558/spirula-studio); both follow the field names
of telemetry-parser (https://github.com/AdrianEddy/telemetry-parser).
Checked on Osmo 360 firmware 10.00.25.29 against a Raven IMU (correlation 0.99
on two recordings, same offset from the .OSV and the .LRF) and against the
recording's own video (optical flow peaks at zero lag).
"""
from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

TELEMETRY_SUFFIXES = ('.osv', '.lrf')
META_HANDLER = 'CAM meta'
DEFAULT_IMU_HZ = 1000.0
MAX_CAMD_BYTES = 512 * 1024 * 1024

Field = Tuple[int, int, object]
Packet = Tuple[Optional[float], bytes]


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
# djmd records -> attitude samples
# --------------------------------------------------------------------------

def _quaternions(block) -> List[Tuple[float, float, float, float]]:
    out = []
    for number, wire, value in block or ():
        if number == 3 and wire == 2:
            q = pb_fields(value)
            wxyz = [_f32(_get(q, k, 5)) for k in (1, 2, 3, 4)]
            if all(v is not None and np.isfinite(v) for v in wxyz):
                out.append(tuple(wxyz))
    return out


def _block_periods(starts: np.ndarray, nominal_us: float, half_window: int = 12) -> np.ndarray:
    """IMU period at each block (µs), from the whole periods between block starts."""
    if starts.size < 2:
        return np.full(starts.size, nominal_us)
    steps = np.diff(starts)
    whole = np.maximum(1.0, np.rint(steps / nominal_us))
    per = steps / whole
    per = np.where(np.abs(per / nominal_us - 1.0) < 0.05, per, nominal_us)
    smooth = np.array([np.median(per[max(0, k - half_window):k + half_window + 1])
                       for k in range(per.size)])
    return np.r_[smooth, smooth[-1]]


def parse_djmd_samples(packets: Iterable) -> Tuple[np.ndarray, np.ndarray]:
    """Attitude samples from the per-frame djmd records of one track.

    ``packets`` yields ``(pts_seconds, record_bytes)`` (``pts`` may be None)
    or bare record bytes. Returns ``(t, q)``: times in seconds on the
    container timeline, counted from the first record, and quaternions as
    ``(x, y, z, w)`` rows, sorted by time.
    """
    nominal_us = 1e6 / DEFAULT_IMU_HZ
    frame_stamps: List[float] = []
    frame_pts: List[float] = []
    blocks = {}
    for packet in packets:
        pts, record = packet if isinstance(packet, tuple) else (None, packet)
        top = pb_fields(record)
        if not top:
            continue
        rate = _get(_sub(top, 1), 10)
        if isinstance(rate, int) and 100 <= rate <= 10000:
            nominal_us = 1e6 / rate
        frame = _sub(top, 3)
        stamp = _get(_sub(frame, 1), 2, 0)
        if stamp is None:
            continue
        root = _sub(_sub(frame, 3), 2)
        block = _sub(root, 1)
        quats = _quaternions(block)
        if not quats:                       # no wrapper: quaternions directly under 3.3.2
            block, quats = root, _quaternions(root)
        if not quats:
            continue
        start = _get(block, 1, 0)
        seq = _get(block, 2, 0)
        key = seq if seq is not None else len(blocks)
        if start is None:
            start = stamp
        else:                               # a 32-bit counter, which wraps 71.6 minutes after the camera was switched on
            start += round((stamp - start) / 2**32) * 2**32
        blocks.setdefault(key, (float(start), quats))
        frame_stamps.append(float(stamp))
        if pts is not None:
            frame_pts.append(float(pts))
    if not blocks:
        raise ValueError('no attitude samples in the djmd track')

    ordered = sorted(blocks.values(), key=lambda b: b[0])
    starts = np.array([b[0] for b in ordered])
    periods = _block_periods(starts, nominal_us)
    t_cam = np.concatenate([s + p * np.arange(len(b[1])) for s, p, b in zip(starts, periods, ordered)])
    quats = np.array([(x, y, z, w) for b in ordered for (w, x, y, z) in b[1]], dtype=np.float64)
    if t_cam.size < 2:
        raise ValueError('not enough attitude samples in the djmd track')

    stamps = np.asarray(frame_stamps)
    if len(frame_pts) == len(frame_stamps) and len(frame_pts) >= 2 and np.ptp(stamps) > 0:
        pts = np.asarray(frame_pts)
        scale, offset = np.polyfit(stamps - stamps[0], pts - pts[0], 1)
    else:
        scale, offset = 1e-6, 0.0
    t = offset + scale * (t_cam - stamps[0])
    order = np.argsort(t, kind='stable')
    return t[order], quats[order]


def angular_rate_norm(t: np.ndarray, q: np.ndarray, bin_s: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Mean ``|omega|`` (rad/s) per ``bin_s`` from consecutive attitude quaternions.

    Each rate is placed at the midpoint of its two samples, so it carries no
    half-sample lag. Averaging into bins keeps the 1 kHz derivative noise from
    aliasing when the sync resamples to 100 Hz. Returned times are strictly
    increasing.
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

def top_level_boxes(handle) -> List[Tuple[str, int, int, int]]:
    """``(type, offset, header_size, size)`` of each top-level ISO-BMFF box."""
    handle.seek(0, io.SEEK_END)
    end = handle.tell()
    boxes = []
    pos = 0
    while pos + 8 <= end:
        handle.seek(pos)
        size, kind = struct.unpack('>I4s', handle.read(8))
        header = 8
        if size == 1:
            size = struct.unpack('>Q', handle.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            break
        boxes.append((kind.decode('latin-1'), pos, header, size))
        pos += size
    return boxes


def camd_payload(path) -> Optional[bytes]:
    """The standalone telemetry MP4 inside a trailing ``camd`` box, if there is one."""
    with open(path, 'rb') as handle:
        for kind, pos, header, size in top_level_boxes(handle):
            if kind == 'camd' and 0 < size - header <= MAX_CAMD_BYTES:
                handle.seek(pos + header)
                return handle.read(size - header)
    return None


def _djmd_streams(container):
    data = [s for s in container.streams if s.type == 'data']
    named = [s for s in data if s.metadata.get('handler_name') == META_HANDLER]
    return named or data


def _attitude_from_container(open_container) -> Tuple[np.ndarray, np.ndarray]:
    with open_container() as container:
        candidates = [s.index for s in _djmd_streams(container)]
    if not candidates:
        raise ValueError('no DJI metadata track')
    last_error = None
    for index in candidates:            # only the first djmd track carries the attitude
        with open_container() as container:
            stream = container.streams[index]
            base = stream.time_base
            packets = ((float(p.pts * base) if p.pts is not None else None, bytes(p))
                       for p in container.demux(stream) if p.size)
            try:
                return parse_djmd_samples(packets)
            except ValueError as exc:
                last_error = exc
    raise ValueError(str(last_error))


def read_osv_attitude(path) -> Tuple[np.ndarray, np.ndarray]:
    """``(t, q)`` attitude samples from an Osmo 360 ``.OSV`` or ``.LRF``.

    Reads the small ``camd`` copy of the telemetry when the file has one and
    falls back to the file's own tracks otherwise.
    """
    import av

    path = Path(path)
    errors = []
    try:
        payload = camd_payload(path)
    except OSError as exc:
        payload = None
        errors.append(f'camd box: {exc}')
    if payload:
        try:
            return _attitude_from_container(lambda: av.open(io.BytesIO(payload)))
        except (ValueError, av.FFmpegError) as exc:
            errors.append(f'camd box: {exc}')
    try:
        return _attitude_from_container(lambda: av.open(str(path)))
    except ValueError as exc:
        errors.append(str(exc))
    raise ValueError(f'{path.name}: ' + '; '.join(errors))


def extract_osv_gyro(path, bin_s: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Camera rotation-rate norm for gyro sync, like ``workflow.extract_insv_gyro``.

    Times are seconds on the video's own timeline, from its first frame.
    """
    t, q = read_osv_attitude(path)
    return angular_rate_norm(t, q, bin_s=bin_s)
