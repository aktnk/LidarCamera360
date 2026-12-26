import struct

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from raven_app import osv_telemetry, workflow
from raven_app.osv_telemetry import (angular_rate_norm, camd_payload, is_osv_telemetry_file,
                                     parse_djmd_samples, pb_fields)
from raven_app.time_sync import estimate_gyro_time_sync
from raven_app.workflow import gyro_telemetry_source


# --- tiny protobuf writer for synthetic djmd samples ------------------------

def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _key(number, wire):
    return _varint(number << 3 | wire)


def _msg(number, payload):
    return _key(number, 2) + _varint(len(payload)) + payload


def _u(number, value):
    return _key(number, 0) + _varint(value)


def _f(number, value):
    return _key(number, 5) + struct.pack('<f', value)


def _sample(stamp_us, quats_wxyz, *, block_start_us=None, seq=0, header=True):
    clip = _msg(1, _msg(1, b'dvtm_oq101.proto') + _msg(10, b'Osmo 360')) + _msg(10, _u(1, 1000))
    batch = b''.join(_msg(3, b''.join(_f(k + 1, v) for k, v in enumerate(q))) for q in quats_wxyz)
    start = stamp_us - 478 if block_start_us is None else block_start_us
    start %= 2**32                                             # the camera writes 32 bits of it
    block = _u(1, start) + _u(2, seq) + batch + _f(4, 7.5)     # Osmo 360 wraps the block in field 1
    frame = _msg(1, _u(2, stamp_us)) + _msg(3, _msg(2, _msg(1, block)))
    return (_msg(1, clip) if header else b'') + _msg(3, frame)


def _rotating_samples(rate_deg_s, seconds, *, fps=50, per_frame=20, t0_us=294288990, frame_us=None,
                      imu_us=1000.0, every=1, rate_fn=None):
    """``(pts, record)`` packets of a camera turning about z.

    ``frame_us`` is the true frame period on the camera clock (the container
    assumes ``1e6 / fps``); ``every=2`` keeps every other block, like the .LRF;
    ``rate_fn(t)`` overrides the constant rate (t in camera-clock seconds).
    """
    frame_us = 1e6 / fps if frame_us is None else frame_us
    packets = []
    angle = 0.0
    t_prev = None
    for n in range(int(seconds * fps)):
        stamp = t0_us + n * frame_us
        start = t0_us - 478.0 + n * per_frame * imu_us     # blocks tile time on the IMU clock
        quats = []
        for i in range(per_frame):
            t = (start + i * imu_us - t0_us) * 1e-6
            rate = rate_fn(t) if rate_fn else rate_deg_s
            if t_prev is not None:
                angle += np.radians(rate) * (t - t_prev)
            t_prev = t
            x, y, z, w = Rotation.from_euler('z', angle).as_quat()
            quats.append((w, x, y, z))
        if n % every:
            continue
        record = _sample(round(stamp), quats, block_start_us=round(start), seq=680 + n, header=not packets)
        packets.append((len(packets) * every / fps, record))
    return packets


# --- protobuf reader ---------------------------------------------------------

def test_pb_fields_reads_varint_bytes_and_fixed32():
    fs = pb_fields(_u(2, 300) + _msg(3, b'abc') + _f(4, 1.5))
    assert fs[0] == (2, 0, 300)
    assert fs[1] == (3, 2, b'abc')
    assert fs[2][:2] == (4, 5) and struct.unpack('<f', fs[2][2])[0] == 1.5


@pytest.mark.parametrize('junk', [b'\x00\x01', b'\x0a\x10ab', b'\x0f', b'\xff\xff\xff'])
def test_pb_fields_rejects_non_messages(junk):
    assert pb_fields(junk) is None


# --- attitude -> rate ---------------------------------------------------------

def test_constant_turn_gives_its_rate_and_block_start_times():
    t, q = parse_djmd_samples(_rotating_samples(30.0, 4.0))
    assert len(t) == 4 * 50 * 20
    assert np.all(np.diff(t) > 0)
    assert t[0] == pytest.approx(-478e-6, abs=1e-6)        # the first block starts before its frame
    assert np.median(np.diff(t)) == pytest.approx(1e-3, rel=1e-3)
    tr, rate = angular_rate_norm(t, q)
    assert np.all(np.diff(tr) > 0)
    assert np.degrees(np.median(rate)) == pytest.approx(30.0, rel=0.01)


def test_camera_clock_is_mapped_onto_the_container_timeline():
    # Frames really are 20,000.587 us apart; the container says 20,000 us.
    packets = _rotating_samples(30.0, 60.0, frame_us=20000.587, imu_us=1000.0293)
    t, _ = parse_djmd_samples(packets)
    last_pts = packets[-1][0]
    assert t[-20] == pytest.approx(last_pts - 478e-6, abs=2e-5)
    t_raw, _ = parse_djmd_samples(record for _, record in packets)   # no pts: camera clock
    assert t_raw[-20] - t[-20] == pytest.approx(59.98 * 29.3e-6, rel=0.05)


def test_lrf_keeps_every_other_block_and_stays_on_time():
    osv_t, _ = parse_djmd_samples(_rotating_samples(45.0, 4.0))
    lrf_t, lrf_q = parse_djmd_samples(_rotating_samples(45.0, 4.0, every=2))
    assert len(lrf_t) == len(osv_t) // 2
    assert np.isin(np.round(lrf_t, 6), np.round(osv_t, 6)).all()
    _, rate = angular_rate_norm(lrf_t, lrf_q)
    assert np.degrees(np.median(rate)) == pytest.approx(45.0, rel=0.01)


def test_block_counter_wraps_on_a_camera_that_was_on_for_hours():
    # The frame stamps are 64-bit, the block starts are not. The counter wraps once more during this clip.
    plain, _ = parse_djmd_samples(_rotating_samples(30.0, 4.0))
    t, q = parse_djmd_samples(_rotating_samples(30.0, 4.0, t0_us=3 * 2**32 - 2_000_000))
    np.testing.assert_allclose(t, plain, atol=2e-6)
    _, rate = angular_rate_norm(t, q)
    assert np.degrees(np.median(rate)) == pytest.approx(30.0, rel=0.01)


def test_imu_period_follows_the_block_starts():
    t, _ = parse_djmd_samples(_rotating_samples(10.0, 2.0, imu_us=998.76))
    assert np.median(np.diff(t)) == pytest.approx(998.76e-6, rel=1e-4)


def test_samples_without_attitude_are_skipped_and_empty_tracks_raise():
    good = _rotating_samples(10.0, 1.0)
    empty = _msg(3, _msg(1, _u(2, 123)))                    # second djmd track: no attitude
    t, _ = parse_djmd_samples([(None, b''), (None, b'\xff'), (0.0, empty)] + good)
    assert len(t) == 50 * 20
    with pytest.raises(ValueError):
        parse_djmd_samples([empty, empty])


def test_duplicate_startup_block_is_read_once():
    packets = _rotating_samples(10.0, 1.0)
    packets.insert(1, packets[0])
    t, _ = parse_djmd_samples(packets)
    assert len(t) == 50 * 20


# --- camd box -------------------------------------------------------------------

def _box(kind, payload):
    return struct.pack('>I4s', 8 + len(payload), kind) + payload


def test_camd_payload_is_found_among_the_top_level_boxes(tmp_path):
    path = tmp_path / 'CAM_1_D.OSV'
    path.write_bytes(_box(b'ftyp', b'isom') + _box(b'mdat', b'x' * 100) + _box(b'camd', b'telemetry'))
    assert camd_payload(path) == b'telemetry'
    path.write_bytes(_box(b'ftyp', b'isom') + _box(b'mdat', b'x' * 100))
    assert camd_payload(path) is None
    path.write_bytes(_box(b'ftyp', b'isom') + struct.pack('>I4s', 4096, b'camd') + b'short')
    assert camd_payload(path) is None


def test_rate_recovers_a_known_offset_through_the_gyro_sync():
    # A burst of turns the LiDAR IMU sees 7.25 s after the camera clock's origin.
    def rate(t):
        return 60.0 * max(0.0, np.sin(1.3 * t)) ** 2 + 25.0 * max(0.0, np.sin(0.37 * t + 1.0)) ** 4

    cam_t, cam_q = parse_djmd_samples(_rotating_samples(0.0, 40.0, rate_fn=rate))
    ct, cw = angular_rate_norm(cam_t, cam_q)
    shift = 7.25
    lt = np.arange(0.0, 30.0, 0.005) + 1_700_000_000.0     # epoch stamps, as in a bag
    lw = np.radians([rate(x - 1_700_000_000.0 + shift) for x in lt])
    est = estimate_gyro_time_sync(ct, cw, lt, lw)
    assert est.accepted, est.reason
    assert est.dt_seconds == pytest.approx(shift, abs=0.02)


# --- file selection ------------------------------------------------------------

def _video(path, frames):
    staging = path.with_name(path.stem + '_staging.mp4')
    writer = cv2.VideoWriter(str(staging), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 32))
    for _ in range(frames):
        writer.write(np.zeros((32, 64, 3), np.uint8))
    writer.release()
    staging.replace(path)
    return path


def test_suffix_check_is_case_insensitive(tmp_path):
    assert is_osv_telemetry_file(tmp_path / 'CAM_1_D.OSV')
    assert is_osv_telemetry_file(tmp_path / 'cam_1_d.lrf')
    assert not is_osv_telemetry_file(tmp_path / 'CAM_1_D.mp4')


def test_exported_mp4_prefers_the_lrf_proxy_over_the_osv(tmp_path):
    pytest.importorskip('av')
    mp4 = _video(tmp_path / 'CAM_20261211140133_0019_D_export.mp4', 40)
    osv = _video(tmp_path / 'CAM_20261211140133_0019_D.OSV', 40)
    lrf = _video(tmp_path / 'CAM_20261211140133_0019_D.LRF', 40)
    assert gyro_telemetry_source(mp4) == lrf
    lrf.unlink()
    assert gyro_telemetry_source(mp4) == osv
    assert gyro_telemetry_source(osv) == osv


def test_trimmed_dji_export_keeps_the_mp4(tmp_path):
    pytest.importorskip('av')
    mp4 = _video(tmp_path / 'CAM_x_D.mp4', 20)
    _video(tmp_path / 'CAM_x_D.LRF', 40)
    assert gyro_telemetry_source(mp4) == mp4


def test_unrelated_dji_files_are_ignored(tmp_path):
    pytest.importorskip('av')
    mp4 = _video(tmp_path / 'CAM_a_D.mp4', 20)
    _video(tmp_path / 'CAM_b_D.LRF', 20)
    assert gyro_telemetry_source(mp4) == mp4


def test_camera_gyro_dispatches_on_suffix(monkeypatch, tmp_path):
    monkeypatch.setattr(osv_telemetry, 'extract_osv_gyro', lambda p: ('osv', p))
    monkeypatch.setattr(workflow, 'extract_insv_gyro', lambda p: ('insv', p))
    assert workflow.extract_camera_gyro(tmp_path / 'a.OSV')[0] == 'osv'
    assert workflow.extract_camera_gyro(tmp_path / 'a.LRF')[0] == 'osv'
    assert workflow.extract_camera_gyro(tmp_path / 'a.insv')[0] == 'insv'
