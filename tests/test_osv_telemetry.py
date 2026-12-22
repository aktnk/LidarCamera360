import struct

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from raven_app import osv_telemetry, workflow
from raven_app.osv_telemetry import angular_rate_norm, is_osv_telemetry_file, parse_djmd_samples, pb_fields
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


def _sample(stamp_us, quats_wxyz, *, fps=50.0, offset=9.36, header=True):
    clip = _msg(1, _msg(1, b'dvtm_oq101.proto') + _msg(10, b'Osmo 360')) + _msg(11, _f(1, fps))
    batch = b''.join(_msg(3, b''.join(_f(k + 1, v) for k, v in enumerate(q))) for q in quats_wxyz)
    attitude = _msg(1, batch + _f(4, offset))           # Osmo 360 wraps the batch once more
    frame = _msg(1, _u(2, stamp_us)) + _msg(3, _msg(2, attitude))
    return (_msg(1, clip) if header else b'') + _msg(3, frame)


def _rotating_samples(rate_deg_s, seconds, *, fps=50, per_frame=20, offset=9.36, t0_us=294288990,
                      rate_fn=None):
    """djmd samples of a camera turning about z; ``rate_fn(t)`` overrides the constant rate."""
    samples = []
    dt = 1.0 / (fps * per_frame)
    angle = 0.0
    t_prev = None
    for n in range(int(seconds * fps)):
        t_frame = n / fps
        quats = []
        for i in range(per_frame):
            t = t_frame + (i - offset) * dt
            rate = rate_fn(t) if rate_fn else rate_deg_s
            if t_prev is not None:
                angle += np.radians(rate) * (t - t_prev)
            t_prev = t
            x, y, z, w = Rotation.from_euler('z', angle).as_quat()
            quats.append((w, x, y, z))
        samples.append(_sample(t0_us + round(t_frame * 1e6), quats, fps=fps, offset=offset, header=n == 0))
    return samples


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

def test_constant_turn_gives_its_rate_and_frame_relative_times():
    t, q = parse_djmd_samples(_rotating_samples(30.0, 4.0))
    assert len(t) == 4 * 50 * 20
    assert np.all(np.diff(t) > 0)
    assert t[0] == pytest.approx(-9.36e-3, abs=1e-6)       # first quaternion precedes the first frame
    assert np.median(np.diff(t)) == pytest.approx(1e-3, rel=1e-3)
    tr, rate = angular_rate_norm(t, q)
    assert np.all(np.diff(tr) > 0)
    assert np.degrees(np.median(rate)) == pytest.approx(30.0, rel=0.01)


def test_samples_without_attitude_are_skipped_and_empty_tracks_raise():
    good = _rotating_samples(10.0, 1.0)
    empty = _msg(3, _msg(1, _u(2, 123)))                    # second djmd track: header, no sensors
    t, _ = parse_djmd_samples([b'', b'\xff', empty] + good)
    assert len(t) == 50 * 20
    with pytest.raises(ValueError):
        parse_djmd_samples([empty, empty])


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
