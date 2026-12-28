import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from raven_app import surface_adjustment as sa
from raven_app.cli import parse
from raven_app.scanner_calibration import (
    NAMES,
    apply_errors,
    correct_payload,
    load,
    save,
)
from raven_app.stage_cache import compute_slam_signature

SECONDS = 120


def _room(drift=0., elevation_error=0., seed=0):
    """Two laps in a 16 x 12 m room with a tilted scanner: (times, rotations, positions, points, index)."""
    rng = np.random.default_rng(seed)
    times = np.arange(0, SECONDS, .1)
    lap = 2*np.pi*times/(SECONDS/2)
    positions = np.column_stack([4*np.cos(lap), 3*np.sin(lap), 1.5+.1*np.sin(3*lap)])
    rotations = (Rotation.from_euler('z', lap[:, None])*Rotation.from_euler('x', 30, degrees=True)).as_matrix()
    count = 300
    index = np.repeat(np.arange(len(times)), count)
    ray = rng.normal(size=(len(index), 3))
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    elevation = np.arcsin(ray[:, 2])
    index, ray = index[np.abs(elevation) < .6], ray[np.abs(elevation) < .6]
    direction = np.einsum('nij,nj->ni', rotations[index], ray)
    low, high = np.array([-8, -6, 0.]), np.array([8, 6, 5.])
    with np.errstate(divide='ignore', invalid='ignore'):
        reach = np.where(direction > 0, (high-positions[index])/direction, (low-positions[index])/direction)
    points = ray*np.nanmin(reach, axis=1)[:, None]
    errors = np.zeros(len(NAMES))
    errors[0] = -elevation_error
    points = apply_errors(points, errors)+rng.normal(scale=.003, size=points.shape)
    estimated = positions+np.outer(times/SECONDS, [drift, -drift, 0])
    return times, rotations, estimated, points, index


def _slam(tmp_path, room):
    times, rotations, positions, points, index = room
    folder = tmp_path/'slam'
    (folder/'pcd').mkdir(parents=True)
    (folder/'result').mkdir()
    cloud = np.zeros((len(points), 8), '<f4')
    cloud[:, :3] = sa.world(rotations, positions, points, index)
    cloud[:, 3:6] = rotations[index][:, :, 2]
    cloud[:, 7] = np.arange(len(points))
    header = ('VERSION 0.7\nFIELDS x y z normal_x normal_y normal_z intensity id\nSIZE 4 4 4 4 4 4 4 4\n'
              'TYPE F F F F F F F F\nCOUNT 1 1 1 1 1 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n')
    (folder/'pcd/all_raw_points.pcd').write_bytes(header.encode()+cloud.tobytes())
    np.savetxt(folder/'result/path.txt', np.column_stack(
        [1000+times, positions, Rotation.from_matrix(rotations).as_quat()]), fmt='%.9f')
    counts = np.bincount(index, minlength=len(times))
    rows = zip(1000+times, np.r_[0, np.cumsum(counts)[:-1]], counts)
    (folder/'scan_ranges.csv').write_text('timestamp,point_start,point_count\n' + ''.join(
        f'{t:.6f},{a},{n}\n' for t, a, n in rows))
    return folder


@pytest.fixture(autouse=True)
def _dense_sample(monkeypatch):
    monkeypatch.setattr(sa, 'MIN_STRIDE', 1)
    monkeypatch.setattr(sa, 'PAIRS', 8000)


def test_drift_is_removed_and_only_poses_change(tmp_path):
    slam = _slam(tmp_path, _room(drift=.12))
    report = sa.finish_trajectory(slam, tmp_path/'out', log=lambda *_: None)
    assert report['status'] == 'accepted', report
    assert report['held_out_after']['share_over_3cm'] < .3*report['held_out_before']['share_over_3cm']
    read = lambda folder: np.frombuffer((folder/'pcd/all_raw_points.pcd').read_bytes().split(b'DATA binary\n', 1)[1],
                                        '<f4').reshape(-1, 8)
    before, after = read(slam), read(tmp_path/'out')
    assert np.array_equal(before[:, 6:], after[:, 6:])
    assert np.allclose(np.linalg.norm(after[:, 3:6], axis=1), 1, atol=1e-4)
    # the written cloud and trajectory still belong together: scanner coordinates are unchanged
    old, new = sa.load_scans(slam), sa.load_scans(tmp_path/'out')
    assert np.abs(old.points-new.points).max() < 1e-4
    assert sa.finish_trajectory(slam, tmp_path/'out', log=lambda *_: None) == report


def test_consistent_recording_is_not_made_worse(tmp_path):
    slam = _slam(tmp_path, _room())
    report = sa.finish_trajectory(slam, tmp_path/'out', log=lambda *_: None)
    if report['status'] == 'accepted':
        assert report['moved_cm']['max'] < 2
    else:
        assert not (tmp_path/'out/pcd').exists()


def test_single_pass_is_left_alone(tmp_path):
    times, rotations, positions, points, index = _room()
    keep = index < 250
    slam = _slam(tmp_path, (times[:250], rotations[:250], positions[:250], points[keep], index[keep]))
    assert sa.finish_trajectory(slam, tmp_path/'out', log=lambda *_: None)['status'] == 'too_few_revisits'
    assert sa.estimate_scanner_errors(slam, log=lambda *_: None)['errors'] is None


def test_scanner_error_is_found_and_told_from_drift(tmp_path):
    truth = np.radians(.4)
    found = sa.estimate_scanner_errors(_slam(tmp_path/'a', _room(elevation_error=truth)), log=lambda *_: None)
    assert found['status'] == 'accepted', found
    assert np.degrees(found['errors'][0]) == pytest.approx(.4, abs=.08)
    drift = sa.estimate_scanner_errors(_slam(tmp_path/'b', _room(drift=.1)), log=lambda *_: None)
    assert drift['status'] != 'accepted' or abs(np.degrees(drift['errors'][0])) < .08


def test_payload_correction_keeps_near_invalid_and_other_fields():
    record = np.array([[10, 0, 0, 7, 1], [.1, 0, 0, 8, 2], [np.nan, 0, 0, 9, 3]], '<f4')
    errors = np.zeros(len(NAMES))
    errors[0] = np.radians(1)
    out = np.frombuffer(correct_payload(record.tobytes(), errors), '<f4').reshape(-1, 5)
    assert out[0, 2] == pytest.approx(10*np.radians(1), abs=1e-4)
    assert np.array_equal(out[1:], record[1:], equal_nan=True)
    assert np.array_equal(out[:, 3:], record[:, 3:])


def test_calibration_file_round_trip_and_rejects_nonsense(tmp_path):
    path = tmp_path/'補正.json'
    errors = np.linspace(-.004, .004, len(NAMES))
    save(path, errors, scanner='raven')
    assert np.allclose(load(path), errors)
    save(path, errors*100)
    with pytest.raises(ValueError, match='too large'):
        load(path)
    path.write_text(json.dumps({'errors': {}}))
    with pytest.raises(ValueError, match='not a scanner calibration'):
        load(path)


def test_cli_defaults_and_cache_signature():
    base = ['workflow', '--bag', 'a.bag', '--insv', 'a.insv', '--output', 'out']
    assert (parse(base).surface_refinement, parse(base).lidar_calibration) == (False, 'off')
    args = parse([*base, '--surface-refinement', '--lidar-calibration', 'auto'])
    assert (args.surface_refinement, args.lidar_calibration) == (True, 'auto')
    common = {'lio': True, 'lidar_topic': 'a', 'imu_topic': 'b', 'timelapse_profile': None, 'revisit_refinement': True}
    plain = compute_slam_signature(None, **common)
    assert plain == compute_slam_signature(None, **common, lidar_calibration=None, surface_refinement=False)
    assert len({plain, compute_slam_signature(None, **common, lidar_calibration='auto'),
                compute_slam_signature(None, **common, surface_refinement=True)}) == 3
