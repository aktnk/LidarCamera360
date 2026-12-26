"""LiDAR maps and balanced seed of a 3DGS dataset (raven_app.gs_dataset), on synthetic data."""
import json
import os
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from raven_app import gs_dataset as gs
from raven_app.dense_fusion import read_ply
from raven_app.openmvs_dense import find_lidar_seed
from raven_app.workflow import write_colmap_points3d

LENS = '40 40 64 48 0 0 0 0'  # OPENCV_FISHEYE of a 128x96 photo
QUIET = {'log': lambda *_: None}


def wall_cloud(step=0.02):
    """A wall 5 m ahead (z = 5) with a painted half, and an uncoloured patch."""
    g = np.arange(-2.0, 2.0, step)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    rgb = np.where(x[:, None] > 0, [200, 30, 30], [30, 30, 200]).astype(np.uint8)
    rgb[(x > 1.5) & (y > 1.5)] = 180
    return np.stack([x, y, np.full(x.size, 5.0)], 1), rgb


def write_bin_model(folder, centres, points):
    folder.mkdir(parents=True)
    with open(folder / 'images.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(centres)))
        for i, (name, c) in enumerate(centres.items(), 1):
            f.write(struct.pack('<I4d3dI', i, 1, 0, 0, 0, *(-np.asarray(c, float)), 1))
            f.write(name.encode() + b'\0' + struct.pack('<Q', 0))
    with open(folder / 'points3D.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(points)))
        for i, (xyz, rgb, error, track) in enumerate(points, 1):
            f.write(struct.pack('<QdddBBBdQ', i, *xyz, *rgb, error, track) + b'\0' * (8 * track))


@pytest.fixture
def dataset(tmp_path):
    """A 12-photo export in a folder outside ASCII, with one PINHOLE photo, a mask and a hard-linked seed."""
    root = tmp_path / '日本語' / 'colmap_3dgs'
    sparse = root / 'sparse' / '0'
    sparse.mkdir(parents=True)
    (sparse / 'cameras.txt').write_text(f'1 OPENCV_FISHEYE 128 96 {LENS}\n2 PINHOLE 128 96 60 60 64 48\n')
    centres = {f'cam0/frame_{i:06d}.jpg': np.array([0.1 * i - 0.5, 0.05 * (i % 3), 0.02 * i]) for i in range(12)}
    rows = [f'{i} 1 0 0 0 {-c[0]} {-c[1]} {-c[2]} 1 {name}\n\n' for i, (name, c) in enumerate(centres.items(), 1)]
    rows.append('13 1 0 0 0 0 0 0 2 cam2/photo.jpg\n\n')
    (sparse / 'images.txt').write_text(''.join(rows))
    write_colmap_points3d(sparse, *wall_cloud())
    os.link(sparse / 'points3D.ply', root / 'sparse' / 'points3D.ply')
    os.link(sparse / 'points3D.ply', tmp_path / 'project_cloud.ply')
    mask = np.full((96, 128), 255, np.uint8)
    mask[:, :64] = 0
    (root / 'masks' / 'cam0').mkdir(parents=True)
    cv2.imencode('.png', mask)[1].tofile(root / 'masks' / 'cam0' / 'frame_000000.jpg.png')
    return root, centres


def prepare(root, **options):
    return gs.prepare_3dgs_dataset(root, seed_points=10_000, **options, **QUIET)


def test_thin_keeps_one_point_per_voxel_and_ignores_grey_in_colour():
    xyz = np.array([[0.1, 0.1, 0.1], [0.3, 0.3, 0.3], [0.2, 0.2, 0.2],   # voxel A (size 1 m)
                    [5.5, 5.5, 5.5], [5.6, 5.6, 5.6]])                     # voxel B, grey only
    rgb = np.array([[100, 0, 0], [200, 0, 0], [180, 180, 180], [180, 180, 180], [180, 180, 180]], np.uint8)
    pts, col, _ = gs.thin(xyz, rgb, np.ones(len(xyz)))
    order = np.argsort(pts[:, 0])
    np.testing.assert_allclose(pts[order][0], [0.2, 0.2, 0.2])
    np.testing.assert_array_equal(col[order], [[150, 0, 0], [180, 180, 180]])


def test_seed_meets_its_target_even_when_the_first_voxel_range_is_too_small():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 100, (20_000, 3))              # so sparse that no 25 cm voxel holds two points
    rgb = np.full((len(xyz), 3), 90, np.uint8)
    points, _, report = gs.adaptive_seed(xyz, rgb, np.zeros((1, 3)), 5_000, **QUIET)
    assert 0 < len(points) <= 5_000 and report['voxel_m'] > 0.25


def test_umeyama_recovers_a_similarity():
    src = np.random.default_rng(1).normal(size=(50, 3))
    rot = Rotation.from_euler('xyz', [10, -40, 75], degrees=True).as_matrix()
    s, r, t = gs.umeyama(src, (2.5 * (rot @ src.T)).T + [1.0, -2.0, 3.0])
    assert s == pytest.approx(2.5)
    np.testing.assert_allclose(r, rot, atol=1e-9)
    np.testing.assert_allclose(t, [1.0, -2.0, 3.0], atol=1e-9)


def test_reads_colmap_binary_points(tmp_path):
    write_bin_model(tmp_path / 'm', {}, [((0.5, 0.25, -1.0), (10, 20, 30), 0.7, 3), ((9, 8, 7), (1, 2, 3), 2.5, 1)])
    xyz, rgb, err, track = gs.read_points_bin(tmp_path / 'm' / 'points3D.bin')
    np.testing.assert_allclose(xyz, [[0.5, 0.25, -1.0], [9.0, 8.0, 7.0]])
    np.testing.assert_array_equal(rgb, [[10, 20, 30], [1, 2, 3]])
    np.testing.assert_allclose(err, [0.7, 2.5])
    np.testing.assert_array_equal(track, [3, 1])


def test_maps_of_a_wall_in_a_photo_that_is_not_square(dataset):
    root, _ = dataset
    report = prepare(root, lidar_maps=True)
    assert report['maps']['maps'] == 12 and report['maps']['skipped'] == {'PINHOLE': 1}
    depth = cv2.imdecode(np.fromfile(root / 'depths' / 'cam0' / 'frame_000005.png', np.uint8), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (96, 128)
    assert depth[48, 64] == pytest.approx(4900, abs=15)      # camera 5 stands at z = 0.1
    normal = cv2.imdecode(np.fromfile(root / 'normals' / 'cam0' / 'frame_000005.png', np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_allclose((normal[48, 64, ::-1] - 127.5) / 127.5, [0, 0, -1], atol=0.02)
    masked = cv2.imdecode(np.fromfile(root / 'depths' / 'cam0' / 'frame_000000.png', np.uint8), cv2.IMREAD_UNCHANGED)
    assert not masked[:, :64].any() and masked[:, 64:].any()
    assert not (root / 'depths' / 'cam2').exists()
    assert '--load-depths 1' in (root / 'README_3DGS_DATASET.txt').read_text(encoding='utf-8')


def test_maps_do_not_depend_on_the_number_of_threads(dataset, tmp_path):
    root, _ = dataset
    for workers in (1, 6):
        gs.render_lidar_maps(root, find_lidar_seed(root), tmp_path / str(workers), workers=workers, **QUIET)
    for path in (tmp_path / '1').rglob('*.png'):
        assert path.read_bytes() == (tmp_path / '6' / path.relative_to(tmp_path / '1')).read_bytes()


def test_balanced_seed_keeps_and_restores_the_lidar_cloud(dataset, tmp_path):
    root, _ = dataset
    sparse = root / 'sparse' / '0'
    before = {s: (sparse / f'points3D{s}').read_bytes() for s in ('.ply', '.bin', '.txt')}
    report = prepare(root, seed_mode='balanced')
    seed, colours = read_ply(sparse / 'points3D.ply')
    assert 0 < len(seed) == report['seed']['points'] <= 10_000
    assert not np.all(colours == 180, axis=1).any() and report['seed']['grey_removed'] > 0
    assert report['seed']['sfm_skipped'] == 'no SfM model'
    for suffix, data in before.items():
        assert (sparse / f'points3D_lidar_only{suffix}').read_bytes() == data
    # Every other name of the seed follows, and the project's own cloud (the same file on disk) is untouched.
    for link in (root / 'points3D.ply', root / 'sparse' / 'points3D.ply'):
        assert link.read_bytes() == (sparse / 'points3D.ply').read_bytes()
    assert (tmp_path / 'project_cloud.ply').read_bytes() == before['.ply']
    assert find_lidar_seed(root).name == 'points3D_lidar_only.ply'

    smaller = gs.prepare_3dgs_dataset(root, seed_mode='balanced', seed_points=12_000, **QUIET)
    assert smaller['seed']['source_points'] == len(wall_cloud()[0])     # thinned from the full cloud again

    prepare(root)
    for suffix, data in before.items():
        assert (sparse / f'points3D{suffix}').read_bytes() == data
        assert not (sparse / f'points3D_lidar_only{suffix}').exists()
    assert (root / 'points3D.ply').read_bytes() == before['.ply']
    assert 'balanced seed' not in (root / 'README_3DGS_DATASET.txt').read_text(encoding='utf-8')


def test_nothing_is_computed_again_until_something_changes(dataset, monkeypatch):
    root, _ = dataset
    first = prepare(root, lidar_maps=True, seed_mode='balanced')
    made = []
    real_seed, real_maps = gs.balanced_seed, gs.render_lidar_maps
    monkeypatch.setattr(gs, 'balanced_seed', lambda *a, **k: made.append('seed') or real_seed(*a, **k))
    monkeypatch.setattr(gs, 'render_lidar_maps', lambda *a, **k: made.append('maps') or real_maps(*a, **k))
    assert prepare(root, lidar_maps=True, seed_mode='balanced') == first
    assert made == []
    gs.prepare_3dgs_dataset(root, lidar_maps=True, seed_mode='balanced', seed_points=11_000, **QUIET)
    assert made == ['seed']
    os.utime(root / 'masks' / 'cam0' / 'frame_000000.jpg.png', (1, 1))
    prepare(root, lidar_maps=True, seed_mode='balanced')
    assert made == ['seed', 'maps', 'seed']
    prepare(root, lidar_maps=True, seed_mode='balanced', force=True)
    assert made == ['seed', 'maps', 'seed', 'maps', 'seed']


def test_a_failed_seed_leaves_the_dataset_as_it_was(dataset, monkeypatch):
    root, _ = dataset
    before = (root / 'sparse' / '0' / 'points3D.ply').read_bytes()

    def fail(*_args, **_kwargs):
        raise OSError('disk full')

    monkeypatch.setattr('raven_app.workflow.write_colmap_points3d', fail)
    with pytest.raises(OSError, match='disk full'):
        prepare(root, seed_mode='balanced')
    monkeypatch.undo()
    assert (root / 'sparse' / '0' / 'points3D.ply').read_bytes() == before
    assert prepare(root, seed_mode='balanced')['seed']['points'] > 0


def test_sfm_points_are_added_only_where_the_lidar_has_nothing(dataset, tmp_path):
    root, centres = dataset
    # The SfM model is the scene at half size, shifted.
    scaled = {name: (c - [1, 2, 3]) / 2 for name, c in centres.items()}
    far, on_wall, loose = np.array([0, 0, 40.0]), np.array([0, 0, 5.0]), np.array([0, 9.0, 30.0])
    points = [((far - [1, 2, 3]) / 2, (9, 8, 7), 0.5, 4), ((on_wall - [1, 2, 3]) / 2, (1, 1, 1), 0.5, 4),
              ((loose - [1, 2, 3]) / 2, (1, 1, 1), 0.5, 2)]
    write_bin_model(tmp_path / 'sfm', scaled, points)
    report = prepare(root, seed_mode='balanced', sfm_sparse=tmp_path / 'sfm')
    assert report['seed']['sfm_added'] == 1 and report['seed']['sfm_scale'] == pytest.approx(2)
    xyz, rgb = read_ply(root / 'sparse' / '0' / 'points3D.ply')
    np.testing.assert_allclose(xyz[-1], far, atol=1e-4)
    np.testing.assert_array_equal(rgb[-1], [9, 8, 7])

    bent = {name: c + [0, 0, 8 * (i % 2)] for i, (name, c) in enumerate(centres.items())}
    write_bin_model(tmp_path / 'bad', bent, points)
    report = prepare(root, seed_mode='balanced', sfm_sparse=tmp_path / 'bad')
    assert report['seed']['sfm_added'] == 0 and 'off' in report['seed']['sfm_skipped']


def test_balanced_seed_refuses_a_densified_dataset(dataset):
    root, _ = dataset
    (root / 'densify').mkdir()
    (root / 'densify' / 'additive_fusion.json').write_text('{}')
    with pytest.raises(ValueError, match='RoMa'):
        prepare(root, seed_mode='balanced')


def test_command_line(dataset, capsys):
    from raven_app.cli import main
    root, _ = dataset
    assert main(['prepare-3dgs', '--colmap', str(root), '--lidar-maps', '--seed-mode', 'balanced',
                 '--seed-points', '10000']) == 0
    assert json.loads((root / gs.REPORT_FILE).read_text(encoding='utf-8'))['seed']['points'] <= 10_000
    with pytest.raises(SystemExit):
        main(['prepare-3dgs', '--colmap', str(root), '--seed-points', '5'])
    with pytest.raises(SystemExit, match='colmap'):
        main(['export', '--project', str(root), '--formats', 'ply', '--lidar-maps'])


def test_workflow_refuses_a_balanced_seed_with_roma(tmp_path):
    from raven_app.workflow import execute_unified_workflow
    with pytest.raises(ValueError, match='choose one'):
        execute_unified_workflow(None, None, tmp_path / 'out', seed_mode='balanced', densify='roma')
    assert not (tmp_path / 'out').exists()


def test_workflow_stage_restores_the_full_seed_and_reports_failures(dataset, capsys):
    from raven_app.workflow import _run_gs_dataset_stage
    root, _ = dataset
    assert _run_gs_dataset_stage(root.parent, root) is None
    assert _run_gs_dataset_stage(root.parent, root, seed_mode='balanced', seed_points=10_000)['status'] == 'completed'
    assert '[STEP_DONE] gs_dataset' in capsys.readouterr().out
    assert 'seed' not in _run_gs_dataset_stage(root.parent, root)
    assert len(read_ply(root / 'points3D.ply')[0]) == len(wall_cloud()[0])
    (root / 'sparse' / '0' / 'images.txt').unlink()
    assert _run_gs_dataset_stage(root.parent, root, lidar_maps=True)['status'] == 'failed'
    assert '[STEP_FAILED] gs_dataset' in capsys.readouterr().out


def test_deliverables_folder_gets_the_new_files(dataset, tmp_path):
    from raven_app.project_archive import materialize_project_deliverables
    root, _ = dataset
    out = tmp_path / 'deliverables'
    prepare(root, lidar_maps=True, seed_mode='balanced')
    materialize_project_deliverables(root.parent, out)
    copy = out / 'colmap_3dgs'
    assert (copy / 'depths' / 'cam0' / 'frame_000003.png').is_file()
    assert (copy / 'normals' / 'cam0' / 'frame_000003.png').is_file()
    lidar_only = Path('sparse/0/points3D_lidar_only.ply')
    assert (copy / lidar_only).read_bytes() == (root / lidar_only).read_bytes()
    prepare(root)
    materialize_project_deliverables(root.parent, out)
    assert not (copy / lidar_only).exists()
    assert (copy / 'points3D.ply').read_bytes() == (root / 'points3D.ply').read_bytes()
    assert (copy / 'depths').is_dir()
    (root / gs.REPORT_FILE).unlink()                      # a new export starts without maps
    materialize_project_deliverables(root.parent, out)
    assert not (copy / 'depths').exists() and not (copy / 'normals').exists()
    assert not (copy / gs.REPORT_FILE).exists()
