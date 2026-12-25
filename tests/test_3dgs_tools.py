"""Tests for the LiDAR-assisted 3DGS tools in tools/3dgs (synthetic data only)."""
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / '3dgs'))
import hybrid_seed  # noqa: E402
import lidar_maps  # noqa: E402
import make_seeds  # noqa: E402


def test_ply_round_trip(tmp_path):
    xyz = np.array([[0.0, 1.0, 2.0], [-3.5, 4.25, 1e3]])
    rgb = np.array([[1, 2, 3], [250, 180, 0]], np.uint8)
    make_seeds.write_ply(tmp_path / 'a.ply', xyz, rgb)
    got_xyz, got_rgb = make_seeds.read_ply(tmp_path / 'a.ply')
    np.testing.assert_allclose(got_xyz, xyz, rtol=1e-6)
    np.testing.assert_array_equal(got_rgb, rgb)


def test_thin_keeps_one_point_per_voxel_and_ignores_grey_in_colour():
    xyz = np.array([[0.1, 0.1, 0.1], [0.3, 0.3, 0.3], [0.2, 0.2, 0.2],   # voxel A (size 1 m)
                    [5.5, 5.5, 5.5], [5.6, 5.6, 5.6]])                     # voxel B, grey only
    rgb = np.array([[100, 0, 0], [200, 0, 0], [180, 180, 180],
                    [180, 180, 180], [180, 180, 180]], np.uint8)
    pts, col, _ = make_seeds.thin(xyz, rgb, np.ones(len(xyz)))
    order = np.argsort(pts[:, 0])
    pts, col = pts[order], col[order]
    np.testing.assert_allclose(pts[0], [0.2, 0.2, 0.2])
    np.testing.assert_array_equal(col[0], [150, 0, 0])
    np.testing.assert_array_equal(col[1], [180, 180, 180])


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    rot = Rotation.from_euler('xyz', [10, -40, 75], degrees=True).as_matrix()
    dst = (2.5 * (rot @ src.T)).T + [1.0, -2.0, 3.0]
    s, r, t = hybrid_seed.umeyama(src, dst)
    assert s == pytest.approx(2.5)
    np.testing.assert_allclose(r, rot, atol=1e-9)
    np.testing.assert_allclose(t, [1.0, -2.0, 3.0], atol=1e-9)


def test_reads_colmap_binary_images_and_points(tmp_path):
    rot = Rotation.from_euler('z', 30, degrees=True)
    centre = np.array([1.0, 2.0, 3.0])
    t = -rot.as_matrix() @ centre
    qx, qy, qz, qw = rot.as_quat()
    with open(tmp_path / 'images.bin', 'wb') as f:
        f.write(struct.pack('<Q', 1))
        f.write(struct.pack('<idddddddi', 7, qw, qx, qy, qz, *t, 1))
        f.write(b'cam0/frame_000001.jpg\0')
        f.write(struct.pack('<Q', 2) + b'\0' * 48)
    with open(tmp_path / 'points3D.bin', 'wb') as f:
        f.write(struct.pack('<Q', 2))
        f.write(struct.pack('<QdddBBBdQ', 1, 0.5, 0.25, -1.0, 10, 20, 30, 0.7, 3) + b'\0' * 24)
        f.write(struct.pack('<QdddBBBdQ', 2, 9.0, 8.0, 7.0, 1, 2, 3, 2.5, 1) + b'\0' * 8)
    centres = hybrid_seed.read_images_bin(tmp_path / 'images.bin')
    np.testing.assert_allclose(centres['cam0/frame_000001.jpg'], centre, atol=1e-12)
    xyz, rgb, err, track = hybrid_seed.read_points_bin(tmp_path / 'points3D.bin')
    np.testing.assert_allclose(xyz, [[0.5, 0.25, -1.0], [9.0, 8.0, 7.0]])
    np.testing.assert_array_equal(rgb, [[10, 20, 30], [1, 2, 3]])
    np.testing.assert_allclose(err, [0.7, 2.5])
    np.testing.assert_array_equal(track, [3, 1])


def test_renders_depth_and_normal_of_a_wall(tmp_path):
    width, size = 640, 64
    params = lidar_maps.thin_prism_params('THIN_PRISM_FISHEYE', ['200', '200', '320', '320'] + ['0'] * 8)
    g = np.arange(-2.0, 2.0, 0.01)
    gx, gy = np.meshgrid(g, g)
    wall = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 5.0)], 1).astype(np.float32)
    np.save(tmp_path / 'seed_xyz.npy', wall)
    np.save(tmp_path / 'seed_spacing.npy', np.full(len(wall), 0.01, np.float32))
    scale = width / size
    jj, ii = np.meshgrid(np.arange(size), np.arange(size))
    uv = np.stack([(jj.ravel() + 0.5) * scale, (ii.ravel() + 0.5) * scale], 1)
    rays = lidar_maps.unproject_thin_prism(uv, params).reshape(size, size, 3).astype(np.float32)
    np.save(tmp_path / 'rays.npy', rays)
    lidar_maps.init(str(tmp_path / 'seed_xyz.npy'), {1: str(tmp_path / 'rays.npy')}, size, scale)
    name, depth_cover, normal_cover = lidar_maps.render(
        ('cam0/f.jpg', np.eye(3), np.zeros(3), params, 1, tmp_path / 'out', None))
    assert depth_cover > 0.03 and normal_cover > 0.02  # the wall spans about 22° each side of the axis
    depth = cv2.imread(str(tmp_path / 'out' / 'depths' / 'cam0' / 'f.png'), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16
    assert depth[size // 2, size // 2] == pytest.approx(5000, abs=15)
    normal = cv2.imread(str(tmp_path / 'out' / 'normals' / 'cam0' / 'f.png'))[..., ::-1].astype(float)
    n = (normal[size // 2, size // 2] - 127.5) / 127.5
    np.testing.assert_allclose(n, [0, 0, -1], atol=0.02)
