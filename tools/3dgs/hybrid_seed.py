"""Hybrid 3DGS seed: the thinned LiDAR seed without its uncoloured (180-grey) points, plus the SfM points
that lie where the LiDAR has nothing (far scenery the LiDAR does not reach).

SfM points come from the run's own SfM (run/sparse/0, COLMAP binary), moved into the export's frame by a
Sim(3) fitted between the SfM camera centres and the exported (LiDAR-frame, photo-aligned) camera centres.
"""
import argparse
import json
import struct
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

from make_seeds import read_ply, write_ply

GREY = 180


def read_images_bin(path):
    out = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            _id, qw, qx, qy, qz, tx, ty, tz, _cam = struct.unpack('<idddddddi', f.read(64))
            name = b''
            while (c := f.read(1)) != b'\0':
                name += c
            k = struct.unpack('<Q', f.read(8))[0]
            f.seek(24 * k, 1)
            rot = R.from_quat([qx, qy, qz, qw]).as_matrix()
            out[name.decode()] = -rot.T @ np.array([tx, ty, tz])
    return out


def read_points_bin(path):
    xyz, rgb, err, track = [], [], [], []
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            _id, x, y, z, r, g, b, e, k = struct.unpack('<QdddBBBdQ', f.read(51))
            f.seek(8 * k, 1)
            xyz.append((x, y, z)); rgb.append((r, g, b)); err.append(e); track.append(k)
    return np.array(xyz), np.array(rgb, np.uint8), np.array(err), np.array(track)


def images_txt_centres(images_txt):
    out = {}
    for line in open(images_txt, encoding='utf-8'):
        p = line.split()
        if line.startswith('#') or len(p) < 10 or not p[-1].lower().endswith(('.jpg', '.png')):
            continue
        q, t = np.array(p[1:5], float), np.array(p[5:8], float)
        out[p[-1]] = -R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().T @ t
    return out


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    rot = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / a.var(0).sum()
    return scale, rot, md - scale * rot @ ms


def voxel_keys(xyz, size):
    v = np.floor(xyz / size).astype(np.int64) + (1 << 20)
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('sparse')
    ap.add_argument('seed')
    ap.add_argument('out')
    ap.add_argument('--gap', type=float, default=0.3, help='voxel size [m]; SfM points with no LiDAR point in their voxel or its 26 neighbours are added')
    ap.add_argument('--max-error', type=float, default=2.0)
    ap.add_argument('--min-track', type=int, default=3)
    a = ap.parse_args()
    export, sparse = Path(a.export), Path(a.sparse)

    sfm_c = read_images_bin(sparse / 'images.bin')
    exp_c = images_txt_centres(export / 'sparse' / '0' / 'images.txt')
    names = sorted(set(sfm_c) & set(exp_c))
    src = np.array([sfm_c[n] for n in names]); dst = np.array([exp_c[n] for n in names])
    s, rot, t = umeyama(src, dst)
    res = np.linalg.norm((s * (rot @ src.T)).T + t - dst, axis=1)
    print(f'Sim3 from {len(names)} cameras: scale {s:.4f}, centre residual median {np.median(res)*100:.1f} cm, p95 {np.percentile(res, 95)*100:.1f} cm')

    xyz, rgb, err, track = read_points_bin(sparse / 'points3D.bin')
    keep = (err <= a.max_error) & (track >= a.min_track)
    print(f'SfM points {len(xyz):,}, kept by error/track {keep.sum():,}')
    sxyz = (s * (rot @ xyz[keep].T)).T + t
    srgb = rgb[keep]

    lxyz, _ = read_ply(export / 'sparse' / '0' / 'points3D.ply')
    occ = np.unique(voxel_keys(lxyz, a.gap))
    del lxyz
    base = np.floor(sxyz / a.gap).astype(np.int64) + (1 << 20)
    covered = np.zeros(len(sxyz), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                v = base + (dx, dy, dz)
                k = (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]
                i = np.searchsorted(occ, k).clip(0, len(occ) - 1)
                covered |= occ[i] == k
    add = ~covered
    cams = np.array(list(exp_c.values()))
    from scipy.spatial import cKDTree
    dist = cKDTree(cams).query(sxyz[add])[0]
    print(f'SfM points with no LiDAR nearby: {add.sum():,}  (distance to path: <10 m {np.sum(dist < 10):,}, 10-30 m {np.sum((dist >= 10) & (dist < 30)):,}, >=30 m {np.sum(dist >= 30):,})')

    seed_xyz, seed_rgb = read_ply(a.seed)
    grey = np.all(seed_rgb == GREY, axis=1)
    print(f'LiDAR seed {len(seed_xyz):,}, grey removed {grey.sum():,} ({grey.mean()*100:.1f}%)')
    out_xyz = np.vstack([seed_xyz[~grey], sxyz[add]])
    out_rgb = np.vstack([seed_rgb[~grey], srgb[add]])
    write_ply(a.out, out_xyz, out_rgb)
    report = {'sim3_scale': s, 'sim3_residual_median_m': float(np.median(res)), 'sfm_added': int(add.sum()),
              'grey_removed': int(grey.sum()), 'total': int(len(out_xyz))}
    Path(a.out).with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(f'hybrid seed {len(out_xyz):,} points -> {a.out}')


if __name__ == '__main__':
    main()
