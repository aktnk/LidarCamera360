"""Build two thinned seed clouds for 3DGS from a COLMAP export's LiDAR points3D.ply.

uniform : one point per voxel; voxel = base near the path (< near_m from a camera), 2x base farther.
adaptive: the same, but voxels whose points bend (surface variation) or change colour are split in half,
          so corners, edges and painted marks keep more points. The uniform cloud's base is then scaled so
          both clouds have about the same number of points.
Points coloured (180,180,180) are 'no colour'; they keep their place but do not vote for the colour.
"""
import argparse
import json
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

GREY = 180


def read_ply(path):
    with open(path, 'rb') as f:
        n = 0
        while True:
            line = f.readline().decode('ascii').strip()
            if line.startswith('element vertex'):
                n = int(line.split()[-1])
            if line == 'end_header':
                break
        dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        a = np.fromfile(f, dtype=dt, count=n)
    xyz = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
    rgb = np.stack([a['r'], a['g'], a['b']], 1)
    return xyz, rgb


def write_ply(path, xyz, rgb):
    dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    a = np.empty(len(xyz), dt)
    a['x'], a['y'], a['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    a['r'], a['g'], a['b'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, 'wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode('ascii'))
        a.tofile(f)


def camera_centres(images_txt):
    out = []
    for line in open(images_txt, encoding='utf-8'):
        p = line.split()
        if line.startswith('#') or len(p) < 10 or not p[-1].lower().endswith(('.jpg', '.png')):
            continue
        q, t = np.array(p[1:5], float), np.array(p[5:8], float)
        out.append(-R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().T @ t)
    return np.array(out)


def voxel_stats(xyz, rgb, size):
    """Per point: voxel id; per voxel: count, centroid, surface variation, luminance std, colour mean."""
    level = np.round(np.log2(size) * 4).astype(np.int64)
    k = level * np.int64(2654435761)
    for i, mult in enumerate((73856093, 19349663, 83492791)):
        k ^= np.floor(xyz[:, i] / size).astype(np.int64) * np.int64(mult)
    del level
    _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    m = len(cnt)
    s = lambda v: np.bincount(inv, v, minlength=m)
    c = np.stack([s(xyz[:, i]) for i in range(3)], 1) / cnt[:, None]
    d = xyz - c[inv]
    cov = np.empty((m, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = s(d[:, i] * d[:, j]) / cnt
    del d
    ev = np.linalg.eigvalsh(cov)
    del cov
    surf = ev[:, 0] / np.maximum(ev.sum(1), 1e-12)
    coloured = ~np.all(rgb == GREY, 1)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    nc = s(coloured.astype(float))
    lm = s(lum * coloured) / np.maximum(nc, 1)
    lstd = np.sqrt(np.maximum(s(lum ** 2 * coloured) / np.maximum(nc, 1) - lm ** 2, 0))
    col = np.stack([s(rgb[:, i] * coloured) for i in range(3)], 1) / np.maximum(nc, 1)[:, None]
    col[nc == 0] = GREY
    return inv, cnt, c, surf, lstd, col, nc


def thin(xyz, rgb, size):
    """One point per voxel: the centroid, with the mean colour of its coloured points."""
    inv, cnt, c, surf, lstd, col, nc = voxel_stats(xyz, rgb, size)
    return c, np.clip(np.round(col), 0, 255).astype(np.uint8), (inv, cnt, surf, lstd, nc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('--out', required=True)
    ap.add_argument('--target', type=float, default=2.5e6, help='points in each seed cloud')
    ap.add_argument('--near', type=float, default=10.0, help='distance from the camera path [m] using the base')
    ap.add_argument('--surf', type=float, default=0.06, help='surface variation that splits a voxel')
    ap.add_argument('--lum', type=float, default=18.0, help='luminance std (0-255) that splits a voxel')
    a = ap.parse_args()
    exp, out = Path(a.export), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xyz, rgb = read_ply(exp / 'points3D.ply')
    C = camera_centres(exp / 'sparse' / '0' / 'images.txt')
    dist, _ = cKDTree(C).query(xyz, k=1, workers=-1)
    far = dist >= a.near
    print(f'points {len(xyz):,}, cameras {len(C)}, far share {far.mean():.1%}')

    def sizes(base):
        return np.where(far, 2 * base, base)

    def adaptive(base):
        base_size = sizes(base)
        _, _, (inv, cnt, surf, lstd, nc) = thin(xyz, rgb, base_size)
        busy_vox = ((surf > a.surf) & (cnt >= 5)) | ((lstd > a.lum) & (nc >= 5))
        size_ad = np.where(busy_vox[inv], base_size / 2, base_size)
        p, c, _ = thin(xyz, rgb, size_ad)
        return p, c, float(busy_vox.mean())

    def fit(make, lo=0.02, hi=0.25, steps=10):
        """Largest point count not above the target, by bisection on the base voxel (more base, fewer points)."""
        best = None
        for _ in range(steps):
            mid = (lo + hi) / 2
            res = make(mid)
            print(f'  base {mid * 100:.2f} cm -> {len(res[0]):,} points', flush=True)
            if len(res[0]) > a.target:
                lo = mid
            else:
                hi, best = mid, (mid, res)
        return best

    ad_base, (ad_xyz, ad_rgb, split) = fit(adaptive)
    print(f'adaptive: base {ad_base * 100:.2f} cm, {split:.1%} of voxels split, {len(ad_xyz):,} points')
    un_base, (un_xyz, un_rgb, _) = fit(lambda b: thin(xyz, rgb, sizes(b)))
    print(f'uniform: base {un_base * 100:.2f} cm near / {2 * un_base * 100:.2f} cm far, {len(un_xyz):,} points')

    write_ply(out / 'seed_adaptive.ply', ad_xyz, ad_rgb)
    write_ply(out / 'seed_uniform.ply', un_xyz, un_rgb)
    grey = lambda c: float(np.all(c == GREY, 1).mean())
    report = dict(source=str(exp / 'points3D.ply'), source_points=len(xyz), near_m=a.near,
                  adaptive=dict(points=len(ad_xyz), base_m=ad_base, split_share=split,
                                surf=a.surf, lum=a.lum, grey_share=grey(ad_rgb)),
                  uniform=dict(points=len(un_xyz), base_m=un_base, grey_share=grey(un_rgb)))
    (out / 'seeds_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
