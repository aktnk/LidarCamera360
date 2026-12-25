"""Render per-image depth and normal maps from the LiDAR seed cloud of a COLMAP export, in Spirula's format.

depths/<cam>/<frame>.png : uint16, millimetres along the ray (fisheye -> ray depth), 0 = no data
normals/<cam>/<frame>.png: RGB uint8 = 127.5 + 127.5 n, n in the camera's OpenCV frame facing it, black = no data

usage: python lidar_maps.py <export_dir> --work <cache_dir> [--size 1600] [--workers 8] [--only N] [--out DIR]

Each worker maps the whole cloud: about 8 workers fit in 64 GB for a 36M-point cloud.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raven_app.photo_refine import project_thin_prism, thin_prism_params  # noqa: E402
from raven_app.pose_ba import unproject_thin_prism  # noqa: E402

MAX_RANGE = 60.0
MAX_THETA = np.radians(100.0)
G = {}


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_model(sparse):
    cams = {}
    for line in open(sparse / 'cameras.txt'):
        if line.startswith('#') or not line.strip():
            continue
        p = line.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), thin_prism_params(p[1], p[4:]))
    imgs = []
    lines = [ln for ln in open(sparse / 'images.txt') if not ln.startswith('#')]
    for ln in lines[0::2]:
        p = ln.split()
        if len(p) < 10:
            continue
        imgs.append((p[9], q2R([float(v) for v in p[1:5]]), np.array([float(v) for v in p[5:8]]), int(p[8])))
    return cams, imgs


def read_ply_xyz(path):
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
    return np.stack([a['x'], a['y'], a['z']], 1)


def init(xyz_path, rays_paths, size, scale):
    G['xyz'] = np.load(xyz_path, mmap_mode='r')
    G['spacing'] = np.load(str(xyz_path).replace('seed_xyz', 'seed_spacing'), mmap_mode='r')
    G['rays'] = {k: np.load(v) for k, v in rays_paths.items()}
    G['size'], G['scale'] = size, scale


def render(job):
    name, R, t, params, cam_id, out_root, mask_path = job
    size, scale = G['size'], G['scale']
    xyz = np.asarray(G['xyz'])
    C = -R.T @ t
    # coarse range cull
    d0 = xyz - C.astype(np.float32)
    rng = np.sqrt(np.einsum('ij,ij->i', d0, d0))
    keep = (rng < MAX_RANGE) & (rng > 0.15)
    Xc = (d0[keep] @ R.T.astype(np.float32)).astype(np.float64)
    rng = rng[keep].astype(np.float64)
    spc = np.asarray(G['spacing'])[keep]
    th = np.arctan2(np.hypot(Xc[:, 0], Xc[:, 1]), Xc[:, 2])
    front = th < MAX_THETA
    Xc, rng, spc = Xc[front], rng[front], spc[front]
    px = project_thin_prism(Xc, np.broadcast_to(params, (len(Xc), 12)))
    ix = np.floor(px[:, 0] / scale).astype(np.int64)
    iy = np.floor(px[:, 1] / scale).astype(np.int64)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    ix, iy, rng, spc = ix[ok], iy[ok], rng[ok], spc[ok]
    # a point covers the pixels its share of the surface does, at most 3 px either side
    f_map = params[0] / scale
    half = np.clip(np.round(0.5 * spc * f_map / rng), 0, 3).astype(np.int64)
    LX, LY, LR = [ix], [iy], [rng]
    for h in (1, 2, 3):
        sel = half >= h
        if not sel.any():
            continue
        bx, by, br = ix[sel], iy[sel], rng[sel]
        for dy in range(-h, h + 1):
            for dx in range(-h, h + 1):
                if max(abs(dx), abs(dy)) != h:
                    continue
                LX.append(bx + dx); LY.append(by + dy); LR.append(br)
    ix, iy, rng = np.concatenate(LX), np.concatenate(LY), np.concatenate(LR)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    ix, iy, rng = ix[ok], iy[ok], rng[ok]
    lin = iy * size + ix
    order = np.lexsort((rng, lin))
    lin, rng = lin[order], rng[order]
    first = np.ones(len(lin), bool)
    first[1:] = lin[1:] != lin[:-1]
    depth = np.zeros(size * size, np.float32)
    depth[lin[first]] = rng[first]
    depth = depth.reshape(size, size)
    # drop pixels much further than their window's nearest (background seen through a sparse surface)
    big = np.where(depth > 0, depth, 1e9).astype(np.float32)
    near = cv2.erode(big, np.ones((7, 7), np.uint8))
    depth[(depth > 0) & (depth > near * 1.04 + 0.03)] = 0
    # fill small holes from >= 4 consistent neighbours, twice
    k = np.ones((3, 3), np.float32)
    for _ in range(2):
        v = (depth > 0).astype(np.float32)
        s = cv2.filter2D(depth, -1, k, borderType=cv2.BORDER_CONSTANT)
        c = cv2.filter2D(v, -1, k, borderType=cv2.BORDER_CONSTANT)
        mx = cv2.dilate(depth, np.ones((3, 3), np.uint8))
        mn = cv2.erode(np.where(depth > 0, depth, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        fill = (depth == 0) & (c >= 4) & (mx - mn < 0.03 * mn + 0.02)
        depth[fill] = s[fill] / c[fill]
    if mask_path is not None and Path(mask_path).exists():
        mk = cv2.imdecode(np.fromfile(str(mask_path), np.uint8), cv2.IMREAD_GRAYSCALE)
        mk = cv2.resize(mk, (size, size), interpolation=cv2.INTER_AREA) >= 250
        depth[~mk] = 0
    # normals from the depth along each pixel's ray
    rays = G['rays'][cam_id]
    P = depth[..., None] * rays
    valid = (depth > 0) & np.isfinite(rays[..., 0])
    st = 2
    def sh(a, dy, dx):
        return np.roll(np.roll(a, -dy, 0), -dx, 1)
    dxv = sh(P, 0, st) - sh(P, 0, -st)
    dyv = sh(P, st, 0) - sh(P, -st, 0)
    n = np.cross(dxv, dyv)
    nn = np.linalg.norm(n, axis=2)
    ok = valid.copy()
    for dy, dx in ((0, st), (0, -st), (st, 0), (-st, 0)):
        dn = sh(depth, dy, dx)
        ok &= sh(valid, dy, dx) & (np.abs(dn - depth) < 0.04 * depth + 0.03)
    ok[:st] = ok[-st:] = False
    ok[:, :st] = ok[:, -st:] = False
    ok &= nn > 1e-12
    n = n / np.maximum(nn, 1e-12)[..., None]
    flip = np.einsum('ijk,ijk->ij', n, P) > 0
    n[flip] *= -1
    n[~ok] = 0
    # light smoothing of the normal field (5x5), only over valid normals
    ns = np.stack([cv2.boxFilter(n[..., i].astype(np.float32), -1, (5, 5), normalize=False) for i in range(3)], 2)
    ns /= np.maximum(np.linalg.norm(ns, axis=2), 1e-9)[..., None]
    ns[~ok] = 0
    stem = Path(name).with_suffix('')
    dp = out_root / 'depths' / (str(stem) + '.png')
    npth = out_root / 'normals' / (str(stem) + '.png')
    dp.parent.mkdir(parents=True, exist_ok=True)
    npth.parent.mkdir(parents=True, exist_ok=True)
    mm = np.where(depth > 0, np.clip(np.round(depth * 1000.0), 1, 65535), 0).astype(np.uint16)
    cv2.imencode('.png', mm)[1].tofile(str(dp))
    rgb = np.where(ok[..., None], np.clip(np.round(127.5 + 127.5 * ns), 0, 255), 0).astype(np.uint8)
    cv2.imencode('.png', rgb[..., ::-1])[1].tofile(str(npth))
    return name, float((depth > 0).mean()), float(ok.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('--size', type=int, default=1600)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    E = Path(a.export)
    out = Path(a.out) if a.out else E
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    cams, imgs = read_model(E / 'sparse' / '0')
    W = cams[imgs[0][3]][1]
    scale = W / a.size
    xyz_path = work / 'seed_xyz.npy'
    if not xyz_path.exists():
        t0 = time.time()
        np.save(xyz_path, read_ply_xyz(E / 'sparse' / '0' / 'points3D.ply'))
        print('seed cached in %.1f s' % (time.time() - t0), flush=True)
    sp_path = work / 'seed_spacing.npy'
    if not sp_path.exists():
        xyz = np.load(xyz_path)
        cell = 0.25
        key = np.floor(xyz / cell).astype(np.int64)
        key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        np.save(sp_path, (cell / np.sqrt(cnt[inv])).astype(np.float32))
        print('spacing: median %.4f m' % float(np.median(np.load(sp_path))), flush=True)
    rays_paths = {}
    jj, ii = np.meshgrid(np.arange(a.size), np.arange(a.size))
    uv = np.stack([(jj.ravel() + 0.5) * scale, (ii.ravel() + 0.5) * scale], 1)
    for cid, (model, w, h, params) in cams.items():
        p = work / f'rays_{cid}_{a.size}.npy'
        if not p.exists():
            np.save(p, unproject_thin_prism(uv, params).reshape(a.size, a.size, 3).astype(np.float32))
        rays_paths[cid] = str(p)
    jobs = [(nm, R, t, cams[cid][3], cid, out, E / 'masks' / (nm + '.png')) for nm, R, t, cid in imgs]
    if a.only:
        jobs = jobs[::max(1, len(jobs) // a.only)][:a.only]
    t0 = time.time()
    cov = []
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(str(xyz_path), rays_paths, a.size, scale)) as ex:
        for i, (nm, dc, nc) in enumerate(ex.map(render, jobs, chunksize=1)):
            cov.append((dc, nc))
            if i % 50 == 0 or i == len(jobs) - 1:
                print(f'{i + 1}/{len(jobs)} {nm} depth {100 * dc:.1f}% normal {100 * nc:.1f}%  {time.time() - t0:.0f} s', flush=True)
    c = np.array(cov)
    print('done: %d maps, median depth coverage %.1f%%, normal %.1f%%' % (len(c), 100 * np.median(c[:, 0]), 100 * np.median(c[:, 1])))


if __name__ == '__main__':
    main()
