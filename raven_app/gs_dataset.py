"""LiDAR depth/normal maps and a balanced seed cloud for a COLMAP 3DGS export.

Two optional additions to a `colmap_3dgs` folder, worked out on two 300 m walks with a Raven and a dual-fisheye
camera:

* depth and normal maps of the LiDAR cloud seen from every fisheye photo, in the format Spirula Studio reads
  (`depths/<cam>/<frame>.png`: uint16 millimetres along the ray, 0 = no data; `normals/<cam>/<frame>.png`:
  RGB = 127.5 + 127.5 n in the camera's OpenCV frame, black = no data);
* a balanced seed: the LiDAR cloud thinned to one point per voxel (smaller voxels where the surface bends or the
  colour changes), without its uncoloured points, plus the SfM points where the LiDAR has nothing. It leaves the
  trainer room to grow splats, which the full cloud does not.

The balanced seed becomes `sparse/0/points3D.*`, so any trainer starts from it. The full LiDAR cloud stays beside it
as `points3D_lidar_only.*`, the same convention as `dense_fusion`; dense photogrammetry and the LichtFeld export
keep reading that one. `gs_dataset.json` records what was made, so an unchanged request is not computed again.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from raven_app.dense_fusion import LIDAR_ONLY, read_ply
from raven_app.photo_refine import project_thin_prism, thin_prism_params
from raven_app.pose_ba import unproject_thin_prism

VERSION = 1
REPORT_FILE = 'gs_dataset.json'
SEED_MODES = ('full', 'balanced')
DEFAULT_SEED_POINTS = 2_500_000
MIN_SEED_POINTS = 10_000

MAP_SIZE = 1600                     # longer side of the maps [px]
MAX_RANGE = 60.0                    # farthest LiDAR point drawn in a map [m]
MAX_THETA = np.radians(100.0)

GREY = 180                          # the colorizer's "no colour" grey
NEAR_M = 10.0                       # distance from the camera path that uses the base voxel; twice it farther out
SPLIT_SURFACE = 0.06                # surface variation that splits a voxel
SPLIT_LUMINANCE = 18.0              # luminance deviation (0-255) that splits a voxel
SFM_GAP_M = 0.3                     # SfM points with no LiDAR point in their voxel or its neighbours are added
SFM_MAX_ERROR = 2.0
SFM_MIN_TRACK = 3

_SUFFIXES = ('.ply', '.bin', '.txt')


def validate_seed_mode(value):
    mode = str(value or 'full').strip().lower()
    if mode not in SEED_MODES:
        raise ValueError(f'seed mode must be one of {SEED_MODES}')
    return mode


def validate_seed_points(value):
    count = int(float(value))
    if count < MIN_SEED_POINTS:
        raise ValueError(f'the seed needs at least {MIN_SEED_POINTS:,} points')
    return count


# --- depth and normal maps ------------------------------------------------------------------------

def point_spacing(xyz, cell=0.25):
    """Approximate distance between neighbouring points, from how many share a cell."""
    key = np.floor(xyz / cell).astype(np.int64)
    key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    _, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
    return (cell / np.sqrt(count[inverse])).astype(np.float32)


def map_geometry(width, height, params, size=MAP_SIZE):
    """(map width, map height, photo pixels per map pixel, unit ray of every map pixel) of a camera."""
    scale = max(width, height) / min(size, max(width, height))
    w, h = max(1, round(width / scale)), max(1, round(height / scale))
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    uv = np.stack([(jj.ravel() + 0.5) * scale, (ii.ravel() + 0.5) * scale], 1)
    parts = np.array_split(uv, max(1, h // 100))
    with ThreadPoolExecutor(default_workers()) as pool:
        rays = np.concatenate(list(pool.map(lambda part: unproject_thin_prism(part, params), parts)))
    return w, h, scale, rays.reshape(h, w, 3).astype(np.float32)


def _shift(a, dy, dx):
    return np.roll(np.roll(a, -dy, 0), -dx, 1)


def cloud_blocks(xyz, spacing, cell=8.0, block=250_000):
    """The cloud as [(points float32, spacing, lowest corner, highest corner)] of neighbouring points.

    A camera skips the blocks out of its range, and drawing one block at a time keeps the memory of a thread to
    tens of megabytes; projecting a 50M-point cloud at once takes several gigabytes."""
    v = np.floor(xyz / cell).astype(np.int64)
    v -= v.min(axis=0)
    order = np.argsort(_voxel_keys(v), kind='stable')
    xyz, spacing = xyz[order].astype(np.float32), spacing[order]
    blocks = []
    for start in range(0, len(xyz), block):
        part = xyz[start:start + block]
        blocks.append((part, spacing[start:start + block], part.min(axis=0), part.max(axis=0)))
    return blocks


def _draw_block(nearest, xyz, spacing, R, C, params, w, h, scale):
    """Lower the z-buffer `nearest` (flat, inf = nothing) to the points of one block."""
    d = xyz - C.astype(np.float32)
    rng = np.sqrt(np.einsum('ij,ij->i', d, d))
    keep = (rng < MAX_RANGE) & (rng > 0.15)
    # Not a matrix product: OpenBLAS crashes or hangs when several threads call it at once (numpy 2.4, Windows).
    Xc = np.einsum('ij,kj->ik', d[keep], R.astype(np.float32)).astype(np.float64)
    rng, spc = rng[keep].astype(np.float64), spacing[keep]
    front = np.arctan2(np.hypot(Xc[:, 0], Xc[:, 1]), Xc[:, 2]) < MAX_THETA
    Xc, rng, spc = Xc[front], rng[front], spc[front]
    if not len(Xc):
        return
    px = project_thin_prism(Xc, np.broadcast_to(params, (len(Xc), 12)))
    ix = np.floor(px[:, 0] / scale).astype(np.int64)
    iy = np.floor(px[:, 1] / scale).astype(np.int64)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix, iy, rng, spc = ix[ok], iy[ok], rng[ok], spc[ok]
    # A point covers the pixels its share of the surface does, at most 3 px either side.
    half = np.clip(np.round(0.5 * spc * (params[0] / scale) / rng), 0, 3).astype(np.int64)
    near = rng.astype(np.float32)
    np.minimum.at(nearest, iy * w + ix, near)
    for ring in (1, 2, 3):
        sel = half >= ring
        if not sel.any():
            break
        bx, by, br = ix[sel], iy[sel], near[sel]
        for dy in range(-ring, ring + 1):
            for dx in range(-ring, ring + 1):
                if max(abs(dx), abs(dy)) == ring:
                    x, y = bx + dx, by + dy
                    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    np.minimum.at(nearest, (y * w + x)[ok], br[ok])


def render_depth(blocks, R, C, params, w, h, scale):
    """Depth along the ray [m] of the cloud seen by a fisheye camera (R world->camera, centre C), 0 = no data."""
    nearest = np.full(w * h, np.inf, np.float32)
    for xyz, spacing, low, high in blocks:
        if np.linalg.norm(np.maximum(0, np.maximum(low - C, C - high))) < MAX_RANGE + 0.01:
            _draw_block(nearest, xyz, spacing, R, C, params, w, h, scale)
    nearest[np.isinf(nearest)] = 0
    depth = nearest.reshape(h, w)
    # Drop pixels much farther than their window's nearest: background seen through a sparse surface.
    near = cv2.erode(np.where(depth > 0, depth, 1e9).astype(np.float32), np.ones((7, 7), np.uint8))
    depth[(depth > 0) & (depth > near * 1.04 + 0.03)] = 0
    # Fill small holes from at least 4 consistent neighbours, twice.
    k = np.ones((3, 3), np.float32)
    for _ in range(2):
        total = cv2.filter2D(depth, -1, k, borderType=cv2.BORDER_CONSTANT)
        count = cv2.filter2D((depth > 0).astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
        farthest = cv2.dilate(depth, np.ones((3, 3), np.uint8))
        nearest = cv2.erode(np.where(depth > 0, depth, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        fill = (depth == 0) & (count >= 4) & (farthest - nearest < 0.03 * nearest + 0.02)
        depth[fill] = total[fill] / count[fill]
    return depth


def depth_normals(depth, rays, step=2):
    """(smoothed unit normals facing the camera, where they are valid) of a depth map along `rays`."""
    P = depth[..., None] * rays
    valid = (depth > 0) & np.isfinite(rays[..., 0])
    n = np.cross(_shift(P, 0, step) - _shift(P, 0, -step), _shift(P, step, 0) - _shift(P, -step, 0))
    length = np.linalg.norm(n, axis=2)
    ok = valid.copy()
    for dy, dx in ((0, step), (0, -step), (step, 0), (-step, 0)):
        ok &= _shift(valid, dy, dx) & (np.abs(_shift(depth, dy, dx) - depth) < 0.04 * depth + 0.03)
    ok[:step] = ok[-step:] = False
    ok[:, :step] = ok[:, -step:] = False
    ok &= length > 1e-12
    n = n / np.maximum(length, 1e-12)[..., None]
    n[np.einsum('ijk,ijk->ij', n, P) > 0] *= -1
    n[~ok] = 0
    smooth = np.stack([cv2.boxFilter(n[..., i].astype(np.float32), -1, (5, 5), normalize=False) for i in range(3)], 2)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=2), 1e-9)[..., None]
    smooth[~ok] = 0
    return smooth, ok


def _write_png(path, image):
    done, data = cv2.imencode('.png', image)
    if not done:
        raise OSError(f'Cannot encode {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(path)


def write_maps(out_dir, name, depth, normals, ok):
    """Write one photo's maps in Spirula's format."""
    relative = Path(name).with_suffix('.png')
    mm = np.where(depth > 0, np.clip(np.round(depth * 1000.0), 1, 65535), 0).astype(np.uint16)
    rgb = np.where(ok[..., None], np.clip(np.round(127.5 + 127.5 * normals), 0, 255), 0).astype(np.uint8)
    _write_png(Path(out_dir) / 'depths' / relative, mm)
    _write_png(Path(out_dir) / 'normals' / relative, rgb[..., ::-1])


def default_workers():
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def render_lidar_maps(colmap_dir, lidar_ply, out_dir=None, *, size=MAP_SIZE, workers=None, names=None,
                      progress=None, log=print):
    """Depth and normal maps of the LiDAR cloud for every fisheye photo of the export (or only `names`)."""
    from raven_app.openmvs_dense import read_colmap_text
    colmap_dir = Path(colmap_dir)
    out_dir = colmap_dir if out_dir is None else Path(out_dir)
    cameras, images = read_colmap_text(colmap_dir / 'sparse' / '0')
    geometry, skipped = {}, {}
    for cid, (model, width, height, values) in cameras.items():
        params = thin_prism_params(model, values)
        if params is not None:
            geometry[cid] = (params, *map_geometry(width, height, params, size))
    jobs = []
    for name, cid, R, C in images:
        if names is not None and name not in names:
            continue
        if cid in geometry:
            jobs.append((name, cid, R, C))
        else:
            skipped[cameras[cid][0]] = skipped.get(cameras[cid][0], 0) + 1
    for model, count in skipped.items():
        log(f'  [*] No LiDAR maps for {count} {model} photos: only fisheye cameras are supported')
    if not jobs:
        return {'maps': 0, 'skipped': skipped}
    xyz = read_ply(lidar_ply)[0].astype(np.float32)
    if not len(xyz):
        raise ValueError(f'{lidar_ply} has no points')
    count, blocks = len(xyz), cloud_blocks(xyz, point_spacing(xyz))
    del xyz
    workers = workers or default_workers()
    log(f'  [*] LiDAR depth and normal maps: {len(jobs)} photos, {count:,} points, {workers} threads')
    started = time.perf_counter()

    def render(job):
        name, cid, R, C = job
        params, w, h, scale, rays = geometry[cid]
        depth = render_depth(blocks, R, C, params, w, h, scale)
        mask_path = colmap_dir / 'masks' / f'{name}.png'
        if mask_path.is_file():
            mask = cv2.imdecode(np.fromfile(mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f'Cannot read mask: {mask_path}')
            depth[cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA) < 250] = 0
        normals, ok = depth_normals(depth, rays)
        write_maps(out_dir, name, depth, normals, ok)
        return float((depth > 0).mean()), float(ok.mean())

    coverage = []
    with ThreadPoolExecutor(workers) as pool:
        try:
            for done, result in enumerate(pool.map(render, jobs), 1):
                coverage.append(result)
                if progress is not None:
                    progress(done / len(jobs), f'{done}/{len(jobs)}')
                if done % 50 == 0 or done == len(jobs):
                    log(f'  [*] LiDAR maps: {done}/{len(jobs)} ({time.perf_counter() - started:.0f} s)')
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    depth_cover, normal_cover = np.median(np.array(coverage), axis=0)
    return {'maps': len(jobs), 'skipped': skipped, 'size': size,
            'median_depth_coverage': round(float(depth_cover), 4),
            'median_normal_coverage': round(float(normal_cover), 4),
            'seconds': round(time.perf_counter() - started, 1)}


# --- balanced seed --------------------------------------------------------------------------------

def voxel_stats(xyz, rgb, size):
    """Voxel of each point, and per voxel: count, centroid, surface variation, luminance deviation, mean colour
    and number of coloured points. `size` is per point, so differently sized voxels can share a cloud."""
    level = np.round(np.log2(size) * 4).astype(np.int64)
    k = level * np.int64(2654435761)
    for i, mult in enumerate((73856093, 19349663, 83492791)):
        k ^= np.floor(xyz[:, i] / size).astype(np.int64) * np.int64(mult)
    del level
    _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    m = len(cnt)

    def total(v):
        return np.bincount(inv, v, minlength=m)

    c = np.stack([total(xyz[:, i]) for i in range(3)], 1) / cnt[:, None]
    d = xyz - c[inv]
    cov = np.empty((m, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = total(d[:, i] * d[:, j]) / cnt
    del d
    ev = np.linalg.eigvalsh(cov)
    del cov
    surf = ev[:, 0] / np.maximum(ev.sum(1), 1e-12)
    coloured = ~np.all(rgb == GREY, 1)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    nc = total(coloured.astype(float))
    mean = total(lum * coloured) / np.maximum(nc, 1)
    lstd = np.sqrt(np.maximum(total(lum ** 2 * coloured) / np.maximum(nc, 1) - mean ** 2, 0))
    col = np.stack([total(rgb[:, i] * coloured) for i in range(3)], 1) / np.maximum(nc, 1)[:, None]
    col[nc == 0] = GREY
    return inv, cnt, c, surf, lstd, col, nc


def thin(xyz, rgb, size):
    """One point per voxel: the centroid, with the mean colour of its coloured points."""
    inv, cnt, c, surf, lstd, col, nc = voxel_stats(xyz, rgb, size)
    return c, np.clip(np.round(col), 0, 255).astype(np.uint8), (inv, cnt, surf, lstd, nc)


def adaptive_seed(xyz, rgb, centres, target=DEFAULT_SEED_POINTS, *, near_m=NEAR_M, surf=SPLIT_SURFACE,
                  lum=SPLIT_LUMINANCE, lo=0.02, hi=0.25, steps=10, log=print):
    """At most `target` points of the cloud: small voxels near the path, on edges and on colour changes."""
    from scipy.spatial import cKDTree
    far = cKDTree(centres).query(xyz, k=1, workers=-1)[0] >= near_m

    def make(base):
        base_size = np.where(far, 2 * base, base)
        _, _, (inv, cnt, bend, lstd, nc) = thin(xyz, rgb, base_size)
        busy = ((bend > surf) & (cnt >= 5)) | ((lstd > lum) & (nc >= 5))
        points, colours, _ = thin(xyz, rgb, np.where(busy[inv], base_size / 2, base_size))
        return points, colours, float(busy.mean())

    best = None
    while best is None:
        # Bisection on the base voxel: a larger one leaves fewer points.
        for _ in range(steps):
            base = (lo + hi) / 2
            made = make(base)
            log(f'  [*] Seed voxel {100 * base:.2f} cm: {len(made[0]):,} points')
            if len(made[0]) > target:
                lo = base
            else:
                hi, best = base, (base, made)
        if best is None:
            lo, hi = hi, 4 * hi
    base, (points, colours, split) = best
    return points, colours, {'lidar_points': len(points), 'voxel_m': float(base), 'split_share': split}


def read_points_bin(path):
    """(xyz, rgb, reprojection error, track length) of a COLMAP points3D.bin."""
    data = Path(path).read_bytes()
    count, offset = int.from_bytes(data[:8], 'little'), 8
    head = np.dtype([('id', '<u8'), ('xyz', '<f8', 3), ('rgb', 'u1', 3), ('error', '<f8'), ('track', '<u8')])
    rows = np.empty(count, head)
    for i in range(count):
        rows[i] = np.frombuffer(data, head, 1, offset)[0]
        offset += head.itemsize + 8 * int(rows[i]['track'])
    return rows['xyz'].copy(), rows['rgb'].copy(), rows['error'].copy(), rows['track'].astype(np.int64)


def umeyama(src, dst):
    """(scale, rotation, translation) of the similarity that takes `src` to `dst`."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    rot = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / a.var(0).sum()
    return scale, rot, md - scale * rot @ ms


def _voxel_keys(v):
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]


def sfm_points_beyond_lidar(sfm_sparse, centres, lidar_xyz, *, gap=SFM_GAP_M, max_error=SFM_MAX_ERROR,
                            min_track=SFM_MIN_TRACK):
    """(xyz, rgb, report) of the SfM points where the LiDAR has nothing, in the export's frame.

    `centres`: {photo name: camera centre} of the export. The SfM model is moved there by the similarity between
    the camera centres. No points, and the reason in the report, when that does not fit: points off by more than
    `gap` would be added beside the surfaces the LiDAR did measure."""
    from scripts.pipeline_auto_calibrator_and_colorizer import load_colmap_images
    none = np.empty((0, 3)), np.empty((0, 3), np.uint8)
    sparse = None if sfm_sparse is None else Path(sfm_sparse)
    if sparse is None or not (sparse / 'images.bin').is_file() or not (sparse / 'points3D.bin').is_file():
        return *none, {'sfm_added': 0, 'sfm_skipped': 'no SfM model'}
    sfm = {image['name'].replace('\\', '/'): image['C'] for image in load_colmap_images(sparse / 'images.bin')}
    names = sorted(set(sfm) & set(centres))
    if len(names) < 10:
        return *none, {'sfm_added': 0, 'sfm_skipped': f'only {len(names)} photos in common with the SfM model'}
    src, dst = np.array([sfm[n] for n in names]), np.array([centres[n] for n in names])
    s, rot, t = umeyama(src, dst)
    residual = float(np.median(np.linalg.norm((s * (rot @ src.T)).T + t - dst, axis=1)))
    report = {'sfm_scale': float(s), 'sfm_residual_median_m': residual}
    if not np.isfinite(residual) or residual > gap:
        return *none, {**report, 'sfm_added': 0, 'sfm_skipped': f'the SfM cameras are {residual:.2f} m off'}
    xyz, rgb, error, track = read_points_bin(sparse / 'points3D.bin')
    keep = (error <= max_error) & (track >= min_track)
    xyz, rgb = (s * (rot @ xyz[keep].T)).T + t, rgb[keep]
    occupied = np.unique(_voxel_keys(np.floor(lidar_xyz / gap).astype(np.int64) + (1 << 20)))
    cell = np.floor(xyz / gap).astype(np.int64) + (1 << 20)
    covered = np.zeros(len(xyz), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k = _voxel_keys(cell + (dx, dy, dz))
                covered |= occupied[np.searchsorted(occupied, k).clip(0, len(occupied) - 1)] == k
    return xyz[~covered], rgb[~covered], {**report, 'sfm_added': int((~covered).sum())}


def balanced_seed(lidar_ply, centres, sfm_sparse=None, target=DEFAULT_SEED_POINTS, log=print):
    """(xyz, rgb, report) of the balanced seed."""
    xyz, rgb = read_ply(lidar_ply)
    if not len(xyz):
        raise ValueError(f'{lidar_ply} has no points')
    if rgb is None:
        raise ValueError(f'{lidar_ply} has no colours')
    points, colours, report = adaptive_seed(xyz, rgb, np.array(list(centres.values())), target, log=log)
    extra, extra_rgb, sfm_report = sfm_points_beyond_lidar(sfm_sparse, centres, xyz)
    if sfm_report.get('sfm_skipped'):
        log(f"  [*] No SfM points added to the seed: {sfm_report['sfm_skipped']}")
    grey = np.all(colours == GREY, axis=1)
    if grey.all():                  # an uncoloured cloud: grey says nothing here
        grey[:] = False
    report.update(source_points=len(xyz), grey_removed=int(grey.sum()), **sfm_report)
    points, colours = np.vstack([points[~grey], extra]), np.vstack([colours[~grey], extra_rgb])
    report['points'] = len(points)
    log(f"  [+] Balanced 3DGS seed: {len(points):,} points ({report['lidar_points']:,} thinned from {len(xyz):,}, "
        f"{report['grey_removed']:,} uncoloured removed, {report['sfm_added']:,} SfM points added)")
    return points, colours, report


# --- the dataset ----------------------------------------------------------------------------------

def _relink_seed(colmap_dir):
    """Point the dataset's other names of the seed (root, sparse/) at sparse/0/points3D.*.

    They are hard links, so they are replaced and never written to: the project's own cloud can be the same file."""
    sparse = colmap_dir / 'sparse' / '0'
    links = [(sparse / f'points3D{s}', colmap_dir / 'sparse' / f'points3D{s}') for s in _SUFFIXES]
    links.append((sparse / 'points3D.ply', colmap_dir / 'points3D.ply'))
    for source, link in links:
        if not source.is_file() or not (link.exists() or link.is_symlink()):
            continue
        link.unlink()
        try:
            os.link(source, link)
        except OSError:
            shutil.copy2(source, link)


def install_seed(colmap_dir, xyz, rgb):
    """Make (xyz, rgb) the dataset's points3D.*, keeping the LiDAR cloud as points3D_lidar_only.*."""
    from raven_app.workflow import write_colmap_points3d
    colmap_dir = Path(colmap_dir)
    sparse = colmap_dir / 'sparse' / '0'
    with tempfile.TemporaryDirectory(prefix='.seed-', dir=sparse) as stage:
        write_colmap_points3d(Path(stage), xyz, rgb)      # complete before anything of the dataset moves
        if not (sparse / f'{LIDAR_ONLY}.ply').is_file():
            for suffix in reversed(_SUFFIXES):            # the .ply last: it marks a finished move
                if (sparse / f'points3D{suffix}').is_file():
                    os.replace(sparse / f'points3D{suffix}', sparse / f'{LIDAR_ONLY}{suffix}')
        for suffix in _SUFFIXES:
            os.replace(Path(stage) / f'points3D{suffix}', sparse / f'points3D{suffix}')
    _relink_seed(colmap_dir)


def restore_full_seed(colmap_dir):
    """Undo install_seed."""
    colmap_dir = Path(colmap_dir)
    sparse = colmap_dir / 'sparse' / '0'
    for suffix in _SUFFIXES:
        if (sparse / f'{LIDAR_ONLY}{suffix}').is_file():
            os.replace(sparse / f'{LIDAR_ONLY}{suffix}', sparse / f'points3D{suffix}')
        else:
            (sparse / f'points3D{suffix}').unlink(missing_ok=True)   # the balanced one, of a cloud without it
    _relink_seed(colmap_dir)


def load_report(colmap_dir):
    """gs_dataset.json of a dataset, or an empty dictionary."""
    try:
        report = json.loads((Path(colmap_dir) / REPORT_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def _save_report(colmap_dir, report):
    temporary = colmap_dir / f'{REPORT_FILE}.tmp'
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(colmap_dir / REPORT_FILE)


def _digest(*items):
    digest = hashlib.sha256()
    for item in items:
        if isinstance(item, Path):
            item = item.read_bytes()
        digest.update(item if isinstance(item, bytes) else json.dumps(item, sort_keys=True).encode())
        digest.update(b'\0')
    return digest.hexdigest()


def _stamp(path):
    if path is None or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def _masks_stamp(colmap_dir):
    masks = [p.stat() for p in sorted((colmap_dir / 'masks').rglob('*.png'))]
    return [len(masks), sum(m.st_size for m in masks), max((m.st_mtime_ns for m in masks), default=0)]


README_MARK = '\nLIDAR-ASSISTED TRAINING:\n'


def _update_readme(colmap_dir, report):
    path = colmap_dir / 'README_3DGS_DATASET.txt'
    text = path.read_text(encoding='utf-8') if path.is_file() else ''
    text = text.split(README_MARK)[0].rstrip('\n') + '\n'
    maps, seed = report.get('maps'), report.get('seed')
    if maps or seed:
        lines = []
        if seed:
            lines += [f"- sparse/0/points3D.* is a balanced seed of {seed['points']:,} points; the full LiDAR cloud is",
                      f'  sparse/0/{LIDAR_ONLY}.*. Leave the trainer room to grow: a cap of twice the seed or more.']
        if maps:
            lines += ['- depths/ and normals/ hold LiDAR depth (16-bit PNG, millimetres along the ray) and normals.',
                      '  Spirula Studio uses the normals on its own when they are there; the depth needs the options below.']
        command = f'spirula train 3dgs --data "{colmap_dir}"'
        if seed:
            command += f" --cap-max {max(2 * seed['points'], 1_000_000):d} --num-iterations 45000"
        if maps:
            command += (' --load-depths 1 --depth-supervision-weight 0.05 --input-depth-is-ray-depth 1'
                        ' --load-normals 1 --normal-supervision-weight 0.01')
        text += README_MARK + '\n'.join([*lines, '- Spirula Studio, from a command line:', f'  {command}']) + '\n'
    path.write_text(text, encoding='utf-8')


def prepare_3dgs_dataset(colmap_dir, *, sfm_sparse=None, lidar_maps=False, seed_mode='full',
                         seed_points=DEFAULT_SEED_POINTS, force=False, progress=None, log=print):
    """Bring a COLMAP 3DGS export to the requested state: LiDAR maps or not, full or balanced seed.

    What is already there and still current is kept. Maps are never deleted, only made. Returns the report
    (also in gs_dataset.json)."""
    from raven_app.openmvs_dense import find_lidar_seed, read_colmap_text
    colmap_dir = Path(colmap_dir)
    seed_mode, seed_points = validate_seed_mode(seed_mode), validate_seed_points(seed_points)
    sparse = colmap_dir / 'sparse' / '0'
    images_txt = sparse / 'images.txt'
    if not images_txt.is_file() or not (sparse / 'cameras.txt').is_file():
        raise FileNotFoundError(f'{colmap_dir} is not a 3DGS export: sparse/0/images.txt or cameras.txt is missing')
    report = load_report(colmap_dir)
    balanced_now = bool(report.get('seed')) and (sparse / f'{LIDAR_ONLY}.ply').is_file()
    if seed_mode == 'balanced' and not balanced_now and (colmap_dir / 'densify' / 'additive_fusion.json').is_file():
        raise ValueError('The seed of this dataset already holds the RoMa dense points; a balanced seed would drop them')
    if not lidar_maps and seed_mode == 'full' and not balanced_now:
        return report
    lidar_ply = find_lidar_seed(colmap_dir)
    if lidar_ply is None:
        raise FileNotFoundError(f'{colmap_dir} has no LiDAR cloud (sparse/0/points3D.ply)')
    poses = _digest(VERSION, sparse / 'cameras.txt', images_txt)
    report['version'] = VERSION
    split = 0.9 if lidar_maps else 0.0

    if lidar_maps:
        signature = _digest(poses, _stamp(lidar_ply), _masks_stamp(colmap_dir), MAP_SIZE, MAX_RANGE)
        old = report.get('maps') or {}
        if not force and old.get('signature') == signature and (colmap_dir / 'depths').is_dir():
            log(f"[*] Reusing the LiDAR depth and normal maps of {colmap_dir}")
        else:
            report.pop('maps', None)
            _save_report(colmap_dir, report)              # an interrupted run must not look finished
            made = render_lidar_maps(
                colmap_dir, lidar_ply, log=log,
                progress=None if progress is None else lambda f, text: progress(split * f, text))
            if made['maps']:
                report['maps'] = {**made, 'signature': signature}
            _save_report(colmap_dir, report)

    if seed_mode == 'balanced':
        sfm_points = None if sfm_sparse is None else Path(sfm_sparse) / 'points3D.bin'
        # The cloud keeps its date when it is moved to points3D_lidar_only.
        signature = _digest(poses, _stamp(lidar_ply), _stamp(sfm_points), seed_points)
        if not force and balanced_now and report['seed'].get('signature') == signature:
            log(f"[*] Reusing the balanced seed of {colmap_dir}")
        else:
            if progress is not None:
                progress(split, 'balanced seed')
            centres = {name: C for name, _, _, C in read_colmap_text(sparse)[1]}
            xyz, rgb, made = balanced_seed(lidar_ply, centres, sfm_sparse, seed_points, log=log)
            # Recorded first: should the swap be interrupted, the next run knows the seed is not the full cloud.
            report['seed'] = {**made, 'mode': 'balanced', 'target': seed_points, 'signature': ''}
            _save_report(colmap_dir, report)
            install_seed(colmap_dir, xyz, rgb)
            report['seed']['signature'] = signature
    elif balanced_now:
        restore_full_seed(colmap_dir)
        report.pop('seed')
        log(f'[*] Full LiDAR seed restored in {colmap_dir}')
    _save_report(colmap_dir, report)
    _update_readme(colmap_dir, report)
    if progress is not None:
        progress(1.0, '')
    return report


def find_sfm_sparse(run_dir):
    """The SfM model (COLMAP binary) of a run or an unpacked .lc360 project, or None."""
    root = Path(run_dir)
    for folder in (root / 'sparse' / '0', root / 'spirula_out' / 'workspace' / 'sparse' / '0', root / 'sfm_sparse'):
        if (folder / 'points3D.bin').is_file() and (folder / 'images.bin').is_file():
            return folder
    return None
