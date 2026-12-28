"""Adjust a SLAM trajectory, and optionally the scanner's own errors, on surfaces scanned more than once.

A wall or a piece of ground scanned at two different times is one surface. Where the two scans disagree, either
the trajectory drifted in between or the scanner reports its beams at slightly wrong angles. Both leave different
traces: drift changes along the walk, a scanner error is the same in every scan and shows up as a displacement that
turns with the scanner. One fifth of the scanned area never enters the fit and judges the result.

Only the LiDAR is used; photos, calibration and scene type play no role.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from . import slam_refinement_geometry as geo
from .scanner_calibration import PRIOR_SIGMA, apply_errors, error_jacobian
from .slam_refinement import source_signature

VERSION = 'surface-adjustment-v1'
#: Scans are compared between blocks of this length, at least MIN_APART_S apart: drift inside one pass is left alone.
BLOCK_S, MIN_APART_S = 10., 20.
KNOT_S = 2.                       # spacing of the trajectory corrections
GATES_M = (.35, .3, .25, .2, .17, .14, .12, .1, .1)  # matching distance per round
PAIRS = 60000
MAX_POINTS, MIN_STRIDE = 3_500_000, 12
HELD_OUT_CELL_M = 3.
#: Expected odometry drift per square root of a second (metres, radians); larger steps are treated as jumps.
DRIFT_M, DRIFT_RAD = .006, np.radians(.03)
SURFACE_SIGMA_M = .015
MIN_HELD_OUT_PAIRS = 1000
#: Noise allowance on the share of badly doubled surfaces when the result is judged.
SHARE_TOLERANCE = .002
#: A scanner error is believed only if it removes at least this fraction of the doubled surfaces left without it.
MIN_CALIBRATION_GAIN = .05


@dataclass
class Scans:
    """A sample of the cloud in scanner coordinates, with the scanner's pose at every scan."""
    times: np.ndarray       # seconds from the first scan
    rotations: np.ndarray   # (scans, 3, 3)
    positions: np.ndarray
    points: np.ndarray      # scanner coordinates
    index: np.ndarray       # scan of every point


def world(rotations, positions, points, index):
    return np.einsum('nij,nj->ni', rotations[index], points) + positions[index]


def _poses(trajectory, timestamps):
    timestamps = np.clip(timestamps, trajectory.times[0], trajectory.times[-1])
    positions = np.column_stack([np.interp(timestamps, trajectory.times, trajectory.positions[:, a]) for a in range(3)])
    return trajectory.slerp(timestamps).as_matrix(), positions


def _slam_files(slam_dir):
    slam_dir = Path(slam_dir)
    trajectories = list((slam_dir/'result').glob('*.txt'))
    if len(trajectories) != 1:
        raise ValueError('Exactly one SLAM trajectory is required')
    return {'pcd': slam_dir/'pcd/all_raw_points.pcd', 'trajectory': trajectories[0],
            'scan_ranges': slam_dir/'scan_ranges.csv'}


def load_scans(slam_dir) -> Scans:
    files = _slam_files(slam_dir)
    pcd = geo.read_pcd(files['pcd'])
    ranges = geo.read_scan_ranges(files['scan_ranges'], pcd.count)
    timestamps = np.array([s.timestamp for s in ranges])
    rotations, positions = _poses(geo.read_trajectory(files['trajectory']), timestamps)
    picked = np.arange(0, pcd.count, max(MIN_STRIDE, pcd.count//MAX_POINTS))
    index = np.repeat(np.arange(len(ranges)), [s.count for s in ranges])[picked]
    points = np.column_stack([np.asarray(pcd.points[name][picked], float) for name in pcd.xyz_fields])
    finite = np.isfinite(points).all(axis=1)  # warm-up scans are blanked by the revisit refinement
    points, index = points[finite], index[finite]
    body = np.einsum('nji,nj->ni', rotations[index], points-positions[index])
    return Scans(timestamps-timestamps[0], rotations, positions, body, index)


def held_out(scans: Scans) -> np.ndarray:
    """Points in one of five cells of the ground plan, chosen by a fixed hash of the cell."""
    cell = np.floor(world(scans.rotations, scans.positions, scans.points, scans.index)[:, :2]/HELD_OUT_CELL_M)
    cell = cell.astype(np.int64)
    return ((cell[:, 0]*73856093) ^ (cell[:, 1]*19349663)) % 5 == 0


def _sample(points, block, candidates, rng, balanced):
    count = min(PAIRS, len(candidates))
    if not balanced:
        return rng.choice(candidates, count, replace=False)
    # Every cubic metre of surface counts alike in each block: the ground nearby must not outvote walls and roofs.
    cells = np.column_stack([np.floor(points[candidates]).astype(np.int64), block[candidates]])
    _, inverse, size = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    weight = 1/np.maximum(size[inverse.ravel()], 5)
    return rng.choice(candidates, count, replace=False, p=weight/weight.sum())


def _matches(scans, rotations, positions, use, gate, seed=0, balanced=True):
    """Points, and the flat patch another pass left within ``gate`` of each: (i, j, normal, patch centre, points)."""
    points = world(rotations, positions, scans.points, scans.index)
    times = scans.times[scans.index]
    block = (times//BLOCK_S).astype(int)
    candidates = np.flatnonzero(use)
    empty = np.empty(0, int), np.empty(0, int), np.empty((0, 3)), np.empty((0, 3)), points
    if not len(candidates):
        return empty
    queries = _sample(points, block, candidates, np.random.default_rng(seed), balanced)
    found = []
    for b in np.unique(block[candidates]):
        target = np.flatnonzero((block == b) & use)
        if len(target) < 500:
            continue
        _, first = np.unique(np.floor(points[target]/.06).astype(np.int64), axis=0, return_index=True)
        target = target[first]
        source = queries[np.abs(times[queries]-(b+.5)*BLOCK_S) > MIN_APART_S+BLOCK_S/2]
        if len(target) < 10 or not len(source):
            continue
        distance, near = cKDTree(points[target]).query(points[source], k=10, distance_upper_bound=gate+.25,
                                                       workers=min(6, os.cpu_count() or 1))
        ok = (distance[:, 0] < gate) & np.isfinite(distance[:, -1])
        source, near = source[ok], near[ok]
        if not len(source):
            continue
        patch = points[target][near]
        centre = patch.mean(axis=1)
        spread = patch-centre[:, None]
        values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', spread, spread)/10)
        normal = vectors[:, :, 0]
        thickness = np.sqrt(np.maximum(values[:, 0], 0))
        ok = (thickness/np.sqrt(np.maximum(values[:, 1], 1e-12)) < .15) & (thickness < .02)
        # both passes must have seen the same side: the two faces of a thin wall are not one surface
        mate = target[near[:, 0]]
        ok &= (np.einsum('ni,ni->n', normal, positions[scans.index[source]]-points[source]) *
               np.einsum('ni,ni->n', normal, positions[scans.index[mate]]-centre)) > 0
        offset = points[source]-centre
        along = offset-np.einsum('ni,ni->n', offset, normal)[:, None]*normal
        ok &= np.linalg.norm(along, axis=1) < .2
        found.append((source[ok], mate[ok], normal[ok], centre[ok]))
    if not found:
        return empty
    return (*[np.concatenate(part) for part in zip(*found)], points)


def surface_gap(scans, rotations, positions, use) -> dict:
    """How far surfaces scanned at two times lie apart, over the points in ``use``."""
    i, _, normal, centre, points = _matches(scans, rotations, positions, use, .3, seed=5, balanced=False)
    if not len(i):
        return {'pairs': 0}
    gap = np.abs(np.einsum('ni,ni->n', normal, points[i]-centre))
    return {'pairs': len(gap), 'median_cm': float(np.median(gap)*100),
            'share_over_3cm': float((gap > .03).mean()), 'share_over_6cm': float((gap > .06).mean())}


def adjust(scans: Scans, use, scanner_errors=False):
    """Poses (and scanner errors) that make repeated surfaces coincide: (rotations, positions, errors or None)."""
    knots = int(np.ceil(scans.times[-1]/KNOT_S))+1
    if knots < 2:
        raise ValueError('The recording is too short for a surface adjustment')
    at = np.clip(scans.times/KNOT_S, 0, knots-1.001)
    low = at.astype(int)
    fraction = at-low
    size = 6*knots
    extra = len(PRIOR_SIGMA) if scanner_errors else 0
    rotations, positions = scans.rotations.copy(), scans.positions.copy()
    total = np.zeros((knots, 6))
    errors = np.zeros(len(PRIOR_SIGMA))
    step = sparse.diags([-np.ones(knots-1), np.ones(knots-1)], [0, 1], shape=(knots-1, knots)).tocsr()
    drift = ((0, DRIFT_RAD*np.sqrt(KNOT_S)), (3, DRIFT_M*np.sqrt(KNOT_S)))
    for number, gate in enumerate(GATES_M):
        current = replace(scans, points=apply_errors(scans.points, errors)) if scanner_errors else scans
        i, j, normal, centre, points = _matches(current, rotations, positions, use, gate, seed=number)
        if len(i) < 100:
            raise ValueError('Too few surfaces were scanned twice')
        residual = np.einsum('ni,ni->n', normal, points[i]-centre)
        # The evidence is scaled to the number of knots, so neither long walks nor dense clouds outweigh the odometry.
        weight = (1/np.maximum(1, np.abs(residual)/.02)/SURFACE_SIGMA_M**2 *
                  (2000/len(residual)) * knots/160.)
        rows, columns, values = [], [], []
        order = np.arange(len(residual))
        gradient = np.zeros((len(residual), extra))
        for who, sign, x in ((i, 1., points[i]), (j, -1., centre)):
            scan = scans.index[who]
            lever = np.cross(x-positions[scan], normal)
            if extra:
                gradient += sign*np.einsum('ni,nij,njq->nq', normal, rotations[scan], error_jacobian(scans.points[who]))
            for knot, share in ((low[scan], 1-fraction[scan]), (low[scan]+1, fraction[scan])):
                for axis in range(3):
                    rows += [order, order]
                    columns += [6*knot+axis, 6*knot+3+axis]
                    values += [sign*share*lever[:, axis], sign*share*normal[:, axis]]
        for q in range(extra):
            rows.append(order)
            columns.append(np.full(len(order), size+q))
            values.append(gradient[:, q])
        a = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                              (len(residual), size+extra))
        normal_matrix = (a.T @ sparse.diags(weight) @ a).tocsr()
        right = -(a.T @ (weight*residual))
        diagonal = np.full(size+extra, 1e-3)
        diagonal[:6] += 1e8  # the start of the walk stays where it was
        for offset, sigma in drift:
            difference = step @ total[:, offset:offset+3]
            stiffness = 1/np.maximum(1, np.linalg.norm(difference, axis=1)/(3*sigma))/sigma**2
            b = step.T @ sparse.diags(stiffness)
            block = (b @ step).tocoo()
            pull = b @ difference
            for axis in range(3):
                normal_matrix = normal_matrix+sparse.csr_matrix(
                    (block.data, (6*block.row+offset+axis, 6*block.col+offset+axis)), (size+extra, size+extra))
                right[offset+axis:size:6] -= pull[:, axis]
        if extra:
            diagonal[size:] += 1/PRIOR_SIGMA**2
            right[size:] -= errors/PRIOR_SIGMA**2
        solution = spsolve((normal_matrix+sparse.diags(diagonal)).tocsc(), right)
        if not np.isfinite(solution).all():
            raise ValueError('The surface adjustment did not converge')
        if extra:
            errors = errors+solution[size:]
        change = solution[:size].reshape(knots, 6)
        total += change
        change = (1-fraction)[:, None]*change[low]+fraction[:, None]*change[low+1]
        rotations = np.einsum('nij,njk->nik', Rotation.from_rotvec(change[:, :3]).as_matrix(), rotations)
        positions = positions+change[:, 3:]
    return rotations, positions, errors if scanner_errors else None


def _enough(gap):
    return gap['pairs'] >= MIN_HELD_OUT_PAIRS


def is_better(before: dict, after: dict) -> bool:
    """Fewer doubled surfaces in the area the fit never saw, without more of the badly doubled ones."""
    return bool(_enough(before) and _enough(after) and after['share_over_3cm'] < before['share_over_3cm'] and
                after['share_over_6cm'] <= before['share_over_6cm']+SHARE_TOLERANCE)


def estimate_scanner_errors(slam_dir, log=print) -> dict:
    """Scanner errors of one recording and whether they may be used.

    They have to beat a trajectory adjustment alone on the held-out surfaces: otherwise drift explains the recording
    as well, and nothing about the scanner has been shown.
    """
    scans = load_scans(slam_dir)
    out = held_out(scans)
    before = surface_gap(scans, scans.rotations, scans.positions, out)
    report = {'version': VERSION, 'held_out_before': before}
    if not _enough(before):
        return {**report, 'status': 'too_few_revisits', 'errors': None}
    try:
        path_only = adjust(scans, ~out)
        joint = adjust(scans, ~out, scanner_errors=True)
    except ValueError as exc:
        return {**report, 'status': 'too_few_revisits', 'reason': str(exc), 'errors': None}
    errors = joint[2]
    without = surface_gap(scans, *path_only[:2], out)
    corrected = replace(scans, points=apply_errors(scans.points, errors))
    with_errors = surface_gap(corrected, *joint[:2], out)
    believable = bool(np.all(np.abs(errors) < 4*PRIOR_SIGMA))
    gain = 1-with_errors['share_over_3cm']/max(without['share_over_3cm'], 1e-9) if with_errors['pairs'] else 0.
    accepted = believable and is_better(without, with_errors) and gain >= MIN_CALIBRATION_GAIN
    log(f"Scanner error: elevation {np.degrees(errors[0]):+.2f} deg, range {errors[-1]*100:+.1f} cm; held-out surfaces "
        f"over 3 cm apart {without.get('share_over_3cm', 0):.1%} -> {with_errors.get('share_over_3cm', 0):.1%} "
        f"({'accepted' if accepted else 'not used'}).")
    return {**report, 'status': 'accepted' if accepted else 'not_supported', 'errors': errors.tolist(),
            'believable': believable, 'held_out_path_only': without, 'held_out_with_errors': with_errors}


def _write(output, files, scans, rotations, positions):
    """Copy cloud and trajectory onto the adjusted poses; every record keeps its place and other fields."""
    pcd = geo.read_pcd(files['pcd'])
    ranges = geo.read_scan_ranges(files['scan_ranges'], pcd.count)
    trajectory = geo.read_trajectory(files['trajectory'])
    turn = np.einsum('nij,nkj->nik', rotations, scans.rotations)
    (output/'pcd').mkdir(parents=True)
    (output/'result').mkdir()
    target = output/'pcd'/pcd.path.name
    shutil.copyfile(pcd.path, target)
    points = np.memmap(target, dtype=pcd.dtype, mode='r+', offset=pcd.data_offset, shape=(pcd.count,))
    names = {name.lower(): name for name in pcd.dtype.names}
    normals = [names.get(f'normal_{axis}') for axis in 'xyz']
    for k, scan in enumerate(ranges):
        if not scan.count:
            continue
        rows = slice(scan.start, scan.start+scan.count)
        xyz = np.column_stack([points[name][rows] for name in pcd.xyz_fields]).astype(float)
        xyz = (xyz-scans.positions[k]) @ turn[k].T + positions[k]
        for axis, name in enumerate(pcd.xyz_fields):
            points[name][rows] = xyz[:, axis]
        if all(normals):
            value = np.column_stack([points[name][rows] for name in normals]).astype(float) @ turn[k].T
            for axis, name in enumerate(normals):
                points[name][rows] = value[:, axis]
    points.flush()
    del points
    times = np.clip(trajectory.times-ranges[0].timestamp, scans.times[0], scans.times[-1])
    d_turn = Slerp(scans.times, Rotation.from_matrix(turn))(times)
    shift = np.column_stack([np.interp(times, scans.times, (positions-scans.positions)[:, a]) for a in range(3)])
    rows = trajectory.rows.copy()
    rows[:, 1:4] = trajectory.positions+shift
    rows[:, 4:8] = (d_turn*trajectory.rotations).as_quat()
    np.savetxt(output/'result'/trajectory.path.name, rows, fmt='%.9f')
    shutil.copyfile(files['scan_ranges'], output/'scan_ranges.csv')


def finish_trajectory(slam_dir, output, log=print) -> dict:
    """Write the adjusted SLAM output to ``output`` if the held-out surfaces agree better; always returns a report."""
    slam_dir, output = Path(slam_dir).resolve(), Path(output).resolve()
    if output == slam_dir or slam_dir in output.parents:
        raise ValueError('The adjusted output must be separate from the SLAM output')
    files = _slam_files(slam_dir)
    signature = {'version': VERSION, 'files': source_signature(files)}
    report_path = output/'surface_adjustment_report.json'
    if report_path.is_file():
        cached = json.loads(report_path.read_text(encoding='utf-8'))
        if cached.get('source_signature') == signature and (cached['status'] != 'accepted' or all(
                Path(cached[f'output_{name}']).is_file() for name in files)):
            log(f"Reusing the surface adjustment: {cached['status']}.")
            return cached
    if output.exists():
        raise FileExistsError('An incomplete or different surface adjustment already exists; delete it first')
    scans = load_scans(slam_dir)
    out = held_out(scans)
    before = surface_gap(scans, scans.rotations, scans.positions, out)
    report = {'version': VERSION, 'source_signature': signature, 'held_out_before': before}
    rotations = None
    if _enough(before):
        log('Adjusting the trajectory on surfaces scanned more than once.')
        try:
            rotations, positions, _ = adjust(scans, ~out)
        except ValueError as exc:
            report['reason'] = str(exc)
    if rotations is None:
        report['status'] = 'too_few_revisits'
    else:
        after = surface_gap(scans, rotations, positions, out)
        moved = np.linalg.norm(positions-scans.positions, axis=1)
        walked = float(np.linalg.norm(np.diff(scans.positions, axis=0), axis=1).sum())
        accepted = is_better(before, after) and moved.max() <= max(1., .01*walked)
        report.update(status='accepted' if accepted else 'rejected_geometry', held_out_after=after,
                      moved_cm={'median': float(np.median(moved)*100), 'max': float(moved.max()*100)})
        log(f"Held-out surfaces over 3 cm apart: {before['share_over_3cm']:.1%} -> "
            f"{after.get('share_over_3cm', float('nan')):.1%} ({report['status']}).")
    if report['status'] != 'accepted':
        output.mkdir(parents=True)
    else:
        partial = output.with_name(output.name+'.partial')
        shutil.rmtree(partial, ignore_errors=True)
        _write(partial, files, scans, rotations, positions)
        partial.replace(output)
        report.update({f'output_{name}': str(output/path.relative_to(slam_dir)) for name, path in files.items()})
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
