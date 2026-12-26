"""Run the unified workflow the way that gave the best 3DGS datasets on Raven + Osmo 360 loop captures.

Photo alignment needs the SfM tracks, so the method is 'all'; loop closure (revisit refinement) removes the
doubled surfaces a loop capture leaves in the raw SLAM. The COLMAP export goes to --export, with LiDAR depth and
normal maps and a balanced seed.

usage: python run_workflow.py <bag> <video> <run_dir> --calib <json> --dt <seconds> --export <dir>
                              [--masks <dir>] [--fps 2.0] [--no-loop-closure] [--seed-points 2500000]

Person masks are best made first (lidarcamera360.py --headless mask-persons --dataset <run_dir>
--mask-config <json>); pass <run_dir>/masks as --masks. The RF-DETR executor cannot open paths with
non-ASCII characters, so make the masks with the run folder at an ASCII path.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raven_app.workflow import execute_unified_workflow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag', type=Path)
    ap.add_argument('video', type=Path)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--calib', type=Path, required=True, help='rig calibration JSON (lens, extrinsics)')
    ap.add_argument('--dt', type=float, required=True, help='camera-to-LiDAR time offset [s]')
    ap.add_argument('--export', type=Path, required=True, help='COLMAP 3DGS export folder')
    ap.add_argument('--masks', type=Path, default=None, help='mask folder (default: <run_dir>/masks if present)')
    ap.add_argument('--fps', type=float, default=2.0)
    ap.add_argument('--no-loop-closure', action='store_true')
    ap.add_argument('--seed-points', type=int, default=2_500_000)
    a = ap.parse_args()
    masks = a.masks or (a.run_dir / 'masks' if (a.run_dir / 'masks').is_dir() else None)
    rc = execute_unified_workflow(
        a.bag, a.video, a.run_dir,
        method='all',
        fps=a.fps,
        calib_json=a.calib,
        dt_override=a.dt,
        recalibrate=False,
        masks_dir=masks,
        rig_refine='none',
        photo_alignment=True,
        revisit_refinement=not a.no_loop_closure,
        export_ply=True,
        export_colmap=True,
        colmap_export_dir=a.export,
        lidar_maps=True,
        seed_mode='balanced',
        seed_points=a.seed_points,
        scanner='raven',
    )
    print('exit', rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
