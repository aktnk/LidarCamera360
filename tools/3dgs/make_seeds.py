"""Balanced 3DGS seed of a COLMAP export as a PLY file (raven_app.gs_dataset), without changing the dataset.

usage: python make_seeds.py <export_dir> <out.ply> [--sfm <run_dir>/sparse/0] [--target 2.5e6]

To make it the dataset's own seed, use
`lidarcamera360.py --headless prepare-3dgs --colmap <export_dir> --seed-mode balanced`.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raven_app.dense_fusion import write_ply
from raven_app.gs_dataset import (
    DEFAULT_SEED_POINTS,
    balanced_seed,
    validate_seed_points,
)
from raven_app.openmvs_dense import find_lidar_seed, read_colmap_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--sfm', type=Path, default=None, help='SfM model whose points fill in where the LiDAR has nothing')
    ap.add_argument('--target', type=validate_seed_points, default=DEFAULT_SEED_POINTS, help='most LiDAR points')
    a = ap.parse_args()
    centres = {name: centre for name, _, _, centre in read_colmap_text(a.export / 'sparse' / '0')[1]}
    xyz, rgb, report = balanced_seed(find_lidar_seed(a.export), centres, a.sfm, a.target)
    print(write_ply(a.out, xyz, rgb), report)


if __name__ == '__main__':
    main()
