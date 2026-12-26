"""LiDAR depth and normal maps of a COLMAP export (raven_app.gs_dataset), for all photos or a few to look at.

usage: python lidar_maps.py <export_dir> --out DIR [--only N] [--size 1600] [--workers 8]

To add them to a dataset, use `lidarcamera360.py --headless prepare-3dgs --colmap <export_dir> --lidar-maps`.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raven_app.gs_dataset import MAP_SIZE, render_lidar_maps
from raven_app.openmvs_dense import find_lidar_seed, read_colmap_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export', type=Path)
    ap.add_argument('--out', type=Path, required=True, help='folder for depths/ and normals/')
    ap.add_argument('--only', type=int, default=0, help='only this many photos, evenly spread')
    ap.add_argument('--size', type=int, default=MAP_SIZE)
    ap.add_argument('--workers', type=int, default=None)
    a = ap.parse_args()
    names = [image[0] for image in read_colmap_text(a.export / 'sparse' / '0')[1]]
    if a.only:
        names = names[::max(1, len(names) // a.only)][:a.only]
    print(render_lidar_maps(a.export, find_lidar_seed(a.export), a.out, size=a.size, workers=a.workers,
                            names=set(names)))


if __name__ == '__main__':
    main()
