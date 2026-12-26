# LiDAR-assisted 3DGS datasets

Tools that turn a COLMAP 3DGS export of this app into a better training set for
Spirula Studio and similar trainers: LiDAR depth and normal maps, and a
thinned seed cloud that leaves the trainer room to grow splats.

They were worked out on a 3DMakerPro Raven with a DJI Osmo 360 (dual fisheye,
lenses facing left and right) walking two loop captures of about 300 m. Run them
with the app's Python (`build\portable-env\Scripts\python.exe`).

## Steps

1. **Person masks** (optional, recommended):
   `lidarcamera360.py --headless mask-persons --dataset <run_dir> --mask-config <json>`.
   The fixed part of the mask (fisheye border, scanner body, anything else on the
   rig) comes from the mask settings; `examples/osmo360/mask_settings.json` is the
   one used for the Osmo 360. Older builds of the RF-DETR executor cannot open paths with non-ASCII
   characters: make the masks with the run folder at an ASCII path.
2. **Workflow and export**: `run_workflow.py <bag> <video> <run_dir> --calib <json> --dt <s> --export <dir>`.
   This runs SfM (`method='all'`), photo alignment and loop closure.
   It also adds the LiDAR depth and normal maps and the balanced seed (`--lidar-maps --seed-mode balanced` of
   the app's `workflow` command).
3. **An export you already have**:
   `lidarcamera360.py --headless prepare-3dgs --colmap <export> --sfm <run_dir>/sparse/0 --lidar-maps --seed-mode balanced`.
   - `depths/` and `normals/` are in Spirula's format (16-bit PNG millimetres along the ray; normals as
     RGB = 127.5 + 127.5 n in the camera's OpenCV frame).
   - `sparse/0/points3D.*` becomes the balanced seed: voxels split where the surface bends or the colour changes,
     no uncoloured (180 grey) points, and SfM points where the LiDAR has nothing. The full cloud stays as
     `points3D_lidar_only.*`, and `--seed-mode full` puts it back.

   `lidar_maps.py --only N` and `make_seeds.py` write the same things elsewhere, to look at them first.
4. **Train**, for example with Spirula (the export's `README_3DGS_DATASET.txt` has the command for its own seed):

   ```
   spirula train 3dgs --data <export> --cap-max 5000000 --num-iterations 45000 \
     --load-depths 1 --depth-supervision-weight 0.05 --input-depth-is-ray-depth 1 \
     --load-normals 1 --normal-supervision-weight 0.01 \
     --disable-viewer 1 --keep-viewer-alive 0
   ```

## What mattered, in order

| Change | What it fixed |
|---|---|
| Lens from Spirula's own SfM (THIN_PRISM_FISHEYE) instead of the factory model | The factory model stops being valid past about 75–90° off axis, where the ground beside the path is seen |
| Photo alignment | Orientation drift between the LiDAR poses and the photos |
| Loop closure (`revisit_refinement`) | The start of a loop was off by about 19 cm; 15 % and 57 % of surfaces were doubled in the two captures before it, 4.5 % and 6 % after |
| Seed thinned to well below the splat cap | A 2.5M seed with a 3M cap filled up by step 9k and the far scenery stayed thin; 2.1M seed, 5M cap, 45k steps improved near and far (PSNR 26.5 → 27.6) |

`examples/osmo360/calib_spirula_lens.json` holds the calibration used: measured
mount, rotation calibrated on the captures, and one unit's lens values from
Spirula's SfM. Lens values differ from unit to unit.
