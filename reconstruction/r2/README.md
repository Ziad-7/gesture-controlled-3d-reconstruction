# R2 · From matches to a shared 3D map

Run from the repository root with Python 3.10+ and the root requirements. The keyboard already has R1 features on the merged branch. The silhouette helper below writes approximate hand-traced masks once. Skip it if the masks already exist.

```bash
python -m pip install -r requirements.txt
python -m reconstruction.r2.keyboard_masks
python run_r2.py keyboard --method both --compare --landmarks reconstruction/r2/landmarks
python -m pip install pytest
python -m pytest -q tests/test_r2.py
```

## Where to start reading

1. `run_r2.py` selects objects, feature methods, and comparison runs. `run.py` orchestrates one run. `--method both` gives R1 both sets of masks and uses SIFT for the R3 export. Pick `--method ORB` and a different `--output` for a separate ORB export.
2. `inputs.py` reads R1's `images.json`, feature arrays and pair files. Every observation is identified by (image ID, feature ID). Image IDs follow R1's filename order, so ID 1 can mean 10.jpeg. The camera matrix in original upright pixels is scaled by each photo's actual resize factors for fitting. The stored keypoints are undistorted and converted to normalized rays.
3. `geometry.py` estimates E on normalized rays with OpenCV's USAC RANSAC implementation, then checks point-to-line distance in both images. The nominal threshold is 1.5 processed pixels converted using mean horizontal focal length. Pairs with fewer than eight matches are skipped. At least 12 inliers, 15% support, positive depth, spread and parallax checks are required to initialize geometry. `pipeline.py` writes the masks, scores seed pairs and gathers the verified links.
4. `mapping.py` links observations in descriptor-distance order without allowing two features from the same photo in a track. It tries up to four seed pairs. Each seed sets one world origin and a unit baseline. PnP registers cameras with at least eight shared landmarks. Every new view allows more triangulation. For a track seen by multiple pairs, favor a larger angle among pairs passing depth and reprojection checks. Retry unregistered photos as the map grows. Prefer reconstructions with support on the object.
5. `refinement.py` jointly adjusts camera poses and points with a soft L1 loss. `minimize` is Levenberg-Marquardt with a direct solve that eliminates the points first. The earlier SciPy iterative solver stopped before it converged and is still available as `--basic-fit`. After the first fit `run.py` triangulates again, retries unregistered photos and refits, twice. The adjustment fixes the first camera and one translation component to remove gauge freedom, then restores the first baseline to one. Observations behind a camera or at least 2.5 processed pixels away are removed. A landmark needs two surviving observations.
6. `evaluation.py` reports pixel errors and independent checks. `export.py` samples RGB colors from actual views, checks object masks and writes R3's object folder.

## Dense cloud

Matched features cover textured spots only, which is too sparse for a surface. `dense.py` runs after export and uses the finished cameras to match every object pixel. `reconstruction/workflow.py` runs it by default (`dense=False` skips it). For the CLI add `--dense`.

```bash
python run_r2.py scan24 --dense
```

1. A coarse sweep at 533 px finds the rough depth. Each photo is matched against its four nearest photos between 3 and 45 degrees away on 96 planes, spaced evenly in inverse depth through the range of the sparse cloud. Planes are scored with 7 x 7 normalized cross-correlation, averaging the best two photos so one occluded view cannot reject a match. Semi-global matching then prefers neighbouring pixels at similar depths, which carries depth into plain areas.
2. Each depth is refined at up to 1600 px against six photos, in a band of four pixels and then 1.5 pixels. The 9 x 9 window is warped with the surface found so far, so tilted surfaces are not biased. A parabola refines the depth between steps. Scores under 0.6 and flat windows are dropped, including depths that smoothness alone suggested.
3. A depth stays only if at least two other photos have a depth within 1% that projects back to within one pixel at 1600 px. The pixel test is the strict one: tightening 1% to 0.3% changed nothing.
4. Points from all photos are averaged on a grid of 220 cells along the object diagonal. A merged point must lie inside 75% of the masks that see it.

`depth/<photo stem>.npz` holds the confirmed depth of each photo (0 = unknown) and the matching `K`, at up to 1600 px.

Poses, frame and scale are unchanged. The dense points replace `point_cloud.npz`, which then has no track IDs. The original is kept as `sparse_point_cloud.npz`. If stereo finds fewer points than the features did, nothing is replaced. `depth_vs_features` in the report compares the depth maps with the triangulated features. It shares the camera poses, so it cannot reveal a pose error.

Shiny, transparent and plain surfaces still leave gaps, and sides nobody photographed stay empty.

## Custom photographs and DTU

For a new object, place the original files in `data/objects/<name>/`. Use the same camera settings. Provide `camera_matrix` (3 × 3 in upright original pixels) and optional OpenCV `distortion_coefficients` under the object name in `data/objects/camera_info.json`. Otherwise the loader starts from `focal_35mm` or EXIF 35 mm equivalent focal length, square pixels, centered principal point and zero distortion. Samsung phones leave digital zoom out of the EXIF value, so the loader multiplies it by `DigitalZoomRatio`.

Bundle adjustment then refines this approximation. All photos from one lens share a focal correction and one radial distortion term, with a mild prior (5% on focal length, 0.1 on distortion). `fitted_lenses` in the report gives the change and `focal_sigma_percent`. Above 1% the EXIF value is kept. The sigma covers pixel noise only, so expect a real uncertainty near 1%. Measured intrinsics are never changed.

The best option is to measure the camera with a printed checkerboard. See `docs/capture-guide.md`.

```bash
python -m reconstruction.calibrate_camera --make-board board.pdf
python -m reconstruction.calibrate_camera <name> <folder of board photos>
```

R1 uses supplied DTU masks before detection. For custom captures, R2 accepts original-size, upright grayscale masks in `data/objects/<name>/masks/<stem>.png`, with white foreground. The optional [U2NetP model](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) runs locally with OpenCV DNN. Inspect the generated masks, especially reflections and narrow parts. The helper skips existing files.

```bash
python -m reconstruction.r2.masks data/objects/figurine path/to/u2netp.onnx
python run_r1.py figurine
python run_r2.py figurine --method both --compare
```

Custom masks guide pair ranking and object selection. Stationary background tracks can still help register cameras. During export a point needs at least two supporting observations with valid color samples inside any available masks, plus silhouette support in at least 55% of registered masked views. Without masks the entire scene may be exported. Avoid moving the object relative to the room.

For DTU use R1's download helper and original camera IDs. R2 extracts intrinsics from each original projection matrix. Reference poses only enter the final evaluation, which fits one similarity transform to camera centers and reports center errors in reference units and orientation errors in degrees.

```bash
python -c "from download_dataset import download_scan; download_scan('scan24')"
python run_r1.py scan24
python run_r2.py scan24 --method both --compare
```

## Output for R1

Under `results/r2/<object>/<method>/ransac/`, each `matches/i_j.npz` contains the R1-length uint8 mask in original row order and the accepted IDs and processed undistorted coordinates. A two-view inlier can still fail subsequent 3D checks. Read `pairs.json` for counts and ratios, `tracks.npz` for surviving observations and their errors, and `report.json` for the seed, registered IDs, failed filenames, calibration source and summary. Match the method and preprocessing run exactly.

```python
from pathlib import Path
import numpy as np

folder = Path("results/r2/keyboard/SIFT/ransac/matches")
masks = {}
for path in folder.glob("*.npz"):
    with np.load(path) as data:
        masks[int(data["image1"]), int(data["image2"])] = data["mask"]
# In R1's run_method, pass masks=masks to evaluate_all_pairs for this method.
```

`--compare` also writes `all_matches/`. It fits an eight-point matrix on all normalized matches, imposes essential singular values and uses non-RANSAC EPnP. Both pipelines retain geometry checks and robust bundle adjustment. This compares two fitting strategies including a solver change. Compare view coverage alongside error. A failed run has no meaningful reprojection error.

Optional independent annotations use one JSON file per object. Each landmark maps original filenames to [u, v] in upright original pixels. See `landmarks/keyboard.json` for two manually marked rim corners. With three or more registered marks, each is held out in turn, triangulated from the others and checked in original undistorted pixels. These checks are separate from the fitted processed-pixel errors. No annotations means a null result.

## Output for R3

Each `data/reconstruction/objects/<name>/` contains `point_cloud.npz` with N × 3 points, RGB in [0,1] and track IDs, `cameras.json`, `images/` and optional `masks/`. Camera coordinates are R @ X + t, with x right, y down and z forward. The camera center is -R.T @ t. Original-resolution images and intrinsics are exported together. Known or fitted distortion is removed from both images and masks. Photos with a fitted lens are written as JPEG. Unregistered views have no invented pose. R3 counts these attempts in views_total and skips them when rendering. One initial camera baseline is one scene unit. No absolute metric scale is implied.

The CLI archives previous R2 handoffs in a sibling `previous/` directory. A failed fit leaves no new cloud. Use a separate output root for experiments. With R3 installed from its branch, run

```bash
python -m reconstruction.surface run --data data/reconstruction/objects --out results/reconstruction/objects
```

For the higher-resolution keyboard experiment, keep the checked-in R1 files intact by using a separate results tree.

```bash
python -c "from reconstruction.r1.pipeline import run_pipeline; from run_r1 import load_config; run_pipeline('data/objects/keyboard','results/r2/highres/r1/keyboard',dict(load_config(),max_image_size=2200,sift_features=8000))"
python run_r2.py keyboard --results results/r2/highres --landmarks reconstruction/r2/landmarks --compare
```

This stage produces sparse feature geometry. Smooth surfaces, occlusion, highlights and repeated patterns can leave holes or wrong points. Review independent checks and mesh diagnostics before using a result as a model.
