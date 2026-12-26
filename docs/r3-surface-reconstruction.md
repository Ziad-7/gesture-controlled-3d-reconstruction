# R3 · Surface reconstruction and mesh quality

R3 turns R2's point cloud and camera poses (plus R1's photographs) into:

- a **cleaned point cloud** (`cleaned_point_cloud.ply`, with oriented normals and colours),
- an **exported mesh** that opens in any standalone viewer (`mesh.ply`, `mesh.obj`, `mesh.glb`),
- **side-by-side figures**: the original photo, the mesh rendered from the same camera, and an overlay,
- a **quality report** across all attempted objects, including failures: triangle counts, watertightness, holes, visible artifacts, and missing or distorted areas routed back to R1 or R2.

Code: [`reconstruction/surface/`](../reconstruction/surface). Tests: [`tests/reconstruction/test_surface.py`](../tests/reconstruction/test_surface.py).

## Quick start

```bash
pip install -r requirements.txt

# 1. Stand-in data until R1/R2 deliver real objects (same folder format)
python -m reconstruction.surface synthetic --out data/reconstruction/synthetic

# 2. Reconstruct every object folder and write the report
python -m reconstruction.surface run --data data/reconstruction/synthetic \
    --out results/reconstruction/synthetic

# Real objects: point --data at the R1/R2 hand-off folder
python -m reconstruction.surface run --data data/reconstruction/objects \
    --out results/reconstruction/objects

python -m pytest          # 14 tests, ~15 s
```

`python -m reconstruction.surface run --help` lists every setting. The settings used are saved to `settings.json` next to the results, so each run can be reproduced.

## Input contract (R1 + R2 → R3)

One folder per object:

```text
data/reconstruction/<set>/<object>/
├── point_cloud.ply   # R2: combined cloud, x y z [red green blue]  (.npz/.npy/.xyz also accepted)
├── cameras.json      # R2: intrinsics + poses of every view
├── images/           # R1: the photographs named in cameras.json
├── masks/            # optional: binary object masks with the same file names (.png)
└── depth/            # optional: stereo depth, <photo stem>.npz with `depth` (0 = unknown) and `K`; needed by `tsdf`
```

`cameras.json`:

```json
{
  "coordinate_system": {"convention": "opencv", "units": "arbitrary (SfM scale)", "up_axis": "+z"},
  "cameras": [
    {"image": "IMG_0001.jpg",
     "K": [[3000, 0, 2016], [0, 3000, 1512], [0, 0, 1]],
     "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 4],
     "width": 4032, "height": 3024,
     "dist": [0.01, -0.02, 0, 0, 0],
     "registered": true}
  ]
}
```

- **Convention (OpenCV):** `x_cam = R @ X_world + t`, pixel `~ K @ x_cam`. The camera looks along +z, x points right and y points down. A camera `center` may be given instead of `t`.
- **Scale:** any. Every R3 threshold is a multiple of the cloud's median point spacing, so SfM clouds with arbitrary scale work without tuning.
- `registered: false` marks views R2 could not register. They are kept for the report but ignored for geometry.
- `dist` is optional. When given, photos are undistorted before the side-by-side comparison.
- `masks/` is optional. When present, the report includes the silhouette IoU between the rendered mesh and the photographed object.

## Method

| Step | What it does | Why |
| --- | --- | --- |
| 1. Clean | remove duplicates → merge clumps (only when the 90th/10th percentile ratio of point gaps exceeds 10) → statistical outlier removal (k=20, 2σ) → keep large connected clusters (radius 4× spacing) → optional voxel down-sampling | removes stray triangulations and background fragments (table, wall). Matched features bunch up on texture (ratio 36 or more on the DTU scans, 3 to 6 on the synthetic objects). Unmerged, the clumps shrink the median spacing and the cluster step deletes sparse parts of the object |
| 2. Normals | PCA on k=16 neighbours. If the plane-fit residual exceeds 0.7× spacing (clean clouds sit at ~0.6), re-estimate with k=96 | at k=16, normals on the noisy test object were off by a median 49°; at k=96 by 13° |
| 3. Orientation | MST propagation inside smooth patches (Hoppe et al., 1992). Each patch is flipped by occlusion-aware **camera visibility** votes from R2's poses (coarse point z-buffer per view). `visibility_orientation` then settles the sign of every point from its own votes, smoothed over the surface, so one wrong MST edge at a sharp ridge can no longer flip everything behind it. Without cameras: MST propagation from an extreme point | orienting every point towards its nearest camera fails inside concave or genus-1 shapes. MST alone fails under noise (40% of normals flipped). The hybrid gave 0% flips on the clean, ring and one-sided objects |
| 4. Surface | **`poisson`** (default): Poisson reconstruction solved with an FFT on a 128³ grid, then marching cubes. **`sdf`**: signed distance to the k nearest tangent planes, then marching cubes, with voxels far from data left empty. **`tsdf`** (default for dense jobs in `workflow.py`): fuses the stereo depth maps directly, see below | Poisson always closes the surface (watertight) and smooths noise. SDF keeps missing data as holes instead of estimating it |
| 5. Post-process | drop pieces smaller than 5% of the largest, 5 Taubin smoothing iterations, optional trimming of unsupported faces (`--trim-factor`), optional cleanup after trimming (drop fragments, fill small holes, smooth borders), consistent outward winding, vertex colours from the cloud | |
| 6. Quality + flags | metrics below, artifact list, missing/distorted regions routed to R1 or R2 | |
| 7. Figures | a headless rasteriser (OpenCV) renders the mesh with each selected camera's own K, R, t next to the photo | no OpenGL needed, so it runs anywhere |

### Depth-map fusion (`tsdf`)

Every voxel is projected into every depth map (Curless & Levoy, 1996). The signed distance to the measured surface is truncated to a few voxels and averaged with the cosine of the viewing angle as weight.

- Photos that look through a voxel vote for empty space. Voxels outside the object mask of more than 25% of the photos are removed.
- Triangles only appear where all eight corners of a cell were measured near a surface, so unphotographed sides stay open.
- `--tsdf-gap` bridges unmeasured gaps up to about twice that many voxels wide. A voxel is bridged only if measured voxels lie on both sides of it along at least two lines, so open borders do not grow.
- `--fill-holes` closes the remaining holes with a short border. A hole whose centre lies outside the object masks (such as a scissor handle) is treated as real and kept.
- Without depth maps, or when they cover less than `--min-depth-coverage` of the pixels inside the object masks, the pipeline uses `poisson`. `surface_choice` in `result.json` records the coverage, the method and the reason.

Same depth maps and cloud, 256 grid, workflow settings. Chamfer is the mean distance to the DTU reference scan in mm (`python -m reconstruction.evaluation_dtu`), lower is better. IoU averages all photos (scan55: the four compared photos).

| Object | Depth coverage | Chamfer Poisson → TSDF | F at 1 mm | IoU | Holes |
| --- | --- | --- | --- | --- | --- |
| scan24 | 72% | 0.960 → **0.501** | 0.659 → 0.915 | 0.968 → 0.974 | 11 → 14 |
| scan40 | 83% | 0.827 → **0.610** | 0.728 → 0.866 | 0.977 → 0.974 | 6 → 8 |
| scan37 | 66% | not usable, cameras are about 5 mm off | – | 0.960 → 0.969 | 12 → 18 |
| scan55 (validation, run once) | 90% | 0.643 → **0.556** | 0.825 → 0.905 | 0.964 → 0.954 | 1 → 3 |
| keyboard | 20% | no reference scan | – | **0.898** → 0.798 | 4 → 12 |

On scan37 only TSDF keeps the scissor handles. The keyboard has too little depth, and Poisson spans its gaps better. To find the change-over, the same 3D patches were erased from the depth maps (at half resolution) and the cloud of two scans:

| Object | Coverage left | Chamfer Poisson | Chamfer TSDF | F at 1 mm Poisson / TSDF |
| --- | --- | --- | --- | --- |
| scan40 | 61% | 0.890 | 0.911 | 0.713 / 0.770 |
| scan24 | 54% | 1.039 | 0.845 | 0.672 / 0.824 |
| scan40 | 41% | 1.470 | 1.982 | 0.641 / 0.595 |
| scan24 | 35% | 1.564 | 1.896 | 0.593 / 0.618 |
| scan24 | 21% | 2.642 | 3.227 | 0.427 / 0.409 |
| scan40 | 24% | 2.943 | 3.384 | 0.390 / 0.363 |

The workflow therefore requires 50% coverage. A 352 grid improves chamfer by another 1 to 4% but doubles the triangles and needs about 2.3 GB of memory.

### Metrics (`quality.json`, `summary.csv`)

| Metric | Meaning |
| --- | --- |
| `triangles`, `vertices` | mesh size |
| `watertight` | every edge is shared by exactly two triangles |
| `holes`, `boundary_edges` | boundary loops in an open mesh |
| `components` | disconnected pieces (floating fragments) |
| `non_manifold_edges`, `degenerate_triangles`, `spike_edges` | topology and geometry defects |
| `accuracy` / `completeness` | mesh → nearest point and point → mesh distances (mean, median, p95), in point spacings |
| `precision`, `recall`, `fscore` | fraction within τ = 2× spacing (Knapitsch et al., 2017) |
| `unsupported_area_fraction` | mesh area more than 5× spacing from any point. This is surface the method **estimated** where there was no data |
| `silhouette_iou` | rendered mesh vs. object mask, averaged over the compared views (only when `masks/` exists) |
| `grade` | `good` / `fair` / `poor` from F-score and unsupported area, capped by topology (shredded surface) and silhouette IoU |

F-score only compares the mesh with the input points. On a noisy cloud, a mesh that traces every noisy point scores well, so the grade is also capped by hole count and silhouette IoU.

### Flags for R1 and R2 (`flags.json`, report tables)

| Type | Detected as |
| --- | --- |
| `missing` | mesh area with no input points nearby (filled in by Poisson) |
| `hole` | boundary loop of an open mesh |
| `distorted` | input points the mesh does not follow (more than τ away) |
| `noisy` | points whose neighbourhood is far from planar |

**Routing:** if fewer than 3 registered views see the region, it is a coverage problem and goes to **R1** ("photograph this side"). If enough views see it but the points are missing or bad, it is a matching or triangulation problem and goes to **R2**. Each flag lists the views that see the region. A camera counts as seeing a region if at least 20% of the region's samples are inside its image and facing it. There is no occlusion test, so this is an upper bound.

## Results on the synthetic stand-in set

Five objects in the exact input format: 24 views in two rings at 15° and 45° elevation, about 25k points, about 2% outliers. They include difficult and failing cases on purpose. Full report: [`results/reconstruction/synthetic/report.md`](../results/reconstruction/synthetic/report.md). Example mesh: [`results/reconstruction/synthetic/blob/mesh.glb`](../results/reconstruction/synthetic/blob/mesh.glb).

**Poisson (default):**

| Object | Case | Grade | Triangles | Watertight | F-score | Unsupported | Silhouette IoU | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blob | textured closed shape, full coverage | good | 37,588 | yes | 0.983 | 1.2% | 0.994 | R1: bottom never photographed |
| ring | torus (genus 1), thin parts | good | 35,764 | yes | 0.977 | 1.4% | 0.993 | R1: bottom never photographed |
| one_sided | cameras cover only ~150° | fair | 36,268 | yes | 0.859 | 18.5% | 0.972 | R1: back side (0 views) |
| noisy | noise ≈ 2.4× spacing, 20% outliers | fair | 28,864 | yes | 0.691 | 0.0% | 0.980 | R2: distorted + noisy (24 views) |
| too_sparse | 3 views, 300 points | **failed** | – | – | – | – | – | – |

**SDF (`--method sdf`)**, same data:

| Object | Grade | Triangles | Watertight | Holes | F-score | Silhouette IoU |
| --- | --- | --- | --- | --- | --- | --- |
| blob | good | 77,357 | no | 9 | 0.996 | 0.988 |
| ring | good | 70,604 | no | 8 | 0.995 | 0.985 |
| one_sided | good | 60,153 | no | 4 | 0.994 | 0.983 |
| noisy | **poor** | 94,404 | no | 278 | 0.853 | 0.873 |

How to read the comparison:

- On clean clouds SDF follows the points more closely (F ≈ 0.99), but it is never watertight: unphotographed regions stay open. Poisson is watertight and fills those regions, so the filled area shows up as "unsupported", most clearly on `one_sided` (18.5%).
- On the noisy cloud SDF traces the noise and shreds into 278 holes, while Poisson stays smooth (silhouette IoU 0.98 vs 0.87). **Poisson is the default** because R2's SfM clouds will be noisy and a watertight mesh is what the viewer needs. Use `--method sdf` when you need to see exactly which parts have no data.

### Why the difficult and failed cases broke down

- **too_sparse (failed):** only 3 of 24 views registered and 300 points were triangulated. Below 500 points R3 stops with *"R2 delivered too few 3D points: usually too few matches (texture-less, reflective or blurred photos) or most views failed to register."* Fix it upstream: more overlapping photos (R1) or more lenient matching (R2).
- **one_sided (fair):** the back of the object was never photographed. Poisson closes it with a smooth bulge (18.5% of the surface is unsupported) and the region is flagged for R1 with 0 views seeing it.
- **noisy (fair):** triangulation noise is about 2.4× the point spacing, so 47% of the points lie more than τ from any surface. The mesh is a smoothed average. It is flagged for R2 (check reprojection error and the RANSAC threshold).
- **blob / ring bottoms:** no camera is below 15° elevation, so the underside is estimated. A flat estimate is fine for objects resting on a table, but it is reported for R1 anyway.

## Viewing the mesh

`mesh.glb` opens in Windows 3D Viewer, Blender (File → Import → glTF 2.0) and online glTF viewers. `mesh.ply` and `cleaned_point_cloud.ply` open in MeshLab, CloudCompare and Blender. `mesh.obj` works almost everywhere (without vertex colours in some viewers).

## Settings (CLI flags)

| Flag | Default | Notes |
| --- | --- | --- |
| `--method` | `poisson` | `poisson`, `sdf` or `tsdf` (needs `depth/`) |
| `--resolution` | 128 | grid cells per axis. Mesh detail and run time grow with it (256 has 8× the cells of 128) |
| `--poisson-smoothing` | 1.5 | Gaussian smoothing of the normal field, in voxels |
| `--trim-factor` | off | delete faces farther than this many spacings from any point (gives an open mesh without estimated regions) |
| `--min-depth-coverage` | 0 (0.5 in `workflow.py`) | below this share of object pixels with a depth, `tsdf` becomes `poisson` |
| `--tsdf-truncation`, `--tsdf-smoothing`, `--tsdf-gap` | 3, 0.7, 0 | fusion band, smoothing and bridged gap, in voxels |
| `--fragment-fraction`, `--fill-holes`, `--border-iterations` | 0 (off) | cleanup after trimming: smallest piece kept (share of the largest), longest hole border to close (share of the object diagonal), border smoothing passes |
| `--texture`, `--texture-size` | off, 4096 | also write `mesh_textured.glb`: every face takes its pixels from the photo that sees it best, seams are levelled, and unseen faces keep the point colour. On in `reconstruction/workflow.py` for dense clouds |
| `--sor-k`, `--sor-std-ratio` | 20, 2.0 | statistical outlier removal |
| `--cluster-radius-factor`, `--min-cluster-fraction` | 4.0, 0.1 | background fragment removal |
| `--voxel-factor` | 0 (off) | down-sample very dense clouds |
| `--clump-ratio`, `--clump-merge-fraction` | 10, 0.01 | when to merge clumped points, and the cell size as a fraction of the object size (0 disables merging) |
| `--normal-k`, `--noisy-normal-k`, `--noisy-ratio` | 16, 96, 0.7 | adaptive normal neighbourhood |
| `--smoothing-iterations` | 5 | Taubin smoothing |
| `--tau-factor`, `--far-factor`, `--min-views` | 2, 5, 3 | quality tolerance, unsupported-area distance, R1/R2 routing |
| `--min-points` | 500 | below this the object is reported as failed |
| `--side-by-side-views` | 4 | number of photo comparisons per object |

## Limitations

- The pipeline cannot recover R2's unknown global scale. Metric results need a scale from R2 (e.g. from the independently marked landmarks).
- Visibility for flag routing is an upper bound (frustum and facing test, no occlusion).
- Poisson on a 128³ grid smooths features thinner than about 2 voxels. Raise `--resolution` for fine detail.
- The FFT solver works on the whole bounding box. Very elongated objects waste grid cells; down-sample or crop first.
