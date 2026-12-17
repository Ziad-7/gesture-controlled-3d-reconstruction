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
└── masks/            # optional: binary object masks with the same file names (.png)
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
| 1. Clean | remove duplicates → statistical outlier removal (k=20, 2σ) → keep large connected clusters (radius 4× spacing) → optional voxel down-sampling | removes stray triangulations and background fragments (table, wall) |
| 2. Normals | PCA on k=16 neighbours. If the plane-fit residual exceeds 0.7× spacing (clean clouds sit at ~0.6), re-estimate with k=96 | at k=16, normals on the noisy test object were off by a median 49°; at k=96 by 13° |
| 3. Orientation | MST propagation inside smooth patches (Hoppe et al., 1992). Each patch is flipped by occlusion-aware **camera visibility** votes from R2's poses (coarse point z-buffer per view). Without cameras: MST propagation from an extreme point | orienting every point towards its nearest camera fails inside concave or genus-1 shapes. MST alone fails under noise (40% of normals flipped). The hybrid gave 0% flips on the clean, ring and one-sided objects |
| 4. Surface | **`poisson`** (default): Poisson reconstruction solved with an FFT on a 128³ grid, then marching cubes. **`sdf`**: signed distance to the k nearest tangent planes, then marching cubes, with voxels far from data left empty | Poisson always closes the surface (watertight) and smooths noise. SDF keeps missing data as holes instead of estimating it |
| 5. Post-process | drop pieces smaller than 5% of the largest, 5 Taubin smoothing iterations, optional trimming of unsupported faces (`--trim-factor`), consistent outward winding, vertex colours from the cloud | |
| 6. Quality + flags | metrics below, artifact list, missing/distorted regions routed to R1 or R2 | |
| 7. Figures | a headless rasteriser (OpenCV) renders the mesh with each selected camera's own K, R, t next to the photo | no OpenGL needed, so it runs anywhere |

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
| `--method` | `poisson` | `poisson` or `sdf` |
| `--resolution` | 128 | grid cells per axis. Mesh detail and run time grow with it (256 has 8× the cells of 128) |
| `--poisson-smoothing` | 1.5 | Gaussian smoothing of the normal field, in voxels |
| `--trim-factor` | off | delete faces farther than this many spacings from any point (gives an open mesh without estimated regions) |
| `--sor-k`, `--sor-std-ratio` | 20, 2.0 | statistical outlier removal |
| `--cluster-radius-factor`, `--min-cluster-fraction` | 4.0, 0.1 | background fragment removal |
| `--voxel-factor` | 0 (off) | down-sample very dense clouds |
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
