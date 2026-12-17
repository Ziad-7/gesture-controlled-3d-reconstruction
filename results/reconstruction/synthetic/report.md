# R3 surface reconstruction report

Objects attempted: **5**, meshed: **4**, failed: **1**. Method: `poisson`, grid resolution 128. Distances are in multiples of the median point spacing; tau = 2.0 x spacing.

| Object | Status | Grade | Points (raw → clean) | Triangles | Watertight | Holes | Pieces | F-score | Unsupported area | Silhouette IoU | Flags R1 / R2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blob | success | good | 25500 → 25014 | 37588 | yes | 0 | 1 | 0.983 | 1.2% | 0.994 | 1 / 0 |
| noisy | success | fair | 30000 → 25667 | 28864 | yes | 0 | 1 | 0.691 | 0.0% | 0.98 | 0 / 3 |
| one_sided | success | fair | 25500 → 25008 | 36268 | yes | 0 | 1 | 0.859 | 18.5% | 0.972 | 1 / 1 |
| ring | success | good | 25500 → 25013 | 35764 | yes | 0 | 1 | 0.977 | 1.4% | 0.993 | 1 / 0 |
| too_sparse | failed | – | 300 → 0 | – | – | – | – | – | – | – | 0 / 0 |

## blob

Grade **good**: 37588 triangles, 18796 vertices, watertight: yes, F-score 0.983 (precision 0.974, recall 0.993), accuracy median 0.91 / completeness median 0.67 spacings. Took 2.31 s.

Visible artifacts: none detected.

| For | Type | Size | Views seeing it | Action |
| --- | --- | --- | --- | --- |
| R1 | missing | 0.154 area | – | seen by only 0 view(s); photograph this side of the object |

![side_by_side_blob_view_000.png](blob/side_by_side_blob_view_000.png)
![side_by_side_blob_view_023.png](blob/side_by_side_blob_view_023.png)
![turntable.png](blob/turntable.png)

## noisy

Grade **fair**: 28864 triangles, 14434 vertices, watertight: yes, F-score 0.691 (precision 0.992, recall 0.530), accuracy median 0.87 / completeness median 1.87 spacings. Took 2.8 s.

Visible artifacts:
- 47% of points are farther than tau from the mesh (thin parts smoothed away or shape distorted)
- noisy point cloud: median plane-fit residual is 0.84x the point spacing

| For | Type | Size | Views seeing it | Action |
| --- | --- | --- | --- | --- |
| R2 | distorted | 6.25e+03 points | noisy_view_000, noisy_view_001, noisy_view_002, noisy_view_003, noisy_view_004, noisy_view_005 … | seen by 24 views but points disagree with the surface; check poses / triangulation for these views |
| R2 | distorted | 5.79e+03 points | noisy_view_000, noisy_view_001, noisy_view_002, noisy_view_003, noisy_view_004, noisy_view_005 … | seen by 24 views but points disagree with the surface; check poses / triangulation for these views |
| R2 | noisy | 4.95e+03 points | noisy_view_000, noisy_view_001, noisy_view_002, noisy_view_003, noisy_view_004, noisy_view_005 … | seen by 24 views but noisy triangulation; check reprojection error / RANSAC threshold for these views |

![side_by_side_noisy_view_000.png](noisy/side_by_side_noisy_view_000.png)
![side_by_side_noisy_view_023.png](noisy/side_by_side_noisy_view_023.png)
![turntable.png](noisy/turntable.png)

## one_sided

Grade **fair**: 36268 triangles, 18136 vertices, watertight: yes, F-score 0.859 (precision 0.771, recall 0.969), accuracy median 1.08 / completeness median 0.77 spacings. Took 2.36 s.

Visible artifacts:
- 18% of the surface is estimated without nearby points (bulges / filled-in regions)

| For | Type | Size | Views seeing it | Action |
| --- | --- | --- | --- | --- |
| R1 | missing | 2.26 area | – | seen by only 0 view(s); photograph this side of the object |
| R2 | distorted | 186 points | one_sided_view_002, one_sided_view_003, one_sided_view_004, one_sided_view_005 | seen by 4 views but points disagree with the surface; check poses / triangulation for these views |

![side_by_side_one_sided_view_000.png](one_sided/side_by_side_one_sided_view_000.png)
![side_by_side_one_sided_view_016.png](one_sided/side_by_side_one_sided_view_016.png)
![turntable.png](one_sided/turntable.png)

## ring

Grade **good**: 35764 triangles, 17882 vertices, watertight: yes, F-score 0.977 (precision 0.964, recall 0.990), accuracy median 0.93 / completeness median 0.67 spacings. Took 2.1 s.

Visible artifacts: none detected.

| For | Type | Size | Views seeing it | Action |
| --- | --- | --- | --- | --- |
| R1 | missing | 0.171 area | – | seen by only 0 view(s); photograph this side of the object |

![side_by_side_ring_view_000.png](ring/side_by_side_ring_view_000.png)
![side_by_side_ring_view_023.png](ring/side_by_side_ring_view_023.png)
![turntable.png](ring/turntable.png)

## too_sparse

**Failed** at stage `clean`: `ReconstructionError: too few points from R2: 300 < 500`

Why: R2 delivered too few 3D points: usually too few matches (texture-less, reflective or blurred photos) or most views failed to register.
