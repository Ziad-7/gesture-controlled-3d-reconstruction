# Accuracy against the DTU reference scans

The F-score in the surface report compares a mesh with our own points, so it cannot see an error both share.
This tool compares the result with the structured-light scan of the real object, in millimetres.

    python -m reconstruction.evaluation_dtu --download 24 37 40 55     # once, about 70 MB per scan
    python -m reconstruction.evaluation_dtu results/jobs/<job> --save
    python -m reconstruction.evaluation_dtu <object folder> --mesh other/mesh.ply --icp

`--download` reads only the needed files out of the official DTU archives and stores them in `data/dtu/reference/`
(not in Git). `--save` writes `<job>_dtu_accuracy.json` beside the job folder. One scan takes 10 to 25 seconds.

## Columns

| Column | Meaning |
|---|---|
| acc | mean distance from our surface to the scan, mm |
| comp | mean distance from the scan to our surface, mm |
| chamfer | mean of the two |
| P, R, F at 1 and 2 mm | share of our samples near the scan, share of the scan near ours, and their harmonic mean |
| >20 | share of distances of 20 mm or more, left out of the means |
| judged | share of our samples inside the space the scanner observed |
| cam mm | mean camera-centre error after alignment |

## Method

1. **Alignment.** Our frame has no real size. One scale, rotation and shift is fitted from our camera centres to the DTU
   ones. `world_mat` is already in DTU millimetres: the scan projects onto the photos with it. The scan is not used in
   the fit, so camera error stays in the result.
2. **Samples.** The cloud is thinned to one point per 0.2 mm voxel. The mesh is sampled uniformly, one point per
   0.2 x 0.2 mm of area, up to 4 million.
3. **Region.** As in the DTU code, accuracy uses only points inside the official ObsMask, and completeness only scan points
   above the official table plane.
4. **Outliers.** As in the DTU code, distances of 20 mm or more leave the means. They still count as failures in P, R and F,
   so a missing part cannot hide.

`--icp` adds rows measured after moving the result rigidly onto the scan. The move comes from the cloud and is applied to
both shapes. A large gain means the shape is good and the cameras are off. It is a diagnosis, not the accuracy.

## Baseline (dense jobs, 25 December 2026)

    scan    shape     acc   comp  chamfer    F@1    F@2  cam mm
    scan24  cloud   0.481  0.900    0.691  0.838  0.977    0.66
    scan24  mesh    1.273  1.631    1.452  0.471  0.787    0.66
    scan37  cloud   4.872  5.878    5.375  0.103  0.193    1.81
    scan37  mesh    5.065  7.249    6.157  0.065  0.154    1.81
    scan40  cloud   0.525  0.985    0.755  0.776  0.974    0.70
    scan40  mesh    0.779  0.942    0.860  0.720  0.933    0.70
    scan55  cloud   0.444  0.886    0.665  0.863  0.985    0.78
    scan55  mesh    0.554  0.696    0.625  0.837  0.976    0.78   (validation: do not tune on it)

After `--icp`:

    scan    shape         acc   comp  chamfer    F@1    F@2
    scan24  cloud_icp   0.433  0.865    0.649  0.860  0.978
    scan24  mesh_icp    1.290  1.596    1.443  0.475  0.788
    scan37  cloud_icp   0.781  0.954    0.867  0.763  0.928
    scan37  mesh_icp    1.264  1.846    1.555  0.548  0.757
    scan40  cloud_icp   0.333  0.879    0.606  0.888  0.975
    scan40  mesh_icp    0.741  0.978    0.860  0.751  0.935
    scan55  cloud_icp   0.310  0.752    0.531  0.948  0.987
    scan55  mesh_icp    0.444  0.569    0.507  0.898  0.978

On scan37 the shape is mostly right but sits about 5 mm away. Our camera positions and orientations disagree there (rotations
share a 0.39 degree offset, against 0.05 to 0.08 on scans 24 and 40), and the alignment carries that to the object.

On scans 24, 37 and 40 the mesh is less accurate than the cloud it was built from.

## Limits

- Do not quote these beside published DTU results. Masks, plane and cut-off are the official ones, but our cameras are
  estimated instead of given, these jobs use 36 photos, and the thinning and mesh sampling are our own.
- Completeness of a cloud includes the gaps between its points, so compare clouds with clouds and meshes with meshes.
- Table and unseen sides are judged only as far as the DTU mask and plane allow. The scan has holes of its own.
