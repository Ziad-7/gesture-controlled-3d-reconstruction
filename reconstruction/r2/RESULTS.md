# R2 integration run

The tests used Python 3.14, OpenCV 5.1, R1 at 9d35fff and R3 at 89dceee. Scan 24 is a development object. The local figurine and keyboard are exploratory captures. Neither is an unseen test score.

## R1 feedback

These are two-view geometric inliers over all ratio-test candidates, before track conflicts, visibility and object filtering. Each mask was checked against R1's original feature IDs.

| Object | Pairs | SIFT | ORB |
| --- | ---: | ---: | ---: |
| Keyboard at R1 defaults | 55 | 1,810 / 3,764 | 1,418 / 3,057 |
| Figurine | 2,080 | 40,412 / 98,402 | 43,819 / 97,995 |
| DTU scan 24 | 630 | 30,015 / 73,537 | 26,181 / 57,258 |

## Registered views

| Object | SIFT RANSAC | SIFT all matches | ORB RANSAC | ORB all matches |
| --- | ---: | ---: | ---: | ---: |
| Keyboard at R1 defaults | 11/11 | 0/11 | 3/11 | 0/11 |
| Figurine | 49/65 | 0/65 | 48/65 | 2/65 |
| DTU scan 24 | 36/36 | 0/36 | 36/36 | 2/36 |

Zero means no usable reconstruction passed the geometry checks. Two views alone can have low reprojection error while covering little of the scene. The all-match baseline changes the solver as described in the README.

## Handoff to R3

SIFT camera fitting uses all accepted scene tracks. The pixel errors below are medians over surviving observations at the processed resolution. The export column counts colored object points after silhouette checks. R3 was run with its default settings in a detached checkout.

| Object | Registered | Median px | Scene points | Export | After R3 cleaning | R3 grade |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Keyboard, 2200 px long edge | 11/11 | 0.243 | 1,676 | 1,459 | 665 | Poor |
| Figurine, 1200 px long edge | 49/65 | 0.437 | 2,598 | 1,527 | 1,232 | Poor |
| DTU scan 24, 1200 px long edge | 36/36 | 0.190 | 8,513 | 8,082 | 4,938 | Poor |

The default-resolution keyboard trial fell below R3's 500-point minimum after cleaning. Increasing feature resolution helped density but hurt independent geometric consistency. In the high-resolution run, manually marked left and right front rim corners had leave-one-view-out median errors of 71.2 and 13.7 original pixels. Rounded edges make these approximate landmarks. Check intrinsics, track drift and pose accuracy before using this cloud for measurements.

The figurine trial used all 65 photographs and locally estimated masks. Some segmentation errors remain around reflections, the background and thin arms. R3's current loader skips missing poses, so its own summary lists only the 49 registered views. The other 16 filenames are recorded by R2.

For DTU scan 24, a similarity alignment to reference cameras yielded a median center error of 0.589 reference units and median rotation error of 0.087 degrees. Reference poses were excluded from estimation. No independent manual landmarks were supplied for scan 24 or the figurine.

All three meshes had holes. These sparse landmarks are useful for pose and integration experiments. Denser surface observations, improved calibration and manually checked silhouettes are needed before claiming faithful mesh recovery.

