# R1 - Feature Extraction and Matching

This module prepares object photographs, extracts local features,
matches them across different viewpoints and exports the corresponding
pixel coordinates for 3D reconstruction.

## Installation

Install the dependencies from the repository root.

```bash
pip install -r requirements.txt
```

## Running R1

Place the photographs of each object in a separate directory
inside data/objects/.

To process the keyboard dataset, run

```bash
python run_r1.py keyboard
```

To process all available objects, run

```bash
python run_r1.py all
```

## Implementation

| File | Responsibility |
|------|----------------|
| preprocessing.py | Image loading, resizing and grayscale conversion |
| features.py | SIFT and ORB feature extraction |
| matching.py | KNN matching and Lowe's ratio test |
| visualization.py | Keypoint and match visualization |
| evaluation.py | Matching statistics and inlier evaluation |
| pipeline.py | Pipeline execution and exporting results |

## Configuration

Parameters can be modified in config.yaml.

| Parameter | Default |
|-----------|---------|
| Maximum image dimension | 1200 pixels |
| SIFT feature limit | 3000 |
| ORB feature limit | 3000 |
| SIFT ratio threshold | 0.75 |
| ORB ratio threshold | 0.75 |
| Contrast enhancement | Disabled |
| Denoising | Disabled |

SIFT descriptors are matched using Euclidean distance.
ORB descriptors are matched using Hamming distance.

Both methods use KNN matching with k=2 followed by Lowe's ratio test.

## Output Files

Results are saved under results/r1/<object_name>/.

- images.json contains image IDs, filenames and resize factors.
- comparison.csv contains matching statistics.
- SIFT/features/ contains SIFT coordinates and descriptors.
- SIFT/matches/ contains SIFT correspondences.
- ORB/features/ contains ORB coordinates and descriptors.
- ORB/matches/ contains ORB correspondences.
- visualizations/ contains keypoint and matching comparisons.

## Loading Results for R2

Image IDs are zero-based and follow the ordering recorded in
images.json. Always check this file before selecting an image pair.

For example, the current keyboard dataset assigns IDs 5 and 6
to 4.jpeg and 5.jpeg respectively.

```python
import numpy as np

path = "results/r1/keyboard/SIFT/matches/5_6.npz"

data = np.load(path)

image1 = int(data["image1"])
image2 = int(data["image2"])

points1 = data["points1"]
points2 = data["points2"]

query_indices = data["query_indices"]
train_indices = data["train_indices"]

distances = data["distances"]

data.close()
```

## Match File Format

| Variable | Shape | Description |
|----------|-------|-------------|
| image1 | Scalar | First image ID |
| image2 | Scalar | Second image ID |
| points1 | (N, 2) | Coordinates in the first image |
| points2 | (N, 2) | Coordinates in the second image |
| query_indices | (N,) | Feature IDs in the first image |
| train_indices | (N,) | Feature IDs in the second image |
| distances | (N,) | Descriptor distances |

N represents the number of matches surviving the ratio test.

Row i in points1 corresponds to row i in points2.
The ordering must be preserved during geometric verification.

## Coordinate System

Coordinates are stored as (x, y) in pixels using the processed
image resolution.

The origin is the top-left corner.

The positive x-axis points right.
The positive y-axis points downward.

Original dimensions, processed dimensions and resize factors
are available in images.json.

Camera metadata is available in data/objects/camera_info.json.

Camera intrinsics must be adjusted to the processed image
resolution and orientation before reconstruction.

## RANSAC Integration

R1 exports matches after Lowe's ratio test.

R2 is responsible for geometric verification using RANSAC,
camera pose estimation and triangulation.

For the SIFT and ORB comparison, R2 should return one binary
inlier mask per image pair and feature extraction method.

Each mask must preserve the original match ordering.

- 1 indicates an inlier.
- 0 indicates an outlier.

## Development Dataset Results

The current keyboard dataset contains 11 photographs
and 55 unique image pairs.

| Metric | SIFT | ORB |
|--------|------|-----|
| Detected features | 18959 | 33000 |
| Accepted matches | 3764 | 3057 |
| Match retention rate | 4.02% | 1.85% |

Final geometric verification results are pending R2 integration.
