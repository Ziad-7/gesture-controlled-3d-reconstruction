# R1 - Feature Extraction and Matching

R1 prepares object photographs, extracts SIFT and ORB features, matches them across viewpoints and exports corresponding pixel coordinates for R2.

## 1. Installation

Run all commands from the repository root.

```bash
pip install -r requirements.txt
```

## 2. Dataset

R1 supports the DTU Multi-View Stereo dataset and custom photographs.
Download the five selected DTU scans locally.

```bash
python download_dataset.py
```

Git excludes the downloaded photos, masks and camera archives. Each teammate needs a local copy under `data/dtu/<scan>/`.

### Sources

- [DTU Multi-View Stereo dataset](https://roboimagedata.compute.dtu.dk/?page_id=36)
- [Hugging Face mirror used by the download script](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu)

Jensen et al., *Large Scale Multi-view Stereopsis Evaluation*, CVPR 2014.

### Dataset splits

| Split | Objects |
|---|---|
| Development | scan24, scan37, scan40 |
| Validation | scan55 |
| Test | scan65 |

The keyboard is an additional development example outside the formal DTU splits.

## 3. Execution

Start with a single scan. Choose one command per run.

```bash
python run_r1.py scan24
python run_r1.py development
python run_r1.py validation
python run_r1.py test
python run_r1.py dtu
python run_r1.py keyboard
python run_r1.py all
```

Both `dtu` and `all` include the test scan. Use `development` while tuning.
The `all` command also processes custom objects.

## 4. Implementation

| File | Responsibility |
|---|---|
| preprocessing.py | Image loading, view selection, resizing and masks |
| features.py | SIFT and ORB feature extraction |
| matching.py | KNN matching and Lowe's ratio test |
| visualization.py | Keypoint and match visualizations |
| evaluation.py | Matching statistics and inlier evaluation |
| pipeline.py | Pipeline execution and exporting results |

## 5. Configuration

Parameters are stored in `config.yaml`.

| Parameter | Default |
|---|---|
| max_image_size | 1200 |
| apply_contrast_enhancement | false |
| apply_denoising | false |
| sift_features | 3000 |
| orb_features | 3000 |
| sift_ratio_threshold | 0.75 |
| orb_ratio_threshold | 0.75 |
| max_display_matches | 50 |
| use_masks | true |
| max_views | 36 |

Set `max_views` to zero to process all available DTU views.
SIFT uses Euclidean distance and ORB uses Hamming distance.
Both use brute-force KNN matching with k=2 followed by Lowe's ratio test.

## 6. Output files

Each object has its own folder under `results/r1/<object_name>/`.

- `images.json` records image metadata and camera IDs.
- `comparison.csv` contains matching statistics for each pair.
- `SIFT/features/` and `ORB/features/` contain coordinates and descriptors.
- `SIFT/matches/` and `ORB/matches/` contain correspondences.
- `visualizations/` contains keypoint and match comparisons.

Use the current images.json and comparison.csv to identify active views and pairs.
Rerunning with fewer views can leave older NPZ files in the output folder.

## 7. R2 integration

### Loading matched coordinates

```python
import numpy as np

path = "results/r1/scan24/SIFT/matches/0_1.npz"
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

### Match file format

| Variable | Shape | Description |
|---|---|---|
| image1 | Scalar | First local image ID |
| image2 | Scalar | Second local image ID |
| points1 | (N, 2) | First image coordinates |
| points2 | (N, 2) | Second image coordinates |
| query_indices | (N,) | First image feature IDs |
| train_indices | (N,) | Second image feature IDs |
| distances | (N,) | Descriptor distances |

N is the number of matches surviving the ratio test.
Keep corresponding rows aligned during geometric verification.

### Loading camera information

Run this after the previous example in the same Python session.

```python
import json
import numpy as np

with open("results/r1/scan24/images.json", "r") as file:
    images = json.load(file)

camera_id1 = images[image1]["camera_id"]
camera_id2 = images[image2]["camera_id"]

cameras = np.load("data/dtu/scan24/cameras.npz")
P1 = cameras["world_mat_" + str(camera_id1)]
P2 = cameras["world_mat_" + str(camera_id2)]
cameras.close()
```

View selection changes local IDs. Always look up original DTU camera IDs in images.json.

### Coordinate system

Coordinates are (x, y) in processed pixels. The origin is the top-left corner.
The x-axis points right and the y-axis points down.

The default settings resize DTU images from 1600 × 1200 to 1200 × 900.
Use the scale_x and scale_y values in images.json when adjusting camera intrinsics or projection matrices to the processed resolution.

The example loads raw 4 × 4 world matrices from the archive. Check the dataset conventions before using them for projection. Use reference poses to evaluate independently estimated camera poses.

## 8. RANSAC integration

R1 exports matches after the ratio test. R2 handles geometric verification, camera pose estimation and triangulation.

Return one binary inlier mask per object, image pair and feature method.
Preserve the original match order. A value of 1 marks an inlier and 0 marks an outlier.

## 9. Preliminary results

Scan 24 with 36 selected views and object masks.

| Metric | SIFT | ORB |
|---|---|---|
| Detected features | 102385 | 107808 |
| Image pairs | 630 | 630 |
| Accepted matches | 73537 | 57258 |

Geometric verification results are pending R2 integration.
