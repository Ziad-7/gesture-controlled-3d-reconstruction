# Gesture-Controlled 3D Reconstruction

A computer vision project for reconstructing a 3D object from photographs and exploring it with hand gestures captured by a webcam.

For example, a set of overlapping photos of a shoe provides the different views needed to estimate its shape. Once the mesh is built, the viewer will let you turn the shoe, zoom in on a detail, or return to the original view without touching the keyboard.

## Run the reconstruction backend

From the repository root, use Python 3.10+ and install `requirements.txt`. For the included keyboard example, run `python -m reconstruction.r2.keyboard_masks` once if masks are missing. Then run this Python code from the same directory.

```python
from reconstruction.workflow import reconstruct

result = reconstruct(
    "keyboard",
    config={"max_image_size": 2200, "sift_features": 8000},
    on_stage=print,
)
print(result["status"], result["cloud"], result["mesh"])
```

For a UI, call this synchronous function in a worker process. It reports matching, geometry and surface stages. Each job gets a separate folder under `results/jobs/` and a `summary.json`. Use the returned local paths for the colored cloud, cameras and GLB. On failure show the stage and error. When meshing fails the cloud can still be available. A successful export can have a poor quality grade, so display the warnings as well.

The backend accepts named photo sets in `data/objects/` or DTU scans in `data/dtu/`. See [R1 matching](reconstruction/r1/README.md), [R2 calibration and geometry](reconstruction/r2/README.md), [R2 evaluation](reconstruction/r2/RESULTS.md) and [R3 surface reconstruction](docs/r3-surface-reconstruction.md). The gesture classifier and interactive viewer still require integration.

## How it works

### From photos to a 3D mesh

The input is a set of 20–40 overlapping photographs taken from different positions around a stationary object. The reconstruction pipeline matches recognizable details across images and uses those matches to estimate where the camera was for each shot.

Triangulation places the matched details in 3D space, producing a point cloud. Surface reconstruction then turns the cloud into an approximate mesh. The exported mesh can be reused across viewing sessions.

### From webcam frames to controls

For the **live controls and KPI demo**, follow the [static gesture setup](docs/static-gestures.md#run-from-the-repository-root), then launch `Run Gestures.cmd`. It uses MediaPipe landmarks and pose rules. The [V4 hybrid demo](gestures/README.md#v4-hybrid-bundle) uses ResNet-18 and a landmark SVM. Both run from the same checkout and share one hand landmark model.

Both demos report commands for the viewer. The standalone GUI is provisional. Keep the [camera preview, skeleton and live KPIs](docs/static-gestures.md#gui-handoff-for-the-3d-viewer) visible in a compact panel when integrating the 3D viewer.

| Command | Viewer behavior |
| --- | --- |
| `rotate_left` | Turn the object left |
| `rotate_right` | Turn the object right |
| `zoom_in` | Move closer to the object |
| `zoom_out` | Move farther away |
| `reset` | Restore the initial view |
| `no_command` | Keep the current view unchanged |

## Proposed repository structure

```text
gesture-controlled-3d-reconstruction/
├── data/              # Object photos, gesture images, labels and dataset splits
├── reconstruction/    # Feature matching, camera geometry and mesh generation
├── gestures/          # Static controls, V4 hybrid demo and shared model bundle
├── Run Gestures.cmd   # Windows launcher for the static controls after setup
├── results/           # Reconstructed meshes, predictions, metrics and figures
├── app/               # Interactive 3D viewer and gesture controls
├── docs/              # Project documentation, report and presentation
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Surface reconstruction (R3)

`reconstruction/surface` turns R2's point cloud and camera poses into a cleaned point cloud, a mesh that opens in any 3D viewer (`.ply`, `.obj`, `.glb`), side-by-side photo/mesh figures and a quality report. The report covers triangle counts, watertightness, artifacts, and missing or distorted areas routed back to R1 and R2.

```bash
pip install -r requirements.txt
python -m reconstruction.surface synthetic --out data/reconstruction/synthetic   # stand-in data
python -m reconstruction.surface run --data data/reconstruction/synthetic --out results/reconstruction/synthetic
```

The input format, method, metrics and results are described in [docs/r3-surface-reconstruction.md](docs/r3-surface-reconstruction.md). The latest synthetic report is [results/reconstruction/synthetic/report.md](results/reconstruction/synthetic/report.md).

## Evaluation

The reconstruction experiments will compare SIFT and ORB feature matching and measure the effect of RANSAC on reconstruction. Results will include reconstruction success on unseen objects, reprojection error, and mesh quality.

The [V4 validation results](gestures/README.md#v4-hybrid-bundle) measure classification accuracy and macro-F1. The [static controls replay checks](docs/static-gestures.md#checks-on-recorded-footage) measure which commands fired on development clips. The two evaluations use different data and metrics. Live tests with new participants should measure response time and unintended commands.

## Limitations

Reflective or textureless surfaces can make the same detail difficult to identify across photographs. Areas missing from the photos may appear as holes or estimated surfaces in the mesh. Gesture recognition can also be affected by lighting, clutter, and partially hidden hands.

Developed for CSE 353 · Computer Vision.
