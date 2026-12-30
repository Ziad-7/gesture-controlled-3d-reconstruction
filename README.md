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

For a UI, call this synchronous function in a worker process. It reports matching, geometry, dense and surface stages. The dense stage matches every object pixel between neighbouring photos and takes a few minutes for 36 views. Pass `dense=False` for a quick sparse preview. Each job gets a separate folder under `results/jobs/` and a `summary.json`. Use the returned local paths for the colored cloud, cameras and GLB. `textured_mesh` is a second GLB with the photographs mapped onto the surface. On failure show the stage and error. When meshing fails the cloud can still be available. A successful export can have a poor quality grade, so display the warnings as well.

The backend accepts named photo sets in `data/objects/` or DTU scans in `data/dtu/`. See [R1 matching](reconstruction/r1/README.md), [R2 calibration and geometry](reconstruction/r2/README.md), [R2 evaluation](reconstruction/r2/RESULTS.md) and [R3 surface reconstruction](docs/r3-surface-reconstruction.md). The [interactive viewer](#interactive-viewer) shows the results and can be controlled by hand.

## How it works

### From photos to a 3D mesh

The input is a set of 20–40 overlapping photographs taken from different positions around a stationary object. The reconstruction pipeline matches recognizable details across images and uses those matches to estimate where the camera was for each shot.

Triangulation places the matched details in 3D space, producing a point cloud. Surface reconstruction then turns the cloud into an approximate mesh. The exported mesh can be reused across viewing sessions.

### From webcam frames to controls

For the **live controls and KPI demo**, follow the [static gesture setup](docs/static-gestures.md#run-from-the-repository-root), then launch `Run Gestures.cmd`. It uses MediaPipe landmarks and pose rules. The [V4 hybrid demo](gestures/README.md#v4-hybrid-bundle) uses ResNet-18 and a landmark SVM. Both run from the same checkout and share one hand landmark model.

Both demos report commands without a 3D object. The [interactive viewer](#interactive-viewer) uses the static recognizer to move the mesh, and shows the [camera preview, skeleton and live KPIs](docs/static-gestures.md#gui-handoff-for-the-3d-viewer) in a compact card.

| Command | Viewer behavior |
| --- | --- |
| `rotate_left` | Turn the object left |
| `rotate_right` | Turn the object right |
| `zoom_in` | Move closer to the object |
| `zoom_out` | Move farther away |
| `reset` | Restore the initial view |
| `no_command` | Keep the current view unchanged |

## Repository structure

```text
gesture-controlled-3d-reconstruction/
├── reconstruction/    # Photos to mesh
│   ├── r1/            #   feature extraction and matching
│   ├── r2/            #   camera geometry and dense stereo
│   ├── surface/       #   R3: cleaning, meshing, texture and quality report
│   ├── workflow.py    #   the whole pipeline in one call
│   ├── calibrate_camera.py  # camera calibration from checkerboard photos
│   └── evaluation_dtu.py    # accuracy in mm against the DTU reference scans
├── gestures/          # Static controls, V4 hybrid demo and shared model bundle
├── app/               # Interactive 3D viewer with hand control
├── data/              # Object photos, camera info and dataset splits
├── results/           # Matches, meshes, metrics and figures
├── docs/              # Method notes, capture guide and gesture guide
├── figures/           # Final team GLBs and exporter
├── DUST_Presentation/ # Offline presentation and PowerPoint deck
├── tests/             # app/ and reconstruction/ tests, plus R2, workflow and gesture tests
├── run_r1.py, run_r2.py, download_dataset.py   # command-line entry points
├── Run Viewer.cmd     # Windows launcher: 3D viewer with hand control
├── Run Gestures.cmd   # Windows launcher: gesture demo without the 3D viewer
├── config.yaml        # Pipeline settings
├── requirements.txt   # Python dependencies
└── requirements-lock.txt   # exact tested versions, used by Run Viewer.cmd
```

## Surface reconstruction (R3)

`reconstruction/surface` turns R2's point cloud and camera poses into a cleaned point cloud, a mesh that opens in any 3D viewer (`.ply`, `.obj`, `.glb`), side-by-side photo/mesh figures and a quality report. The report covers triangle counts, watertightness, artifacts, and missing or distorted areas routed back to R1 and R2.

```bash
pip install -r requirements.txt
python -m reconstruction.surface synthetic --out data/reconstruction/synthetic   # stand-in data
python -m reconstruction.surface run --data data/reconstruction/synthetic --out results/reconstruction/synthetic
```

The input format, method, metrics and results are described in [docs/r3-surface-reconstruction.md](docs/r3-surface-reconstruction.md). The latest synthetic report is [results/reconstruction/synthetic/report.md](results/reconstruction/synthetic/report.md).

## Final project files

- [Technical report](docs/Report.pdf) and [demo video](docs/Demo_Video.mp4)
- [Team models](figures/) and [reconstruction library](results/models/)
- Run **Run Viewer.cmd** for the app or **Run Gestures.cmd** for gesture recognition.

## DUST presentation

Open [the live presentation](DUST_Presentation/index.html) in Chrome or Edge. See the [controls and setup](DUST_Presentation/README.md) or use the [PowerPoint deck](DUST_Presentation/PowerPoint/DUST-Cinematic-Meshy.pptx).

## Interactive viewer

### Create a model from photos

Start Orbit with **Run Viewer.cmd** or **python -m app**. The theme menu at the top right of Studio offers **Caliper** (charcoal and orange, the default), **Folio** (warm paper and rust), **Blueprint** (navy and cyan) and **Porcelain** (cool white and teal). Orbit remembers your choice on this computer.

Open **Team** to see the five sculptures fade in one by one. The turntable slows as each person reaches the front and speeds up between portraits. **Pause** and **Play** stop and resume both the reveal and the rotation. Drag the ring, use the left and right arrow keys, or select a member to bring them forward. **Inspect model** opens a draggable 3D close-up with that person's contribution. Choose **All five** or press **Esc** to return. The gallery reads finished meshes from `app/assets/team/busts/` and needs no personal photos or camera.

Click **Upload photos** and select JPEG or PNG files with Ctrl or Shift. Review the thumbnails, click to exclude or restore shots, then choose **Build model**. Processing stays on this computer. **Cancel build** or closing the viewer stops the active build.

For best results, take 20–40 overlapping photos of a stationary, textured object. Move around it at two heights, keep the same zoom and lighting, and leave a clear border around the centered subject. Automatic background removal works best on a plain, contrasting surface. Use original photos when possible. If the camera metadata is missing, the app starts with a 28 mm equivalent focal length estimate.

The viewer processes one photo at a time during feature extraction and shows elapsed time and pair counts. Up to 40 photos use a 2,200 px long edge and a target of 8,000 SIFT features. Larger sets use 1,600 px and 4,000 features for matching only. Every pair is still checked, so 81 photos require 3,240 comparisons. Keep the viewer open until the model appears.

Completed models open automatically and stay in the object list across launches. Each import has a separate folder in `results/uploads/` containing the point cloud, quality report and mesh. Staging files, including temporary photos, masks and feature matches, live under `results/uploads/.pending/`. The app clears them when a job ends and checks for interrupted jobs on startup. A file lock protects jobs running in other windows. Look inside `job-*/surface/` for `mesh.glb` and, when available, `mesh_textured.glb`. These files stay local and are ignored by Git. To remove an import, close the viewer and remove its corresponding `import-*` folder. Original photos are left untouched.

### Run the viewer

`app/` opens the R3 results in a 3D window. You can switch between objects, toggle layers (raw cloud, cleaned cloud, normals, mesh, flagged regions), draw the mesh with its photo texture, plain or as a support-distance heat map, read the quality metrics and flags next to the model, and orbit it with the mouse, the keyboard or gesture commands.

```bash
python -m app                                   # upload studio and saved models
python -m app --results results/models          # the eight finished models
python -m app --results results/jobs            # results of reconstruct(), newest first
python -m app --object figurine                 # open this object first
python -m app --gestures                        # control the view with your hand (webcam)
python -m app --listen 5005                     # also accept gesture commands over UDP
```

**Quick start on Windows** — Install 64-bit Python 3.12, 3.13 or 3.14, then double-click `Run Viewer.cmd`. The first run installs the tested package versions (`requirements-lock.txt`) into `.venv-viewer` if needed. The launcher plays `app/assets/dust_v2_pure_minimal.mp4` and opens Create. Press **Esc** to skip the intro. Create fades in once after the opening. Click the Orbit logo to return directly to Create. Press **M** to mute or restore the local sound effects.

On Create, drag the figurine to rotate it, click or scrub the chapter strip, or click the hand to cycle gestures. During a build, a separate illustration follows the active reconstruction stage. It shows keypoints on two views of the figurine, matched pairs, rays converging on 3D points, a depth scan and a surface forming from triangles. The counters and elapsed time refer to your photos.

Library lists the eight shared models in `results/models/` and saved imports. Press **F** to hide the side panels, **G** to enable the camera, or **Studio** to go back. The camera is off at launch by default. Older jobs in `results/jobs/` appear only if you explicitly select that folder.

Sample cards use local photos. The figurine and any DTU scans with source images open their shared models when available. The Shoes card opens the finished model in `results/models/shoes/` without a rebuild. You can also open it directly with `python -m app --object shoes`. The 50 source photos are bundled in `data/objects/shoes/`. After a successful build, click the photo or **Open model** to reopen the latest result, including after a restart. Choose **Review** to rebuild from the sample photos. A set without a model opens for review and waits for **Build model**.

For a projector, `--scale 1.5` enlarges all text and panels together (0.8 to 2, default 1).

Keys: ←/→ rotate, ↑/↓ zoom, R reset, Space auto-rotate, G hand control, 1–4 and 6 layers (raw, cleaned, normals, mesh, flags), 5 heat map, 7 photo texture, Tab next object, P screenshot (saved in `results/screenshots/`). The **?** button in the toolbar lists them. The top scale follows the camera bearing. Open **Details** beside Quality to expand the measurements and flag descriptions.

**Hand control** uses the static pose recognizer in [`gestures/static.py`](docs/static-gestures.md). A camera card shows the mirrored preview with the hand skeleton, the pose match, hold progress, camera FPS, inference time, last response and palm width. The object moves while you hold a pose and stops when you release it; reset fires once per hold. The camera runs in its own process (`app/gesture_control.py`), because Polyscope's draw loop leaves no time for a camera thread. Use `--camera 1` for a second camera or `--camera clip.mp4` to replay a recording. Nothing is recorded.

A separate recognizer can still drive the viewer over UDP. It sends one JSON message per prediction, for example `{"command": "rotate_left", "score": 0.93}`, or calls `app.commands.send_udp("rotate_left", 0.93, port=5005)`. The command names match the six gesture classes.

The GUI code is kept in `app/polyscope_viewer.py`. Data loading (`app/scene.py`), commands (`app/commands.py`) and colours (`app/theme.py`) have no GUI dependency, so the front end can be replaced without touching them.

## Evaluation

The reconstruction experiments will compare SIFT and ORB feature matching and measure the effect of RANSAC on reconstruction. Results will include reconstruction success on unseen objects, reprojection error, and mesh quality.

The [V4 validation results](gestures/README.md#v4-hybrid-bundle) measure classification accuracy and macro-F1. The [static controls replay checks](docs/static-gestures.md#checks-on-recorded-footage) measure which commands fired on development clips. The two evaluations use different data and metrics. Live tests with new participants should measure response time and unintended commands.

## Limitations

Reflective or textureless surfaces can make the same detail difficult to identify across photographs. Areas missing from the photos may appear as holes or estimated surfaces in the mesh. Gesture recognition can also be affected by lighting, clutter, and partially hidden hands.

Developed for CSE 353 · Computer Vision.
