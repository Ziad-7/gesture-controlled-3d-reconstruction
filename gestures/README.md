# Gesture recognition and viewer controls

## Choose a demo

Run one demo at a time from a single checkout. Both use `gestures/gesture_v4_bundle/hand_landmarker.task`.

| Goal | Setup and entry point |
| --- | --- |
| Try the five static poses, command confirmation and live dashboard | [Static controls setup](../docs/static-gestures.md#run-from-the-repository-root), then `Run Gestures.cmd` |
| Try the trained ResNet-18 and landmark SVM classifier | [V4 setup](#run-the-v4-webcam-demo), then `gestures/project_gesture.py` |

For the static controls, use [`gestures.static.Recognizer`](../docs/static-gestures.md#merge-into-the-team-application) in the viewer.
The GUI is provisional. Keep the webcam preview, hand skeleton, command feedback and all
[live KPIs](../docs/static-gestures.md#gui-handoff-for-the-3d-viewer) visible in the merged viewer.
A small panel is enough. The viewer should own one camera stream and use one recognizer at a time.

## V4 hybrid bundle

V4 combines MediaPipe hand detection, ResNet-18 and
a landmark SVM. Validation accuracy was 69.77% and macro F1 was 73.32%.
V5 full ResNet fine tuning reached about 71.7% macro F1 in the available
training logs. Check its final history if later epochs improved.
V4 was selected on one validation participant. It has no independent test score.

## Run the V4 webcam demo

Open PowerShell in the repository root. The V4 bundle is included in the checkout.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r gestures\requirements-gesture.txt
.\.venv\Scripts\python.exe gestures\project_gesture.py
```

If Python 3.13 packages are unavailable, use Python 3.11 or 3.12 for the
virtual environment. Allow camera access in Windows. Press Q to quit.
For a second camera, add `--camera 1`.

The window shows the stable command and the raw label and score. Hold each
pose for a few seconds, then relax your hand. Check all six classes and note
unintended commands. Scores are not calibrated probabilities.

## Integrate V4 with the 3D viewer

The snippet below assumes `gestures/` is the working directory and is on the Python import path.
Keep `gesture_v4_bundle/` beside `project_gesture.py` and `gesture_fusion_v4.py`. Create the recognizer and stabilizer once.

```python
from project_gesture import GestureRecognizer, StableCommands

recognizer = GestureRecognizer("gesture_v4_bundle")
stabilizer = StableCommands(window=5, votes=4)

# In the webcam loop, using the original OpenCV BGR frame:
raw_label, score = recognizer.predict(frame)
command = stabilizer.update(raw_label)
# Pass command to the viewer's existing command handler.
# no_command leaves the view unchanged.

# On shutdown:
recognizer.close()
```

Map zoom_in, zoom_out, reset, rotate_left and rotate_right to the viewer
actions. Use frame time for continuous movement. Trigger reset once per stable
gesture. Keep no_command as a no-op. Record live latency and unintended commands
with new participants. The demo displays labels and does not render a 3D mesh.

The SVM was saved with scikit-learn 1.6.1, which is pinned in the requirements.
Load only this trusted bundle. The original V3 test set was already evaluated;
use new participants for an independent V4 test.
