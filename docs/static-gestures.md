# Static hand controls for the Python viewer

This standalone OpenCV demo uses MediaPipe hand landmarks and geometric pose rules. It runs offline after setup and does not record the camera feed. It shares the [V4 bundle](../gestures/README.md)'s `hand_landmarker.task` file. It runs independently of the V4 classifier and the 3D renderer.

## GUI handoff for the 3D viewer

**The OpenCV GUI is a prototype. The final layout is still open.** When merging the controls, give the 3D object most of the screen and keep the live gesture feedback and KPIs visible. A compact corner panel is enough. Users should be able to confirm a command and see its timing without opening a second window or a diagnostics menu.

| Keep visible | Source in the static demo |
| --- | --- |
| Camera preview with the hand skeleton | Draw `result.landmarks` over the frame that produced them. Scale both together. |
| Pose and shape match (%) | `result.pose` and `result.score * 100`. This measures geometric fit. |
| Active command and confirmation progress | `result.command` and `result.progress`. Show idle, confirming, active and reset release states. Show “Turn palm forward” when `result.turn_hand` is true. |
| Preview FPS | Measure the rate of new camera frames displayed. Count each frame once even if the viewer redraws faster. |
| Inference time (ms) | `result.inference_ms` for the latest frame. |
| Last response (ms) | Retain the last non-null `result.response_ms` until another command is confirmed. |
| Palm width (px) | Distance between landmarks 5 and 17 in the input image. Show a dash when no hand is tracked. |

**Merge check.** At the smallest supported window size, confirm the 3D object and all readouts are visible together. Hold a rotation, release it, then turn an open palm away. Verify that motion stops, the palm hint appears and the last response stays readable. Hold Three and verify exactly one reset until release.

## Run from the repository root

Open PowerShell in the checkout that contains `Run Gestures.cmd`. The model is already at `gestures/gesture_v4_bundle/hand_landmarker.task`. Leave it there so both demos can use it. The static demo needs only `gestures/requirements.txt` and its own local environment.

For the first setup on Windows with Python 3.13, run the following commands.

```powershell
py -3.13 -m venv .venv-static
$python = ".\.venv-static\Scripts\python.exe"
& $python -m pip install -r gestures/requirements.txt
& $python -m unittest discover -s tests -p test_static.py -v
& $python -m gestures.demo
```

After setup, double-click `Run Gestures.cmd` or use `.\.venv-static\Scripts\python.exe -m gestures.demo`. Press Q or Esc to exit. Use `--camera 1` to select a second camera or `--video "path\to\recording.mp4"` for local replay. The webcam preview is mirrored. Replay follows the file orientation.

The demo uses `opencv-contrib-python`. Avoid installing a second OpenCV distribution in the same environment. The team should choose one distribution for the merged viewer.

| Pose | How to hold it | Command | Behavior |
| --- | --- | --- | --- |
| Three2 | Thumb, index and middle up, ring and little fingers folded | `rotate_left` | Continuous |
| OK | Touch thumb to index, other three fingers up | `rotate_right` | Continuous |
| Open palm | Face the palm toward the camera and spread all five fingers | `zoom_in` | Continuous |
| Fist | Start with the palm facing the camera and curl the fingers. Keep the thumb and curled fingers visible | `zoom_out` | Continuous |
| Three | Index, middle and ring up, little finger folded, thumb tucked | `reset` | Once per hold |
| Rest | Lower your hand or show an unsupported pose | `no_command` | Stop |

Raise one hand, wrist below the knuckles, palm facing the lens. Keep the whole hand visible. Two raised hands pause control. The detector searches the whole frame. Measures use 3D distances relative to palm size, so a pose can be held on either side or at different distances. Moving the hand itself never steers the object. Lower your hand between commands, especially when curling the fingers to change poses.

**Zoom only.** If you see “Turn palm forward”, turn the inside of your hand toward the lens. Back-facing and strongly side-on poses stop zoom immediately. Turn back and hold again to resume. The recognizer estimates orientation from the wrist, index and little-finger knuckles, plus the handedness predicted from the same frame. It accepts roughly 45 degrees of tilt from straight on and requires at least 0.75 handedness confidence. This check cannot tell whether a forward-facing hand is touching a cheek.

Palm width shows the apparent size in input pixels, not depth. At 960 × 540, aim for at least 50 pixels to start. In a replay check using one Three2 frame at three scales, a 49-pixel palm tracked at left, center and right. A 33-pixel palm was missed on the right and a 22-pixel palm tracked intermittently. This is guidance for framing, not a fixed distance limit. Edge-on or poorly lit hands can still cause misses.

## Merge into the team application

Keep `gestures/__init__.py`, `gestures/data.py` and `gestures/static.py` together. Reuse one recognizer per camera stream. The caller owns capture, rendering and motion speed. The following function uses a caller-supplied iterator of OpenCV frames and a callback that accepts one command string.

```python
from gestures.static import Recognizer

def control_viewer(frames, apply_command):
    with Recognizer() as recognizer:
        try:
            for frame in frames:
                result = recognizer.process(frame)
                apply_command(result.command)
        finally:
            apply_command("no_command")
```

- Input is an unmodified BGR uint8 array, height × width × 3. Call once per fresh frame, in order. Use `time_s` only to pass monotonic seconds for recorded video. A new video needs a fresh instance.
- Drive the viewer from `command`. Use the current rotation or zoom direction and multiply speed by elapsed render time. Stop on `no_command`, camera errors or stale input over 300 ms. Consume `reset` once, even if rendering is faster than tracking. Never replay a queue of old movements.
- `pose` is the pose after orientation checks and before hold confirmation. `score` is a geometric match from 0 to 1, not a calibrated probability. A rejected zoom returns `turn_hand=True`, `no_command`, zero score and zero hold progress. `landmarks` is a 21 × 2 array of pixel coordinates or `None`. `progress` is the fraction of the hold completed.
- Rotation requires 160 ms of consistent evidence. Zoom requires 280 ms, or 750 ms if the zoom pose starts within 250 ms of an active rotation. This helps reject a briefly closed hand between gestures. Reset requires 750 ms. Release Three for at least 400 ms to rearm. Missing hands, out-of-frame landmarks and rejected poses immediately return `no_command`.
- For OK, the recognizer also checks whether the thumb and bent index finger meet in the camera image, relative to palm size. Keep the fingers upright for Three2. A hand tilted more than about 53 degrees from vertical is ignored, which helps distinguish a raised hand from one resting on a table.
- `inference_ms` measures preprocessing, tracking and pose classification. `response_ms` measures time from the first matching frame until confirmation, including processing of the confirming frame. It excludes capture and display lag. The dashboard retains the last confirmed response. Replay uses source timestamps for the hold. Preview FPS measures the application loop.

Pass a different model file with `Recognizer(model=...)` if the team moves the bundled hand landmarker. The reference display is in [gestures/demo.py](../gestures/demo.py). Call the recognizer directly in the merged viewer and draw the returned values in its UI.

## Checks on recorded footage

On 34 development clips, the version before the palm orientation check produced the intended output without other command types in 33 clips. One Three2 recording also triggered a brief zoom-out. After the orientation change, all ten zoom clips still produced the expected command and all nine idle clips stayed idle. In the same Three2 clip, a forward-facing fist at the start still caused a brief zoom-out. The recordings informed the rules. Use new participants for an independent live evaluation.
