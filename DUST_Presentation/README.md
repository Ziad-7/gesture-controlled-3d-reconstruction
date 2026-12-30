# DUST · Interactive presentation

Open **Launch.cmd** on Windows or **index.html** in a graphics-accelerated Chrome or Edge browser. To present on another computer, copy this folder. Keep the scripts and assets together. No server, network, camera permission or Python installation is needed to present. The optional live hand control on cue 35 asks for the webcam only when you start it.

Use **F** for fullscreen and **Space** to start the opening with sound. Each of the 38 cues settles and waits for you. Move the pointer to reveal the controls. For a silent rehearsal, press **M** before starting. The stage fits a 16:9 screen and letterboxes other aspect ratios.

| Control | Action |
| --- | --- |
| Space, → or Page Down | Advance one cue |
| ← or Page Up | Reverse one cue |
| R | Replay the current animation |
| C | Open the 14-chapter index. Click a chapter to jump to it |
| Home or End | Opening or closing |
| F or M | Toggle fullscreen or sound |
| Drag or wheel | Orbit or zoom the 3D scenes |
| 0 | Restore the camera and original window selection. Leave a lab, a camera or an enlarged photograph |
| ↑ ↓ or drag | Move the slider on the current cue |
| E | Open or close the lab on cues 15, 28, 32 and 33 |

## Hands-on controls

These controls fade in with the dock when the pointer moves. Leave the mouse still and every cue looks as it was designed. Advancing always works and resets what you changed.

| Cue | Try this |
| --- | --- |
| 02 | Click a photograph to bring it forward |
| 05 | Keep only the larger SIFT patterns |
| 10 | Tighten the ratio cutoff and compare how many matches fit the final geometry |
| 12 | Magnify the same detail in both photographs |
| 13 | Advance through the pinholes, camera close-up, calibrated pair and moving rays. Drag the close-up slider to vary K and press 0 to restore calibration |
| 14 | Drag between the four pose estimates |
| 15 | **E** shows camera placement with and without RANSAC |
| 16 | Move a point along the ray and watch it follow the epipolar line in view 32 |
| 17 | Move the pixel in view 32 and see how far the 3D point shifts |
| 20 | Click a camera to look through it, then slide between the projected landmarks and the photograph |
| 22, 23 | Sweep the depth plane. On cue 23 drag along the score curve |
| 25 | Change the truncation band and read single voxels |
| 26 | Move a surface through one cube. The corners change sign and the triangles follow |
| 28 | Rebuild the house from points to texture. **E** shows the 36 cameras. Click one to compare its photograph with the model |
| 29 | **T** removes the photo texture |
| 31 | Point at a landmark to name it |
| 32 | **E** opens the confusion matrix |
| 33 | **E** opens a hand in 3D, scored by the viewer's own rules. Drag to turn it |
| 35 | **L** controls the rabbit with your own hand. Video stays in the browser and stops on the next cue |
| 36 | Lengthen the zoom hold and count the remaining false triggers |

While looking through a camera, use **,** and **.** for the previous and next one.

## Cues left out of the talk

Five scenes are skipped: the DTU accuracy comparison, the missing crown, Why SIFT, digital zoom and the viewer screenshot. Nothing was deleted. To bring them back, remove their numbers from `skipped` at the top of story.js. The counter and chapter index update themselves.

## Moments to try during discussion

- **12 · One detail, two views** lets you choose a window corner in view 30. Follow that match through camera estimation and triangulation.
- **13 · Where does each ray start?** Space advances one step at a time without changing the slide number. Left reverses each move and R replays it. The slider simulates changing the pinhole relative to the virtual image plane. Only the calibrated values are used in the actual reconstruction. Once the two cameras return, view 30 stays fixed while view 32 moves with its ray. Slide 14 tests estimates against many matches.
- **14 · Which pose?** Use keys **1–4** to compare four estimates. Watch the second camera rotate and change position. Next advances to the supported pose. Replaying that cue repeats the comparison.
- **29 · Gallery** shows seven models with registered views and cleaned point counts. Click one or press **1–7** to open details in place. Drag to rotate, scroll to zoom and press **0** to see them all again. **H** switches between textures and surface support. Warm colors indicate a greater distance to the nearest cleaned point.
- **35 · Commands** lets you drive the rabbit with **1–5** or a click. The hand videos loop, with landmarks tracked in each frame. The original DUST viewer provides live webcam control.
- **37 · The team**. Press **B** or click the version name to choose a lineup. Select a person with **1–5** first to change only that figure. Drag a model to rotate, scroll to zoom, and press **0** to return. Marble portraits are Meshy Pro stills. Video reconstructions and colored Meshy Lite busts rotate. Selections last until reload.

**Presenter.md** gives a spoken walkthrough, technical caveats and suggested handoffs. The optional, locally generated **Preview.mp4** is a shortened linear recording of the renderer, with a separate sound mix. The portable ZIP contains the live version and notes. The recording and development files stay outside the ZIP.

## Technical provenance

- The opening and acquisition models use surface samples from scan65 and scan24. The 36 selected photographs are ordered by fitted elevation and azimuth, with expanded arcs and varied tilt to separate them on screen. The camera geometry chapter uses calibrated image planes. The original scanner sampled a partial arc around the house.
- The original R1 and R2 modules ran on the 36 selected views. DTU identifiers 30 and 32 are internal indices 22 and 23. This example illustrates two-view geometry. The complete run initialized with indices 19 and 20. The default SIFT orientation and descriptor come directly from OpenCV. The arrows illustrate gradients on a smoothed crop.
- Three examples of five-point hypotheses were regenerated from the actual view pair and evaluated using the project's geometric residual threshold. They illustrate the fit process, without claiming to be a recorded sequence of internal solver iterations. The final pose comes from the pipeline's robust essential matrix and positive-depth check. The baseline length is chosen for display. Refined extrinsics drive the subsequent triangulation.
- Of 165 accepted matches, 164 supply selectable two-view estimates within the displayed object region and error cutoff. The two-view error is measured in processed pixels. The third camera uses tracks shared with an additional view. Its initial displacement and the small point corrections illustrate refinement. The final poses, residual statistic and sparse cloud use the actual fitted solution.
- The depth profile uses the coarse view 30 patch centered at pixel (297,134), all 96 candidate depths, and the best two normalized correlations among four neighboring views. The plotted maximum precedes semi-global smoothing. The TSDF slice and marching-cubes cell are teaching diagrams. The surface, point and texture reveals use exported geometry, cleaned points and photo atlases.
- Each heatmap uses nearest cleaned-point distance in units of the object's point spacing. The independent DTU measurements come from the report. The skull comparison, timing of the false activation and viewer capture come from docs/Report.pdf.
- The five video loops come from personal/Hand_data. The app’s static recognizer measured the landmarks on the original footage at 30 fps. Each silent excerpt plays forward and back with a stabilized crop and a softened background. The response animation illustrates the command after the hold threshold. The separate failure timeline summarizes a different development clip. The team slide defaults to five Meshy Pro previews. Its optional models load from assets/figures. The Meshy 6 Lite edits are based on [Meshy](https://www.meshy.ai/) outputs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Three.js, Manrope and IBM Plex Mono are bundled with licenses.

- The hands-on layer is in interact.js. The epipolar and pixel shift demonstrations are computed live from the fitted cameras. The RANSAC comparison uses the early camera stage reported in reconstruction/r2/RESULTS.md. The confusion matrix is gestures/gesture_v4_bundle/val_confusion.csv. Accuracy values come from the report. The cue 36 slider estimates the outcome from the displayed event times. It is not a new recording.
- rules.js is a browser copy of the pose rules, palm check and hold timer in gestures/static.py. Live control uses the project's hand_landmarker.task with MediaPipe Tasks, bundled in assets/livehand.js under the Apache 2.0 license.

## Developer files

No rebuild is required. The presentation runs from the included assets. Rebuild the five Lite figures with `python figures/export.py` from the repository root. The hand video tools require the original private clips under `personal/Hand_data`. To regenerate the separate full-body option, pass the directory of full-body scan GLBs to `python DUST_Presentation/tools/team_video.py <directory>`. The private captures and scan workspaces are excluded from the repository. To regenerate the data, use the repository's original inputs and Python environment with NumPy, OpenCV, SciPy, trimesh, Pillow, PyMuPDF and MediaPipe. Run the following from the project root. Use a fresh work directory if inputs have changed.

```powershell
.venv\Scripts\python.exe -B DUST_Presentation\tools\reconstruct.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\pack.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\optics.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\views.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\museum.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\track_hands.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\clips.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\steady.py 0
```

The scripts write to DUST_Presentation/work and DUST_Presentation/assets. For browser checks, make playwright-core available to Node, use local Chrome, and run tools/stress.cjs or tools/live.cjs for the full-speed forward pass. Run tools/explore.cjs to check the hands-on controls. The hand clip and preview generators require FFmpeg. The preview generator writes work/full.mp4. All work files are optional for presentation.
