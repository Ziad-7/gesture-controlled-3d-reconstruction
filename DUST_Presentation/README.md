# DUST · Interactive presentation

Open **Launch.cmd** on Windows or **index.html** in a graphics-accelerated Chrome or Edge browser. To present on another computer, copy this folder or extract the optional **DUST-Live.zip**. Keep the scripts and assets together. No server, network, camera permission or Python installation is needed to present.

Use **F** for fullscreen and **Space** to start the opening with sound. Each of the 43 cues settles and waits for you. Move the pointer to reveal the controls. For a silent rehearsal, press **M** before starting. The stage fits a 16:9 screen and letterboxes other aspect ratios.

| Control | Action |
| --- | --- |
| Space, → or Page Down | Advance one cue |
| ← or Page Up | Reverse one cue |
| R | Replay the current animation |
| C | Open the 15-chapter index. Click a chapter to jump to it |
| Home or End | Opening or closing |
| F or M | Toggle fullscreen or sound |
| Drag or wheel | Orbit or zoom the 3D scenes |
| 0 | Restore the camera and original window selection |

## Moments to try during discussion

- **12 · One detail, two views** lets you choose a window corner in view 30. Follow that match through camera estimation and triangulation.
- **13 · Where is camera two?** View 30 is fixed. The dashed frustum is a placeholder for view 32. Advance to extend the rays and test an estimate.
- **14 · Which pose?** Use keys **1–4** to compare four estimates. Watch the second camera rotate and change position. Next advances to the supported pose. Replaying that cue repeats the comparison.
- **29 · Gallery** shows seven models with registered views and cleaned point counts. Click one or press **1–7** to open details in place. Drag to rotate, scroll to zoom and press **0** to see them all again. **H** switches between textures and surface support. Warm colors indicate a greater distance to the nearest cleaned point.
- **39 · Commands** lets you drive the rabbit with **1–5** or a click. The hand videos loop, with landmarks tracked in each frame. The original DUST viewer provides live webcam control.
- **42 · The team**. Click a Meshy Pro preview or press **1–5**. Scroll to zoom. Click again or press **0** to return.

**Presenter.md** gives a spoken walkthrough, technical caveats and suggested handoffs. The optional, locally generated **Preview.mp4** is a shortened linear recording of the renderer, with a separate sound mix. The portable ZIP contains the live version and notes. The recording and development files stay outside the ZIP.

## Technical provenance

- The opening and acquisition models use surface samples from scan65 and scan24. The 36 selected photographs are ordered by fitted elevation and azimuth, with expanded arcs and varied tilt to separate them on screen. The camera geometry chapter uses calibrated image planes. The original scanner sampled a partial arc around the house.
- The original R1 and R2 modules ran on the 36 selected views. DTU identifiers 30 and 32 are internal indices 22 and 23. This example illustrates two-view geometry. The complete run initialized with indices 19 and 20. The default SIFT orientation and descriptor come directly from OpenCV. The arrows illustrate gradients on a smoothed crop.
- Three examples of five-point hypotheses were regenerated from the actual view pair and evaluated using the project's geometric residual threshold. They illustrate the fit process, without claiming to be a recorded sequence of internal solver iterations. The final pose comes from the pipeline's robust essential matrix and positive-depth check. The baseline length is chosen for display. Refined extrinsics drive the subsequent triangulation.
- Of 165 accepted matches, 164 supply selectable two-view estimates within the displayed object region and error cutoff. The two-view error is measured in processed pixels. The third camera uses tracks shared with an additional view. Its initial displacement and the small point corrections illustrate refinement. The final poses, residual statistic and sparse cloud use the actual fitted solution.
- The depth profile uses the coarse view 30 patch centered at pixel (297,134), all 96 candidate depths, and the best two normalized correlations among four neighboring views. The plotted maximum precedes semi-global smoothing. The TSDF slice and marching-cubes cell are teaching diagrams. The surface, point and texture reveals use exported geometry, cleaned points and photo atlases.
- Each heatmap uses nearest cleaned-point distance in units of the object's point spacing. The independent DTU measurements come from the report. The skull comparison, timing of the false activation and viewer capture come from SUBMISSION/Report.pdf.
- The five video loops come from personal/Hand_data. The app’s static recognizer measured the landmarks on the original footage at 30 fps. Each silent excerpt plays forward and back with a stabilized crop and a softened background. The response animation illustrates the command after the hold threshold. The separate failure timeline summarizes a different development clip. The five team images are Meshy Pro previews. The rotatable Meshy 6 Lite busts are available in the application. Three.js, Manrope and IBM Plex Mono are bundled with licenses.

## Developer files

No rebuild is required. To regenerate the data, use the repository's original inputs and Python environment with NumPy, OpenCV, SciPy, trimesh, Pillow, PyMuPDF and MediaPipe. Run the following from the project root. Use a fresh work directory if inputs have changed.

```powershell
.venv\Scripts\python.exe -B DUST_Presentation\tools\reconstruct.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\pack.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\optics.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\museum.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\track_hands.py
.venv\Scripts\python.exe -B DUST_Presentation\tools\clips.py
```

The scripts write to DUST_Presentation/work and DUST_Presentation/assets. For browser checks, make playwright-core available to Node, use local Chrome, and run tools/stress.cjs or tools/live.cjs for the full-speed forward pass. The hand clip and preview generators require FFmpeg. The preview generator writes work/full.mp4. All work files are optional for presentation.
