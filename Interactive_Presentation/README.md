# Interactive presentation

A 12-slide companion to the [DUST presentation](../DUST_Presentation/README.md). Double-click **Presentation.html** to open it in Chrome or Edge. It works offline. Keep `hand-control.js` beside it for the optional webcam control.

| Control | Action |
| --- | --- |
| Arrows, Space, Page Up or Page Down | Change slide |
| Drag or wheel on a model | Turn or zoom |
| F or N | Full screen or speaker notes |
| 1–5, held | Hand poses on the Hands slide |

The 3D models are simplified copies of `results/models`. The triangle counts shown are for the full models.

## Source

`source/` holds the page, scripts and checks. It is a record of how the file was made, not a one-step build: `prep.py`, `build.mjs` and the browser checks use absolute paths and local job results, slide pictures and test photographs that are not in this repository. `parity.mjs` compares the JavaScript pose rules with `gestures/static.py`.
