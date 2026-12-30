# DUST · Speaker notes

Use the numbers in the top right to find each cue. Press C to jump to a chapter. The words below are prompts. Pause on the images and let the audience follow the same feature.

## Hands-on moments

Move the mouse to reveal the controls. The README lists all of them. If time is short, use these three.

- **Cue 16 · Depth along the ray.** “View 30 cannot tell where on this ray the point sits. Watch what view 32 sees when I move it.” The point slides along the epipolar line.
- **Cue 28 · Stand in a camera.** Press **E**, click a camera and slide from photograph to model. “If the camera were wrong, the picture would jump.”
- **Cue 35 · Your own hand.** Press **L** and allow the webcam. Test this on the presentation computer first. Press **L** again for the recordings.

## 01–04 · From the skull to the house

“Look at the missing piece on top of this skull. We’ll come back to it when we test what the reconstruction actually recovered.”

The house gives us 36 views of a stationary subject. Watch the stepped gable. We keep the camera intrinsics consistent with the resize from 1,600 × 1,200 to 1,200 × 900. We convert to grayscale and resize the binary mask with nearest-neighbor interpolation.

## 05–09 · Find the same window

Point to a corner of the upper window. SIFT assigns an orientation using local brightness gradients. Its descriptor collects eight orientation bins in each of 16 cells.

“Would you trust a match if the runner-up looked almost identical?” Compare the two nearest L2 distances. The first ratio is about 0.998. The second is about 0.610, below our 0.75 cutoff. A repeated pattern can still pass.

## 10–15 · Estimate the camera pose

**11 · Where is the 3D point?** “We’ve found the same detail in two pictures. Where in space is the point that produced these two pixels?” The drifting dot is a guess.

**12 · Choose a point.** Let someone click a window corner. “Ideally the two viewing rays meet at the point we want. What do we need to draw those rays?”

**13 · Pause at each step.** Press Space once for each move.

1. “Each red rectangle is a virtual image plane. The four lines meet at the pinhole, the camera’s optical center.”
2. “Let’s zoom into view 30. Moving the pinhole relative to this plane changes how a pixel maps to a direction. Watch the numbers in K.” Drag the slider. “The focal lengths are in pixels. The principal point is where the optical axis meets the plane, measured from the upper left.” Press **0** to restore calibration.
3. “Now each camera knows its own viewing direction. K alone can’t tell us where the other camera is.”
4. “Keep an eye on the second ray. Its pixel hasn’t changed, but the whole camera has moved. One match leaves many possible poses. Let’s test each pose against many different points.”

**14–15 · The essential matrix and RANSAC.** Each match describes its own scene point. RANSAC checks whether many matches support the same relative geometry.

- **Check consistency.** For a proposed pose, the two rays for a match and the line between the camera centers should lie in one plane. In the second image, this predicts a line near the observed feature. The orange line changes as the second camera moves.
- **Several estimates.** “For calibrated views, a sample of five matches can propose several essential matrices. We score a proposed geometry by checking whether the other matches fall close enough to their predicted lines.” On cue 14 press **1, 2, 3, 4** or let the next animation compare them. The examples have 10, 26, 84 and 165 supporting matches out of 271.
- **Recover the pose.** “We decompose the essential matrix and choose the configuration that puts the reconstructed points in front of both cameras. Here the relative rotation is about 24.9°. We know the direction between camera centers. We still need an external measurement to express the separation in millimeters.”

For a technical follow-up, E = [t]×R with normalized camera coordinates. In the first camera frame the second camera center is −Rᵀt. Multiplying all point positions and the baseline by the same positive scale preserves their projections.

## 16–21 · From rays to a map

One pixel leaves the distance along its ray unknown. The second observation gives another ray. Because measurements contain noise, the rays can miss. DUST triangulates in homogeneous coordinates and checks positive depth, parallax and reprojection error. The two displayed pixel errors respond to the chosen point.

Once landmarks exist, PnP can place a new camera using 3D-to-2D correspondences. The pipeline requires at least eight mapped landmarks. Bundle adjustment jointly refines poses and points. The median processed-image residual is 0.191 px. The run registered 36 views and exported 8,085 sparse landmarks after object filtering.

**Transition.** “Look at where the points are missing. How do we recover the spaces between corners?”

## 22–28 · Recover the surface

Each depth plane predicts where a small patch should appear in neighboring photographs. On cue 23 the peak shows strong local support for plane 43. Similar windows can create other peaks. Semi-global matching favors consistent depths nearby. We refine the result with 9 × 9 windows and require support from two additional views.

The house has about 72% reliable depth coverage. TSDF fusion combines signed distance observations in a voxel grid. Marching cubes connects zero crossings to form triangles. The dancer has about 38% coverage. Below 50%, the pipeline uses Poisson reconstruction on oriented points. A smooth filled gap can still lack evidence. Return to the house and watch the camera colors replace clay.

## 29–30 · Results and surface support

Cue 29 shows all seven reconstructions together. Click one or use **1–7** to inspect it, then **0** to return. Use **H** to inspect how far mesh vertices lie from their nearest cleaned points. Across the seven objects the pipeline registered 252 of 256 views. All four missed views were on the dancer.

On cue 30 return to the skull. “Remember the opening?” Even with all 36 views registered, low texture on the crown made depth ambiguous. The warm edges show where the surface has little support.

The next points belong to scenes that are now skipped. Keep them for questions.

- **Scissors.** The mesh agrees well with its own points. An independent reference exposes an alignment problem. The final mean bidirectional distance is 2.40 mm and the F-score at 1 mm is 0.17. The other three measured objects are between 0.50 and 0.60 mm.
- **Skull.** We have no independent millimeter figure for this scan.
- **Keyboard.** SIFT and ORB retained 48% and 46% geometric inliers in the initial comparison. Their camera coverage differed sharply, with 11 and 3 views respectively.
- **Dancer.** Digital zoom changed effective focal length in 60 of 65 views. Correcting calibration and refining the pipeline raised registration from 49 to 61 views. Reflections and masking remain difficult.

## 31–36 · From a hand to a command

The 21 landmarks let us compare finger reach, contact and palm orientation relative to the hand. Explain the two experiments separately.

The trained hybrid uses 25% ResNet-18 and 75% landmark SVM scores. It reached 69.8% accuracy and 73.3% macro-F1 on 397 images from one validation participant.

The viewer uses geometric rules. Its threshold of 0.65 measures pose fit. Zoom also requires a palm facing the camera. A continuous hold confirms the command. On cue 35 try **3** to turn, **1** to zoom and **5** to reset. Each video shows a recorded command with its measured landmarks. The original viewer runs live recognition.

“An intermediate pose can look exactly like a deliberate command.” In one development clip a fist triggered 12 unwanted zoom frames before rotation. The improved controller passed 33 of 34 development clips. Independent users are the next test.

Camera acquisition runs separately from rendering. Recognition took about 18 ms per received frame. Median confirmation responses on replay were about 191 ms for rotation, 325 ms for zoom and 798 ms for reset. These exclude capture and display delay.

## 37–38 · Team and close

Press 1–5 to introduce each member. Press B for the team archive, or select a member and press B to change only their figure. Press 0 to return. The marble portraits are Meshy Pro stills. Switch to the full-body video reconstructions or colored Meshy Lite busts to rotate them. The video reconstructions combine measured geometry with fitted surfaces. If you want a live demonstration, switch to the original viewer here and ask someone to find the same window using hand controls. Advance once more to close.
