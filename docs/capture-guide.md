# Taking photos for the best 3D result

The software finds the same small details in many photos and works out where they are in space. Good photos matter more than any setting.

## 1. Measure your camera once

Phones only store a rough focal length. Measuring it removes a large source of error.

1. Run `python -m reconstruction.calibrate_camera --make-board board.pdf`, print it on A4, and tape it to something flat such as a glass or a hard book. The print scale does not matter. A bent board does.
2. Take 15 to 25 sharp photos of it. Hold the phone the same way up as you will for the object, with the same lens and zoom.
3. Keep the whole board in view. Put it in the middle, at every edge and in every corner of the photo. Tilt it about 30 to 45 degrees, in different directions.
4. Put these photos in their own folder and run `python -m reconstruction.calibrate_camera <object name> <folder>`. A poor set is refused with the reason, and nothing is saved.

Repeat this when you change phone, lens, zoom, photo size or portrait/landscape. One calibration fits one setting. Mixing settings for one object is not possible with a calibration.

## 2. Set the phone

- Use the main camera at **1x**. Do not zoom. Walk closer instead. Switch off automatic macro or lens switching.
- **Lock focus and exposure** (hold a finger on the object until the lock appears). Use Pro mode if you have it.
- Turn off portrait mode, filters and flash. Send the original files. Chat apps shrink photos and delete the camera data.

## 3. Prepare the scene

- Use soft, even light: a cloudy window or two lamps from different sides. Avoid hard shadows, including your own.
- Put the object on something with a busy pattern, such as a newspaper. The pattern helps locate the camera.
- **Do not move the object, the background or the lights.** Walk around the object. A turntable with a still background gives wrong cameras.

## 4. Walk around the object

- Take **40 to 80 photos**.
- Make full circles at **two or three heights**: near object level, about 30 degrees above, and about 60 degrees above.
- Take a photo about every 10 to 15 degrees, which is 24 to 36 per circle. Neighbouring photos should share at least 70% of what they show.
- Move sideways between photos. Turning on the spot gives no depth.
- Fill most of the frame, but keep the whole object and some background visible.
- For close-ups, move in gradually, with a few photos on the way.
- Hold still for each shot and delete blurred ones.

## 5. Difficult objects

- **Shiny or metal**: reflections move as you walk and look like false details. Use soft light, and dust the object with dry shampoo or talc if it can be cleaned.
- **Glass and clear plastic**: these do not work unless you cover them with a matte layer.
- **One plain colour**: add small, irregular bits of tape or chalk marks.
- **Thin parts** such as wires: take extra closer photos.
- **The underside** is missing unless it is photographed. Turning the object over means starting a separate set.

## Quick check

- [ ] Same lens, 1x zoom and same phone orientation in every photo
- [ ] Nothing moved
- [ ] Full circles at two or three heights
- [ ] Sharp, evenly lit, original files
