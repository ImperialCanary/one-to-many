# IMG_1826

## Video

- File: `IMG_1826.mov`, 55 MB, 47.8 s, audio yes
- Device: Apple iPhone 17 Pro Max, iOS 26.6.2, recorded 2026-12-12T17:33:41-0500
- Lens: iPhone 17 Pro Max back camera 6.765mm f/1.78; 35 mm-equivalent focal length in metadata: 24
- Stream: hvc1 [1920, 1080] rotated 90 deg (frames [1080, 1920]), 30.0 fps, 1433 frames, HLG (HDR), Dolby Vision
- Sharpness (Laplacian variance at 540 px short side): median 126.6, p10 38.1, p90 353.6
- Selected 96 frames (sharpest of every 15); median sharpness 214.4; 0 below the blur threshold of 30
- Blurry stretches (smoothed sharpness < 30): 31.4-31.6 s (min 26.0)
- Brightness: median 187.7, range 154.2-220.0; clipped highlights median 32.45%, max 63.82%

## Reconstruction (COLMAP)

- 1 model(s). Main model: 90 of 96 frames registered, mean reprojection error 0.833 px, 13199 points, mean track length 4.49
- Camera 1: SIMPLE_RADIAL 1080x1920, f = 1661 px; metadata implies 1222 px (ratio 1.36); **fixed**, not estimated (taken from the scan IMG_1823 (same phone, 1x zoom); left free, COLMAP found 1205 px and the model fitted the scan worse: 116 vs 189 agreeing points, 0.57% vs 0.34% residual)
- **Registered below the table top** (probably mis-registered; check the frames and drop them before training a splat if they show the table from above): 00838.jpg (27.9 s, 21% of the camera distance below), 00854.jpg (28.5 s, 20% of the camera distance below), 01028.jpg (34.3 s, 21% of the camera distance below), 00864.jpg (28.8 s, 16% of the camera distance below), 00884.jpg (29.5 s, 14% of the camera distance below)
- Unregistered stretches: 6.5-7.0 s, 14.4-14.9 s, 31.9-33.1 s, 34.6-35.1 s
- Time: extract 17 s, match 237 s, map 272 s

## Coverage

Turns around the object: 0.09. Elevation above the object centre: -16.0 to 47.8 deg. Camera pitch (looking down): median 13.1 deg, range -17.0 to 35.2 deg. Largest azimuth gap over all frames: 239.1 deg (between 48.6 and 287.7 deg). Up is the support-plane normal (the averaged camera tilt was 35.68 deg off it); azimuth 0 is where the first registered frame stood. The camera did not go around the object, so the centre (and with it elevation and azimuth) is only roughly fixed; pitch does not depend on it.

| Ring | Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |
|---|---|---|---|---|---|---|
| 1 | 0.4-47.7 | 90 | 8.9 (-16.0 to 47.8) | 13.1 | 1.0 | 239.1 deg |

| Elevation band | Frames | Largest azimuth gap |
|---|---|---|
| below centre (<0 deg) | 24 | 327.9 deg |
| low (0-20 deg) | 47 | 253.7 deg |
| mid (20-40 deg) | 18 | 307.0 deg |
| high (>40 deg) | 1 | 360.0 deg |

## Scene (model units)

- Support plane (table top): 1221 points; object centre 0.0933 above it (0.017 x the median camera distance)
- Object extents not estimated: the camera did not go around the object, so its centre is poorly fixed

## Files

- `contact.jpg`: 24 evenly spaced selected frames
- `coverage.png`: camera positions and which frames registered
- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)
- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model

## Review (AI-assisted, checked against the frames)

One agent reviewed every sheet and the full frames; a second checked each claim against the frames (32 confirmed, 4 refuted, 3 uncertain) and listed what the first missed. It is a draft: check the steps before using them as labels. Everything, with frame-by-frame evidence, is in `review.json`.

**Verdict: usable with caveats.** It is the same machine as the scan, unmoved, apparently unplugged and dry, and the clip ends in the scanned rest state. As a pilot source it gives: water tank out and in (vertical slides of the rear tank); portafilter lock (about 65-80 deg counterclockwise seen from above, about the group-head axis, 30.9-34.0 s, with registered held frames at 33.5 s); and the steam knob's axis and end state (back at O). For the knob, the opening direction is known only from the side label (counter-clockwise), not from the footage. The insertion slide is never visible: only a clockwise alignment turn is. The button presses and the knob's twisting cannot be measured. Footage is soft through 24.8-38.6 s, and the camera is handheld and moving, with no narration, at 30 fps. Portafilter removal (done off camera), drip tray, steam wand and separate knob open/close are missing. Re-shoot on a tripod with narration for the full nine-step source.

**Machine:** Unknown: no brand text legible in this video. None legible. Readable text is only: the factory note sticker on the top plate ('Note: the [power/hand] and [one cup/two cups] indicators are flashing when power on ... Release hot water (turn on the steam knob switch) can quickly cool down the coffee machine ... temperature of steam is 100C, the coffee extraction is 90.5C to 96C'; 01414.jpg 47.13 s, 00654.jpg 21.8 s), 'PRESSURE' on the gauge (00781.jpg), and button icons power/hand (left), one cup/two cups (middle), steam (right) (01080.jpg, 01142.jpg). The side-panel pictogram label is too blurred to read (00091.jpg, 01414.jpg).

### Steps (after the check)

| # | Time (s) | Step | Part | Motion | Direction and axis | Ends seen / held | Hand hides axis | Quality |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.8-7.5 | Remove the water tank: lift it straight up out of the rear bay and set it upright on the table | water_tank | slide | Vertical slide up along the axis of the D-shaped rear bay, about the tank's full height. Still seated at 6.13 s, top well above the top plate at 6.5 s, then carried and set upright on the table beside the rear of the machine by 7.47 s. Filmed from the machine's right side near the back. | both / briefly | n/a | usable |
| 2 | 9.3-9.8 | Take the lid off the water tank (tank standing on the table) | water_tank_lid | lift | Lifted up off the tank top and carried out of frame; the tank stays on the table | start only / briefly | n/a | poor |
| 3 | 11.6-12.3 | Put the lid back on the water tank | water_tank_lid | place | Brought in from the right edge and lowered straight down onto the tank top | end only / briefly | n/a | poor |
| 4 | 13.4-18.7 | Put the water tank back: lower it into the rear bay and press it home | water_tank | slide | Lifted from the table back to the machine (13.4-14.2 s), lowered straight down into the rear bay along its vertical axis (about 14.2-14.9 s), then pressed down and nudged toward the body (15.0-18.4 s). Filmed from the right side. | both / briefly | n/a | usable |
| 5 | 23.0-26.3 | Pick up the portafilter from the table and bring it up under the group head | portafilter | lift | Free transport, no joint motion. Lifted from the table front-left of the machine and raised under the group head; at 24.47 s the basket is just below the collar with the handle pointing at the viewer (slightly right), and it stays forward until about 26.3 s while the camera moves in to a top-down view. | both / yes | n/a | usable |
| 6 | 26.3-30.9 | Turn the portafilter under the group head from the front to the left (insert position) | portafilter | turn | About the vertical group-head axis while held under the group head. The handle goes from pointing at the viewer (26.03 s) to the viewer's left: about 11 deg at 26.97 s, 25 deg at 27.20 s, 30 deg at 27.93 s, 50 deg at 28.47 s and 68 deg at 28.80 s (image estimates). This is clockwise seen from above, the unlock direction. Held at about 65-70 deg left from 28.8 to 30.9 s. The upward slide into the group head that must happen here is never visible. | both / yes | no | poor |
| 7 | 30.9-34.0 | Lock the portafilter: turn the handle from the left to the front | portafilter | turn | About the vertical group-head axis, counterclockwise seen from above (left to right seen from the front). The handle goes from about 65 deg left (30.87 s) through about 20 deg left (31.13 s) to forward, about 10 deg right of the image vertical (31.90 s): roughly 65-80 deg in total (image estimate, using the tape and grate as reference). The turn itself is about 31.0-31.6 s. | both / yes | no | usable |
| 8 | 35.3-35.9 | Press the one/two-cup (brew) button | button_espresso | press | Thumb pushes into the sloped control panel, normal to it; middle of the three buttons (one cup/two cups icon) | both / briefly | yes | poor |
| 9 | 35.9-36.6 | Press the power button | button_power | press | Thumb pushes into the panel, normal to it; left button (power/hand icon) | both / briefly | yes | poor |
| 10 | 36.6-37.6 | Press the one/two-cup button again (repeat) | button_espresso | press | Thumb back over the middle button, pressing into the panel. By 37.2 s the tip is just above the middle button and the right (steam) button is hidden under the thumb. | both / briefly | yes | poor |
| 11 | 37.9-46.9 | Turn the steam knob, then leave it at the O (off) mark | steam_knob | turn | About the knob's horizontal axis, normal to the right side panel, above the steam wand. The knob has a white dot on its face, and an O (off) mark is printed on the panel at its front side. The side label (legible in IMG_1823 01506) says it opens counter-clockwise, facing the knob, to the maximum and is turned back to stop. The fingers cover the dot throughout 40.4-46.6 s, so the intermediate direction and range cannot be read. After release the dot sits at O (47.13 s), as in the scan, so the net rotation is about zero. | end only / no | yes | poor |

### Protocol

| Rule | Status | Evidence |
|---|---|---|
| Machine not moved between the scan and the step video | met | Drip tray on the same table seam with the same stains around it; tape in the same place (00012.jpg 0.4 s vs IMG_1823 00000.jpg 0.0 s). Recorded about 45 s after the scan ended. |
| Moving parts in the scanned rest state at the start (portafilter locked in, tank and drip tray in, wand parked) | partly | Tank, drip tray and wand as scanned (00012.jpg, 00091.jpg), but the portafilter lies on the table at 0.4 s (00012.jpg) while it was locked in at both ends of the scan (IMG_1823 00000.jpg, 01656.jpg). |
| About nine shared steps, each one part plus a swing, slide or turn | not met | Machine manipulations: tank out and in (4.8-7.4, 13.4-18.7 s), portafilter insert and lock (23.0-34.0 s), three button touches (35.3-37.6 s), steam knob (37.9-46.9 s), plus an extra lid off/on (9.3-12.3 s). Missing: remove portafilter, pull drip tray, swing steam wand, separate open and close of the steam knob. |
| Every motion dry with the machine off | met | Plug appears loose on the floor (2.27 s, 00068.jpg); tank empty (00311.jpg 10.37 s); basket empty (00012.jpg); no water or coffee. |
| Tripod at about chest height, 30-45 deg off the front | not met | Handheld: front (0.4 s), right side near the back (3-18.7 s), straight down over the group head (23-34 s, 00926.jpg), down on the panel (35-38 s), front-right at knob height (40-47 s); report pitch 6-54 deg. |
| 60 fps | not met | 30.0 fps, 1433 frames (report.md). |
| Focus and exposure locked | cannot tell | Brightness 154-220 (median 188), but the scene changes constantly with the moving camera, so locking cannot be judged. |
| Camera still within each step | not met | Camera moves during the tank lift (5.0-6.8 s), tank seating (16.2-17.0 s), lock turn (pans 31.0-31.6 s) and knob grip (38.0-40.6 s). |
| Narrate each step | not met | No speech in the transcript (speech_s 0). |
| Each motion slow and complete | partly | Tank out/in and the lock turn are complete, but the lift (6.3-6.8 s), lowering (14.2-14.8 s) and lock turn (31.0-31.6 s) each take about 0.5-0.6 s. Knob completeness and button presses cannot tell. |
| Pause about a second at start and end positions | partly | Portafilter held about 2.7 s at the insert position (28.2-30.9 s) and 2.3 s locked (31.7-34.0 s); hand rests on the seated tank about 1 s (5.2-6.2 s). Buttons about 0.5 s each; no clear pauses on the knob. |
| Hand off the hinge or axis | partly | Portafilter held by the handle (00838.jpg, 00957.jpg), but the fingers pinch over the steam knob face (01302.jpg, 01350.jpg) and the thumb covers each button (01064.jpg, 01080.jpg). |
| Part and what it attaches to both in frame | partly | Tank with the rear bay (00449.jpg) and knob with the side panel (01250.jpg) are in frame. During insert and lock the group head is hidden by the gauge housing and cut off at the top (00926.jpg, 00957.jpg). The lid leaves the frame (9.5-9.8 s). |
| Scale reference left on the counter (scan rule, still in place) | met | Yellow inch tape measure in front of the machine at 0.4 s (00012.jpg), 21.8 s (00654.jpg), 34.6 s (01039.jpg), 47.7 s (01430.jpg). |
| Hand labels and end-position photos | n/a | Done later; not part of this video. |

### Problems and fixes

- **major** (Whole video; especially 5.0-6.8, 16.2-17.0, 31.0-31.6, 38.0-40.6 s; unregistered 6.5-7.0, 31.9-33.1, 38.1-38.6 s): Handheld camera moves through every step and changes viewpoint per step (right side near the back for the tank, straight down for the portafilter, front-right for the knob). There is no fixed view for measuring motion, and COLMAP drops frames during the key motions. *Fix:* Re-shoot on a tripod at chest height, 30-45 deg off the front. Keep it still during each step and move it only between steps when a part (e.g. the rear tank) is out of view.
- **major** (Whole video): No narration, so step boundaries and intent (which button, open vs close of the knob) must be guessed. *Fix:* Say 'Step N: <part>, <motion>' before each step.
- **major** (0.0-23.0 s (on the table at 0.4 s, 00012.jpg); scan IMG_1823 0.0 s and 55.2 s show it locked in): The portafilter was taken out off camera between the scan and this video. The video therefore starts from a state that is not in the scan, and the 'remove the portafilter (turn then slide)' step is missing. *Fix:* Start each step video with every part as scanned (portafilter locked in) and film its removal (turn left, then slide down) before reinserting it.
- **major** (37.9-46.9 s): The steam knob turn cannot be measured. The fingers pinch over the face, no pointer is visible, there are about 6 s of twisting and regripping with no clear start or end, and open and close are not separated. *Fix:* Put a small tape mark on the knob rim. Turn once slowly with the fingertips on the knurled edge, pause, and narrate 'open'. Film closing as a separate step, keeping the knob face and mark visible.
- **major** (23.0-34.0 s (00926.jpg, 00957.jpg)): The portafilter insertion is hidden. From the top-down view the gauge housing covers the group head, so the upward slide and the lugs cannot be seen. There is an extra front-to-left swing before locking, and the group head is cut off at the top during the lock. *Fix:* Film the group head from the front-side at group-head height with the whole handle and group head in frame. Insert at the open-padlock mark, pause, then turn to the closed-padlock mark.
- **major** (Whole video): Too few shared steps: drip tray pull, steam wand swing, portafilter removal and separate steam knob open/close are missing, and an off-list lid removal was added. *Fix:* Record the full nine-step shared list in a fixed order, one part and one motion per step.
- **minor** (6.3-6.8, 14.2-14.8, 31.0-31.6 s (blur 31.4-31.6 s)): 30 fps with fast motions: the tank lift, the tank lowering and the lock turn each take about 0.5-0.6 s (about 15-18 frames), with blur in the lock turn. *Fix:* Record at 60 fps and spread each motion over 2-3 s.
- **minor** (35.3-37.6 s): Button presses are ambiguous. The thumb hops middle, left, middle (and maybe right) within about 2.3 s, and no press travel or light change is visible (the machine is unplugged). *Fix:* Press one named button once, hold it about 1 s, and narrate which button.
- **minor** (9.3-9.8, 11.6-12.3 s): Extra off-machine manipulation: the tank lid is removed and refitted on the table, and the lid leaves the frame. *Fix:* Skip it, or film it as its own narrated step with the lid kept in frame.
- **minor** (Whole video): Strong specular highlights on the stainless body and white table in HDR (clipped highlights median 32%, max 64%) can hurt tracking and splat matching. *Fix:* Use soft diffuse light, turn off HDR video, and lock exposure and focus (AE/AF lock) before recording.

### Corrected by the check

- Blur is limited to 31.4-31.6 s (the only blur cited in setting, step 6 and problems). **Correction:** Soft footage covers the whole portafilter and control-panel section (about 24.8-38.6 s) and the camera move to the knob (39.8-40.6 s). The report's smoothed <30 rule catches only the worst 0.2 s.
- Step 5 motion is 'slide' (insert), with start and end both visible and held. **Correction:** Split into a lift (pick up and bring under the group head) and a turn (about 65-70 deg clockwise from above, front to left, the unlock direction). Record the upward slide as not observed.
- Step 10: no pointer is visible; the knob face shows only a small steam icon and a patterned bezel. **Correction:** The knob has a dot pointer and an O (off) mark. After release the dot sits at O, as in the scan, so the end angle is known. Only the start angle and the twisting in between are hidden.
- Problem fix for the knob: put a small tape mark on the knob rim. **Correction:** Instead, grip the knurled side so the dot and the O stay visible, and film 'open' (counter-clockwise to max) and 'close' (back to O) as two narrated steps.

### Added by the check

- **major** (47.1-47.8 s end state; 40.4-46.6 s dot covered by fingers; scan 37.1, 50.2, 50.9 s): The steam knob has a pointer: a white dot on its face, with a printed O (off) mark on the side panel at its front side. After release the dot sits at O (01414), the same as in the scan (IMG_1823 01114, 01526), so the knob step ends closed with a known end angle. The side label, legible in the scan (IMG_1823 01506), says the knob opens counter-clockwise to the maximum and is turned back to stop. The review says there is no pointer, that direction is unknowable, and asks for a tape mark.
- **minor** (24.8-38.6 s; 39.8-40.6 s): Footage is soft through the whole portafilter and control-panel section, not just 31.4-31.6 s. Per-frame sharpness is mostly 28-120 (clip median 127), and even the best frame of each half second is around 54-110. It is also soft while the camera moves to the knob. This weakens measurement of the lock turn and the buttons.
- **minor** (35.9-36.6 s): Power on this machine is a push button (left button, power icon; side label: 'Press the [power] button to preheat'). The shared step 'turn on the power (turn)' therefore maps to a press here; the review does not flag this for cross-machine matching.
- **minor** (26.5-28.8 s and 31.0-31.6 s): The portafilter sequence holds two opposite turns: about 65-70 deg clockwise from above (front to left, the unlock direction, to align the lugs), then about 65-80 deg counterclockwise (lock). The first was filed as an 'insert (slide)' step, but the upward slide is never visible. Automatic segmentation or labels could confuse the two turns.
- **minor** (34.27 s): Registered pose of 01028 is an outlier (dist 6.57, elev -3.4, az 209.8, against about 0.7-0.8 for neighbours at 33.5 and 34.6 s). It drives the report's 134.9 deg azimuth gap and should not be used for measuring the locked state.
- **minor** (42.7 s): While regripping the knob, the index and middle fingers come right next to the steam wand's black grip. The wand does not visibly move, but 'never touched' is not certain.
- **minor** (47.1-47.8 s): The clip ends in the scanned rest state (tank in, portafilter locked forward, knob at O, wand parked, tray in). This is useful as an end-of-clip consistency check against the splat; the review notes it only for the portafilter.
- **minor** (17:32:56-17:33:41): Files IMG_1824 and IMG_1825 were taken in the 45 s between the scan and this clip and are not in captures/. They may show the off-camera portafilter removal or the required tape measurements and are worth retrieving.
