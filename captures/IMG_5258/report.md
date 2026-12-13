# IMG_5258

## Video

- File: `IMG_5258.mov`, 41 MB, 37.5 s, audio yes
- Device: Apple iPhone 14 Pro Max, iOS 27.2.1, recorded 2026-12-12T15:15:54-0800
- Lens: iPhone 14 Pro Max back triple camera 6.86mm f/1.78; 35 mm-equivalent focal length in metadata: 24
- Stream: hvc1 [1920, 1080] rotated 90 deg (frames [1080, 1920]), 30.0 fps, 1124 frames, HLG (HDR), Dolby Vision
- Sharpness (Laplacian variance at 540 px short side): median 664.0, p10 442.4, p90 954.9
- Selected 75 frames (sharpest of every 15); median sharpness 791.9; 0 below the blur threshold of 30
- Blurry stretches (smoothed sharpness < 30): none
- Brightness: median 160.8, range 142.4-172.3; clipped highlights median 27.26%, max 37.68%

## Reconstruction (COLMAP)

- 1 model(s). Main model: 75 of 75 frames registered, mean reprojection error 0.772 px, 15559 points, mean track length 6.48
- Camera 1: SIMPLE_RADIAL 1080x1920, f = 1675 px; metadata implies 1222 px (ratio 1.37)
- Unregistered stretches: none
- Time: extract 66 s, match 240 s, map 81 s

## Coverage

Turns around the object: 0.11. Elevation above the object centre: 33.3 to 48.3 deg. Camera pitch (looking down): median 40.1 deg, range 36.2 to 47.5 deg. Largest azimuth gap over all frames: 220.5 deg (between 89.1 and 309.6 deg). Up is the support-plane normal (the averaged camera tilt was 28.23 deg off it); azimuth 0 is where the first registered frame stood. The camera did not go around the object, so the centre (and with it elevation and azimuth) is only roughly fixed; pitch does not depend on it.

| Ring | Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |
|---|---|---|---|---|---|---|
| 1 | 0.4-37.1 | 75 | 40.2 (33.3 to 48.3) | 40.1 | 1.0 | 220.5 deg |

| Elevation band | Frames | Largest azimuth gap |
|---|---|---|
| below centre (<0 deg) | 0 | - deg |
| low (0-20 deg) | 0 | - deg |
| mid (20-40 deg) | 32 | 245.7 deg |
| high (>40 deg) | 43 | 227.6 deg |

## Scene (model units)

- Support plane (table top): 1297 points; object centre 0.8403 above it (0.124 x the median camera distance)
- A larger level plane (2447 points) lies 4.9171 below the table top, probably the floor
- Object extents not estimated: the camera did not go around the object, so its centre is poorly fixed

## Files

- `contact.jpg`: 24 evenly spaced selected frames
- `coverage.png`: camera positions and which frames registered
- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)
- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model

## Review (AI-assisted, checked against the frames)

One agent reviewed every sheet and the full frames; a second checked each claim against the frames (5 confirmed, 7 refuted, 2 uncertain) and listed what the first missed. It is a draft: check the steps before using them as labels. Everything, with frame-by-frame evidence, is in `review.json`.

**Verdict: usable with caveats.** Every part and motion can be identified. Two segments are visible with a nearly still camera: the portafilter lock (25.8-26.6 s) and the final knob opening from '0' (36.1-36.7 s). The review's claim that the knob rotation is never visible is wrong. Against that: the camera moves during the tank, insertion and button steps. The knob step is a back-and-forth (hidden turn, back to '0', open again) that needs splitting. The corrective back-turn and the tank reseat need trimming. The knob starts about 30 deg short of '0' and ends part-open. No narration, 30 fps, and 5 shared steps missing.

**Machine:** De'Longhi. No model number is visible in any frame. Front: a 'DēLonghi' badge and four round chrome buttons labelled 'Espresso' (one-cup icon), '2 X Espresso' (two-cup icon), a steam symbol and a power symbol. Right side panel: a rotary knob with '0' at the top and a steam/hot-water icon at lower left. Water tank: a 'MAX' line and an embossed De'Longhi oval logo. A pictogram instruction sticker is under the tank lid.

### Steps (after the check)

| # | Time (s) | Step | Part | Motion | Direction and axis | Ends seen / held | Hand hides axis | Quality |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.4-7.1 | Remove the water tank: lift it straight up out of the rear bay and set it beside the machine | water_tank | slide | Straight up along the machine's vertical axis out of the rear bay (lift about 6.1-6.45 s). Then carried right and set upright on the table beside the machine (about 6.9-7.1 s). | both / briefly | partly | usable |
| 2 | 8.0-10.0 | Open the water tank lid | water_tank_lid | swing | Up about 90-110 deg about a horizontal hinge along the tank's far top edge. Motion about 8.5-8.93 s. | both / briefly | no | usable |
| 3 | 10.0-10.5 | Close the water tank lid | water_tank_lid | swing | The reverse of step 2, down about the same hinge until flat. Motion 10.0-10.4 s. | both / briefly | partly | usable |
| 4 | 10.5-13.9 | Put the water tank back into its bay | water_tank | slide | Carried over the bay and lowered along the vertical axis. It enters tilted (11.2-11.4 s), is nearly seated about 12.0 s, is lifted a few cm about 12.5-12.7 s, and is pushed flush by about 13.0 s. Hands off about 13.9 s. | both / briefly | partly | usable |
| 5 | 21.1-22.9 | Pick up the portafilter and insert it into the group head | portafilter | slide | Grasped 21.3-21.8 s and lifted about 22.0 s. Pushed straight up into the group head along its vertical axis: basket just below it about 22.5 s, seated about 22.7-22.8 s. The handle ends pointing roughly forward, slightly left. | both / briefly | yes | poor |
| 6 | 24.6-25.3 | Turn the portafilter back to the left (corrective) | portafilter | turn | About the group head's vertical axis, right to left seen from the front (clockwise from above). The handle goes from roughly forward/slightly left to pointing at the camera (front-left). Roughly 30-40 deg. | both / briefly | yes | usable |
| 7 | 25.6-28.3 | Turn the portafilter to the right to lock it | portafilter | turn | About the group head's vertical axis, left to right seen from the front (counterclockwise from above). From pointing at the camera (about 45 deg left) to straight forward or slightly right. The turn is about 25.8-26.6 s. Roughly 50-70 deg. | both / yes | yes | usable |
| 8 | 28.9-31.4 | Press the Espresso button | button_espresso | press | The thumb pushes the leftmost front-panel button straight in, toward the back, while the fingers lie flat on the left side panel. Thumb on the button about 29.9-30.9 s. | both / briefly | yes | usable |
| 9 | 33.6-35.3 | Steam knob, first turn (mostly hidden) | steam_knob | turn | About the knob's horizontal axis. Inferred from the states before and after: the pointer goes from about 10:30 (about 30 deg short of '0') to about 9 o'clock by 35.3 s. That is counterclockwise seen from the right, toward steam, roughly 20-30 deg. The motion itself is not visible. | end only / no | yes | poor |
| 10 | 35.3-36.1 | Turn the steam knob back to '0' (closing) | steam_knob | turn | Clockwise seen from the right. The pointer goes from about 9 o'clock up to directly under the '0' mark (35.3-35.7 s) and is held there about 0.4 s (35.7-36.1 s). Roughly 45-60 deg (estimate). | both / briefly | partly | usable |
| 11 | 36.1-37.5 | Turn the steam knob from '0' toward the steam setting (opening) | steam_knob | turn | Counterclockwise seen from the right; the top of the knob moves toward the front. The pointer goes from the '0' mark down to about 9:30 o'clock (36.1-36.7 s). Released about 36.8 s and left part-open. Roughly 45-60 deg (estimate). | both / briefly | partly | usable |

### Protocol

| Rule | Status | Evidence |
|---|---|---|
| Machine off and every motion done dry (no water, no coffee) | met | No button lights up at any time, even after the Espresso press (00012.jpg 0.4 s, 00948.jpg 31.6 s, 01108.jpg 36.9 s). The tank is empty (00268.jpg 8.93 s) and the basket is empty (00012.jpg). Whether it was unplugged cannot be seen (the cord leaves the table, 00130.jpg). |
| About nine steps shared by all four machines, each one part plus a swing, slide or turn | partly | There are 9 manipulations, but only 4 of the 9 shared steps: water tank out (5.4-7.5 s), portafilter lock (25.6-26.8 s), brew-button press (29.1-31.3 s) and steam knob open (33.0-36.7 s). The rest are extras: lid open/close, tank re-insert, portafilter insert and a corrective turn. Missing: power on, portafilter removal, drip tray, steam wand swing, steam knob close. |
| Camera on a tripod | not met | Handheld. The camera orbits about 140 deg of azimuth (front at 0.4 s, right side at 4.8-14.1 s, front-left at 20.4-31.6 s, front-right at 35.4-37 s; report.json). Between sampled frames it rotates up to 17 deg (17.7-18.4 s, cameras.json). Both of the demonstrator's hands are on the tank at 6.47 s while the camera moves. |
| Camera at about chest height, 30-45 deg off the front | partly | Some angles are in range: azimuth about -43 deg for the portafilter (21.7-28.5 s), -41 to -23 deg for the button and +37 deg at the end of the knob step (report.json). The tank steps are filmed from the side (+57 to +89 deg), and the camera looks down 36-48 deg (pitch median 40.1, report.md). |
| 60 fps | not met | 30.0 fps, 1124 frames (report.md, meta.json). |
| Focus and exposure locked | cannot tell | No focus hunting or blur (0 blurry stretches, report.md). Brightness varies 142-172 as the view changes. The lock state is not visible. |
| Camera still within each step; moved only between steps when a part is out of view | partly | Still during the lid swings (8.0-11.0 s, <=2.4 deg) and the portafilter turns (23.5-28.0 s, <=1 deg). Moving during the tank removal (5.2-7.5 s, up to 16% of distance / 7 deg), the tank insertion (11.0-11.9 s), the button press (28.5-30.4 s, up to 8 deg) and the knob turn (32.5-35.4 s, 10-17 deg per ~0.6 s), from cameras.json. |
| Narrate each step | not met | transcript.json has speech_s 0 and no segments; the audio was checked and contains no speech. |
| Each motion slow and complete | partly | Every motion reaches its end state: tank out 7.47 s and back 13.2 s, lid open 8.93 s and closed 10.73 s, portafilter locked 26.8 s, knob moved by 35.4 s. But the tank lift takes under 0.8 s (5.70-6.47 s), and the lid opens and closes in under 0.9 s each, with no in-between sampled frame. |
| Pause about 1 s at the start and end positions | partly | End holds exist: lid open 8.93-10.0 s, portafilter locked 26.8-28.0 s, thumb on the button 29.87-30.93 s. There is no start pause before the tank lift (the hand arrives about 5.4 s and the tank is out by 6.47 s). The knob's start is not shown and its end is visible only about 0.5 s (36.93-37.47 s). |
| Hand kept off the hinge or axis | partly | The lid hinge stays visible (00268.jpg). The hand wraps the portafilter at the group head (00724-00840), the thumb covers the button (00913.jpg) and the fingers cover the knob face (01062-01092). |
| Part and what it attaches to both in frame | partly | The tank and its rear bay are in frame (00194-00406), and so are the knob and side panel at the end (01108.jpg). The group head is hidden under the body overhang from the high front-left view (00688-00840). The knob is edge-on from the front at 33.6-34.5 s. |
| Machine not moved between the static scan and the step videos | cannot tell | This clip contains no scan. The tape measure lies the other way round compared with IMG_5256 (IMG_5256 00014.jpg against 00113.jpg here), so the scene was touched between takes. |

### Problems and fixes

- **major** (5.2-7.5 s (tank out: up to 16% of distance and 7 deg per frame pair); 11.0-11.9 s (tank in); 28.5-30.4 s (button, up to 8 deg); 32.5-35.4 s (knob, 10-17 deg per ~0.6 s, azimuth -18 to +38 deg)): The handheld camera moves during steps, so part motion is mixed with camera motion. *Fix:* Re-shoot on a tripod at chest height, about 30-45 deg off the front. Move the tripod only between steps, when a part is out of view, and keep it still for the whole step.
- **major** (15.8 s (last view of the start); 33.0-37.47 s): The steam knob turn cannot be observed. Its start position was last seen 17 s earlier, the knob is edge-on or covered by the hand while it turns, and the end position is shown for only about 0.5 s before the clip ends. *Fix:* Film the right side panel square-on with the 0 mark and the steam icon in view. Pause 1 s at 0, turn slowly with fingertips on the rim, pause 1 s at the end, then close the knob as its own step. Keep recording 2 s after release.
- **major** (21.5-28.3 s; back-turn 24.5-25.2 s): The portafilter's axis and the group head are hidden by the body overhang and the hand, and an extra corrective back-turn comes before the lock. *Fix:* Put the camera front-left at group-head height or slightly below, so the group head is visible. Insert once with the handle about 45 deg left, pause 1 s, then make a single slow turn to the right and pause. Hold the handle near its end and brace the machine from the back.
- **major** (0-37.5 s): There is no narration (no speech at all), so the steps have no spoken labels or boundaries. *Fix:* Say 'Step N: <part> <action>' before each step.
- **major** (whole clip): Only 4 of the 9 shared steps are covered. Missing: turn on the power, remove the portafilter, pull out the drip tray, swing the steam wand out, close the steam knob. *Fix:* Record the missing steps on this machine in the same setup, with the machine not moved since the static scan.
- **minor** (5.70-6.47 s; 8.0-8.93 s; 10.0-10.73 s): Recorded at 30 fps instead of 60, and several motions are faster than the sampled frames: the tank lift takes under 0.8 s, the lid opens in under 0.9 s and closes in under 0.7 s. *Fix:* Set 60 fps and make each motion last about 2 s.
- **minor** (8.0-10.7 s): The water-tank lid is opened and closed while the tank is off the machine. These are extra steps on a detached part, and their hinge is not on the body. *Fix:* Drop them, or film the lid as its own step with the tank seated in the machine.
- **minor** (12.27-13.2 s): The tank insertion includes a lift-and-reseat. *Fix:* Insert the tank in one clean downward motion, or mark the reseat to be trimmed.
- **minor** (0.4 s (00012.jpg); 7.47-9.47 s (00224, 00268, 00284); 36.9 s (01108.jpg)): Packaging is still on the machine: tape strips on the drip grate, tape and a sticker under the tank lid, and an orange tie at the tank inlet. *Fix:* Remove the packaging before both the static scan and the step videos, or keep it identical in both.
- **minor** (whole clip): Highlights are clipped (median 27%, max 38% of pixels) on the white marble table and the chrome parts. *Fix:* Lock exposure on the machine at about -0.7 EV and soften the window light.
- **minor** (22.9-28.0 s; 29.1-30.9 s): During the portafilter and button steps the bracing hand rests on the cup warmer or the left side. It blocks the view of the body and may nudge the machine. *Fix:* Brace the machine at the back, or not at all, and keep the free hand away from the part's anchor.
- **minor** (0.4-3.8 s (00084.jpg, 00113.jpg) vs IMG_5256 00014.jpg): The setup changed between takes (the tape measure is reversed compared with IMG_5256), so it is not certain the machine stayed where it was scanned. *Fix:* Tape the machine's footprint and the ruler to the table and do not touch them between the scan and the step videos. Re-scan if anything moved.

### Corrected by the check

- Step 1: no pause before the lift; the hand arrives about 5.4 s and the tank is out by 6.47 s. **Correction:** About a 0.4 s hold before the lift. The times otherwise stand.
- Step 4: the tank is slid straight down along the vertical axis, with a lift-and-reseat at 12.27-13.2 s. **Correction:** Enters tilted, then slides down. The reseat stands.
- Step 5: start_end_visible = end only; the insertion is never captured. **Correction:** Both ends are visible, but the slide takes about 0.2-0.3 s while the camera moves about 0.3 x its distance.
- Knob start state: pointer at '0' (00130 at 4.33 s, 00474 at 15.8 s). **Correction:** Near '0' but about 30 deg short of it, toward steam.
- Knob evidence: 01009 (33.63 s) gripping; 01028 (34.27 s) and 01035 (34.50 s) thumb on the knob. **Correction:** The grip starts at about 34.8 s. Before that is an open-palm hover with the thumb on the rim.
- The knob rotation is never visible; it happens between 33.6 and 35.4 s while the camera swings. **Correction:** A back-and-forth. A hidden first turn toward steam (33.6-35.3 s). A visible turn back to '0' (35.3-35.7 s). A visible opening turn from '0' (36.1-36.7 s).
- Protocol/problems: the steam knob close is missing and the knob turn cannot be observed. **Correction:** There is no deliberate close step, but both directions appear in a fumbled sequence that has to be split.

### Added by the check

- **major** (33.6-35.3 s hidden; 35.3-35.7 s to '0'; 35.7-36.1 s hold; 36.1-36.7 s open; release about 36.8 s): The knob step is a back-and-forth. A hidden turn toward steam while the camera swings; a visible turn back to '0'; a 0.4 s hold at '0'; a visible opening turn to about 9:30; released part-open. It needs splitting or trimming; the last segment is the usable 'open'.
- **minor** (33.8-34.7 s): An open-palm hover beside the knob, palm toward the camera, with only the thumb on the rim. This is a non-task gesture that a hand-based motion detector could mistake for the turn.
- **minor** (0-33.6 s (00240-00446 near face-on)): The knob does not start at '0': the pointer sits about 30 deg short of the '0' mark, toward steam.
- **minor** (11.2-11.4 s): The tank re-enters the bay tilted before sliding down. It is not a pure vertical slide, as in IMG_5256.
- **minor** (0.4 s (00012) vs IMG_5256 52.0 s (01560)): The scene was reset between takes, beyond the reversed tape. The portafilter left locked by IMG_5256 was removed and laid on the table again, and the knob position differs from IMG_5256's end. Starting conditions differ between the two demonstrations.
