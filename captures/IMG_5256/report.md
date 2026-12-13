# IMG_5256

## Video

- File: `IMG_5256.mov`, 57 MB, 52.1 s, audio yes
- Device: Apple iPhone 14 Pro Max, iOS 27.2.1, recorded 2026-12-12T15:13:05-0800
- Lens: iPhone 14 Pro Max back triple camera 6.86mm f/1.78; 35 mm-equivalent focal length in metadata: 24
- Stream: hvc1 [1920, 1080] rotated 90 deg (frames [1080, 1920]), 30.0 fps, 1562 frames, HLG (HDR), Dolby Vision
- Sharpness (Laplacian variance at 540 px short side): median 1062.5, p10 652.5, p90 1427.2
- Selected 105 frames (sharpest of every 15); median sharpness 1129.8; 0 below the blur threshold of 30
- Blurry stretches (smoothed sharpness < 30): none
- Brightness: median 165.4, range 144.4-176.9; clipped highlights median 33.09%, max 39.83%

## Reconstruction (COLMAP)

- 1 model(s). Main model: 105 of 105 frames registered, mean reprojection error 0.566 px, 44084 points, mean track length 13.4
- Camera 1: SIMPLE_RADIAL 1080x1920, f = 1666 px; metadata implies 1222 px (ratio 1.36)
- Unregistered stretches: none
- Time: extract 27 s, match 1152 s, map 834 s

## Coverage

Turns around the object: 0.1. Elevation above the object centre: 37.9 to 53.3 deg. Camera pitch (looking down): median 43.4 deg, range 41.5 to 48.1 deg. Largest azimuth gap over all frames: 231.0 deg (between 68.9 and 299.9 deg). Up is the support-plane normal (the averaged camera tilt was 31.36 deg off it); azimuth 0 is where the first registered frame stood. The camera did not go around the object, so the centre (and with it elevation and azimuth) is only roughly fixed; pitch does not depend on it.

| Ring | Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |
|---|---|---|---|---|---|---|
| 1 | 0.5-52.0 | 105 | 43.5 (37.9 to 53.3) | 43.4 | 1.0 | 231.0 deg |

| Elevation band | Frames | Largest azimuth gap |
|---|---|---|
| below centre (<0 deg) | 0 | - deg |
| low (0-20 deg) | 0 | - deg |
| mid (20-40 deg) | 47 | 344.5 deg |
| high (>40 deg) | 58 | 253.6 deg |

## Scene (model units)

- Support plane (table top): 21261 points; object centre 5.267 above it (0.714 x the median camera distance)
- Object extents not estimated: the camera did not go around the object, so its centre is poorly fixed

## Files

- `contact.jpg`: 24 evenly spaced selected frames
- `coverage.png`: camera positions and which frames registered
- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)
- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model

## Review (AI-assisted, checked against the frames)

One agent reviewed every sheet and the full frames; a second checked each claim against the frames (13 confirmed, 6 refuted, 2 uncertain) and listed what the first missed. It is a draft: check the steps before using them as labels. Everything, with frame-by-frame evidence, is in `review.json`.

**Verdict: usable with caveats.** All 8 manipulations can be identified: tank out and in, lid open and close, portafilter insert and lock, Espresso press, steam knob turn. The camera is nearly still (under 0.7 deg per step) through steps 1-6, so the tank and lid motions could be measured from the registered poses. The lid, however, is on a detached tank. Against that: the portafilter lock is a 15 s struggle whose real rotation is only about 36.3-37.0 s. The knob turn is a partial close that ends well short of '0', is covered by the fingers, and starts during a 16-18 deg camera swing. The clip is handheld with no narration at 30 fps, and power on, portafilter removal, drip tray, steam wand and knob open are missing. Re-record on a tripod, with narration, at 60 fps, from the rest state.

**Machine:** De'Longhi. No model number is visible anywhere in the clip. The front badge reads 'DeLonghi' in copper, centred under the buttons. The four copper buttons are labelled, left to right: 'Espresso' (one-cup icon), '2 X Espresso' (two-cup icon), a steam icon, and a power icon. The steam knob on the right side has a '0' mark at the top and a steam/hot-water icon at the lower end of a printed arc. The sticker under the water tank lid is a pictogram with no text.

### Steps (after the check)

| # | Time (s) | Step | Part | Motion | Direction and axis | Ends seen / held | Hand hides axis | Quality |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.3-7.0 | Remove the water tank: lift it straight up out of the rear well and set it on the table beside the machine | water_tank | slide | Straight up along the body's vertical axis out of the rear well, by about the tank height. The lift is 6.05-6.35 s. Then carried right and set down at the machine's right rear (6.4-6.9 s). | both / briefly | no | usable |
| 2 | 8.5-10.7 | Open the water tank lid | water_tank_lid | swing | Swings up about 90 deg on a horizontal hinge along the tank's far long top edge. The near free edge rises until the lid stands about vertical, underside toward the camera. Motion 9.0-9.6 s. | both / yes | no | good |
| 3 | 10.7-12.1 | Close the water tank lid | water_tank_lid | swing | The reverse of step 2: about 90 deg down about the same far-edge hinge until flush. Motion 10.8-11.6 s. | both / yes | no | good |
| 4 | 12.4-16.7 | Put the water tank back into the rear well | water_tank | slide | Gripped (12.5 s) and carried over the well (12.8-13.3 s). Enters tilted (13.4-14.0 s), then slides straight down along the vertical axis until flush (about 14.0-14.7 s). Pressed and patted until about 16.6 s. | both / yes | no | usable |
| 5 | 23.1-24.9 | Pick up the portafilter from the table and insert it into the group head | portafilter | slide | Grasped about 23.7 s and lifted about 24.0 s. Carried under the group head and pushed straight up along its vertical axis (about 24.5-24.7 s), with the handle pointing at the camera (front-left). | both / briefly | partly | usable |
| 6 | 24.9-40.0 | Lock the portafilter by turning the handle from front-left to straight forward | portafilter | turn | About the group head's vertical axis, left to right seen from the front (counterclockwise from above). The handle goes from pointing at the camera (front-left) to straight forward. The decisive swing is about 36.3-37.0 s. Roughly 45-60 deg (estimate, oblique view). | both / briefly | partly | poor |
| 7 | 40.2-42.4 | Press the Espresso (single cup) button | button_espresso | press | The index fingertip pushes the leftmost front-panel button straight in along the front-to-back axis. Contact about 40.7-42.2 s. | both / yes | yes | usable |
| 8 | 46.0-49.8 | Turn the steam knob from near the steam end partway back toward '0' | steam_knob | turn | About the knob's own horizontal axis, perpendicular to the right side panel. Clockwise seen from the right. The pointer goes from about 8:30-9 o'clock (near the steam end of the arc) to about 10 o'clock, stopping well short of the '0' mark. Roughly 40-60 deg (estimate). | both / yes | partly | poor |

### Protocol

| Rule | Status | Evidence |
|---|---|---|
| About nine shared steps, each one part plus a swing, slide or turn | partly | There are 8 manipulations: tank out, lid open, lid close, tank in, portafilter insert, portafilter lock, Espresso press, steam knob turn. Of the suggested list, only tank removal, portafilter lock, the brew button and one steam knob turn (a close) are present. Power on, portafilter removal, drip tray, steam wand swing and steam knob open are missing. |
| Every motion done dry | met | The tank is empty at 6.9-12.4 s (00208-00374) and the basket is empty at 24.1 s. There is no cup, water, coffee or steam. |
| Machine off | cannot tell | No button or indicator lights are lit at any time, including after the Espresso press (01272, 42.4 s). The power cord leaves the table (00142) and its plug is never seen. |
| Camera on a tripod | not met | The camera is handheld by a second person. It walks around the machine (azimuth +69 to -60 deg, cameras.json) while both of the demonstrator's hands are busy (00180, 00808). |
| Camera at about chest height | partly | Elevation is 38-53 deg above the object centre, with the camera pitched 41.5-48 deg down (report.md). That is a high, steep view of a machine on a low table, and the group head underside is never seen. |
| 30 to 45 degrees off the front | partly | Azimuth from the front view (cameras.json): tank and lid steps +60 to +69 deg, portafilter steps -59 to -60 deg, button -53 to -45 deg, steam knob +16 to +35 deg. Only the end of the knob step falls within 30-45 deg. |
| 60 fps | not met | 30.0 fps: 1562 frames in 52.07 s (report.md, meta.json). |
| Focus and exposure locked | cannot tell | The clip is HDR (HLG, Dolby Vision). Brightness of 144-177 follows the viewpoint, and clipped highlights are median 33% (report.md). There are no blurry stretches or visible focus hunting. |
| Camera still within each step; moved only between steps | partly | The walk-arounds fall between steps (1-4 s, 16.5-22.5 s, 42.5-47.5 s). Within steps the camera drifts 0.01-0.07 x median camera distance, and 0.11 x during the button press. It also moved deliberately during the steam knob turn (46.1-47.5 s, 16 deg view change). |
| Narrate each step | not met | No speech at all (transcript.json: speech_s 0). |
| Each motion slow and complete | partly | Each lid swing takes about 0.7 s and is complete. The tank's vertical lift takes only about 0.35 s (6.05-6.4 s). The portafilter lock is slow but messy (about 15 s, back and forth). The knob turn takes 3.5 s with re-grips, and whether it reached the stop cannot be seen. |
| Pause about 1 s at start and end positions | partly | Good holds: lid open 9.6-10.9 s, tank seated 14.7-16.4 s, knob at rest 49.9-52.0 s, button pressed about 1.3 s, tank resting 5.3-6.0 s before the lift. There is no pause between the portafilter insertion and the turn (24.9 s), and none at the start of the turn. |
| Hand kept off the hinge or axis | partly | The lid is held at its free corner (8.9-11.6 s). Both hands surround the group head and handle junction (25-31 s). The fingers wrap the steam knob (46.3-49.6 s). The fingertip covers the button, which is unavoidable for a press. |
| Part and what it attaches to both in frame | met | Every step keeps both in frame: tank and body (5-17 s), lid and tank (8-12 s), portafilter and group head (23-40 s), button and panel (40-42 s), knob and side panel (46-52 s). The group head is partly hidden under the body overhang during the lock. |
| Scale reference (ruler or marker) on the counter | met | A tape measure extended about 16 in on the table is visible almost throughout (00014, 01212, 01560). It is a tape measure, not a printed marker. |
| Machine not moved between the static scan and the step videos | cannot tell | No scan appears in this clip. Within the clip the machine does not move relative to the table and tape (00014 compared with 01560). |
| Hand labels and end-position photos | n/a | This is a separate deliverable, not part of the video. |

### Problems and fixes

- **major** (Whole clip. Walk-arounds at 1-4 s, 16.5-22.5 s and 42.5-47.5 s; mid-step move at 46.1-47.5 s.): The camera is handheld. It walks around between steps and drifts within them (0.01-0.11 x median camera distance; 0.21 x and 16 deg during the knob turn), so no step has a fixed camera pose and image motion mixes part motion with camera motion. COLMAP registered all 105 selected frames, but those are only about 2 per second. *Fix:* Use a tripod at chest height, 30-45 deg off the front, with one fixed pose per step; move it only between steps when a part is out of view. Otherwise, register every frame of each step instead of only the selected ones.
- **major** (0-52.07 s): There is no narration, so step boundaries and intent have to be inferred, for example whether the knob turn was meant to open or close. *Fix:* Say 'Step N: <action>' before each step, as the protocol asks.
- **major** (24.9-39.8 s (wiggling 24.9-31.4 s; braced push 32.9-39.6 s)): The portafilter lock is a ~15 s struggle: back-and-forth wiggling, a re-grip, then a push with one hand bracing the body. There is no clean start angle, the hands surround the group head, and the view is high and oblique, so no single turn angle or axis can be read. *Fix:* Practise off camera first. Insert at the unlocked front-left position and pause 1 s, then make one smooth left-to-right turn holding only the handle end, and pause 1 s at the lock. Film it from the front at a lower height.
- **major** (Whole clip): Shared steps are missing: power on (the power button is never pressed), remove the portafilter (it starts loose on the table), pull out the drip tray, swing the steam wand out, and an open/close pair on the steam knob. *Fix:* Record the full shared step list in the same order on every machine. Start from the rest state, with the portafilter locked in and the knob at '0'.
- **major** (46.2-49.7 s (start state 4.27-10 s and 45.5 s; end 49.9-52.0 s)): The steam knob starts at the steam/hot-water mark, so the only turn goes toward '0' (a close). The fingers cover the pointer the whole time, with at least four re-grips. The camera moves during the first ~1.3 s, so the angle comes only from before and after views taken from different viewpoints. *Fix:* Set the knob to '0' before recording. Record 'open' (0 to steam) and 'close' (steam to 0) as separate steps, turning with fingertips on the rim so the pointer stays visible, with a still camera facing the knob's side.
- **minor** (6.05-6.4 s (the whole clip is 30 fps)): The clip is 30 fps, not 60. The tank's vertical lift lasts only about 0.35 s (about 10 frames) and runs straight into a sideways carry. *Fix:* Record at 60 fps. Lift slowly and straight up, and pause with the tank just clear of the well.
- **minor** (12.4-14.7 s (tilted 13.4-14.1 s)): The tank re-insertion is not a pure slide: the tank is carried over and enters tilted before sliding down. *Fix:* Hold the tank upright above the well, pause, then lower it straight down.
- **minor** (0.47 s (00014) onward; 9.9-10.7 s (00296-00320)): Packing tape across both ends of the drip grate, and tape plus a sticker under the tank lid, change the machine's appearance and would end up in the splat and in appearance matching. *Fix:* Remove the packaging before the static scan and the step videos, or keep it identical in both.
- **minor** (23.4-39.8 s): From the high, steep viewpoint (pitch 41.5-48 deg down), the group head and the portafilter's bayonet stay partly hidden under the body overhang. *Fix:* Lower the camera to about group-head height for the portafilter steps.
- **minor** (Whole clip): HDR capture (HLG, Dolby Vision): about 33% of pixels are clipped in the extracted frames, mostly the white table, and brightness changes with viewpoint (144-177). *Fix:* Turn off HDR video, lock exposure and focus, and use a less reflective surface or lower the exposure.
- **minor** (40.9-42.3 s (01240-01272)): A second person's hand, resting on a dark-trousered knee, enters the bottom right of the frame during the button press. *Fix:* Keep the operator out of frame; a tripod removes the need for one.
- **minor** (40.8-42.1 s): During the button press the fingertip covers the button, its travel is not visible, and nothing lights up, so the press can be labelled but not measured. *Fix:* This is acceptable for a press. Hold 1 s and keep the panel facing the camera so it is clear which button is pressed.

### Corrected by the check

- The steam knob that IMG_5256 leaves near '0' is still near '0' at the start of IMG_5258 (5258 frames 00130-00157). **Correction:** Neither clip starts or ends at '0'. IMG_5256 leaves the knob part-open, about where IMG_5258 also leaves it. IMG_5258 starts about 30 deg short of '0'.
- Step 2: the lid swings up about 90-100 deg on a hinge along the tank's far long top edge. It rises 8.9-9.6 s and is held open about 1.3 s, with the tank steadied by a hand. **Correction:** Swing, times and hinge confirmed. Nothing steadies the tank; it stands free on the table.
- Step 8 end: the pointer ends near the '0' mark at the top. Roughly 90-120 deg. **Correction:** A partial close: from near the steam end to about halfway, stopping well short of '0'. Roughly 40-60 deg (estimate).
- Step 8: the fingers cover the pointer throughout, so only before and after states are visible. **Correction:** Partly visible, but the early motion cannot be separated from the camera swing. Not measurable either way.
- Protocol: part and what it attaches to both in frame = met. **Correction:** partly
- Protocol: motions complete, except that whether the knob reached its stop cannot be seen. **Correction:** The knob turn is incomplete: the machine is left with the knob part-open.

### Added by the check

- **major** (49.6-52.07 s (compare IMG_5258 35.7-36.1 s for the true '0')): The steam knob is left part-open: the turn stops about halfway between the steam end and '0', at the same spot where IMG_5258 ends. The 'close' is incomplete, and the machine is not back at its rest state for later takes.
- **minor** (36.0-37.0 s): The real portafilter lock rotation is short and late. The handle swings from pointing at the camera (36.0 s) to forward (37.0 s), after about 11 s of wiggling and re-gripping. The start and end angles for labelling should be taken at 36.0 s and 37.0 s.
- **minor** (8.5-12.1 s): The lid open and close are done on the detached tank standing free on the table, so the hinge is not anchored to the scanned machine. The IMG_5256 review does not flag this; the IMG_5258 review does.
- **minor** (46.1-46.8 s): The knob pointer shows between the fingers only while the camera swings about 14 deg, so the apparent pointer motion mixes knob and camera motion. It is covered by the fingers 46.9-49.0 s.
- **minor** (0-23 s): The start state is not the protocol's rest state: knob near the steam end, portafilter loose on the table. The first frames will not match a static scan taken at rest.
