# IMG_5259

## Video

- File: `IMG_5259.mov`, 39 MB, 35.5 s, audio yes
- Device: Apple iPhone 14 Pro Max, iOS 27.2.1, recorded 2026-12-12T15:20:10-0800
- Lens: iPhone 14 Pro Max back triple camera 6.86mm f/1.78; 35 mm-equivalent focal length in metadata: 24
- Stream: hvc1 [1920, 1080] rotated 90 deg (frames [1080, 1920]), 30.0 fps, 1066 frames, HLG (HDR), Dolby Vision
- Sharpness (Laplacian variance at 540 px short side): median 754.2, p10 533.1, p90 1108.5
- Selected 72 frames (sharpest of every 15); median sharpness 806.2; 0 below the blur threshold of 30
- Blurry stretches (smoothed sharpness < 30): none
- Brightness: median 173.0, range 162.7-185.0; clipped highlights median 41.64%, max 49.87%

## Reconstruction (COLMAP)

- 1 model(s). Main model: 72 of 72 frames registered, mean reprojection error 0.543 px, 37456 points, mean track length 9.87
- Camera 1: SIMPLE_RADIAL 1080x1920, f = 1691 px; metadata implies 1222 px (ratio 1.38)
- Unregistered stretches: none
- Time: extract 32 s, match 285 s, map 231 s

## Coverage

Turns around the object: 0.09. Elevation above the object centre: 40.9 to 55.4 deg. Camera pitch (looking down): median 46.9 deg, range 44.6 to 50.3 deg. Largest azimuth gap over all frames: 236.4 deg (between 66.2 and 302.6 deg). Up is the support-plane normal (the averaged camera tilt was 36.62 deg off it); azimuth 0 is where the first registered frame stood. The camera did not go around the object, so the centre (and with it elevation and azimuth) is only roughly fixed; pitch does not depend on it.

| Ring | Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |
|---|---|---|---|---|---|---|
| 1 | 0.3-35.5 | 72 | 46.4 (40.9 to 55.4) | 46.9 | 1.0 | 236.4 deg |

| Elevation band | Frames | Largest azimuth gap |
|---|---|---|
| below centre (<0 deg) | 0 | - deg |
| low (0-20 deg) | 0 | - deg |
| mid (20-40 deg) | 0 | - deg |
| high (>40 deg) | 72 | 236.4 deg |

## Scene (model units)

- Support plane (table top): 17573 points; object centre 4.5585 above it (0.589 x the median camera distance)
- Object extents not estimated: the camera did not go around the object, so its centre is poorly fixed

## Files

- `contact.jpg`: 24 evenly spaced selected frames
- `coverage.png`: camera positions and which frames registered
- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)
- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model

## Review (AI-assisted, checked against the frames)

One agent reviewed every sheet and the full frames; a second checked each claim against the frames (21 confirmed, 7 refuted, 4 uncertain) and listed what the first missed. It is a draft: check the steps before using them as labels. Everything, with frame-by-frame evidence, is in `review.json`.

**Verdict: usable with caveats.** Same Hamilton Beach unit as the 29 Nov scan. All 72 sampled frames register on their own (0.543 px), and the tool's cross-clip alignment places the clip in the scan's frame on 366 machine and 237 table points. Nine manipulations of five parts can be recovered with part, motion type and direction: tank out and back, lid open and closed, portafilter inserted and locked (counterclockwise from above), bottom button pressed, dial turned about 120 deg counterclockwise and back. Caveats: handheld camera drifting within steps; 30 fps HDR with heavy clipping; no narration; only 5 of the 9 shared steps (no power-on, portafilter removal, drip tray or steam wand); fast portafilter and dial turns with the hand over the axis; machine state differs from the scan (portafilter out, wand parked, dial about 30 deg off, tag gone); and the room around the machine and table differs from the scan, so registration must use the machine and table, not the room.

**Machine:** Hamilton Beach. The 'Hamilton Beach' logo is on the black band above the control panel (00008, 00510). The panel reads 'ON' / 'OFF' next to the top button. No model number is visible anywhere.

### Steps (after the check)

| # | Time (s) | Step | Part | Motion | Direction and axis | Ends seen / held | Hand hides axis | Quality |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.1-5.3 | Remove the water tank: lift it up off its seat at the back of the machine, then move it back and set it on the table behind the machine. | water_tank | slide | Lifted up along the vertical from about 4.4 s, a few cm, clearing the water-inlet nub on the rear platform. Then carried backward, away from the machine, and set down on the table behind it by about 5.3-5.4 s. | both / briefly | no | usable |
| 2 | 6.2-7.5 | Open the water tank lid (the tank is standing on the table). | water_tank_lid | swing | Swings up about a horizontal hinge on the black bracket at the tank's top rim: closed at 6.0 s, partly raised at 6.93 s, about upright at 7.2 s, then held open (roughly 90-120 deg). When open the lid shows its underside to the camera, so the free edge most likely swung up and away from the camera. The exact angle and direction are not settled by the stills. | both / yes | no | usable |
| 3 | 8.9-10.1 | Close the water tank lid. | water_tank_lid | swing | Swings back down about the same rim hinge until flat (about 9.3-9.9 s), then pressed shut. | both / briefly | no | usable |
| 4 | 10.2-14.8 | Put the water tank back: lift it from the table and lower it onto its seat at the back of the machine. | water_tank | slide | Lifted off the table at about 10.5 s and carried over the machine's rear. Lowered while tilted with its top toward the machine (11.5-11.6 s), then straightened and seated, lid level with the machine top by about 12.2-12.5 s. Pressed and adjusted until about 14.7 s. | both / briefly | no | usable |
| 5 | 21.2-22.4 | Insert the portafilter: pick it up from the table and push it up into the group head at the insert position. | portafilter | slide | Carried from the table left of the machine to under the group head and pushed up along the group head's vertical axis (about 22.1-22.3 s). In the insert position the handle points toward the machine's left/front-left, toward the camera; the 'POSITION' mark under the panel marks this angle. | both / briefly | partly | usable |
| 6 | 22.4-26.5 | Lock the portafilter: turn the handle from the left toward the front. | portafilter | turn | Turns about the group head's vertical axis, counterclockwise seen from above (the handle tip moves left to right for a person facing the machine). The handle goes from the machine's left/front-left to about straight forward, roughly 45-90 deg; the lock icon under the panel marks the end. The main rotation falls between 23.07 and 23.93 s. | both / yes | yes | usable |
| 7 | 26.9-28.1 | Press the bottom button (assumed to be the brew/espresso button). | button_espresso (assumed; the bottom of three buttons) | press | Pushed straight in along the button's axis, perpendicular to the front panel, and held about 0.9 s (about 27.0-27.9 s). | both / yes | partly | usable |
| 8 | 28.2-28.6 | Incidental: a fingertip rests on the portafilter handle after the button press (not a step). | portafilter | other | No visible motion of the handle. | both / briefly | n/a | poor |
| 9 | 29.0-31.0 | Turn the dial (assumed to be the steam knob) counterclockwise. | steam_knob (assumed; the large dial on the right of the panel) | turn | Turns about the knob's own axis, perpendicular to the front panel, counterclockwise seen from the front. The lever's narrow end goes from 12 o'clock to about 9 o'clock (30.53 s) and about 8 o'clock (31.33 s), roughly 90-135 deg. Little rotation at 29.0-30.1 s; the main rotation falls between 30.13 and 30.53 s. | both / briefly | yes | usable |
| 10 | 31.7-33.1 | Turn the dial back to its start position. | steam_knob (assumed) | turn | Clockwise seen from the front, about the same axis. The narrow end goes from about 8 o'clock through about 9 (31.87 s) and 11 o'clock (32.13 s) back to 12 o'clock (32.53 s). The fingers release at about 33.1 s. | both / briefly | yes | usable |

### Protocol

| Rule | Status | Evidence |
|---|---|---|
| Camera on a tripod | not met | Handheld. The view swings from the front to the right side (1.0-3.4 s) and then to the front-left (15.3-20.0 s), and drifts within steps (e.g. azimuth 305.7 to 315.6 deg during 24.9-26.5 s). |
| Camera at about chest height | cannot tell | The camera is well above the machine looking down: pitch 44.6-50.3 deg, elevation 40.9-55.4 deg above the object centre (report). Its height in cm cannot be measured. |
| 30 to 45 degrees off the front | partly | Approximate azimuths from the frontal first frame: tank steps 53-66 deg right (00116-00460); portafilter 44-57 deg left (00632-00794); button 42-44 deg left; dial 28-38 deg left (00870-01004). |
| 60 fps | not met | 30.0 fps, 1066 frames (report.md). |
| Focus and exposure locked | cannot tell | No lock is recorded in the metadata. Brightness is steady (median 173, range 162.7-185.0) and nothing is blurry, but the video is HDR with heavy clipping (median 41.6% of pixels). |
| Camera still within each step | not met | Lid opening 6.0-7.2 s: elevation 46.9 to 52.0 deg. Tank reinsertion 10.1-14.5 s: azimuth 63.9 to 55.5 deg. Portafilter 24.9-26.5 s: 305.7 to 315.6 deg. Dial 29.0-30.5 s: 321.7 to 329.5 deg. |
| Move the camera between steps only if a part is out of view | partly | The big moves happen between steps (1.0-3.4 s before the tank; 15.3-20.0 s between the tank and the portafilter) and are reasonable because the tank is at the back. But the camera also drifts within every step. |
| Narrate each step | not met | No speech; the transcript is empty (speech_s 0). |
| About nine steps shared by all four machines | partly | Shown: remove water tank (4.1 s), lock portafilter (22.4 s), press a button (26.9 s), dial turned and turned back (29.0-33.1 s). Missing: power on (the top ON/OFF button is never pressed), remove portafilter (it starts on the table, 00008), pull out drip tray, swing steam wand (the wand is untouched, 00008 vs 01060). Extra: tank lid open and close, tank reinsertion. |
| Each step one part plus a swing, slide or turn | partly | The lid swings, the portafilter turn and the dial turns are clean single-part motions. The tank removal and reinsertion are lift-carry-place paths with tilt (4.4-5.2 s, 10.5-12.8 s). The button is a press. |
| Every motion dry with the machine off | met | No lamp is ever lit (00008, 00510, 00848, 01060). The tank (00216) and the basket (00008) are empty; no water or coffee is used. |
| Each motion slow and complete | partly | The motions are complete, but several are fast: portafilter lock about 0.4 s (23.5-23.9 s); dial main turn about 0.3 s (30.3-30.6 s) and return about 0.5 s (31.7-32.2 s); tank lift-out about 0.8 s (4.4-5.2 s). |
| Pause about a second at the start and end positions | partly | Good holds: lid open 7.5-8.9 s; portafilter before the lock 22.3-23.4 s and after it 24.0-26.4 s; button 27.0-27.9 s. Brief: the tank is grabbed and lifted within about 0.3 s (4.1-4.4 s); the closed lid is held about 0.3 s; the dial's end position is held about 0.7 s under the hand. |
| Keep the hand off the hinge or axis | partly | The lid hinge bracket is visible (00216) and the tank's path is unobstructed. But the left hand wraps the portafilter neck under the group head (22.1-24.6 s, 00688-00748), and the fingers cover the dial's centre and lever (29.3-33.0 s, 00904-00976). |
| Keep the part and what it attaches to both in frame | met | The whole machine stays in frame: tank and rear of the machine (4-15 s), portafilter and group head (21-26.5 s), dial and panel (29-33 s). |
| Do not move the machine between the scan and the step videos | cannot tell | Recorded 13 days after IMG_1783 on a different phone. The part states changed: portafilter out, dial lever about 40-50 deg apart, steam wand parked here but swung out in the scan. The exact placement cannot be compared from these views. |
| Hand labels and end-position photos | n/a | Not part of this video. |

### Problems and fixes

- **major** (Whole clip; worst at 6.0-7.2 s, 10.1-14.5 s, 24.9-26.5 s and 29.0-30.5 s.): The camera is handheld and moves inside every step, and swings about 124 deg in azimuth over the clip. The image-space motion of a part is mixed with camera motion. *Fix:* Re-shoot on a locked tripod 30-45 deg off the front and move it only between steps. To salvage this clip, register every frame in each step window to the COLMAP model (all 72 sampled frames registered at 0.543 px) and measure part motion in world coordinates.
- **major** (Whole clip.): 4 of the 9 shared steps are missing: turn on the power (top ON/OFF button), remove the portafilter, pull out the drip tray, swing the steam wand out. *Fix:* Record these four steps on this machine. On this machine the power step is a press of the top ON/OFF button, not a turn.
- **major** (29.0-33.1 s): The dial turn is hidden by the fingers while the camera moves. The direction (counterclockwise) and angle (about 90-135 deg) could only be estimated frame by frame, and the turned position is never seen without the hand. *Fix:* Turn the knob slowly by its rim with the fingertips off the lever face, from a view more square to the panel. Hold the end position 1 s, let go and hold again, and take an end-position photo.
- **minor** (22.1-24.6 s (turn at 23.5-23.9 s); bracing at 24.7-26.4 s): Portafilter lock: the left hand wraps the neck right under the group head and the turn takes only about 0.4 s. Afterwards the free hand braces on the panel at the steam-wand pivot. *Fix:* Hold only the handle end, turn over about 2 s and keep the other hand off the machine.
- **minor** (4.1-5.3 s, 6.2-10.1 s, 10.2-14.8 s): The water tank steps are lift-carry-place paths with tilting and about 2 s of pressing. The extra lid open/close is done with the tank off the machine and is not a shared step. *Fix:* Lift the tank straight up and hold it just clear of the slot for 1 s; reinsert it with a straight drop. Skip the lid unless all four machines have one.
- **minor** (Whole clip; mainly 26.9-28.1 s and 29.0-33.1 s): There is no narration, so the bottom button (assumed brew) and the dial (assumed steam knob) are identified only by their position and icons. *Fix:* Say 'Step N: ...' before each step, or keep a timestamped list of steps.
- **minor** (24.7-26.4 s; 28.2-28.6 s): Incidental contacts could be mistaken for steps: a hand at the steam-wand pivot under the dial, and a finger resting on the portafilter handle. *Fix:* Keep the free hand off the machine, and mark these spans as non-steps in the labels.
- **minor** (Whole clip.): The clip is 30 fps instead of 60. It is also HDR with heavy highlight clipping (median 41.6% of pixels), which blows out the white table and the cup-warmer top. *Fix:* Record 60 fps with HDR video turned off, and lock exposure a little lower.
- **minor** (0.27 s (00008) compared with IMG_1783 00006, 00580, 01332 and 01889): The machine's state differs from the scan IMG_1783 taken 13 days earlier: the dial lever is about 40-50 deg apart, the steam wand is parked here but swung out in the scan, the portafilter is out at the start, and the red-plug tag is not seen. Whether the machine itself was moved cannot be checked. *Fix:* Record the step videos in the same session as the scan without touching the machine in between, or re-scan it in its current state. Note the dial's start angle and the wand's position in the hand labels.
- **minor** (26.9-28.1 s): The button press has no visible effect and the fingertip covers the button. *Fix:* Say the button's name aloud, and photograph the button before and after the press.

### Corrected by the check

- Machine note (3): in the scan the lever's narrow tip points to about 1-2 o'clock, here to 12 o'clock, about 40-50 deg apart. **Correction:** In the scan the narrow tip is at about 1 o'clock. The two positions differ by about 30 deg, not 40-50.
- Machine notes (8)-(9): the same surroundings; the machine sits near the table's back edge with the sofa behind it in both clips; whether it was moved cannot be told from these different viewpoints. **Correction:** The machine sits on the same spot of the same table, but the table and machine stand differently in the room (most likely moved or turned), or the furniture was rearranged. The sofa is not behind the machine in the scan's frontal views.
- Framing: the whole machine stays in frame (also the evidence for the 'part and attachment in frame' item). **Correction:** The whole machine is in frame only in the frontal and transition views (about 0-3 s and 16-19 s). The tank and its rear seat stay in frame during the tank steps, so the protocol item is still met.
- Step 1 note: the slot itself is hidden by the machine body. **Correction:** The tank's seat is visible after removal.
- Step 6 note: the camera swings about 12 deg in azimuth during 24.9-26.5 s. **Correction:** About 10 deg.
- Step 9 rated: start only visible, quality poor. **Correction:** Visibility: both (end only with the hand on the knob). Quality: usable, since part, axis, direction and approximate range can all be recovered.
- Protocol: 'Do not move the machine between the scan and the step videos' - cannot tell; the placement cannot be compared from these views. **Correction:** Partly met at best: not moved on the table, but the table with the machine stands differently in the room (or the room was rearranged). The part states also changed.

### Added by the check

- **minor** (0.27 s (00008) vs IMG_1783 00006/00580/00631; 4.4 s (00132) vs IMG_1783 00100/00112; 20.0-23.1 s (00600, 00692) vs IMG_1783 00478/01182/01754): The room around the machine is not the scan's. At matching machine-relative viewpoints the furniture and floor behind the machine differ (armchair vs two-seat sofa in front; cabinets and wood floor vs sofa seats at the front-left; sofa vs armchair, wall and floor at the right). The cross-clip alignment agrees only on the machine and the table. The table with the machine was most likely moved or turned (or the furniture rearranged), so the clip must be registered on the machine and table, not the room. The review instead says the sofa is behind in both.
- **minor** (about 3.4-15.5 s (00116, 00132, 00244, 00436, 00460); 22-35.5 s (00692, 00718, 00748, 01060)): The front of the machine (button side of the panel, front-left corner of the drip tray) is outside the left frame edge for the whole tank sequence. The rear end of the lid touches the left edge in several later frames. The whole machine is not always in frame, as the review claims.
- **minor** (0.27 s (00008); clearer in IMG_1783 01332): Two marks are printed under the panel above the group head: a 'POSITION' arrow with a portafilter icon (the insert angle) and a lock icon with a rotation arrow (the locked angle). They give reference angles for the portafilter insert and lock, a rotation the review calls unmeasurable.
- **minor** (24.9-25.9 s (00748, 00752, 00776)): During the portafilter hold the free hand's fingers rest against the bottom of the dial knob, not only the panel at the wand pivot. The lever does not turn, but the span could be mis-detected as a dial manipulation.
- **minor** (4.9-10.1 s (00146, 00164, 00208, 00244)): While the tank is out, its seat on the machine (the rear platform with the black water-inlet nub) is clearly visible. It is useful for labelling the tank's mount; the review says the slot is hidden.
