# Espresso-machine captures

Phone videos for the four-machine evaluation, processed with `python -m cwar capture`
(`python/cwar/capture/`, described in `docs/pipeline.md`). Each folder has a `report.md` with the
video's metadata, blur, COLMAP reconstruction and camera coverage, and a review of the frames. The raw
videos, extracted frames and COLMAP models stay local (`work/`, not committed); running the command on
the videos regenerates them.

The reviews were written by AI agents reading the frames. For the 12 Dec videos one agent reviewed
each clip and a second checked every claim against the frames. For the tripod takes three agents
reviewed the steps, the filming, and the machine against its earlier clips; a second agent checked each
review against the frames, and a final agent settled the disagreements. They are drafts to check before
any step becomes a label.

## What was filmed

| Machine | Scan | Step videos | Notes |
|---|---|---|---|
| Hamilton Beach (black, dial on the front) | [IMG_1783](IMG_1783/report.md), 29 Nov, iPhone 17 Pro Max | [IMG_5259](IMG_5259/report.md), 12 Dec, handheld, iPhone 14 Pro Max; [IMG_0030](IMG_0030/report.md), tripod, with a walk around the machine at the end | Very likely the same unit throughout (no serial number is visible). In IMG_0030 the machine sits turned about 8 deg on the table compared with the scan (from the 3D placement) |
| Slim stainless, brand not visible (gauge, three buttons, steam knob on the side) | [IMG_1823](IMG_1823/report.md), 12 Dec, iPhone 17 Pro Max | [IMG_1826](IMG_1826/report.md), 12 Dec, handheld; [IMG_1837](IMG_1837/report.md) and [IMG_1843](IMG_1843/report.md), 13 Dec, tripod, IMG_1843 with a walk | IMG_1824 and IMG_1825 are not here. In IMG_1843 the machine sits about 2.4 deg and 1 cm off its 12 Dec pose on the table (from the 3D placement) |
| De'Longhi (black, four buttons) | the walk at the end of IMG_0031 | [IMG_5256](IMG_5256/report.md) and [IMG_5258](IMG_5258/report.md), 12 Dec, handheld, two demonstrators; [IMG_0031](IMG_0031/report.md), tripod, with a walk | Turned about 90 deg relative to the room since 12 Dec (in 3D, the room agrees on a pose about 90 deg from the machine's) |
| Fourth machine | none | none | |

IMG_0030 and IMG_0031 came through a Google Takeout export, which stripped the device, lens and
recording date from the files. They follow the revised protocol: 4K at
60 fps, SDR, a tripod, each step announced, and a walk at the end.

## The videos in numbers

| Video | Role | Video format | Zoom (35 mm eq.) | Dynamic range | Length | Frames registered | Reprojection | Focal length | Turns around the machine | Camera pitch (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| IMG_1783 | scan | 1080p30 | 33 mm (about 1.5x) | SDR, 0.02% clipped | 63 s | 113 / 127 | 0.79 px | 2596 px | 2.99 | 34 deg |
| IMG_1823 | scan | 1080p30 | 24 mm (1x) | HDR, 41% clipped | 55 s | 76 / 111 | 0.86 px | 1661 px | 2.97 | 36 deg |
| IMG_1826 | steps, handheld | 1080p30 | 24 mm (1x) | HDR, 32% clipped | 48 s | 90 / 96 | 0.83 px | 1661 px (fixed) | 0.09 | 13 deg |
| IMG_5256 | steps, handheld | 1080p30 | 24 mm (1x) | HDR, 33% clipped | 52 s | 105 / 105 | 0.57 px | 1666 px | 0.10 | 43 deg |
| IMG_5258 | steps, handheld | 1080p30 | 24 mm (1x) | HDR, 27% clipped | 37 s | 75 / 75 | 0.77 px | 1675 px | 0.11 | 40 deg |
| IMG_5259 | steps, handheld | 1080p30 | 24 mm (1x) | HDR, 42% clipped | 36 s | 72 / 72 | 0.54 px | 1691 px | 0.09 | 47 deg |
| IMG_1837 | steps, tripod, no walk | 4K30 | 25 mm (1x) | SDR, 0.18% clipped | 60 s | 0 / 120 | - | - | - | - |
| IMG_1843 | steps, tripod + walk | 4K30 | 25 mm (1x) | SDR, 0.03% clipped | 115 s | 228 / 231 | 1.19 px | 2987 px | 3.03 | 38 deg |
| IMG_0030 | steps, tripod + walk | 4K60 | not in the file; f fits 1x | SDR, 0.23% clipped | 122 s | 245 / 245 | 0.89 px | 3215 px | 1.95 | 11 deg |
| IMG_0031 | steps, tripod + walk | 4K60 | not in the file; f fits 1x | SDR, 0.24% clipped | 122 s | 243 / 243 | 0.86 px | 3214 px | 1.95 | 12 deg |

"Frames registered" counts the sharpest frame of every half second that COLMAP placed. "Clipped" is
the median share of pixels at 250 or brighter; HDR video decodes washed out and the white tables lose
their texture. The first six videos have no speech. In the four tripod takes each step is announced
("Step 1" to "Step 9", except that IMG_1843 says no "Step 1" and IMG_1837, which skipped the drip tray, calls steps 7-9 "Step 6" to "Step 8"); speech-to-text finds those times, though it mishears some words, step numbers included.

- **IMG_1823** loses most of its low ring: the camera tilts up at a featureless ceiling (42-48 s). Two
  registered frames (48.2 and 48.7 s) are placed under the table and should be left out of a splat.
- **IMG_1826**'s focal length is fixed to the scan's: left free, COLMAP found 1205 px, and that model
  fitted the scan worse. Five close-up frames at 27.9-34.3 s are mis-registered (placed under the
  table while they look down at it).
- **IMG_1837** has no model. A camera that never moves gives COLMAP no baseline to start from ("No good
  initial image pair"), which is why the later takes end with a walk around the machine.
- **IMG_1843**: with the walk, COLMAP also placed all 147 tripod frames, but the camera drifted during the steps (about 158 px in the image), so use each frame's own pose, checked on the machine.
- **IMG_0030 and IMG_0031**: each walk goes about twice around the machine, 10-32 deg above its centre,
  with no low or high ring. COLMAP placed every frame of both takes, the tripod frames included
  (245 of 245 and 243 of 243). On these clips the table finder first took the wooden floor for the
  table: the floor holds about five times the points of the white marble top. It now also accepts a
  sparser level slab when enough of it lies beyond the machine's footprint (`sfm.table_and_extents`).

## Videos of one machine in one frame

A single COLMAP model of a scan and its step video failed on these clips: the scan's cameras collapsed
onto one point, or were rebuilt about 40 deg wrong, while the reprojection error stayed under 1 px.
So each clip is reconstructed on its own, and each clip's model is mapped onto the model of the clip
that goes around the machine most through the 3D points their matched features share
(`cwar.capture.align`). Points shared on the machine mean the camera poses hold relative to the
machine, even where the room around it changed. When the room out-votes the machine (the machine was
turned on its table, or a rug's pattern repeats), the links on the machine are fitted on their own;
a second group with too little support on the machine or table is reported but not used for the placement.

| Placed | In | Agreeing points (machine / table / elsewhere) | Median residual | Result |
|---|---|---|---|---|
| IMG_5259 | IMG_1783 | 603 of 1933 (366 / 237 / 0) | 0.24% of the camera distance | Placed on the machine; the rest of the room no longer matches |
| IMG_1826 | IMG_1823 | 189 of 342 (57 / 67 / 65) | 0.34% | Placed; nothing moved between the scan and the steps |
| IMG_5256 | IMG_5258 | 956 of 8072 (489 / 375 / 92) | 0.32% | Placed on the machine; the room agrees on a placement 9% of the camera distance away, so the table and machine moved between the takes |
| IMG_1823 | IMG_1843 | 294 of 881 (233 / 55 / 6) | 0.68% | Placed on the machine. A second group of links, mostly on the table, agrees on a pose 2.4 deg and 1.2% away: the machine sits slightly differently on the table than on 12 Dec |
| IMG_0030 | IMG_1783 | 1419 of 2699 (1403 / 14 / 2) | 0.15% | Placed on the machine. A second group of 373 links, 356 of them on the table, agrees on a pose 8.2 deg and 5.4% of the camera distance away: the machine sits turned about 8 deg on the table compared with 29 Nov |
| IMG_5258 | IMG_0031 | 231 of 1238 (228 / 0 / 3) | 0.18% | Placed on the machine. A group of 159 room links agrees on a pose 91.6 deg away: the machine was turned about 90 deg in the room since 12 Dec |
| IMG_5256 | IMG_0031 | 111 of 2799 (111 / 0 / 0) | 0.15% | Placed on the machine, from the links on the machine fitted on their own. The largest group, 1361 links on the patterned rug beside the table, agrees on a pose 90.5 deg away |

Each joint folder (`joint-*/`) has each placed clip's cameras in the reference's frame
(`cameras_<video>_in_<reference>.json`) and a picture of the shared points (`links_<video>.jpg`). In `joint-delonghi-0031` that frame is the reduced IMG_0031 copy's (below), not that of `IMG_0031/cameras.json`.

The two newest joints use a reduced copy of IMG_0030 and of IMG_0031, each reconstructed on its own by a one-off script (the CLI has no option for it; each joint folder keeps its reduced model as `reduced_<video>_cameras.json`, `reduced_<video>_points3D.ply` and `reduced_<video>_sfm.json`): every 8th
frame of the still tripod part (the camera barely moves during it) and every walk frame.
Reconstructing all of IMG_0030's or IMG_0031's frames was slow here, with the two run side by side:
each took 50-60 min to match and 2-3 h to map.

## Steps in the tripod takes

The nine steps of the script, in seconds into each take (from the reviews; check before labelling):

| Step | Hamilton Beach (IMG_0030) | Slim stainless (IMG_1843) | De'Longhi (IMG_0031) |
|---|---|---|---|
| 1. Remove the water tank, then put it back | 3.5-10.9 (lifted 3.95, lowered back in 8.2-9.45) | 1.1-8.8 (lifted 2.9-3.6, lowered back in 6.9-7.4) | 3.2-11.0 (lifted 3.95-4.4, back in 7.45-11.0) |
| 2. Turn on the power | 14.85-15.95 | 12.6-14.5 | 15.2-16.35 |
| 3. Remove the portafilter | 21.0-23.5 (turn 21.6-21.85) | 18.6-23.2 (turn 19.7-20.4) | 21.0-24.85 (turn 21.6-22.2) |
| 4. Lock the portafilter in | 28.0-33.4 (turn 30.4-31.2) | 26.3-30.0 (turn 28.1-29.0) | 28.0-32.85 (turn 30.5-31.05) |
| 5. Press the brew button | 36.8-38.25 | 34.6-35.9 | 36.8-38.0 |
| 6. Pull out the drip tray, then push it back | 43.1-47.7 | 42.8-48.3 | 42.7-47.0 |
| 7. Swing the steam wand out | 56.6-58.9 (swing 57.65-58.3) | 55.2-58.2 (swing 55.8-56.6) | 55.85-58.0 (swing 56.3-56.9) |
| 8. Open the steam knob | 65.5-68.4 | 62.3-70.2 (turn 63.4-65.4) | 65.45-66.9 (turn 65.95-66.25) |
| 9. Close the steam knob, then swing the wand back | 71.2-74.5; the wand stays out | 70.2-72.8; the wand was moved back early (58.2-61.0), to vertical rather than its start lean | 71.3-72.95; the wand stays out |
| Not in the script | lid opened on the detached tank, 5.85-7.05 | grate lifted off (40.4-42.0) and put back (48.4-51.7) | lid opened on the detached tank, 5.95-7.4 |

All three reviews judge the takes usable with caveats. What they share:

- **Fast motions with short holds.** Most motions take under a second (the Hamilton Beach's unlock
  turn about 0.25 s, the De'Longhi's knob about 0.3 s), the portafilter gets no hold under the group head, and the tank and the tray are
  carried to the table instead of being held at the end of their travel.
- **The machine moves.** Locking the portafilter shoved the Hamilton Beach about 8 mm (31.9-32.6 s) and
  the De'Longhi up to about 16 mm (31.5 s); the stainless machine's table was knocked about 1 cm at
  52.1 s. Fit the machine's pose per stretch of frames, not the room's.
- **Hidden knob turns** in IMG_0030: the fist covers the knob while it turns, so
  its direction is inferred from the hand, not seen. In IMG_1843 the knob's dot can be read throughout.
- **No power-off press** in any take, and no tape measurements.
- **Privacy.** The demonstrator's face is in some frames of each take, and the walks show the rooms of
  the home; the reviews list the times. Blur faces, IMG_0031's fridge photos and IMG_1837's floor receipt (it shows a name), mask the walks' backgrounds, and trim IMG_1843's closing remark before sharing frames or video.

The handheld videos of 12 Dec, for comparison:

| Step | Hamilton Beach (IMG_5259) | Slim stainless (IMG_1826) | De'Longhi (IMG_5256 / IMG_5258) |
|---|---|---|---|
| Remove the water tank (slide) | 4.1-5.3 | 4.8-7.5 | 5.3-7.0 / 5.4-7.1 |
| Put the tank back (slide) | 10.2-14.8 | 13.4-18.7 | 12.4-16.7 / 10.5-13.9 |
| Open and close the tank lid (on the detached tank) | 6.2-10.1, swing | 9.3-12.3, lift off and put on | 8.5-12.1 / 8.0-10.5, swing |
| Turn on the power | not filmed | 35.9-36.6, a push button here | not filmed |
| Insert the portafilter (slide) | 21.2-22.4 | slide not visible (lift, then an unlock-way turn, 23.0-30.9) | 23.1-24.9 / 21.1-22.9 |
| Lock the portafilter (turn) | 22.4-26.5 | 30.9-34.0 | 24.9-40.0, the turn itself 36.0-37.0 / 25.6-28.3 |
| Remove the portafilter | not filmed | not filmed | not filmed |
| Press the brew button | 26.9-28.1 (assumed to be brew) | 35.3-35.9, again 36.6-37.6 | 40.2-42.4 / 28.9-31.4 |
| Pull out the drip tray | not filmed | not filmed | not filmed |
| Swing the steam wand out | not filmed | not filmed | not filmed |
| Open the steam knob | 29.0-31.0 (the dial, assumed steam) | direction not seen | not filmed / 36.1-37.5 |
| Close the steam knob | 31.7-33.1 | ends at the O mark, 37.9-46.9 | partial, left part-open / 35.3-36.1 |

## Before the next session

1. **Fourth machine:** one tripod take with the walk, as for the other three.
2. **Keep the machine still:** a non-slip mat or tape at its feet, the free hand off the machine, and
   let go of the portafilter once it locks.
3. **Slow down:** about 2 s per motion and a 1 s hold at both ends: the tank just above its seat, the
   tray at the end of its rails, the portafilter 3-5 cm under the group head, the wand at its stop.
4. **Finish the script:** say the machine's name, keep hands out of frame for 3 s at the start and the
   end, press power off after on, leave the tank lid shut, swing the wand back after step 9, and film the
   tape across the width, the height and group head to drip grate before the walk.
5. **Stand behind the far back corner** and reach round it; never lean over the top. This also keeps
   the face out of frame.
6. **Camera:** lens about 30 cm above the top, tilted about 25 deg down, 30-45 deg off the front on
   the wand side; no window behind the machine; AE/AF lock on the machine. IMG_0030 and IMG_0031 were
   low and flat (about 11-18 deg down, about 20 deg off the front); IMG_1843 was steep (about 40-45 deg).
7. **Knob:** turn it with the fingertips on the rim so the pointer stays visible.
8. **Walk:** keep the whole machine in frame, add a low pass at drip-grate height, and keep people,
   other machines and boxes out of view.

## Reproducing

```bash
pip install -e .[capture]
python -m cwar capture path/to/IMG_1823.mov path/to/IMG_1826.mov --out captures
python -m cwar capture captures/IMG_1823 captures/IMG_1826 --joint joint-slim-stainless --out captures
```

Give a step video filmed with the same phone and zoom as its scan the scan's focal length
(`--focal 1661`), as was done for IMG_1826. COLMAP runs on the CPU here: 5-35 min per handheld clip,
and up to an hour for matching two clips against each other. IMG_0030 and IMG_0031, the 4K60 takes with a walk, took
longer (see above); the reduced copy of a take (every 8th tripod frame and every walk frame) took
about 14 min.
