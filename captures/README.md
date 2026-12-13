# Espresso-machine captures

Phone videos for the four-machine evaluation, processed with `python -m cwar capture`
(`python/cwar/capture/`, described in `docs/pipeline.md`). Each folder has a `report.md` with the
video's metadata, blur, COLMAP reconstruction and camera coverage, and a review of the frames. The raw
videos, extracted frames and COLMAP models stay local (`work/`, not committed); running the command on
the videos regenerates them.

The reviews were written by AI agents reading the frames: one reviewed each clip and a second checked
every claim against the frames. They are drafts to check before any step becomes a label.

## What was filmed

| Machine | Scan | Step video(s) | Notes |
|---|---|---|---|
| Hamilton Beach (black, dial on the front) | [IMG_1783](IMG_1783/report.md), 29 Nov, iPhone 17 Pro Max | [IMG_5259](IMG_5259/report.md), 12 Dec, iPhone 14 Pro Max | Same unit, same spot on the same table; the room around the table changed |
| Slim stainless, brand not visible (gauge, three buttons, steam knob on the side) | [IMG_1823](IMG_1823/report.md), 12 Dec, iPhone 17 Pro Max | [IMG_1826](IMG_1826/report.md), filmed 45 s after the scan | IMG_1824 and IMG_1825, taken in between, are not here |
| De'Longhi (black, four buttons) | none | [IMG_5256](IMG_5256/report.md) and [IMG_5258](IMG_5258/report.md), 12 Dec, two demonstrators | The scene was reset between the two takes |
| Fourth machine | none | none | |

## The videos in numbers

| Video | Role | Zoom (35 mm eq.) | Dynamic range | Length | Frames registered | Reprojection | Focal length | Turns around the machine | Camera pitch (median) |
|---|---|---|---|---|---|---|---|---|---|
| IMG_1783 | scan | 33 mm (about 1.5x) | SDR | 63 s | 113 / 127 | 0.79 px | 2596 px | 2.99 | 34 deg |
| IMG_1823 | scan | 24 mm (1x) | HDR, 41% clipped | 55 s | 76 / 111 | 0.86 px | 1661 px | 2.97 | 36 deg |
| IMG_1826 | steps | 24 mm (1x) | HDR, 32% clipped | 48 s | 90 / 96 | 0.83 px | 1661 px (fixed) | 0.09 | 13 deg |
| IMG_5256 | steps | 24 mm (1x) | HDR, 33% clipped | 52 s | 105 / 105 | 0.57 px | 1666 px | 0.10 | 43 deg |
| IMG_5258 | steps | 24 mm (1x) | HDR, 27% clipped | 37 s | 75 / 75 | 0.77 px | 1675 px | 0.11 | 40 deg |
| IMG_5259 | steps | 24 mm (1x) | HDR, 42% clipped | 36 s | 72 / 72 | 0.54 px | 1691 px | 0.09 | 47 deg |

"Frames registered" counts the sharpest frame of every half second that COLMAP placed. "Clipped" is
the median share of pixels at 250 or brighter; HDR video decodes washed out and the white tables lose
their texture. None of the six has speech in its audio, so no step was narrated.

- **IMG_1823** loses most of its low ring: the camera tilts up at a featureless ceiling (42-48 s). Two
  registered frames (48.2 and 48.7 s) are placed under the table and should be left out of a splat.
- **IMG_1826**'s focal length is fixed to the scan's: left free, COLMAP found 1205 px, and that model
  fitted the scan worse. Five close-up frames at 27.9-34.3 s are mis-registered (placed under the
  table while they look down at it).

## Step videos in their scans' frames

A single COLMAP model of a scan and its step video failed on these clips: the scan's cameras collapsed
onto one point, or were rebuilt about 40 deg wrong, while the reprojection error stayed under 1 px.
So each clip is reconstructed on its own, and the step video's model is mapped onto the scan's through
the 3D points their matched features share (`cwar.capture.align`). Points shared on the machine mean
the step video's camera poses hold relative to the scanned machine.

| Step video | Placed in | Agreeing points (machine / table / elsewhere) | Median residual | Result |
|---|---|---|---|---|
| IMG_5259 | IMG_1783 | 603 of 1933 (366 / 237 / 0) | 0.24% of the camera distance | Placed on the machine; the rest of the room no longer matches |
| IMG_1826 | IMG_1823 | 189 of 342 (57 / 67 / 65) | 0.34% | Placed; nothing moved between the scan and the steps |
| IMG_5256 | IMG_5258 (no scan yet) | 956 of 8072 (489 / 375 / 92) | 0.32% | Placed on the machine; the room agrees on a placement 9% of the camera distance away, so the table and machine moved between the takes |

Each joint folder (`joint-*/`) has the step video's cameras in the scan's frame
(`cameras_<video>_in_<scan>.json`) and a picture of the shared points (`links_<video>.jpg`).

## Which planned steps exist

The plan needs about nine steps that every machine shares. Times are seconds into each step video
(after the check):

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

So all three machines have the tank, the portafilter insert and lock, the brew button and a knob turn.
None has the portafilter removal, the drip tray or the steam wand, and only the stainless machine has
power on. The knob steps are the weakest everywhere: fingers cover the pointer and the camera moves.

## Before the next session

1. **Camera settings for every clip:** HDR Video off (Settings > Camera > Record Video), 1x, exposure
   and focus locked (long-press the machine), Enhanced Stabilization and Action Mode off. 4K for scans;
   60 fps for step videos.
2. **Missing scans:** the De'Longhi (at rest, on its table, with a ruler or tape and a patterned cloth
   underneath) and the fourth machine.
3. **Missing steps, on every machine:** remove the portafilter, pull out the drip tray, swing the steam
   wand out, and open and close the steam knob as two separate steps. Add power on where the machine
   has a switch or button.
4. **Step videos as the protocol asks:** a tripod at chest height, 30-45 deg off the front, the camera
   still within each step; say "Step N: ..." before each step; move slowly, hold each end position for
   a second, and keep fingers off the knob's pointer and the hinge. Start and end every take at the
   scan's rest state.
5. **Measurements on camera:** width, height, and group head to drip grate with the tape, 2-3 s each.
6. **Stainless scan (IMG_1823):** add a mid ring, a low ring just above the table and a pass under the
   group head, with newspaper or a cloth around the machine, if the machine has not moved since
   IMG_1826. Otherwise redo the scan. Upload IMG_1824 and IMG_1825.
7. **Hamilton Beach (IMG_1783):** a low pass under the group head, a slow pass around the steam wand,
   and photos of each moving part at its end position. They can be placed in the scan's frame like
   IMG_5259 was, through the machine itself.

## Reproducing

```bash
pip install -e .[capture]
python -m cwar capture path/to/IMG_1823.mov path/to/IMG_1826.mov --out captures
python -m cwar capture captures/IMG_1823 captures/IMG_1826 --joint joint-slim-stainless --out captures
```

Give a step video filmed with the same phone and zoom as its scan the scan's focal length
(`--focal 1661`), as was done for IMG_1826. COLMAP runs on the CPU here: 5-35 min per clip, and up to
an hour for matching two clips against each other. The six videos took about two hours on a 22-thread
laptop.
