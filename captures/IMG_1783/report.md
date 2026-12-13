# IMG_1783

## Video

- File: `IMG_1783.MOV`, 122 MB, 63.2 s, audio yes
- Device: Apple iPhone 17 Pro Max, iOS 26.6.2, recorded 2026-11-29T17:40:12-0800
- Lens: iPhone 17 Pro Max back camera 6.765mm f/1.78; 35 mm-equivalent focal length in metadata: 33
- Stream: avc1 [1920, 1080] rotated 90 deg (frames [1080, 1920]), 30.0 fps, 1895 frames, BT.709 (SDR)
- Sharpness (Laplacian variance at 540 px short side): median 68.3, p10 26.7, p90 179.6
- Selected 127 frames (sharpest of every 15); median sharpness 112.9; 0 below the blur threshold of 30
- Blurry stretches (smoothed sharpness < 30): 15.3-15.5 s (min 21.6), 31.0-31.2 s (min 19.5), 34.3-34.6 s (min 21.0), 34.8-35.2 s (min 14.7), 35.8-36.0 s (min 15.3), 38.0-38.2 s (min 23.8), 38.9-39.3 s (min 23.4), 49.7-49.9 s (min 21.4), 52.1-52.3 s (min 20.5), 53.4-53.7 s (min 16.2), 53.9-54.1 s (min 17.0), 55.4-55.6 s (min 17.2), 55.9-56.2 s (min 15.6), 57.8-58.4 s (min 13.2)
- Brightness: median 128.7, range 76.7-160.6; clipped highlights median 0.02%, max 1.19%

## Reconstruction (COLMAP)

- 1 model(s). Main model: 113 of 127 frames registered, mean reprojection error 0.786 px, 9844 points, mean track length 6.68
- Camera 1: SIMPLE_RADIAL 1080x1920, f = 2596 px; metadata implies 1680 px (ratio 1.55)
- Unregistered stretches: 14.1-15.6 s, 38.5-39.0 s, 48.3-50.9 s, 54.1-54.6 s, 56.2-58.0 s
- Time: extract 42 s, match 207 s, map 56 s

## Coverage

Turns around the object: 2.99. Elevation above the object centre: 11.0 to 50.4 deg. Camera pitch (looking down): median 34.1 deg, range 17.8 to 41.6 deg. Largest azimuth gap over all frames: 28.1 deg (between 245.9 and 274.0 deg). Up is the support-plane normal (the averaged camera tilt was 4.56 deg off it); azimuth 0 is where the first registered frame stood.

| Ring | Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |
|---|---|---|---|---|---|---|
| 1 | 0.2-20.6 | 39 | 40.2 (30.0 to 50.4) | 37.9 | 1.16 | 65.7 deg |
| 2 | 21.0-43.2 | 44 | 31.7 (15.9 to 37.4) | 31.9 | 0.97 | 28.1 deg |
| 3 | 43.7-63.0 | 28 | 19.9 (11.0 to 37.0) | 23.2 | 0.77 | 84.4 deg |
| 4 | 62.0-62.0 | 2 | 28.5 (28.4 to 28.6) | 35.2 | 0.92 | 359.9 deg |

| Elevation band | Frames | Largest azimuth gap |
|---|---|---|
| below centre (<0 deg) | 0 | - deg |
| low (0-20 deg) | 17 | 176.9 deg |
| mid (20-40 deg) | 75 | 28.1 deg |
| high (>40 deg) | 21 | 127.6 deg |

## Scene (model units)

- Support plane (table top): 1976 points; object centre 0.9186 above it (0.199 x the median camera distance)
- Rough object extents above the plane: height 1.7339, width 1.4282, depth 2.1838 (sparse points in a cylinder around the centre; clutter inflates these)
- Blue ruler-like cluster 1: 1653 points, length 1.8382 (if it is a 12 in / 305 mm ruler end to end: 165.8 mm per unit, rough), 2.5 deg from the left-right axis

## Files

- `contact.jpg`: 24 evenly spaced selected frames
- `coverage.png`: camera positions and which frames registered
- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)
- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model

## Review (AI-assisted, 29 Nov footage reviewed on an earlier pass)

Three reviewers (reconstruction, capture protocol, labelling) read the frames in an earlier session; all
three judged the clip **usable with caveats**. Their findings are summarised here; they were not re-run
with the checker used for the other clips. Treat this as a draft.

**Verdict: usable with caveats** as the Hamilton Beach scan.

**What works**

- Three full rings (2.99 turns); the front is sharp at every distance.
- Textured marble table, sofa and floor give COLMAP plenty to match; colour is stable (SDR).
- Rest state largely met: lights off, dial at NO STEAM, tank, drip tray and portafilter in.
- Scale: one 12 in / 30 cm blue ruler lies flat in front, parallel to the front face, in about 45% of
  frames. Take the scale from its triangulated 0 and 12 in ticks, not from the ruler's ends.
- 1080p is enough for SAM and DINOv2 inputs; 4K would help hand-labelling precision (about 1-2 mm).

**Problems**

- **major**: Bursty motion blur on the lower and close passes (about 28-42 s and 47-59 s). The
  sharpest-frame selection used here works around most of it (113 of 127 frames register).
- **major**: No low view up under the group head, so the portafilter axis and the spout position are
  uncertain by several mm. *Fix:* a 10-15 s pass at drip-grate height, about 30 cm away, tilting up.
- **major**: The steam wand's pivot is hidden and the close views of that side (48-51 s) are smeared.
  *Fix:* a slow 10 s pass around the wand at about 30 cm plus one view looking up at the pivot.
- **major**: A static scan gives one pose per part; the direction and range of each motion need
  photos of each moving part at its end position.
- **minor**: The tape measurements (width, height, group head to drip grate) are not shown.
- **minor**: The glossy black panels, frosted tank and mirror-like top will be noisy in a splat; the
  machine is cut off in many ring-2 frames; a second person's feet and a shadow appear at 34-35.5 s.
- **minor**: Packaging is still on: a promotional card in the cup bay and a "REMOVE RED PLUG BEFORE
  USE" tag on the tank. Leave both out when naming parts.
- **minor**: Not verifiable from the video: that the machine was unplugged, that the portafilter sits
  at its lock stop, and that the wand is parked.

**Zoom.** COLMAP's focal length (about 2596 px) is 1.55x what the 33 mm-equivalent metadata implies,
the same in every third of the clip. The 1x clips filmed on 12 Dec with the same model of phone come
out at 1661-1691 px, so this scan was recorded at about 1.5x zoom. Film every machine at 1x.

**Since then (12 Dec).** The step video IMG_5259 was placed in this scan's frame through 366 shared
points on the machine and 237 on the table (see `../joint-hamilton-beach/report.md`), so the machine had
not moved on its table. The room around the table differs, though: the furniture was rearranged or the
table was moved. The checker of IMG_5259 also found two marks under the panel above the group head, a
"POSITION" arrow with a portafilter icon and a lock icon with a rotation arrow, which give reference
angles for inserting and locking the portafilter.
