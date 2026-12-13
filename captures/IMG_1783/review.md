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
