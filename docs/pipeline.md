# Semantic splats: capture, lifting, part maps (Section 5.1)

This stage turns a capture of a **reference instance** into a *part map*: per-Gaussian part identities,
part frames, multi-view DINOv2 descriptors and a part-adjacency graph. Authoring (5.2) anchors content
to these parts, and transfer (5.3) matches them on other instances.

## Inputs

An instance folder holds the same layout whether the data is real or procedural:

```
<instance>/
  splat.ply              3DGS PLY in the INRIA layout (any 3DGS trainer)
  train/cameras.json     poses of the training images, in the splat's world frame
  train/rgb/<name>.png   the training images
  test/...               a few held-out views (for the view-consistency check)
  object.json            optional: ground truth for synthetic data or annotated targets
```

A real capture prepared with `scripts/real/prep_instance.py` and annotated by hand has more:

```
  prep.json              how the instance was made: scale, crop, and "normalised" (the frame, see below)
  heldout/               test photos the splat never saw (cameras.json + rgb/); test/ is a copy
  lifted/                the lifted part map (cwar lift; cwar merge-parts --in-place keeps lifted_raw/)
  object.json            after annotation: parts, the right spot of each task step (anchors_gt), hidden parts
  gt_part.npy            after annotation: one part label per Gaussian (-1 = none), so splat.ply stays untouched
  live/                  after annotation: the test photos as evaluation frames (rgb/, gt/, depth/, sam/, hidden.json)
  annotation/            the annotation tool's report.json, the clicks it used and the check pictures
  guidance.json          the guidance package authored on lifted/ from the right spots
  spots/                 pooled spot descriptors of the dense methods, one file per package and extractor
```

`live/hidden.json` names, per photo, the parts that were taken out or covered; their spots count as not
visible in that photo. How these files are made is in `scripts/real/README.md`.

The annotation runs in stages (`spots`, `parts`, `object`, `live`, `names`, `guidance`;
`scripts/real/annotate_instance.py --stages`). Three things were added on 2026-12-24:

- Stage `spots` reads no part clicks. Run alone (`--stages spots`), it takes a clicks file that has spots and
  no part clicks, so spots that were proposed before anybody clicked the parts
  (`scripts/real/propose_spots.py`, a first pass by an AI model) can be checked in their second photo. Every
  other stage still refuses such a file. Built; tested on procedural data (`python/tests/test_annotate.py`).
- In a check picture the number at a spot is its step, counted from 1. Steps that share a spot are numbered
  together ("2, 10") instead of one number drawn over the other. Built; tested on procedural data (the same
  file).
- A task with more steps on the same parts needs no new clicks. `scripts/real/extend_task.py` writes its
  clicks file from the clicks of the shorter task (a new step takes the spot of the step already on its
  part), and only the stages `spots`, `object` and `guidance` run again, on a copy of the instance. Built;
  tested on procedural data (`python/tests/test_extend_task.py`); run on the real machines for the ten-step
  espresso task (`scripts/real/task_espresso_script.json`): both copies in `data/real/espresso-script/` get
  10 of 10 spots `checked_ok` and a guidance package of ten anchors. The ten steps are the lead's default,
  not the study owner's choice. The commands are in `scripts/real/README.md`.

`cwar.io.cameras.load_cameras` also reads INRIA `cameras.json`, COLMAP text models and nerfstudio
`transforms.json`. The poses must be in the same frame as the splat. INRIA's `train.py` output already is. For nerfstudio's splatfacto,
export the splat with `ns-export gaussian-splat` and use the `transforms.json` the model was trained on.

### Capturing a real object

1. Walk around the object with a phone, two to three rings at different heights, 60 to 120 s of 4K
   video. Keep the object fully in frame; avoid motion blur.
2. Check the video and get the frames and poses:

   ```bash
   pip install -e .[capture]                      # OpenCV + pycolmap
   python -m cwar capture path/to/IMG_1234.MOV --out captures
   ```

   This keeps the sharpest frame in every half second, runs COLMAP on them and writes
   `captures/IMG_1234/report.md`: device and lens, blur, registered frames, rings and elevations,
   azimuth gaps and the stretches of video that did not register (`cwar.capture`). A step video or an
   extra pass is placed in its scan's frame with
   `python -m cwar capture captures/IMG_1234 captures/IMG_1240 --joint machine1 --out captures`: the
   clips are matched against each other and each clip's own model is mapped onto the scan's through
   the 3D points they share, and the report says whether those points lie on the machine (it did not
   move) or only on the room. A single joint COLMAP model is not used; on real captures it rebuilt the
   scan wrongly with a low reprojection error. Give a step video filmed with the same phone and zoom
   as its scan the scan's focal length (`--focal 1661`): close, one-sided footage barely constrains it.
   Then train 3DGS on `captures/<name>/work/frames` and the model in `work/sfm/sparse/<id>` (INRIA,
   gsplat or splatfacto, 30k iterations), leaving out frames the report lists as registered below the
   table top.
3. Crop the splat to the object: `GaussianCloud.crop(lo, hi)` or any splat editor. Gravity should be
   +Y: the runtime and the default label placement assume Y up.
4. Copy the PLY, `cameras.json` and the images into the layout above.

For the espresso machines, steps 2 to 4 are scripts: `scripts/real/rebuild_work.py` rebuilds a work
folder from the video and the committed exports, `train_splat.py` trains the splat, and `prep_instance.py`
scales, crops and frames the instance. The commands are in `scripts/real/README.md`. A rebuilt work folder has
no tracks: `cwar capture` refuses to analyse, report on or map it again unless it decodes and maps the video anew.

### The instance frame and held-out views

Two machines can only be compared without an alignment when both sit in the same kind of frame. With
`--normalise`, `prep_instance.py` puts a real capture in the **canonical object frame**: +Y up, metres
(from the ruler), +Z the machine's front, origin on the table under the centre of its footprint. It fits
the footprint of the Gaussians just above the table (`cwar.capture.instance.normalised_frame`), re-crops
in the new frame and repeats until it settles. `prep.json` records the fit under `normalised`: the yaw,
the shift, `yaw_trim_spread_deg` and `ambiguous`. Without `--normalise`, +Z points at the tripod camera,
the origin is under the point the cameras looked at, and the frame is not canonical.

Procedural instances are generated in the canonical frame. `cwar export` writes the frame into the export
(`frame: {"canonical", "source", "ambiguous"}`), and the transfer and the evaluation switch the canonical
alignment on from it (`docs/transfer.md`, *Canonical frame*). Normalise both machines of a pair or neither.

Check the fit. `prep_instance.py` prints a warning when the footprint fit is not reliable, and the exit
code stays 0. Both real machines printed it, and the capture reviewer later measured the De'Longhi frame
about 18 degrees off the machine's front (2026-12-22): a warning is a reason to look at a top view before
going on. `prep.json` also records under `top` how far the top quarter of the machine is turned in the
frame (`cwar.capture.instance.top_rectangle`, the smallest rectangle round it seen from above), and a
normalised frame whose top is turned more than 4 degrees gets a warning of its own. When the footprint
gave the wrong front, `--yaw DEG` turns the frame about +Y after the normalisation (counter-clockwise seen
from above), and `--yaw` with the `top` angle squares the top. The De'Longhi is prepared with `--yaw 18.5`
since 2026-12-23; its top then reads -1.0 degrees. A turned normalised frame stays canonical.

**Held-out views.** `train_splat.py --holdout-every N` keeps every Nth walk view out of training, and
`--heldout-frames a,b,c` adds frames by name, also tripod frames from before the walk (the machine at
rest, parts taken out). `--train-frames` keeps the frames the clicks are made on in training.
`prep_instance.py` then writes the held-out views to `heldout/` (and a copy to `test/`), in the same frame
and layout as `train/`. Lifting reads `train/` only, so the held-out views are new to the part map too.
Their depth is rendered from the splat, which shows the complete machine: in a photo with a part taken
out, mark the part hidden.

## Lifting

```bash
python -m cwar lift data/synth/bicycle/ref --masks sam --features dinov2
```

`cwar.lifting.lift.Lifter` performs these steps without any training:

1. **Votes.** Every training view is rasterized once with the pure-PyTorch tile rasterizer
   (`cwar.gs.raster`). It pulls the one-hot SAM mask signal and PCA-reduced DINOv2 features back onto
   the Gaussians through the exact 3DGS blending weights. This is the closed form behind FlashSplat and
   LUDVIG.
2. **Visibility.** A Gaussian counts as observed in a view only if the peak transmittance in front of
   it is at least 0.2. Occluded Gaussians otherwise inherit the occluder's mask through a sliver of
   blending weight.
3. **Association.** Masks have arbitrary ids per view. They are associated across views by 3D overlap
   along a camera tour, which is greedy, Gaga-style association.
4. **Split check.** An early SAM mask that merged two parts produces one group that later masks of
   both parts join. Such a group is consistently divided between two masks across views, so it is cut
   along the leading singular vector of that split pattern.
5. **Cleanup.** Spatial connected components, removal of tiny parts, kNN label propagation, and a
   re-vote of all masks against the partition.
6. **Part map.** Object-aligned part boxes (the anchor frame), PCA OBBs, multi-view part descriptors
   pooled inside each part's rendered footprint, and a contact-based adjacency graph.
7. **Merge evidence.** For every pair of final parts, how many views had one mask holding both and how
   many kept them apart. It is only recorded with the part map (the partition does not depend on it), so
   that `cwar merge-parts` can merge over-split pieces later without lifting again. The thresholds are
   `LiftConfig.comember_*`; the command line of `cwar lift` is unchanged.

The part descriptors have the size of the feature extractor (`--features`: 384 numbers for dinov2-small, 18
for handcrafted). The evaluation and the transfer service must run the extractor a reference was lifted
with; otherwise they stop with one line that names both sizes.
That check compares the number of values only. Tiled DINOv2 tokens (`TiledDinov2Features`) have the 384 values
of the standard ones and describe patches of another size, so a part map lifted with the standard extractor
must not be matched with them; only the spot descriptors of the dense methods name their tiling and refuse
another one.

Why mask-level association rather than local agreement statistics: evidence between neighbouring
Gaussians across a junction is biased. Junction pixels are often unlabelled when SAM separates two
parts, but covered when SAM merges them, so per-edge statistics fuse parts. Both alternatives were
implemented and measured during development (see the benchmark below) and were dropped.
`--assoc masks` keeps a 3D-IoU mask-graph variant for comparison.

### Lifting quality on procedural data

Bicycle reference, 48 views at 640x480, scored against ground-truth parts (mean best IoU over
observable parts, adjusted Rand index):

| masks | association | mean IoU | ARI |
|---|---|---|---|
| ground truth | greedy + split | 0.86 | 0.90 |
| ground truth with SAM-like corruption (merges, splits, drops, eroded edges) | greedy + split | 0.68 | 0.74 |
| SAM ViT-B on the renders | greedy + split | 0.37 | 0.38 |

The SAM row is limited by SAM, not by the lifting. On these renders SAM never segments the thin stays
and labels each wheel as one disc. Real captures at phone resolution give SAM far more pixels per part.
The authoring tool can merge parts and rename them, which fixes over-segmentation by hand.

### SAM

`cwar.perception.sam_amg.FastSamAMG` reimplements SAM's automatic mask generator on transformers'
`SamModel`. It uses a point grid, three masks per point, predicted-IoU and stability filtering, box
NMS, optional crop layers, and fp16 on CUDA. It runs at about 2.3 s per 640x480 image on an RTX 4060
Laptop GPU; the generic transformers `mask-generation` pipeline was far slower in our runs. Masks are
cached under `<split>/sam/`.

## View-consistency check (the ComplicitSplat measurement)

```bash
python -m cwar consistency data/synth/bicycle/ref --masks sam
```

On held-out views, `cwar.lifting.consistency` reports three things:

- **Rendered agreement.** Rendered part labels are matched (Hungarian on IoU) to fresh masks, giving a
  per-part IoU and pixel accuracy.
- **Identity consistency.** For each Gaussian, the share of held-out views in which the mask it falls
  in maps to its own part.
- **View dependence.** Each part's spherical-harmonic energy relative to DC, plus the dispersion of its
  DINOv2 descriptor across viewpoints.

Parts that are outliers on view dependence are flagged. Their appearance, and any descriptor matching
against them, changes with viewpoint, which is exactly what a ComplicitSplat-style camouflage exploits.
The report goes to `lifted/consistency.json` and its summary into the part map metadata.

## Outputs

`<instance>/lifted/partmap.json` + `partmap.npz` (`cwar.lifting.parts.PartMap`):

| field | meaning |
|---|---|
| `gaussian_part` (N) | part id per Gaussian, -1 unassigned |
| `parts[i].box_center`, `box_half` | object-aligned part box: the anchor frame |
| `parts[i].obb_*` | PCA oriented box (highlighting) |
| `descriptors` (P,D) | mean DINOv2 descriptor per part |
| view descriptors | up to 12 per part, from the best-observed views |
| `contact` / `adjacency` | Gaussians of part a touching part b; strength in [0,1] |
| `meta.gt_eval` | synthetic data only: lifting scored against ground truth |
| `comembership`, `coobserved`, `coseparated` (P,P) | merge evidence (in `partmap.npz`; absent in part maps lifted before it existed) |
| `meta.merged_from`, `meta.merge` | after `cwar merge-parts`: the lifted ids of each merged part |

`python -m cwar export <instance> --out data/instances/<cat>/<inst>` writes the runtime assets:
`splat.cwsplat` (positions, covariances, colours, part ids) and `partmap.json` (part frames, adjacency,
surface samples per part, registration landmarks). Use `--gt` for a target instance whose
parts were annotated rather than lifted. The export's `partmap.json` also records what the transfer
service needs to know about the capture:

| key | meaning |
|---|---|
| `source` | the instance folder the export was made from (the server reads `lifted/` and the labels there) |
| `role` | `reference` (lifted parts) or `target` (`--gt`: annotated parts) |
| `partmap_stamp` | reference exports: which lifted part map the part ids belong to. The server refuses (409) an export whose stamp differs from `<source>/lifted` |
| `frame` | whether the instance frame is canonical (see above) |
| `bounds` | the box of the splat |
| `task`, `model` | the task the instance is annotated for, and the product model of a real machine (two units of one model share it) |
| `spots` | `--gt` exports: the right spot of each task step (`step` counted from 0, `part_id`, `position`) |
| `points_voxel_m` | the voxel of the surface samples (0.004). Absent in exports made before 2026-12-22 |

The surface samples (`points`) are one opaque Gaussian per occupied 4 mm voxel of each part. A part with
fewer than 400 occupied voxels keeps one Gaussian per voxel and is topped up with random others of its
own to 400 (or to all of its Gaussians, if it has fewer). A thin part thus keeps a sample in every voxel
its Gaussians occupy; 400 random Gaussians left holes in the Hamilton Beach steam wand. A part that would
get more than 20,000 samples gets a coarser voxel (1.25 times larger, until it fits). Which Gaussian of a
voxel is kept is random but reproducible (seed 0). The samples are within about one voxel of each other
only where the part's Gaussians are that dense: on the two real machines every part's sample spacing (the
median distance from a sample to the nearest other sample of the part) is at most 3.0 mm (2.97 mm on the
De'Longhi water tank), but on the procedural instances it is 11 to 12 mm on the cabinet's side, top and
bottom panels and shelf (7.5 mm on its back panel) and about 10 mm on the bicycle's spokes.
The runtime lifts pixels onto these samples, and finds the gaze AOI and highlights parts with them
(`docs/runtime.md`); the server scores against them when the capture's labels are not at hand
(`docs/transfer.md`). Exports made before this change (2026-12-22) lack the key
`points_voxel_m` and hold at most 400 random samples per part, with a spacing of 5.0 and 6.3 mm on the two
real machines' bodies; export them again. Exported as targets with the new code (on copies), the two real
machines get 17,099 and 19,428 samples (De'Longhi, Hamilton Beach), 9,681 and 11,411 of them on `body`,
and `partmap.json` grows from about 200 kB to 1.1 and 1.3 MB. The default landmarks (extreme samples) move
slightly with the new samples, and study plans baked from instances exported again differ slightly (anchor
points snapped to the samples, landed parts); `splat.cwsplat` does not change.

Export again after every lift, merge, annotation or new preparation of the instance. An export rewrites
`partmap.json`: what the authoring view changed in it (renamed parts, concepts, merge aliases, landmarks
placed by hand) is lost and has to be done again (`edits.jsonl` beside it keeps a log of part edits).

## Merging over-split parts (`cwar merge-parts`)

```bash
python -m cwar merge-parts data/real/espresso/delonghi                  # -> <instance>/lifted_merged, for looking at
python -m cwar merge-parts data/real/espresso/delonghi --in-place       # -> <instance>/lifted, original kept as lifted_raw
```

A real scan lifts into a few hundred pieces (179 and 260 on the two espresso machines). `merge-parts`
merges the pieces of one part using the merge evidence: average linkage over the pairs the training masks
saw together, with a veto for any pair that the masks keep apart (`--min-pair-agreement`). Parts must
touch or be close (`--contact-gap`, `--no-contact`). Names are never mixed: two pieces with different
names stay apart, and a named part does not take in an unnamed piece more than ten times its size, so a
named button cannot swallow the body. So name the parts first.

| option | default | meaning |
|---|---|---|
| `--from` | `lifted` | the part-map folder to merge |
| `--out` | `lifted_merged` | where the merged map goes, inside the instance unless absolute |
| `--in-place` | off | write to `<instance>/lifted`; the source is first copied to `lifted_raw`. A second merge then starts `--from lifted_raw --in-place` |
| `--overwrite` | off | replace a part map already in `--out` |
| `--add-evidence`, `--masks` | off, `sam` | compute the evidence first, from the cached training masks, for a part map lifted before it was recorded |
| `--min-comembership` | 0.65 | mean agreement a merge needs |
| `--min-pair-agreement` | 0.3 | no pair across two groups may agree less |
| `--min-view-share` | 0.25 | mean share of co-observed views in which the masks held both |
| `--min-coobserved` | 3 | deciding views a pair needs to count |
| `--contact-gap` | 0.5 | how close (box to box, in units of the smaller part) parts must be; 0 = touching |
| `--max-group-size` | 48 | lifted pieces per merged part |
| `--target-parts` | none | stop once this few parts are left |
| `--names` | `absorb` | `absorb`: a named part takes in unnamed pieces; `freeze`: named parts stay as lifted |
| `--guidance`, `--guidance-out` | none | remap a guidance package authored on the source map onto the merged one |

It writes `merge_report.json` beside the merged map (parts before and after, group sizes, per named part
the pieces it absorbed). The server, the export and the authoring read `<instance>/lifted` only, so a
merge is used only when written `--in-place`; then export again and author again (or pass `--guidance`),
and restart `cwar serve`. None of the thresholds has been tuned on a real scan, and no merge was run on
the two real machines.

## Evaluating transfer

What the methods are and how a placement is scored is in `docs/transfer.md`. This section lists the two
commands and what they write.

### `cwar eval`: one reference per category

```bash
python -m cwar eval --root data/synth --masks sam --out data/results/eval_sam
```

For each category, the reference `<root>/<category>/ref` against its targets `t*`. The first target is
the calibration split, the others are held out.

| option | default | meaning |
|---|---|---|
| `--root`, `--categories`, `--out` | `data/synth`, all three, `data/results/eval` | where the instances are and where the results go |
| `--methods` | all 11 | comma-separated |
| `--masks` | `sam` | live-frame segments: `sam`, `gt`, `gt-noisy` |
| `--features` | dinov2 if its weights are present | must be the extractor the references were lifted with |
| `--frames` | all | only the first N frames of every target |
| `--tolerance` | 0.03 | correct-placement tolerance in metres |
| `--no-depth`, `--no-calibrate` | off | 2D live regions; code-default confidences |
| `--fallback-confidence` | `hit_rate` | `not_visible` gives a geometry fallback P(not visible) as its confidence, as the first profiles did |
| `--canonical` | `auto` | per pair from the instances, or `on` / `off` for every pair |
| `--boot` | 2000 | bootstrap resamples for the intervals (0 = none) |
| `--spot-cache` | inside each reference | folder for the pooled spot descriptors of the dense methods |
| `--lifted` | `lifted` | the part-map folder of the references (its guidance file is used) |

It writes `records.jsonl`, `summary.json`, `summary.md` and one `profile_<method>.json` per method.

### `cwar eval-pairs`: every ordered pair of machines

```bash
python -m cwar eval-pairs --root data/real/espresso --out data/real/eval/pairs --masks sam --spot-cache data/real/eval/spot_cache
```

Every folder under `--root` with a lifted part map, the guidance package authored on it and training views
is a reference. Every folder with ground-truth labels, marked right spots and evaluation frames (labels and
depth in `--split`, default `live`) is a target. Every ordered pair with the same task is evaluated, a
machine against its own test photos included. The kind of each pair is `same_machine` (the same folder),
`same_model` (equal, non-empty `model` in `object.json`) or `different_model`.

| option | default | meaning |
|---|---|---|
| `--root` | required | the folder whose subfolders are the instances |
| `--instances` | all | comma-separated folder names inside `--root` |
| `--out` | `data/results/pairs` | |
| `--methods`, `--masks`, `--features`, `--frames`, `--lifted`, `--canonical`, `--boot`, `--no-depth`, `--spot-cache` | as for `cwar eval` | |
| `--placements FILE` | none | a file of pin positions made outside the pipeline (by a person, by an AI model that was shown the photo), scored beside the methods under the method name the file gives. May be given several times. See *Placements from files* below |
| `--methods none` | | score the `--placements` files only: no feature extractor, no masks, no GPU |
| `--split` | `live` | the evaluation split of the targets |
| `--calibration` | `leave-machine-out` | where a pair's confidences are fitted: on the pairs without its target machine; `within-target` on every second frame of the pair itself (optimistic for a new machine); `none` |
| `--min-n` | 100 | labelled placements a fitted value needs; fewer is listed as insufficient. Also the mark `*` in the table of error profiles |
| `--target-precision` | 0.5 | the precision the show threshold has to reach |
| `--show-method` | `hybrid` when it runs, else `full` | the method the show threshold is chosen for |
| `--min-shown` | 10 | placements a show threshold must show to be chosen |

With two machines, leave-machine-out fits each pair on the other machine against itself only: no
`different_model` value can be fitted out of sample, and those pairs run with same-machine values. The
summary's folds table and warnings say so.

It writes five files and one folder:

| file | content |
|---|---|
| `records.jsonl` | one row per method, pair, frame and anchor, under the calibration of `--calibration` |
| `records_show.jsonl` | every pair once more under the values of `calibration.json` itself, show method only (fold `all-pairs`): the records the show threshold is chosen on, in sample. Empty when no method has a show threshold |
| `summary.json`, `summary.md` | by kind of pair and by pair: shares with intervals, the pins on spots that are not visible, the oracle-alignment residual (how far apart the two layouts are after the best alignment fitted on the spots themselves), the calibration per fold, the placements read from files and how many photos they cover, the error profiles in short, warnings |
| `calibration.json` | fitted on all pairs: the file the server reads (`docs/transfer.md`, *The calibration file*) |
| `profiles/<kind of pair>/<method>.json` | one error profile per method and kind of pair, in the format `cwar plan --profile` reads. See *Error profiles of the pairs* below |

Folders written before the fixes of 2026-12-22 (for example `data/real/eval/pairs-redo5`;
`data/real/eval/pairs-final` is the same run made again after them) have four files: no
`records_show.jsonl`, skipped steps and the oracle residual's spots numbered from 0, and another wording
of an unreached show threshold.

Folders written before 2026-12-24 (for example `data/real/eval/pairs-yaw`) have no `profiles` folder, and
their `summary.json` has no `external` and no `profiles` key. `data/real/eval/pairs-ai` (2026-12-24) is the
same evaluation run again with the new code and two placement files: its records of the 11 methods equal
those of `pairs-yaw` in every scoring field, and it has the `profiles` folder. A `profiles` folder is not
emptied first: a profile left by an earlier run into the same `--out`, for a method the new run does not
have, stays there. Use a new `--out` for a run with other methods.

Both commands refuse a wrong use with one line, exit 1 and write nothing: an `--out` that is a file,
unknown methods, `--frames` below 1 (`cwar eval`), a reference lifted with other features, and for
`eval-pairs` a target whose `hidden.json` is broken or names a part or photo the target lacks, a placements
file that is missing, breaks its format or does not fit the run (see *Placements from files*), and
`--methods none` without a placements file. A machine
without `anchors_gt` is not used as a target, and a pair of machines with different tasks is skipped;
`summary.md` lists both with the reason. When no pair is left, `eval-pairs` stops with one line, "there is
no pair to evaluate", which gives every machine's reasons and the skipped pairs.

#### Placements from files (`--placements`)

A placements file holds pin positions that did not come from the pipeline: a person clicked them, or an AI
model that was shown the photo named them. `eval-pairs` scores them through the same code as the placements
of its own methods: the pixel is lifted with the frame's depth, the part it lands on is read from the labels,
the distance to the right spot is measured and the taxonomy gives the class. The records have `source`
`"external"`. The format is `cw-placements`, version 1:

```json
{"format": "cw-placements", "version": 1, "method": "ai_text", "note": "free text",
 "placements": [{"target": "hamilton-beach", "frame": "03629", "step": 2, "uv": [612.4, 705.1],
                 "confidence": 0.9, "visible": true, "reference": "delonghi"}]}
```

| key | meaning |
|---|---|
| `method` | the name the records appear under: letters, digits, `_`, `-`, `.`. Not the name of a method of the evaluation, not `none` or `pooled`, and two files of one run may not share it. Case is ignored in all three: the name is also the name of the profile file, and `Full.json` is `full.json` on Windows |
| `note` | optional free text, copied into the report |
| `placements` | a list with at least one placement. The keys below are those of a placement; any other key is refused |
| `target` | the folder name of the target instance |
| `frame` | the name of a frame of the evaluated split, with or without its extension |
| `step` | the step number, counted from 1 as everywhere in the evaluation |
| `uv` | the pixel `[u, v]` in the photo as the instance stores it (not the full-size photo), or `null` when the method placed nothing. The key must be there |
| `confidence` | optional, in [0, 1]. Without it the record's `confidence` is `null` and the confidence measures (AUROC, ECE, the mean confidence of a profile) leave the record out |
| `visible` | optional. `false`: the method said the spot cannot be seen. The record gets `p_not_visible` 1.0 (0.0 for `true`, `null` when left out) and the pin is scored all the same |
| `reference` | optional. Given: the placement belongs to the pair reference -> target only. Left out: it is used under every reference of that target |
| `note` (in a placement) | optional free text, not read |

**Coverage.** A method from a file is evaluated on a pair only in the frames for which its file holds at
least one placement for that pair. In such a frame a step without a placement is a `missing` record. A frame
the file does not cover gives no record for that method. So a file may hold a handful of photos;
`summary.md` shows the method's own n and the frames it covers ("12 of 35") in the frames column, and a
method from a file is to be compared with the others on the same photos only.

**Nothing is fitted for a file or from one.** Its confidences are the file's; its records are in no
calibration fold (`calibrated_on` is `[]`), in no value of `calibration.json`, and the show threshold cannot
be chosen on it. With `--methods none` no model is loaded, `records_show.jsonl` is empty and
`calibration.json` holds no fitted value (every value is `null`): it is not a file to copy to a server.

A placement without a `reference` does not depend on the reference, so such a method has the same records
in every kind of pair of a target: its `same_machine` and `different_model` rows are one result shown twice.
`summary.md` says so under the table of the files ("Placements that name no reference: ..."), and
`summary.json` counts them (`external[i].without_reference`). The n of such a method over all pairs counts
each pin once per reference.

Refused with one line before any frame is read (exit 1, nothing written): a file that is missing, is not
JSON or breaks the format (the line names the file and the placement by its place in the list); an unknown
key in a placement, so that a misspelt `confidence` is not dropped silently; a method named like a built-in
one or like another file's; a target or a reference the run does not have; a frame the split does not have;
a step the guidance does not have; a pixel outside the stored photo (the usual cause is a pixel of the
full-size photo); a second placement for one pair, frame and step (one with and one without a `reference`
count as two); `--methods none` without a file.

Not refused, but counted in `summary.json` (`external[i].left_out`) and named in the warnings: a placement
for a frame that `--frames` cut, and one for a step that has no usable right spot on the target.

A file saved with a byte-order mark (Notepad, `Out-File -Encoding utf8` of Windows PowerShell 5) is read
like any other.

A pixel where the frame has no depth cannot be lifted. Like the pixel of any method it is then judged in the
image (the part under it, the distance in pixels), and its record has no `xyz` and no `distance_m`.

Under `--calibration within-target` a pair with a single frame gets no record, for a file as for a method,
although nothing is fitted for a file.

Built; tested on procedural data (`python/tests/test_eval_external.py`, 63 tests; the two paragraphs on a
pixel without depth and on `within-target` describe what the code does and are not in the tests). Run on the
real machines:

- 2026-12-24, on the CPU, with the 84 pins of the first blind pointing test (12 of the 35 test photos, 6 per
  machine), alone (`--methods none`, about 10 s, no model loaded) and beside full, hybrid and dense (8 to 11
  minutes). Of the 73 pins whose right spot is visible, 64 are correct, 71 are on the right part and 66 are
  within 3 cm, in each kind of pair. All 84 records of each kind equal the rows of that test's independent
  scorer. These 12 photos are part of the full test of the next point and have its limits.
- 2026-12-24, on the GPU, with all 11 methods and the two files of the full test (`ai_text` and `ai_ref`,
  245 placements each, all 35 test photos; `data/real/eval/pairs-ai`). The results and their limits are in
  `docs/transfer.md`, *An outside baseline*. The independent scorer counts one pin of `ai_ref` differently:
  it lies on a pixel without depth, which the evaluation judges in the image.

```bash
python -m cwar --device cpu eval-pairs --root data/real/espresso --out <a new folder> --methods none \
    --placements <file.json>
```

On these two machines the stored photo (`live/rgb/<frame>.png`) is 540 x 960, a quarter of the 4K frame.

#### Error profiles of the pairs

`eval-pairs` writes one error profile per method and kind of pair to `profiles/<kind of pair>/<method>.json`.
A profile is built by the builder `cwar eval` uses (`errors.profile.build_profile`), from that method's
records of that kind, over the anchors whose right spot is visible. There is none of all pairs together: it
would mix the same-machine control with the other machine. A method without a visible record of a kind has
no profile of that kind. `cwar plan --profile <file>` reads the files as they are.

Each file also carries `created_from`: the kind, its pairs, the split, the calibration protocol, the kinds
of pair its confidences were fitted on (`fitted_on_kinds`), the pairs whose confidences come from another
kind (`borrowed_pairs`, and `borrowed_from_kinds`, the kinds those were fitted on) or from the code defaults
(`default_pairs`), and for a method read from a file the file's path (`placements_file`; its `calibration`
is `null`).

`summary.md` has a table per kind: per method the class mix, the share missing, the two offset levels (median
and 90th percentile of the on-part geometric offsets: what Study 1 injects as its small and its large
offset) and the mean confidence per class, each with the number of placements it rests on. A value marked
`*` rests on fewer than `--min-n` placements. The mark counts placements; the placements of one step in one
pair mostly share their outcome, so a value without a mark is not thereby settled. Above the tables the
report names the calibration protocol the confidences come from, and above the table of a kind it says when
those confidences are borrowed from another kind. With two machines under leave-machine-out that is every
`different_model` profile; what follows from it, and which numbers of such a profile are solid, is in
`docs/transfer.md` (*Error profiles of the pairs*) and `docs/studies.md`.

Like the profiles of `cwar eval`, a profile may contain the literal `NaN` (a method without a placement IoU,
a class without a confidence): Python reads it, a strict JSON reader does not. `summary.json` is strict.

Built; tested on procedural data (`python/tests/test_pair_profiles.py`, 11 tests). Run on the real machines
on 2026-12-24: on the CPU for full, hybrid and dense (8 to 11 minutes, into a scratch folder), where the
1470 records equal those of `data/real/eval/pairs-yaw` in every scoring field (the confidences differ by at
most 0.00003, CPU against GPU, and so do five diagnostic fields, `raw_confidence`, `peak_share`,
`similarity`, `support` and `chance_support`, by at most 0.00005) and the six profiles equal, to four
decimals, the ones the analysis of 2026-12-23 built from that run by hand; and on the GPU for all 11
methods and the two placement files (`data/real/eval/pairs-ai/profiles/`, 25 files). The `calibration.json`
of a `--methods none` run holds no value; what a server does with it was not tried.

### Records and summary keys

Each record carries the method, the instance names, the frame and `split`, the anchor and its `step`, the
placement (`placed`, `source` (`external` for a placement read from a file), `confidence` (`null` for a
placement from a file that gave none), `p_not_visible`, `uv`, `xyz`, `model_source`, `n_inliers`,
`support`, `chance_support`; `similarity`, `peak_share`, `raw_confidence` for dense placements), the truth
(`target_part`, `gt_visible`, `gt_hidden`) and the score (`landed_part`, `error_class`, `semantic_kind`,
`geometric_kind`, `distance_m`, `distance_px`, `distance_norm`, `pck05`, `pck10`, `placement_iou`,
`true_rank`). These are new:

| key | meaning |
|---|---|
| `part_hit` | the placement landed on the step's part, at any distance |
| `within_2cm`, `within_3cm`, `within_5cm` | its 3D distance to the right spot is at most that; false when nothing was placed in 3D |
| `landed_rest` | it landed on the rest part of a hand-annotated machine ("body": everything not clicked as a step part). Counted as a `semantic` error of kind `neighbor`, since the rest part touches every part |
| `landed_unlabelled` | it landed on a surface without any label; the error class is `gross` |
| `canonical` | whether the pair ran with the canonical frame |
| `pair_kind`, `fold`, `calibrated_on` | `eval-pairs` only: the kind of pair, the calibration fold (`leave-out:<machine>`, `all-pairs` in `records_show.jsonl`) and the machines it was fitted on. `calibrated_on` is `[]` for a record of a placements file: nothing was fitted for it |

New keys of the summary, per method and category (or kind of pair):

| key | meaning |
|---|---|
| `part_hit`, `within_2cm`, `within_3cm`, `within_5cm` | shares over the visible anchors |
| `ci` | 95% interval of `correct`, `part_hit` and the three `within` shares: a bootstrap that resamples frames (a frame judged under several references is one frame in `eval-pairs`). It describes the sampling of frames only; with two or three machines the machine is the real unit |
| `landed_rest`, `semantic_rest`, `landed_unlabelled` | shares on the rest part, of semantic errors on it, and on unlabelled surface. All 0 on procedural targets |
| `auroc_correct`, `ece_correct` (and `_placed`) | how well the confidence tells "correct" |
| `n_confidence` | the records that carry a confidence. AUROC and ECE are over those; it equals `n` for every method of the evaluation itself |
| `fallback_share`, `by_source` | share of geometry fallbacks; per source, count, share, correct and mean confidence (over the records that carry one) |
| `n_frames` | frames behind the shares |

`eval-pairs` only, at the top level of `summary.json`: `external`, one entry per placements file (`method`,
`file`, `note`, `placements`, `without_reference`, `left_out`, `records`, `frames`, `with_confidence`,
`said_not_visible`); `profiles` (`min_n`, `calibration`, and per kind of pair its `pairs`,
`fitted_on_kinds`, `borrowed_pairs`, `borrowed_from_kinds` (the kinds of pair the borrowed pairs were fitted
on), `default_pairs` and per method the row of the table in `summary.md` with its `file`);
`config.placements`, the files. `kinds.<kind>.external` and `pairs[i].external` give, per method from a
file, the pair frames it covers and its records. The four lists `fitted_on_kinds`, `borrowed_pairs`,
`borrowed_from_kinds` and `default_pairs` are about the methods of the evaluation itself and are empty when
only files were scored.

On the two real machines `landed_rest` matters: of the 272 semantic errors that full, hybrid and dense made
on visible spots, 248 landed on the body (evaluation reviewer, `data/real/eval/pairs-redo5/records.jsonl`).
After the De'Longhi frame was turned (`data/real/eval/pairs-yaw`, 2026-12-23) it is 248 of 266.
`summary.md` does not show it; `summary.json` has `semantic_rest`.

**Skipped steps.** A step whose right spot is not usable on a target (the machine has no such part, the
spot was not marked, or its check failed and the annotation dropped it) is not evaluated on that target.
The log, `summary.md` and `summary.json` list it (`targets.<category>.<name>.skipped` for `eval`,
`pairs[i].steps.skipped` for `eval-pairs`), each entry `{step, anchor, reason}`.

**Step numbers.** Everything the evaluation writes counts steps from 1, as the click page, the check
pictures, the guidance and the task file do: records, skipped steps, oracle labels. Only `object.json`'s
`anchors_gt`, the export's `spots` and the annotation's `report.json` count from 0.

**Visibility.** A spot is visible in a frame when the rendered depth at its pixel is within 3 cm plus 2%
of the spot's depth, and its part is not listed in the frame's `hidden.json`. Shares are over visible
spots; `eval-pairs` reports the pins on spots that are not visible apart. On the real machines this tolerance lets
some spots count as visible through a few centimetres of the machine's body (README, *First run on real
machines*).

## Procedural data (for testing and piloting)

`cwar.synth` builds three parametric categories with ground-truth parts. Each has deliberately repeated
parts:

- **Bicycle:** left and right cranks, pedals, levers and stays; front and rear wheels.
- **Espresso machine:** a row of identical buttons and two identical knobs.
- **Cabinet:** two doors, four identical hinges and two handles.

Instances vary in proportions, colours, articulation (crank angle, open doors) and optional parts.
`python -m cwar synth` renders capture-style training views and held-out views. It also renders
headset-style live frames over cluttered backgrounds, with ground-truth part maps and depth.
