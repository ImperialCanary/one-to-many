# Cross-instance anchor transfer and its error profile (Sections 5.3 and 7; C1, RQ3)

## Anchors

An anchor is `(part identity, offset in the part's local frame, content)`. The offset is normalised in
the part's object-aligned box: `o = (p - c_part) / h_part`. Re-expanding the same offset with another
instance's part box lands on the analogous spot of a differently proportioned part, which is then
snapped onto that part's surface. The same convention is implemented in `cwar.geometry` (Python) and
`web/src/lib/partmap.ts`, and is checked against shared fixtures.

## Matching (`cwar.transfer.matching`)

A live headset frame is segmented by SAM and described by DINOv2. Every segment becomes a region with a
mask-pooled descriptor, a 2D centroid, and a 3D centroid when depth is available. Reference parts and
live segments are matched in five steps:

1. **Appearance.** `app(r,a)` is the best cosine similarity between the segment and the part's mean or
   view descriptors.
2. **Geometry.** RANSAC over the top-k appearance candidates fits a reference-to-live model:
   - an affine camera for 3D to 2D, which absorbs weak perspective and mild proportion differences;
   - for 3D to 3D, a turn about the vertical axis plus a shift, at scale 1 (`upright3d`). Both frames are
     upright and in metres, so nothing else can differ. The first version fitted a free similarity here,
     which on the real scans returned turns of 20° and 56° at scales of 0.92 and 1.15 where the identity
     was exact; it is kept as `MatchConfig(geometry_3d="similarity")` for comparison;
   - a 2D affine for image pairs.

   A fit needs `min_inliers` (4) inliers counted one-to-one: distinct reference parts *and* distinct live
   segments. Counting reference parts alone accepted every model once a scan had 212 parts against 22
   segments. A 3D to 3D fit must also beat chance: its support has to exceed `chance_margin` (1.5) times
   what the same RANSAC reaches after the live positions are shuffled among the segments.

   With `MatchConfig(canonical_frames=True)` the caller states that the reference frame and the live 3D
   frame are the same canonical object frame (upright, metres, same front and origin). The identity then
   competes as a hypothesis: a sampled model replaces it only if it scores `canonical_margin` (1.5) times
   better and turns less than `canonical_max_yaw_deg` (45°). When no fit is accepted, the identity is the
   model of last resort (`model_source: "canonical"`), also for a frame without any segment.
3. **Unary score.** `U = w_app * app + w_geo * exp(-|T(c_r) - c_a|^2 / 2(0.12 L)^2)`, where `L` is the
   live object scale.
4. **Pairwise score.** `w_rel` rewards agreement between predicted and observed relative displacements.
   `w_adj` rewards keeping part-graph adjacency in the image ("the left pedal is adjacent to the left
   crank").
5. **Joint assignment.** Spectral matching (Leordeanu and Hebert) on `diag(U) + M`, followed by greedy
   one-to-one discretisation.

Each reference part then gets a softmax over its candidates **and a "not visible" option**, using
context scores against the joint assignment. For a part that was given a segment, the probability of
that segment is the confidence the runtime shows. A part without a segment is a different case, see
*Placement* below: its confidence is not the probability of "not visible", which is reported separately
as `p_not_visible`.
Calibration (`matching.calibrate`) fits the two parameters separately on a calibration split:

- **Temperature.** Maximum likelihood of the correct candidate among the candidates, on parts that are
  visible.
- **Null score.** A visibility detector: the threshold on the best candidate's normalised score that
  maximises balanced accuracy between visible and not-visible parts.

Fitting both jointly fails. In any frame most parts are not visible, and the likelihood then drives
the null score up until visible parts are reported missing too. The expected calibration error (ECE)
is reported per method.

Ablations shipped as methods:

| method | geometry | adjacency | one-to-one |
|---|---|---|---|
| `full` | upright, canonical frame as a hypothesis | yes | yes |
| `no_canonical` | upright RANSAC alone | yes | yes |
| `free_similarity` | free similarity, no chance test (close to the first version) | yes | yes |
| `no_geometry` | no | yes | yes |
| `appearance` (SOCO-style nearest neighbour) | no | no | no |

Baselines (`cwar.transfer.baselines`):

- **Canonical frame.** The authored position copied into the target's object frame unchanged, with no
  perception at all. It shows how much the shared frame alone explains.
- **Single-frame reference.** The frame-based status quo: the anchor pixel in one authored frame is
  transferred by DINOv2 nearest neighbour.
- **Category detector plus fixed offsets.** Normalised coordinates in the object box.
- **Manual re-anchoring.** Ground truth plus pointing noise (1 cm or 4 px), at a time cost.

Placement (`cwar.transfer.placement`) re-expands the anchor's offset with the *live* part's extents.
In 3D it does this in reference-aligned axes through the inverse of the fitted model; in 2D it projects
through the affine camera and scales by size. The result is then snapped onto the segment.

A part without a segment is placed where the geometric model predicts it, with `source: "geometry"`.
This fallback is a guess, and its confidence is the measured rate at which such guesses are correct
(`MatchConfig.fallback_hit_rate`: 0.07 by default, re-fitted on the calibration split). The first
version reported the probability of "not visible" there, so the runtime showed "78%" on a guess 10 cm
off; `MatchConfig(fallback_confidence="not_visible")` reproduces that for comparison. An anchor that
could not be placed at all has `source: "none"` and confidence 0. Every placement carries
`p_not_visible` and `model_source` (`"ransac"`, `"canonical"` or `"none"`).

`Placement.candidates` keeps the matcher's order, in which the first entry is not always the placement:
a fallback has no entry of its own, and the one-to-one assignment can give a part its second choice.
A display must use `Placement.display_candidates()`, which puts the placement first and flags it.

## Dense spot matching and the hybrid (`cwar.transfer.dense`)

The part matcher needs the live frame to segment into the same parts as the reference. A real scan lifts
into a few hundred pieces, so on the first real transfer no step found its part. Dense spot matching
needs no parts:

1. **Spot descriptors**, once per reference and guidance package. For each anchor, the dense DINOv2
   descriptor at its authored 3D spot is pooled over every training view in which the spot is visible. A
   real capture has no depth files, so depth is rendered from `splat.ply`. The result is cached in
   `<instance>/spots/<package>__<extractor>.npz` (the evaluation's `--spot-cache` puts it elsewhere); a
   file of another extractor is pooled again. The cache stays valid when the instance is copied (`cp -r`
   or `cp -rp`). It is pooled again when the training views, their cameras or their image and depth
   sizes change, or, for a capture without depth files, when the contents of `splat.ply` change: a
   retrained splat counts, a touched file does not. Caches of captures without depth files (every real
   machine) written before this change (2026-12-22) used the file's modification time in their key, so
   each of them is pooled again once.
2. **Placement**, every live frame. The anchor goes to the live pixel whose descriptor is most similar,
   within a region of interest (pixels with depth). Up to three distinct peaks are kept as candidates.
   The placement has `source: "dense"`, no region, and `similarity`, `peak_share` and `raw_confidence`.
3. **Confidence.** `min(max_confidence, q * share)`: `q` maps the similarity to [0, 1] and `share` is
   the pixel's softmax share among the best distinct peaks. This number is **not calibrated**: on the
   procedural data `q * share` did not separate right from wrong placements (AUROC 0.44 to 0.54 on 16 and
   31 placements, from the comment on `DenseConfig.max_confidence`). The ceiling `max_confidence` (0.32
   by default) is the hit rate measured on 31 placements on the procedural cabinet (10 within 3 cm), and
   the calibration file replaces it per kind of pair (see *The calibration file* below).

There is no "not visible" outcome: a spot that is out of view is still placed on its best look-alike. An
anchor without a descriptor, or a frame whose region of interest is empty, gives `source: "none"` and
confidence 0.

`hybrid` keeps every placement the part matcher made with `source: "match"` and places every other
anchor (a geometry fallback, or nothing) by dense matching. Where the matcher fell back to geometry, its
prediction is the search prior: geometry narrows the search, appearance decides. The dense result keeps
the matcher's `p_not_visible`; a display should use both numbers.

The three methods of the transfer service, and what each does when no part matches:

| method | evaluation name | places by | an anchor whose part got no segment |
|---|---|---|---|
| `parts` | `full` | part matcher with geometry | geometry fallback, confidence = fallback hit rate |
| `hybrid` | `hybrid` | part matcher, then dense matching | dense spot match near the geometric prediction, confidence capped by the dense ceiling |
| `dense` | `dense` | dense matching alone (no segmentation, no alignment) | every anchor is a dense spot match |

### Tiled features (code and tests; no command yet; run on the real machines, 2026-12-24)

DINOv2 is run with the photo's short side at 448 pixels. One token then covers about 1.7 cm of a machine
photographed from 0.6 to 0.95 m: more than a button, and the printing beside a button is a few pixels.
`TiledDinov2Features` (`python/cwar/perception/features.py`) is given the high-resolution image of each photo
and works on that instead:

1. The image is resized to `zoom` times the stored photo, rounded to whole patches. For a 540 x 960 photo stored
   from a 2160 x 3840 frame, zoom 4 is the frame at its own resolution: 274 x 154 tokens, each about 0.36 cm.
2. It is cut into square tiles of 37 x 37 tokens (518 pixels, the size DINOv2 was trained at), 19 tokens apart;
   the last tile of a row is moved back so that it ends at the border. A 4K frame has 112 tiles.
3. Every tile is run at its own pixels. A cell that several tiles cover gets the mean of their unit tokens.
   When one tile covers the image, the grid is the one a single pass gives.
4. The grid is used like any other. Cameras, depth and labels stay those of the stored photo: for a live frame
   the grid is upsampled to 540 x 960, and the pooling of spot descriptors samples the grid itself.

A tile sees about 13 cm of the machine and not the machine. `context` (0 to below 1) joins the tile tokens with
the standard whole-frame tokens: the descriptor is [sqrt(context) x whole, sqrt(1 - context) x tile], 768
numbers, and the cosine of two such descriptors is `context` times the whole-frame cosine plus (1 - `context`)
times the tile cosine.

The extractor's `info()` names the tiling (for example `tile37-stride19-zoom4-4k-context0.5`). The spot cache
carries it in its file name, and descriptors pooled with another tiling, or with none, are refused and pooled
again. A standard extractor's file keeps the name it had.

The extractor is handed a stored photo as an array and nothing else, so it finds the high-resolution image
through a `HiresLookup`: a table from the photo's own pixels (their SHA-1) to the file of its 4K frame. A photo
that is not in the table is an error, and so is a
high-resolution image of another shape than the photo. For the two machines the table was built from the capture's 4K frames
(`captures/<clip>/work/frames/<frame>.jpg`, blurred display copies preferred): over the 197 training and test
photos, a photo and its 4K frame reduced four times differ by 0.66 grey levels at most (mean absolute
difference of a photo), and no photo fits better shifted by a pixel.

Run on the real machines (2026-12-24; methods `dense` and `single_frame`; correct of the 162 visible anchors
per kind of pair; differences against `pairs-yaw` in points, with 95% intervals over viewpoints):

| run | features | same machine | other machine |
|---|---|---|---|
| `pairs-yaw` | standard | 105 | 47 |
| `x-zoom-t4` | tiles alone, zoom 4 | 121, +9.9 [+0.0, +19.8] | 69, +13.6 [+7.6, +17.6] |
| `x-zoom-f4` | standard joined with tiles at zoom 4, `context` 0.5 | 132, +16.7 [+8.2, +25.0] | 68, +13.0 [+8.2, +19.2] |
| `x-zoom-f2` | standard joined with tiles at zoom 2, `context` 0.5 | 127, +13.6 [+6.6, +19.9] | 63, +9.9 [+2.0, +15.7] |

What the numbers say, and what they do not:

- **It helps on the same machine, most with the two joined.** The 52 button cases go from 22 to 42. Tiles alone
  lose the whole-machine context, as expected: on the De'Longhi against itself the brew button falls from 7 to
  4 of 14, with 7 pins on another button of the same row (the wand and double-shot buttons, 4 to 7 cm away);
  joined, it is 10 of 14.
- **It helps on the other machine too, which was not expected,** and there the whole-frame half adds nothing
  (69 alone, 68 joined). The gain is narrow: the brew button goes from 2 to 13 of 27 cases (joined at zoom 4),
  the power button from 0 to 4 of 25, the tank and the tray from 0 to 3 of 45. The two machines mark power
  differently and these features match looks, not meaning; nothing here reads the printing.
- **The pins are on the part more often, not much nearer the spot.** Within 3 cm: 130 to 135 on the same
  machine and 68 to 73 on the other (joined at zoom 4). On the right part: 112 to 144 and 77 to 109. With the
  standard features a pin often lay beside a small control; with a token of 0.36 cm it lies on it.
- **Most of the gain is the tiling, not the 4K detail.** A control run (`x-zoom-t4-nodetail`) tiles the stored
  540 x 960 photo enlarged four times: the same tiles and grid, with no detail the photo does not have. It is
  correct on 121 on the same machine and 62 on the other. The 4K tiles alone are at 121 and 69: +0.0 points
  [-3.1, +4.2] and +4.3 [+0.0, +8.5] over the control, so the 4K frame adds nothing that can be told from none on
  the same machine and little on the other. The control itself is +9.9 [-0.5, +19.4] and +9.3 [+3.1, +14.9]
  over `pairs-yaw`. So the tiling needs no high-resolution image to give most of its gain. (The earlier
  comparison with the stored photo at short side 896, `x-res896`, 116 and 50, changed grid, tiles and detail at
  once and could not say which of them helped.)
- **Zoom 4 against zoom 2** (both joined): +3.1 points [+0.0, +6.6] on the same machine, +3.1 [-4.0, +12.7] on
  the other: not told apart from none on the other machine. The halved frame costs a quarter of the time.
- `single_frame` gains as well: 74 to 118 on the same machine, 37 to 51 on the other (joined at zoom 4).
- Cost on the RTX 5060 Laptop: 2.8 s per photo at zoom 4 with the GPU to itself (4.4 s while a game ran on it),
  0.7 s at zoom 2, 0.05 s for the standard features. Most GPU memory PyTorch held allocated during the
  evaluation: 2.5 GB with the tiles alone and 4.1 GB joined, with the driver dropping the two reference-frame
  tensors of `single_frame` (1.6 GB with the standard features, which the command keeps: 3.9 GB there).
- Limits. Two machines; 35 test photos from 25 viewpoints, frames of the scans' own videos, so the same-machine
  photos are frames of the video the reference was pooled from. Three variants were fixed before any test photo
  was scored and those three were run; `context`, the tile size and the overlap were set once and not varied.
  The confidences were not looked at. `full` and `hybrid` were not run: the part maps were lifted with the
  standard features.

How the runs were made. `cwar eval-pairs` has no option for the tiling, so a scratch driver built the extractor
and handed it to `evaluation.pairs.prepare_pairs`. With the tiling off it changes nothing and gives the records
of `pairs-yaw` one by one (490 per method: the same error class, pixel and confidence). With the tiling on it
does two things the command does not: the segments of a live frame are described with the standard features,
as the reference's part map was lifted (only `single_frame` reads them, for its foreground), and the features
of `single_frame`'s reference frame are dropped once its anchors are read. Neither touches `dense`.

## Error taxonomy (`cwar.errors.taxonomy`)

| class | definition |
|---|---|
| correct | on the target part, within 3 cm of the authored spot (2D fallback: 6% of the object diagonal) |
| geometric | on the target part but further (`on_part`), or floating off the object on no part (`off_object`); injected offsets are calibrated from `on_part` errors only |
| semantic | on a plausible wrong part: same concept (a *repeated* instance) or adjacent in the part graph (a *neighbour*) |
| gross | on an implausible part: different concept, not adjacent |
| missing | nothing placed |

The landed part is the part owning the nearest labelled surface sample within 2 cm, looked up in a
KD-tree over every opaque labelled Gaussian of the target. The same classifier verifies every injected
manipulation in the studies.

A hand-annotated real machine is labelled only on the parts of the task steps, their look-alikes and a
*rest part* ("body") that holds everything else the person clicked as the machine. Two cases follow:

- A placement whose nearest surface carries no label lands on no part (`landed_unlabelled` in the
  records, `landed_part` -1 in a transfer response) and is `gross`.
- The rest part is a neighbour of every part, so a placement on it is a `semantic` error of kind
  `neighbor` (`landed_rest`). On the two real machines most semantic errors are of this kind; see
  [pipeline.md](pipeline.md#evaluating-transfer).

## Scoring against the right spot of each step

The truth of a step is its *right spot*: a 3D point on the target, with the part it lies on. On procedural
targets it is generated. On a real machine a person marks it with the click page
(`scripts/real/README.md`). It is stored in `object.json` (`anchors_gt`, one entry per step, counted from
0), and `cwar export --gt` copies it into the export as `spots`.

- The evaluation (`cwar eval`, `cwar eval-pairs`) scores a step only when the target has a usable right
  spot for it. A step without one (the part is missing on this machine, the spot was not marked, or its
  check failed) is left out and listed as a skipped step.
- The transfer service scores a placement against the first that exists, and says which in
  `truth_source`:

  | `truth_source` | what the placement is scored against |
  |---|---|
  | `"spot"` | the step's right spot: the guidance package and the target name the same task, and the step has a spot |
  | `"offset"` | a derived point: the anchor's box offset re-expanded on the target part named like the anchor's `part_name`. On the first real target these points were 0.3 to 3.7 cm from the hand-marked spots |
  | `null` | nothing: no spot and no target part of that name. The placement is not scored |

  The service therefore also scores steps that the evaluation skips, against `"offset"`.

### The study owner's rule: anywhere on the part for three parts (decided 2026-12-24; built, run on the real machines)

On 2026-12-24 the study owner decided that the water tank, the portafilter and the drip tray need no exact
spot: a pin anywhere on the part is right. The power button, the brew button, the steam knob and the steam
wand keep the rule above (on the part and within 3 cm). `cwar eval` and `cwar eval-pairs` take the rule as
`--anywhere-on water_tank,portafilter,drip_tray` (`Tolerances.anywhere_parts`); without the option every step
is judged by 3 cm as before, and `eval-pairs` refuses a name that no step is on. The summary states the rule.
The option changes the judgement "correct" and with it the hit rates of the calibration; `within_3cm` and
`part_hit` in the records are unchanged.

Run on the real machines (`data/real/eval/pairs-anywhere`, 2026-12-24, all 11 methods and the two AI pointing
files; its judgements equal a recount of `pairs-ai` by `part_hit` in all 6,125 records). Correct of the 162
visible anchors per kind of pair:

| method | other machine, 3 cm on every step | other machine, owner's rule | same machine, 3 cm on every step | same machine, owner's rule |
|---|---|---|---|---|
| `full` | 18 | 58 | 141 | 143 |
| `hybrid` | 51 | 85 | 126 | 131 |
| `dense` | 47 | 77 | 105 | 112 |
| `dense` with tiled features, joined (`x-zoom-f4`, recounted from its records) | 68 | 109 | 132 | 144 |
| `ai_text` | 129 | 146 | 129 | 146 |
| `ai_ref` | 132 | 150 | | |
| `manual` (simulated) | 131 | 134 | 131 | 134 |

Every number elsewhere in these documents is under 3 cm on every step unless it names this rule. Intervals
for the counts under the owner's rule are in the run's `summary.md` (over photos); differences between methods
have not been given intervals over viewpoints under this rule. The study plans and the server's own scoring
do not use the rule yet.

## Evaluation (`python -m cwar eval`, `python -m cwar eval-pairs`)

```bash
python -m cwar eval --root data/synth --categories bicycle,espresso,cabinet --masks sam --out data/results/eval_sam
python -m cwar eval-pairs --root data/real/espresso --out data/real/eval/pairs --masks sam
```

`cwar eval` pairs every target instance's live frames with one reference per category. That is 150 to
300 pairs at the default settings, matching the proposal. The first target of each category is the
calibration split; the summary is over the others. `cwar eval-pairs` evaluates every ordered pair of
machines under one folder, a machine against its own held-out photos included, and fits the confidences
of each pair without its target machine. Both run every method of the tables above:

| method | what it is |
|---|---|
| `full` | the part matcher, upright geometry, canonical frame as a hypothesis (the server's `parts`) |
| `no_canonical`, `free_similarity`, `no_geometry`, `appearance` | the ablations of the matcher table above |
| `hybrid`, `dense` | dense spot matching, see above |
| `canonical`, `single_frame`, `box_offsets`, `manual` | the baselines |

`cwar eval-pairs --placements FILE` adds methods that are not in this table: pin positions made outside the
pipeline (by a person, or by an AI model that was shown the photo), read from a file and scored like every
other placement (source `external`). `--methods none` scores such files alone, without a model or a GPU. The
file format and its coverage rule are in [pipeline.md](pipeline.md#evaluating-transfer). Built; tested on
procedural data (`python/tests/test_eval_external.py`); run on the real machines with the two files of the
blind AI pointing test (see *An outside baseline* below).

The canonical frame is decided per pair, as in the service (see *Canonical frame* below): for a pair
that is not canonical every matcher runs without it and the `canonical` baseline is not run.
`--canonical on|off` overrides the decision.

The output files, the record fields and the summary keys are listed in
[pipeline.md](pipeline.md#evaluating-transfer). The summary reports, per method: the class shares;
`part_hit` (landed on the step's part, at any distance); `within_2cm`, `within_3cm`, `within_5cm` (3D
distance to the right spot), each with a 95% interval from a cluster bootstrap over frames;
`iou_vs_correct_part`, the point-biserial correlation between placement IoU and being on the right part,
which is the system half of H3; and AUROC and ECE of the confidence for "correct".

`profile_<method>.json` is the **error profile** of a method:

- class frequencies and semantic sub-types;
- geometric offset quantiles in metres, and how many offsets they rest on (`offset_counts`, new on
  2026-12-24; older profiles do not have it and still load);
- per-class confidence histograms;
- per class, the share of placements by source (`source_by_class`: match, geometry, dense, other);
- true-part rank when wrong;
- ECE for "on the right part" (`ece_on_part`) and for "correct" (`ece_correct`). A fallback's confidence
  is its rate of being correct, so `ece_correct` is the one that grades it.

`profile_full.json` is what calibrates Study 1 offsets and Study 2's error mix (see
[studies.md](studies.md#the-error-profile-and-the-fallback-confidence)). `cwar profile` writes a
literature placeholder built from SOCO's 79% concept versus 60% instance accuracy, which can be used
before any capture exists.

`cwar eval-pairs` writes the same kind of file per method and kind of pair,
`profiles/<kind of pair>/<method>.json`; see *Error profiles of the pairs* below.

`--fallback-confidence not_visible` (on `cwar eval` only) gives a geometry fallback P(not visible) as its
confidence, as the first profiles did. `cwar eval-pairs`, `cwar demo` and the server have no such
option and always use the measured hit rate. In code the switch is `EvalConfig(fallback_confidence=...)`
or `MatchConfig(fallback_confidence=...)`.

Both commands refuse a wrong use with one line before anything runs (exit 1, nothing written):

- an `--out` that is a file;
- unknown methods, or `--frames` below 1 (`cwar eval`);
- a reference lifted with other features than the run's `--features`: the line names the machine, both
  descriptor sizes and both extractors (lift again, or run with the features it was lifted with);
- for `cwar eval-pairs`, a target whose `hidden.json` is broken or names a part or photo the target
  lacks (`eval-pairs: <target> cannot be used as a target: ...`);
- for `cwar eval-pairs`, a placements file that is missing, breaks the format `cw-placements` or does not fit
  the run, and `--methods none` without one (`eval-pairs: <file>: placement 3 (...) ...`).

A machine without marked spots (`anchors_gt`) is not used as a target, and a pair whose two machines
have different tasks is skipped. Neither stops the run while another pair is left: `summary.md` lists
both with the reason. When no pair is left, the run stops with one line, "there is no pair to evaluate",
which gives every machine's reasons and the skipped pairs.

### Error profiles of the pairs

`cwar eval-pairs` writes one error profile per method and kind of pair to
`<out>/profiles/<kind of pair>/<method>.json`. Each is built by the builder `cwar eval` uses
(`errors.profile.build_profile`), from that method's records of that kind, over the anchors whose right spot
is visible, and `cwar plan --profile <file>` reads it as it is. There is no profile of all pairs together: it
would mix the same-machine control with the other machine. Each file carries a `created_from` block (the kind,
its pairs, the calibration protocol, and whether its confidences were fitted on another kind of pair), and
`summary.md` has a table per kind. The files and the table are described in
[pipeline.md](pipeline.md#evaluating-transfer).

Built; tested on procedural data (`python/tests/test_pair_profiles.py`). Run on the real machines on
2026-12-24: `data/real/eval/pairs-ai/profiles/` holds a profile of each of the 11 methods for `same_machine`
and for `different_model`, and of the two placement files of the AI pointing test (25 files; `ai_ref` names
the other machine as its reference and so has none for `same_machine`). The 5,390 records of the 11 methods
in that run are those of `data/real/eval/pairs-yaw` in every scoring field. In the review of the same day,
`cwar plan --profile` built the 20 plans of Study 1 and of Study 2 from each of the `different_model`
profiles of full, hybrid and dense that a CPU run of the command wrote (120 plans, in a scratch data root).
No plan under `data/studies` was built from a profile of the real machines. Every number of these profiles
is a measurement of two machines of one kind of object, on 35 test photos from 25 viewpoints that are frames
of the scans' own videos, with depth rendered from the target's scan for the scoring.

**Under leave-machine-out the confidences of a `different_model` profile are borrowed.** With two machines
the calibration of a pair is fitted on the pairs without its target machine, which is the other machine
against itself and nothing else. So the confidences in a `different_model` profile are what the same-machine
case gives, not a measurement of a different model. `summary.md` says so above the table of the kind
("Borrowed confidences") and every profile file carries it (`created_from.borrowed_pairs`,
`borrowed_from_kinds`). Under `--calibration within-target` nothing is borrowed, but the confidences are
fitted on the pair's own photos, which is optimistic for a machine the system has not seen. Quote a profile
with its protocol.

What is solid in a `different_model` profile of the two real machines, and what is not, was worked out in the
analysis of the error profile of 2026-12-23 on `data/real/eval/pairs-yaw`. It resampled the 14 cells (one
step in one pair), because the placements of a cell mostly share their outcome: 128 of full's 162 records are
in the most common class of their cell. The counts below were recomputed from the records in the review of
2026-12-24; the within-target values, the values under other labelling rules or without the water-tank step,
the AUROC range and the resampled intervals are the analysis's own and were not recomputed.

Solid (they hold under both calibration protocols, under every labelling rule the analysis tried for the
water tank and the drip tray, and when the cells are resampled):

- Every method of the pipeline is correct on fewer than 6 anchors in 10 (full 18 of 162, hybrid 51, dense
  47). The share itself moves with the labelling rule (full 0.11 to 0.31).
- The confidence does not tell right from wrong (AUROC 0.48 to 0.58 as recorded; every interval contains
  0.5).
- When the pin is on a wrong part, the true part is rarely among the three candidates: absent in 47 of 62
  cases for full, 65 of 68 for hybrid, 76 of 84 for dense.
- No visible anchor is left without a pin (0 missing of 162).

Not solid:

- **The confidence shown on a wrong placement.** For full, the mean confidence of a pin on a wrong part is
  0.71 under leave-machine-out and 0.20 within-target (hybrid 0.49 and 0.35, dense 0.49 and 0.29). Neither
  measures a new machine of another model: the first is a same-machine value, the second is fitted on the
  pair itself.
- **The two offset levels** (the median and the 90th percentile of the on-part geometric offsets, which
  Study 1 injects as its small and large offset): 5.5 and 11.5 cm for full as recorded, 4.3 and 5.8 cm
  without the water-tank step. 32 of the 46 on-part offsets are tank and tray, 28 of them from two cells, so
  the rule for the tank's grip spot decides the levels.
- **The split of the errors into geometric, semantic and gross.** 44 of full's 47 semantic pins are on the
  machine's body, not on a look-alike part; 11 of its 15 gross pins are one cell.
- **The same-machine offsets**: 2 offsets for full.

In `summary.md` a value marked `*` rests on fewer than `--min-n` placements (100 by default). On the two
machines that is every offset level and every mean confidence of the `different_model` profiles of full,
hybrid and dense. Their class mix rests on 162 placements and carries no mark, and is not solid all the same:
the mark counts placements, not cells or machines. A profile is also over visible spots only: 83 of the 245
anchors of a kind have a hidden right spot, every one of these three methods puts a pin there, and no profile
describes those pins. What this means for the study plans is in
[studies.md](studies.md#the-error-profile-and-the-fallback-confidence).

**A profile of a placements file is not a profile of a method of the pipeline.** A file gives one pin per
step and no candidates, so in its profile the true part is "absent" for every pin on a wrong part. A class
without a confidence in the file takes the literature default's confidences in a plan. When the file names no
reference, its `same_machine` and its `different_model` profile are the same pins: the `different_model` one
measures nothing about another model. Built; tested on procedural data that such a profile loads and has the
class mix of its records; no plan was made from one.

### SOCO comparability

The proposal asks for keypoint-transfer PCK on the nearest SOCO categories. The PCK machinery is
general (`cwar.evaluation.metrics.pck`), and the matcher runs 2D to 2D with `model_kind("2d","2d")`.
SOCO's data format was not public when this was written, so a SOCO loader still has to be written
against its release; SPair-71k-style JSON (`src_kps`, `trg_kps`, `trg_bndbox`) maps directly onto
`pck`.

## An outside baseline: blind AI pointing (run on the real machines, 2026-12-23 and 24)

An AI model is shown one test photo of a machine, the texts of the seven task steps and the labelling rule,
and answers with a pixel for the right spot of each step. Nothing of the pipeline is used: no scan of a
reference, no part map, no matching. This is a measurement and an outside baseline. It is **not a method of
the server**: nothing in the repository calls an AI model or an outside service, and AI pointing in the live
server was not built, by the study owner's decision of 2026-12-23.

**Design.**

- Photos: all 35 test photos of the two real machines (Hamilton Beach 17, De'Longhi 18; 25 viewpoints, the
  six tripod photos of a machine being one viewpoint). Each photo was cut to the machine out of the 4K video
  frame (2160 x 3840; the instances store a quarter of that, 540 x 960) by the machine's projected 3D bounds,
  with a pixel ruler along its top and left edges. The model had a zoom tool that enlarges a rectangle with a
  finer ruler.
- Model: Claude Fable 5.2 (model id `claude-fable-5-2`), run as agents of Claude Code at effort "high", each
  agent with two or three photos of one machine.
- Two conditions. `ai_text`: the steps and the rule only. `ai_ref`: the same, plus two or three training
  photos of the other machine with the right spot of every step marked by a ring and the step's number.
- `ai_text` is the first test (2026-12-23, 4 agents, 12 front-facing photos, the surroundings not greyed)
  plus 10 agents on the other 23 photos (2026-12-24, everything outside the machine's outline greyed).
  `ai_ref` is 12 agents on all 35 photos, greyed (2026-12-24).
- Blind: the agents were told to open nothing but their photo folder. Their own logs were checked afterwards:
  in the full run 22 agents made 472 file reads, all inside their own folder, 137 zooms and 47 writes of
  their answers file, and nothing else; in the first test 4 agents, every read inside the test folder, 86
  zooms.
- Scoring: the answers are two `cw-placements` files, scored by `cwar eval-pairs --placements` exactly as
  the placements of the project's own methods: the pixel is lifted with the frame's depth, and the part it
  lands on and the distance to the hand-marked spot decide the class. One answer of each condition was
  outside the stored photo (De'Longhi 06809, step 1, a spot the evaluation calls not visible) and is written
  as "placed nothing".

**Results.** Visible anchors, 162 per kind of pair; correct means on the step's part and within 3 cm of the
marked spot. Counted from `data/real/eval/pairs-ai/records.jsonl`:

| method | kind of pair | correct | on the right part | within 3 cm |
|---|---|---|---|---|
| `ai_ref` | `different_model` | 132 | 150 | 133 |
| `ai_text` | uses no reference: the same pins under both kinds | 129 | 146 | 132 |
| `hybrid` | `different_model` | 51 | 91 | 59 |
| `dense` | `different_model` | 47 | 77 | 68 |
| `full` | `different_model` | 18 | 64 | 19 |
| `full` | `same_machine` | 141 | 143 | 146 |
| `hybrid` | `same_machine` | 126 | 131 | 140 |
| `dense` | `same_machine` | 105 | 112 | 130 |
| `manual` (simulated: the right spot plus pointing noise, not a person's placement) | both kinds | 131 | 135 | 156 |

- `ai_text` against `hybrid` on the other machine: +48.1 points, 95% interval [+37.9, +55.3] (viewpoints
  resampled, independent scorer); [+30.9, +65.7] when the 14 cells of one step on one machine are resampled
  instead.
- `ai_text` against `full` on the same machine: -7.4 points [-19.0, +0.6] (viewpoints; [-27.0, +10.7] over
  the cells). The two cannot be told apart, and `full`'s lead of 12 pins is 14 against 1 on the 16 spots that
  no pixel answer can score (the ceiling below) and 127 against 128 on the other 146. No person's placement
  was measured: `manual` is a simulated reference.
- The reference photos add nothing that can be told from noise: `ai_ref` against `ai_text` +1.2 points
  [-2.4, +6.1] (9 anchors gained, 7 lost; the independent scorer counts 131 against 129, the evaluation 132
  because it judges one pin on a pixel without depth in the image, as it does for every method).
- Buttons (power and brew, 52 visible cases): 47 in both conditions. From the other machine hybrid is right
  on 7, full on 3 and dense on 2; on the same machine full on 40, hybrid on 29 and dense on 22.
- Where it misses: the Hamilton Beach water tank, 1 of 14 in both conditions (12 of 14 on the tank, median 11
  to 12 cm from the marked grip), and the De'Longhi drip tray, 4 of 14 (`ai_text`) and 7 of 14 (`ai_ref`).
  Without these two cells: 124 of 134 (`ai_text`) and 123 of 134 (`ai_ref`, by the independent scorer; 124
  in the evaluation's records, for the reason above).
- Harder views: `ai_text` is right on 64 of 73 anchors of the 12 photos of the first test and on 65 of 89 of
  the other 23; on the 25 photos that show the power button 116 of 139, on the other 10 photos 13 of 23.
- Its own confidence: AUROC 0.91 (`ai_text`) and 0.88 (`ai_ref`, by the independent scorer; 0.87 in the
  evaluation's `summary.md`). At 0.6 or more, 117 of 124 pins are right
  (`ai_text`) and 120 of 128 (`ai_ref`); at 0.9 or more, 35 of 36 and 31 of 32. In the first test alone all
  56 pins at 0.6 or more were right; that did not hold on the full set.
- Visibility: of the 83 anchors the evaluation calls not visible, the model said "not visible" for 52
  (`ai_text`) and 62 (`ai_ref`); of the 162 visible ones it said "not visible" for 11 and 13.
- Cost: the full run took 22 agents, 2.45 million tokens and 14 minutes for 58 photo passes (about 42
  thousand tokens a pass); the first test 0.4 million tokens for 12 photos, about 1.5 minutes a photo.

The run also reproduced the reported run: all 5,390 records of the 11 methods of the evaluation equal those
of `data/real/eval/pairs-yaw` in every scoring field (largest differences: confidence 1.0e-06, distance
5.6e-09 m).

**The ceiling of the yardstick.** The hand-marked spots themselves, given as pixels, score 146 of 162
(buttons 47 of 52; Hamilton Beach water tank 6 of 14): 16 "visible" spots lift onto another surface. So 146
is the most any method that answers with a pixel can reach on these photos. On those 146, `ai_text` is right
on 128, `ai_ref` on 129 (130 in the evaluation's records, for the reason given above), `full` on the same
machine on 127, `manual` on 119 and `hybrid` from the other machine on 50. `full`
on the same machine is right on 14 of the other 16, because it places a 3D position through the scan's
frame.

**Limits.** Two machines of one kind of object. The same 35 test photos as every other number here, from 25
viewpoints; the photos are frames of the scans' own videos, and the depth for the scoring is rendered from
the target's scan. One model. One run per photo and condition, except for the 12 photos of the first test, which
fresh agents answered a second time (see *A repeat of the first test* below): single anchors near the 3 cm
limit change between runs, so a difference of a few pins between two conditions is not a finding. The model may know such products from its training. A pixel answer is bound by the
ceiling above. Each agent saw two or three photos of the same machine. The inputs differ: the model was given
a cut of the 4K frame and could enlarge parts of it, while the project's methods work on the stored 540 x 960
photo.

**A repeat of the first test** (run on the real machines, 2026-12-24). Four fresh agents answered the same 12
photos with the same instructions (`ai_text` condition); nothing but the photo folder was read (87 reads, 21
zooms, where the first run made 86). On the 73 visible anchors the first run is correct on 64 and the repeat
on 61: 60 in both, 4 only in the first, 1 only in the repeat, 8 in neither; 66 of 73 have the same error
class. The two runs' pins lie a median of 0.23 cm apart (90th percentile 1.5 cm, largest 3.5 cm; 61 of 73
within 1 cm). The power button, the portafilter, the brew button (12 of 12 each) and the steam knob (11 of
11) come out the same in both runs; every change is on the drip tray (8 and 7 of 12), the steam wand (8 and 6
of 8) or the water tank (1 of 6 in both). The stated confidences agree (mean 0.72 and 0.75, correlation
0.92). So the variation from run to run on these photos is about 3 of 73 in the count and 5 of 73 anchors
changing between right and wrong: of the size of the difference between `ai_text` and `ai_ref`, and small
beside the distance to hybrid. Files: `data/real/pointing/repeat/`.

**Where the files are** (`data/` is git-ignored, so they exist on the lead's laptop only):

- `data/real/pointing/`: `ai_text.json` and `ai_ref.json` (the `cw-placements` files), `answers/` (the
  agents' own files), `key/` (photo id to machine, frame and cut box), `tools/` (how the photos were prepared,
  the prompts as the workflow scripts, the independent scorer `score_all.py`, the blindness check
  `check_blind.py`) and `score_all.txt`.
- `data/real/eval/pairs-ai/`: the full run of 2026-12-24 on the GPU, all 11 methods plus the two files,
  leave-machine-out. It also holds `profiles/<kind>/<method>.json` for every method.

```bash
python -m cwar --device cuda eval-pairs --root data/real/espresso --out data/real/eval/pairs-ai --masks sam \
    --spot-cache data/real/x-exp/spot_cache_448 \
    --placements data/real/pointing/ai_text.json --placements data/real/pointing/ai_ref.json
```

## The transfer service (`POST /api/transfer`)

The live condition places each anchor at run time through this endpoint (`cwar.server.app.TransferService`).
How the runtime uses it is in [runtime.md](runtime.md#live-condition).

### Request

A multipart form:

| field | required | content |
|---|---|---|
| `image` | yes | the frame (any image PIL reads) |
| `camera` | yes | JSON camera: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `w2c` (4x4 world-to-camera) and optional `name` |
| `reference` | yes | export key of the reference, under `<data>/instances/` (for example `espresso/m1`) |
| `guidance` | yes | id of a guidance package in `<data>/guidance/` |
| `depth` | no | float32 metres, row-major, exactly width x height values. Without depth the regions are 2D, nothing is placed in 3D and nothing can be scored by the server |
| `target` | no | export key of the target, made with `cwar export --gt`. Without it nothing is scored |
| `object_to_world` | no | 16 numbers, **column-major**, last row 0 0 0 1. It maps the target's object frame to the camera's world frame |
| `method` | no | `parts`, `hybrid` or `dense`. Default: the environment variable `CWAR_TRANSFER_METHOD`, else by the kind of the pair: `hybrid` on a different model, `parts` on the same machine or model (see *Kind of pair*). An empty field is no method; a field of blanks is refused |
| `canonical` | no | `auto` (default), `true`/`1`/`on`, `false`/`0`/`off` |

When `object_to_world` is rigid, or not given, the camera is re-expressed in the target's object frame,
and segmentation, matching and placement all run there (`frame: "object"`). A matrix with a scale or a
shear runs in the camera's world frame without the canonical alignment (`frame: "world"`). A matrix whose
last row is not 0 0 0 1 is refused: it is almost always a pose sent row-major.

The service has no features option. It runs DINOv2 when `models/dinov2-small` is present, else the
handcrafted features (`cwar.cli.default_features`). A reference must be lifted with the same extractor.

### Canonical frame

With the canonical frame the matcher may take the reference frame and the live 3D frame as one frame
(`MatchConfig(canonical_frames=True)`, above). `canonical=auto` decides it in this order; the response
gives the reason in `canonical_reason`:

| condition | canonical | `canonical_reason` |
|---|---|---|
| `object_to_world` not rigid | off | `object_to_world is not rigid` |
| no depth map | off | `no depth map` |
| no target given | off | `no target given` |
| reference and target are one capture | on | `same machine` |
| the reference export's frame is not canonical | off | `reference frame not canonical` |
| the target export's frame is not canonical | off | `target frame not canonical` |
| both frames canonical | on | `both frames canonical`, followed by `, reference frame ambiguous` (or `target frame`, `both frames`) when the capture preparation could not fix the front for certain |

The `ambiguous` flag of `prep.json` is set only when the footprint rectangle itself cannot settle the
orientation (an area that barely changes with the angle, two rectangles that fit equally well, or a hint
near the rectangle's diagonal). `prep_instance.py` also prints the warning "the footprint fit is not
reliable" when the fit did not converge or its trim levels disagree by more than 4 degrees; those do not
set the flag. Both real machines printed that warning (trim spreads 4.07 degrees on the Hamilton Beach,
10.4 on the De'Longhi) and are exported as canonical without the flag. The De'Longhi frame was about 18
degrees off its front until it was prepared again with `--yaw 18.5` on 2026-12-23 (`scripts/real/README.md`,
step 2); `prep.json`'s `top` block now measures that turn on every run.

`canonical=true` gives `forced on` and needs the object frame and a depth map (400 otherwise);
`canonical=false` gives `forced off`. Method `dense` aligns nothing: `canonical` is false with
`not used by method dense`.

A frame is canonical (+Y up, metres, +Z the machine's front, origin on the table under it) for procedural
instances, and for a real capture prepared with `scripts/real/prep_instance.py --normalise`
(`prep.json` records it; the export copies it as `frame`).

**A machine against itself.** Reference and target exported from one capture share one frame by
construction, normalised or not, so they get `same machine`. One capture means: the same export key, or
two exports that name the same capture folder (`source`) and agree in their `frame` record and their
`bounds` (within 1e-6). Instance name, category and model do not count. After rebuilding or preparing a
capture again, export both again; otherwise the pair counts as two captures. `cwar eval-pairs` works on
instance folders, not exports: a pair is `same_machine` only when the two instance folders are one folder.

### Kind of pair

The calibration is looked up by the kind of the pair (`pair_kind`), and so is the method when nobody chose
one:

| kind | rule | method when none is asked for |
|---|---|---|
| `same_machine` | one capture (above) | `parts` |
| `same_model` | two captures whose `model` (from `object.json`, copied into the export) is equal and not empty | `parts` |
| `different_model` | everything else, and any request without a target | `hybrid` |

**The method nobody chose.** The order is: the request's `method`, then `CWAR_TRANSFER_METHOD`, then the
table above (`cwar.server.app.DEFAULT_METHOD`). Before 2026-12-23 the last step was `parts` for every pair.
The reason is the evaluation of the two real machines (`data/real/eval/pairs-yaw`; correct of the 162
visible anchors per kind of pair): on the other machine hybrid is correct on 51, dense on 47 and the part
matcher (`full`) on 18; on the same machine the part matcher is correct on 141, hybrid on 126 and dense on
105. No `same_model` pair has been measured, so that kind keeps `parts`. A request without a target counts as
a different model, so it runs `hybrid` too. These numbers are from two machines of one kind of object and 35
test photos from 25 viewpoints, which are frames of the scans' own videos, with a depth map rendered from
the target's scan. A frame without depth (the headset) also runs `hybrid` by default on a different model:
the anchors the part matcher did not match are placed by spot matching anywhere in the image. That path is
tested on procedural data (it runs and places in the image); how often it is right on the real machines is
in the next paragraph. The default is built and tested on procedural data
(`python/tests/test_transfer_service.py`, `test_server.py`); the server has not been run with it on the real
machines.

**Frames without depth.** The default was chosen from the numbers with depth. Without a depth map the server
switches the shared frame of reference and target off (`canonical_reason` "no depth map"), the part matcher
works in the image alone, the server answers with a pixel, and the runtime lifts that pixel onto the
registered part map ([runtime.md](runtime.md#live-condition), *Frames with and without depth*). This case
was run on the real machines on 2026-12-24, by the evaluation and not through the server:
`cwar eval-pairs --no-depth` placed the pins (`data/real/eval/x-nodepth`), and their pixels were then judged
by the usual rule, on the part and within 3 cm, as placements files (`--methods none --placements`,
`data/real/eval/x-nodepth-scored`; scripts and files in `data/real/pointing/nodepth/`). The pixel is lifted
with the depth rendered from the target's scan, which stands for the runtime's lift: a perfect registration
is assumed. With `--no-depth` the evaluation itself judges in the image, so the summary of `x-nodepth` is not
comparable with the reported run. Correct of the 162 visible anchors per kind of pair (with depth: the run
`pairs-ai`, the same as `pairs-yaw`):

| method | same machine, with depth | same machine, without | different model, with depth | different model, without |
|---|---|---|---|---|
| `full` (the server's `parts`) | 141 | 26 | 18 | 16 |
| `hybrid` | 126 | 96 | 51 | 43 |
| `dense` | 105 | 105 | 47 | 47 |

- Differences with 95% intervals (25 viewpoints resampled): full on the same machine -71.0 points
  [-80.9, -63.0]; hybrid on the same machine -18.5 [-26.9, -10.3]; hybrid on a different model -4.9
  [-11.5, +2.6] and full on a different model -1.2 [-7.3, +3.3], which cannot be told from no change; dense
  is unchanged.
- Why full falls: without a depth map the shared frame is off, and 99 of full's 141 correct pins on the same
  machine with depth were the authored position carried through that frame. Without depth `full`,
  `no_canonical` and `free_similarity` place the same pins.
- Buttons (52 visible cases) without depth, on the same machine: full 2 (40 with depth), hybrid 17 (29),
  dense 22 (22).
- Without depth, dense and hybrid cannot be told apart (same machine +5.6 points for dense [-2.6, +12.5];
  different model +2.5 [-5.3, +7.7]). Both are far above full (same machine +49 and +43 points, different
  model +19 and +17; every interval is clear of zero).
- The check of the route: for the methods that do not use depth to place (dense, single_frame, box_offsets)
  it gives back the reported counts.

So for a frame without depth the part matcher is the weakest of the three on both kinds of pair, and it is
still the default on the same machine and on the same model. The default has not been changed: whether a
frame without depth should default to `hybrid` or `dense` on every kind of pair is the study owner's
decision (open). Limits: the same two machines and 35 test photos; a perfect registration is assumed; the
confidences of the pins placed without depth were not evaluated; nothing has run on a headset.

When `hybrid` is the default of the pair and cannot run, `parts` runs instead and `method_fallback` says
why. Two cases: the reference's spot descriptors cannot be built (no training views in its capture folder,
or any error while they are pooled, which includes a guidance package whose anchor positions cannot be
read), and a request without depth whose image has another size than its camera, which only the part matcher
takes. The server logs one warning each time. `method_fallback` and the warning are one line also when the
error has several (line breaks become spaces). A failure is not remembered: the next request tries hybrid
again. An error after the spot descriptors are built (in the spot matching of the frame itself) is not
caught: the step then fails as it would for hybrid asked for. A method that was asked for, by the request or
by `CWAR_TRANSFER_METHOD`, is not replaced: the request fails as before (400 "reference ... has no training
views to pool spot descriptors from ...; use method parts" when the training views are missing). A reference
lifted with other features than the server runs is a 400 for the default too, as it is for `parts` and
`hybrid` when asked for.

The first `hybrid` transfer of a reference pools its spot descriptors while every other transfer waits (60
to 100 s on the RTX 5060 according to `scripts/real/README.md`), and a pooling that failed is tried again on
every step. Both were so for hybrid asked for; they are now on the default path of a different model.

### Response

| key | content |
|---|---|
| `placements` | one entry per anchor of the guidance package, see below |
| `n_segments` | live segments SAM found (null for `dense`) |
| `n_inliers`, `model`, `model_source`, `support`, `chance_support` | the matcher's alignment: one-to-one inliers, the fitted model (`kind`, `M`, `t`), where it came from (`ransac`, `canonical`, `none`), its support and the support after shuffling. Null for `dense` |
| `fallback_hit_rate` | the confidence a geometry fallback gets in this run (null for `dense`) |
| `method` | the method that ran: `parts`, `hybrid` or `dense` |
| `method_requested` | the method the request named, null when it named none |
| `method_source` | who chose the method: `request`, `environment` (`CWAR_TRANSFER_METHOD`) or `pair_kind` (the default of the pair's kind, see *Kind of pair*) |
| `method_fallback` | null, or one line when `hybrid` was the default of the pair's kind and could not run, so that `parts` ran: "hybrid, the default for a different_model pair, could not run (<reason>); parts ran instead" |
| `frame` | `object` or `world` (see *Request*) |
| `canonical`, `canonical_reason` | see *Canonical frame* |
| `confirm_threshold` | the default of `StudyConfig.confirm_threshold` (0.6) |
| `calibration` | the values in use and where they came from, see *The calibration block* |
| `truth_points` | what the placements are scored against: `capture`, `export sample`, or null without a target |

Since 2026-12-24 the runtime copies `method_source` and `method_fallback` into the `step_start` of a live
step (null from an older server), so a session log can tell `CWAR_TRANSFER_METHOD=parts` from hybrid that
fell back ([runtime.md](runtime.md#live-condition)). Built and covered by the web unit tests.

Each placement:

| key | content |
|---|---|
| `anchor_id`, `ref_part` | the anchor and its reference part |
| `region`, `region_id` | the matched live segment (index, label id); -1 and null when there is none |
| `uv` | pixel position in the frame |
| `xyz`, `xyz_object` | 3D position in the frame of the camera that was sent, and in the target's object frame. Null without depth |
| `source` | `match` (a matched segment), `geometry` (a geometry fallback), `dense` (a dense spot match) or `none` (nothing placed) |
| `confidence` | the number a display shows, see *Two numbers per placement* |
| `p_not_visible` | the matcher's P(part not visible in this frame) |
| `model_source` | as at the top level |
| `similarity`, `peak_share`, `raw_confidence` | dense placements only: the values before the ceiling |
| `candidates` | the alternatives in display order: entry 0 is the placement itself, flagged `placed`, whenever the placement has a position. Each has `region`, `region_id`, `prob`, `uv`, `xyz`, `xyz_object`, and with a target `part` |
| `confirm_required` | whether a display should ask the user to confirm, see below |

With a target, every placement also carries (null where they do not apply):

| key | content |
|---|---|
| `target_part`, `truth_source`, `true_position` | what it is scored against, see *Scoring against the right spot* |
| `landed_part` | the target part it lies on; -1 = on the machine but on a surface nobody labelled |
| `error_class`, `semantic_kind`, `geometric_kind`, `distance_m` | the taxonomy, as in the evaluation. `missing` when nothing was placed in 3D |
| `placement_iou`, `placement_purity`, `placement_coverage` | 3D overlap of the matched segment with the target part. Coverage counts occluded samples too, so the IoU is a conservative proxy for the evaluation's 2D mask IoU. A placement without a matched segment (a fallback, a dense match) has `placement_iou` 1.0 when it landed on the target part and 0.0 otherwise, and null purity and coverage |
| `true_rank` | rank, in display order, of the first candidate on the target part: 1 exactly when the placement is on it |
| `truth_points` | as at the top level |

`truth_points` is `capture` when the export's `source` folder is there with the labels the export was
made from: the placement is then scored against every labelled Gaussian and the unlabelled surface, the
truth `cwar eval-pairs` uses, so the console, the session records and the evaluation agree on the same
placement. It is `export sample` when the folder or its labels are missing, the export is not a target
(`--gt`) export, or the capture was annotated again after the export (its part names differ). The
response's `truth_points` says so in every case. Only when the labels name other parts than the export
does the server log also say "Export the target again (cwar export)"; labels that cannot be read give a
warning without it, and the other cases log nothing.

The export sample is one opaque Gaussian per occupied 4 mm voxel of each part since 2026-12-22 (key
`points_voxel_m`; `docs/pipeline.md`); a part with fewer than 400 occupied voxels keeps one per voxel,
topped up with others to 400 of its Gaussians. The runtime's pixel lift, gaze AOI and part highlights
read the same samples (`docs/runtime.md`). Older exports hold at most 400 random points per part. With
such an export, on the two real machines, the sample gave another error class than the evaluation for 622 of
3459 distinct evaluated placements (18%; `data/real/eval/pairs-redo5/records.jsonl`, two machines, four
ordered pairs, 35 test photos, the De'Longhi in its frame from before the turn of 2026-12-23). This is a consistency check between two scorers, not an accuracy number,
and it was not measured again on the denser exports.

### Two numbers per placement

| number | what it is | where it comes from |
|---|---|---|
| `confidence` of a `match` | P(this segment is the part), from the matcher's softmax | temperature of the calibration |
| `confidence` of a `geometry` fallback | the measured rate at which such guesses are correct | `fallback_hit_rate` of the pair's kind |
| `confidence` of a `dense` placement | `q * share`, capped | `dense_max_confidence` of the pair's kind and the method |
| `p_not_visible` | P(the part is not in view), from the same softmax with its "not visible" option | temperature and `null_frac` |

The first version showed P(not visible) as the confidence of a fallback, so the runtime showed "78%" on a
guess 10 cm off. The two numbers are now separate. A dense ceiling is P(correct | the spot is visible): a
spot that is not visible can be placed and shown at the ceiling (in the lead's run on procedural stand-ins,
a placement 40.3 cm off was shown at 0.68). A display should combine it with `p_not_visible`.

`confirm_required` is `Placement.needs_confirmation`: true for any placement with a position that is not
a matched segment (a fallback or a dense match is a guess whatever its number), and for a match whose
confidence is below `confirm_threshold`. False when nothing was placed.

### The calibration block

`<data>/calibration/transfer.json`, a copy of the `calibration.json` that `cwar eval-pairs` writes, is
read again whenever it changes. A file that cannot be read or is not a calibration is never applied, not
even in part: the code defaults are used and `calibration.error` says why. The response's `calibration`:

| key | content |
|---|---|
| `file` | path of the file, null when there is none |
| `pair_kind` | the kind of this pair |
| `matcher` | the file's `matcher` |
| `temperature`, `null_frac` | in use (code defaults 0.06 and 0.42) |
| `fallback_hit_rate` | in use (code default 0.07) |
| `dense_max_confidence`, `dense_method` | the dense ceiling in use (code default 0.32), and the method it was fitted for (null when the file does not say, or the default is in use) |
| `show_threshold`, `show_method` | the file's show threshold for this pair, and the method it was measured for (see below) |
| `source` | where each value came from: `file` or `default` for temperature and null_frac; the pair's kind, `pooled` or `default` for the others; also `other method` for show_threshold |
| `insufficient` | the file's `insufficient` entries that concern this pair |
| `error` | only when the file was not usable |

Lookup per kind: the entry of the pair's kind, else `pooled`, else the code default. Values flagged
`insufficient` are applied all the same; each per-kind value is already pulled toward the pooled one
(`kind_prior`, 10 pseudo-placements).

The dense ceiling of `hybrid` or `dense` is never another method's number. It is taken from
`dense_max_confidence_by_method[method]`; then from `dense_max_confidence` only if the file's
`dense_method` is that method or is absent; else the code default 0.32 with source `default`. With a file
from `cwar eval-pairs`, hybrid and dense each get their own ceiling. With a hand-written file that names
`dense_method` and has no by-method table, the other method runs under 0.32. Method `parts` places
nothing densely; the block reports the main table without applying it.

The show threshold is measured on one method's confidences (`show_method`, in the evaluation's names:
`full` is the server's `parts`). For any other method the block reports `show_threshold` null with source
`other method`. An entry `{"threshold": 1.0, "unreached": true}` means no threshold reached the target
precision on that kind: show nothing. **Nothing applies the show threshold yet**: the server reports it,
and neither the server nor the web app hides a placement.

### The calibration file

`cwar eval-pairs` writes `calibration.json`, fitted on all pairs whatever the calibration mode (format
`cw-transfer-calibration`, version 1). Every per-kind table has the keys `pooled`, `same_machine`,
`same_model`, `different_model`; a kind without placements has null.

| key | content |
|---|---|
| `format`, `version` | `cw-transfer-calibration`, 1. Anything else refuses the whole file |
| `matcher` | the matcher the next three were fitted for: `full` |
| `temperature` | softmax temperature, in (0, 100] |
| `null_frac` | the "not visible" score, in [0, 100] |
| `fallback_hit_rate` | per kind: share of geometry fallbacks that were correct |
| `dense_max_confidence` | per kind: the dense ceiling of `dense_method` |
| `dense_method` | the method `dense_max_confidence` was fitted for (`hybrid` when it ran, else `dense`) |
| `dense_max_confidence_by_method` | `{hybrid: {per kind}, dense: {per kind}}`. Hybrid's ceiling is counted on the anchors the matcher left unmatched, dense's on all anchors |
| `show_threshold` | per kind: `{threshold, precision, precision_ci, coverage, n_shown, n, held_out: {precision, precision_ci, coverage, n_shown, n}}`; `{threshold: 1.0, precision, coverage: 0, n_shown: 0, n, unreached: true}` when no threshold reaches the target precision, where `precision` is the best precision of a threshold that shows `min_shown` placements, or null when none shows that many (the kind has fewer placements); null only when the kind has no placement |
| `show_method` | the one method the threshold was measured for (default `hybrid` when it runs, else `full`) |
| `target_precision`, `min_shown` | the precision a threshold must reach (0.5) and the placements it must show (10) |
| `show_unreached` | the kinds with an unreached entry |
| `counts` | per kind, the placements each value rests on: `fallback`, `dense`, `match`, `not_visible`, `show`, and `dense_by_method` |
| `min_n` | placements a value needs (100) |
| `insufficient` | the values that rest on fewer: `temperature`, `null_frac`, `<table>.<kind>`, `dense_max_confidence_by_method.<method>.<kind>` |
| `kind_prior` | pseudo-placements at the pooled rate that each per-kind rate starts from (10) |
| `held_out_protocol`, `held_out_optimistic` | the calibration mode of the records behind the `held_out` numbers, and whether that mode is optimistic for a new machine (any mode but `leave-machine-out`) |
| `created_from` | command, time, instances, pairs, frames, methods, masks, features, split, and which records the threshold and the held-out numbers come from |

An excerpt of one, from the lead's run of 2026-12-19 on three procedural machines posing as real captures
(three machines, nine ordered pairs; its fallback hit rates and hybrid ceilings rest on 12 to 70 placements
and are listed in `insufficient`; numbers rounded to three places):

```json
{
  "format": "cw-transfer-calibration", "version": 1, "matcher": "full",
  "temperature": 0.1, "null_frac": 0.45,
  "fallback_hit_rate": {"pooled": 0.439, "same_machine": 0.784, "same_model": 0.745, "different_model": 0.238},
  "dense_max_confidence": {"pooled": 0.629, "same_machine": 0.819, "same_model": 0.831, "different_model": 0.467},
  "show_threshold": {
    "different_model": {"threshold": 0.0, "precision": 0.57, "precision_ci": [0.5, 0.647], "coverage": 1.0,
                        "n_shown": 200, "n": 200,
                        "held_out": {"precision": 0.58, "precision_ci": [0.51, 0.653], "coverage": 1.0,
                                     "n_shown": 200, "n": 200}},
    "...": "..."
  },
  "counts": {"fallback": {"pooled": 70, "same_machine": 16, "same_model": 12, "different_model": 42}, "...": "..."},
  "insufficient": ["fallback_hit_rate.pooled", "...", "dense_max_confidence_by_method.dense.same_model"],
  "min_n": 100, "kind_prior": 10.0, "dense_method": "hybrid", "show_method": "hybrid",
  "target_precision": 0.5, "min_shown": 10, "show_unreached": [],
  "held_out_protocol": "leave-machine-out", "held_out_optimistic": false,
  "dense_max_confidence_by_method": {"hybrid": {"...": "..."}, "dense": {"...": "..."}},
  "created_from": {"command": "cwar eval-pairs", "created": "2026-12-19T19:06:59", "...": "..."}
}
```

The file of the first real evaluation (`data/real/eval/pairs-redo5/calibration.json`, two machines) has
`same_model` null everywhere (no such pair) and `show_unreached: ["different_model"]`. So has the file of
the run after the De'Longhi frame was turned (`data/real/eval/pairs-yaw/calibration.json`, 2026-12-23), which
is the one that fits the instances as they are now.

The show threshold is chosen in sample: on `records_show.jsonl`, every pair once more under the file's
own values. Its `held_out` numbers hold the confidences out, not the choice of threshold. In `summary.md`
an unreached kind reads "none reaches it (best precision p over n placements)", or "none reaches it (no
threshold shows <min_shown> of its <n> placements)" when its precision is null.

### Errors a client gets

| status | when |
|---|---|
| 400 | a form that cannot be read (image, camera JSON, `object_to_world` not 16 numbers or last row not 0 0 0 1 (the message prints the row to 9 significant digits), a depth file of the wrong size, a bad `canonical` value); an unknown method; image, depth and camera sizes that disagree; `canonical=true` without the object frame or depth; a guidance package whose anchors lack an id, a valid `part_id` or an offset; a name with characters outside letters, digits, `.`, `_`, `-`; a reference without a lifted part map; a reference without training views (method `dense`, and `hybrid` when it was asked for; `hybrid` as the default of the pair's kind runs `parts` instead, see *Kind of pair*); a reference lifted with other features than the service runs (methods `parts`, `hybrid`: one line that names both sizes, and says to lift again or use method `dense`) |
| 404 | no guidance package of that id; no export of that reference or target |
| 409 | the reference export was made from another part map than the one now in `<source>/lifted`, or the guidance package was authored on another part map (both carry a part-map stamp). Export again, or author again |
| 500 | an export that cannot be read (half written, not an export). Export the instance again |

The detail text of every error is one line meant for a person. The runtime shows it to the participant
on a failed live step ([runtime.md](runtime.md#live-condition)).
