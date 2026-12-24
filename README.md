# Confidently Wrong: apparatus and pipeline

Software for the proposal *Confidently Wrong: Semantic Anchoring Errors in Cross-Instance AR Guidance,
and How to Show Them* (IVI Lab). It covers the whole chain:

- semantic Gaussian splats with lifted part identities;
- part-anchored authoring;
- cross-instance anchor transfer with an error taxonomy and measured error profile;
- five uncertainty-communication techniques in a WebXR runtime for Quest 3;
- an error-injection harness calibrated by the profile;
- the study apparatus: plans, experimenter console, questionnaires and logging;
- the statistical analysis and the study materials.

Procedural objects with ground-truth parts stand in for real captures, so every stage runs and is
tested end to end. The same code takes real captures: two espresso machines have been rebuilt from phone
video, hand-labelled and evaluated (see *First run on real machines* below, `docs/pipeline.md` and
`scripts/real/README.md`).

## What maps to what

| proposal | implementation | entry points |
|---|---|---|
| 5.1 capture checks | phone video to sharpest frames, COLMAP model, coverage and blur report; step videos placed in their scan's frame | `cwar capture`, `python/cwar/capture/`, `captures/` |
| 5.1 semantic splat construction | pure-PyTorch 3DGS rasterizer exposing blending weights; training-free lifting of SAM masks and DINOv2 features; part frames, multi-view descriptors, adjacency graph | `cwar lift`, `python/cwar/lifting/` |
| 5.1 merging over-split parts | merges the pieces a part was lifted into, from how often the training masks keep them together; names are never mixed | `cwar merge-parts`, `python/cwar/lifting/merge.py` |
| 5.1 real captures: frame and labels | metric instance frame normalised to the machine's front, with held-out test photos; a click page and an annotation tool that turn a person's clicks into part labels and the right spot of each step; a first-pass tool in which an AI model proposes the spots for a person to confirm; a longer task on the same parts without new clicks | `scripts/real/` (see `scripts/real/README.md`), `python/cwar/capture/instance.py`, `annotate.py`, `scripts/real/propose_spots.py`, `extend_task.py` |
| 5.1 view-consistency check (ComplicitSplat) | held-out rendered-part IoU, per-Gaussian identity consistency, spherical-harmonic and descriptor view dependence, flagged parts | `cwar consistency` |
| 5.2 part-anchored authoring | WebXR authoring on the splat, a captured video frame, or the registered physical object; part naming, concepts, merges; landmarks; formative-session logging | `/?mode=author` |
| 5.3 cross-instance transfer | SAM + DINOv2 live regions; upright RANSAC with the shared canonical frame as a hypothesis; spectral graph matching with adjacency; dense spot matching (methods `hybrid` and `dense`); calibrated confidence, with P(not visible) reported separately; baselines; live transfer API, whose default method follows the kind of the pair | `python/cwar/transfer/`, `POST /api/transfer` |
| 5.4 uncertainty communication | plain, confidence-styled, top-k candidates, reference view, confirm-before-proceed | `web/src/techniques.ts` |
| 5.5 error injection | geometric (small/large), semantic (repeated/neighbour), gross; magnitudes, confidences and candidate ranks from the profile; every injection re-verified by the taxonomy; `live` blocks | `python/cwar/study/injection.py` |
| C1 error characterisation | taxonomy, system evaluation, error profiles | `cwar eval` |
| 6 Studies 1 and 2 | Williams designs, session plans, Quest 3 runtime, console, questionnaires, event logs, measures, LMM/GEE/Friedman analysis, figures | `cwar plan / serve / process / analyze` |
| 7 system evaluation (RQ3) | placement IoU, anchor distance, PCK, ECE, IoU-accuracy correlation, per category, against baselines and ablations | `data/results/eval/` |
| 7 pairs of machines | every ordered pair of machines, confidences fitted without the target machine, a calibration file for the server, an error profile per method and kind of pair, pin positions from files scored beside the methods | `cwar eval-pairs`, `python/cwar/evaluation/pairs.py`, `external.py` |
| months 1-2 materials | IRB protocol draft, consent form, experimenter script with debriefing, interview guide, codebook | `study/protocol/` |

Design details are in `docs/pipeline.md`, `docs/transfer.md`, `docs/runtime.md` and
`docs/studies.md`. The real-capture chain is in `scripts/real/README.md`, and the plan behind it in
`docs/real-capture-improvements.md`.

## Setup

Requirements: Python 3.10+, PyTorch 2.1+ (CUDA recommended), Node 20+.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel; RTX 50-series cards need a CUDA 12.8 or later build, e.g. cu128 (the .venv here has torch 2.11.0+cu128)
pip install -e ".[models,plots,dev]"                     # includes websockets, for the console-runtime WebSocket relay
python -m cwar models                                   # DINOv2-small + SAM ViT-B into ./models
cd web && npm install && npm run build && cd ..
```

## Quick start

```bash
python -m cwar demo --data data           # 9 min 6 s on an RTX 5060 Laptop GPU (2026-12-19); --fast is shorter
python -m cwar serve --data data          # http://localhost:8000
```

The demo runs the full chain on procedural objects:

1. Generates a bicycle, an espresso machine and a cabinet, each as a reference instance plus two
   target instances.
2. Lifts parts on the references.
3. Runs the view-consistency check.
4. Authors one ten-step guidance task per category.
5. Exports runtime assets.
6. Evaluates transfer on the targets' headset frames and writes the error profiles.
7. Generates calibrated Study 1 and Study 2 plans.
8. Runs simulated participants through processing and analysis.

Then open the console at `/?mode=console`, create a session, and click "Open desktop simulation" to
run a block without a headset.

### On a Quest 3

```bash
adb reverse tcp:8000 tcp:8000             # USB; or serve HTTPS: --ssl-certfile/--ssl-keyfile
```

In the Quest Browser, open the console's "Open runtime (headset)" link and press **Enter AR**. Register
the object from the console (touch four landmarks), then start blocks. See `docs/runtime.md`.

## Results on procedural data

These numbers show the machinery working on procedural objects. They are not findings about real
objects or people. They were measured by the lead on 2026-12-19 on the code as phase 2 of the
real-capture work ended, in a scratch data root, with the two commands below; the repository's own
`data/` folder still holds the results of the earlier code from 2026-12-18 (copied to
`data/results/base/`). The evaluation was not run again after the fixes of 2026-12-22. `cwar demo`
produces everything except two items. The renderer parity figure comes from the end-to-end tests, and
the transfer table from the same evaluation with SAM segmenting the live frames:

```bash
python -m cwar demo --data data                                                    # 9 min 6 s
python -m cwar eval --root data/synth --masks sam --out data/results/eval_sam      # 19 min 25 s without cached SAM masks
```

(The SAM evaluation shared the machine with a test run for part of that time; with cached masks the
earlier code took about 3 minutes.)

**Transfer** (`data/results/eval_sam/summary.md`). Each category has two target instances: the first
calibrates confidence and the second is held out. Each method is scored on 786 anchors on the held-out
targets: 30 headset frames × 10 anchors per category, counting only anchors visible in the frame.
"Within 3 cm" is the 3D distance to the step's right spot, whatever the part.

| method | correct | geometric | semantic | gross | missing | within 3 cm |
|---|---|---|---|---|---|---|
| full: upright geometry with the canonical frame as a hypothesis + adjacency graph matching | 37% | 44% | 15% | 4% | 0% | 43% |
| no_canonical: upright RANSAC alone | 32% | 24% | 16% | 13% | 15% | 35% |
| free_similarity: free similarity alignment, no chance test (close to the first version) | 33% | 28% | 16% | 14% | 10% | 36% |
| adjacency only, no geometry | 17% | 11% | 13% | 14% | 46% | 17% |
| appearance only (SOCO-style nearest neighbour) | 23% | 16% | 26% | 16% | 18% | 24% |
| hybrid: part matches, dense spot matching for every other step | 49% | 19% | 25% | 8% | 0% | 56% |
| dense: dense spot matching alone | 33% | 21% | 34% | 12% | 0% | 40% |
| canonical frame alone, no perception | 12% | 88% | 0% | 0% | 0% | 24% |
| single-frame reference (status quo) | 28% | 19% | 34% | 17% | 3% | 33% |
| category box + fixed offsets | 1% | 52% | 18% | 30% | 0% | 1% |
| manual re-anchoring (1 cm pointing noise) | 80% | 4% | 16% | 0% | 0% | 99% |

The new rows: `no_canonical` and `free_similarity` show what the shared canonical frame and the
constrained alignment add; `hybrid` and `dense` match each step's own image patch instead of whole parts
(`docs/transfer.md`); `canonical` copies the authored position into the target's frame and shows how
much the shared frame alone explains. With the earlier code the full method was 31% correct, 34%
geometric, 16% semantic, 13% gross and 6% missing on this machine (`data/results/base/eval_sam`).

- **Semantic errors drop.** Graph matching cuts semantic errors (a wrong but plausible part) by more than
  half against the single-frame status quo, from 34% to 15%. With SAM-like corrupted masks the drop is from 33% to
  15% (`data/results/eval/summary.md` of the 2026-12-19 run in the lead's scratch data root; the
  repository's copy still holds the 2026-12-18 numbers). Of the full method's remaining semantic errors,
  26% land on a repeated instance of the right concept and 74% on a neighbouring part.
- **Most geometric errors float off the object.** For the full method, 77% of geometric errors land on
  no part, a median of 7.1 cm from the right spot. 23% are offsets along the right part.
- **Confidence separates right from wrong better, and geometric errors now look unsure.** Mean
  confidence is 0.72 on correct placements, 0.17 on geometric errors, 0.42 on semantic errors and 0.47
  on the 30 gross errors. For "the placement is correct" the AUROC is 0.87 and the expected calibration
  error 0.13. Against "on the right part" the calibration error is 0.46: a fallback's confidence is now
  its rate of being correct, so that older measure no longer fits it.
- **Placement IoU tracks correctness**, the system half of H3: point-biserial r = 0.77 with landing on
  the right part (441 matched placements).
- **The top-k list often cannot help.** When a placement is wrong, the true part is not among its top
  four candidates 56% of the time, and 57% with corrupted masks.
- **Hybrid is correct most often.** It keeps the matcher's matches and never falls back to geometry: 49%
  correct and 56% within 3 cm, against 37% and 43% for the full method. It makes more semantic errors
  (25%).
- **The cabinet is the hardest category:** large planar parts, open doors on some targets, tiny
  hinges. The full method is correct on 20% of cabinet anchors, against 35% on the bicycle and 61% on
  the espresso machine. 87 of manual re-anchoring's 128 semantic errors are on hinges, the pressure
  gauge, a hub and buttons, where 1 cm of pointing noise lands on a neighbour.

The bullets were counted from `records.jsonl` of the two evaluations (held-out targets, visible anchors).

**The confidence of a geometry fallback is now its measured hit rate, not P(not visible).** When the
matcher finds no segment for a part, it places the anchor where the geometric model predicts the part.
The first version showed the matcher's probability that the part is not visible as that guess's
confidence. Now the confidence is the rate at which such guesses were correct on the calibration split,
and P(not visible) is reported beside it as `p_not_visible`. With SAM masks the full method's fallbacks
now show a mean confidence of 0.09 (0.58 before), and 8.6% of them are correct. This changes the
confidence the studies draw for geometric errors: in the profile below, the mean confidence of geometric
errors falls from 0.41 to 0.11, and in the study plans from 0.38 to 0.13 (Study 1) and from 0.45 to 0.11
(Study 2). The plans in `data/studies` were built on 2026-12-18 with the old behaviour; whether to
rebuild them is the study owner's decision (`docs/studies.md`). To get the old behaviour back:
`python -m cwar eval --fallback-confidence not_visible`. Only `cwar eval` has this option; in code it is
`EvalConfig(fallback_confidence="not_visible")` or `MatchConfig(fallback_confidence="not_visible")`.
`cwar demo`, `cwar eval-pairs` and the server always use the hit rate.

**The profile that calibrates the studies.** The demo copies the full method's corrupted-mask profile
to `data/profiles/pipeline.json`. Plans draw from each category's own profile, and the small and large
geometric offsets are the median and 90th percentile of its on-part offsets:

| category | small offset | large offset | before (2026-12-18) |
|---|---|---|---|
| bicycle | 3.8 cm | 5.9 cm | 4.1 / 6.2 cm |
| espresso machine | 6.1 cm | 8.3 cm | 3.9 / 7.3 cm |
| cabinet | 6.7 cm | 8.1 cm | 9.4 / 32.3 cm |

The two levels are now 2.1, 2.2 and 1.4 cm apart, which may be too close for Study 1 to separate. The
quantiles are set by `geometric_levels` in the study config, such as `study/configs/study1.json` passed
to `cwar plan --study`. The profile's highest quantile is 0.95: 6.3 cm for the bicycle, 9.2 cm for the
espresso machine and 8.6 cm for the cabinet. The error mix changed too (correct 33% to 42%, gross 8% to
2%), so Study 2 plans drawn from it have no gross errors. The two real machines now have profiles of their
own, one per method and kind of pair (*First run on real machines* below); no plan under `data/studies` was
built from one.

**Lifting** with SAM-like corrupted masks, 48 views at 640x480. Best-match IoU is each ground-truth
part's best IoU with a lifted part over Gaussians, averaged over parts seen in at least two views. ARI
is the adjusted Rand index of the per-Gaussian labelling.

| reference | lifted parts | ground-truth parts | best-match IoU | ARI | held-out pixel accuracy | per-Gaussian identity consistency |
|---|---|---|---|---|---|---|
| bicycle | 39 | 34 | 0.68 | 0.74 | 0.86 | 0.80 |
| espresso machine | 23 | 20 | 0.55 | 0.45 | 0.82 | 0.78 |
| cabinet | 17 | 18 | 0.54 | 0.44 | 0.92 | 0.88 |

**Renderer parity.** In the end-to-end parity test, the WebGL splat renderer reproduces the Python
rasterizer's image of the same camera at 53.7 dB PSNR.

**Simulated studies** (`data/results/study1|2/`). The analysis recovers the effects built into the
simulator. For example, Study 1 detection is 12% for small offsets, 60% for large, 18% for semantic and
73% for gross errors (Friedman chi2(3) = 38.47, p < 0.0001). This checks the code, not H1 or H2.

## First run on real machines

Two espresso machines, a Hamilton Beach (clip IMG_0030) and a De'Longhi (IMG_0031), went through the
whole chain on 2026-12-19 to 23. Commands and checks are in `scripts/real/README.md`.

- The work folders were rebuilt from the phone videos and the committed exports with the lead's script,
  which is now `scripts/real/rebuild_work.py`; a splat was trained per machine with held-out views, and each
  instance was prepared in a normalised frame (`prep_instance.py --normalise`) and lifted with SAM and
  DINOv2 (2026-12-19 and 20).
- A person labelled both machines on the click page; `annotate_instance.py` turned the clicks into part
  labels and the right spot of each of the 7 steps. On both machines 7 of 7 spots passed the
  second-photo check (2026-12-21, `annotation/report.json`).
- `cwar eval-pairs` then ran on the two of them (2026-12-22, 9 min 15 s on the GPU,
  `data/real/eval/pairs-redo5`).
- The De'Longhi frame turned out to be 18.5 degrees off the machine's front. On 2026-12-23 its instance
  was prepared again with `prep_instance.py --yaw 18.5`, lifted again (179 parts, as before) and annotated
  again with the same clicks: 7 of 7 spots pass, and they are the earlier spots turned, to within 0.001 mm.
  The face in two test photos (Hamilton Beach 00307, De'Longhi 00316) was blurred the same day.
  `cwar eval-pairs` then ran again (34 min 32 s: the masks of 19 test photos and the De'Longhi's spot
  descriptors had to be computed again):

```bash
python -X utf8 -m cwar --device cuda eval-pairs --root data/real/espresso --out data/real/eval/pairs-yaw \
    --masks sam --spot-cache data/real/eval/spot_cache
```

That gives four ordered pairs: each machine against its own test photos (`same_machine`) and each
against the other (`different_model`), on 35 test photos (17 and 18). Per kind of pair there are 245
step-photo cases, 162 of them with the right spot visible. The shares below are over those 162, with
95% intervals from a bootstrap over test photos (`data/real/eval/pairs-yaw/summary.md`, calibration
leave-machine-out):

| method | same_machine: correct | within 3 cm | different_model: correct | within 3 cm |
|---|---|---|---|---|
| full (the server's `parts`) | 0.87 [0.81, 0.92] | 0.90 [0.85, 0.95] | 0.11 [0.07, 0.16] | 0.12 [0.07, 0.17] |
| hybrid | 0.78 [0.71, 0.84] | 0.86 [0.80, 0.92] | 0.31 [0.26, 0.36] | 0.36 [0.31, 0.42] |
| dense | 0.65 [0.58, 0.72] | 0.80 [0.73, 0.87] | 0.29 [0.23, 0.35] | 0.42 [0.35, 0.49] |
| canonical frame alone | 1.00 | 1.00 | 0.00 | 0.00 |
| manual (simulated hand placement near the true spot: a reference, not a method) | 0.81 [0.76, 0.86] | 0.96 [0.93, 0.99] | 0.81 [0.76, 0.86] | 0.96 [0.94, 0.99] |
| AI pointing, steps and rule only (`ai_text`: an outside baseline, not a method of the server; it uses no reference, so both kinds show the same pins) | 0.80 [0.72, 0.86] | 0.81 [0.74, 0.87] | 0.80 [0.72, 0.86] | 0.81 [0.74, 0.87] |
| AI pointing with marked photos of the other machine (`ai_ref`: an outside baseline, not a method of the server) | - | - | 0.81 [0.75, 0.87] | 0.82 [0.74, 0.88] |

The two rows of AI pointing are from the run of 2026-12-24 (`data/real/eval/pairs-ai/summary.md`), which
repeats the evaluation with the same records for the other methods; see *An outside baseline* below.

Full, hybrid, dense and the canonical frame put a pin on all 83 spots per kind that were not visible. In the
calibration file, the fallback hit rate (the confidence of a geometry fallback) is 0.92 on the same machine
(n 103; 99 of the 103 were correct) and 0.11 on the other machine (n 118; 10 correct), each pulled toward
the pooled rate by 10 pseudo-placements; hybrid's show threshold (precision 0.5) is reached on the same machine and
not on the other one (best precision 0.45). The threshold is only reported: neither the server nor the
app hides a placement by it yet (an open decision for the study owner).

Following these numbers, the server's default method follows the kind of the pair since 2026-12-23:
`hybrid` when the target is another model than the reference, `parts` on the same machine or the same model.
In counts of the 162 visible anchors: on the other machine hybrid is correct on 51, dense on 47 and the part
matcher (`full`) on 18; on the same machine the part matcher is correct on 141 and hybrid on 126. A method
that is asked for (a plan block's `transfer_method`, `?transfer=`) and `CWAR_TRANSFER_METHOD` still win, and
the response says who chose (`method_source`; `docs/transfer.md`, *Kind of pair*). These numbers are from
test photos with a depth map rendered from the target's scan. The default is built and tested on procedural
data; the server has not been run with it on the real machines.

Tiled features (2026-12-24; code and tests, no command yet; run on the real machines through a scratch driver):
DINOv2 run on overlapping tiles of each photo's 4K frame, joined with the standard features, makes `dense`
correct on 132 of the 162 visible anchors on the same machine instead of 105 (+16.7 points [+8.2, +25.0], over
viewpoints) and on 68 instead of 47 on the other machine (+13.0 [+8.2, +19.2]). On the other machine the gain is
the brew button; power button, tank and tray stay near zero. A photo takes 2.8 s instead of 0.05 s. The server
and `eval-pairs` do not use it (`docs/transfer.md`, *Tiled features*).
A control that tiles the stored photo enlarged, without the 4K frame, reaches 121 and 62 (tiles of the 4K frame
alone: 121 and 69), so most of the gain is the tiling and not the 4K detail.

The study owner's scoring rule (2026-12-24): on the water tank, the portafilter and the drip tray a pin anywhere
on the part is right; the buttons, the knob and the wand keep "on the part and within 3 cm". The evaluation takes
it as `--anywhere-on water_tank,portafilter,drip_tray` (built, run on the real machines:
`data/real/eval/pairs-anywhere`). Under it, on the other machine: `full` 58, `hybrid` 85, `dense` 77, `dense` with
tiled features 109, AI pointing 146 of 162; on the same machine `full` 143, `hybrid` 131, `dense` 112, with tiled
features 144. Numbers elsewhere in this file are under 3 cm on every step (`docs/transfer.md`).

A frame without depth (the headset) gets the same default. Pins placed without depth were measured by the
evaluation on 2026-12-24 (run on the real machines; `cwar eval-pairs --no-depth`, each pixel then judged by
the usual rule with the depth rendered from the target's scan, so a perfect registration is assumed). Of
the 162 visible anchors, without depth the part matcher is correct on 26 on the same machine (141 with
depth) and on 16 on the other machine (18); hybrid on 96 (126) and 43 (51); dense on 105 and 47, unchanged.
So without depth the part matcher is the weakest of the three on both kinds of pair. The default has not
been changed: whether a frame without depth should default to `hybrid` or `dense` on every kind of pair is
the study owner's decision (open). The same two machines and 35 test photos; the confidences of these pins
were not evaluated; nothing has run on a headset (`docs/transfer.md`, *Kind of pair*).

What the turn changed, against the run before it (`data/real/eval/pairs-final`, the same 5,390 records):

| method | same_machine: correct | within 3 cm | different_model: correct | within 3 cm |
|---|---|---|---|---|
| full | 0.90 to 0.87 | 0.93 to 0.90 | 0.10 to 0.11 | 0.14 to 0.12 |
| hybrid | 0.81 to 0.78 | 0.90 to 0.86 | 0.27 to 0.31 | 0.31 to 0.36 |
| dense | 0.65 to 0.65 | 0.80 to 0.80 | 0.30 to 0.29 | 0.43 to 0.42 |
| canonical frame alone | 1.00 to 1.00 | 1.00 to 1.00 | 0.00 to 0.00 | 0.00 to 0.00 |

On the other machine the canonical frame alone now lands on the right part 0.34 of the time instead of
0.25 (full 0.40 instead of 0.33, hybrid 0.56 instead of 0.51), and it is still never within 3 cm: the two
models put their parts in other places, which no frame repairs. Hybrid gains 4 points there. That gain is
no larger than what the turn did to the De'Longhi against itself: on `same_machine` full and hybrid each
lost 3 points (5 of 162 cases, all on the De'Longhi and none on its blurred photo), although its photos,
the masks of 17 of its 18 test photos, its lifted parts (151,060 of 151,088 Gaussians keep their part)
and the calibration values it is evaluated with were the same. The methods built on the part matcher
depend on the frame's orientation: an anchor is stored as an offset in its part's axis-aligned box, and
placed through the box of the part seen in the photo, and both are other boxes once the frame is turned
(the seven anchors' positions are the same, their offsets are not). `dense` and `canonical` gave the same
error class on every same-machine case. So read a difference of 3 or 4 points between two runs of full or
hybrid as within what a turn of the frame does. `manual` moved by 0.01 because its simulated hand error
is drawn in the frame's coordinates.

What this run cannot show, and what qualifies its numbers:

- **Two machines, two models.** There is no `same_model` pair. Every interval resamples photos, not
  machines: nothing here speaks for a third machine. 17 and 18 test photos are fewer than the about 30 per
  target the plan asks for.
- **Confidences on the other machine are borrowed.** With two machines, leave-machine-out fits each pair
  on the other machine against itself, so the two `different_model` pairs ran with same-machine values (a
  fallback hit rate of 0.75 and 0.78 where the measured one is 0.11). The calibration error of full on
  `different_model` (0.61) comes from that. Pooled AUROC over both kinds (0.82 for full) mixes two base
  rates and is not a property of the method.
- **The frames were set by hand and by eye.** `prep_instance.py` printed "the footprint fit is not
  reliable" for both machines. The De'Longhi's top now reads -1.0 degrees in its frame (`prep.json`,
  `top`) and the Hamilton Beach's +2.25 (the same measure run by hand: its instance was not prepared
  again, so its `prep.json` has no `top` block). The 18.5 degrees came from the top plate's rectangle and
  a top view, not from a second measurement. On `same_machine` the canonical frame is right by construction: its 1.00
  says nothing about the photos.
- **Visibility tolerance.** A spot counts as visible when the rendered depth at its pixel is within 3 cm
  plus 2% of its depth. On the first run (`pairs-redo5`; not computed again) the evaluation reviewer found
  20 of the 162 visible cases per kind that a rule of 1 cm plus 1% would call hidden, 19 of them behind 2.2
  to 4.7 cm of the machine's body (9 are the Hamilton tank). Under 1 cm plus 1% (n 142, no interval
  computed), dense on `same_machine` was 0.74 correct instead of 0.65, and 0.91 within 3 cm instead of
  0.80; every other correct share moved by 4.2 points or less (the most: dense on `different_model`, 0.296
  to 0.338). The tolerance is for the study owner.
- **"Semantic" mostly means "on the body".** Of 266 semantic errors of full, hybrid and dense on visible
  spots, 248 landed on the unlabelled rest of the machine ("body", a neighbour of every part).
- **The test photos' truth is a render of the scan.** Three De'Longhi tripod photos from before the
  machine was pushed are 0.5 to 0.9 cm off the scan; on the first run, leaving them out moved the shares
  by at most 0.02 (capture reviewer).

Nobody has recomputed the shares and intervals of `pairs-yaw` independently as a whole. Two things were
checked on 2026-12-24. The evaluation was run again with the code that also reads placement files
(`data/real/eval/pairs-ai`): all 5,390 records of the 11 methods are the same in every scoring field
(largest differences: confidence 1.0e-06, distance 5.6e-09 m). And two reviewers recounted the correct
anchors from `pairs-yaw/records.jsonl`: 18, 51 and 47 of 162 for full, hybrid and dense on the other machine,
141 and 126 for full and hybrid on the same machine. The evaluation reviewer recomputed every
share and interval of the first run (`pairs-redo5`) and found them exact. That run
was made before the fixes of 2026-12-22, so its `summary.json` numbers skipped steps (none were skipped
here) and the oracle residual's spots from 0, and the folder has no `records_show.jsonl`. Run again on the
final code the same day (`data/real/eval/pairs-final`, 7 minutes), it gave the same 5,390 records up to
float rounding and the same calibration file: no error class and no share changed. 2,902 records of the
six methods built on the part matcher differ in floats by at most 4e-6 (support, the not-visible
probability, placed positions and distances, some confidences); the records of `dense`, `canonical`,
`single_frame`, `box_offsets` and `manual` are bit-identical, and so are the spot descriptors, which were
pooled again under the new cache key. That folder also has `records_show.jsonl` and the new summary
wording. Two test photos (00307 and 00316) showed a face. Since 2026-12-23 it is blurred in the
instances (`heldout/`, `test/`, `live/rgb/`) and on the click pages; the capture folders and the raw
videos still show it.

### An outside baseline: an AI model pointing at the photo

An AI model (Claude Fable 5.2, run as agents of Claude Code) was shown one test photo of a machine, the
texts of the seven steps and the labelling rule, and answered with a pixel for the right spot of each step
(`ai_text`); in a second condition it also saw two or three training photos of the other machine with the
right spots marked (`ai_ref`). It used nothing of the pipeline: no scan of a reference, no part map, no
matching. Its answers for all 35 test photos were scored by `cwar eval-pairs --placements` exactly as the
placements of the project's own methods (run on the real machines, 2026-12-23 and 24;
`data/real/pointing/`, `data/real/eval/pairs-ai/`).

Of the 162 visible anchors, `ai_text` is correct on 129 and `ai_ref` on 132, against 51 for hybrid, 47 for
dense and 18 for full from the other machine, and 141 for full on the same machine. `ai_text` against hybrid
on the other machine is +48.1 points, 95% interval [+37.9, +55.3] (viewpoints resampled). Against full on the
same machine it is -7.4 points [-19.0, +0.6], which cannot be told from no difference; full's lead comes from
16 spots that no pixel answer can score. The reference
photos add nothing that can be told from noise (+1.2 points [-2.4, +6.1]). It misses the Hamilton Beach
water tank (1 of 14 in both conditions) and often the De'Longhi drip tray (4 and 7 of 14).

This is a measurement, not a method of the server: nothing in the repository calls an AI model or an
outside service, and AI pointing in the live server was not built, by the study owner's decision of
2026-12-23. Its limits: two machines of one kind of object; the same 35 test photos as every other number
here, from 25 viewpoints, which are frames of the scans' own videos, with depth rendered from the target's
scan for the scoring; one model, and one run per photo and condition except for the 12 photos of the first test, which
fresh agents answered a second time (61 of 73 correct against 64, the pins a median of 0.23 cm apart, every
button, portafilter and knob step the same in both runs); the model may know such products from its training; each agent saw two or three photos of the
same machine; and the model was given a cut of the 4K frame that it could enlarge, while the project's
methods work on the stored 540 x 960 photo. A pixel answer is also bound by a ceiling of the yardstick: the hand-marked spots themselves,
given as pixels, score 146 of 162, because 16 "visible" spots lift onto another surface. The design, the
full results and the file locations are in `docs/transfer.md` (*An outside baseline*).

### Added on 2026-12-23 and 24

| what | built | tested on procedural data | run on the real machines |
|---|---|---|---|
| Pin positions from files: `cwar eval-pairs --placements FILE` (format `cw-placements`), and `--methods none` to score the files alone | `python/cwar/evaluation/external.py` | `test_eval_external.py` | yes: the two files of the AI pointing test beside all 11 methods on the GPU (`data/real/eval/pairs-ai`); the 84 pins of the first test alone on the CPU in about 10 s, no model loaded |
| An error profile per method and kind of pair: `<out>/profiles/<kind>/<method>.json`, read by `cwar plan --profile` | `python/cwar/evaluation/pairs.py` | `test_pair_profiles.py` | yes: `data/real/eval/pairs-ai/profiles/` (25 files). No plan under `data/studies` was built from one |
| The server's default method by the kind of the pair, the response keys `method_requested`, `method_source`, `method_fallback`, and the fall-back to `parts` when hybrid as the default cannot run | `python/cwar/server/app.py` | `test_transfer_service.py`, `test_server.py` | no |
| `method_source` and `method_fallback` in the session log's `step_start` of a live step | `web/src/lib/placement.ts` | the web unit tests | no |
| The ten-step espresso task `espresso-script`: `scripts/real/task_espresso_script.json`, and `scripts/real/extend_task.py`, which writes its clicks file from the seven-step clicks | yes | `test_extend_task.py` | yes, on the CPU: both machines have a ten-step copy in `data/real/espresso-script/` with 10 of 10 spots `checked_ok` and a guidance package of ten anchors |
| First-pass labelling: `scripts/real/propose_spots.py` (`prepare`, `import`, `compare`) prepares photos for an AI model and turns its answers into a clicks file. The tool has no AI in it and calls no outside service | yes | `test_propose_spots.py` | yes, with a model, twice per machine: in each of the two runs 13 of the 14 proposed spots (7 per machine) pass the second-photo check on the first try |
| Stage `spots` of the annotation, run alone, takes a clicks file with spots and no part clicks; check pictures number steps that share a spot together ("2, 10"); `scripts/real/check_instance.py` no longer needs a GPU | `python/cwar/capture/annotate.py`, `scripts/real/check_instance.py` | `test_annotate.py` (the first two) | no |

**Error profiles of the real machines.** Under leave-machine-out the confidences in a `different_model`
profile are borrowed from the same-machine pairs: with two machines nothing else is left to fit on. The
offset levels and the split of the errors into classes are not solid either (`docs/transfer.md`, *Error
profiles of the pairs*; `docs/studies.md`). In the review, `cwar plan --profile` built plans from the
`different_model` profiles of full, hybrid and dense in a scratch data root.

**The ten-step task.** The measured task of the two machines has seven steps (`espresso-basics`), and every
number above is on it. `espresso-script` has those seven steps with their wording and three new ones on the
same seven parts: Remove the portafilter (step 3), Close the steam knob (step 9) and Turn off the power
(step 10). It is an addition for study blocks, which the design gives 8 to 12 steps. The ten steps are the
lead's default, not the study owner's choice: the owner asked for nine or ten steps and did not name them.
To change them, edit the task file, run `extend_task.py` and the annotation again, and change `TEN_STEPS` in
`python/tests/test_extend_task.py`. A new step takes the spot of the step already on its part, so three
steps share a spot with another step. On both copies the seven shared steps lie within 0.0002 mm of the
seven-step spots, and the part labels are the same file. Not done: no ten-step export is in `data/instances`
and no ten-step package in `data/guidance`, the server has not served one, the pair evaluation has not been
run on the ten-step task, no study config names it, and no filmed take has a power-off press for step 10.

```bash
python scripts/real/extend_task.py data/real/clicks/redo5/hamilton-beach.json \
    --task scripts/real/task_espresso_script.json --out data/real/clicks/script10/hamilton-beach.json
cp -r data/real/espresso/hamilton-beach data/real/espresso-script/hamilton-beach
python scripts/real/annotate_instance.py data/real/espresso-script/hamilton-beach \
    --clicks data/real/clicks/script10/hamilton-beach.json --task scripts/real/task_espresso_script.json \
    --stages spots,object,guidance --device cpu
```

**First-pass labelling.** Labelling can now start from an AI model's proposals instead of a person's clicks
of every spot; the part clicks, the hidden marks and the decision that a spot is right stay with a person.
Run on both real machines on 2026-12-24: folders prepared with the default 12 training photos per machine
(surroundings greyed, the key file kept outside the folder the model worked in), two independent proposers
per machine (Claude Fable 5.2 agents), their answers imported with the person's parts and hidden marks
(`--clicks-in`), and stage `spots` run on scratch copies of the instances.

- Second-photo check: Hamilton Beach 7 of 7 spots pass in both runs; De'Longhi 6 of 7 in both runs. Its
  water tank fails narrowly in both (13.2 and 13.8 px from the second point, 12 allowed), although the spot
  lies 0.8 and 0.9 cm from the person's. Labelling by hand took five rounds of checking per machine.
- Against the person's spots: Hamilton Beach 6 of 7 within 3 cm in both runs (median 0.5 and 0.7 cm); the
  water tank is 20.6 and 20.2 cm away, because the model took the tank's side wall under the lid and the
  person another grip. De'Longhi 7 of 7 within 3 cm (median about 1 cm), the failed tank spot included.
- The two runs agree with each other: largest difference 1.2 cm (Hamilton Beach tank) and 0.5 cm.
- Not done: the proposals were not used to build an instance (stages `parts` and `object` did not run on
  them), no person has confirmed them, and nothing was tried on a machine nobody has labelled. The material
  is in `data/real/pointing/labeller/`.
- Limits: two machines of one kind of object, one model, two runs per machine; the model may know such
  products from its training.

```bash
python scripts/real/propose_spots.py prepare --instance data/real/espresso/hamilton-beach \
    --task scripts/real/task_espresso.json --out <a new folder> --frames-4k captures/IMG_0030/work/frames
python scripts/real/propose_spots.py import --answers <folder>/answers.json \
    --key <key.json, which prepare writes into the folder; move it out before a model works there> \
    --out <proposed clicks.json> --clicks-in <a person's clicks.json>
python scripts/real/annotate_instance.py <a copy of the instance> --clicks <proposed clicks.json> \
    --task scripts/real/task_espresso.json --stages spots --device cpu
python scripts/real/propose_spots.py compare --a data/real/espresso/hamilton-beach --b <the copy>
```

## Tests

```bash
CWAR_DEVICE=cpu python -m pytest python/tests                     # Python (about 11 min on the CPU)
(cd web && npm run typecheck && npm test)                         # TypeScript: tsc and the vitest unit tests
(cd web && npm run build && npx playwright install chromium && npx playwright test)   # end to end (needs `cwar demo` data)
```

Some Python tests are skipped unless their tools are there: the two SAM tests of
`test_annotate.py` need `CWAR_TEST_SAM=1` and the SAM weights; the headless click-page checks of
`test_click_page.py` need Node (`node` on the PATH, or `CWAR_NODE=<path to node>`); two tests of
`test_rebuild_work.py` need OpenCV and pycolmap, which only the second environment of
`scripts/real/environment-gpu.yml` has. Playwright starts `cwar serve` itself on the data root in
`CWAR_DATA` (default `data`) and port `CWAR_E2E_PORT` (default 8765); point it at a copy to keep the
test sessions out of your data.

Last measured, after the work of 2026-12-24 (Python with `CWAR_DEVICE=cpu` and `CWAR_NODE` set; the web
unit tests after the last edit of the web files):

| suite | result | covers |
|---|---|---|
| Python | 931 passed, 4 skipped (2026-12-24, 11 min on the CPU). Skipped without their tools are the two SAM tests and the two OpenCV tests above; without `CWAR_NODE` the two click-page tests that need Node are skipped as well | see the next table |
| TypeScript unit (vitest, 2 files) | 66 passed (2026-12-24); typecheck clean, build ok | Horn registration, the anchor convention and splat format against Python fixtures, confidence styling, telemetry, depth sort; the part map's grid lookup and sample spacing; part highlights (at most 400 samples); the live display: candidates in display order, the confirm rule, the pixel lift for frames without depth (also onto a sparse part in front of a dense one, and the widest first cylinder), the part a gaze or pointer ray points at, the console's lines; who chose the method of a live step and the server's line about a fallback (`method_source`, `method_fallback`) |
| Playwright end to end | 10 passed (2026-12-24, 3.3 min) | home; questionnaire scoring; a console-driven block in desktop simulation with event-log checks; authoring; render parity; the live condition: placement at run time, the confirm prompt for a dense match and for a geometry fallback, a late placement dropped, the participant's message when nothing was placed or the request failed |

Python test files (tests collected on 2026-12-23; the rows of `test_transfer_service.py` and
`test_annotate.py` and the four files new on 2026-12-24 were collected on 2026-12-24):

| file | tests | covers |
|---|---|---|
| `test_core.py`, `test_pipeline.py`, `test_study.py`, `test_server.py`, `test_capture.py` | 10, 17, 31, 7, 10 | rasterizer against a brute-force compositor; PLY, camera and web formats; categories; lifting quality; repeated-part disambiguation; taxonomy and profiles; consistency flags; Williams squares; verified injection; plans; simulate, process and analyse; unscored and aborted live steps; server and WebSocket relay; capture coverage, blur runs, camera export and model alignment |
| `test_transfer_core.py` | 42 | the upright alignment, one-to-one inliers, the chance test, the canonical frame as a hypothesis, the fallback's confidence and `p_not_visible` |
| `test_dense.py` | 28 | spot descriptors, dense placement, the hybrid, the confidence ceiling, the descriptor cache (one per tiling) |
| `test_tiled_features.py` | 14 | tiled DINOv2 features: tile positions, stitching and averaging of overlapping tiles, the lookup of a photo's high-resolution image, the refusals, the joined descriptor, tiling off unchanged |
| `test_merge.py` | 27 | merge evidence, merging, the part-map stamp, remapping a guidance package |
| `test_instance_frame.py` | 60 | the normalised instance frame, the turn by `--yaw` and the measured turn of the top, held-out splits, `prep_instance.py` and `train_splat.py` |
| `test_eval_methods.py`, `test_eval_pairs.py` | 40, 70 | every method of `cwar eval`; pairs, leave-machine-out folds, bootstrap intervals, the calibration file, the show threshold, one-line refusals |
| `test_eval_external.py` | 64 | placements read from files: the format and its refusals, coverage, a placement with and without a reference, a step left out of a covered frame, scoring equal to a method's for the same pixel, records without a confidence, `--methods none` |
| `test_pair_profiles.py` | 11 | the error profiles of `cwar eval-pairs`: one per method and kind of pair, read by the plans' loader, class mix equal to the records', borrowed confidences named, the table and its marks |
| `test_transfer_service.py` | 327 | `POST /api/transfer`: methods, the default method by kind of pair and its fallback, canonical decision (240 cases compared with the evaluation's rule), pair kinds, the calibration block, scoring against the capture's labels, refusals and status codes |
| `test_shared_helpers.py` | 14 | what the server and the evaluation share: candidates in display order, the confirm rule, labels beside the splat, the instance frame, what packages and exports record |
| `test_annotate.py`, `test_click_page.py` | 51, 14 | the annotation tool (spot check, masks, spills, same masks, names, guidance, messages, a clicks file with spots only for stage `spots` alone, check pictures of steps that share a spot) and the click page |
| `test_propose_spots.py` | 39 | the first-pass labeller: the choice of photos, ruler coordinates to stored pixels and back, the greyed surroundings, the imported clicks file, the refusals, the comparison |
| `test_extend_task.py` | 11 | `scripts/real/extend_task.py`: the ten-step task keeps the seven steps and has its own id, a new step takes the spot of the step on its part, each refusal, only the output file is written, `--overwrite`, a copy annotated with the longer task keeps its labels and the shared spots |
| `test_rebuild_work.py` | 31 | `rebuild_work.py`: refusals, the model written and read back, frame selection, the colour checks, `--skip-frames` and `--force` (also a rename that fails half way) |
| `test_export_points.py` | 5 | the export's surface samples: one per 4 mm voxel, small and thin parts, the cap |
| `test_build_plan.py` | 2 | `scripts/real/build_plan.py`: unscored steps |
| `test_capture_guard.py` | 10 | `cwar capture` refuses to write a rebuilt work folder's exports again; a new run from the video passes |

The end-to-end run leaves excluded test sessions in `<data>/sessions/` and an `e2e-live` study in
`<data>/studies/`. Processing skips excluded sessions; delete both before collecting real data.

## Repository layout

```
python/cwar/      gs (model, rasterizer) - io - synth - perception (DINOv2, SAM, prompted SAM) -
                  capture (video checks, work-folder rebuild, instance frame, annotation) -
                  lifting (lift, merge) - transfer (matching, geometry, placement, dense) - errors -
                  evaluation (run, pairs, external, metrics) - study (design, injection, plan, instruments, process,
                  analysis, simulate) - server (FastAPI) - cli
python/tests/     pytest suite
captures/         checks of the espresso-machine phone videos: reports, contact sheets, poses (videos, frames
                  and COLMAP models stay local)
web/              three.js + WebXR app: authoring, runtime, console, questionnaires; vitest + Playwright
docs/             pipeline, transfer, runtime, studies; real-capture-improvements (the plan behind the real-capture work)
study/            configs (Study 1, Study 2, live pilot), task guide, protocol materials
scripts/          fixture generation for cross-language tests
scripts/real/     the real-capture chain: rebuild_work, train_splat, prep_instance, click_page, propose_spots,
                  annotate_instance, extend_task, name_parts, author_steps, transfer_demo, build_plan; the two
                  task files (seven and ten steps), the seed clicks and the second environment (see
                  scripts/real/README.md)
```

## Not done here, and why

- **Two real machines, no participants.** Phone videos of three espresso machines are checked and
  reconstructed with COLMAP in `captures/` (see `captures/README.md`). Two of them are trained, labelled
  and evaluated (above); the third (IMG_1843) has no scale ruler, and a real measurement of the machine
  is needed first. Training splats needs CUDA PyTorch and gsplat, in the second environment of
  `scripts/real/environment-gpu.yml`. The formative sessions, both studies and the IRB submission need
  the lab, objects and people. Simulated participants with *assumed* effects stand in for data, to
  exercise processing and analysis. Nothing in the results above is evidence for H1 or H2.
- **Open after the work of 2026-12-23 and 24.**
  - The server has not been run on the real machines with its new default. No `same_model` pair has been
    measured. Pins placed without depth (the headset) were measured by the evaluation only, not through
    the server or on a device; there the part matcher, the default on the same machine and model, is the
    weakest of the three methods. Whether a frame without depth should default to `hybrid` or `dense` on
    every kind of pair is the study owner's decision.
  - AI pointing is a measurement only. AI pointing in the live server was not built, by the study owner's
    decision of 2026-12-23.
  - The ten-step task is not exported, not evaluated and not named by any study config; its ten steps are
    the lead's default, not the study owner's choice.
  - The spots an AI model proposed have not been confirmed by a person, no instance was built from them,
    and the tool was not tried on a machine nobody has labelled.
  - No plan under `data/studies` was rebuilt from a profile of the real machines.
- **No Quest 3 on hand.** The following use standard WebXR and three.js APIs but have run only in
  desktop simulation and headless Chromium, never on a device:
  - the passthrough session;
  - hand-tracking touches and fingertip registration;
  - the in-headset panels;
  - the camera-access path for live frames.
  The live condition is verified end to end in simulation, on procedural data (the browser suite; its
  last result is in *Tests*). The two procedural instances of its live test are a `different_model` pair,
  so since 2026-12-23 a live block without a method runs `hybrid` there. Since 2026-12-23
  `study/process.py` counts unscored and failed live steps neither as correct nor as system errors
  (`docs/studies.md`, *The live condition*).
- **SOCO comparability.** SOCO's data format was not available. PCK and 2D-to-2D matching are in
  place; a loader is the missing piece.
- **R.** The R model specifications in `docs/studies.md` were not run; R is not installed here. The
  Python analysis they mirror is tested.
- **Licence.** Not chosen. The open-source release (C4) needs the lab's decision.
- **Sample sizes.** With five conditions a Williams design has 10 sequences. Order is fully balanced at
  N = 20 for both studies, not at the proposal's 16-18 and 24, so the configs use 20.
- **The proposal's background paragraph** (prior work with the lab) is yours to write.
