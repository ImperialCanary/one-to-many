# Studies: design, error injection, measures, analysis (Sections 5.5, 6; C3)

## Workflow

```bash
python -m cwar eval ...                              # measured error profile (C1) -> profile_full.json
python -m cwar plan --study study/configs/study1.json --data data
python -m cwar serve --data data                     # run sessions from the console
python -m cwar process --sessions data/sessions --study study1 --out data/results/study1
python -m cwar analyze --results data/results/study1 --study study1 --eval-records data/results/eval/records.jsonl
```

`python -m cwar simulate --plans data/studies/study1/plans` runs the plans through a behavioural model
whose effect sizes are assumptions. It exists to pilot processing and analysis before any data exists.

## Error injection (`cwar.study.injection`)

Each manipulated step shows the step's anchor somewhere other than its true spot on the target:

| kind | manipulation | magnitude source |
|---|---|---|
| `geo_small` / `geo_large` | offset tangent to the surface; directions that land on another part are rejected | median / 90th percentile of the on-part offsets in the task category's profile, falling back to the pooled profile (the default profile gives 5.5 / 11 cm; the pipeline profile in `data/profiles` of 2026-12-18 gives 4.1 / 6.2 cm for the bicycle and 9.4 / 32.3 cm for the cabinet, and the current code 3.8 / 5.9 and 6.7 / 8.1 cm, see below) |
| `geometric` (Study 2) | as above | a random quantile of the profile's geometric offsets |
| `semantic` | the analogous spot on a plausible confuser: same concept (repeated part) or adjacent | the profile's repeated / neighbour split |
| `gross` | the analogous spot on an implausible part (different concept, not adjacent, 6 to 60 cm away so it is in view) | — |

Every injected display is re-classified with the evaluation taxonomy before it enters a plan, so a
"semantic" step really is semantic on that target. The **confidence** shown on a step is drawn from the
profile's confidence distribution *for its class*, stratified within the block. Semantic errors
therefore look as confident as the pipeline makes them: "confidently wrong". The **candidate list**
puts the displayed part first, and its probabilities fall down the list, so the displayed part is
always the most likely candidate. When the display is wrong, the true part appears at the rank the
pipeline gives it when wrong (default profile: rank 2 in 60% of cases, rank 3 in 20%, absent in 20%).
A measured rank of 1 (the pipeline ranked the true part first but displayed another) is listed at
rank 2, since the displayed part always comes first.

## Study 1: error type (RQ1, H1)

- **Design.** Within subjects, five blocks with one condition each: `correct`, `geo_small`,
  `geo_large`, `semantic`, `gross`. Every block is one 8 to 12-step task on a physical object whose
  guidance was authored on a *different* instance. Labels are plain.
- **The real machines.** The two real espresso machines have a seven-step task (`espresso-basics`,
  `scripts/real/task_espresso.json`), below the 8 to 12 steps of the design and the 10 of
  `study/configs/study1.json`. That task is unchanged, and the evaluation of the real machines is on it.
  For study blocks a ten-step task on the same seven parts is built
  (`scripts/real/task_espresso_script.json`, task `espresso-script`): the seven steps with their wording,
  plus Remove the portafilter (step 3), Close the steam knob (step 9) and Turn off the power (step 10).
  The ten steps are the lead's default, not the study owner's choice: the study owner asked for nine or ten
  steps and did not name them. To change them, edit that file and run `extend_task.py` and the annotation
  again (`scripts/real/README.md`, step 5). Both were run on the real machines on 2026-12-24, on the CPU: both
  have a ten-step instance in `data/real/espresso-script/`, with 10 of 10 spots passing the second-photo
  check and a guidance package of ten anchors, made without new clicks (a new step takes the spot of the
  step already on its part). From target exports of the two copies in a scratch folder, the study planner
  read ten steps in both directions and built blocks of 10 steps with 3 manipulated ones. No study uses the
  task yet. What is missing before a study block can:
  - no ten-step export is in `data/instances` and no ten-step package in `data/guidance`, and the server
    has not served or placed a ten-step package;
  - no study config names the task (`study1.json` names procedural tasks);
  - the pair evaluation has not been run on it. Steps 3, 9 and 10 have the spot of steps 4, 8 and 2, so a
    block shows three parts twice; they are expected to get the same placements, which is not measured;
  - no footage of step 10: no filmed take has a power-off press (`captures/README.md`). The takes show
    steps 3 and 9, and they put the tank and the tray back within their steps, which the task's wording
    leaves out: step 1 removes the water tank and no step puts it back, and step 3 removes the
    portafilter, which the scans show locked in;
  - whether a hand touches the same point for both steps on one part, and whether each machine is switched
    off with the button that switches it on, is assumed, not checked;
  - it is one task on two machines of one kind of object; Study 1 rotates tasks across blocks.
- **Manipulation.** In an error block, `errors_per_block` steps (default 3) carry the block's error
  type. Step 1 is never manipulated and manipulated steps are separated by at least one correct step.
  The `correct` block measures baseline trust and speed.
- **Counterbalancing.** Block order follows a Williams balanced Latin square, and tasks rotate across
  blocks.

## Study 2: communication technique (RQ2, H2)

- **Design.** Within subjects, five blocks with one technique each: `plain`, `confidence`,
  `candidates`, `reference`, `confirm`.
- **Error mix.** Every block has the same error mix, rounded from the profile's class frequencies, with
  at least 60% correct steps. That majority is how each technique's cost is measured when nothing is
  wrong. Confirm prompts fire when the shown confidence is below 0.6.

## The error profile and the fallback confidence

The plans draw an injected error's confidence from the profile's confidence histogram for its class
(`ErrorProfile.sample_confidence`). The profile is the full method's, from `cwar eval` on the corrupted
masks of the demo (`profile_full.json`, copied to `data/profiles/pipeline.json`).

**What changed.** A geometry fallback (the matcher found no segment and placed the anchor where the
geometric model predicts its part) now reports its measured hit rate as its confidence. Before, it
reported the matcher's P(not visible), which is high exactly when the guess is likely wrong; that number
is now reported separately as `p_not_visible` (`docs/transfer.md`). In the profile most geometric errors
are fallbacks (88% pooled: 74% bicycle, 82% espresso machine, 95% cabinet), so the confidence a study
shows on a geometric error changes most. The method itself changed too (upright alignment, canonical
frame), so the other classes and the error mix move as well.

Measured by the lead on 2026-12-19 on the procedural data, before (the profile of 2026-12-18) and after
(the code as phase 2 ended); pooled over the three categories unless said:

| | before | after |
|---|---|---|
| mean confidence on geometric errors | 0.41 | 0.11 (bicycle 0.21, espresso machine 0.25, cabinet 0.03) |
| mean confidence on correct / semantic / gross placements | 0.60 / 0.39 / 0.32 | 0.69 / 0.36 / 0.47 |
| class mix: correct / geometric / semantic / gross / missing | 0.33 / 0.36 / 0.22 / 0.08 / 0.02 | 0.42 / 0.41 / 0.15 / 0.02 / 0.00 |
| small / large offset, bicycle | 4.1 / 6.2 cm | 3.8 / 5.9 cm |
| small / large offset, espresso machine | 3.9 / 7.3 cm | 6.1 / 8.3 cm |
| small / large offset, cabinet | 9.4 / 32.3 cm | 6.7 / 8.1 cm |
| AUROC / ECE for "correct" (full method, corrupted masks, 1510 placed records) | 0.726 / 0.183 | 0.874 / 0.057 |

In the plans built from these profiles:

| | before | after |
|---|---|---|
| Study 1, mean shown confidence on geometric steps | 0.38 | 0.13 |
| Study 1, on gross steps / on correct steps | 0.37 / 0.57 | 0.51 / 0.68 |
| Study 2, mean shown confidence on geometric steps | 0.45 | 0.11 |
| Study 2, steps per error class (gross / geometric / semantic) | 100 / 166 / 134 | 0 / 233 / 167 |
| Study 2, share of steps below the confirm threshold 0.6: correct / geometric / semantic | 69% / 80% / 80% | 37% / 100% / 73% |

So under the corrected profile the confidence separates right from wrong better, a correct step asks for
confirmation about half as often, Study 2 has no gross errors (the method now rarely makes them), and the
cabinet's two offset levels are 1.4 cm apart. `ece_on_part` rises (0.25 to 0.46) because it asks whether
the confidence predicts "on the right part"; `ece_correct` (0.08 after) is the measure that grades a
fallback's confidence. The simulated studies still recover their built-in effects (Study 1 detection:
small offsets 0.117, large 0.600, semantic 0.183, gross 0.733). Sources: the lead's measurement notes of
2026-12-19 and the files they name.

**What the plans under `data/studies` were built with.** Nothing in the repository's `data/` folder was
regenerated: `data/profiles/pipeline.json`, `data/results/eval` and the Study 1 and Study 2 plans are
those the earlier code produced on 2026-12-18, with P(not visible) as the confidence of a fallback.

**Rebuilding them is the study owner's decision**, because it changes what participants see. The
commands:

```bash
python -m cwar demo --data data          # about 9 minutes; rebuilds everything procedural
```

It overwrites `data/results/eval`, `data/profiles/pipeline.json`, the plans in `data/studies/study1` and
`study2`, the simulated sessions and `data/results/study1` and `study2`. `cwar demo` has no option for
the old confidence. To build plans from another profile:

```bash
python -m cwar plan --study study2 --data data --profile <profile.json>
python -m cwar eval --root data/synth --masks gt-noisy --fallback-confidence not_visible --out <folder>   # a profile with the old confidence: <folder>/profile_full.json
python -m cwar plan --study study2 --data data --profile <pairs folder>/profiles/different_model/hybrid.json   # a profile of a kind of pair, from cwar eval-pairs (below)
```

**Profiles of pairs of machines.** Since 2026-12-24 `cwar eval-pairs` writes an error profile per method
and kind of pair, `<out>/profiles/<kind of pair>/<method>.json`. A profile is built by the builder
`cwar eval` uses, from that method's records of that kind, over the anchors whose right spot is visible,
and is in the format the plans read (`docs/pipeline.md`). There is none of all pairs together: it would
mix the same-machine control with the other machine. Each file holds the class mix with its counts, the
share missing, the quantiles of the geometric offsets with the number of offsets they rest on
(`offset_counts`), the confidence per class, the rank of the true part when the pin is wrong, and a
`created_from` block: the kind, its pairs, the calibration protocol, and the kinds of pair its confidences
were fitted on or borrowed from. `summary.md` has a table per kind. To produce them, run the pair
evaluation into a new folder (a `profiles` folder is not emptied before it is written):

```bash
python -m cwar --device cuda eval-pairs --root data/real/espresso --out <a new folder> --masks sam
```

Built and tested on procedural data (`python/tests/test_pair_profiles.py`). Run on the real machines on
2026-12-24: `data/real/eval/pairs-ai` holds 12 profiles of `same_machine` and 13 of `different_model`, for
the 11 methods of the evaluation and two placements files (below), under leave-machine-out. Its records of
the 11 methods equal those of `data/real/eval/pairs-yaw` in every scoring field. This is a measurement of
two machines of one kind of object, on 35 test photos from 25 viewpoints that are frames of the scans' own
videos, with depth rendered from the target's scan for the scoring. `data/` is git-ignored: the folder
exists on the lead's machine only.

**How a profile reaches the plans.** As any profile does: by `--profile <file>` of `cwar plan`, or by the
`profile` field of a study config (`study/configs/study1.json` names `data/profiles/pipeline.json`). The
command loads the file and hands it to the plan generator; nothing reads the `profiles` folder by itself,
and `cwar demo` builds its plans from `data/profiles/pipeline.json` as before. No plan under
`data/studies` was built from a profile of the real machines, and the analysis of 2026-12-23 advises
against doing so yet (below). That the command takes such a file was tried in the evaluation's review of
2026-12-24: in a scratch data root, with copies of the guidance packages and part maps of the existing
plans, `cwar plan --profile` built the 20 plans of Study 1 and of Study 2 from each of the different-model
profiles of full, hybrid and dense that a CPU run of the review wrote (120 plans).

**Under leave-machine-out the confidences of a different-model pair are borrowed from the other kind of
pair.** With two machines the calibration of a pair is fitted on the pairs without its target machine,
which is the other machine against itself and nothing else. So the temperature, the "not visible" score,
the fallback hit rate and the dense ceiling a different-model pair runs with were fitted on same-machine
placements, and the confidences in a `different_model` profile are what the same-machine case gives, not
a measurement of a different model. `summary.md` says so above the table of the kind ("Borrowed
confidences"), and every profile file carries it (`created_from.borrowed_pairs`, `borrowed_from_kinds`,
`fitted_on_kinds`). Under `--calibration within-target` nothing is borrowed, but the confidences are
fitted on the pair's own photos, which is optimistic for a machine the system has not seen. Quote a
profile with its protocol.

**Which numbers of a different-model profile of the two real machines are solid, and which are not.**
This is the analysis of the error profile of 2026-12-23, on `data/real/eval/pairs-yaw`. It resampled the
14 cells (one step in one pair), because the placements of a cell mostly share their outcome: 128 of
full's 162 records are in the most common class of their cell. The counts below were recomputed from the
records; the within-target values, the values under other labelling rules or without the water-tank step,
and the resampling intervals are the analysis's own and were not recomputed.

Solid, because they hold under both calibration protocols, under every labelling rule the analysis tried
for the water tank and the drip tray, and when the cells are resampled:

- Every method is correct on fewer than 6 anchors in 10 (full 18 of 162, hybrid 51, dense 47), so Study
  2's floor of 60% correct steps, not the measurement, sets the number of correct steps in a block. That
  holds as a fact, not as a number: the share itself moves with the labelling rule (full 0.11 to 0.31).
- The confidence does not tell right from wrong (AUROC 0.48 to 0.58 as recorded; every interval contains
  0.5).
- When the pin is on a wrong part, the true part is rarely among the candidates: absent in 47 of 62 cases
  for full, 65 of 68 for hybrid, 76 of 84 for dense.
- No visible anchor is left without a pin (0 missing of 162).

Not solid:

- **The confidence shown on a wrong placement.** For full, the mean confidence of a pin on a wrong part
  is 0.71 under leave-machine-out and 0.20 within-target (hybrid 0.49 and 0.35, dense 0.49 and 0.29). The
  protocol moves the number further than its own interval, for the reason above. Neither value measures a
  new machine of another model. In Study 2 this decides whether the confirm prompt fires on a wrong step.
- **The two offset levels.** 5.5 and 11.5 cm for full as recorded, 4.3 and 5.8 cm without the water-tank
  step, 3.3 and 4.0 cm if landing on the part counts as correct for tank and tray. 32 of the 46 on-part
  offsets are tank and tray, 28 of them from two cells of one direction, so the rule for the tank's grip
  spot decides the levels. Resampling cells gives 3.3 to 10.4 cm and 4.1 to 12.1 cm. A Study 1 participant
  sees of a profile only these two levels, since every Study 1 block is `plain`.
- **The split of the errors into geometric, semantic and gross.** The intervals are wide (geometric 0.51
  [0.31, 0.72] for full); 44 of full's 47 semantic pins are on the machine's body, not on a look-alike
  part; 11 of its 15 gross pins are one cell.
- **The same-machine offsets**: 2 offsets for full.
- Anything for a bicycle or a cabinet: only espresso machines were captured.

In `summary.md` a value marked `*` rests on fewer than `--min-n` placements (100 by default); on the two
machines that is every offset level and every mean confidence of the different-model profiles of full,
hybrid and dense. Their class mix rests on 162 placements and carries no mark, and is not solid all the
same: the mark counts placements, not cells or machines. A profile is also over visible spots only: 83 of
the 245 anchors of a kind have a hidden right spot, every one of these three methods puts a pin there, and
no profile describes those pins. A third machine would give leave-machine-out its first different-model
pair to calibrate on.

**A profile of a placements file is not a profile of a method of the pipeline.** `pairs-ai` also holds
profiles named `ai_text` and `ai_ref`. They come from the AI pointing test (`scripts/real/README.md`,
step 7): pin positions an AI model gave for the test photos, read from files and scored by the evaluation.
That test is a measurement. It is not a method of the server: nothing in the repository calls an AI model,
so no live block can run it, and its profile describes no condition a study can show. A placements file
gives one pin per step and no candidates, so in its profile the true part is "absent" for every pin on a
wrong part: a plan made from it never lists the true part on a wrong step. A class without a confidence in
the file takes the default profile's confidences in a plan, and a file without geometric errors on the
part takes its offsets. `ai_text` names no reference, so its `same_machine` and its `different_model`
profile are the same pins: the `different_model` one measures nothing about another model. Built; tested
on procedural data that such a profile loads and has the class mix of its records; no plan was made from
one.

Open for the study owner:

- whether to rebuild the profile and the plans before the studies run on real captures. The profiles of
  the two real machines now exist per method and kind of pair; which of their numbers can be used is said
  above;
- Study 2 without gross errors: accept it, or fix the error mix in the study config instead of drawing
  it from the profile;
- which method the profile should describe. It is `full` (the server's `parts`). On the same data
  `hybrid` is correct more often (0.54 against 0.42 with corrupted masks) and never falls back to
  geometry; if the live condition runs `hybrid`, `profile_hybrid.json` is the matching profile. Since
  2026-12-23 the live condition runs `hybrid` by default on a different model and `parts` on the same
  machine or model (below), so a study whose live blocks use the default has two methods, one per kind of
  pair, and neither profile describes both;
- with the current code's profile the offset levels are 1.4 to 2.2 cm apart (cabinet 6.7 and 8.1 cm,
  bicycle 3.8 and 5.9, espresso machine 6.1 and 8.3), which may be too close for participants to tell
  apart; this has not been measured.

## The live condition

A study config whose `conditions` include `live` (for example `study/configs/pilot_live.json`) gets
blocks in which nothing is injected: the runtime asks `POST /api/transfer` to place each step's anchor on
the current frame, and the server scores the placement against the target's annotation
(`docs/transfer.md`, `docs/runtime.md`).

**Method.** A live block may carry `"transfer_method": "parts" | "hybrid" | "dense"`.
`python/cwar/study/plan.py` does not write it: add it to the block in the plan file by hand, or leave it
out. The runtime page's `?transfer=` parameter wins over the block; without either, the server chooses:
`CWAR_TRANSFER_METHOD` when it was set as the server was started, else by the kind of the pair
(`docs/transfer.md`, *Kind of pair*): `hybrid` on a different model, `parts` on the same machine and on
the same model. This is the study owner's decision of 2026-12-23; before it the last step was `parts` for
every pair. On the two real machines the part matcher is correct on 18 of the 162 visible anchors of the
other machine and hybrid on 51; on the same machine the part matcher is correct on 141 and hybrid on 126
(`data/real/eval/pairs-yaw/summary.md`). These numbers are from two machines of one kind of object and 35
test photos from 25 viewpoints, frames of the scans' own videos, with a depth map rendered from the
target's scan. No pair of two captures of one model has been measured, so `same_model` keeps `parts`. The
default is built and tested on procedural data; the server has not been run with it on the real machines.

A frame without depth (the headset) also runs `hybrid` by default on a different model: the anchors the
part matcher did not match are placed by spot matching anywhere in the image. That path is tested on
procedural data (it runs and places in the image), and it has not been run on the real machines through the
server and the runtime. The evaluation measured pins placed without depth on the real machines on
2026-12-24 (`cwar eval-pairs --no-depth`, each pixel then judged by the usual rule with the depth rendered
from the target's scan, so a perfect registration is assumed). Of the 162 visible anchors, without depth
the part matcher is correct on 26 on the same machine (141 with depth) and on 16 on the other machine (18),
hybrid on 96 (126) and 43 (51), dense on 105 and 47 (unchanged). So on a headset the part matcher, which is
the default of a block on the same machine or model, is the weakest of the three methods on both kinds of
pair. The default was chosen from the numbers with depth and has not been changed: whether a frame without
depth should default to `hybrid` or `dense` on every kind of pair is the study owner's decision (open).
Limits: the same two machines and 35 test photos; the confidences of these pins were not evaluated; nothing
has run on a headset (`docs/runtime.md`, *Frames with and without depth*; `docs/transfer.md`, *Kind of
pair*).

When `hybrid` is the default of the pair and cannot run, the server runs `parts` instead of failing the
step, and the response's `method_fallback` says why in one line. That happens when the reference's spot
descriptors cannot be built (its capture folder has no training views, for example). A method that was
asked for, by the block, the URL or `CWAR_TRANSFER_METHOD`, is never replaced: the step fails with the
server's message, as before (`docs/runtime.md`, *Live condition*).

So a study whose live blocks name no method runs two methods, one per kind of pair, and a fallback changes
the method of single steps within a block. The log tells them apart (below). Whether a live block should
carry `transfer_method` explicitly is the study owner's to decide.

The first `hybrid` transfer of a reference pools its spot descriptors, which took 60 to 100 s on the RTX
5060 (`scripts/real/README.md`, step 9), and writes them to `<capture folder>/spots/`. With the default
this is the first live step on a different model. Run one transfer on the pair before a session
(`scripts/real/transfer_demo.py` without `METHOD`), or the first participant waits for it.

**What is logged.** The `step_start` of a live step carries the usual fields, with the values the server
returned:

| field | content |
|---|---|
| `target_part` | the part the server scored the step against (the part of the hand-marked spot), which need not be the plan's |
| `displayed_part`, `confidence`, `confirm_required` | where the marker was shown, the confidence shown, whether the confirm prompt fired |
| `kind` | `live` (read `error_class`, not `kind`) |
| `error_class`, `semantic_kind`, `offset_m` | the score |
| `live` | true |
| `source` | `match`, `geometry`, `dense`, `none`; or `no-frame` (the device gave no camera frame) and `error` (the request failed, with `error` holding the message) |
| `scored_by` | `server`; `client` when the frame had no depth (the headset) and the runtime lifted the pixel onto the part map and scored it itself; null when nobody scored the step |
| `truth_source` | `spot`, `offset` or null, from the server |
| `target_name`, `true_rank`, `p_not_visible`, `needs_confirmation`, `placement_iou`, `placement_purity`, `placement_coverage` | from the server's placement |
| `method`, `method_requested`, `method_source`, `method_fallback`, `frame`, `canonical`, `canonical_reason`, `model_source`, `pair_kind` | how the transfer ran |
| `similarity`, `peak_share`, `raw_confidence` | dense placements only |

`method` is the method that ran. `method_requested` is what the block or the URL asked for, and null when
neither did: the server then chose. `method_source` is who chose the method: `request` (the block or the
URL), `environment` (`CWAR_TRANSFER_METHOD`) or `pair_kind` (the default of the pair's kind).
`method_fallback` is null, or the server's one line when `hybrid` was the default and `parts` ran instead.
The two keys are in `step_start` since 2026-12-24; they are null when the server does not send them, and
absent from logs written before. They matter in one case: `parts` on a `different_model` pair with
`method_requested` null is `CWAR_TRANSFER_METHOD=parts` when `method_source` is `environment`, and hybrid
that fell back when `method_source` is `pair_kind` and `method_fallback` is set. A log without the two
keys cannot tell these apart; the server's own log can, with one warning per fallback ("transfer on
reference <key>: hybrid, the default for a different_model pair, could not run (...); parts ran instead").
`python/cwar/study/process.py` does not read any of these fields: `trials.csv` has no column for the
method, so an analysis by method has to take it from `events.jsonl`.

**An unscored step.** When the server had no truth for a step (no hand-marked spot and no target part of
the anchor's name), the step is logged with `error_class` `correct`, `scored_by` null, `truth_source`
null and `offset_m` null. A plan baked from a transfer result by `scripts/real/build_plan.py` marks such
steps `scored: false` and `kind: "unscored"`, and the runtime copies `scored` into `step_start`. A failed request or a missing frame is logged as
`error_class` `missing` with `source` `error` or `no-frame`. A placement that arrives after its step was
completed is dropped: that step has a `step_end` and no `step_start`.

**In the processing.** `python/cwar/study/process.py` (`step_status`, since 2026-12-23) gives such steps
their own `error_class` in `trials.csv`: `unscored` (`scored` false, `kind` `unscored`, or a live step shown
with `scored_by` null) and `aborted` (`source` `error` or `no-frame`). Their `is_error`, `detected`,
`detection_latency`, `recovery_time`, `false_alarm` and `placement_iou` are empty, so the analysis, which
selects rows on `is_error` 1 or 0, counts them neither as correct nor as error steps, and a participant
report on them is not a false alarm. They are not in the block's `n_errors`. Their step time, actions on the
wrong part and gaze measures are kept. A live step on which the pipeline ran but placed nothing (`source`
`none`) stays a `missing` error: the participant was shown no marker. Logs written before `scored_by` existed
are read as before.

## Counterbalancing and N

A Williams design for five conditions needs **10 sequences**: five is odd, so the square and its mirror
are both used. Order and first-order carry-over are fully balanced only when N is a multiple of 10.

| study | proposal N | fully balanced N |
|---|---|---|
| Study 1 | 16-18 | 20 |
| Study 2 | 24 | 20 or 30 |

`cwar plan` warns about this. `design_report.json` lists condition-by-position and condition-by-task
counts, and `counterbalancing.csv` lists every block.

## Measures (`cwar.study.process`)

Per step:

| measure | definition |
|---|---|
| `step_time` | `step_start` to `step_end` (s) |
| `wrong_part_action` | experimenter coded an action on the wrong part (primary) |
| `wrong_touch` | a fingertip dwelled on a non-target part (automatic) |
| `detected`, `detection_latency` | on error steps: a participant report or an experimenter-coded verbal detection |
| `false_alarm` | a detection on a correct step |
| `recovery_time` | on error steps with a wrong action or a detection: from the first of these to the step's end |
| `aoi_switches`, `dwell_*` | head-gaze transitions between label, target part, displayed part, reference view and other parts; dwell in seconds. The gazed part is found by the pixel lift's rule since 2026-12-22 (`docs/runtime.md`); AOI logs from before then are not comparable |
| `confirm_shown`, `confirm_accepted`, `confirm_overridden` | Study 2, `confirm` technique |

Per block: raw NASA-TLX, plus trust from Jian et al. (2000). Trust is the mean of items 1 to 11 with
items 1 to 5 reversed; item 12 (familiarity) is reported separately.

## Analysis (`cwar.study.analysis`)

| measure type | model | tests |
|---|---|---|
| continuous (log step time, log recovery time) | `log(y) ~ factor + task + (1 \| participant)`, ML fits | likelihood-ratio omnibus; pairwise Wald contrasts with Holm correction |
| binary (detected, wrong-part action) | GEE logistic, exchangeable working correlation, robust SEs | Wald omnibus and contrasts |
| every measure (robustness) | participant-level means | Friedman test with Kendall's W; pairwise Wilcoxon signed-rank with Holm correction |
| questionnaires (per block) | LMM on the block factor | Friedman / Wilcoxon |

Fallbacks:

- **Mixed model at the boundary.** When the random-intercept variance collapses to zero, the
  continuous model falls back to OLS with participant-clustered SEs, and the report says so.
- **Complete separation.** For binary measures, for example 0% detection of small offsets, the GEE is
  reported as not estimable and the participant-level test stands alone.

Hypothesis-specific outputs:

- **H1.** One-sided Wilcoxon tests that small offsets are absorbed (low detection, wrong-part rate not
  above the correct steps), and that semantic errors are detected less and acted on more than large
  offsets and gross errors.
- **H2.** Semantic-error detection by technique; on correct steps, cost in step time, gaze switches and
  false alarms; TLX and trust.
- **H3.** The point-biserial correlation of placement IoU with being on the right part, from the system
  evaluation. In the studies, detection as a function of placement IoU needs live-condition steps,
  because injected errors give IoU of only 0 or 1. For live steps the transfer API logs a continuous 3D
  placement IoU, combining the matched segment's purity (share of its back-projected points on the
  target part) and coverage (share of the part's samples it reaches). The analysis bins it into
  tertiles in a GEE.

Figures (`study1.png`, `study2.png`, plus SVG) show participant means with 95% bootstrap CIs, one
measure per panel.

### R equivalents (not run here; R is not installed in this environment)

```r
library(lme4); library(lmerTest); library(emmeans)
m  <- lmer(log(step_time) ~ kind + task + (1 | participant), data = trials, REML = FALSE)
m0 <- lmer(log(step_time) ~ task + (1 | participant), data = trials, REML = FALSE)
anova(m0, m)                                   # LRT, as in cwar
emmeans(m, pairwise ~ kind, adjust = "holm")
g  <- glmer(detected ~ kind + (1 | participant), family = binomial, data = subset(trials, is_error == 1))
library(ARTool); art_trust <- art(trust ~ condition + Error(participant), data = blocks); anova(art_trust)
```

## Simulated pilot

`cwar demo` runs both studies through `cwar.study.simulate.BehaviorModel`. The model's detection
probabilities are 0.08 for small offsets, 0.55 for large offsets, 0.20 for semantic and 0.80 for gross
errors. Its wrong-action rates are 0.05, 0.25, 0.70 and 0.12, and it adds technique boosts and costs.
The pipeline recovers these assumed effects. That checks the code, not the hypotheses.
