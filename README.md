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
tested end to end. The same code takes real captures (see `docs/pipeline.md`).

## What maps to what

| proposal | implementation | entry points |
|---|---|---|
| 5.1 capture checks | phone video to sharpest frames, COLMAP model, coverage and blur report; step videos placed in their scan's frame | `cwar capture`, `python/cwar/capture/`, `captures/` |
| 5.1 semantic splat construction | pure-PyTorch 3DGS rasterizer exposing blending weights; training-free lifting of SAM masks and DINOv2 features; part frames, multi-view descriptors, adjacency graph | `cwar lift`, `python/cwar/lifting/` |
| 5.1 view-consistency check (ComplicitSplat) | held-out rendered-part IoU, per-Gaussian identity consistency, spherical-harmonic and descriptor view dependence, flagged parts | `cwar consistency` |
| 5.2 part-anchored authoring | WebXR authoring on the splat, a captured video frame, or the registered physical object; part naming, concepts, merges; landmarks; formative-session logging | `/?mode=author` |
| 5.3 cross-instance transfer | SAM + DINOv2 live regions; RANSAC geometry; spectral graph matching with adjacency; calibrated confidence with a "not visible" option; three baselines; live transfer API | `python/cwar/transfer/`, `POST /api/transfer` |
| 5.4 uncertainty communication | plain, confidence-styled, top-k candidates, reference view, confirm-before-proceed | `web/src/techniques.ts` |
| 5.5 error injection | geometric (small/large), semantic (repeated/neighbour), gross; magnitudes, confidences and candidate ranks from the profile; every injection re-verified by the taxonomy; `live` blocks | `python/cwar/study/injection.py` |
| C1 error characterisation | taxonomy, system evaluation, error profiles | `cwar eval` |
| 6 Studies 1 and 2 | Williams designs, session plans, Quest 3 runtime, console, questionnaires, event logs, measures, LMM/GEE/Friedman analysis, figures | `cwar plan / serve / process / analyze` |
| 7 system evaluation (RQ3) | placement IoU, anchor distance, PCK, ECE, IoU-accuracy correlation, per category, against baselines and ablations | `data/results/eval/` |
| months 1-2 materials | IRB protocol draft, consent form, experimenter script with debriefing, interview guide, codebook | `study/protocol/` |

Design details are in `docs/pipeline.md`, `docs/transfer.md`, `docs/runtime.md` and
`docs/studies.md`.

## Setup

Requirements: Python 3.10+, PyTorch 2.1+ (CUDA recommended), Node 20+.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -e ".[models,plots,dev]"
python -m cwar models                                   # DINOv2-small + SAM ViT-B into ./models
cd web && npm install && npm run build && cd ..
```

## Quick start

```bash
python -m cwar demo --data data           # about 7 min from a clean start on an RTX 4060 Laptop GPU; --fast about 1.5 min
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
objects or people. `cwar demo` produces all of them except two. The renderer parity figure comes from
the end-to-end tests, and the transfer table from the same evaluation with SAM segmenting the live
frames:

```bash
python -m cwar eval --root data/synth --masks sam --out data/results/eval_sam   # about 7 min
```

**Transfer** (`data/results/eval_sam/summary.md`). Each category has two target instances: the first
calibrates confidence and the second is held out. Each method is scored on 786 anchors on the held-out
targets: 30 headset frames × 10 anchors per category, counting only anchors visible in the frame.

| method | correct | geometric | semantic | gross | missing |
|---|---|---|---|---|---|
| full: geometry + adjacency graph matching | 30% | 37% | 16% | 12% | 5% |
| adjacency only, no geometry | 15% | 11% | 12% | 13% | 48% |
| appearance only (SOCO-style nearest neighbour) | 24% | 17% | 25% | 16% | 18% |
| single-frame reference (status quo) | 28% | 19% | 33% | 17% | 3% |
| category box + fixed offsets | 1% | 51% | 19% | 30% | 0% |
| manual re-anchoring (1 cm pointing noise) | 80% | 4% | 16% | 0% | 0% |

- **Semantic errors drop.** Graph matching roughly halves semantic errors (a wrong but plausible part)
  against the single-frame status quo, from 33% to 16%. With SAM-like corrupted masks the drop is from
  34% to 20% (`data/results/eval/summary.md`). Of the remaining semantic errors, 39% land on a repeated
  instance of the right concept and 61% on a neighbouring part.
- **Most geometric errors float off the object.** For the full method, 80% of geometric errors land on
  no part, a median of 20 cm away. Only 20% are offsets along the right part.
- **Confidence carries signal but overlaps.** Mean confidence is 0.72 on correct placements, 0.58 on
  geometric errors, 0.45 on semantic errors and 0.42 on gross errors. Expected calibration error
  against landing on the right part is 0.15.
- **Placement IoU tracks correctness**, the system half of H3: point-biserial r = 0.88 with landing on
  the right part.
- **The top-k list often cannot help.** When a placement is wrong, the true part is not among the
  matcher's top four candidates 57% of the time, and 65% with corrupted masks.
- **The cabinet is the hardest category:** large planar parts, open doors on some targets, tiny
  hinges. Most of manual re-anchoring's semantic errors are on small parts such as hinges, hubs, gauges
  and buttons, where 1 cm of pointing noise lands on a neighbour.

**The profile that calibrates the studies.** The demo copies the full method's corrupted-mask profile
to `data/profiles/pipeline.json`. Plans draw from each category's own profile, and the small and large
geometric offsets are the median and 90th percentile of its on-part offsets:

| category | small offset | large offset |
|---|---|---|
| bicycle | 4.2 cm | 6.1 cm |
| espresso machine | 4.1 cm | 6.4 cm |
| cabinet | 11.1 cm | 30.4 cm |

For the bicycle and espresso machine the two levels are only about 2 cm apart, which may be too close
for Study 1 to separate. The quantiles are set by `geometric_levels` in the study config, such as
`study/configs/study1.json` passed to `cwar plan --study`. The profile's highest quantile is 0.95,
about 8 cm for those two objects. Real captures will give their own profile.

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
simulator. For example, Study 1 detection is 13% for small offsets, 65% for large, 17% for semantic and
70% for gross errors (Friedman p < 1e-7). This checks the code, not H1 or H2.

## Tests

```bash
python -m pytest python/tests             # Python
cd web && npm test                        # TypeScript unit tests
cd web && npx playwright install chromium && npx playwright test   # end to end (needs `cwar demo` data + a build)
```

| suite | count | covers |
|---|---|---|
| Python (about 1 min, CPU) | 71 | rasterizer against a brute-force compositor; PLY, camera and web formats; categories; lifting quality; repeated-part disambiguation; calibration; taxonomy and profiles; consistency flags; Williams squares; verified injection; candidate-list probabilities; plans; simulate, process and analyse; server, WebSocket relay and live transfer; capture coverage geometry, blur runs, camera export and robust model alignment |
| TypeScript unit | 12 | Horn registration, the anchor convention and splat format against Python fixtures, confidence styling, telemetry, depth sort |
| Playwright end to end (about 3 min) | 6 | home; questionnaire scoring; a console-driven block in desktop simulation with event-log checks; authoring; render parity; the live condition |

The end-to-end run leaves excluded test sessions in `data/sessions/` and an `e2e-live` study in
`data/studies/`. Processing skips excluded sessions; delete both before collecting real data.

## Repository layout

```
python/cwar/      gs (model, rasterizer) - io - synth - perception (DINOv2, SAM) - lifting - transfer
                  errors - evaluation - study (design, injection, plan, instruments, process, analysis,
                  simulate) - server (FastAPI) - cli
python/tests/     pytest suite
captures/         checks of the espresso-machine phone videos: reports, contact sheets, poses (videos, frames
                  and COLMAP models stay local)
web/              three.js + WebXR app: authoring, runtime, console, questionnaires; vitest + Playwright
docs/             pipeline, transfer, runtime, studies
study/            configs (Study 1, Study 2, live pilot), task guide, protocol materials
scripts/          fixture generation for cross-language tests
```

## Not done here, and why

- **No splats of real objects yet, and no participants.** Phone videos of three espresso machines are
  checked and reconstructed with COLMAP in `captures/` (see `captures/README.md`); training splats from
  them needs CUDA PyTorch and a 3DGS trainer. The formative sessions, both studies and the IRB
  submission need the lab, objects and people. Procedural objects stand in for captures.
  Simulated participants with *assumed* effects stand in for data, to exercise processing and analysis.
  Nothing in the results above is evidence for H1 or H2.
- **No Quest 3 on hand.** The following use standard WebXR and three.js APIs but have run only in
  desktop simulation and headless Chromium, never on a device:
  - the passthrough session;
  - hand-tracking touches and fingertip registration;
  - the in-headset panels;
  - the camera-access path for live frames.
  The live condition is verified end to end in simulation.
- **SOCO comparability.** SOCO's data format was not available. PCK and 2D-to-2D matching are in
  place; a loader is the missing piece.
- **R.** The R model specifications in `docs/studies.md` were not run; R is not installed here. The
  Python analysis they mirror is tested.
- **Licence.** Not chosen. The open-source release (C4) needs the lab's decision.
- **Sample sizes.** With five conditions a Williams design has 10 sequences. Order is fully balanced at
  N = 20 for both studies, not at the proposal's 16-18 and 24, so the configs use 20.
- **The proposal's background paragraph** (prior work with the lab) is yours to write.
