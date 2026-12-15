# What to improve after the first real transfer

This is the improvement plan from the first end-to-end run on real captures (`scripts/real/`). The result files it cites live under `data/results/real/`, which is gitignored and so not in this repository.

The first real run (2026-12-14) transferred six steps from the Hamilton Beach to one De'Longhi frame (04591), and none landed correctly. On two other frames of the Hamilton Beach itself, 2 and 1 of the 6 landed correctly. This note says why, and what to change over the December break and after it.

## How this was checked

Four diagnoses ran against the saved runs: parts, matching, geometry, and decision and scoring. The geometry and decision diagnoses finished; their reports are `data/results/real/improve/report_geometry.json` and `data/results/real/improve/report_decision.json`. A session restart stopped the parts and matching diagnoses, and the adversarial checks of all four, before they wrote reports. Their numbers below come from the result files they had saved (`data/results/real/improve/parts/summary_runs.json`, `data/results/real/improve/matching/out/*.json`) and from their logged outputs (`data/results/real/improve/partial_parts_matching.txt`).

Each claim below is marked:
- **agreed**: two or more diagnoses found it independently, or it was checked against the code and the saved runs;
- **single**: one diagnosis found it and nothing has checked it yet.

Two caveats apply to every number:
- **Development frames.** Frames 04591, 07168 and 04670 were used while designing the fixes. A number from those frames is in-sample.
- **Scoring points.** Scoring uses the point the code derives on the target part (`TargetMap.anchor_point`). On the De'Longhi those points are 0.3–3.7 cm from the hand-marked spots (median 2.4 cm), so "correct within 3 cm" is approximate.

## Why the transfer failed

1. **The scans came out in far too many parts (agreed).** The lifted maps have 212 parts (Hamilton Beach) and 178 (De'Longhi). The synthetic references and targets have 17–39. (An earlier note in this session said "10–20"; that was wrong, and the geometry report repeats the error.) Single physical parts are split into several pieces: the Hamilton Beach knob and portafilter each into about 9–11, and its drip tray into dozens. Only 31% of the drip tray's surface and 13% of the translucent tank's is assigned to any part.
2. **The matcher found a part for none of the six steps (agreed, checked against `transfer_04591.json`).**
   - For three steps, "not visible" was the top option.
   - For the other three, the step's best live region went to another of the 212 reference pieces in the one-to-one assignment.
   - Across the 18 placements of the three frames, 17 fell back to geometry. Only 8–17 of the 212 reference parts get a live region in a frame, which has 20–24 segments.
3. **The fallback alignment is unconstrained (agreed, checked in the code).**
   - `similarity3d` fits a free rotation and scale, with no plausibility check (`transfer/geometry.py:168-174`), although both instance frames are upright and in meters.
   - On the Hamilton Beach controls it returned 20° and 56° rotations with scales of 0.92 and 1.15. The identity is exact there, and gives 12 of 12 correct.
   - The inlier test counts reference parts, not live regions, so it never rejects a model (`matching.py:130`).
4. **On a different machine, no alignment can be enough (agreed, three diagnoses).**
   - Even an oracle alignment fitted on the six labelled parts leaves a median of about 5 cm (5.0–5.7 cm, depending on the fit and the reference points), because the two machines place their controls differently.
   - On the De'Longhi the steps have to be found by matching. Geometry can at best narrow the search.
5. **The confidence shown for a fallback is P(not visible) (agreed, checked in the code).**
   - `_resolve` gives an unassigned part the probability of the "not visible" option, and `place_anchors` copies it onto the geometry placement.
   - On the real frames it carries no signal: AUROC 0.52, on 18 placements.
   - The app then shows "78%" on a guess 10 cm off.
6. **The app pinned each step on the wrong point (agreed, fixed for this run).** The candidates technique pins the step on the first candidate. For a fallback, that was a live region the matcher had given to another reference piece, not the scored placement. On the De'Longhi it was 4–16 cm from the hand-marked spots.
   - `scripts/real/build_plan.py` now puts the scored placement first.
   - `plan_real.json`, the screenshots and the demo video were regenerated.
   - `web/src/live.ts` (`liveDisplay`) still has the same order for live frames and is not changed.

Not causes (single, from the geometry diagnosis): depth, units, the cx/cy choice and the camera poses. The live points lie within about 5 mm of the target splat. Retuning the confidence is not a fix either. Plugging in the synthetic calibration moves none of the 36 saved placements (decision). Sweeping the temperature changes no placement, and lowering the "not visible" score adds matches but almost no correct ones (matching).

## Over the December break

Ordered by value for effort.

1. **Mark the right spot of every step on every machine, and label physical parts (agreed).**
   - One click per step per machine, checked in a second view, plus SAM-assisted masks for the step parts and the parts they can be confused with (all buttons and knobs). That is about 1 hour per machine.
   - Score against these points and parts instead of `anchor_point`. Re-scored this way, the controls go from 3/12 to 5/12 within 3 cm; the De'Longhi stays at 0/6.
   - The masks the decision diagnosis drew automatically (`data/results/real/improve/decision/labels/`) need checking by hand first. The Hamilton Beach drip-tray mask covers part of the base.
2. **Give a fallback placement its own confidence, and stop pinning it as a sure point (agreed; small).**
   - Return P(not visible) and a placement confidence separately. A fallback gets its measured hit rate: 0.07 on the synthetic calibration split, to be re-fitted on real pairs.
   - Compute `confirm_required` instead of hard-coding False.
   - On the synthetic held-out split this lifts the AUROC for "correct" from 0.74 to 0.88 and cuts the ECE from 0.28 to 0.07 (single, decision diagnosis).
   - Files: `transfer/placement.py`, `web/src/live.ts`, `run.ts`, `console.ts`.
3. **Constrain the alignment to a turn about the vertical axis plus a shift, at scale 1 (agreed; 0.5–1 day).**
   - Let the canonical frame compete as a hypothesis, and count live-region inliers.
   - On six held-out Hamilton Beach frames, correct placements rose from 6.5/36 to 23.7/36, and to 31/36 when the canonical frame was trusted outright (geometry).
   - The matching diagnosis found the same direction on its own frames: 12/42 to 24/42.
   - It barely helps the De'Longhi: 2.6/36 to 5.2/36.
4. **Merge the over-split parts before matching (single, mixed result).**
   - Merging by SAM co-membership (212 to 50 parts) produced more matches but not more correct placements (`data/results/real/improve/parts/summary_runs.json`), because the alignment noise dominates.
   - Retry it after fix 3.
5. **Capture.** The translucent tank and the shiny drip grate do not lift (13% and 12% assigned). The two-state capture in the plan (parts in place and removed) is the way to get them. Normalising each machine's front and origin in `prep_instance.py` helps modestly: held-out De'Longhi frames went from 5.0/36 to 10/36 (single).

## January and beyond

6. **Match each step's own image patch, not only whole parts (single; the most promising lead).**
   - Pool the DINOv2 feature at the authored spot over 17–27 reference views, then take the best-matching pixel in the live frame.
   - On seven De'Longhi frames this placed 15 of 42 steps within 3 cm, against 3 of 42 for the current matcher, with no prior and nothing tuned. On frame 04591 the portafilter, brew button and knob landed within 2 cm.
   - On the Hamilton Beach it placed 33 of 42 steps within 3 cm, against 12 of 42.
   - Scored against `anchor_point`, so it needs re-checking against the hand-marked spots (fix 1) on frames that were not used to build the scans.
   - Code: `data/results/real/improve/matching/dense_probe.py`, results `data/results/real/improve/matching/out/dense_probe.json`.
7. **Calibrate on real data (agreed).** Fit the temperature, the "not visible" threshold, the fallback hit rate (separately for the same model and for different models) and the show threshold. Leave one machine out each time. The 18 placements so far calibrate nothing: about 100 labelled placements are needed per quantity.
8. **Evaluate on held-out frames (agreed).**
   - Hold out about 30 frames per target: walk views removed before training, tripod frames at rest, and a few with step parts hidden.
   - Use every ordered pair of machines. Report physical-part hits and hits within 2/3/5 cm with bootstrap CIs, plus the oracle-alignment residual per pair as a measure of how different the layouts are.
   - The current "test" split is every 8th training view, which is not held out.
9. **Fix the study error profile (single).** In the synthetic records, 86% of "geometric" errors are fallbacks, so the confidence that Studies 1 and 2 show on geometric errors is drawn from P(not visible). Its mean is 0.60 and would be about 0.14 if corrected. Rebuild `profile_full.json` with the corrected confidence, then regenerate the study plans and the README figure. This changes the study design, so it is a decision for the study owner.

## Open questions

- What is the "right spot" when the layouts differ, for example the De'Longhi knob on its side face? The labelling rule needs writing down before any distance on different models means much.
- Should the power and brew buttons count as the same kind of part? That decides whether swapping them is a "repeated-part" error.
- On different models, should a fallback be shown at all, or only as an area plus the reference view, with a confirm?
- The free-similarity alignment works on synthetic data, maybe because those part maps have few pieces. This has not been measured.
