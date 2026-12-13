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
| `geo_small` / `geo_large` | offset tangent to the surface; directions that land on another part are rejected | median / 90th percentile of the on-part offsets in the task category's profile, falling back to the pooled profile (the default profile gives 5.5 / 11 cm; the demo's pipeline profile gives 4.2 / 6.1 cm for the bicycle and 11 / 30 cm for the cabinet) |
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
| `aoi_switches`, `dwell_*` | head-gaze transitions between label, target part, displayed part, reference view and other parts; dwell in seconds |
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
