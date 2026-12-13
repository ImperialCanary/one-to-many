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
   - a similarity for 3D to 3D;
   - a 2D affine for image pairs.
3. **Unary score.** `U = w_app * app + w_geo * exp(-|T(c_r) - c_a|^2 / 2(0.12 L)^2)`, where `L` is the
   live object scale.
4. **Pairwise score.** `w_rel` rewards agreement between predicted and observed relative displacements.
   `w_adj` rewards keeping part-graph adjacency in the image ("the left pedal is adjacent to the left
   crank").
5. **Joint assignment.** Spectral matching (Leordeanu and Hebert) on `diag(U) + M`, followed by greedy
   one-to-one discretisation.

Each reference part then gets a softmax over its candidates **and a "not visible" option**, using
context scores against the joint assignment. That probability is the confidence the runtime shows.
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
| `full` | yes | yes | yes |
| `no_geometry` | no | yes | yes |
| `appearance` (SOCO-style nearest neighbour) | no | no | no |

Baselines (`cwar.transfer.baselines`):

- **Single-frame reference.** The frame-based status quo: the anchor pixel in one authored frame is
  transferred by DINOv2 nearest neighbour.
- **Category detector plus fixed offsets.** Normalised coordinates in the object box.
- **Manual re-anchoring.** Ground truth plus pointing noise (1 cm or 4 px), at a time cost.

Placement (`cwar.transfer.placement`) re-expands the anchor's offset with the *live* part's extents.
In 3D it does this in reference-aligned axes through the inverse of the fitted model; in 2D it projects
through the affine camera and scales by size. The result is then snapped onto the segment. When a part is
not visible, the model's prediction of where it should be is returned with `source: "geometry"`.

## Error taxonomy (`cwar.errors.taxonomy`)

| class | definition |
|---|---|
| correct | on the target part, within 3 cm of the authored spot (2D fallback: 6% of the object diagonal) |
| geometric | on the target part but further (`on_part`), or floating off the object on no part (`off_object`); injected offsets are calibrated from `on_part` errors only |
| semantic | on a plausible wrong part: same concept (a *repeated* instance) or adjacent in the part graph (a *neighbour*) |
| gross | on an implausible part: different concept, not adjacent |
| missing | nothing placed |

The landed part is the part owning the nearest surface sample within 2 cm. The lookup uses a KD-tree
over every sample of the target. The same classifier verifies every injected manipulation in the
studies.

## Evaluation (`python -m cwar eval`)

```bash
python -m cwar eval --root data/synth --categories bicycle,espresso,cabinet --masks sam --out data/results/eval_sam
```

For each category, every target instance's live frames are paired with the reference. That is 150 to
300 pairs at the default settings, matching the proposal. Outputs:

- `records.jsonl`: one row per method, frame and anchor, with:
  - error class and semantic kind;
  - landed part;
  - distances in metres and pixels;
  - PCK@0.05 and PCK@0.1 (SPair convention, alpha times the larger bbox side);
  - placement IoU of the matched segment against the target part mask;
  - confidence;
  - the true part's rank among the candidates.
- `summary.md` / `summary.json`: per method and category on held-out targets. The first target of each
  category is the calibration split. `iou_vs_correct_part` is the point-biserial correlation between
  placement IoU and being on the right part, the system half of H3.
- `profile_<method>.json`: the **error profile**:
  - class frequencies and semantic sub-types;
  - geometric offset quantiles in metres;
  - per-class confidence histograms;
  - true-part rank when wrong;
  - ECE.

`profile_full.json` is what calibrates Study 1 offsets and Study 2's error mix. `cwar profile` writes a
literature placeholder built from SOCO's 79% concept versus 60% instance accuracy, which can be used
before any capture exists.

### SOCO comparability

The proposal asks for keypoint-transfer PCK on the nearest SOCO categories. The PCK machinery is
general (`cwar.evaluation.metrics.pck`), and the matcher runs 2D to 2D with `model_kind("2d","2d")`.
SOCO's data format was not public when this was written, so a SOCO loader still has to be written
against its release; SPair-71k-style JSON (`src_kps`, `trg_kps`, `trg_bndbox`) maps directly onto
`pck`.

## Live transfer in the runtime (the "live" condition)

`POST /api/transfer` takes a frame, its intrinsics and pose, optional depth, and the reference,
guidance and target ids. It returns placements in world and object coordinates. When the target is
annotated, each placement is also scored with the taxonomy above, so live steps are logged with the
same fields as injected ones. The result also includes a continuous 3D placement IoU: the matched
segment's purity times coverage against the target part's surface samples. It is conservative, because
coverage counts occluded samples, whereas the evaluation's 2D mask IoU uses the visible ground-truth
mask. Add `"live"` to a study's `conditions` to get blocks whose anchors come from the pipeline at run
time. The desktop simulation captures the stand-in view with a CPU depth map.
Devices exposing WebXR Raw Camera Access send passthrough frames; that path is untested on hardware.
