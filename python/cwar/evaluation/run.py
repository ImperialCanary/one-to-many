"""System evaluation (Section 7, RQ3): anchor transfer over reference-splat / live-frame pairs.

A reference instance carries a lifted part map and an authored guidance package; every target instance
contributes frames with ground truth (the ``live`` split). Each method places every anchor in every frame,
and each placement is classified with the error taxonomy and measured against the right spot of its step.

``CategoryEval`` evaluates one reference against any targets. Its defaults are the procedural layout
(``<root>/<category>/ref`` and the targets ``t*``); ``ref_dir`` and ``target_dirs`` name any other
instances, for example the hand-annotated real machines (the instance layout is the same: ground-truth
labels beside the splat, the right spots of the task steps in object.json, frames in ``live/``, and an
optional ``live/hidden.json`` naming the parts that were removed or covered in a frame).

Outputs of ``evaluate`` (in ``out_dir``): records.jsonl (one row per method x frame x anchor), summary.json,
summary.md, and one error profile per method (profile_<method>.json) -- the profile of the full
method is what calibrates the studies.

Methods. The matchers (``MATCHERS``) place a step on the segment its part was matched to, or where the
geometric model predicts the part. ``dense`` places each step at the live pixel that best matches the
step's own image patch (``transfer.dense``), without parts; ``hybrid`` keeps the full matcher's matches and
lets dense matching place every step the matcher did not match. The rest are baselines.

The canonical frame. Procedural instances are generated in a canonical object frame (Y up, metres, same
origin and front), and the live frames of a target are rendered in the target's own object frame. The full
method uses that (``canonical_frames``), and the ``canonical`` baseline shows how much the shared frame
explains with no perception at all. A real capture is in such a frame only when it was normalised, so the
assumption is decided per reference/target pair (``EvalConfig.canonical``): for a pair that is not
canonical every matcher runs without it and the ``canonical`` baseline is not run, because its premise is
false. ``no_canonical`` and ``free_similarity`` are the alignments without the assumption.

Calibration is split into collecting and fitting (``collect_calibration``, ``fit_calibration``,
``apply_calibration``), so that samples from several references can be pooled before anything is fitted.

Placements made outside the pipeline (``CategoryEval.external``, read from files by ``evaluation.external``)
get their records in ``run`` through the same ``_record`` as every method's, under their own method name and
with the source "external". Nothing is fitted for them or from them.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..errors.profile import build_profile, ece
from ..errors.taxonomy import (Classification, ErrorClass, TargetTruth, Tolerances, classify, landed_part_2d,
                               landed_part_3d)
from ..io.ply import load_gaussians_ply
from ..lifting.merge import partmap_stamp
from ..lifting.parts import PartMap
from ..perception.features import build_extractor
from ..pipeline import (gt_partmap_web, guidance_file, instance_frame, load_image, load_instance_gaussians,
                        make_mask_source, split_frames)
from ..synth.dataset import load_depth_png, load_label_png
from ..transfer.baselines import BoxOffsets, ManualReanchor, RefFrame, SingleFrameNN, category_foreground
from ..transfer.dense import (DenseConfig, SpotDescriptors, cached_spot_descriptors, place_dense, place_hybrid,
                              reference_frames, spot_cache_path, spot_visibility)
from ..transfer.matching import MatchConfig, MatchResult, as_3d_frame, calibrate, check_features, match, rescore
from ..transfer.placement import Placement, place_anchors
from ..transfer.regions import live_regions, reference_regions
from ..util import NumpyJSONEncoder, dump_json, ensure_dir, load_json, log
from .metrics import auroc, bootstrap_ci, mask_iou, pck, point_biserial

MATCHERS = {
    "full": lambda: MatchConfig(canonical_frames=True),
    "no_canonical": lambda: MatchConfig(),  # upright RANSAC alone: no identity hypothesis, no model of last resort
    # the first version's alignment: free rotation and scale, accepted on its inlier count alone. Not bit-identical
    # to it: inliers are counted one-to-one, a refit that lowers the score is dropped, and the threshold has a floor.
    "free_similarity": lambda: MatchConfig(geometry_3d="similarity", chance_margin=0.0),
    "no_geometry": lambda: MatchConfig.adjacency_only(),
    "appearance": lambda: MatchConfig.appearance_only(),
}
# "hybrid": the full matcher's matches, dense spot matching for every anchor it did not match; "dense": dense alone
DENSE_METHODS = ("hybrid", "dense")
BASELINES = ("canonical", "single_frame", "box_offsets", "manual")
ALL_METHODS = tuple(MATCHERS) + DENSE_METHODS + BASELINES
CANONICAL_CONFIDENCE = 0.5  # the canonical baseline has no evidence to grade: a constant, like box_offsets
WITHIN_M = {"within_2cm": 0.02, "within_3cm": 0.03, "within_5cm": 0.05}  # distance thresholds reported per record
CI_METRICS = ("correct", "part_hit") + tuple(WITHIN_M)  # shares that get a bootstrap interval in the summary
# the frame sampling unit of the intervals: placements of one frame under one reference share the segmentation and
# the alignment. An evaluation that pools references over the same target frames passes ("target", "frame").
CLUSTER_KEYS = ("category", "reference", "target", "frame")
UNLABELLED = -1  # ``landed_3d``: the placement lies on a surface of the target that carries no part label
EXTERNAL = "external"  # the records' "source" of a placement read from a file (``evaluation.external``)


@dataclass
class EvalConfig:
    methods: tuple = ALL_METHODS
    masks: str = "sam"  # live-frame segmentation: sam | gt | gt-noisy
    features: str = "dinov2"
    use_depth: bool = True
    max_frames: int | None = None
    calibrate: bool = True
    tolerances: Tolerances = field(default_factory=Tolerances)
    device: str | None = None
    seed: int = 0
    fallback_confidence: str = "hit_rate"  # passed to every matcher; "not_visible" reproduces the first profiles
    split: str = "live"  # the frame split of the targets that is evaluated; every frame needs gt/ and depth/
    # whether reference and target share a canonical object frame: None = per pair, from ``pipeline.instance_frame``
    # of both; True / False = assume it, or not, for every pair
    canonical: bool | None = None
    # folder for the pooled spot descriptors of the dense methods when the reference instance must not be written
    # (None: <reference>/spots, where the server looks for them too)
    spot_cache: str | None = None
    n_boot: int = 2000  # bootstrap resamples behind the intervals of the summary; 0 = no intervals
    dense: DenseConfig = field(default_factory=DenseConfig)  # for "dense" and "hybrid"; max_confidence is fitted


@dataclass
class AnchorTruth:
    """Ground truth of one anchor in one live frame."""
    target: int  # index of the part the step belongs to on the target
    position: np.ndarray  # (3,) the right spot, in the target's object frame (metres)
    uv: np.ndarray  # (2,) its pixel
    visible: bool  # inside the image and not occluded


@dataclass
class Target:
    """A target instance as the evaluation needs it (``CategoryEval.target``)."""
    dir: Path
    name: str  # the folder name: the records' "target"
    truth: TargetTruth
    meta: dict  # object.json
    canonical: bool  # whether the reference/target pair is taken to share a canonical frame
    # {frame: names of the parts that were removed or covered when it was taken} (<split>/hidden.json): the labels
    # and the depth of such a frame can still show the part, but nothing on it can be seen
    hidden: dict[str, set] = field(default_factory=dict)
    # whether some of the target's surface carries no part label (a hand-annotated machine is labelled on the step
    # parts and their look-alikes only): pixels and points without a label are then not "background"
    partial: bool = False
    # index of the part that took every Gaussian nobody clicked (object.json "annotation"."rest"; None on a
    # procedural instance): it touches every other part, so a placement on it reads as a "neighbor" confusion
    rest: int | None = None
    # the steps of the guidance that cannot be judged on this target, [{"step" (from 1), "anchor", "reason"}]:
    # no entry in anchors_gt, a part this machine does not have, or a spot that is not marked (or was not
    # confirmed, which the annotation writes as a null position). They get no record: not visible, not missing.
    skipped_steps: list = field(default_factory=list)


@dataclass
class FrameSample:
    """What one frame of one target contributes to a calibration (``CategoryEval.collect_calibration``).

    Nothing in it depends on the values being fitted, so samples of several targets and several references
    can be pooled, split by kind of pair and fitted any number of times (``fit_calibration``).
    """
    category: str
    reference: str
    target: str
    frame: str
    canonical: bool
    # matcher name -> (uncalibrated match result, {reference index: correct live index, or -1 if the part is
    # not visible}): the pairs ``matching.calibrate`` takes
    matches: dict[str, tuple[MatchResult, dict[int, int]]]
    # one entry per anchor that has a right spot on the target: {"anchor": id, "step": int (from 1), "ref": index
    # of its part in the match results, "visible": whether the spot is visible in the frame}
    anchors: list[dict]
    # method name -> one outcome per entry of ``anchors``, in that order. For a matcher: the placement the anchor
    # gets when its part has no segment (the geometry fallback, or nothing). For "hybrid": the dense placement
    # that takes that fallback's place. For "dense": its placement. An outcome is {"source", "confidence",
    # "correct", "error_class", "part_hit", "distance_m", "similarity", "peak_share", "raw_confidence"}.
    outcomes: dict[str, list[dict]]


def smoothed_hit_rate(hits: int, n: int, prior: float) -> float:
    """Add-one smoothing towards ``prior``: one pseudo-hit among 1 / prior pseudo-placements,
    (hits + 1) / (n + 1 / prior).

    The plain add-one estimate (hits + 1) / (n + 2) pulls towards one half, which is far from what fallbacks
    achieve: one failed fallback in the calibration frames gave every fallback of the test split a confidence
    of 0.33, and none 0.07. This one equals the prior at n = 0 and moves away from it as placements come in.
    """
    prior = float(np.clip(prior, 1e-6, 1.0))
    return (hits + 1.0) / (n + 1.0 / prior)


def canonical_placements(anchors: list[dict], camera) -> list[Placement]:
    """Baseline: the authored position copied into the target's object frame unchanged (no perception)."""
    out = []
    for a in anchors:
        X = np.asarray(a["position"], float)
        uv, z = camera.project(X[None])
        out.append(Placement(a["id"], a["part_id"], -1, None, uv[0].tolist() if z[0] > 0 else None, X.tolist(),
                             CANONICAL_CONFIDENCE, "canonical"))
    return out


def needs_live(methods) -> bool:
    """Whether any of the methods looks at the live frame: every one but "canonical" (a copied position) and
    "manual" (a hand placement drawn around the right spot). When none does -- only those two, or only
    placements read from files -- a frame needs no features and no masks, and a run no feature extractor."""
    return any(m not in ("canonical", "manual") for m in methods)


def external_placement(an: dict, entry: dict | None) -> Placement:
    """The placement a file gives an anchor (``evaluation.external``; ``entry`` is the file's placement for the
    anchor's step in the frame). It has a pixel only, which ``_classify`` lifts with the frame's depth like any
    other. The confidence is the file's, or None when it gave none: there is then nothing to grade. What the
    file said about seeing the spot is kept as ``p_not_visible``: 1.0 for "cannot be seen", 0.0 for "can",
    None when it did not say; the pin is scored whatever it said. ``entry`` None is a step the file left out
    of a frame it covers: nothing was placed."""
    if entry is None:
        return Placement(an["id"], an["part_id"], -1, None, None, None, None, EXTERNAL)
    visible = entry.get("visible")
    return Placement(an["id"], an["part_id"], -1, None, entry.get("uv"), None, entry.get("confidence"), EXTERNAL,
                     p_not_visible=None if visible is None else float(not visible))


def target_truth(target_dir: Path) -> tuple[TargetTruth, dict, dict]:
    """Ground truth of a target instance: its parts with their surface samples, object.json, and the runtime
    part map built from the labels. The labels come from the splat (procedural instances) or from the file
    beside it (annotated real instances); Gaussians without a label (-1) belong to no part.

    A hand-annotated machine is labelled on the parts of the steps and their look-alikes only. Its unlabelled
    surface samples are kept on the truth as ``unlabelled`` (a KD-tree, None when every opaque Gaussian has a
    label, as on procedural instances), so that a placement on an unlabelled part is not taken for one on the
    nearest labelled part (``landed_3d``)."""
    target_dir = Path(target_dir)
    g = load_instance_gaussians(target_dir)
    if "gt_part" not in g.extra:
        raise FileNotFoundError(f"{target_dir} has no ground-truth part labels: neither a gt_part property in "
                                f"splat.ply nor gt_part.npy beside it. A target has to be annotated before it "
                                f"can be evaluated on.")
    meta = load_json(target_dir / "object.json")
    gp = g.extra["gt_part"].astype(np.int32)
    web = gt_partmap_web(g, gp, meta["parts"])
    op = g.opacities()
    web["points"] = {}
    for p in web["parts"]:
        idx = np.nonzero((gp == p["id"]) & (op > 0.3))[0]  # all surface samples (KD-tree lookup)
        web["points"][str(p["id"])] = g.means[idx].tolist()
    truth = TargetTruth.from_web_partmap(web)
    rest = g.means[(gp < 0) & (op > 0.3)]
    truth.unlabelled = None
    if len(rest):
        from scipy.spatial import cKDTree

        truth.unlabelled = cKDTree(rest)
    return truth, meta, web


def landed_3d(truth: TargetTruth, xyz, max_dist: float) -> int | None:
    """The part a 3D placement lies on: the part of the nearest labelled surface sample within ``max_dist``
    (``taxonomy.landed_part_3d``), None when nothing is that near, and ``UNLABELLED`` when the nearest surface
    is one without a label. Without this a placement on an unlabelled part of a partly labelled machine
    counts for the nearest labelled part, which next to the step's own part reads as "on the right part"."""
    landed = landed_part_3d(truth, xyz, max_dist)
    tree = getattr(truth, "unlabelled", None)
    if tree is None:
        return landed
    du, _ = tree.query(np.asarray(xyz, float), k=1, distance_upper_bound=max_dist)
    if not np.isfinite(du):
        return landed
    if landed is None:
        return UNLABELLED
    dl, _ = truth._tree[0].query(np.asarray(xyz, float), k=1)
    return UNLABELLED if du < dl else landed


def check_task(guidance: dict, meta: dict, target_dir: str | Path) -> None:
    """Refuse a target that is annotated for another task than the guidance package was authored for: anchors
    and right spots are paired by step number, which means nothing across two tasks. A package or an instance
    that names no task is taken on trust."""
    want, have = guidance.get("task"), (meta.get("task") or {}).get("id")
    if want and have and want != have:
        raise ValueError(f"the guidance package {guidance.get('id')!r} is for the task {want!r}, but {target_dir} "
                         f"is annotated for the task {have!r}: their steps do not correspond")


def region_truth(live_labels: np.ndarray, gt: np.ndarray, ids: np.ndarray, min_purity: float = 0.5,
                 partial: bool = False) -> dict[int, int]:
    """Majority ground-truth part (or -1) of each live segment id: the part with the most labelled pixels of
    the segment, when it holds at least ``min_purity`` of them.

    ``partial``: the target is labelled on some of its parts only, so a pixel without a label can be another
    part. The majority part must then hold ``min_purity`` of ALL the segment's pixels: the segment of an
    unlabelled part that overlaps a labelled neighbour by a few pixels is nobody's, not the neighbour's."""
    out = {}
    for i in ids:
        px = gt[live_labels == i]
        g = px[px > 0]
        if len(g) == 0:
            out[int(i)] = -1
            continue
        vals, cnt = np.unique(g, return_counts=True)
        j = int(np.argmax(cnt))
        out[int(i)] = int(vals[j]) - 1 if cnt[j] >= min_purity * (len(px) if partial else len(g)) else -1
    return out


def spot_flags(distance_m: float | None, landed: int | None, target: int) -> dict:
    """The per-record hit measures: ``part_hit`` (the placement landed on the part of the step) and
    within_2cm / within_3cm / within_5cm (its 3D distance to the right spot is at most that; False when
    nothing was placed or no 3D position is known, which is when the distance is not a number)."""
    d = float("nan") if distance_m is None else float(distance_m)
    return {"part_hit": landed is not None and int(landed) == int(target),
            **{k: bool(np.isfinite(d) and d <= lim) for k, lim in WITHIN_M.items()}}


class CategoryEval:
    """One reference instance against any number of targets.

    ``CategoryEval(root, category, cfg, extractor)`` is the procedural layout: the reference is
    ``<root>/<category>/ref`` and the targets are its siblings ``t*`` that have the evaluated split.
    ``ref_dir`` and ``target_dirs`` name other instance folders (``root`` may then be None), ``lifted`` the
    part-map folder inside the reference, and ``guidance`` the package (a dict or a file) when it is not the
    one authored on that part map (``pipeline.guidance_file``). ``category`` is the records' "category".
    """

    def __init__(self, root: str | Path | None, category: str, cfg: EvalConfig, extractor, *,
                 ref_dir: str | Path | None = None, target_dirs: list | None = None, lifted: str = "lifted",
                 guidance: dict | str | Path | None = None) -> None:
        self.root, self.category, self.cfg, self.ext = (None if root is None else Path(root)), category, cfg, extractor
        unknown = [m for m in cfg.methods if m not in ALL_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; the methods are {', '.join(ALL_METHODS)}")
        if ref_dir is None and self.root is None:
            raise ValueError("give root (the procedural layout) or ref_dir")
        self.ref_dir = Path(ref_dir) if ref_dir is not None else self.root / category / "ref"
        self.reference = self.ref_dir.name  # the records' "reference"
        self.lifted = lifted
        self.pm = PartMap.load(self.ref_dir / lifted)
        if set(cfg.methods) - {"dense", "canonical", "manual"}:
            # every other method compares the part descriptors with live ones: say so now, in one line, instead
            # of failing in the first matrix product after the frame was segmented (dense pools its own spots)
            check_features(self.pm.descriptors.shape[1], extractor, f"reference {self.reference} "
                           f"({(self.ref_dir / lifted).as_posix()})", self.pm.feature)
        self.g_ref = load_gaussians_ply(self.ref_dir / "splat.ply")
        if guidance is None:
            guidance = guidance_file(self.ref_dir, lifted)
        self.guidance = guidance if isinstance(guidance, dict) else load_json(guidance)
        stamp = self.guidance.get("partmap")
        if stamp is not None and stamp != partmap_stamp(self.pm):
            # part ids of two maps overlap, so nothing would fail: the anchors would just sit on other parts
            raise ValueError(f"the guidance package {self.guidance.get('id')!r} was authored on another part map "
                             f"than {self.ref_dir / lifted}: author it again on this one, or remap it")
        self.anchors = self.guidance["anchors"]
        self.ref = reference_regions(self.pm, self.g_ref.means)
        self.ref_canonical = bool(instance_frame(self.ref_dir)["canonical"])
        self.manual = ManualReanchor(seed=cfg.seed)
        self.mask_fn, self.mask_info = make_mask_source(cfg.masks, device=cfg.device, seed=cfg.seed)
        if target_dirs is None:
            if self.root is None:
                raise ValueError("give target_dirs when there is no root to look for targets in")
            target_dirs = sorted(p for p in (self.root / category).glob("t*") if (p / cfg.split).exists())
        self.targets = [Path(t) for t in target_dirs]
        for t in self.targets:
            if (t / "object.json").exists():
                check_task(self.guidance, load_json(t / "object.json"), t)
        # the matchers that run: those asked for, and the one "hybrid" builds on
        self.matcher_names = [m for m in cfg.methods if m in MATCHERS]
        if "hybrid" in cfg.methods and "full" not in self.matcher_names:
            self.matcher_names.append("full")
        self.fitted: dict = {}
        # placements made outside the pipeline, scored by ``run`` like any other: {method name: {(target name,
        # frame name): {step counted from 1: the file's placement}}}. A frame that is a key is covered by the
        # method: its steps without a placement are "missing"; a frame that is none gives the method no record.
        self.external: dict = {}
        # targets whose records are labelled "calib": what calibrate() fits on unless told otherwise
        self.calib_targets = self.targets[:1] if cfg.calibrate else []
        self._loaded: dict[Path, Target] = {}
        self._ref_frame: RefFrame | None = None
        self._single: SingleFrameNN | None = None
        self._box: BoxOffsets | None = None
        self._spots: SpotDescriptors | None = None

    # ------------------------------------------------------------------------- reference side
    @property
    def ref_frame(self) -> RefFrame:
        """The single reference frame an author would annotate: the first one in which the most anchors are
        visible (``baselines.choose_reference_frame``). Only the single-frame baselines need it, so it is
        built on first use; it is found in one pass, so that a capture with hundreds of views is never held
        in memory. Depth comes from the files when the split has them and is rendered from the splat when it
        has none (real captures)."""
        if self._ref_frame is None:
            X = np.array([a["position"] for a in self.anchors], float).reshape(-1, 3)
            best, best_n = None, -1
            for cam, img, depth in reference_frames(self.ref_dir, "train", device=self.cfg.device):
                n = int(spot_visibility(cam, depth, X)[2].sum())
                if n > best_n:
                    best, best_n = (cam, img, depth), n
            if best is None:
                raise FileNotFoundError(f"{self.ref_dir / 'train'} lists no frames: the single-frame baselines "
                                        f"need a reference view")
            cam, img, depth = best
            self._ref_frame = RefFrame(cam, self.ext.dense(img), depth, np.isfinite(depth))
        return self._ref_frame

    @property
    def single(self) -> SingleFrameNN:
        if self._single is None:
            self._single = SingleFrameNN(self.ref_frame, self.anchors)
        return self._single

    @property
    def box(self) -> BoxOffsets:
        if self._box is None:
            self._box = BoxOffsets(self.ref_frame, self.anchors)
        return self._box

    @property
    def spots(self) -> SpotDescriptors:
        """The pooled descriptor of every anchor's spot, for the dense methods: pooled over the reference's
        training views on first use and cached under the guidance id (``dense.cached_spot_descriptors``)."""
        if self._spots is None:
            key = str(self.guidance.get("id") or "guidance")
            path = None
            if self.cfg.spot_cache:
                path = (Path(self.cfg.spot_cache) / self.category / self.reference
                        / spot_cache_path(self.ref_dir, key, self.ext).name)
            self._spots = cached_spot_descriptors(self.ref_dir, self.anchors, self.ext, key=key,
                                                  device=self.cfg.device, path=path)
        return self._spots

    # ------------------------------------------------------------------------- target side
    def target(self, tdir: str | Path) -> Target:
        """Ground truth of a target, loaded once: labels, right spots, and whether the pair is canonical."""
        tdir = Path(tdir)
        if tdir not in self._loaded:
            truth, meta, _ = target_truth(tdir)
            check_task(self.guidance, meta, tdir)
            if meta.get("anchors_gt") is None:
                raise ValueError(f"{tdir / 'object.json'} has no anchors_gt: the right spots of the task steps "
                                 f"are not marked on this instance")
            canonical = self.cfg.canonical
            if canonical is None:
                # the reference against its own frames is one frame by construction, normalised or not
                canonical = tdir.resolve() == self.ref_dir.resolve() or (
                    self.ref_canonical and bool(instance_frame(tdir, meta)["canonical"]))
            rest = (meta.get("annotation") or {}).get("rest")
            skipped = self.skipped_steps(meta["anchors_gt"])
            if skipped:
                log.warning("%s -> %s: %d of %d steps have no usable right spot on the target and are not evaluated "
                            "(%s)", self.reference, tdir.name, len(skipped), len(self.anchors),
                            "; ".join(f"step {s['step']}: {s['reason']}" for s in skipped))
            self._loaded[tdir] = Target(tdir, tdir.name, truth, meta, bool(canonical), self._hidden(tdir, truth),
                                        partial=getattr(truth, "unlabelled", None) is not None,
                                        rest=truth.index(rest) if rest else None, skipped_steps=skipped)
        return self._loaded[tdir]

    def skipped_steps(self, agt: list[dict]) -> list[dict]:
        """The anchors that ``anchor_truths`` gives no truth for on a target with these ``anchors_gt``, each as
        {"step": its step counted from 1, "anchor": its id, "reason"}. The reason is the entry's own "why"
        when the annotation wrote one (a spot whose second-view check failed, a click that hit no surface).
        Steps count from 1 like the records, the guidance and the task's step list that a person reads the
        message against; anchors_gt alone counts them from 0."""
        by_step = {int(g.get("step", i)): g for i, g in enumerate(agt)}
        out = []
        for an in self.anchors:
            step = int(an["content"]["step"])
            g = by_step.get(step - 1)
            if g is None:
                why = "anchors_gt has no entry for the step"
            elif g.get("part_id") is None:
                why = g.get("why") or f"the machine has no part {g.get('part')!r}"
            elif g.get("position") is None:
                why = g.get("why") or "the right spot is not marked"
            else:
                continue
            out.append({"step": step, "anchor": an["id"], "reason": str(why)})
        return out

    def step_coverage(self, tdir: str | Path) -> dict:
        """{"steps": anchors of the guidance, "evaluated": those with a usable right spot on the target,
        "skipped": [{"step", "anchor", "reason"}]}: how much of the task a target's numbers speak for."""
        skipped = self.target(tdir).skipped_steps
        return {"steps": len(self.anchors), "evaluated": len(self.anchors) - len(skipped), "skipped": list(skipped)}

    def _hidden(self, tdir: Path, truth: TargetTruth) -> dict[str, set]:
        """<split>/hidden.json of a target as {frame name: part names}. A key may be the frame's name or its
        image file name. A key that names no frame of the split, or a part the target does not have, is an
        error: silently ignored, the part would be judged visible in the frame it was removed from."""
        f = tdir / self.cfg.split / "hidden.json"
        if not f.exists():
            return {}
        names = {fr["name"] for fr in split_frames(tdir, self.cfg.split)}
        out: dict[str, set] = {}
        for key, parts in load_json(f).items():
            name = str(key) if str(key) in names else Path(str(key)).stem
            if name not in names:
                raise ValueError(f"{f}: {key!r} is no frame of {self.cfg.split}/ (frames are named like "
                                 f"{sorted(names)[0] if names else '<none>'!r})")
            unknown = [p for p in parts if truth.index(p) is None]
            if unknown:
                raise ValueError(f"{f}: frame {key!r} hides {', '.join(map(repr, unknown))}, which "
                                 f"{tdir / 'object.json'} does not list as a part")
            out.setdefault(name, set()).update(parts)
        return out

    def frames(self, tdir: Path):
        """(frame, image, ground-truth labels, depth) of every evaluated frame of a target. A frame without
        labels or without depth is an error: nothing can be judged, or judged visible, in it."""
        tdir, split = Path(tdir), self.cfg.split
        if not (tdir / split / "cameras.json").exists():
            raise FileNotFoundError(f"{tdir} has no {split}/cameras.json: there are no {split!r} frames to "
                                    f"evaluate on")
        frs = split_frames(tdir, split)
        if self.cfg.max_frames:
            frs = frs[: self.cfg.max_frames]
        for fr in frs:
            missing = [what for what, f in (("ground-truth labels (gt/)", fr["gt"]), ("depth (depth/)", fr["depth"]))
                       if f is None]
            if missing:
                raise FileNotFoundError(f"frame {fr['name']} of {tdir / split} has no {' and no '.join(missing)}; "
                                        f"every evaluated frame needs gt/<frame>.png and depth/<frame>.png")
        for fr in frs:
            yield fr, load_image(fr["rgb"]), load_label_png(fr["gt"]), load_depth_png(fr["depth"])

    def live(self, fr, img, depth):
        dense = self.ext.dense(img)
        labels = self.mask_fn(fr, img)
        cam = fr["camera"]
        live2 = live_regions(labels, dense, cam, depth)
        live3 = None
        if self.cfg.use_depth and depth is not None:
            # a frame without any segment is a 3D frame all the same: the canonical model of last resort needs to know
            live3 = as_3d_frame(live_regions(labels, dense, cam, depth, use_3d=True))
        return dense, labels, live2, live3

    def truth_map(self, live_rs, rtruth: dict[int, int], truth: TargetTruth, hidden=()) -> dict[int, int]:
        """{reference index: correct live index, or -1 if the part is not visible in this frame}. A part named
        in ``hidden`` (removed or covered in this frame) is not visible, whatever the labels show."""
        out = {}
        for r, part in enumerate(self.pm.parts):
            t = truth.index(part.name) if part.name else None
            if t is None:
                continue
            if part.name in hidden:
                out[r] = -1
                continue
            hits = [j for j, rid in enumerate(live_rs.ids) if rtruth.get(int(rid), -1) == t]
            if len(hits) > 1:  # several segments of the same part: the largest one
                hits = sorted(hits, key=lambda j: -live_rs.sizes[j])
            out[r] = hits[0] if hits else -1
        return out

    def anchor_truths(self, agt: list[dict], cam, depth) -> list[AnchorTruth | None]:
        """Ground truth of every anchor in a frame. An anchor and its right spot are paired by step number
        (the anchor's ``content.step`` counts from 1, an ``anchors_gt`` entry's ``step`` from 0), not by their
        places in the two lists: a hand-annotated machine can list its spots in any order and leave steps out.
        None for a step that has no entry, whose part this target does not have, or whose spot is not marked."""
        by_step = {int(g.get("step", i)): g for i, g in enumerate(agt)}
        out = []
        for an in self.anchors:
            g = by_step.get(int(an["content"]["step"]) - 1)
            if g is None or g.get("part_id") is None or g.get("position") is None:
                out.append(None)
                continue
            X = np.asarray(g["position"], float)
            uv, z = cam.project(X[None])
            uv = uv[0]
            visible = False
            if cam.in_image(uv[None], z)[0] and depth is not None:
                d = depth[int(uv[1]), int(uv[0])]
                visible = bool(np.isfinite(d) and abs(d - z[0]) < 0.03 + 0.02 * z[0])
            out.append(AnchorTruth(int(g["part_id"]), X, uv, visible))
        return out

    def _truths(self, tg: Target, fr: dict, cam, depth) -> list[AnchorTruth | None]:
        """``anchor_truths`` for a frame of a target, with the spots of hidden parts marked not visible."""
        truths = self.anchor_truths(tg.meta["anchors_gt"], cam, depth)
        hidden = tg.hidden.get(fr["name"])
        if hidden:
            truths = [at and (replace(at, visible=False) if tg.truth.names[at.target] in hidden else at) for at in truths]
        return truths

    # ------------------------------------------------------------------------- configurations
    def matcher_config(self, name: str, fitted: bool = True, canonical: bool = True) -> MatchConfig:
        """Configuration of a matcher method, with the calibrated values when there are any. For a pair
        that does not share a canonical frame (``canonical=False``) the canonical-frame assumption is off,
        whatever the method: "full" is then the upright RANSAC alone."""
        mcfg = replace(MATCHERS[name](), fallback_confidence=self.cfg.fallback_confidence)
        if not canonical:
            mcfg = replace(mcfg, canonical_frames=False)
        f = self.fitted.get(name) if fitted else None
        if f:
            given = {k: f[k] for k in ("temperature", "null_frac", "fallback_hit_rate") if f.get(k) is not None}
            mcfg = replace(mcfg, **given)
        return mcfg

    def dense_config(self, name: str, fitted: bool = True) -> DenseConfig:
        """Configuration of a dense method ("dense" or "hybrid"): ``EvalConfig.dense`` with the fitted ceiling
        of the confidence when there is one."""
        f = self.fitted.get(name) if fitted else None
        if f and f.get("max_confidence") is not None:
            return replace(self.cfg.dense, max_confidence=float(f["max_confidence"]))
        return self.cfg.dense

    def _dense_inputs(self, depth):
        """(depth, region of interest) for the dense methods: where the frame has depth, a placement may land.
        Without depth (``use_depth`` off) they search the whole image and place pixels only."""
        if not self.cfg.use_depth or depth is None:
            return None, None
        return depth, np.isfinite(depth) & (depth > 0)

    def _resolve(self, targets, default: list) -> list[Path]:
        return list(default) if targets is None else [Path(t) for t in targets]

    # ------------------------------------------------------------------------- calibration
    def collect_calibration(self, targets: list | None = None) -> list[FrameSample]:
        """One ``FrameSample`` per frame of the given targets (default: the first target): everything a
        calibration needs from the frame, computed with the uncalibrated configurations.

        For every matcher that runs: its match result with the truth map (what fits temperature and null
        score), and for every anchor the placement it gets when its part has no segment, already judged.
        Which anchors end up without a segment depends on the fitted temperature and null score, but where
        such an anchor is then placed does not: the geometry fallback is the model's prediction, and the
        dense placement that replaces it in "hybrid" depends on that prediction alone. So the hit rates can
        be counted for any fitted values without the frame.
        """
        cfg = self.cfg
        out = []
        for tdir in self._resolve(targets, self.targets[:1]):
            tg = self.target(tdir)
            for fr, img, gt, depth in self.frames(tdir):
                cam = fr["camera"]
                dense, labels, live2, live3 = self.live(fr, img, depth)
                rs = live3 if live3 is not None else live2
                tmap = self.truth_map(rs, region_truth(labels, gt, rs.ids, partial=tg.partial), tg.truth,
                                      tg.hidden.get(fr["name"], ()))
                diag, _ = frame_extent(gt)
                truths = self._truths(tg, fr, cam, depth)
                keep = [k for k, at in enumerate(truths) if at is not None]
                judge = lambda pls: [self._outcome(pls[k], truths[k], gt, depth, cam, tg.truth, diag)  # noqa: E731
                                     for k in keep]
                sample = FrameSample(self.category, self.reference, tg.name, fr["name"], tg.canonical, {},
                                     [{"anchor": self.anchors[k]["id"], "step": int(self.anchors[k]["content"]["step"]),
                                       "ref": self.ref.index(self.anchors[k]["part_id"]), "visible": truths[k].visible}
                                      for k in keep], {})
                d_depth, roi = self._dense_inputs(depth)
                for name in self.matcher_names:
                    res = match(self.ref, rs, self.matcher_config(name, fitted=False, canonical=tg.canonical))
                    sample.matches[name] = (res, tmap)
                    # every part taken as unmatched: each anchor's fallback placement
                    fallback = place_anchors(self.anchors, self.ref, rs,
                                             replace(res, assigned=np.full(len(self.ref), -1)), cam, depth)
                    sample.outcomes[name] = judge(fallback)
                    if name == "full" and "hybrid" in cfg.methods:
                        sample.outcomes["hybrid"] = judge(place_hybrid(
                            self.anchors, fallback, self.spots, dense, cam, d_depth, roi=roi,
                            cfg=self.dense_config("hybrid", fitted=False)))
                if "dense" in cfg.methods:
                    sample.outcomes["dense"] = judge(place_dense(self.anchors, self.spots, dense, cam, d_depth, roi=roi,
                                                                 cfg=self.dense_config("dense", fitted=False)))
                out.append(sample)
        return out

    def apply_calibration(self, fitted: dict | None) -> dict:
        """Use these values from now on (``run`` and ``matcher_config`` / ``dense_config``): {method: values},
        as ``fit_calibration`` returns them. A matcher takes "temperature", "null_frac" and
        "fallback_hit_rate", a dense method "max_confidence"; a missing method, a missing key or None keeps
        the code default. Returns the dict in use."""
        self.fitted = dict(fitted or {})
        return self.fitted

    def calibrate(self, targets: list | None = None) -> dict:
        """Fit the confidences on the given targets (default: the first target) and use them.

        Per matcher: temperature and null score (``matching.calibrate``), then the fallback hit rate -- the
        share of geometry-fallback placements of visible anchors that are classified correct, smoothed
        towards the matcher's default rate (``smoothed_hit_rate``). Per dense method: the ceiling of its
        confidence, fitted the same way on its dense placements. Without a single placement to count, a rate
        is its default. The targets fitted on are the ones whose records ``run`` labels "calib"."""
        self.fitted = {}
        targets = self._resolve(targets, self.targets[:1])
        if not self.cfg.calibrate or not targets:
            return {}
        self.calib_targets = targets
        return self.apply_calibration(fit_calibration(self.collect_calibration(targets), label=self.category))

    # ------------------------------------------------------------------------- records
    def run(self, targets: list | None = None, label: str | None = None) -> list[dict]:
        """Records of every method for every anchor in every frame of the given targets (default: all).

        ``label`` is the records' "split". None keeps the convention of ``evaluate``: "calib" for the targets
        the calibration was fitted on (the first target unless ``calibrate`` was given others), "test" for
        the rest.

        Two things are drawn from generators that run on from call to call: the corruption of "gt-noisy" masks
        and the hand placement of the "manual" baseline. Their records therefore depend on what was computed
        before -- ``run(targets=[t2])`` does not give the t2 records of ``run()``, and with "gt-noisy" the
        "calib" records are another noise draw than the one ``calibrate`` fitted on. "sam" and "gt" masks are
        the same on every call. Kept as it is: seeding per frame would change every procedural record and the
        study profiles built from them; ``evaluation.pairs`` keeps one draw per frame instead."""
        cfg = self.cfg
        look = needs_live(cfg.methods)
        records = []
        for tdir in self._resolve(targets, self.targets):
            tg = self.target(tdir)
            truth = tg.truth
            split = label or ("calib" if tdir in self.calib_targets else "test")
            for fr, img, gt, depth in self.frames(tdir):
                cam = fr["camera"]
                if look:
                    dense, labels, live2, live3 = self.live(fr, img, depth)
                    rs = live3 if live3 is not None else live2
                    rtruth = region_truth(labels, gt, live2.ids, partial=tg.partial)
                else:  # nothing that runs looks at the frame: no features and no masks are made for it
                    dense = labels = rs = None
                    rtruth = {}
                diag, bbox_size = frame_extent(gt)
                d_depth, roi = self._dense_inputs(depth)
                matched = {}
                for name in self.matcher_names:
                    res = match(self.ref, rs, self.matcher_config(name, canonical=tg.canonical))
                    # support against chance_support is what the chance test decided on: kept so that
                    # MatchConfig.chance_margin can be re-fitted from the records
                    matched[name] = (place_anchors(self.anchors, self.ref, rs, res, cam, depth),
                                     {"n_inliers": int(res.n_inliers), "support": float(res.support),
                                      "chance_support": res.chance_support})
                placements, fits = {}, {}
                for name in cfg.methods:
                    if name in MATCHERS:
                        placements[name], fits[name] = (matched[name][0], rs), matched[name][1]
                    elif name == "hybrid":
                        # the full matcher's placements, computed once; its fit describes these records too
                        pls = place_hybrid(self.anchors, matched["full"][0], self.spots, dense, cam, d_depth, roi=roi,
                                           cfg=self.dense_config("hybrid"))
                        placements[name], fits[name] = (pls, rs), matched["full"][1]
                    elif name == "dense":
                        placements[name] = (place_dense(self.anchors, self.spots, dense, cam, d_depth, roi=roi,
                                                        cfg=self.dense_config("dense")), None)
                    elif name == "canonical":
                        if tg.canonical:  # copying a position between two frames that are not the same frame is no baseline
                            placements[name] = (canonical_placements(self.anchors, cam), None)
                    elif name == "single_frame":
                        roi_fg = category_foreground(labels, live2.ids, (self.ref.descriptors @ live2.descriptors.T) if len(live2) else np.zeros((0, 0)))
                        placements[name] = (self.single.place(self.anchors, dense, roi_fg if roi_fg.any() else None), None)
                    elif name == "box_offsets":
                        A = self.ref.descriptors @ live2.descriptors.T if len(live2) else np.zeros((0, 0))
                        placements[name] = (self.box.place(self.anchors, category_foreground(labels, live2.ids, A)), None)
                for name, table in self.external.items():
                    given = table.get((tg.name, fr["name"]))
                    if given is not None:  # the file covers this frame; a frame it does not cover gives no record
                        placements[name] = ([external_placement(an, given.get(int(an["content"]["step"])))
                                             for an in self.anchors], None)
                hidden = tg.hidden.get(fr["name"], ())
                for k, (an, at) in enumerate(zip(self.anchors, self._truths(tg, fr, cam, depth))):
                    if at is None:
                        continue
                    for name in (*cfg.methods, *self.external):
                        if name == "manual":
                            pl = self.manual.place(an["id"], an["part_id"], at.uv if at.visible else None,
                                                   at.position if at.visible else None)
                            prs = None
                        elif name in placements:
                            pls, prs = placements[name]
                            pl = pls[k]
                        else:
                            continue
                        rec = self._record(name, an, pl, prs, labels, gt, depth, cam, truth, at, diag, bbox_size, rtruth,
                                           rest=tg.rest)
                        rec.update(fits.get(name) or {"n_inliers": None, "support": None, "chance_support": None})
                        rec.update({"category": self.category, "reference": self.reference, "target": tg.name,
                                    "frame": fr["name"], "split": split, "canonical": tg.canonical,
                                    "gt_hidden": truth.names[at.target] in hidden})
                        records.append(rec)
        return records

    def _lift(self, uv, xyz, depth, cam):
        """The 3D point of a placement that has only a pixel, read from the frame's depth."""
        if xyz is None and uv is not None and depth is not None and self.cfg.use_depth:
            u, v = int(np.clip(uv[0], 0, cam.width - 1)), int(np.clip(uv[1], 0, cam.height - 1))
            d = depth[v, u]
            if np.isfinite(d):
                xyz = cam.unproject(np.asarray(uv, float)[None], np.array([d]))[0].tolist()
        return xyz

    def _classify(self, pl: Placement, at: AnchorTruth, gt, depth, cam, truth, diag: float):
        """Classify one placement with the error taxonomy: 3D when a position is known (lifting a pixel with
        depth if need be), else in the image. Returns (uv, xyz, classification, distance in metres).
        In the image a pixel without a label cannot be told from the background, so on a partly labelled
        target the 2D judgement (``use_depth`` off) takes a placement on an unlabelled part for the nearest
        labelled one within ``lookup_px``; only the 3D judgement knows the unlabelled surface.
        Shared by the calibration (hit rates) and ``run`` (records), so both judge "correct" alike."""
        tol = self.cfg.tolerances
        uv, xyz = pl.uv, self._lift(pl.uv, pl.xyz, depth, cam)
        placed = uv is not None or xyz is not None
        dist_m = float("nan")
        if xyz is not None and self.cfg.use_depth:
            landed = landed_3d(truth, xyz, tol.lookup_m)
            dist_m = float(np.linalg.norm(np.asarray(xyz) - at.position))
            if landed == UNLABELLED:
                # on the machine, on a part nobody labelled: by the labelling rule (the parts of the steps and
                # everything they can be confused with are labelled) neither the step's part nor a look-alike
                c = Classification(ErrorClass.GROSS, None, dist_m)
            else:
                c = classify(at.target, landed, dist_m, tol.limit(truth.names[at.target], tol.correct_m), truth,
                             tol.near_mult, placed)
        elif uv is not None:
            landed = landed_part_2d(gt, uv, tol.lookup_px)
            dn = float(np.linalg.norm(np.asarray(uv) - at.uv)) / max(diag, 1.0)
            c = classify(at.target, landed, dn, tol.limit(truth.names[at.target], tol.correct_frac), truth,
                         tol.near_mult, placed)
        else:
            c = classify(at.target, None, float("nan"), 1.0, truth, placed=False)
        return uv, xyz, c, dist_m

    def _landed(self, cand: dict, gt, depth, cam, truth) -> int | None:
        """The part a candidate spot lies on, looked up as ``_classify`` does for a placement."""
        tol = self.cfg.tolerances
        xyz = self._lift(cand.get("uv"), cand.get("xyz"), depth, cam)
        if xyz is not None and self.cfg.use_depth:
            return landed_3d(truth, xyz, tol.lookup_m)
        if cand.get("uv") is not None:
            return landed_part_2d(gt, cand["uv"], tol.lookup_px)
        return None

    def _outcome(self, pl: Placement, at: AnchorTruth, gt, depth, cam, truth, diag: float) -> dict:
        """A placement as a calibration needs it (``FrameSample.outcomes``)."""
        _, _, c, dist_m = self._classify(pl, at, gt, depth, cam, truth, diag)
        return {"source": pl.source, "confidence": float(pl.confidence), "correct": c.error_class.value == "correct",
                "error_class": c.error_class.value, "distance_m": dist_m,
                "part_hit": spot_flags(dist_m, c.landed_part, at.target)["part_hit"],
                **{k: getattr(pl, k, None) for k in ("similarity", "peak_share", "raw_confidence")}}

    def _record(self, name, an, pl, rs, labels, gt, depth, cam, truth, at: AnchorTruth, diag, bbox_size, rtruth,
                rest: int | None = None) -> dict:
        uv, xyz, c, dist_m = self._classify(pl, at, gt, depth, cam, truth, diag)
        target, uv_gt = at.target, at.uv
        dist_px = float(np.linalg.norm(np.asarray(uv) - uv_gt)) if uv is not None else float("nan")
        iou, rank = float("nan"), None
        if rs is not None and pl.region_id is not None:
            iou = mask_iou(labels == pl.region_id, gt == target + 1)
        r = 0
        for cnd in pl.candidates:
            if cnd["region_id"] is not None:  # a live segment: the part most of it lies on
                on_target = rtruth.get(int(cnd["region_id"]), -1) == target
            elif cnd.get("uv") is not None or cnd.get("xyz") is not None:  # a dense candidate: the part at the spot
                on_target = self._landed(cnd, gt, depth, cam, truth) == target
            else:  # "not visible"
                continue
            r += 1
            if on_target:
                rank = r
                break
        return {"method": name, "anchor": an["id"], "step": an["content"]["step"], "target_part": truth.names[target],
                "gt_visible": at.visible, "placed": uv is not None or xyz is not None, "source": pl.source,
                # None: a placement read from a file that gave no confidence (``external_placement``)
                "confidence": None if pl.confidence is None else float(pl.confidence),
                "p_not_visible": pl.p_not_visible, "model_source": pl.model_source,
                "uv": uv, "xyz": xyz, "landed_part": None if c.landed_part is None else truth.names[c.landed_part],
                "error_class": c.error_class.value, "semantic_kind": c.semantic_kind,
                "geometric_kind": c.geometric_kind, "distance_m": dist_m,
                # on the rest part of an annotated machine (everything nobody clicked: its "neighbor" errors say
                # little), or on a surface without any label (classified gross, with no landed part)
                "landed_rest": rest is not None and c.landed_part == rest,
                # ``classify`` never calls a placement gross without a part it landed on: only ``_classify`` does
                "landed_unlabelled": c.error_class is ErrorClass.GROSS and c.landed_part is None,
                "distance_px": dist_px, "distance_norm": dist_px / max(diag, 1.0) if np.isfinite(dist_px) else float("nan"),
                "pck05": pck(uv, uv_gt, bbox_size, 0.05), "pck10": pck(uv, uv_gt, bbox_size, 0.10),
                "placement_iou": iou, "true_rank": rank,
                **spot_flags(dist_m, c.landed_part, target),
                # what a dense placement's confidence was made from; None for every other placement
                **{k: getattr(pl, k, None) for k in ("similarity", "peak_share", "raw_confidence")}}


def fit_calibration(samples: list[FrameSample], fixed: dict | None = None, label: str = "") -> dict:
    """Fit the confidence parameters on calibration samples, pooled from any targets and references.

    Returns {method: values} for ``CategoryEval.apply_calibration``:

    * a matcher: "temperature", "null_frac", "nll" (``matching.calibrate`` on all its match results),
      "n_frames", "n_parts" and "n_parts_visible" (the reference-part rows behind that fit, and those whose
      part is visible), then "fallback_hit_rate" = ``smoothed_hit_rate`` of "n_fallback_correct" among
      "n_fallback" towards "fallback_prior": the geometry fallbacks of visible anchors under the fitted
      temperature and null score. A matcher without a single row to fit on is left out.
    * "dense" and "hybrid": "max_confidence" = ``smoothed_hit_rate`` of "n_correct" among "n" towards
      "prior" (the ``DenseConfig`` default): the dense placements of visible anchors. In "hybrid" these are
      the anchors the full matcher leaves without a segment, under its fitted values: another population
      than all anchors, which is why the two are fitted apart.

    ``fixed`` holds a matcher's temperature and null score instead of fitting them: {matcher: {"temperature",
    "null_frac"}}, for example the result of a fit on a larger pool. The hit rates of a subset (one kind of
    reference/target pair) are then counted under the pooled values that will be used with them.
    """
    fitted: dict = {}
    assigned: dict[str, list] = {}  # matcher -> per sample, the assignment under the values in use
    names = list(dict.fromkeys(n for s in samples for n in s.matches))
    for name in names:
        results = [s.matches[name] for s in samples if name in s.matches]
        given = (fixed or {}).get(name) or {}
        if given.get("temperature") is not None and given.get("null_frac") is not None:
            t, nf, nll = float(given["temperature"]), float(given["null_frac"]), given.get("nll")
        else:
            t, nf, nll = calibrate(results)
            if t is None:
                continue
        n = hits = 0
        assigned[name] = []
        for s in samples:
            if name not in s.matches:
                assigned[name].append(None)
                continue
            a = rescore(s.matches[name][0], t, nf).assigned
            assigned[name].append(a)
            for an, o in zip(s.anchors, s.outcomes[name]):
                if an["visible"] and a[an["ref"]] < 0 and o["source"] == "geometry":
                    n += 1
                    hits += bool(o["correct"])
        prior = MATCHERS[name]().fallback_hit_rate
        rate = smoothed_hit_rate(hits, n, prior)
        rows = [c for _, tmap in results for c in tmap.values()]
        fitted[name] = {"temperature": t, "null_frac": nf, "nll": nll, "n_frames": len(results),
                        "fallback_hit_rate": rate, "fallback_prior": prior, "n_fallback": n,
                        "n_fallback_correct": int(hits), "n_parts": len(rows),
                        "n_parts_visible": int(sum(c >= 0 for c in rows))}
        log.info("%s%s calibrated: T=%.3f null=%.2f (%d frames), fallback hit rate %.3f (%d of %d, prior %.2f)",
                 f"{label}/" if label else "", name, t, nf, len(results), rate, hits, n, prior)
    prior = DenseConfig().max_confidence
    for name in DENSE_METHODS:
        used = [(i, s) for i, s in enumerate(samples) if name in s.outcomes]
        if not used:
            continue
        n = hits = 0
        for i, s in used:
            a = None
            if name == "hybrid":  # dense takes over where the full matcher assigns no segment
                a = assigned["full"][i] if "full" in assigned else s.matches["full"][0].assigned
            for an, o in zip(s.anchors, s.outcomes[name]):
                if an["visible"] and o["source"] == "dense" and (a is None or a[an["ref"]] < 0):
                    n += 1
                    hits += bool(o["correct"])
        rate = smoothed_hit_rate(hits, n, prior)
        fitted[name] = {"max_confidence": rate, "n": n, "n_correct": int(hits), "prior": prior, "n_frames": len(used)}
        log.info("%s%s calibrated: confidence ceiling %.3f (%d of %d dense placements correct, prior %.2f)",
                 f"{label}/" if label else "", name, rate, hits, n, prior)
    return fitted


def frame_extent(gt: np.ndarray) -> tuple[float, float]:
    """(diagonal, larger side) of the object's box in the image, in pixels; (1, 1) for an empty frame."""
    ys, xs = np.nonzero(gt > 0)
    if not len(xs):
        return 1.0, 1.0
    w, h = xs.max() - xs.min(), ys.max() - ys.min()
    return float(np.hypot(w, h)), float(max(w, h))


def source_breakdown(rs: list[dict]) -> dict:
    """Per placement source: count, share of the records, share correct and mean confidence (over the records
    that carry one; nan when none does, as the placements of a file that gave no confidence)."""
    out = {}
    for src, n in sorted(Counter(r.get("source") or "none" for r in rs).items()):
        sel = [r for r in rs if (r.get("source") or "none") == src]
        conf = [r["confidence"] for r in sel if r.get("confidence") is not None]
        out[src] = {"n": n, "share": n / len(rs), "correct": float(np.mean([r["error_class"] == "correct" for r in sel])),
                    "mean_confidence": float(np.mean(conf)) if conf else float("nan")}
    return out


def _flag(r: dict, key: str) -> float:
    """A record's hit measure as 0 / 1. Records written before the measures existed get them from what they
    do carry: the distance for within_x, the two part names for part_hit (nan when they have neither)."""
    if r.get(key) is not None:
        return float(bool(r[key]))
    if key in WITHIN_M:
        d = r.get("distance_m")
        return float(d is not None and bool(np.isfinite(d)) and d <= WITHIN_M[key])
    if key == "part_hit" and "landed_part" in r and r.get("target_part") is not None:
        return float(r["landed_part"] == r["target_part"])
    return float("nan")


def _share(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _has_distance(r: dict) -> bool:
    d = r.get("distance_m")
    return d is not None and bool(np.isfinite(d))


def summarize_methods(records: list[dict], n_boot: int = 2000, seed: int = 0,
                      cluster_keys: tuple = CLUSTER_KEYS) -> dict:
    """{method: {category | "all": summary}} over the ground-truth-visible records.

    "ci" holds a 95% interval [lo, hi] for the shares correct, part_hit and within_2cm / 3cm / 5cm: a cluster
    bootstrap over frames (``metrics.bootstrap_ci``), because the placements of one frame share its
    segmentation and its alignment and are not independent. ``cluster_keys`` names the record fields that
    make a cluster: (category, reference, target, frame) by default. Records that pool several references
    over the same target frames need ("target", "frame"): one frame judged under four references is one
    frame, and counting it four times halves the interval. The interval is [nan, nan] with ``n_boot`` 0 or
    fewer than two clusters.

    within_2cm / 3cm / 5cm are nan (and so are their intervals) when something was placed but no record has
    a 3D distance: an evaluation without depth cannot measure them, and 0.00 would read as "never near".

    "landed_rest" and "semantic_rest" are the shares of placements on the rest part of a hand-annotated target
    (everything nobody clicked) and of the semantic errors among them, "landed_unlabelled" the share on a
    surface without any label: on such targets "semantic" is over-counted and "gross" under-counted by about
    the first, since the rest part is a neighbour of every part. All three are 0 on procedural targets.

    A record without a confidence (None: a placement read from a file that gave none) is left out of the
    confidence measures ("ece", "auroc_correct", "ece_correct" and their "_placed" forms), which are nan when
    no record of the method carries one; "n_confidence" is how many do. Methods the evaluation does not know
    (those of placement files) come after its own, by name."""
    out = {}
    methods = sorted({r["method"] for r in records},
                     key=lambda m: (list(ALL_METHODS).index(m) if m in ALL_METHODS else len(ALL_METHODS), m))
    cats = sorted({r["category"] for r in records})
    for m in methods:
        out[m] = {}
        for c in cats + ["all"]:
            rs = [r for r in records if r["method"] == m and r["gt_visible"] and (c == "all" or r["category"] == c)]
            if not rs:
                continue
            ec = [r["error_class"] for r in rs]
            on_part = np.array([e in ("correct", "geometric") for e in ec], float)
            correct = np.array([e == "correct" for e in ec], float)
            by_source = source_breakdown(rs)
            conf = np.array([r["confidence"] for r in rs], float)  # nan where a record carries none
            known = np.isfinite(conf)
            placed = np.array([e != "missing" for e in ec])
            ious = np.array([r["placement_iou"] for r in rs], float)
            hits = {"correct": correct, **{k: np.array([_flag(r, k) for r in rs], float) for k in CI_METRICS[1:]}}
            if placed.any() and not any(_has_distance(r) for r in rs):
                for k in WITHIN_M:
                    hits[k] = np.full(len(rs), np.nan)
            clusters = [tuple(r.get(k) for k in cluster_keys) for r in rs]
            out[m][c] = {
                "n": len(rs),
                **{k: float(np.mean([e == k for e in ec])) for k in ("correct", "geometric", "semantic", "gross", "missing")},
                "on_part": float(on_part.mean()),
                "median_distance_m": float(np.nanmedian([r["distance_m"] for r in rs])) if any(np.isfinite(r["distance_m"]) for r in rs) else float("nan"),
                "pck05": float(np.mean([r["pck05"] for r in rs])), "pck10": float(np.mean([r["pck10"] for r in rs])),
                "placement_iou": float(np.nanmean(ious)) if np.isfinite(ious).any() else float("nan"),
                "ece": ece(conf[known], on_part[known]),
                "iou_vs_correct_part": point_biserial(on_part, ious),
                # the confidence is shown as "this placement is right", so it is also graded against "correct"
                "auroc_correct": auroc(conf, correct),
                "ece_correct": ece(conf[known], correct[known]),
                # ... and on what was placed only. An anchor that was not placed has confidence 0 and is never
                # correct, so over all records a method that places almost nothing gets the best grades.
                "n_placed": int(placed.sum()),
                "n_confidence": int(known.sum()),
                "auroc_correct_placed": auroc(conf[placed], correct[placed]),
                "ece_correct_placed": ece(conf[placed & known], correct[placed & known]),
                "fallback_share": by_source.get("geometry", {}).get("share", 0.0),
                "by_source": by_source,
                # landed on the part of the step, and within 2 / 3 / 5 cm of the right spot in 3D
                **{k: _share(hits[k]) for k in CI_METRICS[1:]},
                # on the rest part of a hand-annotated target, the semantic errors among those (a "neighbor" of
                # everything), and on a surface without a label: 0 on fully labelled (procedural) targets
                "landed_rest": float(np.mean([bool(r.get("landed_rest")) for r in rs])),
                "semantic_rest": float(np.mean([bool(r.get("landed_rest")) and e == "semantic" for r, e in zip(rs, ec)])),
                "landed_unlabelled": float(np.mean([bool(r.get("landed_unlabelled")) for r in rs])),
                "n_frames": len(set(clusters)),
                "ci": {k: list(bootstrap_ci(hits[k], clusters, n_boot, seed=seed)) for k in CI_METRICS},
            }
    return out


def _with_interval(value: float, interval) -> str:
    """"0.42 [0.31, 0.53]"; the share alone when there is no interval, "-" when the share is not a number."""
    if value is None or not np.isfinite(value):
        return "-"  # nothing to measure it on (the distances of an evaluation without depth)
    if interval is None or not np.all(np.isfinite(np.asarray(interval, float))):
        return f"{value:.2f}"
    return f"{value:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]"


def distance_markdown(summary: dict) -> str:
    """One row per method and category: the share of placements on the part of the step and within 2, 3 and
    5 cm of the right spot, each with its 95% interval (cluster bootstrap over frames)."""
    lines = ["| method | category | n | part hit | within 2 cm | within 3 cm | within 5 cm |", "|---|---|---|---|---|---|---|"]
    nan = float("nan")
    for m, cats in summary.items():
        for c, s in cats.items():
            cells = [_with_interval(s.get(k, nan), (s.get("ci") or {}).get(k)) for k in CI_METRICS[1:]]
            lines.append(f"| {m} | {c} | {s['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def summary_markdown(summary: dict) -> str:
    """Two tables, one row per method and category each.

    The first: "ECE" grades the confidence against "on the right part", as it always did. "AUROC" and "ECE
    correct" grade it against "correct", which is what the confidence of a fallback means, over the placed
    anchors only (see ``summarize_methods``). The second, "Distance to the right spot": ``distance_markdown``."""
    lines = ["| method | category | n | correct | geometric | semantic | gross | missing | PCK@0.1 | placement IoU | ECE "
             "| AUROC (placed) | ECE correct (placed) | fallback share |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    nan = float("nan")
    for m, cats in summary.items():
        for c, s in cats.items():
            lines.append(f"| {m} | {c} | {s['n']} | {s['correct']:.2f} | {s['geometric']:.2f} | {s['semantic']:.2f} | "
                         f"{s['gross']:.2f} | {s['missing']:.2f} | {s['pck10']:.2f} | {s['placement_iou']:.2f} | {s['ece']:.2f} | "
                         f"{s.get('auroc_correct_placed', nan):.2f} | {s.get('ece_correct_placed', nan):.2f} | "
                         f"{s.get('fallback_share', nan):.2f} |")
    return "\n".join(lines) + "\n\n## Distance to the right spot\n\n" + distance_markdown(summary)


def write_evaluation(out_dir: str | Path, records: list[dict], cfg: EvalConfig, calibration: dict | None = None,
                     source: str = "", config: dict | None = None, targets: dict | None = None) -> dict:
    """Write records.jsonl, summary.json, summary.md and one profile per method into ``out_dir``; returns the
    summary. Summary table and profiles are over the records whose "split" is "test", or over all records
    when none is. ``config`` adds entries to the summary's "config". ``targets`` is {category: {target:
    ``CategoryEval.step_coverage``}}: it goes into the summary as "targets", and summary.md names every target
    on which some step has no usable right spot (those steps have no record)."""
    out = ensure_dir(out_dir)
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, cls=NumpyJSONEncoder) + "\n")
    test = [r for r in records if r["split"] == "test"] or records
    summary = {"config": {"masks": cfg.masks, "features": cfg.features, "use_depth": cfg.use_depth,
                          "methods": list(cfg.methods), "fallback_confidence": cfg.fallback_confidence,
                          "split": cfg.split, "canonical": cfg.canonical, "n_boot": cfg.n_boot, **(config or {})},
               "calibration": calibration or {}, "test": summarize_methods(test, cfg.n_boot, cfg.seed),
               "all": summarize_methods(records, cfg.n_boot, cfg.seed), "targets": targets or {}}
    dump_json(summary, out / "summary.json")
    skipped = [f"- {cat}/{name}: {len(c['skipped'])} of {c['steps']} steps have no usable right spot and are not "
               f"evaluated (" + "; ".join(f"step {s['step']}: {s['reason']}" for s in c["skipped"]) + ")"
               for cat, per in (targets or {}).items() for name, c in per.items() if c["skipped"]]
    (out / "summary.md").write_text("# System evaluation (held-out targets)\n\n" + summary_markdown(summary["test"])
                                    + ("\n## Steps without a right spot\n\n" + "\n".join(skipped) + "\n" if skipped else ""),
                                    encoding="utf-8")
    for m in cfg.methods:
        dump_json(build_profile(test, m, source=source), out / f"profile_{m}.json")
    return summary


def evaluate(root: str | Path, categories: list[str], out_dir: str | Path, cfg: EvalConfig | None = None,
             lifted: str = "lifted") -> dict:
    """The procedural layout: per category the reference ``<root>/<category>/ref`` against its targets ``t*``,
    calibrated on the first target. ``lifted`` is the part-map folder of every reference."""
    cfg = cfg or EvalConfig()
    ext = build_extractor(cfg.features, cfg.device)
    records, fitted, coverage = [], {}, {}
    t0 = time.time()
    for cat in categories:
        ce = CategoryEval(Path(root), cat, cfg, ext, lifted=lifted)
        fitted[cat] = ce.calibrate()
        recs = ce.run()
        records.extend(recs)
        coverage[cat] = {Path(t).name: ce.step_coverage(t) for t in ce.targets}
        log.info("%s: %d records (%.0fs elapsed)", cat, len(recs), time.time() - t0)
    return write_evaluation(out_dir, records, cfg, fitted, source=str(Path(root).as_posix()), config={"lifted": lifted},
                            targets=coverage)
