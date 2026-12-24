"""Evaluation over every ordered pair of machines, with a calibration that never sees the target machine
(docs/real-capture-improvements.md, items 7 and 8).

``evaluation.run`` evaluates one reference against its targets. Here every instance folder that can be a
reference (a lifted part map, the guidance package authored on it, training views) meets every instance
that can be a target (ground-truth part labels, the right spots of the task steps, evaluation frames with
labels and depth) whose task is the same -- itself included: a machine against its own held-out frames is
the same-machine control.

Kinds of pair: "same_machine" (reference and target are one instance), "same_model" (two instances whose
``model`` in object.json is equal and not empty: two units of one product), "different_model" (the rest).
On another model no alignment can be enough (cause 4 of the plan), so every confidence is fitted per kind.

Calibration, ``PairConfig.calibration``:

* "leave-machine-out" (default). For a target machine T the calibration set is every pair in which T plays
  neither role. Per matcher the temperature and the "not visible" score are fitted on that whole set, then
  the fallback hit rate and the ceiling of the dense confidence per kind of pair and pooled. A pair is
  evaluated with the value of its kind, else the pooled one, else the code default. With two machines the
  set of a target is the other machine against itself and nothing else; that is used, and flagged.
* "within-target": fitted on every second evaluation frame of the pair itself and tested on the others,
  and the other way round. Optimistic for a new machine, and labelled so.
* "none": the code defaults.

About 100 labelled placements are needed per fitted quantity (``min_n``); a quantity fitted on fewer is
listed as insufficient wherever it is reported. The rate of one kind of pair is pulled towards the pooled
rate of the same fit (``kind_prior`` pseudo-placements), so a kind with a handful of placements stays near
the pooled value instead of jumping on one hit or miss.

The calibration file (calibration.json, format "cw-transfer-calibration") is fitted on ALL pairs, whatever
the mode: it is what a server should use for a machine it has not seen, and the leave-machine-out folds
measure how well such values carry over. It also holds the show threshold: the smallest confidence at which
the placements of one method reach a target precision. A threshold only means something for the
confidences it was chosen on, so it is chosen on records made with the file's own values (every pair once
more, the show method alone), which is in sample and written to records_show.jsonl; what the protocol's
records give at that threshold is written beside it as the held-out estimate.

Intervals are cluster bootstraps over target frames, cluster = (target, frame): a frame judged under several
references is one frame. They describe the sampling of frames only: with two or three machines the machine
is the real unit, and no interval here speaks for a machine that was not captured.

The oracle-alignment residual of a pair says how different the two layouts are: the right spots of the
steps both machines have (and the centroids of equally named parts) are aligned with the ground truth
itself, and what remains is what no alignment could remove.

Placements made outside the pipeline (``PairConfig.placements``: files of pin positions set by a person or by
an AI model that was shown the photo, ``evaluation.external``) are scored with the placements of the methods,
under the method name of their file. Such a method is evaluated on a pair only in the frames its file covers,
so its n says how much of the photos it speaks for. Nothing is fitted for it or from it: its confidences are
the file's, and no show threshold is chosen on its records. With no method of the evaluation's own
(``methods`` empty) only the files are scored, without a feature extractor, masks or a GPU.

Error profiles. Studies 1 and 2 draw the size, the confidence and the candidate rank of every injected error
from an error profile (``errors.profile``). One is built per method and kind of pair, by the builder
``run.write_evaluation`` uses, from that method's records of that kind: a profile of all pairs together would
mix the same-machine control with the other machine. The confidences in a profile are those of the run's
calibration protocol, and under leave-machine-out with two machines those of a different-model pair are
fitted on the other machine against itself: the report says which kinds borrowed theirs.

Outputs of ``evaluate_pairs`` (in ``out_dir``): records.jsonl, records_show.jsonl, summary.json, summary.md,
calibration.json and profiles/<kind of pair>/<method>.json.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..errors.profile import build_profile
from ..errors.taxonomy import ERROR_CLASSES, Tolerances
from ..perception.features import build_extractor
from ..pipeline import guidance_file, instance_frame, load_instance_gaussians, split_frames
from ..transfer.geometry import fit, fit_upright, identity_model
from ..transfer.matching import FeatureMismatch
from ..util import NumpyJSONEncoder, dump_json, ensure_dir, load_json, log
from .external import ExternalMethod, bind, read_placements
from .metrics import bootstrap_ci
from .run import (ALL_METHODS, CI_METRICS, DENSE_METHODS, MATCHERS, CategoryEval, EvalConfig, FrameSample,
                  fit_calibration, needs_live, summarize_methods)

PAIR_KINDS = ("same_machine", "same_model", "different_model")
KINDS = ("pooled",) + PAIR_KINDS  # the keys of every per-kind table
CALIBRATION_FORMAT = "cw-transfer-calibration"
CALIBRATION_MODES = ("leave-machine-out", "within-target", "none")
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(20))  # the confidences a show threshold is chosen from
MIN_N = 100  # labelled placements a fitted quantity needs (the plan, item 7)
MIN_SHOWN = 10  # shown placements a show threshold must rest on to be chosen at all
KIND_PRIOR = 10.0  # pseudo-placements at the pooled rate that a per-kind rate starts from
CLUSTER = ("target", "frame")  # the bootstrap cluster: one target frame, under however many references
SHOW_METHODS = ("hybrid", "full") + tuple(m for m in MATCHERS if m != "full") + ("dense",)  # default show method, in order
ORACLE_MODELS = {"identity": 1, "upright": 2, "similarity": 3}  # model -> least correspondences for a fit
CALIBRATION_TABLES = ("fallback_hit_rate", "dense_max_confidence", "show_threshold")
PROTOCOL_NOTES = {
    "leave-machine-out": "every pair is evaluated with confidences fitted on the pairs in which its target "
                         "machine plays no role",
    "within-target": "the confidences of a pair are fitted on every second frame of that same pair and tested on "
                     "the other frames, and the other way round: optimistic for a new machine, whose frames no "
                     "calibration has seen",
    "none": "no calibration: every confidence comes from the code defaults",
}


@dataclass
class PairConfig:
    methods: tuple = ALL_METHODS  # may be empty when ``placements`` names a file: only the files are scored
    masks: str = "sam"  # live-frame segmentation: sam | gt | gt-noisy
    features: str = "dinov2"
    use_depth: bool = True
    max_frames: int | None = None  # evaluation frames per target (the first ones); None = all
    split: str = "live"  # the evaluation split of every target
    lifted: str = "lifted"  # the part-map folder of every reference (its guidance file is used)
    calibration: str = "leave-machine-out"  # | "within-target" | "none"
    min_n: int = MIN_N  # a quantity fitted on fewer labelled placements is listed as insufficient
    target_precision: float = 0.5  # the precision the show threshold has to reach
    # whose records the show threshold is measured on: a matcher or a dense method that runs (None: hybrid, else
    # full, else another matcher, else dense; no show threshold when only baselines run)
    show_method: str | None = None
    min_shown: int = MIN_SHOWN  # a threshold that shows fewer placements is not chosen: one lucky pin sets nothing
    kind_prior: float = KIND_PRIOR  # pseudo-placements pulling the rate of a kind of pair towards the pooled rate
    n_boot: int = 2000  # bootstrap resamples behind every interval; 0 = none
    canonical: bool | None = None  # as EvalConfig.canonical: None = per pair, from the two instance frames
    spot_cache: str | None = None  # folder for the pooled spot descriptors (None: inside each reference)
    device: str | None = None
    seed: int = 0
    tolerances: Tolerances = field(default_factory=Tolerances)
    # files of pin positions made outside the pipeline ("cw-placements", ``evaluation.external``), each scored
    # as one more method under the name its file gives
    placements: tuple = ()

    def check(self) -> None:
        """ValueError for a setting that cannot give a meaningful run, before anything is loaded."""
        unknown = [m for m in self.methods if m not in ALL_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; the methods are {', '.join(ALL_METHODS)}")
        if not self.methods and not self.placements:
            raise ValueError(f"there is nothing to evaluate: name at least one method ({', '.join(ALL_METHODS)}) or "
                             f"give a placements file")
        if self.calibration not in CALIBRATION_MODES:
            raise ValueError(f"calibration must be one of {', '.join(CALIBRATION_MODES)}, not {self.calibration!r}")
        if self.show_method is not None and (self.show_method not in self.methods or self.show_method not in SHOW_METHODS):
            raise ValueError(f"the show method must be a matcher or a dense method that runs "
                             f"({', '.join(m for m in SHOW_METHODS if m in self.methods) or 'none of them runs'}), "
                             f"not {self.show_method!r}")
        if not 0.0 < self.target_precision <= 1.0:
            raise ValueError(f"the target precision is a share in (0, 1], not {self.target_precision!r}")
        for name, least in (("min_n", 1), ("min_shown", 1), ("n_boot", 0)):
            if int(getattr(self, name)) < least:
                raise ValueError(f"{name} must be at least {least}, not {getattr(self, name)!r}")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError(f"the number of frames per target must be at least 1, not {self.max_frames!r}")
        if self.kind_prior < 0:
            raise ValueError(f"kind_prior must not be negative, not {self.kind_prior!r}")

    def eval_config(self) -> EvalConfig:
        """The configuration of the one-reference evaluation every pair runs through."""
        return EvalConfig(methods=tuple(self.methods), masks=self.masks, features=self.features, use_depth=self.use_depth,
                          max_frames=self.max_frames, tolerances=self.tolerances, device=self.device, seed=self.seed,
                          split=self.split, canonical=self.canonical, spot_cache=self.spot_cache, n_boot=self.n_boot)


# ----------------------------------------------------------------------------- instances and pairs
@dataclass
class Instance:
    """An instance folder and the roles it can play in a pair."""
    dir: Path
    name: str  # the folder name: the records' "reference" and "target"
    category: str
    model: str | None  # product model (object.json); two units of one model share it
    task: str | None  # id of the task its right spots are marked for
    guidance_task: str | None  # the task of its guidance package, when it has one
    canonical: bool  # whether its frame is a canonical object frame (``pipeline.instance_frame``)
    frames: list[str]  # names of its evaluation frames (empty unless it can be a target)
    reference_reason: str | None  # why it cannot be a reference; None when it can
    target_reason: str | None  # why it cannot be a target; None when it can
    meta: dict = field(default_factory=dict, repr=False)  # object.json
    centroids: dict | None = field(default=None, repr=False)  # {part name: centroid of its labelled Gaussians}

    @property
    def reference(self) -> bool:
        return self.reference_reason is None

    @property
    def target(self) -> bool:
        return self.target_reason is None

    def to_dict(self) -> dict:
        return {"name": self.name, "dir": self.dir.as_posix(), "category": self.category, "model": self.model,
                "task": self.task, "canonical": self.canonical, "frames": len(self.frames),
                "roles": {"reference": self.reference, "target": self.target},
                "reasons": {"reference": self.reference_reason, "target": self.target_reason}}


@dataclass
class Pair:
    reference: Instance
    target: Instance
    kind: str  # one of PAIR_KINDS
    canonical: bool  # whether the two frames are taken to be one canonical frame

    @property
    def key(self) -> tuple[str, str]:
        return self.reference.name, self.target.name


def part_centroids(g, gt_part: np.ndarray, table: list[dict]) -> dict[str, np.ndarray]:
    """{part name: centroid} of the labelled Gaussians of every physical part that has any (the opaque ones,
    as the surface samples of ``run.target_truth``; all of them when none is opaque)."""
    op = g.opacities()
    out = {}
    for p in table:
        sel = gt_part == p["id"]
        solid = sel & (op > 0.3)
        pts = g.means[solid if solid.any() else sel]
        if len(pts):
            out[p["name"]] = pts.mean(0)
    return out


def load_instance(instance_dir: str | Path, split: str = "live", lifted: str = "lifted",
                  max_frames: int | None = None) -> Instance:
    """Read an instance folder and decide which roles it can play, with the reason when it cannot.

    A reference needs the part map ``<lifted>/``, the guidance package authored on it and training views.
    A target needs ground-truth part labels, at least one marked right spot (anchors_gt) and evaluation
    frames that all have labels and depth."""
    d = Path(instance_dir)
    meta = load_json(d / "object.json")
    pkg = guidance_file(d, lifted)
    why_ref = None
    if not (d / lifted / "partmap.json").exists():
        why_ref = f"no part map in {lifted}/ (cwar lift)"
    elif not pkg.exists():
        why_ref = f"no guidance package {pkg.name} (cwar author)"
    elif not (d / "train" / "cameras.json").exists():
        why_ref = "no training views (train/cameras.json)"
    guidance_task = load_json(pkg).get("task") if pkg.exists() else None
    g = load_instance_gaussians(d)
    gp = g.extra.get("gt_part")
    centroids = None if gp is None else part_centroids(g, gp.astype(np.int32), meta.get("parts") or [])
    spots = [a for a in meta.get("anchors_gt") or [] if a.get("position") is not None and a.get("part_id") is not None]
    frames: list[str] = []
    why_tgt = None
    if gp is None:
        why_tgt = "no ground-truth part labels (gt_part.npy: the instance is not annotated)"
    elif not spots:
        why_tgt = "no right spot is marked for any step (anchors_gt in object.json)"
    elif not (d / split / "cameras.json").exists():
        why_tgt = f"no evaluation frames ({split}/cameras.json)"
    else:
        frs = split_frames(d, split)
        if max_frames:
            frs = frs[:max_frames]
        missing = next((f"frame {fr['name']} of {split}/ has no {what}" for fr in frs
                        for what, f in (("labels (gt/)", fr["gt"]), ("depth (depth/)", fr["depth"])) if f is None), None)
        if not frs:
            why_tgt = f"{split}/cameras.json lists no frame"
        elif missing:
            why_tgt = missing
        else:
            frames = [fr["name"] for fr in frs]
    return Instance(d, d.name, str(meta.get("category") or "object"), meta.get("model") or None,
                    (meta.get("task") or {}).get("id"), guidance_task, bool(instance_frame(d, meta)["canonical"]),
                    frames, why_ref, why_tgt, meta, centroids)


def discover_instances(root: str | Path | None, names: list | None = None, split: str = "live", lifted: str = "lifted",
                       max_frames: int | None = None) -> list[Instance]:
    """The instances of an evaluation: the folders directly under ``root`` that hold object.json and
    splat.ply, or the folders ``names`` lists (names inside ``root``, or paths). Folder names are the
    machines' names in every output, so they have to differ."""
    if names is None:
        if root is None:
            raise ValueError("give a root folder or a list of instance folders")
        dirs = sorted(d for d in Path(root).iterdir()
                      if d.is_dir() and (d / "object.json").exists() and (d / "splat.ply").exists())
    else:
        dirs = []
        for n in names:
            d = Path(n)
            if root is not None and not d.is_absolute():
                d = Path(root) / d
            if not ((d / "object.json").exists() and (d / "splat.ply").exists()):
                raise FileNotFoundError(f"{d} is not an instance folder: it needs object.json and splat.ply")
            dirs.append(d)
    out = [load_instance(d, split, lifted, max_frames) for d in dirs]
    seen = [i.name for i in out]
    twice = sorted({n for n in seen if seen.count(n) > 1})
    if twice:
        raise ValueError(f"two instance folders are called {', '.join(twice)}: the folder name is the machine's name "
                         f"in the records, so every instance needs its own")
    return out


def ignored_folders(root: str | Path) -> list[dict]:
    """The folders directly under ``root`` that look like a capture but are no instance, with the reason:
    [{"name", "reason"}]. A capture that was prepared and never annotated has no object.json, and would
    otherwise be missing from the report without a word."""
    out = []
    for d in sorted(x for x in Path(root).iterdir() if x.is_dir()):
        has = {f: (d / f).exists() for f in ("object.json", "splat.ply", "prep.json", "train", "live", "heldout")}
        if (has["object.json"] and has["splat.ply"]) or not any(has.values()):
            continue
        out.append({"name": d.name, "reason": "no object.json: the capture is not annotated" if not has["object.json"]
                    else "no splat.ply"})
    return out


def pair_kind(reference: Instance, target: Instance) -> str:
    """"same_machine" for one instance, "same_model" for two instances whose model is equal and not empty,
    "different_model" for everything else (also when a model is not known)."""
    if reference.dir.resolve() == target.dir.resolve():
        return "same_machine"
    if reference.model and target.model and reference.model == target.model:
        return "same_model"
    return "different_model"


def list_pairs(instances: list[Instance], canonical: bool | None = None) -> tuple[list[Pair], list[dict]]:
    """Every ordered pair (reference, target) whose tasks are equal, a machine with itself included, and the
    pairs left out with the reason: [{"reference", "target", "reason"}]. As in ``run.check_task`` a side that
    names no task is taken on trust. A pair shares a canonical frame when both instance frames are canonical,
    and always when it is one machine against itself: its own frames are in its own frame, normalised or not
    (``CategoryEval.target`` decides the same way). ``canonical`` overrides the decision for every pair."""
    pairs, skipped = [], []
    for r in instances:
        if not r.reference:
            continue
        for t in instances:
            if not t.target:
                continue
            want, have = r.guidance_task or r.task, t.task
            if want and have and want != have:
                skipped.append({"reference": r.name, "target": t.name,
                                "reason": f"different tasks: the guidance of {r.name} is for {want!r}, {t.name} is "
                                          f"annotated for {have!r}"})
                continue
            same = r.dir.resolve() == t.dir.resolve()
            both = bool(same or (r.canonical and t.canonical)) if canonical is None else bool(canonical)
            pairs.append(Pair(r, t, pair_kind(r, t), both))
    return pairs, skipped


# ----------------------------------------------------------------------------- calibration per kind of pair
@contextmanager
def _quiet():
    """Silence the per-fit log lines of ``run.fit_calibration``: a fold fits four times per method."""
    level = log.level
    log.setLevel(max(level, logging.WARNING))
    try:
        yield
    finally:
        log.setLevel(level)


def lookup(table: dict | None, kind: str) -> tuple:
    """The value of a per-kind table for a pair of ``kind``, and where it came from: (value, kind) if the
    kind's value is present and not null, else (value, "pooled") if the pooled one is, else (None, "default"):
    the code default stays. This is the rule a reader of the calibration file follows."""
    table = table or {}
    for k in (kind, "pooled"):
        if table.get(k) is not None:
            return table[k], k
    return None, "default"


def fit_pairs(samples: dict[tuple, list[FrameSample]], kinds: dict[tuple, str], pairs: list | None = None,
              min_n: int = MIN_N, methods: list | None = None, kind_prior: float = KIND_PRIOR) -> dict:
    """Fit the confidences on the calibration samples of some pairs.

    ``samples``: {(reference, target): [FrameSample]} (``CategoryEval.collect_calibration``), ``kinds``:
    {(reference, target): pair kind}, ``pairs``: the pairs to fit on (default: all of ``samples``).
    ``methods`` names the matchers and dense methods that must get an entry, also when nothing could be
    fitted for them (default: those the samples hold).

    Per matcher the temperature and the "not visible" score come from all the samples together
    (``matching.calibrate``); the fallback hit rate is then counted under those values for the pooled samples
    and for each kind of pair. Per dense method the ceiling of its confidence is counted the same way. A rate
    without a single placement behind it is None, so that ``lookup`` falls back to the pooled value and, when
    that is None too, to the code default.

    The pooled rate is smoothed towards the code default (``run.smoothed_hit_rate``). The rate of a kind is
    (hits + kind_prior * pooled rate) / (n + kind_prior): it starts at the pooled rate of this same fit and
    leaves it as placements of the kind come in. Smoothed towards the code default instead, a kind with one
    placement would override the pooled value with a number that says nothing about the kind.

    Returns {"pairs": [[reference, target], ...], "machines": [...], "n_frames", "min_n",
             "methods": {matcher: {"temperature", "null_frac", "nll", "prior",
                                   "fallback_hit_rate": {kind: rate | None},
                                   "counts": {"fallback", "fallback_correct", "match", "not_visible": {kind: int}}},
                         dense method: {"prior", "max_confidence": {kind: rate | None},
                                        "counts": {"dense", "dense_correct": {kind: int}}}},
             "kind_prior",
             "insufficient": ["<method>.temperature", "<method>.null_frac", "<method>.fallback_hit_rate.<kind>",
                              "<method>.max_confidence.<kind>", ...]}.
    Counts: "match" = reference parts visible in a frame (the rows the temperature is fitted on),
    "not_visible" = the rows whose part is not visible (the "not visible" score separates the two, so it
    needs ``min_n`` of each), "fallback" / "dense" = the placements of visible anchors behind a rate.
    """
    pairs = [tuple(p) for p in (samples if pairs is None else pairs) if tuple(p) in samples]
    pool = [s for p in pairs for s in samples[p]]
    with _quiet():
        fits = {"pooled": fit_calibration(pool)}
        for k in PAIR_KINDS:
            fits[k] = fit_calibration([s for p in pairs if kinds[p] == k for s in samples[p]], fixed=fits["pooled"])
    if methods is None:
        methods = list(dict.fromkeys([n for s in pool for n in s.matches]
                                     + [n for s in pool for n in s.outcomes if n in DENSE_METHODS]))

    def per_kind(name: str, key: str, default=0) -> dict:
        return {k: (fits[k].get(name) or {}).get(key, default) for k in KINDS}

    def rates(name: str, key: str, n: dict, hits: dict) -> dict:
        pooled_rate = (fits["pooled"].get(name) or {}).get(key) if n["pooled"] > 0 else None
        out = {"pooled": pooled_rate}
        for k in PAIR_KINDS:
            if n[k] <= 0:
                out[k] = None
            elif pooled_rate is None:  # cannot happen: a kind's placements are in the pool
                out[k] = (fits[k].get(name) or {}).get(key)
            else:
                out[k] = float((hits[k] + kind_prior * pooled_rate) / (n[k] + kind_prior))
        return out

    out_methods, insufficient = {}, []
    for name in methods:
        pooled = fits["pooled"].get(name) or {}
        if name in DENSE_METHODS:
            n, hits = per_kind(name, "n"), per_kind(name, "n_correct")
            out_methods[name] = {"prior": pooled.get("prior"), "max_confidence": rates(name, "max_confidence", n, hits),
                                 "counts": {"dense": n, "dense_correct": hits}}
            insufficient += [f"{name}.max_confidence.{k}" for k in KINDS if n[k] < min_n]
            continue
        n, hits = per_kind(name, "n_fallback"), per_kind(name, "n_fallback_correct")
        seen, rows = per_kind(name, "n_parts_visible"), per_kind(name, "n_parts")
        hidden = {k: rows[k] - seen[k] for k in KINDS}
        out_methods[name] = {"temperature": pooled.get("temperature"), "null_frac": pooled.get("null_frac"),
                             "nll": pooled.get("nll"), "prior": pooled.get("fallback_prior"),
                             "fallback_hit_rate": rates(name, "fallback_hit_rate", n, hits),
                             "counts": {"fallback": n, "fallback_correct": hits,
                                        "match": seen, "not_visible": hidden}}
        if seen["pooled"] < min_n:
            insufficient.append(f"{name}.temperature")
        if min(seen["pooled"], hidden["pooled"]) < min_n:
            insufficient.append(f"{name}.null_frac")
        insufficient += [f"{name}.fallback_hit_rate.{k}" for k in KINDS if n[k] < min_n]
    return {"pairs": [list(p) for p in pairs], "machines": sorted({m for p in pairs for m in p}), "n_frames": len(pool),
            "min_n": int(min_n), "kind_prior": float(kind_prior), "methods": out_methods, "insufficient": insufficient}


def calibration_values(calib: dict, kind: str) -> dict:
    """What a pair of ``kind`` is evaluated with: {method: values} for ``CategoryEval.apply_calibration``.

    A matcher gets "temperature", "null_frac" and "fallback_hit_rate", a dense method "max_confidence"; the
    per-kind ones by the rule of ``lookup``; None keeps the code default. Each entry also says where its
    values came from ("source": {quantity: kind | "pooled" | "default"}) and which of them rest on fewer
    than ``min_n`` placements ("insufficient": the names of ``fit_pairs``; for a per-kind quantity the
    pair's own kind, and the pooled one when that is what was used)."""
    flagged = set(calib.get("insufficient") or [])
    out = {}
    for name, m in (calib.get("methods") or {}).items():
        q = "max_confidence" if "max_confidence" in m else "fallback_hit_rate"
        value, src = lookup(m[q], kind)
        entry = {q: value, "source": {q: src}}
        concerned = [f"{name}.{q}.{kind}"] + ([f"{name}.{q}.pooled"] if src == "pooled" else [])
        if q == "fallback_hit_rate":
            for k in ("temperature", "null_frac"):
                entry[k] = m.get(k)
                entry["source"][k] = "default" if m.get(k) is None else "pooled"
                concerned.append(f"{name}.{k}")
        entry["insufficient"] = [c for c in concerned if c in flagged]
        out[name] = entry
    return out


# ----------------------------------------------------------------------------- the show threshold
def threshold_table(confidence, correct, clusters=None, target_precision: float = 0.5, thresholds=THRESHOLDS,
                    n_boot: int = 2000, seed: int = 0, visible=None, min_shown: int = 1) -> dict:
    """Coverage and precision of "show a placement when its confidence is at least the threshold".

    ``confidence`` and ``correct`` describe every placement that could be shown; ``visible`` says for which of
    them the right spot is visible in the frame (default: all). A viewer cannot know that, so the precision
    is over everything shown, the pins for spots that are not visible included; the coverage is the share of
    the placements on visible spots that are shown. Per threshold: "n_shown", "n_shown_visible", "coverage",
    "precision" (None when nothing is shown), each with a cluster-bootstrap interval
    (``metrics.bootstrap_ci``; the interval of the precision resamples the clusters that show anything).

    "chosen" is the smallest threshold whose precision reaches ``target_precision`` while it shows at least
    ``min_shown`` placements: coverage only falls as the threshold rises, so that is the threshold that shows
    the most at the wanted precision. None when no threshold does. Returns {"n", "n_visible", "n_correct",
    "rows": [...], "chosen": {"threshold", "precision", "precision_ci", "coverage", "n_shown"} | None,
    "best_precision": the highest precision of a threshold that shows ``min_shown`` (None if none does)}.
    """
    conf = np.asarray(confidence, float).ravel()
    hit = np.asarray(correct, bool).ravel()
    vis = np.ones(len(conf), bool) if visible is None else np.asarray(visible, bool).ravel()
    clusters = None if clusters is None else list(clusters)
    n, n_vis = len(conf), int(vis.sum())
    vis_clusters = None if clusters is None else [c for c, v in zip(clusters, vis) if v]
    rows, chosen, best = [], None, None
    for t in thresholds:
        shown = conf >= t
        k, kv = int(shown.sum()), int((shown & vis).sum())
        coverage = kv / n_vis if n_vis else float("nan")
        precision = float(hit[shown].mean()) if k else None
        sub = None if clusters is None else [c for c, s in zip(clusters, shown) if s]
        row = {"threshold": float(t), "n_shown": k, "n_shown_visible": kv, "coverage": coverage,
               "coverage_ci": list(bootstrap_ci(shown[vis], vis_clusters, n_boot, seed=seed)),
               "precision": precision, "precision_ci": list(bootstrap_ci(hit[shown], sub, n_boot, seed=seed))}
        rows.append(row)
        if precision is None or k < min_shown:
            continue
        best = precision if best is None else max(best, precision)
        if chosen is None and precision >= target_precision:
            chosen = {"threshold": float(t), "precision": precision, "precision_ci": row["precision_ci"],
                      "coverage": coverage, "n_shown": k}
    return {"n": n, "n_visible": n_vis, "n_correct": int(hit.sum()), "rows": rows, "chosen": chosen, "best_precision": best}


def show_threshold(records: list[dict], method: str | None, target_precision: float = 0.5, min_n: int = MIN_N,
                   n_boot: int = 2000, seed: int = 0, thresholds=THRESHOLDS, min_shown: int = 1) -> dict:
    """The show threshold of one method, pooled and per kind of pair (the records' "pair_kind").

    Counted over every placed anchor of the method. A pin for a spot that is not visible in the frame is
    shown like any other, so it counts in the precision: by its error class (a pin at the right place behind
    the machine is right), and as wrong when its part was removed or covered in the frame ("gt_hidden").
    Coverage is over the placed anchors whose spot is visible. Cluster = (target, frame).

    Returns {"method", "target_precision", "min_n", "min_shown", "tables": {kind: ``threshold_table`` +
    "insufficient" | None when the kind has no placed record}}. "insufficient": the chosen threshold shows
    fewer than ``min_n`` placements -- they are what its precision rests on -- or, when none is chosen, the
    kind has fewer than ``min_n`` placements to say so.
    """
    sel = [r for r in records if method is not None and r["method"] == method and r["placed"]]
    tables = {}
    for kind in KINDS:
        rs = sel if kind == "pooled" else [r for r in sel if r.get("pair_kind") == kind]
        if not rs:
            tables[kind] = None
            continue
        t = threshold_table([r["confidence"] for r in rs],
                            [r["error_class"] == "correct" and not r.get("gt_hidden") for r in rs],
                            [tuple(r.get(k) for k in CLUSTER) for r in rs], target_precision, thresholds, n_boot, seed,
                            visible=[bool(r["gt_visible"]) for r in rs], min_shown=min_shown)
        t["insufficient"] = (t["chosen"]["n_shown"] if t["chosen"] else t["n"]) < min_n
        tables[kind] = t
    return {"method": method, "target_precision": float(target_precision), "min_n": int(min_n),
            "min_shown": int(min_shown), "tables": tables}


def _at_threshold(table: dict | None, threshold: float) -> dict | None:
    """The row of a ``threshold_table`` at a threshold, as {"precision", "coverage", "n_shown", "n"}."""
    row = next((r for r in (table or {}).get("rows", []) if abs(r["threshold"] - threshold) < 1e-9), None)
    if row is None:
        return None
    return {"precision": row["precision"], "precision_ci": row["precision_ci"], "coverage": row["coverage"],
            "n_shown": row["n_shown"], "n": table["n"]}


# ----------------------------------------------------------------------------- the oracle-alignment residual
def _residual_stats(res: dict) -> dict:
    v = np.array(list(res.values()), float)
    return {"n": len(v), "median": float(np.median(v)), "mean": float(v.mean()), "max": float(v.max()),
            "per": {k: float(x) for k, x in res.items()}}


def _oracle_fit(kind: str, src: np.ndarray, dst: np.ndarray):
    if kind == "identity":
        return identity_model()
    if kind == "upright":
        return fit_upright(src, dst)
    # points on one line leave the turn about that line free: any point off the line is then predicted anywhere
    sv = np.linalg.svd(src - src.mean(0), compute_uv=False)
    if len(sv) < 2 or sv[1] <= 1e-3 * max(float(sv[0]), 1e-12):
        return None
    return fit("similarity3d", src, dst)


def alignment_residuals(src, dst, labels: list | None = None, canonical: bool = True) -> dict:
    """What is left between corresponding points of two machines after the best alignment of each kind.

    ``src`` (n, 3) are points of the reference in its frame, ``dst`` the corresponding points of the target
    in its own, ``labels`` their names (step numbers, part names). Three models, fitted by least squares on
    the correspondences themselves, which is why this is an oracle:

    * "identity": the two frames as they are, nothing fitted (only when both are canonical);
    * "upright": the best turn about the vertical plus a shift at scale 1 (``geometry.fit_upright``);
    * "similarity": the best rotation, scale and shift (``geometry.fit``).

    Each gives {"in_sample": stats | None, "leave_one_out": stats | None, "reason": why something is None},
    stats = {"n", "median", "mean", "max", "per": {label: residual in metres}}. In sample the model is fitted
    on all correspondences and judged on them: with six or seven points and four to seven parameters that
    flatters the model. Leave-one-out fits without a correspondence and predicts it: what an alignment could
    do for a step it has not seen, and the number to quote. For a least-squares fit it is never smaller than
    the in-sample residual of the same point. The identity has no parameters, so its two are the same. A fit
    whose points leave it undetermined (the upright model on one vertical line, the similarity on any one
    line) gives no number: the points it was left out for are named in "reason".
    """
    src = np.asarray(src, float).reshape(-1, 3)
    dst = np.asarray(dst, float).reshape(-1, 3)
    if len(src) != len(dst):
        raise ValueError(f"{len(src)} reference points against {len(dst)} target points: they must correspond")
    n = len(src)
    labels = [str(x) for x in (labels if labels is not None else range(n))]
    out: dict = {"n": n, "labels": labels}
    for kind, need in ORACLE_MODELS.items():
        entry: dict = {"in_sample": None, "leave_one_out": None, "reason": None}
        out[kind] = entry
        if kind == "identity" and not canonical:
            entry["reason"] = "the two frames are not both canonical, so comparing coordinates as they are means nothing"
            continue
        if n < need:
            entry["reason"] = f"{n} correspondence{'s' if n != 1 else ''}: the {kind} model needs {need}"
            continue
        m = _oracle_fit(kind, src, dst)
        if m is None:
            entry["reason"] = (f"the {kind} fit is undetermined for these points"
                               + (" (they lie on one vertical line)" if kind == "upright" else " (they lie on one line)"))
            continue
        entry["in_sample"] = _residual_stats(dict(zip(labels, np.linalg.norm(m(src) - dst, axis=1))))
        if kind == "identity":
            entry["leave_one_out"] = entry["in_sample"]
            continue
        entry.update(yaw_deg=m.yaw_deg(), tilt_deg=m.tilt_deg(), scale=m.scale(), shift=m.t.tolist())
        if n - 1 < need:
            entry["reason"] = f"leave-one-out needs {need + 1} correspondences, there are {n}"
            continue
        held, failed = {}, []
        for i in range(n):
            keep = np.arange(n) != i
            mi = _oracle_fit(kind, src[keep], dst[keep])
            if mi is None:
                failed.append(labels[i])
            else:
                held[labels[i]] = float(np.linalg.norm(mi(src[i]) - dst[i]))
        if held:
            entry["leave_one_out"] = _residual_stats(held)
        if failed:
            entry["reason"] = f"leave-one-out: the fit without {', '.join(failed)} is undetermined"
    return out


def spot_correspondences(reference_meta: dict, target_meta: dict) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The right spots of the steps both machines have: (steps counted from 0, reference points, target
    points). Paired by step number, never by list position."""
    def marked(meta: dict) -> dict:
        return {int(a.get("step", i)): np.asarray(a["position"], float)
                for i, a in enumerate(meta.get("anchors_gt") or []) if a.get("position") is not None}

    a, b = marked(reference_meta), marked(target_meta)
    steps = sorted(set(a) & set(b))
    return steps, np.array([a[s] for s in steps], float).reshape(-1, 3), np.array([b[s] for s in steps], float).reshape(-1, 3)


def pair_oracle(reference: Instance, target: Instance, canonical: bool = True) -> dict:
    """The oracle-alignment residual of a pair, from two sets of correspondences: {"spots": the right spots of
    the steps both machines have, "parts": the centroids of their equally named physical parts}, each an
    ``alignment_residuals`` result with "by" ("step" | "part"). "parts" has only a "reason" when one of the
    two has no ground-truth part labels. The spots are labelled by their step counted from 1, as the records,
    the guidance and the skipped steps name them."""
    steps, src, dst = spot_correspondences(reference.meta, target.meta)
    out = {"spots": {"by": "step", **alignment_residuals(src, dst, [s + 1 for s in steps], canonical)}}
    if reference.centroids is None or target.centroids is None:
        which = reference.name if reference.centroids is None else target.name
        out["parts"] = {"by": "part", "n": 0, "labels": [], "reason": f"{which} has no ground-truth part labels"}
    else:
        names = sorted(set(reference.centroids) & set(target.centroids))
        out["parts"] = {"by": "part", **alignment_residuals([reference.centroids[n] for n in names],
                                                            [target.centroids[n] for n in names], names, canonical)}
    return out


# ----------------------------------------------------------------------------- the calibration file
def calibration_file(calib: dict, show: dict | None = None, created_from: dict | None = None, matcher: str = "full",
                     dense_method: str | None = None, held_out: dict | None = None,
                     held_out_protocol: str | None = None) -> dict:
    """The calibration file a server reads (format "cw-transfer-calibration", version 1), from a ``fit_pairs``
    result and a ``show_threshold`` result.

    The file has one matcher and one dense ceiling. The matcher is "full" (the server's part matcher); its
    values are None when it was not fitted. The ceiling is the one of ``dense_method``: by default "hybrid"
    when it was fitted, else "dense" -- the two are counted on different placements (the anchors the matcher
    left unmatched against all anchors), so "dense_method" names which it is and
    "dense_max_confidence_by_method" keeps both, with their counts in counts.dense_by_method and their flags
    as "dense_max_confidence_by_method.<method>.<kind>" in "insufficient".

    The show threshold of a kind of pair is null only when the kind has no placement at all. When it has
    placements but no threshold reaches the target precision, the entry is {"threshold": 1.0, "coverage": 0.0,
    "n_shown": 0, "precision": the best precision of a threshold that shows ``min_shown`` placements, or null
    when no threshold shows that many (a kind with fewer placements), "unreached": true}: show nothing. A null
    entry there would send a reader to the pooled threshold, which is reached thanks to the easier kinds.
    ``show`` should be measured on records made with the values of ``calib`` itself; ``held_out`` is the
    ``show_threshold`` result of records calibrated without their target machine, and adds to every entry what
    those give at the chosen threshold ("held_out": {"precision", "precision_ci", "coverage", "n_shown", "n"}).
    ``held_out_protocol`` names the calibration mode of those records; the file then says so
    ("held_out_protocol") and whether that mode is optimistic for a new machine ("held_out_optimistic": any
    mode but leave-machine-out), so that a reader of the file alone does not take a within-target precision
    for a held-out one.
    counts.show is what a threshold's precision rests on: the placements shown at it (all placements of the
    kind when it is unreached).

    Further keys beyond the fixed ones: "min_n", "kind_prior", "show_method" (the one method the show threshold
    was measured for: it says nothing about another method's confidences), "target_precision", "min_shown",
    "show_unreached" (the kinds with an unreached entry), "held_out_protocol", "held_out_optimistic" and the
    counts "not_visible" and "dense_by_method".
    """
    methods = calib.get("methods") or {}
    min_n = int(calib.get("min_n", MIN_N))
    m = methods.get(matcher) or {}
    if dense_method is None:
        dense_method = next((d for d in DENSE_METHODS if d in methods), None)
    d = methods.get(dense_method) or {}
    tables = (show or {}).get("tables") or {}
    held = (held_out or {}).get("tables") or {}

    def counts(entry: dict, key: str) -> dict:
        return {k: int(((entry.get("counts") or {}).get(key) or {}).get(k, 0)) for k in KINDS}

    def chosen(k: str):
        t = tables.get(k)
        if t is None:
            return None
        c = t["chosen"]
        if c is None:
            best = t.get("best_precision")
            return {"threshold": 1.0, "precision": None if best is None else float(best), "coverage": 0.0, "n_shown": 0,
                    "n": t["n"], "unreached": True}
        entry = {**c, "n": t["n"]}
        if held.get(k) is not None:
            entry["held_out"] = _at_threshold(held[k], c["threshold"])
        return entry

    shown = {k: chosen(k) for k in KINDS}
    by_method = {name: v for name, v in methods.items() if "max_confidence" in v}
    count = {"fallback": counts(m, "fallback"), "dense": counts(d, "dense"), "match": counts(m, "match"),
             "not_visible": counts(m, "not_visible"),
             "show": {k: 0 if shown[k] is None else int(shown[k]["n"] if shown[k].get("unreached") else shown[k]["n_shown"])
                      for k in KINDS},
             "dense_by_method": {name: counts(v, "dense") for name, v in by_method.items()}}
    insufficient = []
    if count["match"]["pooled"] < min_n:
        insufficient.append("temperature")
    if min(count["match"]["pooled"], count["not_visible"]["pooled"]) < min_n:
        insufficient.append("null_frac")
    for q, key in (("fallback_hit_rate", "fallback"), ("dense_max_confidence", "dense"), ("show_threshold", "show")):
        insufficient += [f"{q}.{k}" for k in KINDS if count[key][k] < min_n]
    for name in by_method:
        insufficient += [f"dense_max_confidence_by_method.{name}.{k}" for k in KINDS
                         if count["dense_by_method"][name][k] < min_n]
    return {"format": CALIBRATION_FORMAT, "version": 1, "matcher": matcher,
            "temperature": m.get("temperature"), "null_frac": m.get("null_frac"),
            "fallback_hit_rate": {k: (m.get("fallback_hit_rate") or {}).get(k) for k in KINDS},
            "dense_max_confidence": {k: (d.get("max_confidence") or {}).get(k) for k in KINDS},
            "show_threshold": shown,
            "counts": count, "insufficient": insufficient, "created_from": dict(created_from or {}),
            "min_n": min_n, "kind_prior": calib.get("kind_prior"), "dense_method": dense_method,
            "show_method": (show or {}).get("method"), "target_precision": (show or {}).get("target_precision"),
            "min_shown": (show or {}).get("min_shown"),
            "held_out_protocol": held_out_protocol,
            "held_out_optimistic": None if held_out_protocol is None else held_out_protocol != "leave-machine-out",
            "show_unreached": [k for k in KINDS if shown[k] is not None and shown[k].get("unreached")],
            "dense_max_confidence_by_method": {name: dict(v["max_confidence"]) for name, v in by_method.items()}}


def _check_number(v, name: str, lo: float, hi: float, lo_open: bool = False) -> None:
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v):
        raise ValueError(f"{name} must be a number or null, not {v!r}")
    if not (lo < v if lo_open else lo <= v) or v > hi:
        raise ValueError(f"{name} = {v} is outside {'(' if lo_open else '['}{lo}, {hi}]")


def _check_kinds(table, name: str) -> dict:
    if not isinstance(table, dict):
        raise ValueError(f"{name} must be an object keyed by pair kind ({', '.join(KINDS)})")
    unknown = [k for k in table if k not in KINDS]
    if unknown:
        raise ValueError(f"{name} has the unknown pair kind {unknown[0]!r}; the kinds are {', '.join(KINDS)}")
    return table


def validate_calibration(d) -> dict:
    """Check a calibration file against its format and return it; ValueError says what is wrong.

    Required: "format" ("cw-transfer-calibration"), "version" (1), "matcher" (text), "temperature" (null or in
    (0, 100]), "null_frac" (null or in [0, 100]), the per-kind tables "fallback_hit_rate" and
    "dense_max_confidence" (null or in [0, 1]; kinds may be missing) and "show_threshold" (null or an object
    with "threshold", "precision" and "coverage" in [0, 1]; the precision of an "unreached" entry may be null),
    "counts" with "fallback", "dense" and "match" (whole numbers per kind), "insufficient" (names: "temperature", "null_frac", "<table>.<kind>" or
    "dense_max_confidence_by_method.<dense method>.<kind>") and "created_from" (an object). Optional and
    checked when present: "dense_max_confidence_by_method" ({dense method: per-kind table}). A number that is
    not finite is refused: JSON has no nan. Other keys are allowed and not looked at.
    """
    if not isinstance(d, dict) or d.get("format") != CALIBRATION_FORMAT:
        raise ValueError(f"not a {CALIBRATION_FORMAT} file (its \"format\" is {d.get('format')!r})"
                         if isinstance(d, dict) else f"not a {CALIBRATION_FORMAT} file: not an object")
    required = ("version", "matcher", "temperature", "null_frac") + CALIBRATION_TABLES + ("counts", "insufficient",
                                                                                         "created_from")
    missing = [k for k in required if k not in d]
    if missing:
        raise ValueError(f"the calibration file has no {', '.join(repr(k) for k in missing)}")
    if d["version"] != 1 or isinstance(d["version"], bool):
        raise ValueError(f"version {d['version']!r} of {CALIBRATION_FORMAT} is not supported (only 1)")
    if not isinstance(d["matcher"], str) or not d["matcher"]:
        raise ValueError(f"matcher must name a matcher, not {d['matcher']!r}")
    _check_number(d["temperature"], "temperature", 0.0, 100.0, lo_open=True)
    _check_number(d["null_frac"], "null_frac", 0.0, 100.0)
    for q in ("fallback_hit_rate", "dense_max_confidence"):
        for k, v in _check_kinds(d[q], q).items():
            _check_number(v, f"{q}.{k}", 0.0, 1.0)
    for k, v in _check_kinds(d["show_threshold"], "show_threshold").items():
        if v is None:
            continue
        if not isinstance(v, dict):
            raise ValueError(f"show_threshold.{k} must be an object or null, not {v!r}")
        for key in ("threshold", "precision", "coverage"):
            if v.get(key) is None and not (key == "precision" and v.get("unreached") is True and "precision" in v):
                raise ValueError(f"show_threshold.{k} has no {key!r}")
            _check_number(v[key], f"show_threshold.{k}.{key}", 0.0, 1.0)
    if not isinstance(d["counts"], dict):
        raise ValueError("counts must be an object")
    for key in ("fallback", "dense", "match"):
        if key not in d["counts"]:
            raise ValueError(f"counts has no {key!r}")
        for k, v in _check_kinds(d["counts"][key], f"counts.{key}").items():
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
                raise ValueError(f"counts.{key}.{k} must be a whole number, not {v!r}")
    by_method = d.get("dense_max_confidence_by_method")
    if by_method is not None:
        if not isinstance(by_method, dict) or any(name not in DENSE_METHODS for name in by_method):
            raise ValueError(f"dense_max_confidence_by_method must be an object keyed by dense method "
                             f"({', '.join(DENSE_METHODS)})")
        for name, table in by_method.items():
            for k, v in _check_kinds(table, f"dense_max_confidence_by_method.{name}").items():
                _check_number(v, f"dense_max_confidence_by_method.{name}.{k}", 0.0, 1.0)
    names = ({"temperature", "null_frac"} | {f"{q}.{k}" for q in CALIBRATION_TABLES for k in KINDS}
             | {f"dense_max_confidence_by_method.{name}.{k}" for name in DENSE_METHODS for k in KINDS})
    if not isinstance(d["insufficient"], list):
        raise ValueError("insufficient must be a list of quantity names")
    for x in d["insufficient"]:
        if x not in names:
            raise ValueError(f"insufficient names the unknown quantity {x!r}; use temperature, null_frac, "
                             f"<{' | '.join(CALIBRATION_TABLES)}>.<{' | '.join(KINDS)}> or "
                             f"dense_max_confidence_by_method.<{' | '.join(DENSE_METHODS)}>.<kind>")
    if not isinstance(d["created_from"], dict):
        raise ValueError("created_from must be an object")
    return d


# ----------------------------------------------------------------------------- the evaluation
class _SubsetEval(CategoryEval):
    """``CategoryEval`` that can be limited to some of a target's frames (``only``: their names; None = all):
    the within-target calibration fits on one half of a pair's frames and tests on the other.

    ``labels`` is a store shared by the evaluations of all references: {image file: segmentation}. "gt-noisy"
    masks are drawn from a generator that runs on from call to call, so without it the records of a frame
    would be made on other segments than the calibration samples of that same frame, and each reference would
    see another corruption of it. Only those masks are kept: "sam" masks are cached on disk by their source and
    "gt" masks are the same on every call."""
    only: frozenset | None = None
    labels: dict | None = None

    def share_labels(self, store: dict) -> None:
        if self.cfg.masks != "gt-noisy" or self.labels is not None:
            return
        self.labels, draw = store, self.mask_fn

        def once(fr, img):
            key = str(fr["rgb"])
            if key not in store:
                store[key] = draw(fr, img)
            return store[key]

        self.mask_fn = once

    def frames(self, tdir):
        for item in super().frames(tdir):
            if self.only is None or item[0]["name"] in self.only:
                yield item


def _strict(o):
    """Plain JSON: numpy values as Python ones, paths as text, and a number that is not finite as null."""
    if isinstance(o, dict):
        return {str(k): _strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_strict(v) for v in o]
    if isinstance(o, np.ndarray):
        return _strict(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return o.as_posix()
    return o


def _summary(records: list[dict], n_boot: int, seed: int) -> dict:
    """{method: summary} of some records: the "all" row of ``run.summarize_methods``, its intervals from a
    bootstrap over target frames (``CLUSTER``): a frame judged under several references is one frame."""
    return {m: rows["all"] for m, rows in summarize_methods(records, n_boot, seed, cluster_keys=CLUSTER).items()
            if "all" in rows}


def _not_visible(records: list[dict]) -> dict:
    """{method: {"n": anchors whose right spot is not visible in the frame, "placed": the share of them that
    got a pin all the same}}: what a viewer sees and no visible-spot metric counts."""
    out: dict = {}
    for r in records:
        if not r["gt_visible"]:
            e = out.setdefault(r["method"], {"n": 0, "placed": 0})
            e["n"] += 1
            e["placed"] += bool(r["placed"])
    return {m: {"n": e["n"], "placed": e["placed"] / e["n"]} for m, e in out.items()}


def _coverage(records: list[dict], names: list[str]) -> dict:
    """{method: {"frames", "records"}} of the placement-file methods ``names`` in some records: the pair frames
    (a frame under one reference) in which the method has a record, and its records. A method from a file is
    evaluated only where its file covers a frame, and this is how much that is."""
    out = {}
    for name in names:
        rs = [r for r in records if r["method"] == name]
        out[name] = {"frames": len({(r["reference"], r["target"], r["frame"]) for r in rs}), "records": len(rs)}
    return out


def profile_row(profile: dict, min_n: int = MIN_N) -> dict:
    """What the report shows of an error profile (``errors.profile.build_profile``), from its pooled block:

    * "n" (anchors with a visible right spot), "n_placed", "missing_rate";
    * "class_freq" and "class_counts": the class mix of the placed anchors;
    * "offset_small_m", "offset_large_m", "n_offsets": the median and the 90th percentile of the on-part
      geometric offsets, which Study 1 injects as its small and its large offset, and how many offsets there are;
    * "confidence_mean", "n_confidence": per error class, the mean confidence and the placements that carry one
      (None and 0 for a class without any: a plan then styles its steps from the literature default);
    * "insufficient": the quantities that rest on fewer than ``min_n`` placements: "class_mix" (the placed
      anchors), "missing_rate" (all of them), "offsets", "confidence.<class>".
    """
    s = profile["pooled"]
    q = s.get("geometric_offset_m") or {}
    conf = s.get("confidence") or {}
    n_conf = {c: int(sum((conf.get(c) or {}).get("hist") or [])) for c in ERROR_CLASSES}
    n_offsets = int((s.get("offset_counts") or {}).get("geometric", 0))
    few = [name for name, n in (("class_mix", s["n_placed"]), ("missing_rate", s["n"]), ("offsets", n_offsets)) if n < min_n]
    few += [f"confidence.{c}" for c in ERROR_CLASSES if n_conf[c] < min_n]
    return {"n": s["n"], "n_placed": s["n_placed"], "missing_rate": s["missing_rate"],
            "class_freq": dict(s["class_freq"]), "class_counts": dict(s["class_counts"]),
            "offset_small_m": q.get("0.5"), "offset_large_m": q.get("0.9"), "n_offsets": n_offsets,
            "confidence_mean": {c: (conf.get(c) or {}).get("mean") for c in ERROR_CLASSES}, "n_confidence": n_conf,
            "insufficient": few}


def pair_profiles(records: list[dict], summary: dict) -> tuple[dict, dict]:
    """One error profile per kind of pair and method, and what the report says about them, from the records of
    a pair evaluation and its summary (its "config", "pairs" and "folds", and "external" when it has placement
    files; the summary.json of a finished run will do, with its records.jsonl).

    A profile is ``errors.profile.build_profile`` on the records of one kind of pair (the builder knows no
    kinds; it keeps the method's records whose right spot is visible), as ``run.write_evaluation`` builds the
    profiles of ``cwar eval``. A method without such a record of a kind gets no profile of that kind, and
    there is none of all pairs together, which would mix the same-machine control with the other machine. Each
    profile also carries "created_from": the kind, its pairs and where its confidences come from, because a
    reader of the file alone must know that.

    Where the confidences come from: the run's calibration protocol, and per kind the kinds of the pairs its
    folds were fitted on ("fitted_on_kinds"). A pair whose folds hold no pair of its own kind runs with values
    of another kind ("borrowed_pairs": under leave-machine-out with two machines every different-model pair,
    fitted on the other machine against itself; "borrowed_from_kinds": the kinds those pairs were fitted on);
    one whose folds hold no pair at all runs with the code defaults ("default_pairs"). The confidences of a
    placement file are the file's: the four lists are about the methods of the evaluation itself, and empty
    when none of them ran.

    Returns ({kind: {method: profile}}, {"min_n", "calibration", "kinds": {kind: {"pairs", "fitted_on_kinds",
    "borrowed_pairs", "borrowed_from_kinds", "default_pairs", "methods": {method: ``profile_row`` + "file",
    "external"}}}}).
    """
    cfg, folds = summary["config"], summary["folds"]
    mode, min_n = cfg["calibration"], int(cfg.get("min_n", MIN_N))
    outside = {e["method"]: e["file"] for e in summary.get("external") or []}
    kind_of = {(p["reference"], p["target"]): p["kind"] for p in summary["pairs"]}
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    profiles: dict = {}
    report: dict = {"min_n": min_n, "calibration": mode, "kinds": {}}
    for kind in PAIR_KINDS:
        sel = [p for p in summary["pairs"] if p["kind"] == kind]
        keys = [[p["reference"], p["target"]] for p in sel]
        recs = [r for r in records if r.get("pair_kind") == kind]
        # per pair, the kinds of the pairs its confidences were fitted on
        fitted = [{kind_of[tuple(k)] for a in p["calibration"] for k in folds[a["fold"]]["pairs"]} for p in sel]
        where = {"fitted_on_kinds": sorted({k for ks in fitted for k in ks}),
                 "borrowed_pairs": [key for key, ks in zip(keys, fitted) if ks and kind not in ks],
                 # the kinds the borrowed pairs themselves were fitted on: another pair of the kind may have had
                 # pairs of its own kind to fit on, so "fitted_on_kinds" can hold the kind itself
                 "borrowed_from_kinds": sorted({k for ks in fitted if ks and kind not in ks for k in ks}),
                 "default_pairs": [key for key, ks in zip(keys, fitted) if not ks]}
        if not cfg["methods"]:  # only placement files were scored: nothing was fitted, borrowed or defaulted
            where = {q: [] for q in where}
        rows = {}
        for name in (*cfg["methods"], *outside):
            if not any(r["method"] == name and r["gt_visible"] for r in recs):
                continue
            profile = build_profile(recs, name, source=f"cwar eval-pairs, {kind} pairs: "
                                    + ", ".join(f"{r} -> {t}" for r, t in keys))
            profile["created_from"] = _strict({
                "command": "cwar eval-pairs", "created": created, "pair_kind": kind, "pairs": keys,
                "split": cfg.get("split"), "max_frames": cfg.get("max_frames"),
                # a placement file's confidences are its own; every other method's are the protocol's
                "placements_file": outside.get(name), "calibration": None if name in outside else mode,
                **({} if name in outside else where)})
            profiles.setdefault(kind, {})[name] = profile
            rows[name] = {**profile_row(profile, min_n), "file": f"profiles/{kind}/{name}.json",
                          "external": name in outside}
        if rows:
            report["kinds"][kind] = {"pairs": keys, **where, "methods": rows}
    return profiles, _strict(report)


class PairEvaluation:
    """Every ordered pair of some instances: calibration samples, folds, records and the report.

    ``PairEvaluation(instances, cfg).evaluate()`` does it all; ``pairs`` and ``skipped`` say what will be
    and what will not be evaluated, ``collect()`` returns the calibration samples of every pair
    ({(reference, target): [FrameSample]}, also kept as ``samples``) and ``kinds`` their pair kinds, for
    ``fit_pairs``. One ``CategoryEval`` per reference is kept in ``evals``.
    """

    def __init__(self, instances: list[Instance], cfg: PairConfig | None = None, extractor=None,
                 ignored: list | None = None) -> None:
        self.cfg = cfg = cfg or PairConfig()
        cfg.check()
        self.instances = list(instances)
        self.ignored = list(ignored or [])  # folders that are no instance, for the report (``ignored_folders``)
        # the placement files are read first: a wrong file is said before a model is loaded
        self.external: list[ExternalMethod] = read_placements(cfg.placements, ALL_METHODS)
        # no extractor is built when nothing that runs looks at a frame (only files, or only the two baselines
        # that copy or draw a position): such a run needs no model
        self.ext = extractor if extractor is not None or not needs_live(cfg.methods) else build_extractor(
            cfg.features, cfg.device)
        self.warnings: list[str] = []
        pairs, self.skipped = list_pairs(self.instances, cfg.canonical)
        self._labels: dict = {}  # one draw of the noisy masks per frame (``_SubsetEval.share_labels``)
        self.evals: dict[str, _SubsetEval] = {}
        failed: dict[str, str] = {}
        for p in pairs:
            r = p.reference
            if r.name in self.evals or r.name in failed:
                continue
            try:
                self.evals[r.name] = _SubsetEval(None, r.category, cfg.eval_config(), self.ext, ref_dir=r.dir,
                                                 target_dirs=[], lifted=cfg.lifted)
                self.evals[r.name].share_labels(self._labels)
            except FeatureMismatch:  # the run's --features against a part map: a wrong use of the whole run
                raise
            except (FileNotFoundError, ValueError) as e:  # e.g. a guidance package of another part map
                failed[r.name] = str(e)
                r.reference_reason = str(e)  # so that its roles in the report agree with the pairs left out
                self.warnings.append(f"{r.name} cannot be used as a reference: {e}")
        self.pairs = [p for p in pairs if p.reference.name in self.evals]
        self.skipped += [{"reference": p.reference.name, "target": p.target.name,
                          "reason": f"the reference cannot be used: {failed[p.reference.name]}"}
                         for p in pairs if p.reference.name in failed]
        if not self.pairs:
            why = "; ".join(f"{i.name}: reference - {i.reference_reason or 'yes'}, target - {i.target_reason or 'yes'}"
                            for i in self.instances) or "no instance folder was found"
            raise ValueError(f"there is no pair to evaluate ({why}"
                             + "".join(f"; {s['reference']} -> {s['target']}: {s['reason']}" for s in self.skipped) + ")")
        # the ground truth of every target is read now, before any frame: a wrong input there (a hidden.json that
        # names a part or frame the target does not have, a task other than the guidance's) is a wrong use of the
        # run, said in one line here rather than in a traceback after other pairs' frames were processed
        for p in self.pairs:
            try:
                self.evals[p.reference.name].target(p.target.dir)  # cached: costs nothing later
            except (FileNotFoundError, ValueError) as e:
                # not type(e): a JSONDecodeError (a broken hidden.json) takes other arguments
                kind = FileNotFoundError if isinstance(e, FileNotFoundError) else ValueError
                raise kind(f"{p.target.name} cannot be used as a target: {e}") from e
        self.kinds = {p.key: p.kind for p in self.pairs}
        ce = next(iter(self.evals.values()))
        # what a calibration is fitted for: the matchers that run, and the dense methods
        self.fit_methods = list(ce.matcher_names) + [m for m in DENSE_METHODS if m in cfg.methods]
        # whose placements the show threshold is measured on; None when only baselines run
        self.show_method = cfg.show_method or next((m for m in SHOW_METHODS if m in cfg.methods), None)
        self.samples: dict | None = None
        if self.external:
            # every file against the pairs, frames and steps of this run, before any frame is looked at
            steps = {p.key: {"steps": {int(a["content"]["step"]) for a in self.evals[p.reference.name].anchors},
                             "skipped": {s["step"] for s in self.evals[p.reference.name].target(p.target.dir).skipped_steps}}
                     for p in self.pairs}
            frames = {t.name: {"all": {fr["name"]: (fr["camera"].width, fr["camera"].height)
                                       for fr in split_frames(t.dir, cfg.split)}, "evaluated": set(t.frames)}
                      for t in {p.target.name: p.target for p in self.pairs}.values()}
            for m in self.external:
                bind(m, steps, frames, cfg.split)

    # ------------------------------------------------------------------------- calibration samples
    def collect(self) -> dict:
        """The calibration samples of every pair, computed once: {(reference, target): [FrameSample]}. No
        frame is looked at when no method of the run looks at one (only placement files, or only the baselines
        that copy or draw a position): there is nothing to fit then, and every pair has no sample."""
        if self.samples is None:
            samples, t0 = {}, time.time()
            for p in self.pairs:
                if not needs_live(self.cfg.methods):
                    samples[p.key] = []
                    continue
                ce = self.evals[p.reference.name]
                ce.only = None
                samples[p.key] = ce.collect_calibration([p.target.dir])
                log.info("%s -> %s (%s): %d frames collected for calibration (%.0fs elapsed)", *p.key, p.kind,
                         len(samples[p.key]), time.time() - t0)
            self.samples = samples
        return self.samples

    def _fit(self, pairs: list | None, samples: dict | None = None) -> dict:
        return fit_pairs(self.collect() if samples is None else samples, self.kinds, pairs, self.cfg.min_n,
                         self.fit_methods, self.cfg.kind_prior)

    # ------------------------------------------------------------------------- records
    def _run(self, p: Pair, fold: dict, only: list | None = None, methods: tuple | None = None) -> tuple[list[dict], dict]:
        """Records of one pair under the values a fold gives its kind, and those values. ``only`` limits the
        frames, ``methods`` the methods (default: all of the configuration, and the placement files; a run
        that names its methods leaves the files out). Every record gets "pair_kind", "fold" (the fold's id)
        and "calibrated_on" (its machines; none for a placement from a file, which no calibration touches)."""
        ce = self.evals[p.reference.name]
        values = calibration_values(fold, p.kind)
        ce.apply_calibration(values)
        keep = None if only is None else frozenset(only)
        ce.only = keep
        saved = ce.cfg, ce.matcher_names
        if methods is not None:
            ce.cfg = replace(ce.cfg, methods=tuple(methods))
            ce.matcher_names = [m for m in methods if m in MATCHERS] + (
                ["full"] if "hybrid" in methods and "full" not in methods else [])
        else:
            ce.external = {m.name: {(p.target.name, frame): steps for frame, steps in m.for_pair(*p.key).items()}
                           for m in self.external}
        try:
            recs = ce.run(targets=[p.target.dir], label="test")
        finally:
            ce.only = None
            ce.cfg, ce.matcher_names = saved
            ce.external = {}
        if keep is not None:
            recs = [r for r in recs if r["frame"] in keep]
        outside = {m.name for m in self.external}
        for r in recs:
            r.update(pair_kind=p.kind, fold=fold["id"],
                     calibrated_on=[] if r["method"] in outside else list(fold["machines"]))
        return recs, values

    def evaluate(self) -> dict:
        """Run the protocol. Returns {"records", "summary", "calibration", "profiles", "show_records"}: the records
        of every method for every pair, the report (what summary.json holds), the calibration file fitted on all
        pairs, the error profiles ({kind of pair: {method: profile}}, ``pair_profiles``), and the in-sample records the
        show threshold was chosen on (fold "all-pairs", the show method alone)."""
        cfg, mode = self.cfg, self.cfg.calibration
        t0 = time.time()
        samples = self.collect()
        full = self._fit(None)  # all pairs, no machine left out: the calibration file
        folds: dict[str, dict] = {}
        records: list[dict] = []
        applied: dict[tuple, list] = {p.key: [] for p in self.pairs}
        per_pair: dict[tuple, list] = {p.key: [] for p in self.pairs}
        if mode == "leave-machine-out":
            for t in dict.fromkeys(p.target.name for p in self.pairs):
                fold = self._fit([p.key for p in self.pairs if t not in p.key])
                fold.update(id=f"leave-out:{t}", left_out=t)
                folds[fold["id"]] = fold
        elif mode == "none":
            folds["none"] = {"id": "none", "pairs": [], "machines": [], "n_frames": 0, "min_n": int(cfg.min_n),
                             "methods": {}, "insufficient": []}
        for p in self.pairs:
            if mode == "within-target":
                names = p.target.frames
                halves = {"even": names[0::2], "odd": names[1::2]}
                runs = []
                for fit_on, test_on in (("even", "odd"), ("odd", "even")):
                    keep = set(halves[fit_on])
                    fold = self._fit(None, {p.key: [s for s in samples[p.key] if s.frame in keep]})
                    fold.update(id=f"within:{p.key[0]}>{p.key[1]}:{fit_on}", fit_frames=list(halves[fit_on]),
                                test_frames=list(halves[test_on]))
                    folds[fold["id"]] = fold
                    runs.append((fold, halves[test_on]))
            else:
                runs = [(folds[f"leave-out:{p.target.name}" if mode == "leave-machine-out" else "none"], None)]
            for fold, only in runs:
                if only is not None and (not only or not fold["fit_frames"]):
                    # one frame: nothing to test the other half on, and nothing to fit the tested half's values on
                    continue
                recs, values = self._run(p, fold, only)
                per_pair[p.key] += recs
                applied[p.key].append({"fold": fold["id"], "calibrated_on": list(fold["machines"]), "values": values,
                                       "insufficient": [x for v in values.values() for x in v["insufficient"]]})
            order = {n: i for i, n in enumerate(p.target.frames)}
            per_pair[p.key].sort(key=lambda r: order.get(r["frame"], len(order)))  # stable: frames in their order
            records += per_pair[p.key]
            log.info("%s -> %s (%s): %d records (%.0fs elapsed)", *p.key, p.kind, len(per_pair[p.key]), time.time() - t0)
        # the show threshold of the file is chosen on confidences made with the file's own values: every pair
        # once more under the all-pairs fit, the show method alone. In sample, so never part of the records: they
        # are returned as "show_records" and written to records_show.jsonl, so that the threshold can be checked.
        own: list[dict] = []
        if self.show_method is not None:
            everything = dict(full, id="all-pairs")
            for p in self.pairs:
                own += self._run(p, everything, methods=(self.show_method,))[0]
            log.info("show threshold: %d records of %s under the all-pairs values (%.0fs elapsed)", len(own),
                     self.show_method, time.time() - t0)
        return dict(self._report(records, per_pair, applied, folds, full, own), show_records=own)

    # ------------------------------------------------------------------------- report
    def _report(self, records: list[dict], per_pair: dict, applied: dict, folds: dict, full: dict,
                own: list[dict] | None = None) -> dict:
        cfg, mode = self.cfg, self.cfg.calibration
        warnings = list(self.warnings)
        if mode != "leave-machine-out":
            warnings.append(f"calibration {mode}: {PROTOCOL_NOTES[mode]}")
        outside = [m.name for m in self.external]
        pairs = []
        for p in self.pairs:
            recs = per_pair[p.key]
            if not recs:
                warnings.append(f"{p.key[0]} -> {p.key[1]}: no record ("
                                + ("the pair has a single frame, and within-target needs one to fit on and another "
                                   "to test on" if mode == "within-target" and len(p.target.frames) < 2
                                   else "no method of the evaluation runs, and no placements file covers a frame of "
                                        "the pair" if not cfg.methods
                                   else "the two machines share no marked step") + ")")
            steps = self.evals[p.reference.name].step_coverage(p.target.dir)
            if steps["skipped"]:
                warnings.append(f"{p.key[0]} -> {p.key[1]}: {len(steps['skipped'])} of {steps['steps']} steps have no "
                                f"usable right spot on {p.key[1]} and are not evaluated ("
                                + "; ".join(f"step {x['step']}: {x['reason']}" for x in steps["skipped"]) + ")")
            pairs.append({"reference": p.key[0], "target": p.key[1], "kind": p.kind, "canonical": p.canonical,
                          "frames": len(p.target.frames), "n_records": len(recs), "steps": steps,
                          "methods": _summary(recs, cfg.n_boot, cfg.seed), "external": _coverage(recs, outside),
                          "oracle": pair_oracle(p.reference, p.target, p.canonical), "calibration": applied[p.key]})
        kinds = {}
        for kind in KINDS:
            sel = [p for p in self.pairs if kind in ("pooled", p.kind)]
            recs = [r for p in sel for r in per_pair[p.key]]
            kinds[kind] = {"pairs": len(sel), "frames": sum(len(p.target.frames) for p in sel),
                           "target_frames": len({(p.target.name, f) for p in sel for f in p.target.frames}),
                           "methods": _summary(recs, cfg.n_boot, cfg.seed), "not_visible": _not_visible(recs),
                           "external": _coverage(recs, outside)}
        if mode == "leave-machine-out" and cfg.methods:  # a placement file is not calibrated: nothing to warn of
            for fold in folds.values():
                have = {self.kinds[tuple(k)] for k in fold["pairs"]}
                want = {p.kind for p in self.pairs if p.target.name == fold["left_out"]}
                if not fold["pairs"]:
                    warnings.append(f"fold {fold['id']}: no pair is left to calibrate on once {fold['left_out']} is "
                                    f"out, so its pairs are evaluated with the code defaults")
                elif want - have:
                    warnings.append(f"fold {fold['id']}: the calibration set ({', '.join('>'.join(k) for k in fold['pairs'])}) "
                                    f"holds no {', '.join(sorted(want - have))} pair, so pairs of that kind are "
                                    f"evaluated with the pooled values")
        flagged = sorted({x for a in applied.values() for e in a for x in e["insufficient"]})
        if flagged:
            warnings.append(f"evaluated with quantities fitted on fewer than {cfg.min_n} labelled placements: "
                            + ", ".join(flagged))
        show_method = self.show_method
        args = (show_method, cfg.target_precision, cfg.min_n, cfg.n_boot, cfg.seed)
        show = show_threshold(own or [], *args, min_shown=cfg.min_shown)  # under the file's own values: in sample
        held = show_threshold(records, *args, min_shown=cfg.min_shown)  # the protocol's records
        calibration = _strict(calibration_file(full, show, held_out=held, held_out_protocol=mode, created_from={
            "command": "cwar eval-pairs", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "instances": [i.dir.as_posix() for i in self.instances if i.reference or i.target],
            "pairs": [[*p.key, p.kind] for p in self.pairs], "n_frames": full["n_frames"],
            "methods": list(cfg.methods), "masks": cfg.masks, "features": cfg.features, "split": cfg.split,
            "lifted": cfg.lifted, "max_frames": cfg.max_frames, "use_depth": cfg.use_depth,
            # every value is fitted on all pairs, and the show threshold is chosen on records made with those
            # values (in sample); its "held_out" numbers are from the records of this protocol
            "show_threshold_records": "all-pairs values (in sample)", "held_out_records": mode,
            "held_out_optimistic": mode != "leave-machine-out"}))
        validate_calibration(calibration)
        if calibration["insufficient"] and cfg.methods:
            warnings.append(f"calibration.json: fitted on fewer than {cfg.min_n} labelled placements: "
                            + ", ".join(calibration["insufficient"]))
        if calibration["show_unreached"]:
            warnings.append(f"show threshold ({show_method}): no threshold that shows at least {cfg.min_shown} "
                            f"placements reaches a precision of {cfg.target_precision:g} for "
                            f"{', '.join(calibration['show_unreached'])}; the calibration file says to show nothing "
                            f"there (threshold 1, \"unreached\")")
        if show_method is None:
            warnings.append("no matcher and no dense method was run, so there is no show threshold")
        elif mode != "leave-machine-out":
            warnings.append(f"the held-out numbers beside the show threshold are from records made with calibration "
                            f"{mode}, which says nothing about a machine no calibration has seen")
        for i in self.ignored:
            warnings.append(f"the folder {i['name']} is not an instance and was ignored: {i['reason']}")
        external = []
        for m in self.external:
            mine = [r for r in records if r["method"] == m.name]
            external.append({"method": m.name, "file": m.path, "note": m.note, "placements": len(m.placements),
                             # placements that name no reference: each is scored under every reference of its target
                             "without_reference": sum(e["reference"] is None for e in m.placements),
                             "left_out": dict(m.left_out), "records": len(mine),
                             "frames": kinds["pooled"]["external"][m.name]["frames"],
                             "with_confidence": sum(r["confidence"] is not None for r in mine),
                             "said_not_visible": sum(r["p_not_visible"] == 1.0 for r in mine)})
            if not mine:
                warnings.append(f"{m.name} ({m.path}): none of its {len(m.placements)} placements gave a record")
            for key, why in (("frame_not_evaluated", "are for frames this run does not evaluate"),
                             ("step_without_spot", "are for steps that have no usable right spot on their target")):
                if m.left_out.get(key):
                    warnings.append(f"{m.name} ({m.path}): {m.left_out[key]} of its {len(m.placements)} placements "
                                    f"{why} and were not scored")
        summary = _strict({
            "config": {"methods": list(cfg.methods), "placements": [m.path for m in self.external],
                       "masks": cfg.masks, "features": cfg.features,
                       "use_depth": cfg.use_depth, "max_frames": cfg.max_frames, "split": cfg.split, "lifted": cfg.lifted,
                       "calibration": mode, "min_n": cfg.min_n, "target_precision": cfg.target_precision,
                       "show_method": show_method, "min_shown": cfg.min_shown, "kind_prior": cfg.kind_prior,
                       "n_boot": cfg.n_boot, "canonical": cfg.canonical,
                       "spot_cache": cfg.spot_cache, "seed": cfg.seed, "correct_m": cfg.tolerances.correct_m,
                       "anywhere_parts": list(cfg.tolerances.anywhere_parts)},
            "protocol": {"calibration": mode, "optimistic": mode == "within-target", "note": PROTOCOL_NOTES[mode]},
            "instances": [i.to_dict() for i in self.instances], "ignored": self.ignored, "pairs": pairs,
            "skipped": self.skipped, "kinds": kinds, "folds": folds,
            # the table the file's threshold was chosen on (in sample), and the same table of the protocol's records
            "show_threshold": show, "show_threshold_held_out": held, "calibration": calibration,
            "calibration_all_pairs": full, "external": external, "warnings": warnings})
        profiles, summary["profiles"] = pair_profiles(records, summary)
        return {"records": records, "summary": summary, "calibration": calibration, "profiles": profiles}


# ----------------------------------------------------------------------------- report as text
def _num(x, digits: int = 2) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _cell(s: dict, key: str) -> str:
    """A share with its interval, "0.42 [0.31, 0.53]"; the share alone when there is no interval."""
    ci = (s.get("ci") or {}).get(key)
    if s.get(key) is None or ci is None or any(v is None or not np.isfinite(v) for v in ci):
        return _num(s.get(key))
    return f"{s[key]:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def _rows(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |"
                                                                             for r in rows]


def _cm(stats: dict | None) -> str:
    return "-" if not stats else f"{100.0 * stats['median']:.1f}"


def _ascii(text) -> str:
    """Text from a file (a path, a note) as it can be printed on any console, one cell of a table."""
    return str(text).replace("|", "/").replace("\n", " ").encode("ascii", "backslashreplace").decode("ascii")


def _external_markdown(summary: dict) -> list[str]:
    """The section on the methods read from placement files: how much of the photos each one covers."""
    pooled = summary["kinds"]["pooled"]
    out = ["", "## Placements from files", "",
           "Pin positions made outside the pipeline, scored like the placements of every other method. A method "
           "from a file is evaluated on a pair only in the frames its file covers for that pair: there a step "
           "without a placement is missing, and a frame it does not cover gives no record. Its n is therefore "
           "its own; read it before comparing it with a method that ran on every frame. No calibration is fitted "
           "for or from these methods and no show threshold is chosen on them: their confidences are the files'.", ""]
    rows = []
    for e in summary["external"]:
        s = pooled["methods"].get(e["method"]) or {}
        left = e["left_out"]
        rows.append([e["method"], _ascii(e["file"]), e["placements"], f"{e['frames']} of {pooled['frames']}", e["records"],
                     s.get("n", 0), _num(s.get("missing")), e["with_confidence"], e["said_not_visible"],
                     left.get("frame_not_evaluated", 0) + left.get("step_without_spot", 0), _ascii(e["note"]) or "-"])
    out += _rows(["method", "file", "placements in the file", "pair frames covered", "records",
                  "n (visible spots)", "missing", "records with a confidence", "said \"not visible\"",
                  "placements not scored", "note"], rows)
    free = [f"{e['method']} ({e['without_reference']} of {e['placements']})" for e in summary["external"]
            if e.get("without_reference")]
    if free:
        # without this a reader takes the rows of two kinds of pair for two results, and the n of "all pairs"
        # for that many pins
        out += ["", f"Placements that name no reference: {', '.join(free)}. Such a placement does not depend on the "
                    "reference and is scored under every reference of its target, so the rows of that method for "
                    "two kinds of pair hold the same pins, not two results, and its n over all pairs counts each "
                    "pin once per reference."]
    return out


def _profiles_markdown(summary: dict) -> list[str]:
    """The section on the error profiles: per kind of pair one row per method, and where the confidences are
    from."""
    prof, protocol = summary["profiles"], summary["protocol"]
    if not prof["kinds"]:
        return []
    out = ["", "## Error profiles (profiles/<kind of pair>/<method>.json)", "",
           "One profile per method and kind of pair, in the format `cwar plan --profile` reads, built as `cwar eval` "
           "builds its profiles, from that method's records of that kind. Like every profile it is over the anchors "
           "whose right spot is visible. Class mix: the shares of the placed anchors that are correct / geometric / "
           "semantic / gross. Offsets: the median and the 90th percentile, in cm, of the distance to the right spot "
           "of the geometric errors that are on the right part: the small and the large offset Study 1 injects. "
           f"A value marked * rests on fewer than {prof['min_n']} placements (n). n counts placements, and the "
           "placements of one step in one pair mostly share their outcome: a value without a mark is not thereby "
           "settled."]
    files = [e["method"] for e in summary.get("external") or []]
    own = sorted({m for k in prof["kinds"].values() for m, r in k["methods"].items() if not r["external"]})
    if own:
        out += ["", f"The confidences in {'the other' if files else 'these'} profiles are those of this run's "
                    f"calibration, {protocol['calibration']}: {protocol['note']}. The confidence a profile shows on "
                    "wrong placements depends on that protocol more than on anything else in it, so a profile is to "
                    "be quoted with its protocol."]
    if files:
        out += ["", f"The confidences of {', '.join(files)} are those of the placement files; no calibration "
                    "touched them. A class shown without a confidence has none in its file: a plan made from that "
                    "profile styles the steps of that class from the literature default."]
    for kind, k in prof["kinds"].items():
        out += ["", f"### {kind}", ""]
        named = lambda ps: ", ".join(f"{r} -> {t}" for r, t in ps)  # noqa: E731
        calibrated = any(not r["external"] for r in k["methods"].values())  # a file's confidences are its own
        if k["borrowed_pairs"] and calibrated:
            every = len(k["borrowed_pairs"]) == len(k["pairs"])
            out += [f"Borrowed confidences: the calibration of {'these pairs' if every else named(k['borrowed_pairs'])} "
                    f"was fitted on no {kind} pair, only on "
                    f"{', '.join(k.get('borrowed_from_kinds') or k['fitted_on_kinds'])} pairs. The confidences "
                    f"in the profiles of this kind" + (" (those of the placement files apart)" if files else "")
                    + " are what that other kind of pair gives, not a measurement of this one.", ""]
        if k["default_pairs"] and protocol["calibration"] != "none" and calibrated:
            out += [f"Nothing was fitted for {named(k['default_pairs'])}: their confidences are the code defaults.", ""]
        rows = []
        for m, r in k["methods"].items():
            few = set(r["insufficient"])
            star = lambda q: " *" if q in few else ""  # noqa: E731
            small, large = r["offset_small_m"], r["offset_large_m"]
            offsets = "-" if small is None or large is None else f"{100 * small:.1f} / {100 * large:.1f}"
            conf = " / ".join("-" if r["confidence_mean"][c] is None
                              else f"{r['confidence_mean'][c]:.2f} (n {r['n_confidence'][c]}){star(f'confidence.{c}')}"
                              for c in ERROR_CLASSES)
            rows.append([m, " / ".join(_num(r["class_freq"][c]) for c in ERROR_CLASSES)
                         + f" (n {r['n_placed']}){star('class_mix')}",
                         f"{_num(r['missing_rate'])} (n {r['n']}){star('missing_rate')}",
                         f"{offsets} (n {r['n_offsets']}){star('offsets')}", conf])
        out += _rows(["method", "class mix: correct / geometric / semantic / gross", "missing",
                      "offsets: median / 90th percentile (cm)",
                      "mean confidence: correct / geometric / semantic / gross"], rows)
    return out


def pairs_markdown(summary: dict) -> str:
    """summary.md: results per kind of pair and per pair, the oracle residuals, the calibration, the warnings."""
    cfg, cal = summary["config"], summary["calibration"]
    outside = [e["method"] for e in summary.get("external") or []]  # the methods read from placement files
    methods = [m for m in list(cfg["methods"]) + outside if any(m in p["methods"] for p in summary["pairs"])]
    n_machines = sum(i["roles"]["reference"] or i["roles"]["target"] for i in summary["instances"])
    out = ["# Pair evaluation (every ordered pair of machines)", "",
           f"{n_machines} machines, {len(summary['pairs'])} pairs, {summary['kinds']['pooled']['frames']} pair frames; "
           + (f"masks {cfg['masks']}, features {cfg['features']}, split {cfg['split']}." if cfg["methods"] else
              f"split {cfg['split']}. No method of the evaluation itself was run: only the placements read from "
              f"files are scored, which takes no masks and no features."), "",
           *([f"Calibration: {summary['protocol']['calibration']} ({summary['protocol']['note']}).", ""]
             if cfg["methods"] else []),  # nothing is calibrated for a placement file
           *([f"Correct on {', '.join(cfg['anywhere_parts'])}: anywhere on the part, without the distance test "
              f"(--anywhere-on); on every other part: on the part and within {100 * cfg['correct_m']:g} cm.", ""]
             if cfg.get("anywhere_parts") else []),
           "Shares are over the anchors whose right spot is visible, with 95% intervals from a bootstrap over target "
           "frames (a frame judged under several references is one frame). The intervals describe the sampling of "
           "frames only: with two or three machines the machine is the real unit.", "", "## By kind of pair", ""]
    rows = []
    for kind in PAIR_KINDS + ("pooled",):
        k = summary["kinds"][kind]
        for m in methods:
            s = k["methods"].get(m)
            if s:
                # a method from a file: the pair frames its file covers, of those of the kind
                frames = f"{k['external'][m]['frames']} of {k['frames']}" if m in outside else k["frames"]
                rows.append(["all pairs" if kind == "pooled" else kind, m, k["pairs"], frames, s["n"],
                             *[_cell(s, key) for key in CI_METRICS], _num(s.get("auroc_correct_placed")),
                             _num(s.get("ece_correct_placed")), _num(s.get("fallback_share"))])
    out += _rows(["pair kind", "method", "pairs", "frames", "n", "correct", "part hit", "within 2 cm", "within 3 cm",
                  "within 5 cm", "AUROC (placed)", "ECE correct (placed)", "fallback share"], rows)
    nv = [[kind, m, e["n"], _num(e["placed"])] for kind in PAIR_KINDS + ("pooled",)
          for m, e in ((m, (summary["kinds"][kind].get("not_visible") or {}).get(m)) for m in methods) if e]
    if nv:
        out += ["", "### Pins for spots that are not visible", "",
                "Anchors whose right spot cannot be seen in the frame, and the share of them that got a pin all the "
                "same. The shares above leave these out; a viewer sees them.", ""]
        out += _rows(["pair kind", "method", "n not visible", "placed"], nv)
    out += ["", "## By pair", "", "Per method: correct / within 3 cm."
            + (" A method read from a file has its own n and the frames its file covers in brackets." if outside else ""),
            ""]
    rows = []
    for p in summary["pairs"]:
        n = max((s["n"] for s in p["methods"].values()), default=0)
        rows.append([p["reference"], p["target"], p["kind"], p["frames"], n]
                    + [f"{_num(p['methods'][m]['correct'])} / {_num(p['methods'][m]['within_3cm'])}"
                       + (f" (n {p['methods'][m]['n']}, {p['external'][m]['frames']} of {p['frames']} frames)"
                          if m in outside else "")
                       if m in p["methods"] else "-" for m in methods])
    out += _rows(["reference", "target", "kind", "frames", "n"] + methods, rows)
    if outside:
        out += _external_markdown(summary)
    out += ["", "## Oracle-alignment residual", "",
            "Median distance in cm between corresponding points of the two machines after the best alignment fitted on "
            "those points themselves: how different the layouts are. LOO = fitted without the point it is judged on, "
            "the honest number.", ""]
    rows = []
    for p in summary["pairs"]:
        for name, o in p["oracle"].items():
            if "identity" not in o:
                rows.append([p["reference"], p["target"], p["kind"], name, 0] + ["-"] * 5)
                continue
            rows.append([p["reference"], p["target"], p["kind"], name, o["n"], _cm(o["identity"]["in_sample"]),
                         _cm(o["upright"]["in_sample"]), _cm(o["upright"]["leave_one_out"]),
                         _cm(o["similarity"]["in_sample"]), _cm(o["similarity"]["leave_one_out"])])
    out += _rows(["reference", "target", "kind", "points", "n", "identity", "upright", "upright LOO", "similarity",
                  "similarity LOO"], rows)
    out += _profiles_markdown(summary)
    if not cfg["methods"]:
        # only placement files were scored: nothing was fitted, and there is no table to show
        out += ["", "## Calibration (calibration.json)", "",
                "No method of the evaluation itself was run, so nothing was fitted: calibration.json holds no value "
                "and no show threshold."]
    else:
        out += ["", "## Calibration (calibration.json, fitted on all pairs)", "",
                f"A value marked * rests on fewer than {cal['min_n']} labelled placements (n).", ""]
        flagged = set(cal["insufficient"])

        def value(q: str, k: str, count: str) -> str:
            v = cal[q][k]
            mark = " *" if f"{q}.{k}" in flagged else ""
            if isinstance(v, dict):
                if v.get("unreached"):
                    # nothing is shown at it: the count is of the placements the threshold was sought over
                    if v.get("precision") is None:  # no threshold shows min_shown: there is no precision to quote
                        return f"none reaches it (no threshold shows {cal.get('min_shown')} of its {v['n']} placements){mark}"
                    return f"none reaches it (best precision {_num(v.get('precision'))} over {v['n']} placements){mark}"
                v = v["threshold"]
            return f"{_num(v, 3)} (n {cal['counts'][count][k]}){mark}"

        star = {q: " *" if q in flagged else "" for q in ("temperature", "null_frac")}
        rows = [[f"temperature ({cal['matcher']})", f"{_num(cal['temperature'], 3)} (n {cal['counts']['match']['pooled']})"
                 f"{star['temperature']}", "", "", ""],
                [f"\"not visible\" score ({cal['matcher']})", f"{_num(cal['null_frac'], 3)} (n {cal['counts']['match']['pooled']}"
                 f" visible, {cal['counts']['not_visible']['pooled']} not){star['null_frac']}", "", "", ""],
                [f"fallback hit rate ({cal['matcher']})"] + [value("fallback_hit_rate", k, "fallback") for k in KINDS],
                [f"dense max confidence ({cal['dense_method'] or 'not run'})"]
                + [value("dense_max_confidence", k, "dense") for k in KINDS],
                ]
        for name, table in (cal.get("dense_max_confidence_by_method") or {}).items():
            if name != cal["dense_method"]:
                n = (cal["counts"].get("dense_by_method") or {}).get(name) or {}
                rows.append([f"dense max confidence ({name})"]
                            + [f"{_num(table.get(k), 3)} (n {n.get(k, 0)})"
                               f"{' *' if f'dense_max_confidence_by_method.{name}.{k}' in flagged else ''}" for k in KINDS])
        if cal["show_method"]:
            rows.append([f"show threshold ({cal['show_method']}, precision >= {cal['target_precision']:g}; n = shown)"]
                        + [value("show_threshold", k, "show") for k in KINDS])
        out += _rows(["quantity"] + list(KINDS), rows)
        show = summary["show_threshold"]
        out += ["", f"### Show threshold of {show['method']}", "",
                "Coverage: share of the placed anchors on a visible spot that are shown at the threshold; precision: share of "
                "everything shown that is correct, the pins for spots that are not visible included. Chosen (<): the "
                f"smallest threshold whose precision reaches {show['target_precision']:g} while it shows at least "
                f"{show.get('min_shown', 1)} placements. The table is made with the values of calibration.json itself, "
                "which is what a server using the file produces, and is in sample: its records are records_show.jsonl "
                "(fold all-pairs), not records.jsonl.", ""]
        tables = show["tables"]
        rows = []
        for i, t in enumerate(THRESHOLDS):
            row = [f"{t:.2f}"]
            for k in KINDS:
                r = tables[k]["rows"][i] if tables.get(k) else None
                mark = " <" if r and tables[k]["chosen"] and tables[k]["chosen"]["threshold"] == r["threshold"] else ""
                row.append("-" if r is None else f"{_num(r['coverage'])} / {_num(r['precision'])}{mark}")
            rows.append(row)
        out += _rows(["threshold"] + [f"{k} (coverage / precision)" for k in KINDS], rows)
        rows = []
        for k in KINDS:
            e = cal["show_threshold"].get(k)
            h = (e or {}).get("held_out")
            if e and not e.get("unreached"):
                rows.append([k, f"{e['threshold']:.2f}", f"{_num(e['precision'])} ({e['n_shown']} shown)",
                             "-" if not h else f"{_num(h['precision'])} ({h['n_shown']} shown)",
                             "-" if not h else _num(h["coverage"])])
        if rows:
            out += ["", f"The chosen thresholds on the records of this run's protocol ({summary['protocol']['calibration']}): "
                    "under leave-machine-out their confidences were fitted without the target machine, and that precision "
                    "is the one to quote.", ""]
            out += _rows(["pair kind", "threshold", "precision in sample", "precision held out", "coverage held out"], rows)
        if summary["protocol"]["calibration"] == "leave-machine-out":
            out += ["", "## Leave-machine-out folds", ""]
            rows = []
            for f in summary["folds"].values():
                m = f["methods"].get(cal["matcher"]) or {}
                rate, n = m.get("fallback_hit_rate") or {}, (m.get("counts") or {}).get("fallback") or {}
                few = set(f["insufficient"])
                star = lambda q: " *" if f"{cal['matcher']}.{q}" in few else ""  # noqa: E731
                rows.append([f["id"], ", ".join(f["machines"]) or "-", len(f["pairs"]), f["n_frames"],
                             _num(m.get("temperature"), 3) + star("temperature"), _num(m.get("null_frac"), 3) + star("null_frac")]
                            + [f"{_num(rate.get(k), 3)} (n {n.get(k, 0)}){star(f'fallback_hit_rate.{k}')}" for k in KINDS]
                            + [len(f["insufficient"])])
            out += _rows(["fold", "calibrated on", "pairs", "frames", "temperature", "\"not visible\" score"]
                         + [f"fallback hit rate, {k}" for k in KINDS] + ["insufficient quantities"], rows)
    out += ["", "## Machines", ""]
    out += _rows(["machine", "model", "task", "canonical frame", "frames", "reference", "target"],
                 [[i["name"], i["model"] or "-", i["task"] or "-", "yes" if i["canonical"] else "no", i["frames"],
                   "yes" if i["roles"]["reference"] else f"no: {i['reasons']['reference']}",
                   "yes" if i["roles"]["target"] else f"no: {i['reasons']['target']}"] for i in summary["instances"]]
                 + [[i["name"], "-", "-", "-", 0, f"no: {i['reason']}", f"no: {i['reason']}"]
                    for i in summary.get("ignored") or []])
    if summary["skipped"]:
        out += ["", "## Pairs left out", ""] + [f"- {s['reference']} -> {s['target']}: {s['reason']}"
                                               for s in summary["skipped"]]
    if summary["warnings"]:
        out += ["", "## Warnings", ""] + [f"- {w}" for w in summary["warnings"]]
    return "\n".join(out) + "\n"


def write_pairs(out_dir: str | Path, result: dict) -> Path:
    """Write records.jsonl, records_show.jsonl, summary.json, summary.md, calibration.json and the error profiles
    (profiles/<kind of pair>/<method>.json) of a ``PairEvaluation.evaluate`` result into ``out_dir``. summary.json
    and calibration.json are strict JSON (null for what is not a number); the two record files and the profiles
    are written as ``run.write_evaluation`` writes its records.jsonl and its profiles. Only the profiles of this
    result are written: a profile an earlier run left in the folder for a method this one does not have stays
    there, and summary.json lists the ones that are current.
    records_show.jsonl holds the in-sample records the show threshold of calibration.json and the show table of
    summary.md are computed from (empty when no method has a show threshold); no other number is."""
    out = ensure_dir(out_dir)
    for name, recs in (("records.jsonl", result["records"]), ("records_show.jsonl", result.get("show_records") or [])):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, cls=NumpyJSONEncoder) + "\n")
    dump_json(result["summary"], out / "summary.json")
    (out / "summary.md").write_text(pairs_markdown(result["summary"]), encoding="utf-8")
    dump_json(validate_calibration(result["calibration"]), out / "calibration.json")
    for kind, per_method in (result.get("profiles") or {}).items():
        for method, profile in per_method.items():
            dump_json(profile, out / "profiles" / kind / f"{method}.json")
    return out


def prepare_pairs(root: str | Path | None, cfg: PairConfig | None = None, instances: list | None = None,
                  extractor=None) -> PairEvaluation:
    """Check the configuration, find the instances under ``root`` (or ``instances``: folder names inside
    ``root``, or paths) and pair them. Everything a wrong use can trip over happens here, before any frame is
    looked at: ValueError or FileNotFoundError says what is wrong."""
    cfg = cfg or PairConfig()
    cfg.check()
    if root is not None and not Path(root).is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    found = discover_instances(root, instances, cfg.split, cfg.lifted, cfg.max_frames)
    ignored = ignored_folders(root) if root is not None and instances is None else []
    return PairEvaluation(found, cfg, extractor, ignored=ignored)


def evaluate_pairs(root: str | Path | None, out_dir: str | Path, cfg: PairConfig | None = None,
                   instances: list | None = None, extractor=None) -> dict:
    """Evaluate every ordered pair of the instances under ``root`` (or of ``instances``: folder names inside
    ``root``, or paths) and write the five files and the profiles into ``out_dir`` (``write_pairs``). Returns
    the summary."""
    result = prepare_pairs(root, cfg, instances, extractor).evaluate()
    write_pairs(out_dir, result)
    return result["summary"]
