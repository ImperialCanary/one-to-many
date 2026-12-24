"""Error profiles: the empirical error mix of a transfer method, used to calibrate the studies.

A profile summarises, per object category and pooled:

* class frequencies (correct / geometric / semantic / gross) and the missing rate,
* the semantic split into repeated-part and neighbour confusions,
* offset magnitudes (metres) of geometric errors -> "small" and "large" injected offsets, and how many
  offsets they rest on ("offset_counts"),
* the confidence the method reported for each class -> how injected steps are styled,
* per class, the share of placements by source (matched segment / geometry fallback / dense spot match /
  other) -> how much of a class, and so of its confidence histogram, comes from fallbacks rather than matches,
* the rank of the true part among the method's candidates when it was wrong -> top-k displays,
* expected calibration error of the confidence for "on the right part", and for "correct": the confidence
  of a geometry fallback is its hit rate, the rate of being correct, so the second is the one that grades it.

``ErrorProfile`` wraps a profile and provides the sampling helpers the injection planner needs.
``default_profile`` is a literature-based stand-in (SOCO: ~79% concept vs ~60% instance accuracy)
so that Study 1 can be scripted before the pipeline profile exists; Section 5.5 replaces it with the
measured one.
"""
from __future__ import annotations

import datetime as _dt
from collections import Counter

import numpy as np

from .taxonomy import ERROR_CLASSES

QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
SOURCES = ("match", "geometry", "dense", "other")  # "dense": placed by dense spot matching (transfer.dense)
BINS = np.linspace(0.0, 1.0, 21)


def _quantiles(x: list[float]) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return {}
    return {str(q): float(np.quantile(x, q)) for q in QUANTILES}


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def _source(r: dict) -> str:
    s = r.get("source")
    return s if s in SOURCES else "other"


def source_shares(records: list[dict]) -> dict:
    """Share of the records by placement source (``SOURCES``); "other" covers baselines and records without
    a source. "dense" was counted under "other" before the dense methods had a source of their own."""
    n = max(len(records), 1)
    cnt = Counter(_source(r) for r in records)
    return {**{s: cnt.get(s, 0) / n for s in SOURCES}, "n": len(records)}


def _n_finite(x: list) -> int:
    return sum(1 for v in x if v is not None and np.isfinite(v))


def summarize(records: list[dict]) -> dict:
    n = len(records)
    placed = [r for r in records if r["error_class"] != "missing"]
    cls = Counter(r["error_class"] for r in placed)
    npl = max(len(placed), 1)
    sem = [r for r in placed if r["error_class"] == "semantic"]
    kinds = Counter(r.get("semantic_kind") for r in sem)
    wrong = [r for r in placed if r["error_class"] in ("semantic", "gross")]
    ranks = Counter()
    for r in wrong:
        rk = r.get("true_rank")
        ranks["absent" if rk is None else str(int(rk))] += 1
    conf = {}
    for c in ERROR_CLASSES:
        v = [r["confidence"] for r in placed if r["error_class"] == c and r.get("confidence") is not None]
        if v:
            conf[c] = {"mean": float(np.mean(v)), "hist": np.histogram(v, BINS)[0].tolist(), "quantiles": _quantiles(v)}
    on_part = np.array([r["error_class"] in ("correct", "geometric") for r in placed], float)
    correct = np.array([r["error_class"] == "correct" for r in placed], float)
    confs = np.array([r.get("confidence", np.nan) for r in placed], float)
    ok = np.isfinite(confs)
    ious = [r["placement_iou"] for r in placed if r.get("placement_iou") is not None and np.isfinite(r["placement_iou"])]
    offsets = {
        "geometric": [r.get("distance_m") for r in placed if r["error_class"] == "geometric"
                      and r.get("geometric_kind", "on_part") == "on_part"],
        "off_object": [r.get("distance_m") for r in placed if r["error_class"] == "geometric"
                       and r.get("geometric_kind") == "off_object"],
        "correct": [r.get("distance_m") for r in placed if r["error_class"] == "correct"],
    }
    return {
        "n": n,
        "n_placed": len(placed),
        "missing_rate": 1.0 - len(placed) / max(n, 1),
        "class_freq": {c: cls.get(c, 0) / npl for c in ERROR_CLASSES},
        "class_counts": {c: cls.get(c, 0) for c in ERROR_CLASSES},
        "semantic_kinds": {k: kinds.get(k, 0) / max(len(sem), 1) for k in ("repeated", "neighbor")},
        # offsets "from the correct part": on-part geometric errors only; content floating off the object is a
        # different failure (often far away) and would inflate the magnitudes used for injected offsets
        "geometric_kinds": {k: sum(1 for r in placed if r["error_class"] == "geometric" and r.get("geometric_kind") == k)
                            / max(cls.get("geometric", 0), 1) for k in ("on_part", "off_object")},
        "geometric_offset_m": _quantiles(offsets["geometric"]),
        "off_object_offset_m": _quantiles(offsets["off_object"]),
        "correct_offset_m": _quantiles(offsets["correct"]),
        # how many distances each of the three sets of quantiles rests on: the two injected offset levels are
        # quantiles of "geometric", and with a handful of offsets the large one is a single placement
        "offset_counts": {k: _n_finite(v) for k, v in offsets.items()},
        "confidence": conf,
        # in the first synthetic profile 86% of geometric errors were fallbacks, whose confidence was then
        # P(not visible); the studies style injected errors from these histograms, so the mix is recorded
        "source_by_class": {c: source_shares([r for r in placed if r["error_class"] == c]) for c in ERROR_CLASSES},
        "source_share": source_shares(placed),
        "true_rank_when_wrong": {k: v / max(len(wrong), 1) for k, v in sorted(ranks.items())},
        "ece_on_part": ece(confs[ok], on_part[ok]) if ok.any() else float("nan"),
        "ece_correct": ece(confs[ok], correct[ok]) if ok.any() else float("nan"),
        "placement_iou_mean": float(np.mean(ious)) if ious else float("nan"),
    }


def build_profile(records: list[dict], method: str, source: str = "") -> dict:
    recs = [r for r in records if r["method"] == method and r.get("gt_visible", True)]
    cats = sorted({r["category"] for r in recs})
    return {
        "format": "cw-error-profile", "version": 1, "method": method, "source": source,
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "units": {"distance": "m"},
        "categories": {c: summarize([r for r in recs if r["category"] == c]) for c in cats},
        "pooled": summarize(recs),
    }


def default_profile() -> dict:
    """Literature-based placeholder; replace with a measured profile (cwar eval ... --profile-out)."""
    def beta_hist(a, b):
        x = (BINS[:-1] + BINS[1:]) / 2
        w = x ** (a - 1) * (1 - x) ** (b - 1)
        return np.round(1000 * w / w.sum()).astype(int).tolist()

    summary = {
        "n": 0, "n_placed": 0, "missing_rate": 0.0,
        "class_freq": {"correct": 0.62, "geometric": 0.10, "semantic": 0.21, "gross": 0.07},
        "semantic_kinds": {"repeated": 0.65, "neighbor": 0.35},
        "geometric_offset_m": {"0.05": 0.033, "0.1": 0.036, "0.25": 0.042, "0.5": 0.055, "0.75": 0.08, "0.9": 0.11,
                               "0.95": 0.14},
        "correct_offset_m": {"0.5": 0.008, "0.9": 0.02},
        "confidence": {
            "correct": {"mean": 0.75, "hist": beta_hist(6, 2)},
            "geometric": {"mean": 0.71, "hist": beta_hist(5, 2)},
            "semantic": {"mean": 0.67, "hist": beta_hist(5, 2.5)},
            "gross": {"mean": 0.4, "hist": beta_hist(2, 3)},
        },
        "true_rank_when_wrong": {"2": 0.6, "3": 0.2, "absent": 0.2},
        "ece_on_part": float("nan"), "placement_iou_mean": float("nan"),
    }
    return {"format": "cw-error-profile", "version": 1, "method": "literature-default",
            "source": "SOCO (Dunkel et al., 2026): ~79% concept vs ~60% repeated-instance accuracy; magnitudes are placeholders",
            "created": "", "units": {"distance": "m"}, "categories": {}, "pooled": summary}


class ErrorProfile:
    """Sampling helpers over a profile (optionally restricted to one category)."""

    def __init__(self, profile: dict, category: str | None = None) -> None:
        self.raw = profile
        self.s = profile["categories"].get(category, profile["pooled"]) if category else profile["pooled"]
        if not self.s.get("class_freq"):
            self.s = default_profile()["pooled"]

    def class_mix(self) -> dict[str, float]:
        f = dict(self.s["class_freq"])
        tot = sum(f.values()) or 1.0
        return {k: v / tot for k, v in f.items()}

    def semantic_kinds(self) -> dict[str, float]:
        return self.s.get("semantic_kinds") or {"repeated": 0.5, "neighbor": 0.5}

    def offset_magnitude(self, level: str, small_q: str = "0.5", large_q: str = "0.9") -> float:
        q = self.s.get("geometric_offset_m") or default_profile()["pooled"]["geometric_offset_m"]
        key = small_q if level == "small" else large_q
        if key in q:
            return float(q[key])
        vals = sorted((float(k), v) for k, v in q.items())
        target = float(key)
        return float(np.interp(target, [k for k, _ in vals], [v for _, v in vals]))

    def confidence_quantile(self, cls: str, q: np.ndarray) -> np.ndarray:
        c = self.s.get("confidence", {}).get(cls) or default_profile()["pooled"]["confidence"][cls]
        hist = np.asarray(c["hist"], float) + 1e-9
        cdf = np.concatenate([[0], np.cumsum(hist) / hist.sum()])
        return np.interp(np.asarray(q, float), cdf, BINS)

    def sample_confidence(self, cls: str, n: int, rng: np.random.Generator, stratified: bool = True) -> np.ndarray:
        """Stratified sampling: n steps of one class get confidences at quantiles (j+0.5)/n, shuffled,
        so every block sees the same confidence distribution for a class."""
        if n <= 0:
            return np.zeros(0)
        if stratified:
            q = (np.arange(n) + rng.uniform(0.25, 0.75, n)) / n
            rng.shuffle(q)
        else:
            q = rng.uniform(0, 1, n)
        return np.clip(self.confidence_quantile(cls, q), 0.01, 0.99)

    def sample_true_rank(self, rng: np.random.Generator) -> int | None:
        d = self.s.get("true_rank_when_wrong") or {"2": 0.6, "3": 0.2, "absent": 0.2}
        keys = list(d.keys())
        p = np.asarray([d[k] for k in keys], float)
        k = keys[int(rng.choice(len(keys), p=p / p.sum()))]
        return None if k == "absent" else int(k)
