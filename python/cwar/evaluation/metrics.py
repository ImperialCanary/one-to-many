"""Metrics for the system evaluation (Section 7)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


def pck(pred_uv, gt_uv, bbox_size: float, alpha: float) -> bool:
    """Percentage of correct keypoints criterion: within alpha * max(bbox w, h) (SPair-71k convention)."""
    if pred_uv is None or gt_uv is None:
        return False
    return float(np.linalg.norm(np.asarray(pred_uv, float) - np.asarray(gt_uv, float))) <= alpha * bbox_size


def bootstrap_ci(values, clusters=None, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile interval (lo, hi) for the mean of ``values``, by a cluster bootstrap.

    ``clusters`` gives every value the group it was observed in (any hashable). Whole clusters are resampled
    with replacement and all their values taken, because values of one cluster are not independent: the
    placements of one frame share its segmentation and its alignment, so treating them as separate
    observations makes the interval too narrow. None resamples the values themselves (the naive bootstrap).

    Values that are None or not finite are left out first. The result is the same for the same ``seed``, and
    (nan, nan) with fewer than two clusters or ``n_boot`` <= 0. Signature changed on purpose: the earlier
    version took a statistic and resampled values only.
    """
    x = np.array([np.nan if v is None else float(v) for v in values], float)
    ok = np.isfinite(x)
    if clusters is None:
        ids = np.arange(int(ok.sum()))
    else:
        index: dict = {}
        ids = np.array([index.setdefault(c, len(index)) for c, k in zip(clusters, ok) if k], int)
    x = x[ok]
    n_clusters = int(ids.max()) + 1 if len(ids) else 0
    if n_clusters < 2 or n_boot <= 0:
        return float("nan"), float("nan")
    # A resampled mean is a ratio of sums over the drawn clusters, so per-cluster sums and counts are all it
    # needs. The values are shifted by the first one, which makes the mean of a constant exact.
    shift = x[0]
    sums = np.bincount(ids, x - shift, n_clusters)
    counts = np.bincount(ids, minlength=n_clusters).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // n_clusters))  # bounds the index array for many clusters
    for i in range(0, n_boot, chunk):
        draw = rng.integers(0, n_clusters, (min(chunk, n_boot - i), n_clusters))
        means[i: i + len(draw)] = sums[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo + shift), float(hi + shift)


def point_biserial(binary, continuous) -> dict:
    b = np.asarray(binary, float)
    c = np.asarray(continuous, float)
    ok = np.isfinite(b) & np.isfinite(c)
    if ok.sum() < 3 or len(np.unique(b[ok])) < 2:
        return {"r": float("nan"), "p": float("nan"), "n": int(ok.sum())}
    r, p = stats.pointbiserialr(b[ok], c[ok])
    return {"r": float(r), "p": float(p), "n": int(ok.sum())}


def auroc(scores, labels) -> float:
    """Area under the ROC curve of ``scores`` for the binary ``labels``: the probability that a positive
    outranks a negative, ties counting one half (rank-based, Mann-Whitney). nan when a class is empty."""
    s = np.asarray(scores, float).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)  # average ranks for ties
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def reliability(conf, correct, n_bins: int = 10) -> list[dict]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                    "confidence": float(conf[m].mean()) if m.any() else None,
                    "accuracy": float(correct[m].mean()) if m.any() else None})
    return out
