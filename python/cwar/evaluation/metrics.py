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


def bootstrap_ci(values, fn=np.mean, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def point_biserial(binary, continuous) -> dict:
    b = np.asarray(binary, float)
    c = np.asarray(continuous, float)
    ok = np.isfinite(b) & np.isfinite(c)
    if ok.sum() < 3 or len(np.unique(b[ok])) < 2:
        return {"r": float("nan"), "p": float("nan"), "n": int(ok.sum())}
    r, p = stats.pointbiserialr(b[ok], c[ok])
    return {"r": float(r), "p": float(p), "n": int(ok.sum())}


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
