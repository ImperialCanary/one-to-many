"""Geometric models between reference and live region centroids, fitted robustly with RANSAC.

* AffineCamera:  reference 3D -> live 2D, x = A X + b (2x3 + 2; >= 4 points). An affine camera
                 absorbs weak perspective *and* mild proportion differences between instances.
* Similarity3D:  reference 3D -> live 3D, x = s R X + t (>= 3 points), optionally refined to a full
                 3D affine on the inliers, again to absorb proportion differences.
* Affine2D:      reference 2D -> live 2D (>= 3 points), for image-pair keypoint transfer (PCK).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import kabsch


@dataclass
class Model:
    kind: str
    M: np.ndarray  # (d_out, d_in) linear part
    t: np.ndarray  # (d_out,)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return X @ self.M.T + self.t

    def linear(self, V: np.ndarray) -> np.ndarray:
        """Map direction vectors (no translation)."""
        return np.asarray(V, float) @ self.M.T

    def scale(self) -> float:
        s = np.linalg.svd(self.M, compute_uv=False)
        return float(np.sqrt(np.prod(s[:2])) if len(s) >= 2 else s[0])

    def inverse(self) -> "Model":
        if self.M.shape[0] != self.M.shape[1]:
            raise ValueError("only square models are invertible")
        Mi = np.linalg.inv(self.M)
        return Model(self.kind + "-inv", Mi, -Mi @ self.t)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "M": self.M.tolist(), "t": self.t.tolist()}


def _lstsq_affine(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xh = np.concatenate([src, np.ones((len(src), 1))], 1)
    sw = np.sqrt(np.maximum(w, 1e-12))[:, None]
    sol, *_ = np.linalg.lstsq(Xh * sw, dst * sw, rcond=1e-9)
    return sol[:-1].T, sol[-1]


def fit(kind: str, src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None) -> Model | None:
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    if len(src) < MIN_SAMPLES[kind]:
        return None
    if kind == "affine_camera" or kind == "affine2d" or kind == "affine3d":
        M, t = _lstsq_affine(src, dst, w)
        if not np.all(np.isfinite(M)):
            return None
        return Model(kind, M, t)
    if kind == "similarity3d":
        R, t, s = kabsch(src, dst, w, with_scale=True)
        if not np.isfinite(s) or s <= 0:
            return None
        return Model(kind, s * R, t)
    raise ValueError(kind)


MIN_SAMPLES = {"affine_camera": 4, "similarity3d": 3, "affine3d": 4, "affine2d": 3}


def model_kind(ref_space: str, live_space: str) -> str:
    if ref_space == "3d" and live_space == "2d":
        return "affine_camera"
    if ref_space == "3d" and live_space == "3d":
        return "similarity3d"
    if ref_space == "2d" and live_space == "2d":
        return "affine2d"
    raise ValueError(f"no model for {ref_space} -> {live_space}")


def ransac(kind: str, src: np.ndarray, dst: np.ndarray, weights: np.ndarray, groups: np.ndarray, thresh: float,
           n_iter: int = 400, rng: np.random.Generator | None = None, live_groups: np.ndarray | None = None
           ) -> tuple[Model | None, np.ndarray]:
    """Robust fit over tentative correspondences.

    groups: reference region id of each correspondence (several candidates per reference region);
    a hypothesis scores at most one inlier per reference region and per live region.
    """
    rng = rng or np.random.default_rng(0)
    n = len(src)
    k = MIN_SAMPLES[kind]
    if n < k:
        return None, np.zeros(n, bool)
    p = np.asarray(weights, float)
    p = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
    best, best_score, best_inl = None, -1.0, np.zeros(n, bool)
    uniq_groups = np.unique(groups)
    if len(uniq_groups) < k:
        return None, np.zeros(n, bool)
    for _ in range(n_iter):
        idx = rng.choice(n, size=min(n, 3 * k), replace=False, p=p)
        pick, seen_g, seen_l = [], set(), set()
        for i in idx:
            gi = groups[i]
            li = None if live_groups is None else live_groups[i]
            if gi in seen_g or (li is not None and li in seen_l):
                continue
            pick.append(i)
            seen_g.add(gi)
            if li is not None:
                seen_l.add(li)
            if len(pick) == k:
                break
        if len(pick) < k:
            continue
        m = fit(kind, src[pick], dst[pick])
        if m is None or _degenerate(kind, m):
            continue
        r = np.linalg.norm(m(src) - dst, axis=1)
        inl = r < thresh
        score = _score(inl, weights, groups, live_groups, r, thresh)
        if score > best_score:
            best, best_score, best_inl = m, score, inl
    if best is None:
        return None, np.zeros(n, bool)
    # refit on inliers (one per group: the best-weighted) and recompute inliers
    for _ in range(2):
        sel = _one_per_group(best_inl, weights, groups)
        if len(sel) < k:
            break
        m = fit(kind, src[sel], dst[sel], weights[sel])
        if m is None or _degenerate(kind, m):
            break
        best = m
        r = np.linalg.norm(best(src) - dst, axis=1)
        best_inl = r < thresh
    return best, best_inl


def _score(inl, weights, groups, live_groups, r, thresh) -> float:
    s = 0.0
    used_g, used_l = set(), set()
    order = np.argsort(-np.asarray(weights) * (1.0 - np.minimum(r / thresh, 1.0)))
    for i in order:
        if not inl[i] or groups[i] in used_g:
            continue
        if live_groups is not None and live_groups[i] in used_l:
            continue
        used_g.add(groups[i])
        if live_groups is not None:
            used_l.add(live_groups[i])
        s += weights[i] * (1.0 - (r[i] / thresh) ** 2)
    return s


def _one_per_group(inl: np.ndarray, weights: np.ndarray, groups: np.ndarray) -> np.ndarray:
    best: dict = {}
    for i in np.nonzero(inl)[0]:
        g = groups[i]
        if g not in best or weights[i] > weights[best[g]]:
            best[g] = i
    return np.array(sorted(best.values()), int)


def _degenerate(kind: str, m: Model) -> bool:
    s = np.linalg.svd(m.M, compute_uv=False)
    if kind == "affine_camera":
        return s[-1] < 1e-6 * max(s[0], 1e-12) or s[0] / max(s[-1], 1e-12) > 8.0
    if kind in ("affine2d", "affine3d"):
        return s[-1] < 1e-6 * max(s[0], 1e-12) or s[0] / max(s[-1], 1e-12) > 6.0
    return False
