"""Geometric models between reference and live region centroids, fitted robustly with RANSAC.

* AffineCamera:  reference 3D -> live 2D, x = A X + b (2x3 + 2; >= 4 points). An affine camera
                 absorbs weak perspective *and* mild proportion differences between instances.
* Upright3D:     reference 3D -> live 3D, x = R(theta about the up axis) X + t, scale exactly 1
                 (>= 2 points). Every instance frame in this repo is upright and in metres (Y up; see
                 ``cwar.synth.categories`` and ``scripts/real/prep_instance.py``), so a turn about the
                 vertical plus a shift is all an alignment between two of them may do. It is the
                 default for 3D -> 3D.
* Similarity3D:  reference 3D -> live 3D, x = s R X + t (>= 3 points): free rotation and scale. On real
                 scans (about 200 reference parts against about 20 live segments) it accepted 20 and 56
                 degree tilts at scales 0.92 and 1.15 (docs/real-capture-improvements.md, cause 3). Kept
                 for comparison, with optional plausibility limits.
* Affine2D:      reference 2D -> live 2D (>= 3 points), for image-pair keypoint transfer (PCK).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import kabsch

UP = (0.0, 1.0, 0.0)  # the up axis of every instance frame in this repo
MIN_HORIZONTAL = 0.05  # upright fit: least horizontal share of a sample's spread for its yaw to be determined


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float).reshape(3)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("the up axis must be a non-zero vector")
    return v / n


def horizontal_basis(up=UP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed frame (e1, e2, u) with u the unit up axis; for +Y up this is (Z, X, Y)."""
    u = _unit(up)
    seed = next(a for a in np.eye(3)[[2, 0, 1]] if abs(a @ u) < 0.9)
    e1 = seed - (seed @ u) * u
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1), u


def yaw_rotation(theta: float, up=UP) -> np.ndarray:
    """Rotation by theta (radians, counter-clockwise seen from above) about the up axis."""
    u = _unit(up)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.cos(theta) * np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * np.outer(u, u)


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

    def yaw_deg(self, up=UP) -> float:
        """Signed turn about the up axis (degrees): the best-fitting rotation of the horizontal plane.
        nan for a model that is not 3D -> 3D."""
        if self.M.shape != (3, 3):
            return float("nan")
        e1, e2, _ = horizontal_basis(up)
        a, b = self.M @ e1, self.M @ e2
        return float(np.degrees(np.arctan2(a @ e2 - b @ e1, a @ e1 + b @ e2)))

    def tilt_deg(self, up=UP) -> float:
        """Angle (degrees) between the image of the up axis and the up axis: 0 for an upright model.
        nan for a model that is not 3D -> 3D."""
        if self.M.shape != (3, 3):
            return float("nan")
        u = _unit(up)
        v = self.M @ u
        n = np.linalg.norm(v)
        if n < 1e-12:
            return 90.0
        return float(np.degrees(np.arccos(np.clip(v @ u / n, -1.0, 1.0))))

    def inverse(self) -> "Model":
        if self.M.shape[0] != self.M.shape[1]:
            raise ValueError("only square models are invertible")
        Mi = np.linalg.inv(self.M)
        return Model(self.kind + "-inv", Mi, -Mi @ self.t)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "M": self.M.tolist(), "t": self.t.tolist()}


def identity_model(kind: str = "canonical", dim: int = 3) -> Model:
    """The canonical-frame hypothesis: reference and live coordinates are the same frame."""
    return Model(kind, np.eye(dim), np.zeros(dim))


def _lstsq_affine(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xh = np.concatenate([src, np.ones((len(src), 1))], 1)
    sw = np.sqrt(np.maximum(w, 1e-12))[:, None]
    sol, *_ = np.linalg.lstsq(Xh * sw, dst * sw, rcond=1e-9)
    return sol[:-1].T, sol[-1]


def fit_upright(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None, up=UP,
                min_horizontal: float = MIN_HORIZONTAL) -> Model | None:
    """Weighted least-squares yaw about the up axis plus a shift, at scale 1 (closed form).

    With both sets centred on their weighted centroids and a, b the horizontal parts of source and target,
    theta = atan2(sum w (a x b), sum w (a . b)) and t = mu_dst - R mu_src. The vertical parts only enter t.

    Returns None when the yaw is undetermined: the points of either set lie (nearly) on one vertical line,
    i.e. their horizontal spread is below ``min_horizontal`` of their total spread. Returning an arbitrary
    yaw there would hand RANSAC a hypothesis that fits its own sample and means nothing.
    """
    src, dst = np.asarray(src, float).reshape(-1, 3), np.asarray(dst, float).reshape(-1, 3)
    if len(src) < 2 or len(src) != len(dst):
        return None
    w = np.ones(len(src)) if w is None else np.maximum(np.asarray(w, float), 0.0)
    if not w.sum() > 0:
        return None
    w = w / w.sum()
    e1, e2, u = horizontal_basis(up)
    mu_s, mu_d = w @ src, w @ dst
    xs, xd = src - mu_s, dst - mu_d
    a = np.stack([xs @ e1, xs @ e2], 1)
    b = np.stack([xd @ e1, xd @ e2], 1)
    ha, hb = np.sqrt(w @ np.sum(a ** 2, 1)), np.sqrt(w @ np.sum(b ** 2, 1))
    ta, tb = np.sqrt(w @ np.sum(xs ** 2, 1)), np.sqrt(w @ np.sum(xd ** 2, 1))
    if not (ha > max(min_horizontal * ta, 1e-9) and hb > max(min_horizontal * tb, 1e-9)):
        return None
    cross = float(w @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    dot = float(w @ np.sum(a * b, 1))
    if not np.hypot(cross, dot) > 1e-6 * ha * hb:  # the horizontal parts cancel out: no preferred yaw
        return None
    R = yaw_rotation(np.arctan2(cross, dot), u)
    return Model("upright3d", R, mu_d - R @ mu_s)


def fit(kind: str, src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None, up=UP) -> Model | None:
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
    if kind == "upright3d":
        return fit_upright(src, dst, w, up)
    raise ValueError(kind)


MIN_SAMPLES = {"affine_camera": 4, "similarity3d": 3, "upright3d": 2, "affine3d": 4, "affine2d": 3}


def model_kind(ref_space: str, live_space: str, geometry_3d: str = "upright") -> str:
    """Model fitted between a reference and a live space. ``geometry_3d`` picks the 3D -> 3D model:
    "upright" (yaw + shift at scale 1; the default since the first real captures) or "similarity"
    (the earlier default: free rotation and scale)."""
    if ref_space == "3d" and live_space == "2d":
        return "affine_camera"
    if ref_space == "3d" and live_space == "3d":
        if geometry_3d == "upright":
            return "upright3d"
        if geometry_3d == "similarity":
            return "similarity3d"
        raise ValueError(f"geometry_3d must be 'upright' or 'similarity', not {geometry_3d!r}")
    if ref_space == "2d" and live_space == "2d":
        return "affine2d"
    raise ValueError(f"no model for {ref_space} -> {live_space}")


@dataclass
class RansacResult:
    model: Model | None
    inliers: np.ndarray  # (n,) bool: every correspondence within the threshold (several per region possible)
    one_to_one: np.ndarray  # indices of the one-to-one inliers: at most one per reference and per live region
    score: float  # robust score of ``model`` (what the hypotheses competed on)
    source: str = "none"  # "sample" | "hypothesis" | "none"
    hypothesis: int | None = None  # index into ``hypotheses`` when one of them won
    refined: bool = False  # the winner was refitted on its inliers (see ``ransac_fit``, refit_on)

    @property
    def n_inliers(self) -> int:
        return int(len(self.one_to_one))


@dataclass
class _Limits:
    """Plausibility limits on fitted models (samples and refits; given hypotheses are never filtered).
    With a reference model the tilt and the yaw are those of the model relative to it."""
    up: tuple = UP
    max_tilt_deg: float | None = None
    scale_bounds: tuple | None = None
    max_yaw_deg: float | None = None
    yaw_reference: Model | None = None
    _ref_inv: np.ndarray | None = field(default=None, repr=False)

    def rejects(self, kind: str, m: Model) -> bool:
        if _degenerate(kind, m):
            return True
        if m.M.shape != (3, 3):
            return False
        if self.scale_bounds is not None and not self.scale_bounds[0] <= m.scale() <= self.scale_bounds[1]:
            return True
        if self.max_tilt_deg is None and self.max_yaw_deg is None:
            return False
        rel = m
        if self.yaw_reference is not None:
            if self._ref_inv is None:
                self._ref_inv = np.linalg.inv(self.yaw_reference.M)
            rel = Model(m.kind, m.M @ self._ref_inv, m.t)
        if self.max_tilt_deg is not None and not rel.tilt_deg(self.up) <= self.max_tilt_deg:
            return True
        # the yaw of a model tipped onto its side or its head means nothing, so the tilt is checked first
        return self.max_yaw_deg is not None and not abs(rel.yaw_deg(self.up)) <= self.max_yaw_deg


def ransac_fit(kind: str, src: np.ndarray, dst: np.ndarray, weights: np.ndarray, groups: np.ndarray, thresh: float,
               n_iter: int = 400, rng: np.random.Generator | None = None, live_groups: np.ndarray | None = None, *,
               hypotheses: list[Model] | None = None, up=UP, max_tilt_deg: float | None = None,
               scale_bounds: tuple | None = None, max_yaw_deg: float | None = None,
               yaw_reference: Model | None = None, refit_on: str | None = None,
               hypothesis_margin: float = 1.0) -> RansacResult:
    """Robust fit over tentative correspondences.

    groups: reference region id of each correspondence (several candidates per reference region);
    a hypothesis scores at most one inlier per reference region and per live region.

    hypotheses: models that compete with the random samples on exactly the same robust score, e.g. the
    identity when both frames are canonical object frames. A tie goes to the earlier candidate, and the
    hypotheses come first. They are scored as given: the limits below apply to samples and refits only.
    hypothesis_margin: a sample replaces the best hypothesis only if it scores more than this many times
    its score (1 = any higher score). A hypothesis is prior knowledge and a sample is one of hundreds of
    tries, so the caller may ask for more than a hair's breadth.

    max_tilt_deg / scale_bounds: plausibility limits on 3D -> 3D models (None = no limit). max_yaw_deg
    limits the turn about ``up``. With ``yaw_reference`` the tilt and the yaw are those of the model
    relative to that reference, so a model tipped over reads as tilted whatever its yaw comes out as.

    refit_on: the inliers the winner is refitted on. "per_reference" is the best-weighted inlier of each
    reference region, however many share a live region: what the first version did, and still the default
    for the kinds it had (affine_camera, affine2d, affine3d, similarity3d), so their fits stay comparable.
    "one_to_one" is the support the score is summed over, and the default for upright3d. A refit is kept
    only if it passes the limits and does not lower the robust score. (A least-squares refit of a hypothesis
    from outside the model class, or one that changes the inlier set, can be worse than what it started from.)
    """
    rng = rng or np.random.default_rng(0)
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    weights = np.asarray(weights, float)
    n = len(src)
    k = MIN_SAMPLES[kind]
    lim = _Limits(up, max_tilt_deg, scale_bounds, max_yaw_deg, yaw_reference)
    refit_on = refit_on or ("one_to_one" if kind == "upright3d" else "per_reference")
    if refit_on not in ("one_to_one", "per_reference"):
        raise ValueError(f"refit_on must be 'one_to_one' or 'per_reference', not {refit_on!r}")

    def evaluate(m: Model) -> tuple[float, np.ndarray, np.ndarray]:
        r = np.linalg.norm(m(src) - dst, axis=1) if n else np.zeros(0)
        inl = r < thresh
        sel = _one_to_one(inl, weights, groups, live_groups, r, thresh)
        return float(np.sum(weights[sel] * (1.0 - (r[sel] / thresh) ** 2))), inl, sel

    best, best_score, best_inl, best_sel = None, -1.0, np.zeros(n, bool), np.zeros(0, int)
    source, which = "none", None
    for h, m in enumerate(hypotheses or []):
        score, inl, sel = evaluate(m)
        if score > best_score:
            best, best_score, best_inl, best_sel, source, which = m, score, inl, sel, "hypothesis", h
    sample, sample_score, sample_inl, sample_sel = None, -1.0, None, None
    if n >= k and len(np.unique(groups)) >= k:
        p = weights / weights.sum() if weights.sum() > 0 else np.full(n, 1.0 / n)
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
            m = fit(kind, src[pick], dst[pick], up=up)
            if m is None or lim.rejects(kind, m):
                continue
            score, inl, sel = evaluate(m)
            if score > sample_score:
                sample, sample_score, sample_inl, sample_sel = m, score, inl, sel
    if sample is not None and (best is None or sample_score > hypothesis_margin * best_score):
        best, best_score, best_inl, best_sel, source, which = sample, sample_score, sample_inl, sample_sel, "sample", None
    if best is None:
        return RansacResult(None, np.zeros(n, bool), np.zeros(0, int), 0.0)
    refined = False
    for _ in range(2):
        support = best_sel if refit_on == "one_to_one" else _one_per_group(best_inl, weights, groups)
        if len(support) < k:
            break
        m = fit(kind, src[support], dst[support], weights[support], up=up)
        if m is None or lim.rejects(kind, m):
            break
        score, inl, sel = evaluate(m)
        if score < best_score - 1e-12 * max(1.0, abs(best_score)):
            break
        best, best_score, best_inl, best_sel, refined = m, score, inl, sel, True
    return RansacResult(best, best_inl, best_sel, best_score, source, which, refined)


def ransac(kind: str, src: np.ndarray, dst: np.ndarray, weights: np.ndarray, groups: np.ndarray, thresh: float,
           n_iter: int = 400, rng: np.random.Generator | None = None, live_groups: np.ndarray | None = None,
           **options) -> tuple[Model | None, np.ndarray]:
    """``ransac_fit`` returning only (model, inlier mask); ``options`` are its keyword-only arguments.

    Changed from the first version: a refit is kept only if the robust score does not drop. The refit
    support of the kinds that version had is unchanged (see ``refit_on``).
    """
    res = ransac_fit(kind, src, dst, weights, groups, thresh, n_iter, rng, live_groups, **options)
    return res.model, res.inliers


def chance_fit(kind: str, src: np.ndarray, dst: np.ndarray, weights: np.ndarray, groups: np.ndarray, thresh: float,
               n_iter: int = 400, rng: np.random.Generator | None = None, live_groups: np.ndarray | None = None,
               **options) -> RansacResult:
    """What the same fit finds when nothing corresponds: the live positions are dealt out again, every live
    region taking the place of another one, and ``ransac_fit`` is run on that.

    The reference layout, the live layout, the weights and the number of candidates per region are all
    kept; only which live region sits where is destroyed. The score (and the inlier count) of the result is
    therefore the support a model gets by chance in this very problem: a minimal sample always fits itself,
    and when ten times more reference parts than live regions crowd the same volume, some of them land
    near a live region under any model. A fitted model means something only if it clearly beats this.

    ``dst`` must be the position of the live region ``live_groups`` names (the same for every
    correspondence of that region). Hypotheses are not passed on: they are not fitted to the data.
    """
    rng = rng or np.random.default_rng(0)
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    options.pop("hypotheses", None)
    if live_groups is None or not len(dst):
        return RansacResult(None, np.zeros(len(src), bool), np.zeros(0, int), 0.0)
    _, first, inv = np.unique(live_groups, return_index=True, return_inverse=True)
    m = len(first)
    if m < 2:
        return RansacResult(None, np.zeros(len(src), bool), np.zeros(0, int), 0.0)
    order = rng.permutation(m)
    moved = np.empty(m, int)
    moved[order] = np.roll(order, 1)  # one cycle through all regions: none keeps its own position
    return ransac_fit(kind, src, dst[first][moved][np.ravel(inv)], weights, groups, thresh, n_iter, rng, live_groups,
                      **options)


def one_to_one_inliers(model: Model, src: np.ndarray, dst: np.ndarray, weights: np.ndarray, groups: np.ndarray,
                       thresh: float, live_groups: np.ndarray | None = None) -> np.ndarray:
    """Indices of the one-to-one inliers of ``model``: the support the robust score is summed over."""
    r = np.linalg.norm(model(np.asarray(src, float)) - np.asarray(dst, float), axis=1) if len(src) else np.zeros(0)
    return _one_to_one(r < thresh, np.asarray(weights, float), groups, live_groups, r, thresh)


def _one_to_one(inl, weights, groups, live_groups, r, thresh) -> np.ndarray:
    """Greedy one-to-one inlier set: best weight x closeness first, at most one inlier per reference region
    and (when live regions are given) per live region."""
    sel = []
    used_g, used_l = set(), set()
    order = np.argsort(-np.asarray(weights) * (1.0 - np.minimum(r / thresh, 1.0)), kind="stable")
    for i in order:
        if not inl[i] or groups[i] in used_g:
            continue
        if live_groups is not None and live_groups[i] in used_l:
            continue
        used_g.add(groups[i])
        if live_groups is not None:
            used_l.add(live_groups[i])
        sel.append(i)
    return np.array(sorted(sel), int)


def _one_per_group(inl: np.ndarray, weights: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The best-weighted inlier of each reference region (the first version's refit support)."""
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
