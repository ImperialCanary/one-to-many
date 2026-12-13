"""Geometry shared by authoring, transfer, injection and evaluation.

Part-box anchor frame
---------------------
An anchor is stored as (part identity, normalised offset, content). The offset is expressed in the
part's *object-aligned* box: origin at the box centre, axes = the object's axes, unit = the box
half-extent along each axis. A point p on part P has offset o = (p - c_P) / h_P, and the inverse
is p = c_P + o * h_P. Because the unit is the part's own size, the same offset lands on the
analogous spot of a differently proportioned part on another instance -- the seatpost clamp lever
of a small bike maps to the lever of a large one -- which is what cross-instance transfer needs.
The point is then snapped to the nearest surface sample of the part so content sits on the part.
"""
from __future__ import annotations

import numpy as np


def part_box(points: np.ndarray, weights: np.ndarray | None = None,
             q: tuple[float, float] = (0.02, 0.98)) -> tuple[np.ndarray, np.ndarray]:
    """Robust object-aligned box (centre, half-extent) of a point set."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(3), np.full(3, 1e-3)
    if len(pts) < 8:
        lo, hi = pts.min(0), pts.max(0)
    else:
        lo, hi = np.quantile(pts, q[0], axis=0), np.quantile(pts, q[1], axis=0)
    c = 0.5 * (lo + hi)
    h = np.maximum(0.5 * (hi - lo), 1e-3)
    return c, h


def offset_to_point(center: np.ndarray, half: np.ndarray, offset: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    """Map a normalised part-box offset to a point. R rotates the object axes into the target frame."""
    local = np.asarray(offset, float) * np.asarray(half, float)
    if R is not None:
        local = np.asarray(R, float) @ local
    return np.asarray(center, float) + local


def point_to_offset(center: np.ndarray, half: np.ndarray, p: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    d = np.asarray(p, float) - np.asarray(center, float)
    if R is not None:
        d = np.asarray(R, float).T @ d
    return d / np.maximum(np.asarray(half, float), 1e-6)


def snap_to_points(p: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, int]:
    pts = np.asarray(points, float).reshape(-1, 3)
    i = int(np.argmin(np.sum((pts - np.asarray(p, float)) ** 2, axis=1)))
    return pts[i].copy(), i


def kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None,
           with_scale: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares R, t (and scale s) with dst ~ s * R @ src + t (Umeyama 1991)."""
    src = np.asarray(src, float).reshape(-1, 3)
    dst = np.asarray(dst, float).reshape(-1, 3)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / max(w.sum(), 1e-12)
    mu_s, mu_d = w @ src, w @ dst
    xs, xd = src - mu_s, dst - mu_d
    cov = (xd * w[:, None]).T @ xs
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = U @ D @ Vt
    s = 1.0
    if with_scale:
        var_s = float(w @ np.sum(xs ** 2, axis=1))
        s = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    t = mu_d - s * R @ mu_s
    return R, t, s


def rigid_matrix(R: np.ndarray, t: np.ndarray, s: float = 1.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R, float)
    T[:3, 3] = t
    return T


def apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return X @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def random_tangent(normal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = np.asarray(normal, float)
    n = n / max(np.linalg.norm(n), 1e-12)
    v = rng.normal(size=3)
    v -= v.dot(n) * n
    return v / max(np.linalg.norm(v), 1e-12)
