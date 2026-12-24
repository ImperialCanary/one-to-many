"""Anchoring-error taxonomy (contribution C1).

    correct    content on the target part, within tolerance of the authored spot
    geometric  content on the target part but offset beyond tolerance, or floating off the object
               on no part at all -- positional error, the only kind a tracker could make
    semantic   content on a *plausible* wrong part: another instance of the same concept (left vs
               right pedal, second vs first button -- SOCO's repeated-part confusion) or a part
               adjacent to the target in the part graph
    gross      content on an implausible part: different concept and not adjacent
    missing    the system placed nothing

The same classifier is used to score the transfer pipeline (Section 7) and to verify that injected
errors in the studies are of the intended class (Section 5.5), so the two stay consistent.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class ErrorClass(str, Enum):
    CORRECT = "correct"
    GEOMETRIC = "geometric"
    SEMANTIC = "semantic"
    GROSS = "gross"
    MISSING = "missing"


ERROR_CLASSES = [c.value for c in ErrorClass if c != ErrorClass.MISSING]


@dataclass
class TargetTruth:
    """What we must know about the physical target instance to classify a placement."""

    names: list[str]
    concepts: list[str]
    adjacency: np.ndarray  # (P,P) bool
    points: list[np.ndarray] | None = None  # per-part surface samples (object frame), for 3D lookup

    @property
    def n(self) -> int:
        return len(self.names)

    def same_concept(self, a: int, b: int) -> bool:
        return a != b and bool(self.concepts[a]) and self.concepts[a] == self.concepts[b]

    def adjacent(self, a: int, b: int) -> bool:
        return a != b and bool(self.adjacency[a, b])

    def plausible_confusers(self, target: int) -> list[int]:
        return [b for b in range(self.n) if b != target and (self.same_concept(target, b) or self.adjacent(target, b))]

    def implausible(self, target: int) -> list[int]:
        bad = set(self.plausible_confusers(target)) | {target}
        return [b for b in range(self.n) if b not in bad]

    def index(self, name: str) -> int | None:
        try:
            return self.names.index(name)
        except ValueError:
            return None

    @staticmethod
    def from_web_partmap(web: dict, min_strength: float = 0.0) -> "TargetTruth":
        P = len(web["parts"])
        A = np.zeros((P, P), bool)
        for a, b, s in web["edges"]:
            if s >= min_strength:
                A[a, b] = A[b, a] = True
        pts = None
        if "points" in web:
            pts = [np.asarray(web["points"].get(str(p["id"]), []), float).reshape(-1, 3) for p in web["parts"]]
        return TargetTruth([p["name"] for p in web["parts"]], [p.get("concept", "") for p in web["parts"]], A, pts)


@dataclass
class Tolerances:
    correct_m: float = 0.03  # 3D: within 3 cm of the authored spot on the right part
    correct_frac: float = 0.06  # 2D: fraction of the object's projected diagonal
    near_mult: float = 3.0  # (kept for config compatibility; off-object placements are always geometric)
    lookup_m: float = 0.02  # 3D: a placement belongs to the nearest part within this distance
    lookup_px: int = 3  # 2D: search radius when the placed pixel is background
    # parts (by name) on which a placement is correct anywhere: no distance test (the evaluation's --anywhere-on)
    anywhere_parts: tuple = ()

    def limit(self, part_name, default: float) -> float:
        """The distance limit of a step on this part: none at all where anywhere on the part is right."""
        return float("inf") if part_name in self.anywhere_parts else default


@dataclass
class Classification:
    error_class: ErrorClass
    landed_part: int | None
    distance: float
    semantic_kind: str | None = None  # "repeated" | "neighbor"
    geometric_kind: str | None = None  # "on_part" | "off_object"

    def to_dict(self) -> dict:
        return {"error_class": self.error_class.value, "landed_part": self.landed_part, "distance": self.distance,
                "semantic_kind": self.semantic_kind, "geometric_kind": self.geometric_kind}


def classify(target: int, landed: int | None, distance: float, tol: float, truth: TargetTruth,
             near_mult: float = 3.0, placed: bool = True) -> Classification:
    if not placed or not np.isfinite(distance):
        return Classification(ErrorClass.MISSING, None, float("nan"))
    if landed == target:
        if distance <= tol:
            return Classification(ErrorClass.CORRECT, landed, distance)
        return Classification(ErrorClass.GEOMETRIC, landed, distance, geometric_kind="on_part")
    if landed is None:  # floating off the object: a positional error, however far
        return Classification(ErrorClass.GEOMETRIC, None, distance, geometric_kind="off_object")
    if truth.same_concept(target, landed):
        return Classification(ErrorClass.SEMANTIC, landed, distance, "repeated")
    if truth.adjacent(target, landed):
        return Classification(ErrorClass.SEMANTIC, landed, distance, "neighbor")
    return Classification(ErrorClass.GROSS, landed, distance)


def landed_part_2d(gt_labels: np.ndarray, uv, radius: int = 3) -> int | None:
    """Part under a pixel (gt_labels: 0 = background, k+1 = part k); nearest part within radius."""
    H, W = gt_labels.shape
    u, v = int(np.floor(uv[0])), int(np.floor(uv[1]))
    if not (0 <= u < W and 0 <= v < H):
        return None
    if gt_labels[v, u] > 0:
        return int(gt_labels[v, u]) - 1
    y0, y1, x0, x1 = max(0, v - radius), min(H, v + radius + 1), max(0, u - radius), min(W, u + radius + 1)
    win = gt_labels[y0:y1, x0:x1]
    ys, xs = np.nonzero(win > 0)
    if len(ys) == 0:
        return None
    d = (ys + y0 - v) ** 2 + (xs + x0 - u) ** 2
    i = int(np.argmin(d))
    return int(win[ys[i], xs[i]]) - 1


def landed_part_3d(truth: TargetTruth, xyz, max_dist: float = 0.02) -> int | None:
    """Part owning the surface sample nearest to a 3D placement (None if none within max_dist)."""
    if truth.points is None:
        raise ValueError("3D lookup needs per-part points")
    tree = getattr(truth, "_tree", None)
    if tree is None:
        from scipy.spatial import cKDTree

        pts = [P for P in truth.points if len(P)]
        labels = np.concatenate([np.full(len(P), i) for i, P in enumerate(truth.points) if len(P)]) if pts else np.zeros(0, int)
        tree = (cKDTree(np.concatenate(pts)) if pts else None, labels)
        truth._tree = tree  # cached on the instance
    kd, labels = tree
    if kd is None:
        return None
    d, i = kd.query(np.asarray(xyz, float), k=1, distance_upper_bound=max_dist)
    return int(labels[i]) if np.isfinite(d) else None
