"""Error-injection harness (Section 5.5).

The studies manipulate anchoring quality directly: on chosen steps the displayed anchor is offset by
a calibrated distance, moved to an adjacent plausible part, or moved to an implausible part. The
magnitudes, the semantic sub-type mix, the confidence shown and the rank of the true part among the
displayed candidates all come from an error profile (measured with ``cwar eval`` or the literature
default), so the studies see the error mix the pipeline actually produces.

Every manipulation is checked with the same taxonomy that scores the pipeline: an injected "semantic"
error is re-classified as semantic on the target's ground truth before it enters a plan.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors.profile import ErrorProfile
from ..errors.taxonomy import TargetTruth, Tolerances, classify
from ..geometry import offset_to_point, random_tangent, snap_to_points
from ..util import load_json

KINDS = ("correct", "geo_small", "geo_large", "geometric", "semantic", "gross")
KIND_CLASS = {"correct": "correct", "geo_small": "geometric", "geo_large": "geometric", "geometric": "geometric",
              "semantic": "semantic", "gross": "gross"}
RUNNER_UP_MAX = 0.9  # a listed alternative's probability is at most this fraction of the displayed part's


@dataclass
class TargetMap:
    """The physical target instance as the runtime knows it (exported ground-truth part map)."""

    web: dict

    def __post_init__(self) -> None:
        self.truth = TargetTruth.from_web_partmap(self.web)
        self.parts = self.web["parts"]
        self.centers = np.array([p["box_center"] for p in self.parts], float).reshape(-1, 3)
        self.halves = np.array([p["box_half"] for p in self.parts], float).reshape(-1, 3)
        self.points = self.truth.points or [np.zeros((0, 3)) for _ in self.parts]
        self.names = [p["name"] for p in self.parts]
        # the right spot of each task step on this instance, by step number counted from 0 (``export_web``
        # writes them for a target that has any: generated for a procedural object, marked by hand on a real one)
        self.task: str | None = self.web.get("task") or None
        self.spots: dict[int, dict] = {}
        for s in self.web.get("spots") or []:
            pid, pos = s.get("part_id"), s.get("position")
            if isinstance(s.get("step"), int) and isinstance(pid, int) and 0 <= pid < len(self.parts) \
                    and pos is not None and len(pos) == 3:
                self.spots[s["step"]] = s

    @staticmethod
    def load(path) -> "TargetMap":
        return TargetMap(load_json(path))

    def part_id(self, name: str) -> int | None:
        return self.names.index(name) if name in self.names else None

    def spot(self, step: int) -> dict | None:
        """The marked spot of task step ``step`` (counted from 0): {"step", "part", "part_id", "position"},
        or None when the step has none on this instance (its part is missing, or it is not marked yet)."""
        return self.spots.get(step)

    def anchor_truth(self, anchor: dict, task: str | None = None) -> tuple[int | None, np.ndarray | None, str | None]:
        """What a placement of a guidance anchor is scored against: (target part id, right position, source).

        "spot": the anchor's package and this target name the same task (``task`` is the package's) and the
        anchor's step has a marked spot. That is the right place by definition, also where the two machines
        lay their parts out differently. Anchors count steps from 1 (``content.step``), spots from 0.
        "offset": otherwise, when this target has a part with the anchor's ``part_name``, the anchor's box
        offset on that part (``anchor_point``): a derived point, 0.3 to 3.7 cm from the hand-marked spots on
        the first real target (docs/real-capture-improvements.md, "Scoring points").
        (None, None, None): neither exists, and the placement cannot be scored.
        """
        step = (anchor.get("content") or {}).get("step")
        if task and task == self.task and isinstance(step, int):
            s = self.spot(step - 1)
            if s is not None:
                return int(s["part_id"]), np.asarray(s["position"], float), "spot"
        name = anchor.get("part_name")
        pid = self.part_id(name) if name else None  # an unnamed reference part has no counterpart by name
        if pid is not None and anchor.get("offset") is not None:
            return pid, self.anchor_point(pid, anchor["offset"]), "offset"
        return None, None, None

    def anchor_point(self, pid: int, offset) -> np.ndarray:
        p = offset_to_point(self.centers[pid], self.halves[pid], offset)
        if len(self.points[pid]):
            p, _ = snap_to_points(p, self.points[pid])
        return p

    def landed(self, xyz, max_dist: float) -> int | None:
        best, bd = None, max_dist
        for i, P in enumerate(self.points):
            if len(P):
                d = float(np.sqrt(np.min(np.sum((P - xyz) ** 2, axis=1))))
                if d < bd:
                    best, bd = i, d
        return best

    def surface_normal(self, pid: int, at: np.ndarray, radius: float = 0.03) -> np.ndarray:
        P = self.points[pid]
        near = P[np.sum((P - at) ** 2, axis=1) < radius ** 2] if len(P) else P
        if len(near) < 5:
            near = P
        if len(near) < 3:
            return np.array([0.0, 1.0, 0.0])
        X = near - near.mean(0)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        n = vt[2]
        out = at - self.centers[pid]
        return n if np.dot(n, out) >= 0 else -n


def _candidate_list(tm: TargetMap, displayed: int, target: int, cls: str, confidence: float, offset, k: int,
                    prof: ErrorProfile, rng) -> list[dict]:
    """Top-k list for the candidate-highlighting technique: displayed part first, then plausible parts,
    with probabilities falling down the list (the runtime treats the order as the ranking).
    When the display is wrong, the true part appears at the profile's empirical rank (or not at all);
    a rank-1 draw is listed at rank 2, because the displayed part always comes first."""
    others = [q for q in tm.truth.plausible_confusers(displayed) if q not in (displayed, target)]
    rng.shuffle(others)
    order = [displayed]
    if cls in ("semantic", "gross"):
        rank = prof.sample_true_rank(rng)
        fill = others[: k - 1]
        if rank is not None and rank <= k:
            fill = fill[: k - 2]
            fill.insert(max(rank, 2) - 2, target)
        order += fill
    else:
        order += [q for q in tm.truth.plausible_confusers(target) if q != target][: k - 1]
    order = order[:k]
    probs = candidate_probs(confidence, len(order))
    return [{"part": int(q), "name": tm.names[q], "prob": float(p), "position": tm.anchor_point(q, offset).tolist()}
            for q, p in zip(order, probs)]


def candidate_probs(confidence: float, n: int) -> list[float]:
    """Probabilities for a candidate list of n parts, displayed part first.

    The displayed part gets the shown confidence and the alternatives share 90% of the rest, halving
    down the list. At low confidence that split would rank the first alternative above the displayed
    part (below 0.375 with three candidates, below 9/19 ~ 0.47 with two), so whenever the first
    alternative would exceed RUNNER_UP_MAX x confidence, the alternatives are set to exactly that,
    halving down the list. The list therefore always decreases strictly."""
    if n < 2:
        return [float(confidence)]
    rest = 1.0 - confidence
    w = np.array([0.5 ** i for i in range(1, n)], float)
    alt = rest * w / w.sum() * 0.9
    if alt[0] > RUNNER_UP_MAX * confidence:
        alt = RUNNER_UP_MAX * confidence * (w / w[0])  # w / w[0] is exactly 1, 0.5, 0.25, ...
    return [float(confidence)] + [float(p) for p in alt]


def inject(kind: str, target: int, offset, tm: TargetMap, prof: ErrorProfile, rng: np.random.Generator,
           confidence: float, topk: int = 3, tol: Tolerances | None = None, levels: dict | None = None,
           max_tries: int = 60) -> dict:
    tol = tol or Tolerances()
    levels = levels or {"small": "0.5", "large": "0.9"}
    cls = KIND_CLASS[kind]
    true_pos = tm.anchor_point(target, offset)
    displayed, pos, mag, direction, sem_kind = target, true_pos.copy(), 0.0, None, None
    if cls == "geometric":
        if kind == "geometric":  # Study 2: magnitude drawn from the profile's geometric-offset distribution
            q = str(round(float(rng.uniform(0.25, 0.9)), 2))
            mag = prof.offset_magnitude("small", small_q=q)
        else:
            mag = prof.offset_magnitude("small" if kind == "geo_small" else "large", levels["small"], levels["large"])
        mag = max(mag, tol.correct_m * 1.15)
        nrm = tm.surface_normal(target, true_pos)
        ok = False
        for attempt in range(max_tries):
            m = mag * (1.0 if attempt < max_tries // 2 else 0.85)
            d = random_tangent(nrm, rng)
            cand = true_pos + m * d
            landed = tm.landed(cand, tol.lookup_m)
            if landed in (target, None):
                pos, direction, mag, ok = cand, d, m, True
                break
        if not ok:
            raise ValueError(f"no geometric offset of {mag:.3f} m keeps part {tm.names[target]} the nearest part")
    elif cls == "semantic":
        cands = tm.truth.plausible_confusers(target)
        if not cands:
            raise ValueError(f"part {tm.names[target]} has no plausible confuser")
        rep = [q for q in cands if tm.truth.same_concept(target, q)]
        nei = [q for q in cands if q not in rep]
        want = "repeated" if rng.random() < prof.semantic_kinds().get("repeated", 0.5) else "neighbor"
        pool = rep if (want == "repeated" and rep) or not nei else nei
        displayed = int(pool[rng.integers(len(pool))])
        sem_kind = "repeated" if displayed in rep else "neighbor"
        pos = tm.anchor_point(displayed, offset)
    elif cls == "gross":
        cands = tm.truth.implausible(target)
        if not cands:
            raise ValueError(f"part {tm.names[target]} has no implausible alternative")
        dist = np.linalg.norm(tm.centers[cands] - tm.centers[target], axis=1)
        inview = [q for q, d in zip(cands, dist) if 0.06 <= d <= 0.6]
        pool = inview or cands
        displayed = int(pool[rng.integers(len(pool))])
        pos = tm.anchor_point(displayed, offset)
    landed = tm.landed(pos, tol.lookup_m)
    c = classify(target, landed, float(np.linalg.norm(pos - true_pos)), tol.correct_m, tm.truth)
    if c.error_class.value != cls:
        raise ValueError(f"injected {kind} classifies as {c.error_class.value}")
    return {"kind": kind, "error_class": cls, "semantic_kind": sem_kind or c.semantic_kind,
            "target_part": int(target), "target_name": tm.names[target], "displayed_part": int(displayed),
            "displayed_name": tm.names[displayed], "position": pos.tolist(), "true_position": true_pos.tolist(),
            "offset_m": float(np.linalg.norm(pos - true_pos)), "direction": None if direction is None else direction.tolist(),
            "confidence": float(confidence), "verified_class": c.error_class.value,
            "candidates": _candidate_list(tm, displayed, target, cls, confidence, offset, topk, prof, rng)}


def feasible_kinds(target: int, tm: TargetMap) -> set[str]:
    k = {"correct", "geo_small", "geo_large", "geometric"}
    if tm.truth.plausible_confusers(target):
        k.add("semantic")
    if tm.truth.implausible(target):
        k.add("gross")
    return k

