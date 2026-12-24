"""Place authored anchors on the live instance from a match result (Section 5.3).

The anchor offset is applied in the matched part's frame: the normalised part-box offset recorded at
authoring time is re-expanded with the *live* part's extents, measured in reference-aligned axes,
and the result is snapped onto the live part so content sits on its surface.

A part without a segment is placed where the geometric model predicts it (``source: "geometry"``). The
confidence of that guess is the measured hit rate of such placements (``MatchConfig.fallback_hit_rate``),
not the matcher's probability that the part is not visible; that probability is reported separately as
``p_not_visible``. The two were one number at first, and the runtime showed "78%" on a guess 10 cm off.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..geometry import part_box
from ..io.cameras import Camera
from .matching import MatchResult
from .regions import RegionSet


@dataclass
class Placement:
    anchor_id: str
    ref_part: int
    region: int  # index into the live RegionSet, -1 if none
    region_id: int | None  # label id in the live label map
    uv: list | None
    xyz: list | None
    confidence: float  # probability that this placement is right: the match probability, or the fallback hit rate
    source: str  # "match" | "geometry" | "none" ("dense" when made by transfer.dense)
    candidates: list[dict] = field(default_factory=list)
    p_not_visible: float | None = None  # matcher's probability that the part is not visible in this frame
    model_source: str | None = None  # where the geometric model came from: "ransac" | "canonical" | "none"

    def to_dict(self) -> dict:
        return asdict(self)

    def has_position(self) -> bool:
        """Whether anything was placed: a pixel, a 3D point or both."""
        return self.uv is not None or self.xyz is not None

    def needs_confirmation(self, threshold: float) -> bool:
        """Whether a display should ask the user to confirm this placement before going on.

        A placement that is not a matched segment (a geometry fallback, a dense spot match) is a guess
        whatever number it carries, so it always asks; a match asks when its confidence is below
        ``threshold`` (``StudyConfig.confirm_threshold``). Nothing placed means nothing to confirm.
        """
        return self.has_position() and (self.source != "match" or float(self.confidence) < threshold)

    def display_candidates(self, tol_m: float = 1e-3, tol_px: float = 0.5) -> list[dict]:
        """The alternatives a display can offer: the placement itself first, flagged ``placed``, then the rest.

        ``candidates`` keeps the matcher's order, and its first entry is not always the placement: a fallback
        has no entry of its own at all, and the one-to-one assignment can give a part its second choice. A
        display that pins its marker on the first entry then shows a spot the system did not choose. Entries
        without a position ("not visible") are left out, because nothing can be drawn for them. The
        placement's own entry is the one on its region, else the one at its position; when there is none, an
        entry is made from the placement, with its confidence as ``prob``. Copies are returned.
        """
        cands = [dict(c) for c in self.candidates if c.get("uv") is not None or c.get("xyz") is not None]
        if not self.has_position():
            return cands
        own = None
        if self.region >= 0:
            own = next((i for i, c in enumerate(cands) if c.get("region") == self.region), None)
        if own is None:
            own = next((i for i, c in enumerate(cands) if self._at(c, tol_m, tol_px)), None)
        if own is None:
            first = {"region": self.region, "region_id": self.region_id, "prob": float(self.confidence),
                     "uv": self.uv, "xyz": self.xyz}
        else:
            first = cands.pop(own)
        first["placed"] = True
        return [first] + cands

    def _at(self, cand: dict, tol_m: float, tol_px: float) -> bool:
        """Whether a candidate lies at the placement: compared in 3D when both have it, else in the image."""
        if self.xyz is not None and cand.get("xyz") is not None:
            return bool(np.linalg.norm(np.asarray(self.xyz, float) - np.asarray(cand["xyz"], float)) <= tol_m)
        if self.uv is not None and cand.get("uv") is not None:
            return bool(np.linalg.norm(np.asarray(self.uv, float) - np.asarray(cand["uv"], float)) <= tol_px)
        return False


def _nearest(points: np.ndarray, target: np.ndarray) -> np.ndarray:
    i = int(np.argmin(np.sum((points - target) ** 2, axis=1)))
    return points[i]


def anchor_offset_vector(ref: RegionSet, r: int, offset) -> np.ndarray:
    return np.asarray(offset, float) * ref.half_extents[r]


def position_on_region(ref: RegionSet, live: RegionSet, res: MatchResult, r: int, a: int, offset,
                       camera: Camera | None = None, depth: np.ndarray | None = None) -> tuple[list | None, list | None]:
    model = res.model
    delta = anchor_offset_vector(ref, r, offset)
    if live.space == "3d":
        P = live.points[a]
        if model is not None and model.M.shape == (3, 3):
            inv = model.inverse()
            Q = inv(P)
            c, h = part_box(Q)
            X = model(c + np.asarray(offset, float) * h)
        else:
            X = live.centroids[a]
        X = _nearest(P, X) if len(P) else X
        uv = camera.project(X[None])[0][0].tolist() if camera is not None else None
        return uv, X.tolist()
    pix = live.pixels[a]
    target = live.centroids[a].copy()
    if model is not None and model.M.shape == (2, 3):
        h = ref.half_extents[r]
        proj = np.mean([np.linalg.norm(model.linear(np.eye(3)[i] * h[i])) for i in range(3)]) * 2.0
        ratio = float(np.clip(live.sizes[a] / max(proj, 1e-6), 0.5, 2.0))
        target = target + model.linear(delta) * ratio
    uv = _nearest(pix, target)
    xyz = None
    if depth is not None and camera is not None:
        d = depth[int(uv[1]), int(uv[0])]
        if np.isfinite(d) and d > 0:
            xyz = camera.unproject(uv[None], np.array([d]))[0].tolist()
    return uv.tolist(), xyz


def unmatched_confidence(res: MatchResult, r: int, source: str) -> float:
    """Confidence of a placement that has no matched segment ("geometry" or "none").

    hit_rate mode: a geometry fallback gets the measured hit rate of fallbacks, and nothing placed gets 0.
    not_visible mode reproduces the first version, which reported the probability of "not visible".
    """
    mode = res.config.fallback_confidence
    if mode == "not_visible":
        return float(res.confidence[r])
    if mode != "hit_rate":
        raise ValueError(f"fallback_confidence must be 'hit_rate' or 'not_visible', not {mode!r}")
    return float(res.config.fallback_hit_rate) if source == "geometry" else 0.0


def place_anchors(anchors: list[dict], ref: RegionSet, live: RegionSet, res: MatchResult, camera: Camera | None = None,
                  depth: np.ndarray | None = None, n_candidates: int = 3) -> list[Placement]:
    """One placement per anchor. ``candidates`` keeps the matcher's order (by probability, "not visible"
    included): for a fallback its first entry is not the placement, so a display must not pin on it."""
    out = []
    for an in anchors:
        r = ref.index(an["part_id"])
        a = int(res.assigned[r])
        extra = {"p_not_visible": float(res.p_not_visible[r]), "model_source": res.model_source}
        cands = []
        for c in res.candidates[r][: n_candidates + 1]:
            if c.live < 0:
                cands.append({"region": -1, "region_id": None, "prob": c.prob, "uv": None, "xyz": None})
                continue
            uv, xyz = position_on_region(ref, live, res, r, c.live, an["offset"], camera, depth)
            cands.append({"region": c.live, "region_id": int(live.ids[c.live]), "prob": c.prob, "uv": uv, "xyz": xyz})
        if a >= 0:
            uv, xyz = position_on_region(ref, live, res, r, a, an["offset"], camera, depth)
            out.append(Placement(an["id"], r, a, int(live.ids[a]), uv, xyz, float(res.confidence[r]), "match", cands,
                                 **extra))
        elif res.model is not None and ref.box_centers is not None:
            Xr = ref.box_centers[r] + anchor_offset_vector(ref, r, an["offset"])
            pred = res.model(Xr[None])[0]
            conf = unmatched_confidence(res, r, "geometry")
            if live.space == "3d":
                uv = camera.project(pred[None])[0][0].tolist() if camera is not None else None
                out.append(Placement(an["id"], r, -1, None, uv, pred.tolist(), conf, "geometry", cands, **extra))
            else:
                out.append(Placement(an["id"], r, -1, None, pred.tolist(), None, conf, "geometry", cands, **extra))
        else:
            out.append(Placement(an["id"], r, -1, None, None, None, unmatched_confidence(res, r, "none"), "none", cands,
                                 **extra))
    return out
