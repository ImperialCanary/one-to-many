"""Place authored anchors on the live instance from a match result (Section 5.3).

The anchor offset is applied in the matched part's frame: the normalised part-box offset recorded at
authoring time is re-expanded with the *live* part's extents, measured in reference-aligned axes,
and the result is snapped onto the live part so content sits on its surface.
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
    confidence: float
    source: str  # "match" | "geometry" | "none"
    candidates: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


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


def place_anchors(anchors: list[dict], ref: RegionSet, live: RegionSet, res: MatchResult, camera: Camera | None = None,
                  depth: np.ndarray | None = None, n_candidates: int = 3) -> list[Placement]:
    out = []
    for an in anchors:
        r = ref.index(an["part_id"])
        a = int(res.assigned[r])
        cands = []
        for c in res.candidates[r][: n_candidates + 1]:
            if c.live < 0:
                cands.append({"region": -1, "region_id": None, "prob": c.prob, "uv": None, "xyz": None})
                continue
            uv, xyz = position_on_region(ref, live, res, r, c.live, an["offset"], camera, depth)
            cands.append({"region": c.live, "region_id": int(live.ids[c.live]), "prob": c.prob, "uv": uv, "xyz": xyz})
        if a >= 0:
            uv, xyz = position_on_region(ref, live, res, r, a, an["offset"], camera, depth)
            out.append(Placement(an["id"], r, a, int(live.ids[a]), uv, xyz, float(res.confidence[r]), "match", cands))
        elif res.model is not None and ref.box_centers is not None:
            Xr = ref.box_centers[r] + anchor_offset_vector(ref, r, an["offset"])
            pred = res.model(Xr[None])[0]
            if live.space == "3d":
                uv = camera.project(pred[None])[0][0].tolist() if camera is not None else None
                out.append(Placement(an["id"], r, -1, None, uv, pred.tolist(), float(res.confidence[r]), "geometry", cands))
            else:
                out.append(Placement(an["id"], r, -1, None, pred.tolist(), None, float(res.confidence[r]), "geometry", cands))
        else:
            out.append(Placement(an["id"], r, -1, None, None, None, float(res.confidence[r]), "none", cands))
    return out
