"""Baselines for cross-instance anchor transfer (Section 5.3).

* SingleFrameNN   -- frame-based authoring status quo: the author annotated one reference frame;
                     each anchor is transferred by nearest-neighbour search of its DINOv2 feature.
* BoxOffsets      -- category detector + fixed offsets: anchors are stored as normalised coordinates
                     in the object's bounding box and re-applied to the live object's box.
* ManualReanchor  -- a person re-places every anchor: ground truth plus pointing noise, at a time cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..io.cameras import Camera
from .placement import Placement


def _conf_from_sim(s: float) -> float:
    return float(np.clip((s - 0.2) / 0.6, 0.0, 1.0))


@dataclass
class RefFrame:
    camera: Camera
    dense: torch.Tensor  # (H,W,D)
    depth: np.ndarray  # (H,W) z-depth (nan = background)
    fg: np.ndarray  # (H,W) bool object mask


def choose_reference_frame(cams: list[Camera], depths: list[np.ndarray], anchors_xyz: list[np.ndarray],
                           tol: float = 0.03) -> int:
    """The single frame an author would annotate: the one in which the most anchors are visible."""
    best, best_n = 0, -1
    for i, (cam, dep) in enumerate(zip(cams, depths)):
        n = sum(_visible(cam, dep, X, tol) is not None for X in anchors_xyz)
        if n > best_n:
            best, best_n = i, n
    return best


def _visible(cam: Camera, depth: np.ndarray, X: np.ndarray, tol: float) -> np.ndarray | None:
    uv, z = cam.project(np.asarray(X, float)[None])
    u, v = uv[0]
    if z[0] <= 0 or not (0 <= u < cam.width and 0 <= v < cam.height):
        return None
    d = depth[int(v), int(u)]
    if not np.isfinite(d) or abs(d - z[0]) > tol * max(z[0], 1e-6) + 0.01:
        return None
    return uv[0]


class SingleFrameNN:
    def __init__(self, ref: RefFrame, anchors: list[dict], tol: float = 0.03) -> None:
        self.ref = ref
        self.feats = {}
        for a in anchors:
            uv = _visible(ref.camera, ref.depth, np.asarray(a["position"]), tol)
            if uv is None:
                continue
            self.feats[a["id"]] = (ref.dense[int(uv[1]), int(uv[0])].float(), uv)

    def place(self, anchors: list[dict], live_dense: torch.Tensor, roi: np.ndarray | None = None) -> list[Placement]:
        H, W, D = live_dense.shape
        flat = live_dense.reshape(-1, D).float()
        out = []
        for a in anchors:
            if a["id"] not in self.feats:
                out.append(Placement(a["id"], a["part_id"], -1, None, None, None, 0.0, "none"))
                continue
            f, _ = self.feats[a["id"]]
            sim = (flat @ f.to(flat.device)).reshape(H, W)
            if roi is not None:
                sim = torch.where(torch.as_tensor(roi, device=sim.device), sim, torch.full_like(sim, -2.0))
            i = int(torch.argmax(sim))
            v, u = divmod(i, W)
            out.append(Placement(a["id"], a["part_id"], -1, None, [u + 0.5, v + 0.5], None,
                                 _conf_from_sim(float(sim.reshape(-1)[i])), "nn"))
        return out


def bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


class BoxOffsets:
    def __init__(self, ref: RefFrame, anchors: list[dict]) -> None:
        self.box = bbox(ref.fg)
        self.coords = {}
        if self.box is None:
            return
        x0, y0, x1, y1 = self.box
        for a in anchors:
            uv, z = ref.camera.project(np.asarray(a["position"], float)[None])
            if z[0] <= 0:
                continue
            self.coords[a["id"]] = ((uv[0, 0] - x0) / (x1 - x0), (uv[0, 1] - y0) / (y1 - y0))

    def place(self, anchors: list[dict], live_fg: np.ndarray) -> list[Placement]:
        box = bbox(live_fg)
        out = []
        for a in anchors:
            if box is None or a["id"] not in self.coords:
                out.append(Placement(a["id"], a["part_id"], -1, None, None, None, 0.0, "none"))
                continue
            x0, y0, x1, y1 = box
            cu, cv = self.coords[a["id"]]
            out.append(Placement(a["id"], a["part_id"], -1, None, [x0 + cu * (x1 - x0), y0 + cv * (y1 - y0)], None, 0.5, "box"))
        return out


def category_foreground(live_labels: np.ndarray, live_ids: np.ndarray, appearance: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """A DINOv2 stand-in for a category detector: segments that resemble any reference part."""
    good = live_ids[appearance.max(0) >= tau] if appearance.size else np.zeros(0, int)
    return np.isin(live_labels, good)


class ManualReanchor:
    def __init__(self, sigma_px: float = 4.0, sigma_m: float = 0.01, seconds_per_anchor: float = 8.0, seed: int = 0) -> None:
        self.sigma_px, self.sigma_m, self.seconds = sigma_px, sigma_m, seconds_per_anchor
        self.rng = np.random.default_rng(seed)

    def place(self, anchor_id: str, part_id: int, gt_uv=None, gt_xyz=None) -> Placement:
        uv = None if gt_uv is None else (np.asarray(gt_uv, float) + self.rng.normal(0, self.sigma_px, 2)).tolist()
        xyz = None if gt_xyz is None else (np.asarray(gt_xyz, float) + self.rng.normal(0, self.sigma_m, 3)).tolist()
        return Placement(anchor_id, part_id, -1, None, uv, xyz, 1.0, "manual")
