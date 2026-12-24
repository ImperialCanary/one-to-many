"""Region sets: the common currency of matching. Reference parts and live segments both become
regions with a descriptor, a centroid (2D pixels or 3D metres), a size, an adjacency matrix and,
optionally, member points and a mask."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..io.cameras import Camera
from ..lifting.parts import PartMap
from ..perception.features import pool_labels
from ..perception.masks import segment_adjacency


@dataclass
class RegionSet:
    ids: np.ndarray  # (R,) region ids (part ids, or segment labels in the live label map)
    descriptors: np.ndarray  # (R,D) L2-normalised mean descriptors
    centroids: np.ndarray  # (R,d)
    sizes: np.ndarray  # (R,) characteristic size (pixels for 2D, metres for 3D)
    adjacency: np.ndarray  # (R,R) bool
    space: str  # "2d" | "3d"
    view_descriptors: list[np.ndarray] | None = None  # per region (V,D), reference parts only
    points: list[np.ndarray] | None = None  # per region member points in `space` coordinates
    centroids3d: np.ndarray | None = None  # live: 3D centroids from depth, when available
    points3d: list[np.ndarray] | None = None  # live: back-projected pixels, when depth is available
    pixels: list[np.ndarray] | None = None  # live: (n,2) pixel centres of each segment
    labels: np.ndarray | None = None  # live: (H,W) label map whose values are `ids`
    names: list[str] = field(default_factory=list)
    half_extents: np.ndarray | None = None  # reference: (R,3) object-aligned part-box half extents
    box_centers: np.ndarray | None = None  # reference: (R,3) part-box centres

    def __len__(self) -> int:
        return len(self.ids)

    def index(self, rid: int) -> int:
        return int(np.nonzero(self.ids == rid)[0][0])

    def object_scale(self) -> float:
        c = self.centroids
        if len(c) < 2:
            return float(self.sizes.max()) if len(self.sizes) else 1.0
        return float(2.0 * np.median(np.linalg.norm(c - np.median(c, axis=0), axis=1)) + np.median(self.sizes))


def reference_regions(pm: PartMap, means: np.ndarray | None = None, max_points: int = 400, seed: int = 0) -> RegionSet:
    """Reference part map -> 3D regions (centroids at part-box centres, in the splat frame)."""
    rng = np.random.default_rng(seed)
    P = pm.n_parts
    pts = None
    if means is not None:
        pts = []
        for p in range(P):
            m = means[pm.gaussian_part == p]
            if len(m) > max_points:
                m = m[rng.choice(len(m), max_points, replace=False)]
            pts.append(m.astype(np.float64))
    return RegionSet(
        ids=np.arange(P), descriptors=pm.descriptors.astype(np.float32),
        centroids=np.array([p.box_center for p in pm.parts], float).reshape(P, 3),
        sizes=np.array([p.size for p in pm.parts], float), adjacency=pm.contact > 0, space="3d",
        view_descriptors=[v if len(v) else pm.descriptors[i:i + 1] for i, v in enumerate(pm.view_descriptors)]
        if pm.view_descriptors else None,
        points=pts, names=[p.name or f"part{p.id}" for p in pm.parts],
        half_extents=np.array([p.box_half for p in pm.parts], float).reshape(P, 3),
        box_centers=np.array([p.box_center for p in pm.parts], float).reshape(P, 3))


def live_regions(labels: np.ndarray, dense: torch.Tensor, camera: Camera | None = None, depth: np.ndarray | None = None,
                 min_area: int = 20, use_3d: bool = False) -> RegionSet:
    """Segments of a live frame -> regions with pooled descriptors, 2D (or 3D) centroids and adjacency.

    labels: (H,W) 0 = unlabelled, k = segment k. dense: (H,W,D) features. depth: z-depth in metres.
    use_3d puts centroids in world coordinates (needs camera + depth).

    A frame in which nothing was segmented, asked for in 3D with a camera and a depth map, comes back as an
    empty 3D set (space "3d", centroids (0,3)), not as an empty 2D one: the matcher has to tell "a 3D frame
    without regions", which still has a canonical model of last resort, from a frame without depth.
    """
    lab = np.asarray(labels)
    n = int(lab.max()) if lab.size else 0
    desc, counts = pool_labels(dense, lab, n)
    ids = np.nonzero(counts >= min_area)[0] + 1
    A_full = segment_adjacency(lab, n) > 0
    H, W = lab.shape
    cent2, sizes2, pix = [], [], []
    cent3, pts3 = [], []
    for i in ids:
        ys, xs = np.nonzero(lab == i)
        px = np.stack([xs + 0.5, ys + 0.5], 1)
        pix.append(px)
        cent2.append(px.mean(0))
        sizes2.append(np.sqrt(len(xs)))
        if depth is not None and camera is not None:
            d = depth[ys, xs]
            ok = np.isfinite(d) & (d > 0)
            X = camera.unproject(px[ok], d[ok]) if ok.any() else np.zeros((0, 3))
            pts3.append(X)
            cent3.append(np.median(X, axis=0) if len(X) else np.full(3, np.nan))
    sel = ids - 1
    adj = A_full[np.ix_(sel, sel)] if len(sel) else np.zeros((0, 0), bool)
    rs = RegionSet(ids=ids, descriptors=desc[sel].astype(np.float32), centroids=np.array(cent2).reshape(-1, 2),
                   sizes=np.array(sizes2, float), adjacency=adj, space="2d", pixels=pix, labels=lab,
                   names=[f"seg{i}" for i in ids])
    if pts3:
        rs.centroids3d = np.array(cent3).reshape(-1, 3)
        rs.points3d = pts3
        if use_3d:
            ok = np.all(np.isfinite(rs.centroids3d), axis=1)
            rs = _subset(rs, ok)
            rs.space = "3d"
            rs.centroids = rs.centroids3d.copy()
            rs.points = rs.points3d
            rs.sizes = np.array([_extent(p) for p in rs.points3d], float)
    elif use_3d and depth is not None and camera is not None and not len(ids):
        rs.space, rs.centroids, rs.points = "3d", np.zeros((0, 3)), []
        rs.centroids3d, rs.points3d = np.zeros((0, 3)), []
    return rs


def _extent(P: np.ndarray) -> float:
    if len(P) < 4:
        return 0.01
    lo, hi = np.quantile(P, 0.05, axis=0), np.quantile(P, 0.95, axis=0)
    return float(np.linalg.norm(hi - lo))


def _subset(rs: RegionSet, keep: np.ndarray) -> RegionSet:
    idx = np.nonzero(keep)[0]
    pick = lambda lst: [lst[i] for i in idx] if lst is not None else None  # noqa: E731
    return RegionSet(ids=rs.ids[idx], descriptors=rs.descriptors[idx], centroids=rs.centroids[idx], sizes=rs.sizes[idx],
                     adjacency=rs.adjacency[np.ix_(idx, idx)], space=rs.space, view_descriptors=pick(rs.view_descriptors),
                     points=pick(rs.points), centroids3d=None if rs.centroids3d is None else rs.centroids3d[idx],
                     points3d=pick(rs.points3d), pixels=pick(rs.pixels), labels=rs.labels,
                     names=[rs.names[i] for i in idx] if rs.names else [])
