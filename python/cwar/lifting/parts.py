"""Part maps: 3D part regions of a splat with frames, descriptors and an adjacency graph."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..util import dump_json, load_json


@dataclass
class Part:
    id: int
    name: str = ""
    concept: str = ""
    label: str = ""
    n_gaussians: int = 0
    centroid: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    box_center: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    box_half: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    obb_center: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    obb_axes: list = field(default_factory=lambda: np.eye(3).tolist())  # rows are axes
    obb_half: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    n_views: int = 0
    color: list = field(default_factory=lambda: [0.5, 0.5, 0.5])
    gt: dict | None = None

    @property
    def display(self) -> str:
        return self.label or self.name.replace("_", " ") or f"part {self.id}"

    @property
    def size(self) -> float:
        return float(2.0 * np.linalg.norm(self.box_half))


def distinct_colors(n: int, seed: int = 3) -> np.ndarray:
    import colorsys

    rng = np.random.default_rng(seed)
    hues = (np.arange(n) * 0.618033988749895 + rng.uniform()) % 1.0
    return np.array([colorsys.hsv_to_rgb(h, 0.65, 0.95) for h in hues])


@dataclass
class PartMap:
    parts: list[Part]
    gaussian_part: np.ndarray  # (N,) int32, -1 = unassigned
    adjacency: np.ndarray  # (P,P) float32 contact strength in [0,1]
    contact: np.ndarray  # (P,P) int32 raw contact counts
    descriptors: np.ndarray  # (P,D) float32 L2-normalised
    view_descriptors: list[np.ndarray] = field(default_factory=list)  # per part (V_p, D)
    view_weights: list[np.ndarray] = field(default_factory=list)  # per part (V_p,)
    gaussian_features: np.ndarray | None = None  # (N,d) float16 (PCA space), optional
    feature: dict = field(default_factory=dict)  # extractor info, pca_mean/pca_basis kept in npz
    pca_mean: np.ndarray | None = None
    pca_basis: np.ndarray | None = None
    object_frame: np.ndarray = field(default_factory=lambda: np.eye(4))
    meta: dict = field(default_factory=dict)
    # Merge evidence from the per-view masks (see lifting.merge.comembership_evidence for the exact terms).
    # Optional: part maps lifted before it existed, and hand-built ones, have None. All symmetric, zero diagonal.
    comembership: np.ndarray | None = None  # (P,P) float32 share of co-observed views where one mask holds most of both
    coobserved: np.ndarray | None = None  # (P,P) int32 views in which both parts are seen, at least one of them well
    coseparated: np.ndarray | None = None  # (P,P) int32 co-observed views in which the masks keep the two parts apart

    # ----------------------------------------------------------------- queries
    @property
    def n_parts(self) -> int:
        return len(self.parts)

    def part(self, pid: int) -> Part:
        return self.parts[pid]

    def by_name(self, name: str) -> Part | None:
        for p in self.parts:
            if p.name == name:
                return p
        return None

    def members(self, pid: int) -> np.ndarray:
        return np.nonzero(self.gaussian_part == pid)[0]

    def adjacent(self, a: int, b: int, min_strength: float = 0.0) -> bool:
        return a != b and self.contact[a, b] > 0 and self.adjacency[a, b] > min_strength

    def neighbors(self, a: int) -> list[int]:
        return [int(b) for b in np.nonzero(self.contact[a] > 0)[0] if b != a]

    def similarity(self) -> np.ndarray:
        d = self.descriptors
        return d @ d.T

    def siblings(self, pid: int, tau: float = 0.85, size_ratio: float = 2.0) -> list[int]:
        """Parts that look like `pid` (repeated-part candidates): descriptor cosine >= tau, similar size."""
        S = self.similarity()
        s0 = max(self.parts[pid].size, 1e-6)
        out = []
        for q in range(self.n_parts):
            if q == pid:
                continue
            r = max(self.parts[q].size, 1e-6) / s0
            if S[pid, q] >= tau and 1.0 / size_ratio <= r <= size_ratio:
                out.append(q)
        return out

    def hop_distance(self, a: int, b: int) -> int:
        """Shortest path length in the adjacency graph (large if disconnected)."""
        if a == b:
            return 0
        seen = {a}
        frontier = [a]
        d = 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in self.neighbors(u):
                    if v == b:
                        return d
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        return 99

    # ----------------------------------------------------------------- persistence
    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        P = self.n_parts
        edges = [[a, b, float(self.adjacency[a, b]), int(self.contact[a, b])]
                 for a in range(P) for b in range(a + 1, P) if self.contact[a, b] > 0]
        dump_json({"format": "cw-partmap", "version": 1, "n_gaussians": int(len(self.gaussian_part)),
                   "parts": [asdict(p) for p in self.parts], "edges": edges, "feature": self.feature,
                   "object_frame": np.asarray(self.object_frame).tolist(), "meta": self.meta},
                  folder / "partmap.json")
        vd = [v for v in self.view_descriptors if len(v)]
        arrays = dict(gaussian_part=self.gaussian_part.astype(np.int32), descriptors=self.descriptors.astype(np.float32),
                      contact=self.contact.astype(np.int32), adjacency=self.adjacency.astype(np.float32))
        if vd:
            arrays["view_desc"] = np.concatenate(vd).astype(np.float16)
            arrays["view_desc_part"] = np.concatenate([np.full(len(v), i, np.int32) for i, v in enumerate(self.view_descriptors) if len(v)])
            arrays["view_desc_weight"] = np.concatenate([w for w in self.view_weights if len(w)]).astype(np.float32)
        if self.gaussian_features is not None:
            arrays["gaussian_features"] = self.gaussian_features.astype(np.float16)
        if self.pca_mean is not None:
            arrays["pca_mean"] = self.pca_mean.astype(np.float32)
            arrays["pca_basis"] = self.pca_basis.astype(np.float32)
        if self.comembership is not None and self.coobserved is not None:
            arrays["comembership"] = np.asarray(self.comembership, np.float32)
            arrays["coobserved"] = np.asarray(self.coobserved, np.int32)
            if self.coseparated is not None:
                arrays["coseparated"] = np.asarray(self.coseparated, np.int32)
        np.savez_compressed(folder / "partmap.npz", **arrays)
        return folder

    @staticmethod
    def load(folder: str | Path) -> "PartMap":
        folder = Path(folder)
        js = load_json(folder / "partmap.json")
        z = np.load(folder / "partmap.npz")
        parts = [Part(**p) for p in js["parts"]]
        P = len(parts)
        vds: list[np.ndarray] = [np.zeros((0, z["descriptors"].shape[1]), np.float32) for _ in range(P)]
        vws: list[np.ndarray] = [np.zeros(0, np.float32) for _ in range(P)]
        if "view_desc" in z:
            vdp = z["view_desc_part"]
            for i in range(P):
                m = vdp == i
                vds[i] = z["view_desc"][m].astype(np.float32)
                vws[i] = z["view_desc_weight"][m]
        return PartMap(parts=parts, gaussian_part=z["gaussian_part"], adjacency=z["adjacency"], contact=z["contact"],
                       descriptors=z["descriptors"], view_descriptors=vds, view_weights=vws,
                       gaussian_features=z["gaussian_features"] if "gaussian_features" in z else None,
                       feature=js.get("feature", {}), pca_mean=z["pca_mean"] if "pca_mean" in z else None,
                       pca_basis=z["pca_basis"] if "pca_basis" in z else None,
                       object_frame=np.asarray(js.get("object_frame", np.eye(4).tolist())), meta=js.get("meta", {}),
                       comembership=z["comembership"] if "comembership" in z else None,
                       coobserved=z["coobserved"] if "coobserved" in z else None,
                       coseparated=z["coseparated"] if "coseparated" in z else None)

    def to_web(self) -> dict:
        """What the WebXR runtime needs: frames, names, adjacency (no descriptors)."""
        P = self.n_parts
        return {
            "format": "cw-partmap-web", "version": 1,
            "parts": [{"id": p.id, "name": p.name, "concept": p.concept, "label": p.display, "n": p.n_gaussians,
                       "centroid": p.centroid, "box_center": p.box_center, "box_half": p.box_half,
                       "obb_center": p.obb_center, "obb_axes": p.obb_axes, "obb_half": p.obb_half,
                       "color": p.color} for p in self.parts],
            "edges": [[a, b, float(self.adjacency[a, b])] for a in range(P) for b in range(a + 1, P) if self.contact[a, b] > 0],
            "object_frame": np.asarray(self.object_frame).tolist(),
        }
