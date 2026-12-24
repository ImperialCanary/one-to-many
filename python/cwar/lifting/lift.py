"""Training-free lifting of 2D part masks and dense features into per-Gaussian part identities.

Pipeline (one rasterizer pass per view, then purely 3D bookkeeping):

1. **Votes.** For each training view, aggregate the one-hot mask signal through the blending weights,
   v[i, m] = sum_p w_i(p) [label(p) = m] (the FlashSplat-style closed form). A Gaussian is *observed*
   in the view if the peak transmittance in front of it is high (occluded Gaussians leak a sliver of
   weight onto the occluder's pixels and must not inherit its label), and takes mask m if m holds
   most of the labelled part of its footprint.
2. **Association.** Masks carry arbitrary per-view ids. Views are processed along a camera tour; a
   mask joins the existing 3D group that owns most of its Gaussians' vote weight, or starts a new
   group (cf. Gaga). Votes accumulate per Gaussian and group.
3. **Split check.** An early SAM mask that merged two parts creates one group for both, and later
   masks of either part join it. Such a group is consistently divided between two masks across
   views; it is cut along the leading singular vector of that split pattern.
4. **Cleanup and refinement.** Per-Gaussian argmax with a purity threshold, spatial connected
   components, removal of tiny parts, kNN label propagation, then a re-vote of every view's masks
   against the current partition.
5. **Descriptors and graph.** Multi-view part descriptors by mask-pooling dense features inside each
   part's *rendered* footprint; object-aligned boxes and PCA OBBs; contact-based adjacency graph.
6. **Merge evidence.** For every pair of final parts, in how many views one mask held both and in how many
   the masks kept them apart (see ``lifting.merge.comembership_evidence``). It is only recorded with the part
   map: the partition does not depend on it. Real scans come out over-split, and this lets the pieces be
   merged later without lifting again.

Why mask-level association: evidence between neighbouring Gaussians across a part junction is
biased -- junction pixels are often unlabelled when two parts are segmented apart, but covered when
SAM merges them -- so purely local agreement statistics fuse parts. Whole-mask overlaps do not have
this bias. ``association="masks"`` (3D-IoU mask graph) is kept as an alternative.

This replaces the optimisation in Gaussian Grouping / Feature 3DGS with closed-form aggregation (as in
FlashSplat and LUDVIG), so lifting takes under a minute and needs no differentiable rasterizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..gs.model import GaussianCloud
from ..gs.raster import Rasterizer, one_hot_signal
from ..io.cameras import Camera
from ..perception.features import upsample
from ..util import log
from .merge import comembership_evidence, contact_counts, contact_strength, part_geometry
from .parts import Part, PartMap, distinct_colors


@dataclass
class LiftConfig:
    min_vis_weight: float = 0.02
    min_visibility: float = 0.2  # peak transmittance in front of a Gaussian; below this it is occluded
    min_purity: float = 0.6  # share of the labelled footprint weight that must fall in one mask
    min_labelled: float = 0.3  # share of the footprint weight that must fall on labelled pixels
    association: str = "greedy"  # "greedy" (default) | "masks" (3D-IoU mask graph)
    assoc_overlap: float = 0.5
    mask_iou: float = 0.55  # masks association: link two masks of different views at this IoU
    min_covisible: float = 0.3  # masks association: share of each mask labelled in the other view
    split: bool = True
    split_min_share: float = 0.25  # the second mask must hold this share of a part's labelled Gaussians
    split_min_views: int = 4
    split_min_frac: float = 0.4  # ... in at least this share of the views that observe the part
    split_consistency: float = 0.85
    final_purity: float = 0.4
    min_votes: float = 0.3
    min_part_gaussians: int = 25
    min_part_views: int = 2
    min_view_pixels: int = 12
    knn: int = 8
    cc_radius_factor: float = 4.0
    refine_iters: int = 1
    gaussian_feature_dim: int = 32
    adjacency_radius_factor: float = 3.0
    min_contact: int = 3
    max_view_descriptors: int = 12
    # merge evidence: a part is seen in a view with this many observed Gaussians, and well seen with this share
    # of its ever-observed Gaussians too; a mask holds a well-seen part if it labels more than
    # `comember_majority` of those, and keeps another part apart if it labels less than `comember_apart` of it
    comember_min_gaussians: int = 8
    comember_min_frac: float = 0.2
    comember_majority: float = 0.5
    comember_apart: float = 0.2


@dataclass
class View:
    camera: Camera
    labels: np.ndarray  # (H,W) int, 0 = unlabeled
    feat_grid: torch.Tensor | None = None  # (h,w,D) L2-normalised; kept on CPU as float16
    name: str = ""


@dataclass
class LiftResult:
    partmap: PartMap
    stats: dict = field(default_factory=dict)


def camera_tour(cams: list[Camera]) -> list[int]:
    """Greedy nearest-neighbour ordering of camera centres (consecutive views overlap most)."""
    if not cams:
        return []
    C = np.stack([c.center for c in cams])
    left = set(range(1, len(cams)))
    order = [0]
    while left:
        last = C[order[-1]]
        nxt = min(left, key=lambda j: float(np.sum((C[j] - last) ** 2)))
        order.append(nxt)
        left.remove(nxt)
    return order


def fit_pca(grids: list[torch.Tensor], dim: int, max_samples: int = 40000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = torch.cat([g.reshape(-1, g.shape[-1]).float() for g in grids]).cpu().numpy()
    if len(X) > max_samples:
        X = X[rng.choice(len(X), max_samples, replace=False)]
    mean = X.mean(0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean.astype(np.float32), vt[:dim].T.astype(np.float32)


def _mask_groups(lab: np.ndarray):
    """Yield (mask id, member indices) for one view's per-Gaussian labels."""
    sel = np.nonzero(lab > 0)[0]
    if len(sel) == 0:
        return
    srt = sel[np.argsort(lab[sel], kind="stable")]
    ids, starts = np.unique(lab[srt], return_index=True)
    ends = np.append(starts[1:], len(srt))
    for m, a, b in zip(ids, starts, ends):
        yield int(m), srt[a:b]


class Lifter:
    def __init__(self, g: GaussianCloud, cfg: LiftConfig | None = None, device: str | None = None) -> None:
        self.g = g
        self.cfg = cfg or LiftConfig()
        self.ras = Rasterizer(g, device=device)
        self.device = self.ras.device
        self.opacity = g.opacities()
        self._tree = cKDTree(g.means)
        d, _ = self._tree.query(g.means, k=2)
        self.spacing = float(np.median(d[:, 1])) if g.n > 1 else 0.01

    # ----------------------------------------------------------------- 1. votes
    def votes(self, views: list[View], pca: tuple[np.ndarray, np.ndarray] | None):
        """Per-view labels (K,N): -1 not observed, 0 observed but unlabelled, m > 0 mask id."""
        cfg = self.cfg
        K, N = len(views), self.g.n
        labels = np.full((K, N), -1, np.int16)
        strength = np.zeros((K, N), np.float32)
        feat_sum = feat_w = pm = pb = None
        if pca is not None:
            pm = torch.as_tensor(pca[0], device=self.device)
            pb = torch.as_tensor(pca[1], device=self.device)
            feat_sum = torch.zeros(N, pb.shape[1], device=self.device)
            feat_w = torch.zeros(N, device=self.device)
        for k, v in enumerate(views):
            cam = v.camera
            M = int(v.labels.max())
            sig = one_hot_signal(v.labels, M, device=self.device)
            if pca is not None and v.feat_grid is not None:
                dense = upsample(v.feat_grid.to(self.device), (cam.height, cam.width)).reshape(-1, pb.shape[0])
                sig = torch.cat([sig, (dense - pm) @ pb], dim=1)
            out = self.ras.render(cam, color=False, signal=sig)
            agg, wsum = out.agg, out.weight_sum
            vis = (wsum > cfg.min_vis_weight) & (out.visibility() >= cfg.min_visibility)
            if M > 0:
                s, am = agg[:, :M].max(dim=1)
                labelled = agg[:, :M].sum(dim=1)
                ok = vis & (labelled >= cfg.min_labelled * wsum) & (s >= cfg.min_purity * labelled)
                lab = torch.where(ok, am + 1, torch.zeros_like(am))
                lab = torch.where(vis, lab, torch.full_like(lab, -1))
                labels[k] = lab.cpu().numpy().astype(np.int16)
                strength[k] = torch.where(ok, s, torch.zeros_like(s)).cpu().numpy()
            else:
                labels[k] = np.where(vis.cpu().numpy(), 0, -1)
            if feat_sum is not None and v.feat_grid is not None:
                feat_sum += agg[:, M:]
                feat_w += wsum
        feats = None
        if feat_sum is not None:
            fw = feat_w.cpu().numpy()
            feats = (feat_sum / feat_w.clamp(min=1e-6)[:, None]).cpu().numpy()
            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
            feats[fw <= 1e-6] = 0
        return labels, strength, feats

    # ----------------------------------------------------------------- 2. association
    def associate(self, labels: np.ndarray, strength: np.ndarray, order: list[int]) -> np.ndarray:
        cfg = self.cfg
        N = labels.shape[1]
        cap = 64
        V = np.zeros((N, cap), np.float32)
        G = 0
        z = np.full(N, -1, np.int64)
        for k in order:
            lab = labels[k].astype(np.int64)
            st = strength[k]
            touched = []
            for _, S in _mask_groups(lab):
                w = st[S]
                tot = float(w.sum())
                if tot <= 0:
                    continue
                zs = z[S]
                has = zs >= 0
                target = -1
                if has.any():
                    ov = np.bincount(zs[has], weights=w[has], minlength=G) / tot
                    gbest = int(np.argmax(ov))
                    if ov[gbest] >= cfg.assoc_overlap:
                        target = gbest
                if target < 0:
                    if G == cap:
                        cap *= 2
                        V2 = np.zeros((N, cap), np.float32)
                        V2[:, :G] = V
                        V = V2
                    target = G
                    G += 1
                V[S, target] += w
                touched.append(S)
            if touched:
                sel = np.concatenate(touched)
                z[sel] = np.argmax(V[sel, :G], axis=1)
        return V[:, :G]

    def mask_graph_votes(self, labels: np.ndarray, strength: np.ndarray) -> np.ndarray:
        """Alternative association: link masks of different views whose Gaussian sets, restricted to
        Gaussians labelled in both views, reach ``mask_iou``; vote per Gaussian over mask clusters."""
        cfg = self.cfg
        K, N = labels.shape
        rows, cols, wts, mview = [], [], [], []
        off = 0
        for k in range(K):
            lab = labels[k]
            sel = np.nonzero(lab > 0)[0]
            if len(sel) == 0:
                continue
            uniq, inv = np.unique(lab[sel], return_inverse=True)
            rows.append(off + inv)
            cols.append(sel)
            wts.append(strength[k, sel])
            mview.extend([k] * len(uniq))
            off += len(uniq)
        if off == 0:
            return np.zeros((N, 0), np.float32)
        rows, cols, wts = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
        mview = np.asarray(mview)
        S = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(off, N))
        SV = (S @ csr_matrix((labels > 0).astype(np.float32)).T).toarray()
        size = np.asarray(S.sum(1)).ravel()
        I = (S @ S.T).tocoo()
        a, b, inter = I.row, I.col, I.data
        keep = (a < b) & (mview[a] != mview[b])
        a, b, inter = a[keep], b[keep], inter[keep]
        ca, cb = SV[a, mview[b]], SV[b, mview[a]]
        iou = inter / np.maximum(ca + cb - inter, 1e-9)
        covis = np.minimum(ca / np.maximum(size[a], 1), cb / np.maximum(size[b], 1))
        link = (iou >= cfg.mask_iou) & (covis >= cfg.min_covisible)
        A = coo_matrix((np.ones(int(link.sum())), (a[link], b[link])), shape=(off, off))
        ncl, cl = connected_components(A, directed=False)
        V = np.zeros((N, ncl), np.float32)
        np.add.at(V, (cols, cl[rows]), wts)
        return V

    def _assign(self, V: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if V.shape[1] == 0:
            return np.full(V.shape[0], -1, np.int64)
        tot = V.sum(1)
        best = V.max(1)
        z = np.argmax(V, axis=1)
        z[(tot < cfg.min_votes) | (best < cfg.final_purity * np.maximum(tot, 1e-9))] = -1
        return z

    # ----------------------------------------------------------------- 3. split check
    def split_merged(self, z: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, int]:
        cfg = self.cfg
        z = z.copy()
        nxt = int(z.max()) + 1 if (z >= 0).any() else 0
        n_split = 0
        for p in range(nxt):
            mem = np.nonzero(z == p)[0]
            n = len(mem)
            if n < 2 * cfg.min_part_gaussians:
                continue
            L = labels[:, mem]
            rows, observed = [], 0
            for k in range(L.shape[0]):
                lk = L[k]
                lm = lk > 0
                if lm.sum() < max(cfg.min_part_gaussians, 0.2 * n):
                    continue
                observed += 1
                ids, cnt = np.unique(lk[lm], return_counts=True)
                if len(ids) < 2:
                    continue
                o = np.argsort(-cnt)
                if cnt[o[1]] < cfg.split_min_share * lm.sum():
                    continue
                row = np.zeros(n)
                row[lk == ids[o[0]]] = 1.0
                row[lk == ids[o[1]]] = -1.0
                rows.append(row)
            if len(rows) < cfg.split_min_views or len(rows) < cfg.split_min_frac * max(observed, 1):
                continue
            Smat = np.asarray(rows)
            _, _, vt = np.linalg.svd(Smat, full_matrices=False)
            u = vt[0]
            side = u > 0
            if side.sum() < cfg.min_part_gaussians or (~side).sum() < cfg.min_part_gaussians:
                continue
            # each split view must agree with the bipartition (up to its arbitrary sign)
            agree = []
            for row in Smat:
                nz = row != 0
                if nz.sum() == 0:
                    continue
                a = np.mean((row[nz] > 0) == side[nz])
                agree.append(max(a, 1 - a))
            if np.mean(agree) < cfg.split_consistency:
                continue
            z[mem[side]] = nxt
            nxt += 1
            n_split += 1
        return z, n_split

    # ----------------------------------------------------------------- 4. cleanup / refinement
    def _knn(self):
        if not hasattr(self, "_knn_cache"):
            d, j = self._tree.query(self.g.means, k=self.cfg.knn + 1)
            self._knn_cache = (d[:, 1:], j[:, 1:])
        return self._knn_cache

    def cleanup(self, z: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        N = len(z)
        d, j = self._knn()
        r = cfg.cc_radius_factor * self.spacing
        rows = np.repeat(np.arange(N), j.shape[1])
        cols = j.ravel()
        ok = (d.ravel() < r) & (z[rows] >= 0) & (z[rows] == z[cols])
        A = coo_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(N, N))
        _, comp = connected_components(A, directed=False)
        comp = np.where(z >= 0, comp, -1)
        ids, counts = np.unique(comp[comp >= 0], return_counts=True)
        big = ids[counts >= cfg.min_part_gaussians]
        lut = {int(c): i for i, c in enumerate(big)}
        z2 = np.array([lut.get(int(c), -1) for c in comp], np.int64) if N else comp
        for _ in range(4):  # propagate labels to unassigned Gaussians from labelled neighbours
            un = np.nonzero(z2 < 0)[0]
            if len(un) == 0:
                break
            nb = z2[j[un]]
            near = d[un] < 2.5 * r
            changed = False
            for row, i in enumerate(un):
                cand = nb[row][(nb[row] >= 0) & near[row]]
                if len(cand):
                    z2[i] = np.bincount(cand).argmax()
                    changed = True
            if not changed:
                break
        ids, counts = np.unique(z2[z2 >= 0], return_counts=True)
        order = ids[np.argsort(-counts, kind="stable")]
        lut = np.full(int(z2.max()) + 2 if len(z2) else 1, -1, np.int64)
        lut[order] = np.arange(len(order))
        return np.where(z2 >= 0, lut[np.maximum(z2, 0)], -1)

    def revote(self, labels: np.ndarray, strength: np.ndarray, z: np.ndarray, min_overlap: float = 0.3) -> np.ndarray:
        P = int(z.max()) + 1 if (z >= 0).any() else 0
        V = np.zeros((len(z), max(P, 1)), np.float32)
        for k in range(labels.shape[0]):
            st = strength[k]
            for _, S in _mask_groups(labels[k].astype(np.int64)):
                w = st[S]
                tot = float(w.sum())
                zs = z[S]
                has = zs >= 0
                if tot <= 0 or not has.any():
                    continue
                ov = np.bincount(zs[has], weights=w[has], minlength=P) / tot
                p = int(np.argmax(ov))
                if ov[p] >= min_overlap:
                    V[S, p] += w
        return self._assign(V[:, :P])

    # ----------------------------------------------------------------- 5. parts
    def adjacency(self, z: np.ndarray, P: int) -> np.ndarray:
        cfg = self.cfg
        return contact_counts(self.g.means, self.opacity, z, P, cfg.adjacency_radius_factor * self.spacing, cfg.min_contact)

    def merge_evidence(self, z: np.ndarray, labels: np.ndarray, P: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(comembership, coobserved, coseparated) of the parts in `z` under the voted per-view labels."""
        return comembership_evidence(labels, z, P, **self.evidence_settings())

    def evidence_settings(self) -> dict:
        """The settings of ``merge_evidence``, as stored in ``meta["merge_evidence"]`` next to the arrays."""
        cfg = self.cfg
        return {"min_gaussians": cfg.comember_min_gaussians, "min_frac": cfg.comember_min_frac,
                "majority": cfg.comember_majority, "apart": cfg.comember_apart}

    def build_parts(self, z: np.ndarray, views: list[View], feats: np.ndarray | None, feature_info: dict, pca) -> PartMap:
        cfg = self.cfg
        g = self.g
        P = int(z.max()) + 1 if (z >= 0).any() else 0
        colors = distinct_colors(P)
        parts: list[Part] = []
        for p in range(P):
            idx = np.nonzero(z == p)[0]
            parts.append(Part(id=p, n_gaussians=int(len(idx)), color=colors[p].tolist(),
                              **part_geometry(g.means[idx], self.opacity[idx])))
        # multi-view descriptors from rendered part footprints
        D = None
        vdesc: list[list[np.ndarray]] = [[] for _ in range(P)]
        vwts: list[list[float]] = [[] for _ in range(P)]
        nviews = np.zeros(P, np.int64)
        for v in views:
            lab = self.ras.render_labels(v.camera, z, P, min_alpha=0.5)
            ids, counts = np.unique(lab[lab >= 0], return_counts=True)
            okp = ids[counts >= cfg.min_view_pixels]
            nviews[okp] += 1
            if v.feat_grid is None or len(okp) == 0:
                continue
            dense = upsample(v.feat_grid.to(self.device), (v.camera.height, v.camera.width))
            D = dense.shape[-1]
            flat = dense.reshape(-1, D)
            labt = torch.as_tensor(lab.reshape(-1), device=self.device)
            for p, cnt in zip(ids, counts):
                if cnt < cfg.min_view_pixels:
                    continue
                f = flat[labt == int(p)].mean(0)
                vdesc[p].append(torch.nn.functional.normalize(f, dim=0).cpu().numpy())
                vwts[p].append(float(cnt))
        for p in range(P):
            parts[p].n_views = int(nviews[p])
        if D is None:
            D = feats.shape[1] if feats is not None else 1
        descs = np.zeros((P, D), np.float32)
        view_descriptors, view_weights = [], []
        for p in range(P):
            if vdesc[p]:
                A = np.stack(vdesc[p])
                w = np.asarray(vwts[p])
                keep = np.argsort(-w)[: cfg.max_view_descriptors]
                A, w = A[keep], w[keep]
                m = (np.sqrt(w)[:, None] * A).sum(0)
                descs[p] = m / max(np.linalg.norm(m), 1e-9)
                view_descriptors.append(A.astype(np.float32))
                view_weights.append(w.astype(np.float32))
            else:
                view_descriptors.append(np.zeros((0, D), np.float32))
                view_weights.append(np.zeros(0, np.float32))
        C = self.adjacency(z, P)
        strength = contact_strength(C, np.array([pp.n_gaussians for pp in parts], float))
        return PartMap(parts=parts, gaussian_part=z.astype(np.int32), adjacency=strength,
                       contact=C, descriptors=descs, view_descriptors=view_descriptors, view_weights=view_weights,
                       gaussian_features=None if feats is None else feats.astype(np.float16), feature=feature_info,
                       pca_mean=None if pca is None else pca[0], pca_basis=None if pca is None else pca[1])

    # ----------------------------------------------------------------- driver
    def run(self, views: list[View], feature_info: dict | None = None) -> LiftResult:
        cfg = self.cfg
        grids = [v.feat_grid for v in views if v.feat_grid is not None]
        pca = fit_pca(grids, cfg.gaussian_feature_dim) if grids and cfg.gaussian_feature_dim > 0 else None
        labels, strength, feats = self.votes(views, pca)
        if cfg.association == "masks":
            V = self.mask_graph_votes(labels, strength)
        else:
            V = self.associate(labels, strength, camera_tour([v.camera for v in views]))
        n_groups = V.shape[1]
        z = self.cleanup(self._assign(V))
        n_split = 0
        for _ in range(cfg.refine_iters):
            if cfg.split:
                z, ns = self.split_merged(z, labels)
                n_split += ns
                z = self.cleanup(z)
            z = self.cleanup(self.revote(labels, strength, z))
        pm = self.build_parts(z, views, feats, feature_info or {}, pca)
        bad = [p.id for p in pm.parts if p.n_views < cfg.min_part_views]  # never visible enough to trust
        if bad:
            z = self.cleanup(np.where(np.isin(z, bad), -1, z))
            pm = self.build_parts(z, views, feats, feature_info or {}, pca)
        pm.comembership, pm.coobserved, pm.coseparated = self.merge_evidence(pm.gaussian_part, labels, pm.n_parts)
        stats = {"n_views": len(views), "n_groups_initial": int(n_groups), "n_split": int(n_split), "n_parts": pm.n_parts,
                 "assigned_fraction": float((pm.gaussian_part >= 0).mean()) if len(pm.gaussian_part) else 0.0,
                 "observed_labelled_fraction": float((labels > 0).sum() / max((labels >= 0).sum(), 1)),
                 "spacing": self.spacing, "association": cfg.association,
                 # what a later merge needs to rebuild the contact graph the same way
                 "adjacency_radius": cfg.adjacency_radius_factor * self.spacing, "min_contact": cfg.min_contact}
        log.info("lifting: %d views, %d groups, %d splits -> %d parts, %.1f%% Gaussians assigned", len(views), n_groups,
                 n_split, pm.n_parts, 100 * stats["assigned_fraction"])
        pm.meta["lifting"] = stats
        pm.meta["merge_evidence"] = self.evidence_settings()
        return LiftResult(partmap=pm, stats=stats)


def match_to_ground_truth(pm: PartMap, gt_part: np.ndarray, gt_table: list[dict], min_iou: float = 0.2,
                          observable: set[int] | None = None) -> dict:
    """Name lifted parts after the ground-truth part they best overlap (synthetic data) and score lifting."""
    from math import comb

    z = pm.gaussian_part
    P, Q = pm.n_parts, len(gt_table)
    inter = np.zeros((P, Q), np.int64)
    ok = (z >= 0) & (gt_part >= 0)
    np.add.at(inter, (z[ok], gt_part[ok]), 1)
    size_p = np.bincount(z[z >= 0], minlength=P)
    size_q = np.bincount(gt_part[gt_part >= 0], minlength=Q)
    iou = inter / np.maximum(size_p[:, None] + size_q[None, :] - inter, 1)
    best_for_gt = iou.argmax(0) if P else np.zeros(Q, int)
    for p in range(P):
        q = int(iou[p].argmax()) if Q else -1
        if q < 0:
            continue
        pm.parts[p].gt = {"id": q, "name": gt_table[q]["name"], "concept": gt_table[q]["concept"], "iou": float(iou[p, q])}
        if iou[p, q] >= min_iou and best_for_gt[q] == p:
            pm.parts[p].name = gt_table[q]["name"]
            pm.parts[p].concept = gt_table[q]["concept"]
            pm.parts[p].label = gt_table[q].get("label", gt_table[q]["name"])
    best_iou = iou.max(0) if P else np.zeros(Q)
    obs = sorted(observable) if observable is not None else list(range(Q))
    mask = gt_part >= 0
    a = np.where(z[mask] >= 0, z[mask], P)  # unassigned as its own cluster
    cont = np.zeros((P + 1, Q), np.int64)
    np.add.at(cont, (a, gt_part[mask]), 1)
    n = int(mask.sum())
    sum_ij = sum(comb(int(x), 2) for x in cont.ravel())
    sum_a = sum(comb(int(x), 2) for x in cont.sum(1))
    sum_b = sum(comb(int(x), 2) for x in cont.sum(0))
    expected = sum_a * sum_b / max(comb(n, 2), 1)
    ari = (sum_ij - expected) / max(0.5 * (sum_a + sum_b) - expected, 1e-9)
    report = {"mean_best_iou": float(best_iou[obs].mean()) if obs else 0.0, "n_observable": len(obs),
              "per_part_best_iou": {gt_table[q]["name"]: float(best_iou[q]) for q in range(Q)},
              "ari": float(ari), "n_lifted": P, "n_gt": Q, "n_named": int(sum(1 for p in pm.parts if p.name))}
    pm.meta["gt_eval"] = report
    return report
