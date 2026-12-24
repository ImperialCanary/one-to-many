"""Merge over-split lifted parts, using how often SAM put two parts in one mask.

On real scans one physical part is lifted as many pieces (a knob as about ten, a drip tray as dozens), because
SAM cuts the same surface differently from view to view and every cut can start a new 3D group. The pieces
compete with each other in the one-to-one matching, so most of them never get a live region.

Evidence (``comembership_evidence``, filled by the Lifter while the per-view masks are at hand). For parts p, q:

* a part is *seen* in a view if enough of its Gaussians are observed there, and *well seen* if those are
  also a fair share of the part;
* a mask *holds* a well-seen part if it labels more than half of the part's observed Gaussians;
* ``coobserved[p, q]``   views in which both are seen and at least one is well seen;
* together               co-observed views in which a mask holds one and labels most of what is seen of the other;
* ``coseparated[p, q]``  co-observed views in which a mask holds one and labels hardly any of the other, or two
  different masks hold the two;
* ``comembership[p, q]`` together / coobserved.

The other co-observed views decide nothing (no mask holds either part, or the holding mask covers a middling
share of the other). They lower ``comembership`` but not the agreement together / (together + separated).

Merging (``merge_groups``) is agglomerative with average linkage over the pairs that have evidence, plus a
veto: two groups are not merged while the masks keep any of their cross pairs apart. So a chain A~B, B~C does
not pull A and C together, and a body in many pieces does not collect the buttons. Hand names are respected:
two different names never end up in one part, and a group with one name keeps it.

``merge_partmap`` rebuilds what the matcher and the app read (boxes, descriptors, contact graph), and
``remap_guidance`` moves authored anchors onto the merged parts without moving them in space.

A merged map has other part ids than the lifted one. Everything that stores part ids (the web export, guidance
packages) must be redone or remapped after a merge, and the server must load the same map the export was made
from; see ``merge_instance``.

The thresholds are untuned on real scans: the scans were not available when this was written. Before a
merged map is used, check the purity of its groups against the hand labels.
"""
from __future__ import annotations

import copy
import hashlib
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import offset_to_point, part_box, point_to_offset
from ..util import dump_json, log
from .parts import Part, PartMap


# ----------------------------------------------------------------------------- evidence
def comembership_evidence(labels: np.ndarray, z: np.ndarray, n_parts: int, min_gaussians: int = 8,
                          min_frac: float = 0.2, majority: float = 0.5,
                          apart: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask co-membership of every pair of parts: (comembership, coobserved, coseparated), each (P,P), symmetric.

    labels: (K,N) per-view Gaussian labels as the Lifter votes them: -1 not observed, 0 observed but
    unlabelled, m > 0 the mask of that view. z: (N,) part of each Gaussian, -1 unassigned.

    In one view:

    * a part is *seen* with at least ``min_gaussians`` observed Gaussians, and *well seen* if those are also
      ``min_frac`` of the Gaussians of the part that any view observes;
    * a mask *holds* a well-seen part if it is the part's largest mask and labels more than ``majority`` of its
      observed Gaussians. A part that is only seen is held by nothing: a corner of a part says which masks
      lie on that corner, not which mask is the part's;
    * the pair is *co-observed* if both are seen and at least one is well seen (with neither well seen, no
      mask can hold either, and the view could decide nothing);
    * *together*: a mask holds one of them and labels more than ``majority`` of the other's observed Gaussians;
    * *separated*: not together, and a mask holds one of them and labels less than ``apart`` of the other's
      observed Gaussians (unlabelled ones count as not labelled by it), or two different masks hold the two.

    ``comembership`` = together / co-observed views, ``coobserved`` and ``coseparated`` are view counts, and
    together + separated <= co-observed. The views in between decide nothing: neither part is held, or the
    holding mask covers a middling share of the other part.

    The second part only needs to be seen, not well seen, because a large body is rarely well seen in the
    close views that give a button its own mask. If those views did not count, the few wide views in which
    one mask swallows the whole front would be all the evidence there is, and it would say "one part".
    Pairs that are never co-observed get 0 everywhere: no evidence is not evidence for a merge.
    """
    labels = np.asarray(labels)
    z = np.asarray(z).astype(np.int64)
    K, P = (labels.shape[0] if labels.ndim == 2 else 0), int(n_parts)
    together = np.zeros((P, P), np.int64)
    separated = np.zeros((P, P), np.int64)
    coobs = np.zeros((P, P), np.int64)
    if P and K:
        assigned = z >= 0
        seen_any = np.zeros(len(z), bool)
        for k in range(K):
            seen_any |= labels[k] >= 0
        need = np.maximum(float(min_gaussians), min_frac * np.bincount(z[assigned & seen_any], minlength=P))
        for k in range(K):
            lab = labels[k].astype(np.int64)
            n_obs = np.bincount(z[assigned & (lab >= 0)], minlength=P)
            seen = n_obs >= max(min_gaussians, 1)
            well = seen & (n_obs >= need)
            if seen.sum() < 2 or not well.any():
                continue
            coobs += seen[:, None] & seen[None, :] & (well[:, None] | well[None, :])
            sel = assigned & (lab > 0)
            if not sel.any():
                continue
            m1 = int(lab.max()) + 1
            cnt = np.bincount(z[sel] * m1 + lab[sel], minlength=P * m1).reshape(P, m1)  # Gaussians of part p in mask m
            top = cnt.argmax(1)  # a part's largest mask; ties go to the smaller mask id
            holder = np.nonzero(well & (cnt[np.arange(P), top] > majority * n_obs))[0]
            if not len(holder):
                continue
            cover = cnt[:, top[holder]].T / np.maximum(n_obs, 1)[None, :]  # (H,P) share of q that p's mask labels
            tog = np.zeros((P, P), bool)
            sep = np.zeros((P, P), bool)
            tog[holder] = seen[None, :] & (cover > majority)
            sep[holder] = seen[None, :] & (cover < apart)
            sep[np.ix_(holder, holder)] |= top[holder][:, None] != top[holder][None, :]
            tog |= tog.T
            together += tog
            separated += (sep | sep.T) & ~tog
    for M in (together, separated, coobs):
        np.fill_diagonal(M, 0)
    share = together / np.maximum(coobs, 1)
    return share.astype(np.float32), coobs.astype(np.int32), separated.astype(np.int32)


def pair_counts(pm: PartMap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(together, separated, coobserved) view counts per pair of parts, as float (P,P) arrays.

    A part map that stores no ``coseparated`` counts every co-observed view that is not "together" as
    separated, which is the cautious reading.
    """
    if pm.comembership is None or pm.coobserved is None:
        raise ValueError("this part map has no co-membership evidence; lift it again, or add the evidence "
                         "to the existing parts with cwar.lifting.merge.add_evidence")
    C = np.asarray(pm.coobserved, float)
    T = np.rint(np.asarray(pm.comembership, float) * C)
    S = np.asarray(pm.coseparated, float) if pm.coseparated is not None else C - T
    return T, S, C


# ----------------------------------------------------------------------------- grouping
@dataclass
class MergeConfig:
    """Thresholds of ``merge_groups``. All of them are untuned on real scans.

    The lifter cuts a group apart when two masks divide it in 40% of the views that observe it
    (``LiftConfig.split_min_frac``). Two halves cut at exactly that rate agree in 60% of their deciding views,
    so ``min_comembership`` has to stay above 0.6, with a margin because the lifter and the evidence do not
    count views in quite the same way; at 0.6 the merge would undo those cuts.
    """
    min_comembership: float = 0.65  # mean agreement together / (together + separated) over the evidenced pairs
    # No evidenced pair across the two groups may agree less than this, whatever the mean says. Without it a
    # body lifted in k pieces outvotes the buttons: each button agrees with all k pieces, so the mean stays high
    # although the buttons never share a mask with each other. None switches the check off.
    min_pair_agreement: float | None = 0.3
    min_view_share: float = 0.25  # mean together / co-observed views: few deciding views among many is not enough
    min_coobserved: int = 3  # deciding views (together + separated) a pair needs to count as evidence at all
    require_contact: bool = True  # only merge parts that touch (the part map's contact graph) or are close:
    # ... closer, box to box, than this many times the smaller part's size. Pieces of a poorly lifted surface
    # are islands that touch nothing; 0 asks for real contact.
    contact_gap: float = 0.5
    max_group_size: int | None = 48  # lifted pieces per merged part: a stop against chaining
    target_parts: int | None = None  # stop once this few parts are left
    names: str = "absorb"  # "absorb": a named part takes in unnamed pieces | "freeze": named parts stay as lifted
    # A named part does not take in an unnamed piece more than this many times its own size (in Gaussians), so
    # that a named button cannot swallow the unnamed body and hand it its name. None switches the check off.
    named_max_ratio: float | None = 10.0
    # View descriptors a merged part keeps (those with the largest footprints), read by ``merge_instance``. The
    # default is the Lifter's own cap (``LiftConfig.max_view_descriptors``): the matcher scores a part by its
    # best view descriptor, so a part that kept every piece's would win more often for no good reason. None
    # keeps them all.
    max_view_descriptors: int | None = 12


def _name_key(p: Part) -> str:
    return p.name or p.label


def _agglomerate(pm: PartMap, cfg: MergeConfig) -> tuple[list[list[int]], list[dict]]:
    """Groups, plus the merges that only the named-size check stopped (for the report)."""
    if cfg.names not in ("absorb", "freeze"):
        raise ValueError(f"unknown name rule {cfg.names!r}")
    P = pm.n_parts
    T, S, C = pair_counts(pm)
    if T.shape != (P, P):
        raise ValueError(f"evidence is {T.shape}, the part map has {P} parts")
    D = T + S
    valid = D >= max(cfg.min_coobserved, 1)
    np.fill_diagonal(valid, False)
    agree = T / np.maximum(D, 1)
    sum_agree = np.where(valid, agree, 0.0)
    low = np.where(valid, agree, np.inf)  # lowest agreement of an evidenced pair across two groups
    sum_share = np.where(valid, T / np.maximum(C, 1), 0.0)
    n_pairs = valid.astype(float)
    views = np.where(valid, D, 0.0)
    touch = np.asarray(pm.contact) > 0
    if cfg.contact_gap > 0 and P:
        c = np.array([p.box_center for p in pm.parts], float).reshape(P, 3)
        h = np.array([p.box_half for p in pm.parts], float).reshape(P, 3)
        gap = np.linalg.norm(np.maximum(np.abs(c[:, None] - c[None, :]) - (h[:, None] + h[None, :]), 0.0), axis=2)
        extent = 2.0 * np.linalg.norm(h, axis=1)
        touch = touch | (gap <= cfg.contact_gap * np.minimum.outer(extent, extent))
    touch = touch.astype(float)
    np.fill_diagonal(touch, 0)
    pieces = np.ones(P, np.int64)
    size = np.array([p.n_gaussians for p in pm.parts], float)
    keys = sorted({_name_key(p) for p in pm.parts} - {""})
    name = np.array([keys.index(_name_key(p)) if _name_key(p) else -1 for p in pm.parts], np.int64)
    named_size = np.where(name >= 0, size, 0.0)  # largest named piece of a group
    big_piece = size.copy()  # largest piece of a group
    alive = np.ones(P, bool)
    members = [[p] for p in range(P)]
    upper = np.triu(np.ones((P, P), bool), 1)

    def candidates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        link = np.divide(sum_agree, n_pairs, out=np.zeros((P, P)), where=n_pairs > 0)
        share = np.divide(sum_share, n_pairs, out=np.zeros((P, P)), where=n_pairs > 0)
        ok = upper & alive[:, None] & alive[None, :] & (n_pairs > 0)
        ok &= (link >= cfg.min_comembership - 1e-9) & (share >= cfg.min_view_share - 1e-9)
        if cfg.min_pair_agreement is not None:
            ok &= low >= cfg.min_pair_agreement - 1e-9
        if cfg.require_contact:
            ok &= touch > 0
        if cfg.max_group_size:
            ok &= (pieces[:, None] + pieces[None, :]) <= cfg.max_group_size
        a, b = name[:, None], name[None, :]
        ok &= (a < 0) | (b < 0) | (a == b)
        if cfg.names == "freeze":
            ok &= (a < 0) & (b < 0)
        guard = np.zeros((P, P), bool)
        if cfg.named_max_ratio is not None:
            r = cfg.named_max_ratio
            guard = ((a >= 0) & (b < 0) & (big_piece[None, :] > r * named_size[:, None])) | \
                    ((b >= 0) & (a < 0) & (big_piece[:, None] > r * named_size[None, :]))
        return ok & ~guard, ok & guard, link

    while P and alive.sum() > max(cfg.target_parts or 1, 1):
        ok, _, link = candidates()
        if not ok.any():
            break
        best = np.where(ok, link, -np.inf)
        top = ok & (best >= best.max() - 1e-12)
        i, j = np.unravel_index(int(np.argmax(np.where(top, views, -1.0))), (P, P))  # ties: most evidence, then lowest ids
        for M in (sum_agree, sum_share, n_pairs, views, touch):
            M[i, :] += M[j, :]
            M[:, i] += M[:, j]
            M[j, :] = 0
            M[:, j] = 0
            M[i, i] = 0
        low[i, :] = np.minimum(low[i, :], low[j, :])
        low[:, i] = low[i, :]
        low[j, :] = low[:, j] = low[i, i] = np.inf
        pieces[i] += pieces[j]
        size[i] += size[j]
        name[i] = max(name[i], name[j])
        named_size[i] = max(named_size[i], named_size[j])
        big_piece[i] = max(big_piece[i], big_piece[j])
        alive[j] = False
        members[i] += members[j]
    blocked = []
    if P:
        _, guarded, link = candidates()
        for i, j in zip(*np.nonzero(guarded)):
            n, u = (i, j) if name[i] >= 0 else (j, i)
            blocked.append({"name": keys[name[n]], "parts": sorted(members[n]), "not_merged": sorted(members[u]),
                            "comembership": float(link[i, j]), "largest_piece": int(big_piece[u]),
                            "named_piece": int(named_size[n])})
    groups = sorted((sorted(members[i]) for i in range(P) if alive[i]), key=lambda grp: grp[0])
    return groups, blocked


def merge_groups(pm: PartMap, cfg: MergeConfig | None = None) -> list[list[int]]:
    """Partition of the part ids into groups to merge (every part is in exactly one group; most are alone).

    Agglomerative: at each step the two groups with the highest linkage are merged, until no pair qualifies.
    The linkage of two groups is the mean, over their cross pairs that have evidence, of the pair agreement
    together / (together + separated). Each pair counts once however many views it has, so one well-observed
    "apart" pair is not outvoted by another pair's long run of shared masks. Pairs without evidence (never
    co-observed in ``min_coobserved`` deciding views) are left out of the mean; two groups with no evidenced
    cross pair are never merged.

    The mean alone is not enough: a group of k pieces that all agree with a candidate outvotes any number of
    members the candidate is kept apart from, once k is large. So two groups are also not merged while any
    evidenced cross pair agrees less than ``min_pair_agreement``. That is what stops a chain A~B, B~C from
    joining A and C, and an over-split body from collecting buttons that never share a mask with each other.
    When several such buttons each agree with the body, the first by the tie rule can still join it; the
    others then cannot.

    Ties go to the pair with more deciding views, then to the lowest ids, so the result is deterministic.
    Groups and their members are returned in ascending id order.
    """
    return _agglomerate(pm, cfg or MergeConfig())[0]


# ----------------------------------------------------------------------------- rebuilding the part map
def part_geometry(pts: np.ndarray, weights: np.ndarray) -> dict:
    """Centroid, object-aligned box and PCA box of one part's Gaussians, as ``Part`` fields.

    The Lifter builds its parts with this, so a merged part gets the boxes it would have had if lifted whole.
    """
    w = np.asarray(weights)
    centroid = (w[:, None] * pts).sum(0) / max(w.sum(), 1e-9)
    c, h = part_box(pts)
    if len(pts) >= 8:
        X = pts - pts.mean(0)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        if np.linalg.det(vt) < 0:
            vt[2] *= -1
        proj = X @ vt.T
        lo, hi = np.quantile(proj, 0.02, axis=0), np.quantile(proj, 0.98, axis=0)
        ohalf = np.maximum(0.5 * (hi - lo), 1e-3)
        ocent = pts.mean(0) + vt.T @ (0.5 * (hi + lo))
    else:
        vt, ohalf, ocent = np.eye(3), np.full(3, 1e-3), pts.mean(0) if len(pts) else c
    return {"centroid": centroid.tolist(), "box_center": c.tolist(), "box_half": h.tolist(),
            "obb_center": np.asarray(ocent).tolist(), "obb_axes": vt.tolist(), "obb_half": ohalf.tolist()}


def contact_counts(means: np.ndarray, opacity: np.ndarray, z: np.ndarray, n_parts: int, radius: float,
                   min_contact: int = 3, min_opacity: float = 0.15) -> np.ndarray:
    """(P,P) int32 contact counts: Gaussians of one part with a Gaussian of the other within ``radius``.

    Each Gaussian counts once per neighbouring part, the larger of the two directions is kept, and counts
    below ``min_contact`` are dropped. This is the Lifter's adjacency.
    """
    P = int(n_parts)
    keep = np.nonzero((z >= 0) & (opacity > min_opacity))[0]
    if len(keep) < 2:
        return np.zeros((P, P), np.int32)
    pts = means[keep]
    d, j = cKDTree(pts).query(pts, k=min(12, len(keep)), distance_upper_bound=radius)
    zl = z[keep]
    rows = np.repeat(np.arange(len(keep)), j.shape[1] - 1)
    jj, dd = j[:, 1:].ravel(), d[:, 1:].ravel()
    ok = np.isfinite(dd)
    rows, jj = rows[ok], jj[ok]
    a, b = zl[rows], zl[jj]
    diff = a != b
    C = np.zeros((P, P), np.int64)
    if diff.any():
        pairs = np.unique(np.stack([rows[diff], b[diff]], 1), axis=0)
        np.add.at(C, (zl[pairs[:, 0]], pairs[:, 1]), 1)
    C = np.maximum(C, C.T)
    C[C < min_contact] = 0
    return C.astype(np.int32)


def contact_strength(contact: np.ndarray, n_gaussians: np.ndarray) -> np.ndarray:
    """Contact counts relative to the smaller part, in [0,1] (the part map's ``adjacency``)."""
    sizes = np.maximum(np.asarray(n_gaussians, float), 1.0)
    if not len(sizes):
        return np.zeros((0, 0), np.float32)
    return np.clip(contact / np.maximum(np.minimum.outer(sizes, sizes), 1.0), 0, 1).astype(np.float32)


def complete_groups(n_parts: int, groups: list[list[int]]) -> list[list[int]]:
    """The groups plus a group of one for every part they leave out, in ascending order of the smallest id."""
    seen: set[int] = set()
    out = []
    for grp in groups:
        grp = sorted(int(i) for i in grp)
        if not grp:
            continue
        if grp[0] < 0 or grp[-1] >= n_parts:
            raise ValueError(f"group {grp} names a part outside 0..{n_parts - 1}")
        if len(set(grp)) != len(grp) or seen & set(grp):
            raise ValueError(f"part listed twice in the merge groups: {grp}")
        seen |= set(grp)
        out.append(grp)
    out += [[i] for i in range(n_parts) if i not in seen]
    return sorted(out, key=lambda grp: grp[0])


def _pooled_evidence(pm: PartMap, groups: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, S, C = pair_counts(pm)
    G = len(groups)
    B = np.zeros((G, pm.n_parts))
    for g, grp in enumerate(groups):
        B[g, grp] = 1.0
    Tg, Sg, Cg = B @ T @ B.T, B @ S @ B.T, B @ C @ B.T
    rows = np.stack([C[grp].max(0) for grp in groups]) if G else np.zeros((0, pm.n_parts))
    coobs = np.stack([rows[:, grp].max(1) for grp in groups], 1) if G else np.zeros((0, 0))
    share = Tg / np.maximum(Cg, 1.0)
    sep = np.rint(coobs * Sg / np.maximum(Cg, 1.0))
    for M in (share, coobs, sep):
        np.fill_diagonal(M, 0)
    return share.astype(np.float32), coobs.astype(np.int32), sep.astype(np.int32)


def merge_partmap(pm: PartMap, groups: list[list[int]], means: np.ndarray | None = None,
                  opacity: np.ndarray | None = None, contact_radius: float | None = None,
                  min_contact: int | None = None, max_view_descriptors: int | None = None) -> tuple[PartMap, np.ndarray]:
    """Merge the parts of each group into one part. Returns the new part map and ``mapping`` (old id -> new id).

    ``groups`` may leave parts out; they stay as they are. New ids are list indices, ordered by each group's
    smallest old id (lifted ids are ordered by size, so that is the group's largest piece). ``pm`` is not
    modified; ``gaussian_features`` and the PCA arrays are shared with it, not copied.

    With ``means`` (the splat's Gaussian centres) and ``opacity``, a merged part's centroid, object-aligned
    box and PCA box are computed from its Gaussians exactly as the Lifter does, and the contact graph is
    recomputed over the whole merged map with the Lifter's radius and threshold (from ``meta["lifting"]``;
    maps lifted before those were recorded use the Lifter's defaults, 3 spacings and 3 Gaussians). Without
    ``opacity`` every Gaussian weighs the same and none is left out of the contact count, which differs
    slightly from the Lifter. Without ``means`` the geometry is approximated from the member parts: the box
    is the union of their boxes (wider than a fresh 2%..98% box), the PCA box is that same box, the centroid
    is the size-weighted mean of theirs, and contact counts are summed (a Gaussian near two pieces counts
    twice, and contacts the lifter dropped as too few stay dropped). Pass ``means`` whenever the splat is at
    hand. Parts that are not merged keep their geometry verbatim either way.

    Rules and approximations that hold in both modes:
    * names: a group with two different non-empty names is refused (ValueError); a group with one name keeps
      it, with that member's concept and label;
    * colour: that of the named member, else of the largest member;
    * descriptor: mean of the member descriptors weighted by their summed sqrt view footprints (the Lifter's
      weighting), renormalised; view descriptors and weights are concatenated, and cut to the
      ``max_view_descriptors`` largest footprints when that is given. Give it (``merge_instance`` does, from
      ``MergeConfig``): the matcher scores a part by its best view descriptor, so a merged part that keeps all
      its pieces' descriptors is favoured over the others. Either way they are descriptors of the pieces, each
      pooled over one piece's footprint; descriptors of the whole part need a render (lift again);
    * ``n_views``: the largest member value, a lower bound (the true count needs a render);
    * ``gt`` (synthetic ground-truth match) is cleared on merged parts; ``meta["gt_eval"]`` still describes
      the map as lifted;
    * evidence: the co-membership share of two merged parts is pooled over their member pairs, and
      ``coobserved`` is the largest member-pair count. Merging a merged map again is therefore approximate:
      re-merge from the lifted map when trying other thresholds.

    ``meta["merged_from"][i]`` lists the lifted part ids that make up new part ``i`` (composed with an earlier
    merge, so it always refers to the original lifted map).
    """
    P = pm.n_parts
    groups = complete_groups(P, groups)
    G = len(groups)
    mapping = np.full(P, -1, np.int32)
    for g, grp in enumerate(groups):
        mapping[grp] = g
    z_old = np.asarray(pm.gaussian_part)
    z = np.where(z_old >= 0, mapping[np.clip(z_old, 0, max(P - 1, 0))] if P else -1, -1).astype(np.int32)
    exact = means is not None
    if exact:
        means = np.asarray(means)
        if len(means) != len(z):
            raise ValueError(f"{len(means)} Gaussian centres for a part map of {len(z)} Gaussians")
        opacity = np.ones(len(z)) if opacity is None else np.asarray(opacity)
    counts = np.bincount(z[z >= 0], minlength=G) if G else np.zeros(0, np.int64)

    has_views = bool(pm.view_descriptors)
    D = pm.descriptors.shape[1] if pm.descriptors.ndim == 2 else 1
    parts: list[Part] = []
    descs = np.zeros((G, D), np.float32)
    view_descriptors: list[np.ndarray] = []
    view_weights: list[np.ndarray] = []
    for g, grp in enumerate(groups):
        mem = [pm.parts[i] for i in grp]
        if len(grp) == 1:
            parts.append(replace(copy.deepcopy(mem[0]), id=g))
            descs[g] = pm.descriptors[grp[0]]
            if has_views:
                view_descriptors.append(np.asarray(pm.view_descriptors[grp[0]], np.float32).copy())
                view_weights.append(np.asarray(pm.view_weights[grp[0]], np.float32).copy())
            continue
        names = {_name_key(p) for p in mem} - {""}
        if len(names) > 1:
            raise ValueError(f"group {grp} would merge differently named parts: {sorted(names)}")
        by_size = sorted(mem, key=lambda p: (-p.n_gaussians, p.id))
        named = next((p for p in by_size if _name_key(p)), None)
        rep = named or by_size[0]
        if exact:
            idx = np.nonzero(z == g)[0]
            geo = part_geometry(means[idx], opacity[idx])
        else:
            n = np.array([max(p.n_gaussians, 0) for p in mem], float)
            lo = np.min([np.asarray(p.box_center) - np.asarray(p.box_half) for p in mem], axis=0)
            hi = np.max([np.asarray(p.box_center) + np.asarray(p.box_half) for p in mem], axis=0)
            c, h = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), 1e-3)
            cen = (n[:, None] * np.array([p.centroid for p in mem], float)).sum(0) / max(n.sum(), 1e-9)
            geo = {"centroid": cen.tolist(), "box_center": c.tolist(), "box_half": h.tolist(),
                   "obb_center": c.tolist(), "obb_axes": np.eye(3).tolist(), "obb_half": h.tolist()}
        parts.append(Part(id=g, name=named.name if named else "", concept=named.concept if named else "",
                          label=named.label if named else "", n_gaussians=int(counts[g]),
                          n_views=max(p.n_views for p in mem), color=list(rep.color), gt=None, **geo))
        vw = [np.asarray(pm.view_weights[i], np.float32) if has_views else np.zeros(0, np.float32) for i in grp]
        w = np.array([float(np.sqrt(v).sum()) for v in vw])
        if not w.any():
            w = np.array([float(max(p.n_gaussians, 1)) for p in mem])
        m = (w[:, None] * pm.descriptors[grp].astype(np.float64)).sum(0)
        nrm = np.linalg.norm(m)
        descs[g] = m / nrm if nrm > 1e-9 else 0.0
        if has_views:
            A = np.concatenate([np.asarray(pm.view_descriptors[i], np.float32).reshape(-1, D) for i in grp])
            wv = np.concatenate(vw)
            if max_view_descriptors is not None and len(wv) > max_view_descriptors:
                keep = np.argsort(-wv, kind="stable")[:max_view_descriptors]
                A, wv = A[keep], wv[keep]
            view_descriptors.append(A)
            view_weights.append(wv)

    lift = pm.meta.get("lifting", {}) if isinstance(pm.meta, dict) else {}
    if exact:
        if contact_radius is None:
            contact_radius = lift.get("adjacency_radius")
        if contact_radius is None:
            contact_radius = 3.0 * float(lift.get("spacing") or median_spacing(means))
        if min_contact is None:
            min_contact = int(lift.get("min_contact", 3))
        contact = contact_counts(means, opacity, z, G, float(contact_radius), min_contact)
    else:
        B = np.zeros((G, P))
        for g, grp in enumerate(groups):
            B[g, grp] = 1.0
        contact = np.rint(B @ np.asarray(pm.contact, float) @ B.T).astype(np.int32)
        np.fill_diagonal(contact, 0)
    adjacency = contact_strength(contact, np.array([p.n_gaussians for p in parts], float))

    meta = copy.deepcopy(pm.meta)
    before = meta.get("merged_from")
    if before and len(before) == P:
        meta["merged_from"] = [sorted(int(o) for i in grp for o in before[i]) for grp in groups]
    else:
        meta["merged_from"] = [list(grp) for grp in groups]
    meta["merge"] = {"parts_before": P, "parts_after": G, "exact_geometry": bool(exact)}
    out = PartMap(parts=parts, gaussian_part=z, adjacency=adjacency, contact=contact, descriptors=descs,
                  view_descriptors=view_descriptors, view_weights=view_weights, gaussian_features=pm.gaussian_features,
                  feature=copy.deepcopy(pm.feature), pca_mean=pm.pca_mean, pca_basis=pm.pca_basis,
                  object_frame=np.array(pm.object_frame, float), meta=meta)
    if pm.comembership is not None and pm.coobserved is not None:
        out.comembership, out.coobserved, out.coseparated = _pooled_evidence(pm, groups)
    return out, mapping


def median_spacing(means: np.ndarray) -> float:
    """Median nearest-neighbour distance of the Gaussian centres (the Lifter's length unit)."""
    if len(means) < 2:
        return 0.01
    d, _ = cKDTree(means).query(means, k=2)
    return float(np.median(d[:, 1]))


# ----------------------------------------------------------------------------- guidance
def partmap_stamp(pm: PartMap) -> dict:
    """What tells one part-id space from another: the number of parts and a digest of the Gaussian assignment.

    ``remap_guidance`` writes it into the package as ``pkg["partmap"]``. Whatever else stores part ids can
    carry it too, to be compared with the stamp of the part map it is used with.
    """
    z = np.ascontiguousarray(np.asarray(pm.gaussian_part), dtype="<i4")
    return {"parts": int(pm.n_parts), "gaussians": int(len(z)), "assignment": hashlib.sha1(z.tobytes()).hexdigest()[:16]}


def remap_guidance(pkg: dict, mapping: np.ndarray, merged: PartMap, lifted: PartMap | None = None) -> dict:
    """A copy of a guidance package whose anchors refer to the merged part map.

    An anchor is (part id, offset in the part's box). The merged part has another id and a larger box, so
    both change, while the spot must not move: the offset is recomputed from the anchor's stored ``position``
    against the merged part's box. An anchor without a stored position gets it from its old offset and box,
    which needs ``lifted`` (the map the package was authored on). A ``part_name`` set at authoring is kept;
    an empty one takes the merged part's name.

    Part ids of the two maps overlap, so a package that already refers to the merged map (remapped before, or
    authored on it) would be remapped without complaint and end up on the wrong parts. Two checks stop that:

    * the result is stamped with ``partmap_stamp(merged)`` as ``pkg["partmap"]``, and a package that carries
      this stamp is refused. A package with another stamp is accepted only if it is that of ``lifted``;
    * with ``lifted``, every anchor's offset must give its stored position in the box of its part in
      ``lifted``, which holds only for the map the anchor was authored on.

    Pass ``lifted`` whenever it is at hand: packages from the authoring tools carry no stamp, and without
    ``lifted`` such a package is taken on trust (with a warning in the log).
    """
    mapping = np.asarray(mapping)
    target = partmap_stamp(merged)
    stamp = pkg.get("partmap")
    if stamp is not None:
        if stamp == target:
            raise ValueError("the package already refers to the merged part map (it was remapped before)")
        if lifted is None:
            raise ValueError("the package is stamped for another part map; pass that map as `lifted` to check it")
        if stamp != partmap_stamp(lifted):
            raise ValueError("the package refers to a part map that is neither `lifted` nor the merged one")
    if lifted is not None and lifted.n_parts != len(mapping):
        raise ValueError(f"the mapping covers {len(mapping)} parts, `lifted` has {lifted.n_parts}")
    if lifted is None and stamp is None:
        log.warning("remap_guidance: package %s carries no part-map stamp and no authoring map was given; its part "
                    "ids are assumed to be those of the map that was merged", pkg.get("id", ""))
    if len(mapping) and int(mapping.max()) >= merged.n_parts:
        raise ValueError(f"the mapping leads to part {int(mapping.max())}, the merged map has {merged.n_parts} parts")
    out = copy.deepcopy(pkg)
    for a in out.get("anchors", []):
        old = int(a["part_id"])
        if not 0 <= old < len(mapping) or mapping[old] < 0:
            raise ValueError(f"anchor {a.get('id')} refers to part {old}, which the merge does not cover")
        authored, tol = None, 0.0
        if lifted is not None:
            src = lifted.parts[old]
            authored = offset_to_point(np.asarray(src.box_center), np.asarray(src.box_half), a["offset"])
            tol = 2e-4 + 2e-5 * float(np.linalg.norm(src.box_half))  # offsets are stored to 5 decimals of a half extent
        if a.get("position") is not None:
            pos = np.asarray(a["position"], float)
            off = float(np.linalg.norm(authored - pos)) if authored is not None else 0.0
            if off > tol:
                raise ValueError(f"anchor {a.get('id')} does not sit at its stored position in part {old} of `lifted` "
                                 f"({1000 * off:.1f} mm off): the package was not authored on that part map, or was "
                                 "remapped already")
        elif authored is not None:
            pos = authored
        else:
            raise ValueError(f"anchor {a.get('id')} stores no position; pass the part map it was authored on")
        part = merged.parts[int(mapping[old])]
        a["part_id"] = int(part.id)
        a["offset"] = np.round(point_to_offset(np.asarray(part.box_center), np.asarray(part.box_half), pos), 5).tolist()
        if not a.get("part_name"):
            a["part_name"] = part.name
            a["part_label"] = part.display
    out["partmap"] = target
    return out


# ----------------------------------------------------------------------------- instance folders
def add_evidence(instance_dir: str | Path, masks: str = "sam", lifted: str | Path = "lifted", device: str | None = None,
                 max_views: int | None = None, cfg=None, save: bool = True) -> PartMap:
    """Compute the co-membership evidence for an instance that is already lifted, and store it with its parts.

    For part maps lifted before the evidence existed, or with an earlier definition of it: the partition, the
    names and the descriptors stay as they are; only the three evidence arrays and ``meta["merge_evidence"]``
    are written (so ``lifted/partmap.npz`` and ``partmap.json`` are rewritten). It re-votes the training
    views' masks, without features, which is much quicker than lifting again. Use the mask source and
    ``max_views`` of the original lift. Merging starts from the lifted map, so that is the one to run it on
    (``lifted="lifted_raw"`` once a merge was written in place).
    """
    from ..io.ply import load_gaussians_ply
    from ..pipeline import build_views
    from .lift import Lifter

    instance_dir = Path(instance_dir)
    folder = _resolve(instance_dir, lifted)
    pm = PartMap.load(folder)
    g = load_gaussians_ply(instance_dir / "splat.ply")
    if g.n != len(pm.gaussian_part):
        raise ValueError(f"{folder} has {len(pm.gaussian_part)} Gaussians, splat.ply has {g.n}")
    views, _ = build_views(instance_dir, "train", masks, None, device, max_views)
    lifter = Lifter(g, cfg, device)
    labels, _, _ = lifter.votes(views, None)
    pm.comembership, pm.coobserved, pm.coseparated = lifter.merge_evidence(pm.gaussian_part, labels, pm.n_parts)
    pm.meta["merge_evidence"] = lifter.evidence_settings()
    if save:
        pm.save(folder)
    return pm


def _resolve(instance_dir: Path, folder: str | Path) -> Path:
    folder = Path(folder)
    return folder if folder.is_absolute() else instance_dir / folder


def merge_instance(instance_dir: str | Path, cfg: MergeConfig | None = None, lifted: str | Path = "lifted",
                   out: str | Path | None = None, overwrite: bool = False) -> dict:
    """Merge the over-split parts of a lifted instance (``splat.ply`` + ``lifted/``) and write the result.

    The merged map goes to ``out`` (default ``<instance>/lifted_merged``; a relative path is taken inside the
    instance folder). An existing part map is never replaced unless ``overwrite`` is set, because part maps
    carry hand names. Writing over the source itself (``out="lifted"``) first copies it to ``<source>_raw``
    and refuses if that copy already exists: the source is then probably a merged map, and merging should
    start again from the raw copy (``lifted="lifted_raw"``).

    Which folder to write. The server, ``export_web``, ``author_guidance``, the evaluation and ``scripts/real``
    all load ``<instance>/lifted`` and nothing else. The default sibling folder is therefore only for looking
    at a merge and comparing thresholds: an export made from it (``export_web(..., pm=merged)``) has merged
    ids, while the server would still match against the raw map behind them, and since both id ranges start
    at 0 nothing fails, it is just wrong. To use a merge, write it in place, ``out="lifted", overwrite=True``
    (the raw map stays in ``lifted_raw``), then export again and author again or ``remap_guidance``.

    Returns a report, also written to ``<out>/merge_report.json``: parts before and after, the sizes of the
    merged groups, how many pieces each named part took in, the merges that the named-size check stopped,
    ``mapping`` (source part id -> merged id, what ``remap_guidance`` takes), ``in_place`` and ``raw_copy``.
    """
    from ..io.ply import load_gaussians_ply

    cfg = cfg or MergeConfig()
    instance_dir = Path(instance_dir)
    src = _resolve(instance_dir, lifted)
    dst = _resolve(instance_dir, out if out is not None else "lifted_merged")
    same = dst.resolve() == src.resolve()
    backup = src.with_name(src.name + "_raw")
    if (dst / "partmap.json").exists() and not overwrite:
        raise FileExistsError(f"{dst} already holds a part map; pass overwrite=True to replace it")
    if same and backup.exists():
        raise FileExistsError(f"{backup} exists, so {src} is probably merged already; merge from the raw copy")
    pm = PartMap.load(src)
    g = load_gaussians_ply(instance_dir / "splat.ply")
    if g.n != len(pm.gaussian_part):
        raise ValueError(f"{src} has {len(pm.gaussian_part)} Gaussians, splat.ply has {g.n}")
    groups, blocked = _agglomerate(pm, cfg)
    merged, mapping = merge_partmap(pm, groups, g.means, g.opacities(), max_view_descriptors=cfg.max_view_descriptors)
    if same:
        shutil.copytree(src, backup)
    merged.save(dst)

    origin = merged.meta["merged_from"]  # ids in the lifted map, also when the source was merged before
    named = []
    for p in merged.parts:
        if not _name_key(p):
            continue
        olds = np.nonzero(mapping == p.id)[0]
        kept = max((pm.parts[i].n_gaussians for i in olds if _name_key(pm.parts[i])), default=0)
        named.append({"name": _name_key(p), "part": p.id, "pieces": len(olds), "absorbed": len(olds) - 1,
                      "gaussians_before": int(kept), "gaussians_after": int(p.n_gaussians),
                      "lifted_parts": origin[p.id]})
    sizes = sorted((len(grp) for grp in groups if len(grp) > 1), reverse=True)
    report = {"instance": instance_dir.as_posix(), "source": src.as_posix(), "out": dst.as_posix(),
              "parts_before": pm.n_parts, "parts_after": merged.n_parts, "merged_groups": len(sizes),
              "group_sizes": sizes, "unchanged_parts": int(sum(1 for grp in groups if len(grp) == 1)),
              "named": named, "blocked_by_named_size": blocked, "config": asdict(cfg),
              "mapping": mapping.tolist(), "in_place": bool(same), "raw_copy": backup.as_posix() if same else None}
    dump_json(report, dst / "merge_report.json")
    log.info("merge: %d -> %d parts (%d merged groups, largest %d pieces) -> %s", pm.n_parts, merged.n_parts,
             len(sizes), sizes[0] if sizes else 1, dst)
    if dst.resolve() != (instance_dir / "lifted").resolve():
        log.warning("merge: the server, the export and the authoring load %s, not %s; an export of this merged map "
                    "would not fit the part map the server matches against", instance_dir / "lifted", dst)
    return report
