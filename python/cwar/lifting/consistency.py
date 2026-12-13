"""View-consistency checks for lifted part semantics (Section 5.1, motivated by ComplicitSplat).

ComplicitSplat shows that view-dependent shading in a splat can make an object look different -- even
vanish for a detector -- from chosen viewpoints. Part semantics lifted into a splat inherit that risk,
so before anything is built on them we measure, on held-out viewpoints:

1. **Rendered-part agreement.** Render the per-Gaussian part labels and match them (Hungarian on IoU)
   to fresh 2D masks of the held-out image: per-part IoU and pixel accuracy.
2. **Per-Gaussian identity consistency.** For every Gaussian observed in a held-out view, does the mask
   it falls in map to its own part? Reported per Gaussian, per part and overall.
3. **View dependence.** (a) The splat's own spherical-harmonic energy relative to its DC colour, per
   part; (b) the dispersion of DINOv2 descriptors of each part across held-out viewpoints. Parts that
   are outliers on either are flagged: their appearance -- and therefore any descriptor-based matching
   against them -- changes with viewpoint.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..gs.model import GaussianCloud
from ..gs.raster import Rasterizer
from ..util import dump_json
from .lift import LiftConfig, Lifter, View
from .parts import PartMap


def _iou_matrix(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
    """a: (H,W) labels 0..na-1 (-1 bg); b: (H,W) labels 1..nb (0 none). IoU (na, nb)."""
    ok = (a >= 0) & (b > 0)
    inter = np.zeros((na, nb + 1), np.int64)
    np.add.at(inter, (a[ok], b[ok]), 1)
    inter = inter[:, 1:]
    sa = np.bincount(a[a >= 0], minlength=na)[:na]
    sb = np.bincount(b[b > 0], minlength=nb + 1)[1:]
    return inter / np.maximum(sa[:, None] + sb[None, :] - inter, 1)


def _robust_outliers(x: np.ndarray, k: float = 3.0) -> np.ndarray:
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.zeros(len(x), bool)
    med = np.median(x[ok])
    mad = np.median(np.abs(x[ok] - med)) * 1.4826 + 1e-9
    return ok & ((x - med) / mad > k)


def view_consistency(g: GaussianCloud, pm: PartMap, views: list[View], extractor=None, device: str | None = None,
                     min_part_px: int = 20, sh_flag: float = 0.25) -> dict:
    P = pm.n_parts
    z = pm.gaussian_part
    ras = Rasterizer(g, device=device)
    lifter = Lifter(g, LiftConfig(), device=device)
    labels, _, _ = lifter.votes(views, None)
    part_iou = [[] for _ in range(P)]
    pix_acc = []
    agree = np.zeros(g.n, np.int32)
    observed = np.zeros(g.n, np.int32)
    desc_by_part: list[list[np.ndarray]] = [[] for _ in range(P)]
    for k, v in enumerate(views):
        rend = ras.render_labels(v.camera, z, P, min_alpha=0.5)
        nb = int(v.labels.max())
        if nb == 0:
            continue
        iou = _iou_matrix(rend, v.labels, P, nb)
        r, c = linear_sum_assignment(-iou)
        part_to_mask = {int(i): int(j) + 1 for i, j in zip(r, c) if iou[i, j] > 0}
        mask_to_part = {m: p for p, m in part_to_mask.items()}
        visible = np.bincount(rend[rend >= 0], minlength=P)
        for p in range(P):
            if visible[p] >= min_part_px:
                part_iou[p].append(float(iou[p, part_to_mask[p] - 1]) if p in part_to_mask else 0.0)
        lab = v.labels
        okp = (lab > 0) & (rend >= 0)
        if okp.any():
            mapped = np.vectorize(lambda m: mask_to_part.get(int(m), -2))(lab[okp])
            pix_acc.append(float(np.mean(mapped == rend[okp])))
        lk = labels[k].astype(np.int64)
        obs = (lk > 0) & (z >= 0)
        mapped_g = np.array([mask_to_part.get(int(m), -2) for m in lk[obs]], np.int64) if obs.any() else np.zeros(0, np.int64)
        observed[obs] += 1
        agree[np.nonzero(obs)[0][mapped_g == z[obs]]] += 1
        if extractor is not None:
            rgb, _, _ = ras.render_rgb(v.camera, background=(1, 1, 1))
            dense = extractor.dense(rgb)
            from ..perception.features import pool_labels

            d, cnt = pool_labels(dense, rend + 1, P)
            for p in range(P):
                if cnt[p] >= min_part_px:
                    desc_by_part[p].append(d[p])
    consistency = np.where(observed > 0, agree / np.maximum(observed, 1), np.nan)
    vd = g.view_dependence()
    per_part = []
    disp = np.full(P, np.nan)
    for p in range(P):
        mem = z == p
        D = np.asarray(desc_by_part[p])
        if len(D) >= 2:
            S = D @ D.T
            disp[p] = float(1.0 - (S.sum() - len(D)) / (len(D) * (len(D) - 1)))
        per_part.append({"part": p, "name": pm.parts[p].name, "views": len(part_iou[p]),
                         "mean_iou": float(np.mean(part_iou[p])) if part_iou[p] else None,
                         "gaussian_consistency": float(np.nanmean(consistency[mem])) if np.isfinite(consistency[mem]).any() else None,
                         "sh_view_dependence": float(vd[mem].mean()) if mem.any() else 0.0,
                         "descriptor_dispersion": None if not np.isfinite(disp[p]) else float(disp[p])})
    sh = np.array([pp["sh_view_dependence"] for pp in per_part])
    flagged_disp = _robust_outliers(disp)
    flags = []
    for p, pp in enumerate(per_part):
        reasons = []
        if sh[p] > sh_flag:
            reasons.append(f"view-dependent colour (SH energy {sh[p]:.2f} > {sh_flag})")
        if flagged_disp[p]:
            reasons.append(f"descriptor dispersion across views is an outlier ({disp[p]:.3f})")
        pp["flags"] = reasons
        if reasons:
            flags.append({"part": p, "name": pp["name"], "reasons": reasons})
    ious = [x for pp in per_part if pp["mean_iou"] is not None for x in [pp["mean_iou"]]]
    return {"n_views": len(views), "mean_part_iou": float(np.mean(ious)) if ious else None,
            "pixel_accuracy": float(np.mean(pix_acc)) if pix_acc else None,
            "gaussian_consistency": float(np.nanmean(consistency)) if np.isfinite(consistency).any() else None,
            "flagged": flags, "parts": per_part}


def check_instance(instance_dir: str | Path, masks: str = "sam", features: str | None = "dinov2", split: str = "test",
                   device: str | None = None, out: str | Path | None = None) -> dict:
    from ..io.ply import load_gaussians_ply
    from ..perception.features import build_extractor
    from ..pipeline import build_views

    instance_dir = Path(instance_dir)
    g = load_gaussians_ply(instance_dir / "splat.ply")
    pm = PartMap.load(instance_dir / "lifted")
    views, _ = build_views(instance_dir, split, masks, None, device)
    ext = build_extractor(features, device) if features else None
    rep = view_consistency(g, pm, views, ext, device)
    rep["masks"] = masks
    dump_json(rep, out or (instance_dir / "lifted" / "consistency.json"))
    return rep
