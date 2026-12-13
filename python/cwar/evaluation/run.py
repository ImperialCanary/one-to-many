"""System evaluation (Section 7, RQ3): anchor transfer over reference-splat / live-frame pairs.

For each category: the reference instance carries a lifted part map and an authored guidance
package; every target instance contributes live headset frames with ground truth. Each method
places every anchor in every frame, and each placement is classified with the error taxonomy.

Outputs (in ``out_dir``): records.jsonl (one row per method x frame x anchor), summary.json,
summary.md, and one error profile per method (profile_<method>.json) -- the profile of the full
method is what calibrates the studies.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..errors.profile import build_profile, ece
from ..errors.taxonomy import TargetTruth, Tolerances, classify, landed_part_2d, landed_part_3d
from ..io.ply import load_gaussians_ply
from ..lifting.parts import PartMap
from ..perception.features import build_extractor
from ..pipeline import gt_partmap_web, load_image, make_mask_source, split_frames
from ..synth.dataset import load_depth_png, load_label_png
from ..transfer.baselines import (BoxOffsets, ManualReanchor, RefFrame, SingleFrameNN, category_foreground,
                                  choose_reference_frame)
from ..transfer.matching import MatchConfig, calibrate, match
from ..transfer.placement import place_anchors
from ..transfer.regions import live_regions, reference_regions
from ..util import dump_json, ensure_dir, load_json, log
from .metrics import mask_iou, pck, point_biserial

MATCHERS = {
    "full": lambda: MatchConfig(),
    "no_geometry": lambda: MatchConfig.adjacency_only(),
    "appearance": lambda: MatchConfig.appearance_only(),
}
BASELINES = ("single_frame", "box_offsets", "manual")
ALL_METHODS = tuple(MATCHERS) + BASELINES


@dataclass
class EvalConfig:
    methods: tuple = ALL_METHODS
    masks: str = "sam"  # live-frame segmentation: sam | gt | gt-noisy
    features: str = "dinov2"
    use_depth: bool = True
    max_frames: int | None = None
    calibrate: bool = True
    tolerances: Tolerances = field(default_factory=Tolerances)
    device: str | None = None
    seed: int = 0


def target_truth(target_dir: Path) -> tuple[TargetTruth, dict, dict]:
    g = load_gaussians_ply(target_dir / "splat.ply")
    meta = load_json(target_dir / "object.json")
    web = gt_partmap_web(g, g.extra["gt_part"].astype(np.int32), meta["parts"])
    op = g.opacities()
    web["points"] = {}
    for p in web["parts"]:
        idx = np.nonzero((g.extra["gt_part"] == p["id"]) & (op > 0.3))[0]  # all surface samples (KD-tree lookup)
        web["points"][str(p["id"])] = g.means[idx].tolist()
    return TargetTruth.from_web_partmap(web), meta, web


def region_truth(live_labels: np.ndarray, gt: np.ndarray, ids: np.ndarray, min_purity: float = 0.5) -> dict[int, int]:
    """Majority ground-truth part (or -1) of each live segment id."""
    out = {}
    for i in ids:
        g = gt[live_labels == i]
        g = g[g > 0]
        if len(g) == 0:
            out[int(i)] = -1
            continue
        vals, cnt = np.unique(g, return_counts=True)
        j = int(np.argmax(cnt))
        out[int(i)] = int(vals[j]) - 1 if cnt[j] >= min_purity * len(g) else -1
    return out


class CategoryEval:
    def __init__(self, root: Path, category: str, cfg: EvalConfig, extractor) -> None:
        self.root, self.category, self.cfg, self.ext = Path(root), category, cfg, extractor
        ref_dir = self.root / category / "ref"
        self.pm = PartMap.load(ref_dir / "lifted")
        self.g_ref = load_gaussians_ply(ref_dir / "splat.ply")
        self.guidance = load_json(ref_dir / "guidance.json")
        self.anchors = self.guidance["anchors"]
        self.ref = reference_regions(self.pm, self.g_ref.means)
        frames = split_frames(ref_dir, "train")
        depths = [load_depth_png(f["depth"]) for f in frames]
        k = choose_reference_frame([f["camera"] for f in frames], depths, [np.asarray(a["position"]) for a in self.anchors])
        img = load_image(frames[k]["rgb"])
        self.ref_frame = RefFrame(frames[k]["camera"], self.ext.dense(img), depths[k], np.isfinite(depths[k]))
        self.single = SingleFrameNN(self.ref_frame, self.anchors)
        self.box = BoxOffsets(self.ref_frame, self.anchors)
        self.manual = ManualReanchor(seed=cfg.seed)
        self.mask_fn, self.mask_info = make_mask_source(cfg.masks, device=cfg.device, seed=cfg.seed)
        self.targets = sorted(p for p in (self.root / category).glob("t*") if (p / "live").exists())

    def frames(self, tdir: Path):
        frs = split_frames(tdir, "live")
        if self.cfg.max_frames:
            frs = frs[: self.cfg.max_frames]
        for fr in frs:
            img = load_image(fr["rgb"])
            depth = load_depth_png(fr["depth"]) if fr["depth"] else None
            yield fr, img, load_label_png(fr["gt"]), depth

    def live(self, fr, img, depth):
        dense = self.ext.dense(img)
        labels = self.mask_fn(fr, img)
        cam = fr["camera"]
        live2 = live_regions(labels, dense, cam, depth)
        live3 = live_regions(labels, dense, cam, depth, use_3d=True) if (self.cfg.use_depth and depth is not None) else None
        return dense, labels, live2, live3

    def truth_map(self, live_rs, rtruth: dict[int, int], truth: TargetTruth) -> dict[int, int]:
        """{reference index: correct live index, or -1 if the part is not visible in this frame}."""
        out = {}
        for r, part in enumerate(self.pm.parts):
            t = truth.index(part.name) if part.name else None
            if t is None:
                continue
            hits = [j for j, rid in enumerate(live_rs.ids) if rtruth.get(int(rid), -1) == t]
            if len(hits) > 1:  # several segments of the same part: the largest one
                hits = sorted(hits, key=lambda j: -live_rs.sizes[j])
            out[r] = hits[0] if hits else -1
        return out

    def calibrate(self) -> dict:
        if not self.cfg.calibrate or not self.targets:
            return {}
        fitted = {}
        for name in [m for m in self.cfg.methods if m in MATCHERS]:
            mcfg = MATCHERS[name]()
            results = []
            truth, meta, _ = target_truth(self.targets[0])
            for fr, img, gt, depth in self.frames(self.targets[0]):
                _, labels, live2, live3 = self.live(fr, img, depth)
                rs = live3 if live3 is not None else live2
                res = match(self.ref, rs, mcfg)
                results.append((res, self.truth_map(rs, region_truth(labels, gt, rs.ids), truth)))
            t, nf, nll = calibrate(results)
            fitted[name] = {"temperature": t, "null_frac": nf, "nll": nll, "n_frames": len(results)}
            log.info("%s/%s calibrated: T=%.3f null=%.2f (NLL %.3f over %d frames)", self.category, name, t, nf, nll, len(results))
        self.fitted = fitted
        return fitted

    def run(self) -> list[dict]:
        cfg = self.cfg
        tol = cfg.tolerances
        records = []
        fitted = getattr(self, "fitted", {})
        for ti, tdir in enumerate(self.targets):
            split = "calib" if (cfg.calibrate and ti == 0) else "test"
            truth, meta, _ = target_truth(tdir)
            agt = meta["anchors_gt"]
            for fr, img, gt, depth in self.frames(tdir):
                cam = fr["camera"]
                dense, labels, live2, live3 = self.live(fr, img, depth)
                rtruth = region_truth(labels, gt, live2.ids)
                ys, xs = np.nonzero(gt > 0)
                diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) if len(xs) else 1.0
                bbox_size = float(max(xs.max() - xs.min(), ys.max() - ys.min())) if len(xs) else 1.0
                placements = {}
                for name in cfg.methods:
                    if name in MATCHERS:
                        mcfg = MATCHERS[name]()
                        if name in fitted:
                            mcfg = replace(mcfg, temperature=fitted[name]["temperature"], null_frac=fitted[name]["null_frac"])
                        rs = live3 if live3 is not None else live2
                        res = match(self.ref, rs, mcfg)
                        placements[name] = (place_anchors(self.anchors, self.ref, rs, res, cam, depth), rs)
                    elif name == "single_frame":
                        roi = category_foreground(labels, live2.ids, (self.ref.descriptors @ live2.descriptors.T) if len(live2) else np.zeros((0, 0)))
                        placements[name] = (self.single.place(self.anchors, dense, roi if roi.any() else None), None)
                    elif name == "box_offsets":
                        A = self.ref.descriptors @ live2.descriptors.T if len(live2) else np.zeros((0, 0))
                        placements[name] = (self.box.place(self.anchors, category_foreground(labels, live2.ids, A)), None)
                for k, an in enumerate(self.anchors):
                    step = an["content"]["step"] - 1
                    g = agt[step]
                    if g["part_id"] is None:
                        continue
                    target = int(g["part_id"])
                    X = np.asarray(g["position"], float)
                    uv_gt, z = cam.project(X[None])
                    uv_gt = uv_gt[0]
                    inside = cam.in_image(uv_gt[None], z)[0]
                    visible = False
                    if inside and depth is not None:
                        d = depth[int(uv_gt[1]), int(uv_gt[0])]
                        visible = bool(np.isfinite(d) and abs(d - z[0]) < 0.03 + 0.02 * z[0])
                    for name in cfg.methods:
                        if name == "manual":
                            pl = self.manual.place(an["id"], an["part_id"], uv_gt if visible else None, X if visible else None)
                            rs = None
                        else:
                            pls, rs = placements[name]
                            pl = pls[k]
                        rec = self._record(name, an, pl, rs, labels, gt, depth, cam, truth, target, X, uv_gt, visible,
                                           diag, bbox_size, rtruth, tol)
                        rec.update({"category": self.category, "target": tdir.name, "frame": fr["name"], "split": split})
                        records.append(rec)
        return records

    def _record(self, name, an, pl, rs, labels, gt, depth, cam, truth, target, X, uv_gt, visible, diag, bbox_size,
                rtruth, tol: Tolerances) -> dict:
        uv = pl.uv
        xyz = pl.xyz
        if xyz is None and uv is not None and depth is not None and self.cfg.use_depth:
            u, v = int(np.clip(uv[0], 0, cam.width - 1)), int(np.clip(uv[1], 0, cam.height - 1))
            d = depth[v, u]
            if np.isfinite(d):
                xyz = cam.unproject(np.asarray(uv, float)[None], np.array([d]))[0].tolist()
        placed = uv is not None or xyz is not None
        if xyz is not None and self.cfg.use_depth:
            landed = landed_part_3d(truth, xyz, tol.lookup_m)
            dist_m = float(np.linalg.norm(np.asarray(xyz) - X))
            c = classify(target, landed, dist_m, tol.correct_m, truth, tol.near_mult, placed)
        elif uv is not None:
            landed = landed_part_2d(gt, uv, tol.lookup_px)
            dist_m = float("nan")
            dn = float(np.linalg.norm(np.asarray(uv) - uv_gt)) / max(diag, 1.0)
            c = classify(target, landed, dn, tol.correct_frac, truth, tol.near_mult, placed)
        else:
            c = classify(target, None, float("nan"), 1.0, truth, placed=False)
            dist_m = float("nan")
        dist_px = float(np.linalg.norm(np.asarray(uv) - uv_gt)) if uv is not None else float("nan")
        iou, rank = float("nan"), None
        if rs is not None and pl.region_id is not None:
            iou = mask_iou(labels == pl.region_id, gt == target + 1)
        if rs is not None and pl.candidates:
            r = 0
            for cnd in pl.candidates:
                if cnd["region_id"] is None:
                    continue
                r += 1
                if rtruth.get(int(cnd["region_id"]), -1) == target:
                    rank = r
                    break
        return {"method": name, "anchor": an["id"], "step": an["content"]["step"], "target_part": truth.names[target],
                "gt_visible": visible, "placed": placed, "source": pl.source, "confidence": float(pl.confidence),
                "uv": uv, "xyz": xyz, "landed_part": None if c.landed_part is None else truth.names[c.landed_part],
                "error_class": c.error_class.value, "semantic_kind": c.semantic_kind,
                "geometric_kind": c.geometric_kind, "distance_m": dist_m,
                "distance_px": dist_px, "distance_norm": dist_px / max(diag, 1.0) if np.isfinite(dist_px) else float("nan"),
                "pck05": pck(uv, uv_gt, bbox_size, 0.05), "pck10": pck(uv, uv_gt, bbox_size, 0.10),
                "placement_iou": iou, "true_rank": rank}


def summarize_methods(records: list[dict]) -> dict:
    out = {}
    methods = sorted({r["method"] for r in records}, key=lambda m: list(ALL_METHODS).index(m) if m in ALL_METHODS else 99)
    cats = sorted({r["category"] for r in records})
    for m in methods:
        out[m] = {}
        for c in cats + ["all"]:
            rs = [r for r in records if r["method"] == m and r["gt_visible"] and (c == "all" or r["category"] == c)]
            if not rs:
                continue
            ec = [r["error_class"] for r in rs]
            on_part = np.array([e in ("correct", "geometric") for e in ec], float)
            conf = np.array([r["confidence"] for r in rs], float)
            ious = np.array([r["placement_iou"] for r in rs], float)
            out[m][c] = {
                "n": len(rs),
                **{k: float(np.mean([e == k for e in ec])) for k in ("correct", "geometric", "semantic", "gross", "missing")},
                "on_part": float(on_part.mean()),
                "median_distance_m": float(np.nanmedian([r["distance_m"] for r in rs])) if any(np.isfinite(r["distance_m"]) for r in rs) else float("nan"),
                "pck05": float(np.mean([r["pck05"] for r in rs])), "pck10": float(np.mean([r["pck10"] for r in rs])),
                "placement_iou": float(np.nanmean(ious)) if np.isfinite(ious).any() else float("nan"),
                "ece": ece(conf, on_part),
                "iou_vs_correct_part": point_biserial(on_part, ious),
            }
    return out


def summary_markdown(summary: dict) -> str:
    lines = ["| method | category | n | correct | geometric | semantic | gross | missing | PCK@0.1 | placement IoU | ECE |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, cats in summary.items():
        for c, s in cats.items():
            lines.append(f"| {m} | {c} | {s['n']} | {s['correct']:.2f} | {s['geometric']:.2f} | {s['semantic']:.2f} | "
                         f"{s['gross']:.2f} | {s['missing']:.2f} | {s['pck10']:.2f} | {s['placement_iou']:.2f} | {s['ece']:.2f} |")
    return "\n".join(lines) + "\n"


def evaluate(root: str | Path, categories: list[str], out_dir: str | Path, cfg: EvalConfig | None = None) -> dict:
    cfg = cfg or EvalConfig()
    out = ensure_dir(out_dir)
    ext = build_extractor(cfg.features, cfg.device)
    records, fitted = [], {}
    t0 = time.time()
    for cat in categories:
        ce = CategoryEval(Path(root), cat, cfg, ext)
        fitted[cat] = ce.calibrate()
        recs = ce.run()
        records.extend(recs)
        log.info("%s: %d records (%.0fs elapsed)", cat, len(recs), time.time() - t0)
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        import json

        from ..util import NumpyJSONEncoder
        for r in records:
            f.write(json.dumps(r, cls=NumpyJSONEncoder) + "\n")
    test = [r for r in records if r["split"] == "test"] or records
    summary = {"config": {"masks": cfg.masks, "features": cfg.features, "use_depth": cfg.use_depth,
                          "methods": list(cfg.methods)}, "calibration": fitted, "test": summarize_methods(test),
               "all": summarize_methods(records)}
    dump_json(summary, out / "summary.json")
    (out / "summary.md").write_text("# System evaluation (held-out targets)\n\n" + summary_markdown(summary["test"]),
                                    encoding="utf-8")
    for m in cfg.methods:
        dump_json(build_profile(test, m, source=str(Path(root).as_posix())), out / f"profile_{m}.json")
    return summary
