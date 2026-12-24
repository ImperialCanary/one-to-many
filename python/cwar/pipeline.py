"""High-level steps that tie the modules together (used by the CLI, the server and the demo).

    lift_instance()      splat + training views -> part map            (Section 5.1)
    author_guidance()    task steps -> part-anchored guidance package  (Section 5.2)
    export_web()         splat + part map -> runtime assets             (Sections 5.2, 5.4)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import offset_to_point, part_box, point_to_offset, snap_to_points
from .gs.model import GaussianCloud
from .io.cameras import load_cameras
from .io.ply import load_gaussians_ply
from .io.webfmt import save_cwsplat
from .lifting.lift import LiftConfig, Lifter, View, match_to_ground_truth
from .lifting.merge import partmap_stamp
from .lifting.parts import PartMap
from .util import dump_json, ensure_dir, load_json, log

GT_PART_FILE = "gt_part.npy"  # hand-annotated part labels of a real instance, next to its splat.ply


def load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_instance_gaussians(instance_dir: str | Path) -> GaussianCloud:
    """The instance's splat, with ground-truth part labels attached when the instance has any.

    Procedural instances carry ``gt_part`` as an extra property of splat.ply. A real instance gets its labels
    from hand annotation, which stores them next to the splat as gt_part.npy (one int32 per Gaussian, -1 =
    unlabelled), so that splat.ply stays the trainer's file byte for byte.
    """
    d = Path(instance_dir)
    g = load_gaussians_ply(d / "splat.ply")
    side = d / GT_PART_FILE
    if "gt_part" not in g.extra and side.exists():
        gp = np.load(side)
        if gp.shape != (g.n,):
            raise ValueError(f"{side}: labels of shape {gp.shape}, but splat.ply has {g.n} Gaussians. "
                             "The annotation was made on another splat: run it again.")
        g.extra["gt_part"] = gp.astype(np.int32)
    return g


def instance_frame(instance_dir: str | Path, meta: dict | None = None) -> dict:
    """Whether the instance's frame is a canonical object frame: +Y up, metres, +Z the object's front, origin
    on the support under the object. Two instances in canonical frames can be compared without an alignment,
    which is what ``MatchConfig.canonical_frames`` assumes.

    Procedural instances are generated in such a frame. A real capture is in one only when
    scripts/real/prep_instance.py ran with --normalise, which prep.json records; without it +Z points at the
    tripod camera and the origin is under the point the cameras looked at. Anything else is not known to be
    canonical.
    """
    d = Path(instance_dir)
    prep = d / "prep.json"
    if prep.exists():
        norm = load_json(prep).get("normalised")
        out = {"canonical": norm is not None, "source": "prep"}
        if norm is not None:
            out["ambiguous"] = bool(norm.get("ambiguous", False))
        return out
    if meta is None:
        meta = load_json(d / "object.json") if (d / "object.json").exists() else {}
    if "front" in meta and "up" in meta and "params" in meta:
        return {"canonical": True, "source": "synthetic"}
    return {"canonical": False, "source": "unknown"}


def guidance_file(instance_dir: str | Path, lifted: str = "lifted") -> Path:
    """The guidance package authored on an instance's part map: guidance.json for lifted/, and
    guidance.<folder>.json for a part map kept in another folder (a merge written beside lifted/), because
    anchors refer to part ids and box offsets of one particular map."""
    return Path(instance_dir) / ("guidance.json" if lifted == "lifted" else f"guidance.{lifted}.json")


def split_frames(instance_dir: str | Path, split: str) -> list[dict]:
    """List frames of a split: camera plus paths to rgb, gt labels and depth when present."""
    d = Path(instance_dir) / split
    cams = load_cameras(d / "cameras.json")
    out = []
    for c in cams:
        stem = Path(c.name).stem
        rgb = d / "rgb" / f"{stem}.png"
        if not rgb.exists():
            cand = list((d / "rgb").glob(f"{stem}.*")) if (d / "rgb").exists() else []
            rgb = cand[0] if cand else d / "images" / c.name
        gt = d / "gt" / f"{stem}.png"
        depth = d / "depth" / f"{stem}.png"
        out.append({"camera": c, "name": stem, "rgb": rgb, "gt": gt if gt.exists() else None,
                    "depth": depth if depth.exists() else None})
    return out


def make_mask_source(kind: str, device: str | None = None, seed: int = 0, **kw):
    """kind: 'sam' | 'gt' | 'gt-noisy' (ground truth with SAM-like corruption)."""
    from .perception.masks import OracleMaskGenerator

    if kind == "sam":
        from .synth.dataset import load_label_png, save_label_png

        state: dict = {}

        def run_sam(fr, img):
            # SAM is the slow step, so masks are cached next to the images (<split>/sam/<frame>.png).
            cache = Path(fr["rgb"]).parent.parent / "sam" / f"{fr['name']}.png"
            if cache.exists():
                return load_label_png(cache)
            if "sam" not in state:
                from .perception.sam_amg import FastSamAMG

                state["sam"] = FastSamAMG(device=device, **kw)
            lab = state["sam"](img)
            cache.parent.mkdir(parents=True, exist_ok=True)
            save_label_png(cache, lab)
            return lab

        return run_sam, {"name": "sam", "impl": "fast-amg", "model": "facebook/sam-vit-base", **kw}
    if kind == "gt":
        orc = OracleMaskGenerator(seed=seed)
        return lambda fr, img: orc(_gt(fr)), {"name": "gt"}
    if kind == "gt-noisy":
        params = dict(p_merge=0.08, p_split=0.06, p_drop=0.05, erode=1)
        params.update(kw)
        orc = OracleMaskGenerator(seed=seed, **params)
        return lambda fr, img: orc(_gt(fr)), {"name": "gt-noisy", **params}
    raise ValueError(f"unknown mask source {kind!r}")


def _gt(fr: dict) -> np.ndarray:
    if fr["gt"] is None:
        raise FileNotFoundError(f"no ground-truth labels for frame {fr['name']}")
    from .synth.dataset import load_label_png

    return load_label_png(fr["gt"])


def build_views(instance_dir: str | Path, split: str = "train", masks: str = "gt", extractor=None,
                device: str | None = None, max_views: int | None = None, mask_kw: dict | None = None,
                seed: int = 0) -> tuple[list[View], dict]:
    frames = split_frames(instance_dir, split)
    if max_views:
        frames = frames[:: max(1, len(frames) // max_views)][:max_views]
    mask_fn, mask_info = make_mask_source(masks, device=device, seed=seed, **(mask_kw or {}))
    views = []
    for fr in frames:
        img = load_image(fr["rgb"])
        lab = mask_fn(fr, img)
        grid = extractor.extract(img).half().cpu() if extractor is not None else None
        views.append(View(camera=fr["camera"], labels=lab, feat_grid=grid, name=fr["name"]))
    return views, mask_info


def lift_instance(instance_dir: str | Path, masks: str = "sam", features: str = "dinov2", device: str | None = None,
                  cfg: LiftConfig | None = None, out_dir: str | Path | None = None, max_views: int | None = None,
                  mask_kw: dict | None = None, extractor=None, seed: int = 0) -> PartMap:
    from .perception.features import build_extractor

    instance_dir = Path(instance_dir)
    g = load_gaussians_ply(instance_dir / "splat.ply")
    if extractor is None and features:
        extractor = build_extractor(features, device)
    views, mask_info = build_views(instance_dir, "train", masks, extractor, device, max_views, mask_kw, seed)
    res = Lifter(g, cfg, device).run(views, feature_info=extractor.info() if extractor is not None else {})
    pm = res.partmap
    pm.meta["masks"] = mask_info
    pm.meta["source"] = str(instance_dir.as_posix())
    obj_json = instance_dir / "object.json"
    if "gt_part" in g.extra and obj_json.exists():
        report = match_to_ground_truth(pm, g.extra["gt_part"], load_json(obj_json)["parts"],
                                       observable=observable_gt_parts(instance_dir, "train"))
        log.info("lifting vs ground truth: mean best IoU %.3f, ARI %.3f, %d/%d parts named", report["mean_best_iou"],
                 report["ari"], report["n_named"], report["n_gt"])
    pm.save(Path(out_dir) if out_dir else instance_dir / "lifted")
    return pm


def observable_gt_parts(instance_dir: str | Path, split: str = "train", min_px: int = 12, min_views: int = 2) -> set[int]:
    """Ground-truth parts that are visible enough in a split to be liftable at all."""
    from .synth.dataset import load_label_png

    counts: dict[int, int] = {}
    for fr in split_frames(instance_dir, split):
        if fr["gt"] is None:
            continue
        ids, px = np.unique(load_label_png(fr["gt"]), return_counts=True)
        for i, c in zip(ids, px):
            if i > 0 and c >= min_px:
                counts[int(i) - 1] = counts.get(int(i) - 1, 0) + 1
    return {k for k, v in counts.items() if v >= min_views}


# ----------------------------------------------------------------------------- authoring
def anchor_from_point(pm: PartMap, g: GaussianCloud, part_id: int, point: np.ndarray) -> dict:
    """Store an anchor as (part identity, normalised offset in the part's object-aligned box)."""
    part = pm.parts[part_id]
    pts = g.means[pm.gaussian_part == part_id]
    snapped, _ = snap_to_points(point, pts) if len(pts) else (np.asarray(point, float), -1)
    off = point_to_offset(np.asarray(part.box_center), np.asarray(part.box_half), snapped)
    return {"part_id": int(part_id), "part_name": part.name, "part_label": part.display,
            "offset": np.round(off, 5).tolist(), "position": snapped.tolist()}


def anchor_position(pm: PartMap, g: GaussianCloud | None, anchor: dict, part_id: int | None = None) -> np.ndarray:
    """Inverse of anchor_from_point on any part map (used to re-express an anchor on another part)."""
    pid = anchor["part_id"] if part_id is None else part_id
    part = pm.parts[pid]
    p = offset_to_point(np.asarray(part.box_center), np.asarray(part.box_half), anchor["offset"])
    if g is not None:
        pts = g.means[pm.gaussian_part == pid]
        if len(pts):
            p, _ = snap_to_points(p, pts)
    return p


def author_guidance(instance_dir: str | Path, pm: PartMap | None = None, task: dict | None = None,
                    out: str | Path | None = None, guidance_id: str | None = None) -> dict:
    """Build a guidance package for a reference from the right spots of its task (object.json, anchors_gt):
    generated for a procedural reference, marked by hand on a real machine.

    This mirrors what an author does in the authoring tool: pick the named part, click the spot.
    The clicked spot is the ground-truth anchor of the step on this instance. ``guidance_id`` names the
    package when several references share one task (the default is the task's id).
    """
    from .synth.categories import TASKS

    instance_dir = Path(instance_dir)
    meta = load_json(instance_dir / "object.json")
    pm = pm or PartMap.load(instance_dir / "lifted")
    g = load_gaussians_ply(instance_dir / "splat.ply")
    # a hand-annotated real instance carries its task (the steps and their parts) in object.json
    task = task or (meta["task"] if "steps" in meta.get("task", {}) else None) or TASKS[meta["category"]]
    anchors_gt = meta["anchors_gt"]
    anchors, steps = [], []
    for k, st in enumerate(task["steps"]):
        gt = anchors_gt[k]
        if gt["position"] is None:
            continue
        point = np.asarray(gt["position"])
        # the lifted part the author would click: the part owning the Gaussians nearest the spot
        assigned = np.nonzero(pm.gaussian_part >= 0)[0]
        _, i = snap_to_points(point, g.means[assigned])
        pid = int(pm.gaussian_part[assigned[i]])
        a = anchor_from_point(pm, g, pid, point)
        a.update({"id": f"a{k + 1}", "content": {"type": "instruction", "text": st["text"], "step": k + 1},
                  "gt_part_name": st["part"]})
        anchors.append(a)
        steps.append({"id": f"s{k + 1}", "anchor": a["id"], "text": st["text"], "target_part": st["part"]})
    pkg = {"format": "cw-guidance", "version": 1, "id": guidance_id or task["id"], "title": task["title"],
           "category": meta["category"], "reference_instance": f"{meta['category']}/{meta['instance']}",
           "anchors": anchors, "steps": steps,
           "task": task["id"],  # anchor k+1 is step k of this task: what a target's spots are matched by
           "partmap": partmap_stamp(pm)}  # the part map the anchors' ids and offsets refer to
    dump_json(pkg, out or (instance_dir / "guidance.json"))
    return pkg


# ----------------------------------------------------------------------------- web export
def export_web(instance_dir: str | Path, out_dir: str | Path, pm: PartMap | None = None,
               use_gt_parts: bool = False) -> dict:
    """Write the runtime assets for one instance: splat.cwsplat, partmap.json, and points per part.

    use_gt_parts exports the ground-truth part table instead of the lifted one -- used for *target*
    instances in studies, where the experimenter has annotated which physical part is which.
    """
    instance_dir = Path(instance_dir)
    out_dir = ensure_dir(out_dir)
    g = load_instance_gaussians(instance_dir)
    meta = load_json(instance_dir / "object.json") if (instance_dir / "object.json").exists() else {}
    if use_gt_parts:
        part_of = g.extra["gt_part"].astype(np.int32)
        table = meta["parts"]
        web = gt_partmap_web(g, part_of, table)
    else:
        pm = pm or PartMap.load(instance_dir / "lifted")
        part_of = pm.gaussian_part
        web = pm.to_web()
        # ties this export to one part map: a guidance package or a server holding another map can be refused
        web["partmap_stamp"] = partmap_stamp(pm)
    save_cwsplat(out_dir / "splat.cwsplat", g, part_of, meta={"category": meta.get("category"),
                                                               "instance": meta.get("instance")})
    # surface samples per part, for the pixel lift and client scoring of live placements, touches, AOIs and
    # highlights in the runtime
    rng = np.random.default_rng(0)
    pts = {}
    op = g.opacities()
    for p in web["parts"]:
        idx = surface_samples(g.means, np.nonzero((part_of == p["id"]) & (op > 0.3))[0], rng)
        pts[str(p["id"])] = np.round(g.means[idx], 4).tolist()
    web["points"] = pts
    web["points_voxel_m"] = POINTS_VOXEL_M
    lo, hi = g.bounds()
    web["bounds"] = {"min": lo.tolist(), "max": hi.tolist()}
    web["category"] = meta.get("category")
    web["instance"] = meta.get("instance")
    web["role"] = "target" if use_gt_parts else "reference"
    web["source"] = instance_dir.resolve().as_posix()  # capture folder (lifted descriptors live there)
    web["frame"] = instance_frame(instance_dir, meta)
    web["task"] = (meta.get("task") or {}).get("id")
    # the product model of a real machine (two units of one model share it): which calibration applies to a
    # reference/target pair depends on whether they are the same model. Procedural instances have none.
    web["model"] = meta.get("model")
    if use_gt_parts and meta.get("anchors_gt"):
        # The right spot of each task step on this instance: generated for procedural objects, marked by hand on
        # a real machine. A live placement is scored against it. "step" counts from 0, like the task's steps.
        web["spots"] = [{"step": int(a["step"]), "part": a.get("part"), "part_id": int(a["part_id"]),
                         "position": [float(x) for x in a["position"]]}
                        for a in meta["anchors_gt"] if a.get("part_id") is not None and a.get("position") is not None]
    if "anchors_gt" in meta:
        web["landmarks"] = default_landmarks(web)
    dump_json(web, out_dir / "partmap.json", indent=None)
    return web


POINTS_VOXEL_M = 0.004  # one exported surface sample per occupied voxel of this size
POINTS_MIN = 400  # a part with fewer voxels keeps up to this many of its own Gaussians, as exports always did
POINTS_CAP = 20000  # most samples of one part: beyond it the voxel grows until the part fits


def surface_samples(means: np.ndarray, idx: np.ndarray, rng: np.random.Generator, voxel_m: float = POINTS_VOXEL_M,
                    n_min: int = POINTS_MIN, cap: int = POINTS_CAP) -> np.ndarray:
    """The exported samples of one part (indices into ``means``): one Gaussian per occupied voxel.

    The runtime lifts a pixel onto the part map along the camera ray, taking the front-most sample in a cylinder
    whose radius is the part's sample spacing, clamped to 4 to 15 mm (LIFT_RADII_M in web/src/lib/partmap.ts).
    With a fixed 400 random samples a large part (a machine's body) had them 5 to 6 mm apart, so the ray passed
    between them and landed on a part behind it. One sample per occupied voxel keeps them within about
    ``voxel_m`` of each other wherever the part's Gaussians are at least that dense (a median spacing of 2.4 to
    3 mm on the real machines), however large the part, up to ``cap`` samples, beyond which the voxel grows;
    where the Gaussians lie further apart (the procedural cabinet's panels, 7.5 to 12 mm), so do the samples.
    A small part keeps up to ``n_min`` of its Gaussians: a thin part (a steam wand) with fewer voxels than that
    keeps one Gaussian per voxel and random others on top, so it has no holes that its voxels would have filled.
    """
    idx = np.asarray(idx)
    if len(idx) == 0:
        return idx
    order = idx[rng.permutation(len(idx))]  # which Gaussian of a voxel is kept: random, reproducible
    v = voxel_m
    while True:
        _, first = np.unique(np.floor(means[order] / v).astype(np.int64), axis=0, return_index=True)
        if len(first) <= cap:
            break
        v *= 1.25
    sel = order[np.sort(first)]
    more = min(len(idx), n_min) - len(sel)
    if more > 0:
        sel = np.r_[sel, rng.choice(np.setdiff1d(idx, sel), more, replace=False)]
    return sel


def gt_partmap_web(g: GaussianCloud, part_of: np.ndarray, table: list[dict]) -> dict:
    """A runtime part map built from ground-truth labels (contact adjacency, boxes, OBBs)."""
    from scipy.spatial import cKDTree

    from .lifting.parts import distinct_colors

    P = len(table)
    colors = distinct_colors(P)
    parts = []
    for t in table:
        pid = t["id"]
        pts = g.means[part_of == pid]
        c, h = part_box(pts)
        if len(pts) >= 3:
            X = pts - pts.mean(0)
            _, _, vt = np.linalg.svd(X, full_matrices=False)
            proj = X @ vt.T
            oh = np.maximum(0.5 * (proj.max(0) - proj.min(0)), 1e-3)
            oc = pts.mean(0) + vt.T @ (0.5 * (proj.max(0) + proj.min(0)))
        else:
            vt, oh, oc = np.eye(3), np.full(3, 1e-3), c
        parts.append({"id": pid, "name": t["name"], "concept": t["concept"], "label": t.get("label", t["name"]),
                      "n": int(len(pts)), "centroid": (pts.mean(0) if len(pts) else c).tolist(), "box_center": c.tolist(),
                      "box_half": h.tolist(), "obb_center": oc.tolist(), "obb_axes": vt.tolist(), "obb_half": oh.tolist(),
                      "color": colors[pid].tolist()})
    tree = cKDTree(g.means)
    d, _ = tree.query(g.means, k=2)
    r = 3.0 * float(np.median(d[:, 1]))
    pairs = tree.query_pairs(r, output_type="ndarray")
    a, b = part_of[pairs[:, 0]], part_of[pairs[:, 1]]
    ok = (a != b) & (a >= 0) & (b >= 0)
    C = np.zeros((P, P), np.int64)
    np.add.at(C, (a[ok], b[ok]), 1)
    C = C + C.T
    edges = [[i, j, float(min(1.0, C[i, j] / max(1, min(parts[i]["n"], parts[j]["n"]))))]
             for i in range(P) for j in range(i + 1, P) if C[i, j] >= 3]
    return {"format": "cw-partmap-web", "version": 1, "parts": parts, "edges": edges,
            "object_frame": np.eye(4).tolist()}


def default_landmarks(web: dict, n: int = 4) -> list[dict]:
    """Registration landmarks: extreme points of large, rigid parts (the experimenter touches these)."""
    pts = []
    for p in web["parts"]:
        for q in web["points"].get(str(p["id"]), []):
            pts.append((q, p["label"]))
    if not pts:
        return []
    P = np.array([q for q, _ in pts])
    picks = []
    for f in (lambda x: x[:, 0] + x[:, 1] + x[:, 2], lambda x: -x[:, 0] + x[:, 1] + x[:, 2],
              lambda x: x[:, 0] - x[:, 1] + x[:, 2], lambda x: -x[:, 0] - x[:, 1] - x[:, 2]):
        i = int(np.argmax(f(P)))
        picks.append({"id": f"L{len(picks) + 1}", "position": P[i].tolist(), "hint": f"corner of the {pts[i][1]}"})
    return picks[:n]
