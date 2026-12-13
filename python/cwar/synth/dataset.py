"""Render procedural instances into the same on-disk layout a real capture produces.

    <root>/<category>/<instance>/
        object.json            category, params, ground-truth part table, task anchors
        splat.ply              3DGS PLY (extra property gt_part for synthetic data)
        train/ test/ live/     cameras.json + rgb/*.png (+ gt/*.png part labels, depth/*.png mm)

A real capture provides splat.ply (any 3DGS trainer) and train/ (images + poses). Ground truth
(gt/, object.json parts and anchors) for real targets comes from annotation in the authoring tool.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry import offset_to_point, part_box, snap_to_points
from ..gs.model import GaussianCloud
from ..gs.raster import Rasterizer
from ..io.cameras import Camera, save_cameras
from ..io.ply import save_gaussians_ply
from ..util import dump_json, ensure_dir, log, rng_from
from .categories import TASKS, SynthObject, make_object


# ----------------------------------------------------------------------------- viewpoints
def _sphere_cam(center, radius, az, el, fov_y, width, height, dist_scale, rng, target_jitter=0.0, roll=0.0, name=""):
    dist = dist_scale * radius / math.sin(math.radians(fov_y) / 2)
    a, e = math.radians(az), math.radians(el)
    eye = center + dist * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
    target = center + target_jitter * radius * rng.uniform(-1, 1, 3)
    return Camera.look_at(eye, target, (0, 1, 0), width, height, fov_y, name, roll_deg=roll)


def capture_views(lo, hi, n: int, rng, width=320, height=240, fov_y=50.0, elevations=(8.0, 28.0, 50.0),
                  prefix="") -> list[Camera]:
    """Phone-capture style orbit: rings at a few elevations, object filling the frame."""
    center, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    cams = []
    for i in range(n):
        el = elevations[i % len(elevations)] + rng.uniform(-4, 4)
        az = 360.0 * i / n + rng.uniform(-6, 6)
        cams.append(_sphere_cam(center, radius, az, el, fov_y, width, height, rng.uniform(0.78, 0.92), rng, 0.04,
                                name=f"{prefix}{i:03d}"))
    return cams


def headset_views(lo, hi, n: int, rng, category: str, width=320, height=240, fov_y=60.0, prefix="") -> list[Camera]:
    """Head-mounted viewpoints of someone standing at the object: front hemisphere, looking down,
    sometimes close enough that the object is cut off, small head roll."""
    center, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    cams = []
    for i in range(n):
        if category == "bicycle":
            side = 0.0 if rng.random() < 0.6 else 180.0  # drive side more often
            az = side + rng.uniform(-70, 70)
        else:
            az = rng.uniform(-70, 70)
        el = rng.uniform(15, 55)
        cams.append(_sphere_cam(center, radius, az, el, fov_y, width, height, rng.uniform(0.6, 1.25), rng, 0.3,
                                roll=rng.normal(0, 4), name=f"{prefix}{i:03d}"))
    return cams


# ----------------------------------------------------------------------------- backgrounds
def procedural_background(h: int, w: int, rng) -> np.ndarray:
    """Wall + floor with texture and a few distractor shapes; float RGB in [0,1]."""
    yy, xx = np.mgrid[0:h, 0:w]
    horizon = int(h * rng.uniform(0.45, 0.75))
    wall = rng.uniform(0.35, 0.9, 3)
    floor = rng.uniform(0.2, 0.7, 3)
    img = np.where((yy < horizon)[..., None], wall, floor).astype(np.float64)
    img *= (1.0 - 0.25 * (yy / h))[..., None]
    img += rng.normal(0, 0.025, (h, w, 3))
    for _ in range(rng.integers(3, 8)):
        col = rng.uniform(0, 1, 3)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = rng.uniform(0.03, 0.18) * w, rng.uniform(0.03, 0.18) * h
        if rng.random() < 0.5:
            m = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
        else:
            m = (np.abs(xx - cx) < rx) & (np.abs(yy - cy) < ry)
        img[m] = 0.7 * col + 0.3 * img[m]
    return np.clip(img, 0, 1)


# ----------------------------------------------------------------------------- rendering
def save_label_png(path: Path, labels: np.ndarray) -> None:
    Image.fromarray(np.asarray(labels, np.uint16)).save(path)


def load_label_png(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path)).astype(np.int32)


def save_depth_png(path: Path, depth_m: np.ndarray) -> None:
    mm = np.clip(np.round(np.nan_to_num(depth_m) * 1000.0), 0, 65535).astype(np.uint16)
    Image.fromarray(mm).save(path)


def load_depth_png(path: str | Path) -> np.ndarray:
    d = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
    d[d <= 0] = np.nan
    return d


def render_set(ras: Rasterizer, gt_part: np.ndarray, n_parts: int, cams: list[Camera], out: Path, rng,
               background: str = "white", save_gt: bool = True) -> None:
    rgb_dir = ensure_dir(out / "rgb")
    gt_dir = ensure_dir(out / "gt") if save_gt else None
    depth_dir = ensure_dir(out / "depth")
    for cam in cams:
        o = ras.render(cam)
        col = o.np("color")
        alpha = o.np("alpha")
        if background == "white":
            img = col + (1.0 - alpha)[..., None]
        elif background == "clutter":
            img = col + (1.0 - alpha)[..., None] * procedural_background(cam.height, cam.width, rng)
        else:
            img = col
        Image.fromarray(np.clip(np.round(img * 255), 0, 255).astype(np.uint8)).save(rgb_dir / f"{cam.name}.png")
        depth = o.np("depth")
        depth[alpha < 0.5] = 0.0
        save_depth_png(depth_dir / f"{cam.name}.png", depth)
        if save_gt:
            lab = ras.render_labels(cam, gt_part, n_parts, min_alpha=0.5)
            save_label_png(gt_dir / f"{cam.name}.png", lab + 1)
    save_cameras(out / "cameras.json", cams)


# ----------------------------------------------------------------------------- ground-truth anchors
def gt_anchor_positions(g: GaussianCloud, part_table: list[dict], steps: list[dict]) -> list[dict]:
    """Place each task step's anchor on this instance: normalised offset in the GT part box, snapped."""
    names = {p["name"]: p["id"] for p in part_table}
    gp = g.extra["gt_part"]
    op = g.opacities()
    out = []
    for k, st in enumerate(steps):
        pid = names.get(st["part"])
        if pid is None:
            out.append({"step": k, "part": st["part"], "part_id": None, "position": None})
            continue
        pts = g.means[(gp == pid) & (op > 0.3)]
        c, h = part_box(pts)
        p, _ = snap_to_points(offset_to_point(c, h, st["offset"]), pts)
        out.append({"step": k, "part": st["part"], "part_id": pid, "position": p.tolist(),
                    "box_center": c.tolist(), "box_half": h.tolist()})
    return out


def generate_instance(category: str, instance: str, root: str | Path, seed: int | None = None,
                      reference: bool = False, n_train: int = 48, n_test: int = 8, n_live: int = 0,
                      res: tuple[int, int] = (320, 240), detail: float = 1.0, device: str | None = None) -> Path:
    rng = rng_from(seed)
    out = ensure_dir(Path(root) / category / instance)
    obj: SynthObject = make_object(category, instance, seed=seed, reference=reference, detail=detail)
    g = obj.to_gaussians(rng)
    save_gaussians_ply(out / "splat.ply", g)
    lo, hi = g.bounds()
    table = obj.part_table()
    task = TASKS[category]
    anchors = gt_anchor_positions(g, table, task["steps"])
    meta = {"category": category, "instance": instance, "reference": reference, "seed": seed,
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in obj.params.items()},
            "parts": table, "n_gaussians": g.n, "bounds": {"min": lo.tolist(), "max": hi.tolist()},
            "up": [0, 1, 0], "front": list(obj.front), "task": {"id": task["id"], "title": task["title"]},
            "anchors_gt": anchors}
    dump_json(meta, out / "object.json")
    ras = Rasterizer(g, device=device)
    w, h = res
    if n_train:
        render_set(ras, g.extra["gt_part"], len(table), capture_views(lo, hi, n_train, rng, w, h, prefix="train_"),
                   out / "train", rng, background="white")
    if n_test:
        # Held-out views use different elevations and random azimuths, so none duplicates a training view.
        test = capture_views(lo, hi, n_test, rng, w, h, elevations=(18.0, 40.0), prefix="test_")
        render_set(ras, g.extra["gt_part"], len(table), test, out / "test", rng, background="white")
    if n_live:
        live = headset_views(lo, hi, n_live, rng, category, w, h, prefix="live_")
        render_set(ras, g.extra["gt_part"], len(table), live, out / "live", rng, background="clutter")
    log.info("generated %s/%s: %d Gaussians, %d parts", category, instance, g.n, len(table))
    return out


def generate_category(category: str, root: str | Path, n_targets: int = 2, seed: int = 0, n_train: int = 48,
                      n_test: int = 8, n_live: int = 40, res=(640, 480), detail: float = 1.0,
                      device: str | None = None, target_train: int = 0) -> list[Path]:
    """One reference instance (captured for authoring) plus n_targets instances with live headset frames.

    Targets only need live frames for the evaluation; give them `target_train` capture views if they
    should be lifted too (e.g. to author on them or to study lifting across instances).
    """
    paths = [generate_instance(category, "ref", root, seed=seed, reference=True, n_train=n_train, n_test=n_test,
                               n_live=0, res=res, detail=detail, device=device)]
    for k in range(n_targets):
        paths.append(generate_instance(category, f"t{k + 1}", root, seed=seed * 100 + k + 1, reference=False,
                                       n_train=target_train, n_test=0, n_live=n_live, res=res, detail=detail,
                                       device=device))
    return paths
