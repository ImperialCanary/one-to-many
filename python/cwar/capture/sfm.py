"""Structure from motion on the selected frames (pycolmap), and what the camera path covered.

Coverage is measured around the object rather than in COLMAP's arbitrary frame:

* **up** is minus the mean camera "down" axis (the phone is held upright while filming);
* the **object centre** is the point closest to every optical axis (the camera keeps the object in view);
* **azimuth** is measured around that centre, 0 deg where the first registered frame stood (the protocol
  starts at the front); **elevation** is the camera's angle above the centre.

Rings are found by unwrapping azimuth over time: each full 360 deg of travel starts a new ring.
"""
from __future__ import annotations

import math
import shutil
import struct
import time
from pathlib import Path

import numpy as np


def run_colmap(image_dir: str | Path, sfm_dir: str | Path, *, per_folder: bool = False, do_map: bool = True,
               camera_model: str = "SIMPLE_RADIAL", max_image_size: int = 1920, max_features: int = 8192,
               focal: float | None = None) -> tuple[dict, dict]:
    """Extract SIFT, match exhaustively, map incrementally (unless `do_map` is False).

    Returns ({model id: Reconstruction}, timings). The extraction settings must stay the same for
    clip and joint runs: `align` relies on the keypoints being identical in both databases.
    `focal` fixes the focal length (pixels). Close-up, one-sided step videos barely constrain it
    (IMG_1826 came out at 1205 px instead of the ~1660 px of every orbit filmed at 1x on the same
    phones), so borrow it from a scan filmed with the same phone and zoom.
    """
    import json as _json
    import pycolmap as p

    sfm_dir = Path(sfm_dir)
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db = sfm_dir / "database.db"
    if db.exists():
        db.unlink()
    sparse = sfm_dir / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    ro = p.ImageReaderOptions()
    ro.camera_model = camera_model
    eo = p.FeatureExtractionOptions()
    eo.max_image_size = max_image_size
    eo.sift.max_num_features = max_features
    mode = p.CameraMode.PER_FOLDER if per_folder else p.CameraMode.SINGLE
    timings = {}
    t0 = time.time()
    p.extract_features(str(db), str(image_dir), camera_mode=mode, reader_options=ro, extraction_options=eo)
    timings["extract_s"] = round(time.time() - t0)
    (sfm_dir / "settings.json").write_text(_json.dumps({"camera_model": camera_model, "max_image_size": max_image_size,
                                                        "max_features": max_features, "focal_fixed_px": focal}))
    if focal:
        d = p.Database.open(str(db)) if hasattr(p.Database, "open") else p.Database(str(db))
        for c in d.read_all_cameras():
            prm = np.array(c.params, dtype=float)
            prm[0] = focal
            c.params = prm
            c.has_prior_focal_length = True
            d.update_camera(c)
        d.close()
    t1 = time.time()
    p.match_exhaustive(str(db))
    timings["match_s"] = round(time.time() - t1)
    if not do_map:
        return {}, timings
    t2 = time.time()
    opts = p.IncrementalPipelineOptions()
    if focal:
        opts.ba_refine_focal_length = False
    maps = p.incremental_mapping(str(db), str(image_dir), str(sparse), options=opts)
    timings["map_s"] = round(time.time() - t2)
    return maps, timings


# ----------------------------------------------------------------------------- pose geometry
def _poses(rec) -> list[dict]:
    out = []
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = np.array(cfw.rotation.matrix())
        t = np.array(cfw.translation)
        out.append({"name": im.name.replace("\\", "/"), "R": R, "t": t, "C": np.array(im.projection_center()),
                    "camera_id": int(im.camera_id)})
    return out


def frame_time(name: str, fps: float) -> float:
    return int(Path(name).stem) / fps


def clip_of(name: str) -> str:
    parts = name.replace("\\", "/").split("/")
    return parts[-2] if len(parts) > 1 else ""


def object_frame(poses: list[dict]) -> dict:
    """Up vector, object centre and the horizontal axes used for azimuth."""
    Rs = np.array([p["R"] for p in poses])
    Cs = np.array([p["C"] for p in poses])
    up = -np.mean([R.T @ np.array([0.0, 1.0, 0.0]) for R in Rs], axis=0)
    up /= np.linalg.norm(up)
    dirs = np.array([R.T @ np.array([0.0, 0.0, 1.0]) for R in Rs])
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(Cs, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    X = np.linalg.solve(A, b)
    first = min(poses, key=lambda p: (clip_of(p["name"]), int(Path(p["name"]).stem)))
    h0 = first["C"] - X
    h0 = h0 - (h0 @ up) * up
    e1 = h0 / np.linalg.norm(h0)
    e2 = np.cross(up, e1)
    return {"up": up, "centre": X, "e1": e1, "e2": e2, "cam_dist_median": float(np.median(np.linalg.norm(Cs - X, axis=1)))}


def with_up(frame: dict, poses: list[dict], up: np.ndarray) -> dict:
    """The same object frame with a better up vector (the support-plane normal); azimuth 0 stays at the first frame."""
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    X = frame["centre"]
    first = min(poses, key=lambda p: (clip_of(p["name"]), int(Path(p["name"]).stem)))
    h0 = first["C"] - X
    h0 = h0 - (h0 @ up) * up
    e1 = h0 / np.linalg.norm(h0)
    return {**frame, "up": up, "e1": e1, "e2": np.cross(up, e1),
            "camera_up_vs_plane_deg": round(float(np.degrees(np.arccos(np.clip(frame["up"] @ up, -1, 1)))), 2)}


def _largest_gap(az: np.ndarray) -> float:
    if len(az) == 0:
        return 360.0
    s = np.sort(az % 360)
    g = np.diff(np.concatenate([s, [s[0] + 360]]))
    return round(float(g.max()), 1)


def _gap_span(az: np.ndarray) -> list[float]:
    s = np.sort(az % 360)
    g = np.diff(np.concatenate([s, [s[0] + 360]]))
    k = int(np.argmax(g))
    return [round(float(s[k]), 1), round(float((s[k] + g[k]) % 360), 1)]


def coverage(poses: list[dict], frame: dict, fps_by_clip: dict[str, float]) -> dict:
    up, X, e1, e2 = frame["up"], frame["centre"], frame["e1"], frame["e2"]
    dmed = frame["cam_dist_median"]
    per = []
    for p in poses:
        rel = p["C"] - X
        h = float(rel @ up)
        horiz = rel - h * up
        clip = clip_of(p["name"])
        fwd = p["R"][2]  # optical axis in world
        per.append({"name": p["name"], "clip": clip, "t": round(frame_time(p["name"], fps_by_clip.get(clip, 30.0)), 2),
                    "az": round(float(math.degrees(math.atan2(horiz @ e2, horiz @ e1)) % 360), 1),
                    "elev": round(float(math.degrees(math.atan2(h, np.linalg.norm(horiz)))), 1),
                    "pitch": round(float(math.degrees(math.asin(np.clip(-(fwd @ up), -1, 1)))), 1),
                    "dist": round(float(np.linalg.norm(rel) / dmed), 3)})
    per.sort(key=lambda q: (q["clip"], q["t"]))
    rings_all = []
    for clip in sorted({q["clip"] for q in per}):
        seq = [q for q in per if q["clip"] == clip]
        cum = [0.0]
        for a, b in zip(seq, seq[1:]):
            cum.append(cum[-1] + ((b["az"] - a["az"] + 180) % 360 - 180))
        direction = 1.0 if cum[-1] >= 0 else -1.0
        for q, c in zip(seq, cum):
            q["ring"] = int(max(0.0, direction * c) // 360)
        for r in sorted({q["ring"] for q in seq}):
            sel = [q for q in seq if q["ring"] == r]
            az = np.array([q["az"] for q in sel])
            el = np.array([q["elev"] for q in sel])
            rings_all.append({"clip": clip, "ring": r, "n": len(sel), "t": [sel[0]["t"], sel[-1]["t"]],
                              "elev_median": round(float(np.median(el)), 1), "elev_range": [round(float(el.min()), 1), round(float(el.max()), 1)],
                              "pitch_median": round(float(np.median([q["pitch"] for q in sel])), 1),
                              "dist_median": round(float(np.median([q["dist"] for q in sel])), 2),
                              "largest_azimuth_gap_deg": _largest_gap(az), "gap_between_deg": _gap_span(az) if len(az) else None})
    az_all = np.array([q["az"] for q in per])
    el_all = np.array([q["elev"] for q in per])
    turns = {}
    for clip in sorted({q["clip"] for q in per}):
        seq = [q for q in per if q["clip"] == clip]
        tot = sum(((b["az"] - a["az"] + 180) % 360 - 180) for a, b in zip(seq, seq[1:]))
        turns[clip or "-"] = round(abs(tot) / 360, 2)
    bands = {}
    for name, lo, hi in (("below centre (<0 deg)", -90, 0), ("low (0-20 deg)", 0, 20), ("mid (20-40 deg)", 20, 40), ("high (>40 deg)", 40, 91)):
        sel = az_all[(el_all >= lo) & (el_all < hi)]
        bands[name] = {"n": int(len(sel)), "largest_azimuth_gap_deg": _largest_gap(sel) if len(sel) else 360.0}
    pitch_all = np.array([q["pitch"] for q in per])
    return {"per_image": per, "rings": rings_all, "turns": turns, "elevation_bands": bands,
            "elev_min": round(float(el_all.min()), 1), "elev_max": round(float(el_all.max()), 1),
            "pitch_median": round(float(np.median(pitch_all)), 1),
            "pitch_range": [round(float(pitch_all.min()), 1), round(float(pitch_all.max()), 1)],
            "largest_azimuth_gap_deg": _largest_gap(az_all), "largest_gap_between_deg": _gap_span(az_all)}


def missing_spans(all_names: list[str], registered: set[str], fps_by_clip: dict[str, float], window_s: float) -> list[dict]:
    """Group unregistered frames into time spans per clip."""
    spans = []
    for clip in sorted({clip_of(n) for n in all_names}):
        fps = fps_by_clip.get(clip, 30.0)
        names = sorted((n for n in all_names if clip_of(n) == clip), key=lambda n: int(Path(n).stem))
        cur = None
        for n in names:
            t = frame_time(n, fps)
            if n in registered:
                if cur:
                    spans.append(cur)
                    cur = None
                continue
            if cur is None:
                cur = {"clip": clip, "start_s": round(t, 1), "end_s": round(t + window_s, 1), "frames": 1}
            else:
                cur["end_s"] = round(t + window_s, 1)
                cur["frames"] += 1
        if cur:
            spans.append(cur)
    return spans


# ----------------------------------------------------------------------------- scene measurements
def table_and_extents(rec, poses: list[dict], frame: dict, extents: bool = True, only_images: set | None = None) -> dict:
    """Support plane (RANSAC, normal near up, below the object centre), object extents above it, and
    blue ruler-like clusters.

    Everything is in model units. The extents are rough: they take sparse points in a vertical
    cylinder around the centre, so clutter inside that cylinder inflates them. They are only
    meaningful when the camera went around the object (otherwise the centre is poorly fixed).
    `only_images` restricts the points to those seen by these images (the scan, in a joint model:
    a step video's view of the floor or a rug would otherwise outvote the table).
    """
    pts = list(rec.points3D.values())
    if only_images is not None:
        pts = [q for q in pts if any(e.image_id in only_images for e in q.track.elements)]
    if len(pts) < 50:
        return {}
    P = np.array([q.xyz for q in pts])
    col = np.array([q.color for q in pts]).astype(float) / 255.0
    up, X, e1, e2 = frame["up"], frame["centre"], frame["e1"], frame["e2"]
    camd = frame["cam_dist_median"]
    near = P[np.linalg.norm(P - X, axis=1) < 3 * camd]
    rng = np.random.default_rng(0)
    best_n, best = 0, None
    thr = 0.004 * camd
    for _ in range(4000):
        s = near[rng.choice(len(near), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ up) < 0.8:  # one-sided clips bias the camera up by their mean pitch (~25 deg)
            continue
        n = n if n @ up > 0 else -n
        if (X - s[0]) @ n <= 0:  # the support plane is below the object centre
            continue
        cnt = int((np.abs((near - s[0]) @ n) < thr).sum())
        if cnt > best_n:
            best_n, best = cnt, (n, s[0])
    if best is None:
        return {"plane": None}
    n, p0 = best
    # The dominant level plane can be the floor (white tables clip and lose texture). The support is
    # the highest well-populated level slab below the object centre, i.e. the table top.
    hs = (near - p0) @ n
    hc = float((X - p0) @ n)
    outside = np.linalg.norm((near - X) - np.outer((near - X) @ n, n), axis=1) > 0.25 * camd

    def highest_slab(min_count: int, min_outside: int):
        for b in np.arange(0.2 * camd, hc - 2 * thr, thr / 2)[::-1]:  # a floor-to-table gap, not a tray or mat
            slab = np.abs(hs - b) < thr
            if int(slab.sum()) >= min_count and int((slab & outside).sum()) >= min_outside:
                cand = np.arange(b - 2 * thr, b + thr / 4, thr / 4)
                counts = [int((np.abs(hs - c) < thr).sum()) for c in cand]
                return float(cand[int(np.argmax(counts))]), int(max(counts))
        return None

    # A textured wooden floor can hold several times the points of a white table top. When no slab
    # reaches a quarter of the floor's count, accept a sparser one (a tenth) if enough of it lies
    # beyond the machine's footprint, as a table top does and a drip tray or cup rest does not.
    found = (highest_slab(max(150, int(0.25 * best_n)), 0)
             or highest_slab(max(150, int(0.1 * best_n)), max(75, int(0.05 * best_n))))
    off, cnt_at = found if found else (0.0, best_n)
    p0 = p0 + off * n
    out: dict = {"plane": {"inliers": cnt_at, "normal_vs_up_deg": round(float(np.degrees(np.arccos(np.clip(n @ up, -1, 1)))), 2),
                           "centre_height": round(float((X - p0) @ n), 4), "centre_height_over_cam_dist": round(float((X - p0) @ n) / camd, 3),
                           "dominant_plane_below": round(off, 4), "dominant_plane_inliers": best_n,
                           "normal": n.tolist(), "point": p0.tolist()}}
    h = (P - p0) @ n
    horiz = (P - X) - np.outer((P - X) @ n, n)
    r = np.linalg.norm(horiz, axis=1)
    sel = (h > thr) & (r < 0.35 * camd)
    if not extents:
        out["object_extents"] = None
    elif sel.sum() > 30:
        M = P[sel] - X
        ext = lambda v: float(np.percentile(v, 99) - np.percentile(v, 1))  # noqa: E731
        out["object_extents"] = {"points": int(sel.sum()), "height": round(float(np.percentile(h[sel], 99.5)), 4),
                                 "width": round(ext(M @ e2), 4), "depth": round(ext(M @ e1), 4)}
    # blue, saturated, on-plane points, clustered by single linkage
    mx, mn = col.max(1), col.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    d = np.maximum(mx - mn, 1e-6)
    rr, gg, bb = col.T
    hue = np.where(mx == rr, ((gg - bb) / d) % 6, np.where(mx == gg, (bb - rr) / d + 2, (rr - gg) / d + 4)) * 60
    blue = (hue > 170) & (hue < 215) & (sat > 0.45) & (mx > 0.35) & (np.abs(h) < 0.02 * camd)
    B = P[blue]
    rulers = []
    if len(B) >= 30:
        lab = -np.ones(len(B), int)
        k = 0
        rad = 0.02 * camd
        for i in range(len(B)):
            if lab[i] >= 0:
                continue
            stack = [i]
            lab[i] = k
            while stack:
                j = stack.pop()
                nb = np.where((lab < 0) & (np.linalg.norm(B - B[j], axis=1) < rad))[0]
                lab[nb] = k
                stack.extend(nb.tolist())
            k += 1
        for c in sorted(range(k), key=lambda c: -(lab == c).sum())[:3]:
            Q = B[lab == c]
            if len(Q) < 30:
                continue
            m = Q.mean(0)
            _u, _s, vt = np.linalg.svd(Q - m)
            t = (Q - m) @ vt[0]
            L = float(np.percentile(t, 99.5) - np.percentile(t, 0.5))
            W = float(np.percentile((Q - m) @ vt[1], 97.5) - np.percentile((Q - m) @ vt[1], 2.5))
            if W / max(L, 1e-9) < 0.25:
                rulers.append({"points": int(len(Q)), "length": round(L, 4), "width_over_length": round(W / L, 3),
                               "axis_vs_front_deg": round(float(np.degrees(np.arccos(abs(vt[0] @ e2)))), 1)})
    out["blue_ruler_candidates"] = rulers
    return out


def shared_tracks(rec, frame: dict, plane: dict | None) -> dict:
    """3D points seen from more than one clip, and how many of them lie on the object.

    Clips can register through the room (table, sofa) alone. Shared points on the object itself mean
    the object did not move between the clips, so a step video's poses are valid relative to the
    scanned machine.
    """
    up, X = frame["up"], frame["centre"]
    camd = frame["cam_dist_median"]
    if plane:
        n, p0 = np.asarray(plane["normal"]), np.asarray(plane["point"])
    else:
        n, p0 = up, X - 0.2 * camd * up
    clip_by_image = {i: clip_of(rec.image(i).name.replace("\\", "/")) for i in rec.reg_image_ids()}
    total = on_obj = 0
    for pt in rec.points3D.values():
        clips = {clip_by_image.get(el.image_id) for el in pt.track.elements}
        clips.discard(None)
        if len(clips) < 2:
            continue
        total += 1
        P = np.asarray(pt.xyz)
        h = (P - p0) @ n
        r = np.linalg.norm((P - X) - ((P - X) @ n) * n)
        on_obj += int(h > 0.004 * camd and r < 0.35 * camd)
    return {"points_seen_by_several_clips": total, "on_object": on_obj}


# ----------------------------------------------------------------------------- exports
def export_cameras(rec, poses: list[dict], path: Path) -> None:
    """Registered cameras in cwar's own format (`cwar.io.cameras.load_cameras` reads it). Distortion is dropped."""
    import json

    cams = []
    for p in sorted(poses, key=lambda q: q["name"]):
        cam = rec.cameras[p["camera_id"]]
        prm = list(np.asarray(cam.params, dtype=float))
        model = str(cam.model).split(".")[-1]
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = prm[0]
            cx, cy = prm[1], prm[2]
        else:
            fx, fy, cx, cy = prm[:4]
        w2c = np.eye(4)
        w2c[:3, :3] = p["R"]
        w2c[:3, 3] = p["t"]
        cams.append({"name": p["name"], "width": int(cam.width), "height": int(cam.height), "fx": round(fx, 3), "fy": round(fy, 3),
                     "cx": round(cx, 3), "cy": round(cy, 3), "w2c": np.round(w2c, 7).tolist()})
    path.write_text(json.dumps({"format": "cw-cameras", "note": "COLMAP world frame; SIMPLE_RADIAL k1 dropped", "cameras": cams}, indent=0))


def export_points_ply(rec, path: Path) -> int:
    pts = list(rec.points3D.values())
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        for q in pts:
            x, y, z = (float(v) for v in q.xyz)
            r, g, b = (int(v) for v in q.color)
            f.write(struct.pack("<fffBBB", x, y, z, r, g, b))
    return len(pts)


def camera_summary(rec) -> list[dict]:
    out = []
    for cid, cam in rec.cameras.items():
        out.append({"id": int(cid), "model": str(cam.model).split(".")[-1], "width": int(cam.width), "height": int(cam.height),
                    "params": [round(float(v), 4) for v in cam.params]})
    return out


def collapsed_centres(rec) -> dict:
    """Registered images that share one camera centre.

    A degenerate (panorama-like) solution can put many frames of a walking camera at the same point,
    with a low reprojection error. Such a model must not be used for poses or scale.
    """
    ids = list(rec.reg_image_ids())
    if not ids:
        return {"largest_group": 0, "fraction": 0.0, "by_clip": {}}
    C = np.array([rec.image(i).projection_center() for i in ids])
    scale = float(np.median(np.linalg.norm(C - np.median(C, axis=0), axis=1))) or 1.0
    key = np.round(C / (1e-4 * scale)).astype(np.int64)
    groups: dict[tuple, list[int]] = {}
    for k, i in zip(map(tuple, key), ids):
        groups.setdefault(k, []).append(i)
    big = max(groups.values(), key=len)
    by_clip: dict[str, int] = {}
    for i in big:
        c = clip_of(rec.image(i).name.replace("\\", "/")) or "-"
        by_clip[c] = by_clip.get(c, 0) + 1
    return {"largest_group": len(big), "fraction": round(len(big) / len(ids), 3), "by_clip": by_clip}


def summarise_model(rec) -> dict:
    col = collapsed_centres(rec)
    return {"registered": int(rec.num_reg_images()), "points": int(rec.num_points3D()),
            "mean_reproj_px": round(float(rec.compute_mean_reprojection_error()), 3),
            "mean_track_len": round(float(rec.compute_mean_track_length()), 2),
            "obs_per_image": round(float(rec.compute_mean_observations_per_reg_image()), 1),
            "collapsed_centres": col, "degenerate": col["largest_group"] >= max(5, 0.1 * rec.num_reg_images()),
            "cameras": camera_summary(rec)}
