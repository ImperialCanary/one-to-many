"""Put a step video's cameras into its machine's scan frame.

One joint incremental reconstruction of a scan and a step video proved fragile on these captures:
the scan's cameras collapsed onto one point, or were rebuilt about 40 deg wrong, while the mean
reprojection error stayed under 1 px. So each clip is reconstructed on its own (both models are
sound), and the two are related through the verified feature matches between their frames: a match
between keypoint i of a scan frame and keypoint j of a video frame links the scan's 3D point at i to
the video's 3D point at j (the keypoints are identical in the clip and joint databases because SIFT
extraction is deterministic). A RANSAC similarity on those 3D-3D links maps the video's model into
the scan's; where its inliers lie shows what stayed put between the clips: points on the machine mean
the video's poses are valid relative to the scanned machine.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from . import sfm

MAX_IMAGE_ID = 2**31 - 1


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main_model(clip_root: Path):
    import pycolmap

    s = _load_json(clip_root / "work" / "sfm.json")
    return pycolmap.Reconstruction(str(clip_root / "work" / "sfm" / "sparse" / str(s["main_model"]))), s


def _point_ids(rec) -> dict[str, np.ndarray]:
    """Per registered image (by name): the 3D point id of every keypoint, -1 where there is none."""
    out = {}
    for i in rec.reg_image_ids():
        im = rec.image(i)
        arr = np.full(len(im.points2D), -1, dtype=np.int64)
        for k, p in enumerate(im.points2D):
            if p.has_point3D():
                arr[k] = p.point3D_id
        out[im.name.replace("\\", "/")] = arr
    return out


def umeyama(X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) with Y ~ s R X + t (least squares)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = Xc.var(0).sum()
    s = float(np.trace(np.diag(S) @ D) / var) if var > 0 else float("nan")
    return s, R, my - s * R @ mx


def ransac_similarity(Q: np.ndarray, P: np.ndarray, thr: float, iters: int = 4000, seed: int = 0):
    """Similarity mapping Q onto P, robust to wrong links. Returns s, R, t, inlier mask, residuals."""
    rng = np.random.default_rng(seed)
    n = len(P)
    best = np.zeros(n, bool)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        s, R, t = umeyama(Q[idx], P[idx])
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(s * Q @ R.T + t - P, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return None
    for _ in range(3):
        s, R, t = umeyama(Q[best], P[best])
        r = np.linalg.norm(s * Q @ R.T + t - P, axis=1)
        best = r < thr
    return s, R, t, best, r


def machine_placement(Q: np.ndarray, P: np.ndarray, on_machine: np.ndarray, thr: float, min_agree: int = 30):
    """A similarity fitted to the links whose scan point lies on the machine only. Returns s, R, t and
    the inlier mask and residuals over all links, or None when fewer than `min_agree` of them agree."""
    if on_machine.sum() < min_agree:
        return None
    fit = ransac_similarity(Q[on_machine], P[on_machine], thr, seed=2)
    if fit is None or fit[3].sum() < min_agree:
        return None
    s, R, t, _inl, _r = fit
    r = np.linalg.norm(s * Q @ R.T + t - P, axis=1)
    return s, R, t, r < thr, r


def cross_links(db_path: Path, ref: str, clip: str, ref_ids: dict, clip_ids: dict) -> tuple[list, int]:
    """(ref point, clip point, votes) links from verified matches between frames of the two clips."""
    con = sqlite3.connect(str(db_path))
    names = {iid: n.replace("\\", "/") for iid, n in con.execute("select image_id, name from images")}
    votes: dict[tuple[int, int], int] = {}
    pairs = 0
    for pair_id, rows, data in con.execute("select pair_id, rows, data from two_view_geometries where rows > 0"):
        i2 = pair_id % MAX_IMAGE_ID
        i1 = (pair_id - i2) // MAX_IMAGE_ID
        n1, n2 = names.get(i1), names.get(i2)
        if not n1 or not n2 or "/" not in n1 or "/" not in n2:
            continue
        c1, c2 = n1.split("/", 1)[0], n2.split("/", 1)[0]
        if {c1, c2} != {ref, clip}:
            continue
        m = np.frombuffer(data, dtype=np.uint32).reshape(rows, 2).astype(np.int64)
        if c1 == clip:
            n1, n2, m = n2, n1, m[:, ::-1]
        a, b = ref_ids.get(n1.split("/", 1)[1]), clip_ids.get(n2.split("/", 1)[1])
        if a is None or b is None:
            continue
        pairs += 1
        pa, pb = a[m[:, 0]], b[m[:, 1]]
        ok = (pa >= 0) & (pb >= 0)
        for p, q in zip(pa[ok].tolist(), pb[ok].tolist()):
            votes[(p, q)] = votes.get((p, q), 0) + 1
    con.close()
    best: dict[int, tuple[int, int]] = {}
    for (p, q), v in votes.items():  # each clip point keeps its most-voted reference point
        if q not in best or v > best[q][1]:
            best[q] = (p, v)
    return [(p, q, v) for q, (p, v) in best.items()], pairs


def align_clip(ref_root: Path, clip_root: Path, db_path: Path, out_dir: Path) -> dict:
    """Map `clip_root`'s model into `ref_root`'s (the scan) and write its cameras in the scan frame."""
    ref_root, clip_root, out_dir = Path(ref_root), Path(clip_root), Path(out_dir)
    ref, clip = ref_root.name, clip_root.name
    ref_rec, ref_s = main_model(ref_root)
    clip_rec, clip_s = main_model(clip_root)
    links, pairs = cross_links(db_path, ref, clip, _point_ids(ref_rec), _point_ids(clip_rec))
    res: dict = {"reference": ref, "clip": clip, "frame_pairs_with_matches": pairs, "links": len(links)}
    of = ref_s.get("object_frame") or {}
    camd = float(of.get("cam_dist_median") or 1.0)
    if len(links) < 10:
        res["aligned"] = False
        res["reason"] = "too few 3D links between the two models"
        return res
    P = np.array([ref_rec.points3D[p].xyz for p, _q, _v in links])
    Q = np.array([clip_rec.points3D[q].xyz for _p, q, _v in links])
    thr = 0.01 * camd
    fit = ransac_similarity(Q, P, thr)
    if fit is None:
        res["aligned"] = False
        res["reason"] = "no consistent similarity"
        return res
    s, R, t, inl, r = fit
    res.update({"aligned": bool(inl.sum() >= max(20, 0.15 * len(links))), "inliers": int(inl.sum()),
                "inlier_fraction": round(float(inl.mean()), 3), "threshold_x_camdist": 0.01,
                "residual_median_x_camdist": round(float(np.median(r[inl]) / camd), 4),
                "scale": round(float(s), 5), "rotation": R.tolist(), "translation": t.tolist()})
    if not res["aligned"]:
        res["reason"] = "too few links agree on one similarity"
    # where the agreeing links lie, in the scan's object frame
    plane = ((ref_s.get("scene") or {}).get("plane")) or {}
    zones = None
    if of and plane:
        X = np.asarray(of["centre"])
        n, p0 = np.asarray(plane["normal"]), np.asarray(plane["point"])
        h = (P - p0) @ n
        rad = np.linalg.norm((P - X) - np.outer((P - X) @ n, n), axis=1)
        zones = ((h > 0.004 * camd) & (rad < 0.35 * camd), np.abs(h) <= 0.004 * camd)

    def where(mask: np.ndarray) -> dict:
        if zones is None:
            return {}
        on_obj, on_table = zones[0][mask], zones[1][mask]
        return {"on_object": int(on_obj.sum()), "on_table": int((on_table & ~on_obj).sum()), "elsewhere": int((~on_obj & ~on_table).sum())}

    w = where(inl)
    # A second group of links that agree with each other but need a different placement means that
    # something (the machine, or the table with it) moved relative to the rest between the clips.
    # Poses relative to the machine are what the step descriptions need, so the group with more
    # points on the machine becomes the placement. A group with no support on the machine or table is
    # never used for the placement, only reported: the room changed around the machine, or a texture
    # repeats (sofa trim, rugs).
    rest = ~inl
    if rest.sum() >= 30:
        fit2 = ransac_similarity(Q[rest], P[rest], thr, seed=1)
        if fit2 is not None and fit2[3].sum() >= max(30, 0.1 * inl.sum()):
            s2, R2, t2, inl2_sub, r2_sub = fit2
            inl2 = np.zeros(len(P), bool)
            inl2[np.flatnonzero(rest)[inl2_sub]] = True
            w2 = where(inl2)
            dR = R2 @ R.T
            angle = math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            c = Q[inl2].mean(0)
            shift = float(np.linalg.norm((s2 * R2 @ c + t2) - (s * R @ c + t)) / camd)
            if w2 and w2["on_object"] + w2["on_table"] < max(20, 0.3 * inl2.sum()):
                # kept for the report: the room changed around the machine, or a texture repeats
                res["other_group"] = {"links": int(inl2.sum()), **w2, "rotation_deg": round(angle, 1), "shift_x_camdist": round(shift, 3)}
            elif w2:
                first = {"links": int(inl.sum()), **w}
                second = {"links": int(inl2.sum()), **w2}
                if w2["on_object"] > w["on_object"]:
                    first, second = second, first
                    s, R, t, inl, w = s2, R2, t2, inl2, w2
                    r = np.linalg.norm(s * Q @ R.T + t - P, axis=1)
                    res.update({"inliers": int(inl.sum()), "inlier_fraction": round(float(inl.mean()), 3),
                                "residual_median_x_camdist": round(float(np.median(r[inl]) / camd), 4),
                                "scale": round(float(s), 5), "rotation": R.tolist(), "translation": t.tolist(),
                                "placement_from": "the group with more points on the machine"})
                res["second_group"] = {**second, "rotation_deg": round(angle, 1), "shift_x_camdist": round(shift, 3)}
    # The machine's own group can be too small for the search above: when the machine was turned on
    # its table between the clips, the room, or a repeating rug, out-votes it ten to one. If the
    # placement found has no support on the machine, fit the links on the machine on their own.
    if zones is not None and w["on_object"] < max(20, 0.1 * inl.sum()):
        fit_m = machine_placement(Q, P, zones[0], thr)
        if fit_m is not None:
            sm, Rm, tm, inlm, rm = fit_m
            dR = Rm @ R.T
            angle = math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            c = Q[inl].mean(0)
            shift = float(np.linalg.norm((sm * Rm @ c + tm) - (s * R @ c + t)) / camd)
            res["second_group"] = {"links": int(inl.sum()), **w, "rotation_deg": round(angle, 1), "shift_x_camdist": round(shift, 3)}
            res.pop("other_group", None)  # it was measured against the placement replaced here
            s, R, t, inl, r = sm, Rm, tm, inlm, rm
            w = where(inl)
            res.update({"inliers": int(inl.sum()), "inlier_fraction": round(float(inl.mean()), 3),
                        "residual_median_x_camdist": round(float(np.median(r[inl]) / camd), 4),
                        "scale": round(float(s), 5), "rotation": R.tolist(), "translation": t.tolist(),
                        "placement_from": "the links on the machine, fitted on their own"})
    if w:
        res["inliers_on_object"], res["inliers_on_table"], res["inliers_elsewhere"] = w["on_object"], w["on_table"], w["elsewhere"]
    # absolute support counts: the share of all links depends on how much room both clips happen to see
    res["aligned"] = bool(res["inliers"] >= 50 or (res["inliers"] >= 20 and res["inliers"] >= 0.15 * len(links)))
    if not res["aligned"]:
        res["reason"] = "too few links agree on one similarity"
    else:
        res.pop("reason", None)
    # the clip's cameras in the scan frame: C' = s R C + t, R_c' = R_c R^T, t_c' = s t_c - R_c' t
    poses = []
    for p in sfm._poses(clip_rec):
        Rc = p["R"] @ R.T
        poses.append({"name": p["name"], "R": Rc, "t": s * p["t"] - Rc @ t, "C": s * R @ p["C"] + t, "camera_id": p["camera_id"]})
    cam_file = out_dir / f"cameras_{clip}_in_{ref}.json"
    sfm.export_cameras(clip_rec, poses, cam_file)
    data = json.loads(cam_file.read_text())
    data["note"] = f"{clip} cameras mapped into the COLMAP frame of {ref} (similarity from shared points); SIMPLE_RADIAL k1 dropped"
    cam_file.write_text(json.dumps(data, indent=0))
    res["cameras_file"] = cam_file.name
    if of:
        frame = {"up": np.asarray(plane.get("normal", of["up"])) if plane else np.asarray(of["up"]),
                 "centre": np.asarray(of["centre"]), "e1": np.asarray(of["e1"]), "e2": np.asarray(of["e2"]),
                 "cam_dist_median": camd}
        fps = (_load_json(clip_root / "work" / "frames.json") or {}).get("fps", 30.0)
        cov = sfm.coverage([{**p, "name": f"{clip}/{p['name']}"} for p in poses], frame, {clip: fps})
        az = np.array([q["az"] for q in cov["per_image"]])
        el = np.array([q["elev"] for q in cov["per_image"]])
        d = np.array([q["dist"] for q in cov["per_image"]])
        # azimuth span as the complement of the largest empty arc
        gap = sfm._largest_gap(az)
        res["viewpoint"] = {"azimuth_span_deg": round(360 - gap, 1), "azimuth_from_to_deg": [round((sfm._gap_span(az)[1]) % 360, 1), round(sfm._gap_span(az)[0], 1)],
                            "elevation_median_deg": round(float(np.median(el)), 1), "elevation_range_deg": [round(float(el.min()), 1), round(float(el.max()), 1)],
                            "distance_median_x_scan_camdist": round(float(np.median(d)), 2),
                            "pitch_median_deg": cov["pitch_median"]}
    return res


def links_figure(ref_root: Path, clip_root: Path, db_path: Path, res: dict, out_path: Path) -> None:
    """The scan frame and the video frame that share the most agreeing points, with those points drawn."""
    import cv2

    if not res.get("inliers"):
        return
    ref, clip = Path(ref_root).name, Path(clip_root).name
    ref_rec, _ = main_model(Path(ref_root))
    clip_rec, _ = main_model(Path(clip_root))
    ref_ids, clip_ids = _point_ids(ref_rec), _point_ids(clip_rec)
    links, _ = cross_links(db_path, ref, clip, ref_ids, clip_ids)
    s, R, t = res["scale"], np.asarray(res["rotation"]), np.asarray(res["translation"])
    camd = 1.0
    try:
        camd = float(_load_json(Path(ref_root) / "work" / "sfm.json")["object_frame"]["cam_dist_median"])
    except Exception:  # noqa: BLE001
        pass
    good_ref, good_clip = set(), set()
    for p, q, _v in links:
        if np.linalg.norm(s * R @ np.asarray(clip_rec.points3D[q].xyz) + t - np.asarray(ref_rec.points3D[p].xyz)) < 0.01 * camd:
            good_ref.add(p)
            good_clip.add(q)

    def best_frame(ids: dict, good: set) -> str:
        return max(ids, key=lambda n: int(np.isin(ids[n], list(good)).sum()))

    tiles = []
    for root, ids, good, label in ((Path(ref_root), ref_ids, good_ref, ref), (Path(clip_root), clip_ids, good_clip, clip)):
        name = best_frame(ids, good)
        img = cv2.imread(str(root / "work" / "frames" / name))
        rec = ref_rec if root.name == ref else clip_rec
        im = next(rec.image(i) for i in rec.reg_image_ids() if rec.image(i).name.replace("\\", "/") == name)
        n_good = 0
        for p2 in im.points2D:
            if p2.has_point3D() and p2.point3D_id in good:
                cv2.circle(img, tuple(int(round(v)) for v in p2.xy), 8, (0, 210, 0), -1)
                n_good += 1
        cv2.putText(img, f"{label}/{name}: {n_good} shared points", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
        tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    H = max(x.shape[0] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, H - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
    cv2.imwrite(str(out_path), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])


def describe(res: dict) -> list[str]:
    """Markdown lines for a report."""
    c, ref = res["clip"], res["reference"]
    if not res.get("aligned"):
        return [f"- **{c} could not be placed in {ref}'s frame**: {res.get('reason')} "
                f"({res['links']} 3D links from {res['frame_pairs_with_matches']} frame pairs)."]
    L = [f"- **{c} placed in {ref}'s frame.** {res['frame_pairs_with_matches']} frame pairs share matches, giving {res['links']} 3D links; "
         f"{res['inliers']} ({res['inlier_fraction'] * 100:.0f}%) agree on one similarity within 1% of the scan's camera distance "
         f"(median residual {res['residual_median_x_camdist'] * 100:.2f}% of it)."]
    if "inliers_on_object" in res:
        L += [f"  - Agreeing points: {res['inliers_on_object']} on the machine, {res['inliers_on_table']} on the table, "
              f"{res['inliers_elsewhere']} elsewhere (room, ruler, cables)."]
        if res["inliers_on_object"] >= max(20, 0.1 * res["inliers"]):
            L += ["  - The placement rests on points on the machine, so these poses hold relative to the machine."
                  + ("" if res.get("second_group") or res.get("other_group")
                     else " No other part of the scene needed a different placement, so nothing visible moved between the clips.")]
        else:
            L += ["  - **Few or no agreeing points are on the machine**: the clips agree on the surroundings, not on the machine. "
                  "Check `links_*.jpg`; the machine probably moved between the clips, and these poses then hold for the room only."]
    g = res.get("second_group")
    if g:
        L += [f"  - Another group of {g['links']} links ({g.get('on_object', '?')} on the machine, {g.get('on_table', '?')} on the table, "
              f"{g.get('elsewhere', '?')} elsewhere) agrees on a placement {g['rotation_deg']} deg and {g['shift_x_camdist'] * 100:.1f}% of the "
              "camera distance away from the one used: part of the scene moved relative to the rest between the clips."
              + (f" The placement above uses {res['placement_from']}." if res.get("placement_from") else "")]
    o = res.get("other_group")
    if o:
        L += [f"  - Another group of {o['links']} links ({o['on_object']} on the machine, {o['on_table']} on the table, {o['elsewhere']} elsewhere) "
              f"agrees on a placement {o['rotation_deg']} deg and {o['shift_x_camdist'] * 100:.1f}% of the camera distance away. It has too little "
              "support on the machine or table to use: the room around the machine changed between the clips, or a repeating texture "
              "(a rug, sofa trim) matched in two ways."]
    v = res.get("viewpoint")
    if v:
        L += [f"  - {c} was filmed from {v['azimuth_span_deg']} deg of azimuth around the machine (from {v['azimuth_from_to_deg'][0]} to "
              f"{v['azimuth_from_to_deg'][1]} deg, 0 = where {ref} starts), elevation {v['elevation_median_deg']} deg "
              f"({v['elevation_range_deg'][0]} to {v['elevation_range_deg'][1]}), at {v['distance_median_x_scan_camdist']}x the scan's camera distance."]
    L += [f"  - Its cameras in {ref}'s frame: `{res['cameras_file']}`."]
    return L
