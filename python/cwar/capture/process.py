"""Run the capture checks on one video (or several clips of one object) and write the report.

Layout written under `<out>/<name>/`:

    report.md, report.json   what the video contains and how well it reconstructs
    contact.jpg              24 evenly spaced selected frames
    coverage.png             camera path around the object, and which frames registered
    cameras.json             registered poses (cwar format, COLMAP world frame)
    points3D.ply             sparse point cloud
    work/                    frames, sheets, metrics, COLMAP database and model (not committed)
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np

from . import frames as fr
from . import mov
from . import sfm


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_jsonable, ensure_ascii=False), encoding="utf-8")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ----------------------------------------------------------------------------- rebuilt work folders
class RebuiltWorkFolder(ValueError):
    """The stages asked for would write a capture's exports again from a model rebuilt from those exports."""


def rebuilt_note(root: Path) -> dict | None:
    """The "rebuilt" note of root/work/sfm.json (cwar.capture.rebuild), or None: a real COLMAP model, or none."""
    from .rebuild import REBUILT_KEY

    s = _load(Path(root) / "work" / "sfm.json")
    if isinstance(s, dict) and REBUILT_KEY in s:
        return s[REBUILT_KEY] if isinstance(s[REBUILT_KEY], dict) else {}
    return None


def refuse_rebuilt(root: Path, stages: tuple[str, ...]) -> None:
    """Raise RebuiltWorkFolder, before anything is written, when `stages` would work on a folder that
    scripts/real/rebuild_work.py rebuilt from the committed exports.

    A rebuilt model has no 2D observations and no tracks, and work/frames holds only the registered frames, the
    ones the rebuild checked. 'analyse' would write cameras.json, points3D.ply and work/sfm.json again from that
    model (work/sfm.json without the note, so that the folder would then pass for a real model), 'report' would
    write report.json and report.md from it, 'sfm' without 'frames' would run COLMAP on the registered frames
    alone, and 'frames' without 'sfm' would replace the checked frames under the rebuilt model. A run with both
    'frames' and 'sfm' decodes the video again and maps it again: it replaces the rebuilt model with a real one
    and is let through, as is 'meta' alone.
    """
    note = rebuilt_note(root)
    if note is None or ("frames" in stages and "sfm" in stages):
        return
    bad = [s for s in stages if s in ("frames", "sfm", "analyse", "report")]
    if not bad:
        return
    raise RebuiltWorkFolder(
        f"{Path(root).as_posix()}: work/ holds a model that scripts/real/rebuild_work.py rebuilt from the exports "
        f"({note.get('from', 'cameras.json, points3D.ply, report.json')}), without 2D observations or tracks, and only "
        f"the registered frames. The stage(s) {', '.join(bad)} would write the capture's exports or those frames again "
        "from it. Use the exports as they are, or run the capture again from the video (stages meta,frames,sfm,report: "
        "a new COLMAP run, hours long). Nothing was written.")


# ----------------------------------------------------------------------------- stages
def stage_meta(video: Path, root: Path) -> dict:
    m = mov.read_metadata(video)
    _dump(m, root / "work" / "meta.json")
    return m


def stage_frames(video: Path, root: Path, window_s: float) -> dict:
    s = fr.scan_video(video, root / "work", window_s=window_s)
    shutil.copy(root / "work" / "contact.jpg", root / "contact.jpg")
    _dump(s, root / "work" / "frames.json")
    return s


def _saved_models(root: Path) -> tuple[dict, dict]:
    """Reload the COLMAP models of an earlier run (for re-analysis without re-running COLMAP)."""
    import pycolmap

    sparse = root / "work" / "sfm" / "sparse"
    maps = {}
    if sparse.exists():
        for d in sorted(sparse.iterdir()):
            if d.is_dir() and d.name.isdigit() and any(d.iterdir()):
                maps[int(d.name)] = pycolmap.Reconstruction(str(d))
    return maps, (_load(root / "work" / "sfm.json") or {}).get("timings_s", {})


def stage_sfm(root: Path, image_dir: Path, fps_by_clip: dict[str, float], window_s: float, per_folder: bool,
              run: bool = True, focal: float | None = None) -> dict:
    if run:
        maps, timings = sfm.run_colmap(image_dir, root / "work" / "sfm", per_folder=per_folder, focal=focal)
    else:
        maps, timings = _saved_models(root)
    all_names = sorted(str(p.relative_to(image_dir)).replace(os.sep, "/") for p in image_dir.rglob("*.jpg"))
    result: dict = {"images": len(all_names), "timings_s": timings, "models": [],
                    "settings": _load(root / "work" / "sfm" / "settings.json") or {}}
    if not maps:
        _dump(result, root / "work" / "sfm.json")
        return result
    ranked = sorted(maps.items(), key=lambda kv: -kv[1].num_reg_images())
    for mid, rec in ranked:
        result["models"].append({"id": int(mid), **sfm.summarise_model(rec)})
    main_id, rec = ranked[0]
    poses = sfm._poses(rec)
    registered = {p["name"] for p in poses}
    result["main_model"] = int(main_id)
    result["main_model_dir"] = f"work/sfm/sparse/{main_id}"
    result["missing_spans"] = sfm.missing_spans(all_names, registered, fps_by_clip, window_s)
    result["registered_names"] = sorted(registered)
    per_clip = {}
    for n in all_names:
        c = sfm.clip_of(n) or "-"
        d = per_clip.setdefault(c, {"selected": 0, "registered": 0})
        d["selected"] += 1
        d["registered"] += int(n in registered)
    result["per_clip"] = per_clip
    if len(poses) >= 5:
        # With several clips, the object frame comes from the one that goes around the object (the
        # scan): one-sided step videos fix the centre poorly and would drag it off the machine.
        ref_poses, ref_clip = poses, None
        clips = sorted({sfm.clip_of(p["name"]) for p in poses})
        if len(clips) > 1:
            best = None
            for c in clips:
                pc = [p for p in poses if sfm.clip_of(p["name"]) == c]
                if len(pc) < 5:
                    continue
                turns = max(sfm.coverage(pc, sfm.object_frame(pc), fps_by_clip)["turns"].values())
                if best is None or turns > best[0]:
                    best = (turns, c, pc)
            if best:
                _turns, ref_clip, ref_poses = best
        frame = sfm.object_frame(ref_poses)
        ref_images = None
        if ref_clip is not None:
            ref_names = {p["name"] for p in ref_poses}
            ref_images = {i for i in rec.reg_image_ids() if rec.image(i).name.replace("\\", "/") in ref_names}
        scene = sfm.table_and_extents(rec, ref_poses, frame, extents=False, only_images=ref_images)
        plane = scene.get("plane") or {}
        if plane.get("inliers", 0) >= 100:
            # The averaged camera tilt is biased when the rings are uneven; the table is level.
            frame = sfm.with_up(frame, ref_poses, np.array(plane["normal"]))
            frame["up_source"] = "support plane"
        else:
            frame["up_source"] = "mean camera tilt"
        frame["reference_clip"] = ref_clip
        cov = sfm.coverage(poses, frame, fps_by_clip)
        orbit = (cov["turns"].get(ref_clip or "-", max(cov["turns"].values()))) >= 0.75
        frame["orbits_object"] = orbit
        result["object_frame"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in frame.items()}
        result["coverage"] = cov
        result["scene"] = sfm.table_and_extents(rec, poses, frame, extents=orbit, only_images=ref_images)
        pl = (result["scene"] or {}).get("plane")
        if pl:
            # A camera placed under the table top is usually mis-registered (it saw the table from above).
            n, p0 = np.asarray(pl["normal"]), np.asarray(pl["point"])
            below = []
            for p in poses:
                hgt = float((p["C"] - p0) @ n) / frame["cam_dist_median"]
                if hgt < -0.10:  # a phone at the table edge for close-ups can sit a few cm below the top
                    clip = sfm.clip_of(p["name"])
                    below.append({"name": p["name"], "t": round(sfm.frame_time(p["name"], fps_by_clip.get(clip, 30.0)), 1),
                                  "below_table_x_camdist": round(-hgt, 3)})
            result["below_table"] = below
        if len(per_clip) > 1:
            result["shared"] = sfm.shared_tracks(rec, frame, result["scene"].get("plane"))
    sfm.export_cameras(rec, poses, root / "cameras.json")
    result["sparse_points_exported"] = sfm.export_points_ply(rec, root / "points3D.ply")
    _dump(result, root / "work" / "sfm.json")
    return result


# ----------------------------------------------------------------------------- figure
def _colour(v: float, lo: float, hi: float) -> tuple[int, int, int]:
    import cv2

    x = int(np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1) * 255)
    c = cv2.applyColorMap(np.array([[x]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def coverage_figure(path: Path, sfm_res: dict, metrics_by_clip: dict[str, dict]) -> None:
    import cv2

    W, H = 1500, 1000
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    grey, dark = (190, 190, 190), (40, 40, 40)
    cov = sfm_res.get("coverage")
    if cov:
        per = cov["per_image"]
        # top-down
        cx, cy, R = 330, 340, 260
        rmax = max(1.2, max(q["dist"] * math.cos(math.radians(q["elev"])) for q in per))
        for rr in (0.5, 1.0):
            cv2.circle(img, (cx, cy), int(R * rr / rmax), grey, 1, cv2.LINE_AA)
        cv2.drawMarker(img, (cx, cy), dark, cv2.MARKER_CROSS, 18, 2)
        cv2.arrowedLine(img, (cx, cy), (cx, cy + int(R * 1.0 / rmax)), (60, 160, 60), 2, tipLength=0.08)
        cv2.putText(img, "az 0 = first frame", (cx + 8, cy + int(R / rmax) + 22), font, 0.5, (60, 160, 60), 1, cv2.LINE_AA)
        for q in per:
            hd = q["dist"] * math.cos(math.radians(q["elev"]))
            x = cx + int(R * hd / rmax * math.sin(math.radians(q["az"])))
            y = cy + int(R * hd / rmax * math.cos(math.radians(q["az"])))
            cv2.circle(img, (x, y), 5, _colour(q["elev"], -10, 60), -1, cv2.LINE_AA)
        cv2.putText(img, "Top-down camera positions (colour = elevation)", (20, 30), font, 0.6, dark, 1, cv2.LINE_AA)
        cv2.putText(img, "circles: 0.5x and 1x median camera distance", (20, 52), font, 0.45, dark, 1, cv2.LINE_AA)
        # azimuth / elevation
        x0, y0, pw, ph = 720, 60, 740, 520
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), grey, 1)
        el_lo, el_hi = -30, 80

        def pt(az, el):
            return x0 + int(pw * az / 360), y0 + ph - int(ph * (el - el_lo) / (el_hi - el_lo))

        for el in range(-30, 81, 10):
            cv2.line(img, pt(0, el), pt(360, el), (235, 235, 235) if el else (150, 150, 150), 1)
            cv2.putText(img, f"{el}", (x0 - 34, pt(0, el)[1] + 5), font, 0.4, dark, 1, cv2.LINE_AA)
        for az in range(0, 361, 45):
            cv2.line(img, pt(az, el_lo), pt(az, el_hi), (235, 235, 235), 1)
            cv2.putText(img, f"{az}", (pt(az, el_lo)[0] - 10, y0 + ph + 18), font, 0.4, dark, 1, cv2.LINE_AA)
        g = cov.get("largest_gap_between_deg")
        if g:
            a0, a1 = g
            spans = [(a0, a1)] if a1 > a0 else [(a0, 360), (0, a1)]
            for s0, s1 in spans:
                ov = img.copy()
                cv2.rectangle(ov, pt(s0, el_hi), pt(s1, el_lo), (200, 200, 255), -1)
                img[:] = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
        for q in per:
            cv2.circle(img, pt(q["az"], q["elev"]), 4, _colour(q["elev"], -10, 60), -1, cv2.LINE_AA)
        cv2.putText(img, "Azimuth (deg) vs elevation above object centre (deg); red band = largest azimuth gap", (x0, y0 - 14), font, 0.5, dark, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "No reconstruction: coverage unavailable", (20, 40), font, 0.8, (0, 0, 200), 2, cv2.LINE_AA)

    # timeline per clip: sharpness (log) and registration of the selected frames
    reg = set(sfm_res.get("registered_names") or [])
    clips = sorted(metrics_by_clip)
    top = 640
    band = (H - top - 30) // max(1, len(clips))
    for ci, clip in enumerate(clips):
        m = metrics_by_clip[clip]
        rows, fps, sel = m["frames"], m["fps"], m["selected"]
        y0, x0, pw = top + ci * band, 60, W - 100
        ph = band - 40
        tmax = rows[-1]["t"] or 1.0
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), grey, 1)

        def ty(s):
            return y0 + ph - int(ph * np.clip(math.log10(max(s, 1)) / 3.5, 0, 1))  # 1 to ~3000

        cv2.line(img, (x0, ty(fr.BLUR_THRESHOLD)), (x0 + pw, ty(fr.BLUR_THRESHOLD)), (180, 180, 255), 1)
        pts = np.array([[x0 + int(pw * r["t"] / tmax), ty(r["sharp"])] for r in rows], np.int32)
        cv2.polylines(img, [pts], False, (150, 150, 150), 1, cv2.LINE_AA)
        prefix = f"{clip}/" if len(clips) > 1 or clip != "-" else ""
        for k in sel:
            name = f"{prefix}{k:05d}.jpg" if clip != "-" else f"{k:05d}.jpg"
            ok = name in reg
            x = x0 + int(pw * rows[k]["t"] / tmax)
            cv2.circle(img, (x, ty(rows[k]["sharp"])), 3, (60, 170, 60) if ok else (40, 40, 220), -1, cv2.LINE_AA)
        for s in range(0, int(tmax) + 1, 5):
            x = x0 + int(pw * s / tmax)
            cv2.putText(img, f"{s}s", (x - 8, y0 + ph + 16), font, 0.4, dark, 1, cv2.LINE_AA)
        label = f"{clip if clip != '-' else ''} sharpness (log); dots = selected frames, green registered, red not; pink line = blur threshold"
        cv2.putText(img, label.strip(), (x0, y0 - 6), font, 0.45, dark, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


# ----------------------------------------------------------------------------- report
def _fmt_spans(spans: list[dict], clip_names: bool) -> str:
    if not spans:
        return "none"
    parts = []
    for s in spans:
        c = f"{s['clip']} " if clip_names and s.get("clip") else ""
        parts.append(f"{c}{s['start_s']:.1f}-{s['end_s']:.1f} s")
    return ", ".join(parts)


def write_report(root: Path, name: str, metas: dict[str, dict], frames: dict[str, dict], sfm_res: dict | None) -> dict:
    report = {"name": name, "clips": {c: {"meta": metas.get(c), "frames": frames.get(c)} for c in sorted(frames)}, "sfm": sfm_res}
    slim = dict(report)
    if sfm_res:
        slim["sfm"] = {k: v for k, v in sfm_res.items() if k != "registered_names"}
    _dump(slim, root / "report.json")

    L = [f"# {name}", ""]
    multi = len(frames) > 1
    for clip in sorted(frames):
        m, f = metas.get(clip) or {}, frames[clip]
        v, d = m.get("video") or {}, m.get("device") or {}
        head = f"## Video {clip}" if multi else "## Video"
        L += [head, "",
              f"- File: `{m.get('file', clip)}`, {m.get('bytes', 0) / 1e6:.0f} MB, {m.get('duration_s', 0):.1f} s, audio {'yes' if m.get('has_audio') else 'no'}",
              f"- Device: {d.get('make') or '?'} {d.get('model') or '?'}, iOS {d.get('software') or '?'}, recorded {d.get('created') or '?'}",
              f"- Lens: {d.get('lens') or '?'}; 35 mm-equivalent focal length in metadata: {d.get('focal_35mm_equiv') or '?'}",
              f"- Stream: {v.get('codec')} {v.get('coded_wh')} rotated {v.get('rotation_deg')} deg (frames {f.get('frame_wh')}), {v.get('fps')} fps, {v.get('frames')} frames, {v.get('transfer') or 'transfer unknown'}{', Dolby Vision' if v.get('dolby_vision') else ''}",
              f"- Sharpness (Laplacian variance at 540 px short side): median {f['sharpness']['median']}, p10 {f['sharpness']['p10']}, p90 {f['sharpness']['p90']}",
              f"- Selected {f['selected_frames']} frames (sharpest of every {f['window_frames']}); median sharpness {f['sharpness']['selected_median']}; {f['sharpness']['selected_below_threshold']} below the blur threshold of {fr.BLUR_THRESHOLD:.0f}",
              f"- Blurry stretches (smoothed sharpness < {fr.BLUR_THRESHOLD:.0f}): " + (", ".join(f"{r['start_s']}-{r['end_s']} s (min {r['min']})" for r in f["blurry_runs"]) or "none"),
              f"- Brightness: median {f['brightness']['median']}, range {f['brightness']['min']}-{f['brightness']['max']}; clipped highlights median {f['clipped_highlights_pct']['median']}%, max {f['clipped_highlights_pct']['max']}%",
              ""]
    L += ["## Reconstruction (COLMAP)", ""]
    if not sfm_res:
        L += ["Not run.", ""]
    elif not sfm_res.get("models"):
        L += [f"No model: none of the {sfm_res['images']} frames could be registered.", ""]
    else:
        mm = sfm_res["models"][0]
        others = sfm_res["models"][1:]
        L += [f"- {len(sfm_res['models'])} model(s). Main model: {mm['registered']} of {sfm_res['images']} frames registered, "
              f"mean reprojection error {mm['mean_reproj_px']} px, {mm['points']} points, mean track length {mm['mean_track_len']}"]
        if mm.get("degenerate"):
            col = mm["collapsed_centres"]
            L += [f"- **Degenerate model: {col['largest_group']} registered frames share one camera position** "
                  f"({', '.join(f'{c} {n}' for c, n in col['by_clip'].items())}), as if the phone had only rotated. "
                  "The poses, coverage and scene numbers below are not usable."]
        if others:
            L += ["- Other models: " + ", ".join(f"{o['registered']} frames" for o in others) + " (not merged into the main one)"]
        if multi or len(sfm_res.get("per_clip", {})) > 1:
            L += ["- Per clip: " + ", ".join(f"{c} {d['registered']}/{d['selected']}" for c, d in sfm_res["per_clip"].items())]
            sh = sfm_res.get("shared")
            if sh:
                L += [f"- 3D points seen from more than one clip: {sh['points_seen_by_several_clips']}, of which {sh['on_object']} lie on the object "
                      "(above the table, near the centre). Shared points on the object mean it did not move between the clips."]
        for cam in mm["cameras"]:
            f_meta = None
            for clip in sorted(frames):
                d = (metas.get(clip) or {}).get("device") or {}
                wh = frames[clip].get("frame_wh")
                if d.get("focal_35mm_equiv") and wh and wh == [cam["width"], cam["height"]]:
                    try:
                        f_meta = mov.focal_px_from_35mm(float(d["focal_35mm_equiv"]), *wh)
                    except (TypeError, ValueError):
                        f_meta = None
            extra = f"; metadata implies {f_meta:.0f} px (ratio {cam['params'][0] / f_meta:.2f})" if f_meta else ""
            st = sfm_res.get("settings") or {}
            if st.get("focal_fixed_px"):
                extra += f"; **fixed**, not estimated ({st.get('focal_note') or 'set with --focal'})"
            L += [f"- Camera {cam['id']}: {cam['model']} {cam['width']}x{cam['height']}, f = {cam['params'][0]:.0f} px{extra}"]
        if sfm_res.get("below_table"):
            L += ["- **Registered below the table top** (probably mis-registered; check the frames and drop them before training a splat if they "
                  "show the table from above): " + ", ".join(f"{b['name']} ({b['t']} s, {b['below_table_x_camdist'] * 100:.0f}% of the camera distance below)"
                                                             for b in sfm_res["below_table"])]
        L += [f"- Unregistered stretches: {_fmt_spans(sfm_res.get('missing_spans', []), multi)}",
              f"- Time: extract {sfm_res['timings_s']['extract_s']} s, match {sfm_res['timings_s']['match_s']} s, map {sfm_res['timings_s']['map_s']} s", ""]
        cov = sfm_res.get("coverage")
        if cov:
            of = sfm_res.get("object_frame") or {}
            turns = cov["turns"]
            turns_txt = ", ".join(f"{k} {v}" for k, v in turns.items()) if len(turns) > 1 else str(next(iter(turns.values())))
            up_txt = (f"Up is the support-plane normal (the averaged camera tilt was {of.get('camera_up_vs_plane_deg')} deg off it)"
                      if of.get("up_source") == "support plane" else "Up is the averaged camera tilt (no support plane found)")
            if of.get("reference_clip"):
                up_txt = f"The object centre and up come from {of['reference_clip']}, the clip that goes around the object. " + up_txt
            caveat = ("" if of.get("orbits_object", True) else
                      " The camera did not go around the object, so the centre (and with it elevation and azimuth) is only roughly fixed; pitch does not depend on it.")
            L += ["## Coverage", "",
                  f"Turns around the object: {turns_txt}. "
                  f"Elevation above the object centre: {cov['elev_min']} to {cov['elev_max']} deg. "
                  f"Camera pitch (looking down): median {cov.get('pitch_median')} deg, range {(cov.get('pitch_range') or ['?', '?'])[0]} to {(cov.get('pitch_range') or ['?', '?'])[1]} deg. "
                  f"Largest azimuth gap over all frames: {cov['largest_azimuth_gap_deg']} deg (between {cov['largest_gap_between_deg'][0]} and {cov['largest_gap_between_deg'][1]} deg). "
                  f"{up_txt}; azimuth 0 is where the first registered frame stood.{caveat}", ""]
            multi_ring_clips = len({r["clip"] for r in cov["rings"]}) > 1
            head = "| Clip | Ring |" if multi_ring_clips else "| Ring |"
            L += [head + " Time (s) | Frames | Elevation median (range) | Pitch median | Distance (x median) | Largest azimuth gap |",
                  "|---" * (8 if multi_ring_clips else 7) + "|"]
            for r in cov["rings"]:
                lead = f"| {r['clip'] or '-'} | {r['ring'] + 1} |" if multi_ring_clips else f"| {r['ring'] + 1} |"
                L += [f"{lead} {r['t'][0]:.1f}-{r['t'][1]:.1f} | {r['n']} | {r['elev_median']} ({r['elev_range'][0]} to {r['elev_range'][1]}) | {r.get('pitch_median', '-')} | {r['dist_median']} | {r['largest_azimuth_gap_deg']} deg |"]
            L += ["", "| Elevation band | Frames | Largest azimuth gap |", "|---|---|---|"]
            for b, d in cov["elevation_bands"].items():
                L += [f"| {b} | {d['n']} | {d['largest_azimuth_gap_deg'] if d['n'] else '-'} deg |"]
            L += [""]
        sc = sfm_res.get("scene") or {}
        if sc.get("plane"):
            pl = sc["plane"]
            L += ["## Scene (model units)", "",
                  f"- Support plane (table top): {pl['inliers']} points; object centre {pl['centre_height']} above it "
                  f"({pl.get('centre_height_over_cam_dist', '?')} x the median camera distance)"]
            if pl.get("dominant_plane_below", 0) > 0:
                L += [f"- A larger level plane ({pl['dominant_plane_inliers']} points) lies {pl['dominant_plane_below']} below the table top, probably the floor"]
            if sc.get("object_extents"):
                e = sc["object_extents"]
                L += [f"- Rough object extents above the plane: height {e['height']}, width {e['width']}, depth {e['depth']} (sparse points in a cylinder around the centre; clutter inflates these)"]
            elif "object_extents" in sc and not (sfm_res.get("object_frame") or {}).get("orbits_object", True):
                L += ["- Object extents not estimated: the camera did not go around the object, so its centre is poorly fixed"]
            for i, r in enumerate(sc.get("blue_ruler_candidates") or []):
                L += [f"- Blue ruler-like cluster {i + 1}: {r['points']} points, length {r['length']} (if it is a 12 in / 305 mm ruler end to end: {304.8 / r['length']:.1f} mm per unit, rough), {r['axis_vs_front_deg']} deg from the left-right axis"]
            L += [""]
    L += ["## Files", "",
          "- `contact.jpg`: 24 evenly spaced selected frames",
          "- `coverage.png`: camera positions and which frames registered",
          "- `cameras.json`, `points3D.ply`: registered poses and sparse points (COLMAP world frame, arbitrary scale)",
          "- `work/` (not committed): selected frames, one sheet per 8 s, per-frame metrics, COLMAP database and model", ""]
    # A review of the frames, if one was written (review.md), is kept across report regenerations.
    review = root / "review.md"
    L += [review.read_text(encoding="utf-8").rstrip(), ""] if review.exists() else ["<!-- review -->", ""]
    (root / "report.md").write_text("\n".join(L), encoding="utf-8")
    return report


# ----------------------------------------------------------------------------- entry points
def process_video(video: str | Path, out: str | Path, name: str | None = None, window_s: float = 0.5,
                  stages: tuple[str, ...] = ("meta", "frames", "sfm", "report"), focal: float | None = None) -> dict:
    video = Path(video)
    name = name or video.stem
    root = Path(out) / name
    refuse_rebuilt(root, tuple(stages))
    (root / "work").mkdir(parents=True, exist_ok=True)
    meta = stage_meta(video, root) if "meta" in stages else _load(root / "work" / "meta.json")
    frames_s = stage_frames(video, root, window_s) if "frames" in stages else _load(root / "work" / "frames.json")
    fps = (frames_s or {}).get("fps", 30.0)
    if "sfm" in stages or "analyse" in stages:
        sfm_res = stage_sfm(root, root / "work" / "frames", {"": fps}, window_s, per_folder=False, run="sfm" in stages, focal=focal)
    else:
        sfm_res = _load(root / "work" / "sfm.json")
    if "report" in stages:
        metrics = _load(root / "work" / "metrics.json")
        coverage_figure(root / "coverage.png", sfm_res or {}, {"-": metrics})
        return write_report(root, name, {"-": meta}, {"-": frames_s}, sfm_res)
    return {"meta": meta, "frames": frames_s, "sfm": sfm_res}


def process_joint(name: str, clip_roots: list[str | Path], out: str | Path, window_s: float = 0.5, run: bool = True) -> dict:
    """Place step videos (or extra passes) in the frame of the clip that goes around the object.

    Every clip must have been processed on its own first. The clips' frames are matched against each
    other (one camera per clip), and each clip's model is mapped into the reference clip's model
    through the 3D points those matches link (`align`). One joint COLMAP reconstruction is not used:
    on these captures it rebuilt the scan wrongly with a low reprojection error. `run=False` reuses
    the joint feature database of an earlier run. A clip whose work folder was rebuilt from its exports
    (scripts/real/rebuild_work.py) is refused before anything is written: its model has no 2D observations to
    align by.
    """
    from . import align

    root = Path(out) / name
    images = root / "work" / "images"
    clips = [Path(c) for c in clip_roots]
    rebuilt = [c.as_posix() for c in clips if rebuilt_note(c) is not None]
    if rebuilt:
        raise RebuiltWorkFolder(f"{', '.join(rebuilt)}: work/ holds a model that scripts/real/rebuild_work.py rebuilt "
                                "from the exports, without 2D observations or tracks, so it cannot be placed in a joint "
                                "frame. Run that capture again from the video first. Nothing was written.")
    (root / "work").mkdir(parents=True, exist_ok=True)
    if run:
        if images.exists():
            shutil.rmtree(images)
        for cr in clips:
            (images / cr.name).mkdir(parents=True, exist_ok=True)
            for p in (cr / "work" / "frames").glob("*.jpg"):
                try:
                    os.link(p, images / cr.name / p.name)
                except OSError:
                    shutil.copy(p, images / cr.name / p.name)
        _maps, timings = sfm.run_colmap(images, root / "work" / "sfm", per_folder=True, do_map=False)
        _dump({"timings_s": timings}, root / "work" / "match.json")
    db = root / "work" / "sfm" / "database.db"

    def turns(cr: Path) -> float:
        cov = ((_load(cr / "work" / "sfm.json") or {}).get("coverage")) or {}
        return float(max((cov.get("turns") or {"-": 0.0}).values()))

    ref = max(clips, key=turns)
    results = []
    for cr in clips:
        if cr == ref:
            continue
        r = align.align_clip(ref, cr, db, root)
        if r.get("aligned"):
            align.links_figure(ref, cr, db, r, root / f"links_{cr.name}.jpg")
        results.append(r)
    report = {"name": name, "reference": ref.name, "reference_turns": turns(ref), "clips": [c.name for c in clips],
              "alignments": results, "matching": (_load(root / "work" / "match.json") or {}).get("timings_s")}
    _dump(report, root / "report.json")
    others = ", ".join(c.name for c in clips if c != ref)
    L = [f"# {name}", "",
         f"Clips: {ref.name} (the reference: it goes {turns(ref):.2f} times around the object) and {others}. "
         "Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, "
         f"and each clip's model was mapped into {ref.name}'s through the 3D points those matches link (`cwar.capture.align`). "
         "A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.", ""]
    if turns(ref) < 0.75:
        L += [f"No clip goes around the object, so {ref.name} only stands in for a scan: its object centre is rough, and so are the "
              "on-the-machine counts and viewpoint angles below. The link counts and the residual do not depend on it.", ""]
    L += ["## Placement", ""]
    for r in results:
        L += align.describe(r)
    L += ["", "## Files", ""]
    for r in results:
        if r.get("aligned"):
            L += [f"- `links_{r['clip']}.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green",
                  f"- `{r['cameras_file']}`: {r['clip']}'s cameras in {ref.name}'s COLMAP frame (cwar camera format)"]
    L += ["- `work/` (not committed): both clips' frames and the joint feature database", ""]
    (root / "report.md").write_text("\n".join(L), encoding="utf-8")
    return report
