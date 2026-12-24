"""Hand annotation of a real machine (cwar.capture.annotate), on a procedural machine posing as a real capture:
a splat without labels, photos with cameras, held-out views, and clicks made from the ground truth."""
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cwar.capture import annotate as an
from cwar.capture.annotate import (AnnotateConfig, AnnotationError, Frames, LabelMaskSource, annotate_instance,
                                   check_spot, spot_from_click, validate_clicks, validate_task)
from cwar.errors.taxonomy import TargetTruth, Tolerances, classify, landed_part_3d
from cwar.io.cameras import Camera, load_cameras, save_cameras
from cwar.io.ply import load_gaussians_ply, save_gaussians_ply
from cwar.lifting.merge import partmap_stamp
from cwar.lifting.parts import PartMap
from cwar.pipeline import (GT_PART_FILE, export_web, gt_partmap_web, guidance_file, instance_frame,
                           load_instance_gaussians, split_frames)
from cwar.synth.categories import TASKS
from cwar.synth.dataset import load_depth_png, load_label_png
from cwar.util import dump_json, load_json

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "scripts" / "real"
CLICKED = ["portafilter", "drip_tray", "drip_grate", "water_tank", "button_1", "button_2", "button_3", "button_4",
           "pressure_gauge", "steam_knob", "hot_water_knob", "steam_wand", "power_switch"]
EXTRA = "foot_front_left"  # clicked, but not a part of the task
NEVER = "group_head"  # a part of the task that nobody clicks


# ----------------------------------------------------------------------------- a real capture, faked
def visible(cam: Camera, depth: np.ndarray, X) -> tuple[bool, np.ndarray]:
    """The evaluation's visibility test of a 3D point (CategoryEval.anchor_truths)."""
    uv, z = cam.project(np.asarray(X, float)[None])
    if not cam.in_image(uv, z)[0]:
        return False, uv[0]
    d = depth[int(uv[0][1]), int(uv[0][0])]
    return bool(np.isfinite(d) and abs(d - z[0]) < 0.03 + 0.02 * z[0]), uv[0]


def spot_views(truth: dict, step: int) -> list[tuple[dict, list[int], float]]:
    """The training frames that show a step's true spot on its part, as (frame, pixel, spread of the true depth
    in the 5 x 5 pixels around it), flattest first: a careful person clicks where the view faces the spot, not
    where it lies on a silhouette."""
    a = truth["meta"]["anchors_gt"][step]
    out = []
    for f in truth["train"]:
        ok, uv = visible(f["camera"], f["depth"], a["position"])
        u, v = int(uv[0]), int(uv[1])
        if ok and f["gt"][v, u] == a["part_id"]:
            win = f["depth"][max(0, v - 2):v + 3, max(0, u - 2):u + 3]
            out.append((f, [u, v], float(np.nanmax(win) - np.nanmin(win)) if np.isfinite(win).all() else 9.0))
    return sorted(out, key=lambda t: t[2])


def make_task(meta: dict) -> dict:
    steps = TASKS[meta["category"]]["steps"]
    table = {p["name"]: p for p in meta["parts"]}
    names = list(dict.fromkeys([s["part"] for s in steps] + CLICKED + [NEVER]))
    return {"format": "cw-task", "version": 1, "id": "espresso-shot", "title": "Pull a single shot",
            "steps": [{"text": s["text"], "part": s["part"]} for s in steps],
            "parts": [{"name": n, "concept": table[n]["concept"], "label": table[n]["label"]} for n in names],
            "rule": "The spot is where the hand goes."}


def confirmed_views(truth: dict, step: int, depth_of) -> tuple:
    """The two views of a step's spot that a careful person ends up with: the view that faces the spot, and the
    first other view in which the tool confirms it (a view from too near, or one whose rendered depth disagrees,
    as through the see-through tank, is clicked again elsewhere)."""
    views = spot_views(truth, step)
    assert len(views) >= 2, f"step {step} is visible in fewer than two training frames"
    f1, p1, _ = views[0]
    spot = spot_from_click(depth_of(f1), f1["camera"], p1)
    for f2, p2, _ in views[1:]:
        if check_spot(spot["position"], f2["camera"], depth_of(f2), p2, first_cam=f1["camera"])["status"] == "checked_ok":
            return (f1, p1), (f2, p2)
    raise AssertionError(f"no second view confirms the spot of step {step}")


def make_clicks(truth: dict, task: dict, rng: np.random.Generator) -> dict:
    """Clicks a careful person would make, read off the ground truth: per part three training frames with two
    clicks on it and one beside it; per step its true spot in a frame that shows it, and again in a second."""
    from cwar.gs.raster import Rasterizer

    meta, frames = truth["meta"], truth["train"]
    ras, rendered = Rasterizer(truth["g"], device="cpu"), {}

    def depth_of(f: dict) -> np.ndarray:  # what the tool sees: the depth of the splat, not the generator's
        if f["file"] not in rendered:
            rendered[f["file"]] = an.render_depth(ras, f["camera"])
        return rendered[f["file"]]

    ids = {p["name"]: p["id"] for p in meta["parts"]}
    parts = []
    for name in CLICKED + [EXTRA]:
        pid = ids[name]
        best = sorted(frames, key=lambda f: -int((f["gt"] == pid).sum()))[:3]
        clicks = []
        for f in best:
            ys, xs = np.nonzero(f["gt"] == pid)
            if len(ys) < 6:
                continue
            centre = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
            for i in {centre, int(rng.integers(len(ys)))}:
                clicks.append({"frame": f["file"], "px": [int(xs[i]), int(ys[i])], "label": 1})
            oy, ox = np.nonzero((f["gt"] >= 0) & (f["gt"] != pid))  # the nearest pixel of another part
            if len(oy):
                j = int(np.argmin((oy - ys[centre]) ** 2 + (ox - xs[centre]) ** 2))
                clicks.append({"frame": f["file"], "px": [int(ox[j]), int(oy[j])], "label": 0})
        entry = {"name": name, "clicks": clicks}
        if name == EXTRA:
            entry["concept"] = "foot"
        parts.append(entry)
    spots = []
    for k, st in enumerate(task["steps"]):
        (f1, p1), (f2, p2) = confirmed_views(truth, k, depth_of)
        spots.append({"step": k, "part": st["part"], "frame": f1["file"], "px": p1, "check": {"frame": f2["file"], "px": p2}})
    return {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "Faker 9000", "task": task["id"],
            "frame_size": [frames[0]["camera"].width, frames[0]["camera"].height], "spots": spots, "parts": parts,
            "hidden": [], "notes": "made from the ground truth"}


def oracle(truth: dict) -> LabelMaskSource:
    """The mask a perfect segmenter returns: the ground-truth parts under the clicks."""
    labels = {f"{split}-{Path(f['file']).stem}": f["gt"] for split in ("train", "heldout") for f in truth[split]}
    return LabelMaskSource(lambda fr: labels[fr.key], name="oracle")


def build_capture(root: Path) -> dict:
    """A procedural espresso machine written the way scripts/real/prep_instance.py writes a real capture:
    splat.ply without labels, train/ and heldout/ with cameras and photos only, prep.json, a lifted part map,
    no object.json. ``truth`` keeps what the generator knew."""
    from cwar.lifting.lift import LiftConfig
    from cwar.pipeline import lift_instance
    from cwar.synth.dataset import generate_instance

    src = generate_instance("espresso", "m1", root / "synth", seed=5, reference=False, n_train=14, n_test=0, n_live=5,
                            res=(200, 150), detail=0.5, device="cpu")
    lift_instance(src, masks="gt", features="handcrafted", device="cpu", cfg=LiftConfig(min_part_gaussians=8, min_view_pixels=4))
    inst = root / "real" / "espresso" / "m1"
    g = load_gaussians_ply(src / "splat.ply")
    save_gaussians_ply(inst / "splat.ply", g, include_extra=False)
    truth = {"g": g, "meta": load_json(src / "object.json"), "src": src}
    for split, name in (("train", "train"), ("live", "heldout")):
        cams = load_cameras(src / split / "cameras.json")
        rows = []
        (inst / name / "rgb").mkdir(parents=True)
        for c in cams:
            shutil.copy(src / split / "rgb" / f"{c.name}.png", inst / name / "rgb" / f"{c.name}.png")
            rows.append({"file": f"{c.name}.png", "camera": c, "gt": load_label_png(src / split / "gt" / f"{c.name}.png") - 1,
                         "depth": load_depth_png(src / split / "depth" / f"{c.name}.png")})
            c.name = f"{c.name}.png"  # prep_instance.py names a camera after its image file
        save_cameras(inst / name / "cameras.json", cams)
        truth[name] = rows
    dump_json({"clip": "fake", "normalised": None, "test_is_held_out": True}, inst / "prep.json")
    pm = PartMap.load(src / "lifted")
    for p in pm.parts:  # a real lift names nothing
        p.name = p.concept = p.label = ""
        p.gt = None
    pm.save(inst / "lifted")
    task = make_task(truth["meta"])
    clicks = make_clicks(truth, task, np.random.default_rng(7))
    return {"root": root, "instance": inst, "truth": truth, "task": task, "clicks": clicks}


@pytest.fixture(scope="session")
def capture(tmp_path_factory):
    root = tmp_path_factory.mktemp("annotate")
    yield build_capture(root)
    shutil.rmtree(root, ignore_errors=True)


def fresh(capture, tmp_path) -> Path:
    """An unannotated copy of the capture that a test may change."""
    inst = tmp_path / "espresso" / "m1"
    shutil.copytree(capture["instance"], inst)
    return inst


@pytest.fixture(scope="session")
def annotated(capture, tmp_path_factory):
    """The capture after all stages, with oracle masks. Read-only: tests that change it take a copy."""
    inst = tmp_path_factory.mktemp("annotated") / "espresso" / "m1"
    shutil.copytree(capture["instance"], inst)
    report = annotate_instance(inst, capture["clicks"], capture["task"], masks=oracle(capture["truth"]), device="cpu")
    return {"instance": inst, "report": report, **{k: capture[k] for k in ("truth", "task", "clicks")}}


def copy_of(annotated, tmp_path) -> Path:
    """A copy of the annotated instance that a test may change."""
    inst = tmp_path / "espresso" / "m1"
    shutil.copytree(annotated["instance"], inst)
    return inst


def depth0(row: dict) -> np.ndarray:
    """A true depth image in the annotation's convention: 0 where there is no surface."""
    return np.nan_to_num(row["depth"], nan=0.0).astype(np.float32)


def target_truth_of(inst: Path):
    """What the evaluation builds from an annotated instance (evaluation.run.target_truth)."""
    g, meta = load_instance_gaussians(inst), load_json(inst / "object.json")
    gt = g.extra["gt_part"].astype(np.int32)
    web = gt_partmap_web(g, gt, meta["parts"])
    web["points"] = {str(p["id"]): g.means[(gt == p["id"]) & (g.opacities() > 0.3)].tolist() for p in web["parts"]}
    return TargetTruth.from_web_partmap(web), meta, g


def run(inst, annotated, stages, clicks=None, **kw) -> dict:
    kw.setdefault("masks", oracle(annotated["truth"]))
    kw.setdefault("pictures", False)
    return annotate_instance(inst, clicks or annotated["clicks"], annotated["task"], stages=stages, device="cpu", **kw)


# ----------------------------------------------------------------------------- 1. spots
def test_spots_land_on_the_true_spots(annotated):
    truth, task = annotated["truth"], annotated["task"]
    meta = load_json(annotated["instance"] / "object.json")
    ids = {p["name"]: p["id"] for p in meta["parts"]}
    gt = meta["anchors_gt"]
    assert [a["step"] for a in gt] == list(range(len(task["steps"]))), "one entry per task step, in step order"
    errs = []
    for a, st, t in zip(gt, task["steps"], truth["meta"]["anchors_gt"]):
        assert a["part"] == st["part"] and a["part_id"] == ids[st["part"]]
        assert a["status"] == "checked_ok" and a["used"] == "pixel" and a["why"] is None
        assert a["check"]["error_px"] <= a["check"]["tol_px"] == 3.0 and a["check"]["frame"] != a["frame"]
        assert {"frame", "split", "px", "depth_m", "edge_m", "n_used", "offset_px"} <= set(a)
        errs.append(float(np.linalg.norm(np.asarray(a["position"]) - np.asarray(t["position"]))))
    print(f"\nspot error against the true spots, mm: median {1000 * np.median(errs):.1f}, max {1000 * max(errs):.1f}")
    assert np.median(errs) < 0.005 and max(errs) < 0.015, "about 1 cm: a pixel is 5 to 6 mm on the machine here"
    counts = annotated["report"]["stages"]["spots"]["counts"]
    assert counts == {"checked_ok": 10, "checked_bad": 0, "unchecked": 0, "no_spot": 0, "not_marked": 0}
    # Every spot lies on its own part as the evaluation looks it up. The thin steam wand's click falls millimetres
    # beside the wand, nearer to a Gaussian of the tray under it: that spot is moved onto the wand, and says so.
    obj = annotated["report"]["stages"]["object"]
    assert all(a["on_part"] and a["landed"] == a["part"] for a in gt) and obj["off_part"] == [] and obj["not_used"] == []
    snapped = [a["step"] for a in gt if "snapped_m" in a]
    assert set(snapped) <= {8} and [r["step"] for r in obj["snapped"]] == snapped == meta["annotation"]["spots"]["snapped"]
    for a in gt:
        if "snapped_m" in a:
            moved = float(np.linalg.norm(np.asarray(a["position"]) - np.asarray(a["clicked_position"])))
            assert moved == pytest.approx(a["snapped_m"]) and 0 < a["snapped_m"] <= AnnotateConfig().snap_m
            assert a["part_distance_m"] == a["snapped_m"]
        else:
            assert "clicked_position" not in a
    # so the perfect answer is scored as correct on every step: a placement exactly on the marked spot
    t, _, _ = target_truth_of(annotated["instance"])
    tol = Tolerances()
    for a in gt:
        c = classify(a["part_id"], landed_part_3d(t, np.asarray(a["position"]), tol.lookup_m), 0.0, tol.correct_m, t)
        assert c.error_class.value == "correct", (a["step"], a["part"], c)


def test_a_wrong_second_click_is_caught_and_a_right_one_passes(capture):
    truth = capture["truth"]
    (f1, p1, _), (f2, p2, _) = spot_views(truth, 2)[:2]  # a button
    spot = spot_from_click(depth0(f1), f1["camera"], p1)
    ok = check_spot(spot["position"], f2["camera"], depth0(f2), p2)
    assert ok["status"] == "checked_ok" and ok["why"] is None and ok["error_px"] <= ok["tol_px"] == 3.0
    assert ok["distance_m"] <= ok["tol_m"] == 0.015 and abs(ok["depth_residual_m"]) < 0.02 and ok["second_position"] is not None
    assert ok["parallax_deg"] is None, "without the first camera the angle between the views is not tested"
    moved = [p2[0] + (9 if p2[0] < 100 else -9), p2[1]]
    bad = check_spot(spot["position"], f2["camera"], depth0(f2), moved)
    assert bad["status"] == "checked_bad" and "px from the second click (allowed: 3.0 px)" in bad["why"]
    assert 7.5 < bad["error_px"] < 10.5
    # the tolerance follows the size of the photo, and can be set
    assert an.check_tolerance_px(Camera(540, 960, 700.0, 700.0, 270.0, 480.0)) == 12.0
    loose = AnnotateConfig(check_tol_px=20.0, check_tol_m=None)
    assert an.check_tolerance_px(f2["camera"], loose) == 20.0
    assert check_spot(spot["position"], f2["camera"], depth0(f2), moved, loose)["status"] == "checked_ok"
    # with the pixels allowed, the two clicks still do not agree in 3D: the spot is not confirmed
    far = check_spot(spot["position"], f2["camera"], depth0(f2), moved, AnnotateConfig(check_tol_px=20.0))
    assert far["status"] == "unchecked" and far["distance_m"] > 0.015 and "apart in 3D (allowed: 1.5 cm)" in far["why"]


def shifted(cam: Camera, dx: float) -> Camera:
    """The camera moved sideways by ``dx`` metres, looking the same way: the next frame of a walk around."""
    w2c = cam.w2c.copy()
    w2c[0, 3] -= dx
    return Camera(cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, w2c, name=cam.name)


def test_a_second_view_confirms_the_depth_only_from_another_side(capture):
    """A first click whose depth is centimetres off (a depth edge, a thin part) reprojects within a few pixels
    in most views. Neither a second view from beside the first nor one whose own 3D point disagrees confirms it."""
    from cwar.gs.raster import Rasterizer

    truth = capture["truth"]
    ras = Rasterizer(truth["g"], device="cpu")
    depths: dict[str, np.ndarray] = {}

    def depth_of(f: dict) -> np.ndarray:
        if f["file"] not in depths:
            depths[f["file"]] = an.render_depth(ras, f["camera"])
        return depths[f["file"]]

    near_ok = near_wrong = far_wrong = 0
    for k, a in enumerate(truth["meta"]["anchors_gt"]):
        (f1, p1), (f2, p2) = confirmed_views(truth, k, depth_of)
        cam1 = f1["camera"]
        spot = np.asarray(spot_from_click(depth_of(f1), cam1, p1)["position"])
        ray = (spot - cam1.center) / np.linalg.norm(spot - cam1.center)
        # the view the fixture chose confirms the spot, and is from another side
        good = check_spot(spot, f2["camera"], depth_of(f2), p2, first_cam=cam1)
        assert good["status"] == "checked_ok" and good["parallax_deg"] >= 15.0 and good["distance_m"] <= 0.015
        assert good["parallax_deg"] == pytest.approx(an.view_angle_deg(spot, cam1, f2["camera"]))
        # ... but not a spot pushed along the first ray by more than the two clicks may differ
        for d in (0.025, -0.025, 0.03):
            wrong = check_spot(spot + d * ray, f2["camera"], depth_of(f2), p2, first_cam=cam1)
            if abs(d) - good["distance_m"] > 0.015:  # then the two 3D points are further apart than allowed
                far_wrong += 1
                assert wrong["status"] in ("checked_bad", "unchecked") and wrong["why"], (k, d, wrong)
        # the first camera moved 1 and 3 cm sideways: the same rendered surface, seen from the same side
        for dx in (0.01, 0.03):
            cam2 = shifted(cam1, dx)
            depth2 = an.render_depth(ras, cam2)
            uv, z = cam2.project(np.asarray(a["position"], float)[None])
            if not cam2.in_image(uv, z)[0]:
                continue
            px2 = [int(uv[0][0]), int(uv[0][1])]  # the second click, on the true spot
            same = check_spot(spot, cam2, depth2, px2, first_cam=cam1)
            if same["error_px"] <= same["tol_px"] and same["distance_m"] is not None and same["distance_m"] <= 0.015:
                near_ok += 1
                assert same["status"] == "unchecked" and same["parallax_deg"] < 5.0, (k, dx, same)
                assert "degrees from the first (needed: 15)" in same["why"] and "too close to check the depth" in same["why"]
                assert check_spot(spot, cam2, depth2, px2)["status"] == "checked_ok", "the angle needs the first camera"
            for d in (0.02, -0.02, 0.028):  # the reviewer's cases: every one of them used to be confirmed
                wrong = check_spot(spot + d * ray, cam2, depth2, px2, first_cam=cam1)
                near_wrong += 1
                assert wrong["status"] != "checked_ok", (k, dx, d, wrong)
    print(f"\nsecond views: {near_ok} right spots seen from 1 and 3 cm beside the first view left unchecked; "
          f"{near_wrong} spots 2 to 2.8 cm wrong in depth not confirmed from there; {far_wrong} spots 2.5 to 3 cm wrong "
          "not confirmed from another side")
    assert near_ok >= 12 and near_wrong >= 45 and far_wrong >= 20
    # the stage hands the first camera over: the same clicks with a second view from beside the first
    assert AnnotateConfig().check_min_parallax_deg == 15.0 and AnnotateConfig().check_tol_m == 0.015


def test_an_occluded_or_missing_second_view_is_reported(capture):
    truth = capture["truth"]
    found = None
    for k, a in enumerate(truth["meta"]["anchors_gt"]):
        f1, p1, _ = spot_views(truth, k)[0]
        for f in truth["train"]:
            uv, z = f["camera"].project(np.asarray(a["position"])[None])
            if not f["camera"].in_image(uv, z)[0] or visible(f["camera"], f["depth"], a["position"])[0]:
                continue
            if np.isfinite(f["depth"][int(uv[0][1]), int(uv[0][0])]):  # another surface is in front of the spot
                found = found or (spot_from_click(depth0(f1), f1["camera"], p1), f, [int(uv[0][0]), int(uv[0][1])])
    assert found, "some spot is hidden behind the machine in some training view"
    spot, f, px = found
    chk = check_spot(spot["position"], f["camera"], depth0(f), px)
    assert chk["status"] == "checked_bad" and chk["why"].startswith("occluded in the second view")
    assert "in front of the spot" in chk["why"] and chk["depth_residual_m"] < -0.03
    assert chk["error_px"] < 3.0, "the click itself is where the spot projects: only the depth gives it away"
    # outside the second view, behind its camera, and where the splat shows nothing
    cam = f["camera"]
    far = check_spot(np.asarray(spot["position"]) + [5.0, 0, 0], cam, depth0(f), px)
    assert far["status"] == "checked_bad" and far["why"] == "the spot falls outside the second view"
    behind = check_spot(cam.center - cam.forward, cam, depth0(f), px)
    assert behind["status"] == "checked_bad" and "behind the camera" in behind["why"]
    ys, xs = np.nonzero(depth0(f) == 0)
    air = cam.unproject(np.array([[xs[0] + 0.5, ys[0] + 0.5]]), np.array([0.8]))[0]
    empty = check_spot(air, cam, depth0(f), [int(xs[0]), int(ys[0])])
    assert empty["status"] == "checked_bad" and "shows no surface" in empty["why"] and empty["second_position"] is None


def test_a_click_beside_a_surface_takes_the_nearest_surface_not_a_blend():
    cam = Camera(40, 30, 50.0, 50.0, 20.0, 15.0)
    depth = np.zeros((30, 40), np.float32)
    depth[:, 16:18] = 1.0  # a thin near part
    depth[:, 20:] = 2.0  # the surface behind it; columns 18 and 19 show nothing
    spot = spot_from_click(depth, cam, [18, 10])
    win = depth[6:15, 14:23]
    assert np.median(win[win > 0]) == 2.0, "the plain median over the window is on the far surface"
    assert spot["used"] == "window" and spot["depth_m"] == 1.0 and spot["offset_px"] == 1.0 and spot["n_used"] == 18
    assert np.allclose(spot["position"], cam.unproject(np.array([[18.5, 10.5]]), np.array([1.0]))[0])
    # on a slope the nearby depths agree with the nearest one and are averaged by the median
    slope = np.zeros((30, 40), np.float32)
    slope[:, 20:] = 1.0 + 0.002 * np.arange(20)[None, :]
    s = spot_from_click(slope, cam, [18, 10])
    assert s["used"] == "window" and 1.0 < s["depth_m"] < 1.008 and s["n_used"] == 27
    # the clicked pixel's own depth when it has one; "edge_m" tells a click on a depth edge
    on = spot_from_click(depth, cam, [17, 10])
    assert on["used"] == "pixel" and on["depth_m"] == 1.0 and on["offset_px"] == 0.0 and on["edge_m"] == 0.0
    step = np.where(np.arange(40)[None, :] < 18, 1.0, 2.0).repeat(30, 0).astype(np.float32)
    assert spot_from_click(step, cam, [18, 10])["edge_m"] == 1.0
    # nothing to take
    none = spot_from_click(np.zeros((30, 40), np.float32), cam, [5, 5])
    assert none["position"] is None and none["why"] == "the splat shows no surface within 4 px of the click"
    assert "outside the frame of 40 x 30" in spot_from_click(depth, cam, [40, 5])["why"]
    assert spot_from_click(depth, cam, [18, 10], AnnotateConfig(window_px=0))["position"] is None


def test_a_click_on_the_background_or_no_click_gives_no_spot(annotated, tmp_path):
    from scipy import ndimage

    inst = copy_of(annotated, tmp_path)
    clicks = copy.deepcopy(annotated["clicks"])
    row = next(f for f in annotated["truth"]["train"] if f["file"] == clicks["spots"][4]["frame"])
    ys, xs = np.nonzero(~ndimage.binary_dilation(depth0(row) > 0, iterations=8))
    clicks["spots"][4]["px"] = [int(xs[0]), int(ys[0])]  # step 4: on the wall behind the machine
    del clicks["spots"][7]  # step 7: not marked
    rep = run(inst, annotated, ("spots", "object", "guidance"), clicks)
    gt = load_json(inst / "object.json")["anchors_gt"]
    assert len(gt) == 10 and [a["step"] for a in gt] == list(range(10))
    assert gt[4]["position"] is None and gt[4]["part_id"] is None and gt[4]["status"] == "no_spot"
    assert gt[4]["why"] == "the splat shows no surface within 4 px of the click" and gt[4]["px"] == clicks["spots"][4]["px"]
    assert gt[7] == {"step": 7, "part": "steam_knob", "part_id": None, "position": None, "status": "no_spot",
                     "why": "no spot is marked for this step"}
    counts = rep["stages"]["spots"]["counts"]
    assert counts["no_spot"] == 1 and counts["not_marked"] == 1 and counts["checked_ok"] == 8
    assert any("step 5 (drip_grate): no spot" in w for w in rep["warnings"]), "messages number steps from 1, as the page"
    # readers skip the two steps: the export's spots and the guidance package
    web = export_web(inst, tmp_path / "web", use_gt_parts=True)
    assert [s["step"] for s in web["spots"]] == [0, 1, 2, 3, 5, 6, 8, 9]
    pkg = load_json(guidance_file(inst))
    assert [a["content"]["step"] for a in pkg["anchors"]] == [1, 2, 3, 4, 6, 7, 9, 10]
    assert [a["id"] for a in pkg["anchors"]] == ["a1", "a2", "a3", "a4", "a6", "a7", "a9", "a10"]


def test_a_spot_that_failed_its_check_or_lies_off_its_part_is_not_used_as_truth(annotated, tmp_path):
    """No reader looks at a spot's status: the evaluation, the export and the guidance skip an entry of anchors_gt
    only when its position is null. So a spot the second view contradicted, and one that lies on another part,
    lose their position (the clicked point is kept beside it)."""
    inst = copy_of(annotated, tmp_path)
    clicks = copy.deepcopy(annotated["clicks"])
    s0, s2, s9 = clicks["spots"][0], clicks["spots"][2], clicks["spots"][9]
    s0["check"]["px"][0] += 40 if s0["check"]["px"][0] < 100 else -40  # step 0: the second click is somewhere else
    s2.update(frame=s9["frame"], px=list(s9["px"]), check=None)  # step 2 (button 1): clicked on the drip tray
    s2.pop("split", None)
    rep = run(inst, annotated, ("spots", "object", "guidance"), clicks)
    gt = load_json(inst / "object.json")["anchors_gt"]
    assert rep["stages"]["spots"]["counts"]["checked_bad"] == 1
    assert gt[0]["status"] == "checked_bad" and gt[0]["position"] is None and gt[0]["part_id"] is None
    assert len(gt[0]["clicked_position"]) == 3 and gt[0]["why"].startswith("the second view did not confirm the spot: ")
    assert gt[0]["check"]["error_px"] > gt[0]["check"]["tol_px"]
    assert gt[2]["status"] == "off_part" and gt[2]["position"] is None and gt[2]["part_id"] is None
    assert gt[2]["on_part"] is False and gt[2]["landed"] == "drip_tray" and gt[2]["part_distance_m"] > 0.01
    assert len(gt[2]["clicked_position"]) == 3 and gt[2]["why"].startswith("the spot does not lie on button_1: the part is ")
    assert all(a["position"] is not None and a["status"] == "checked_ok" for a in gt if a["step"] not in (0, 2))
    obj = rep["stages"]["object"]
    assert obj["spots"] == 8 and obj["off_part"] == [2] and [(r["step"], r["status"]) for r in obj["not_used"]] == [
        (0, "checked_bad"), (2, "off_part")]
    note = load_json(inst / "object.json")["annotation"]["spots"]
    assert note["not_used"] == [0, 2] and note["status"]["0"] == "checked_bad" and note["status"]["2"] == "off_part"
    assert any("step 1 (water_tank): the spot is not used" in w for w in rep["warnings"])
    assert any("step 3 (button_1): the nearest labelled Gaussian" in w and "belongs to drip_tray" in w
               and "The spot is not used" in w for w in rep["warnings"])
    text = an.summary(rep)
    assert "object.json: 8 of 10 steps have a spot" in text and "SPOT NOT USED: step 1 (water_tank)" in text
    assert "SPOT NOT USED: step 3 (button_1): the spot does not lie on button_1" in text and "1 failed the check" in text
    assert "spots off their part: steps [3]" in text and "steps are numbered from 1" in text
    # the readers skip both steps
    assert [s["step"] for s in export_web(inst, tmp_path / "web", use_gt_parts=True)["spots"]] == [1, 3, 4, 5, 6, 7, 8, 9]
    assert [a["content"]["step"] for a in load_json(guidance_file(inst))["anchors"]] == [2, 4, 5, 6, 7, 8, 9, 10]
    # the check pictures draw what object.json uses: the two spots it drops are drawn as not used, where they were clicked
    drawn = pictures_drawn(inst, annotated, clicks)
    for k in (0, 2):
        rings = [s for _, s in drawn if s["step"] == k]
        assert rings and all(s["used"] is False for s in rings), "a dropped spot is not drawn like a confirmed one"
    assert all(s["used"] is True and s["status"] == "checked_ok" for _, s in drawn if s["step"] not in (0, 2))
    fr, ring = next((fr, s) for fr, s in drawn if s["step"] == 2)
    uv, _ = fr.camera.project(np.asarray(gt[2]["clicked_position"], float)[None])
    assert ring["uv"] == pytest.approx(uv[0].tolist())
    # on request the points are kept, and then they are scored against: the report says what that means
    rep = run(inst, annotated, ("object",), clicks, cfg=AnnotateConfig(keep_bad_spots=True))
    kept = load_json(inst / "object.json")["anchors_gt"]
    assert kept[0]["status"] == "checked_bad" and kept[0]["position"] == gt[0]["clicked_position"] and kept[0]["part_id"] is not None
    assert kept[2]["status"] == "unchecked" and kept[2]["position"] == gt[2]["clicked_position"] and kept[2]["on_part"] is False
    assert rep["stages"]["object"]["spots"] == 10 and rep["stages"]["object"]["not_used"] == []
    assert any("step 3 (button_1)" in w and "scored as landing on the wrong part" in w for w in rep["warnings"])


def pictures_drawn(inst, annotated, clicks=None) -> list[tuple]:
    """(frame, ring) for every spot the check pictures of an annotated instance draw on their right half."""
    run_ = an._Run(inst, clicks or annotated["clicks"], annotated["task"], oracle(annotated["truth"]), "lifted", None, None,
                   an.REST_PART, "cpu", AnnotateConfig(), True)
    drawn, real = [], an.check_picture
    frames = {}

    def spy(image, table, masks=None, clicks=None, spots=None, rendered=None, projected=None, rest=an.REST_PART):
        frames.setdefault("n", 0)
        frames["n"] += 1
        drawn.extend((frames["current"], s) for s in projected or [])
        return real(image, table, masks, clicks, spots, rendered, projected, rest)

    image = run_.image

    def image_of(fr):  # the picture of a frame is drawn right after its photo is read
        frames["current"] = fr
        return image(fr)

    run_.image = image_of
    an.check_picture, saved = spy, an.check_picture
    try:
        run_.pictures()
    finally:
        an.check_picture = saved
    return drawn


def test_check_pictures_tell_spots_hidden_from_the_view(annotated, tmp_path):
    """A spot behind the machine must not be drawn as if it lay on the surface in front of it: each ring is tested
    with the evaluation's visibility rule (|rendered depth - z| < 3 cm + 2 % of z)."""
    from cwar.gs.raster import Rasterizer

    inst = copy_of(annotated, tmp_path)
    drawn = pictures_drawn(inst, annotated)
    meta = load_json(inst / "object.json")
    ras = Rasterizer(load_gaussians_ply(inst / "splat.ply"), device="cpu")
    depth = {}
    hidden = 0
    for fr, s in drawn:
        X = np.asarray(meta["anchors_gt"][s["step"]]["position"], float)
        uv, z = fr.camera.project(X[None])
        assert s["uv"] == pytest.approx(uv[0].tolist()) and s["used"] is True
        d = depth.setdefault(fr.key, an.render_depth(ras, fr.camera))
        dz = float(d[int(uv[0, 1]), int(uv[0, 0])])
        assert s["hidden"] == (not (dz > 0 and abs(dz - z[0]) < 0.03 + 0.02 * z[0])), (fr.key, s)
        hidden += s["hidden"]
    print(f"\n{hidden} of {len(drawn)} rings drawn are spots hidden from their view")
    assert 0 < hidden < len(drawn), "the fixture's photos see some spots and not others"
    pic = np.asarray(an.check_picture(np.full((60, 80, 3), 250, np.uint8), [{"id": 0, "name": "knob"}], None,
                                      rendered=np.zeros((60, 80), np.int32),
                                      projected=[{"step": 0, "uv": [40.5, 30.5], "status": "checked_ok", "hidden": True}]))
    ring = pic[30 - 5:30 + 6, 80 + 40 - 5:80 + 40 + 6]
    assert not (ring == (0, 255, 0)).all(-1).any() and (ring == (170, 170, 170)).all(-1).any(), "hidden: grey, not green"
    assert (pic[3:12, 80 + 3:80 + 12] == 0).all(-1).any(), "the key sits on a dark box, readable on a light photo"
    # two steps that share a spot (a task can press one button twice) are numbered together, not one over the other
    def drawn(steps, **kw):
        white = np.full((60, 80, 3), 250, np.uint8)
        return np.asarray(an.check_picture(white, [{"id": 0, "name": "knob"}], None, rendered=np.zeros((60, 80), np.int32),
                                           spots=[{"step": k, "px": [20, 30]} for k in steps],
                                           projected=[{"step": k, "uv": [20.5, 30.5], "status": "checked_ok"} for k in steps], **kw))
    both, last, first = drawn([1, 9]), drawn([9]), drawn([1])
    dark = lambda p, x0: int((p[:, x0:x0 + 80] == 0).all(-1).sum())  # the pixels of the labels' dark boxes in one panel
    for x0 in (0, 80):
        assert dark(both, x0) > dark(last, x0) > dark(first, x0), "'2, 10' is wider than '10', which is wider than '2'"
    apart = np.asarray(an.check_picture(np.full((60, 80, 3), 250, np.uint8), [{"id": 0, "name": "knob"}], None,
                                        spots=[{"step": 1, "px": [20, 30]}, {"step": 9, "px": [50, 30]}]))
    key = dark(drawn([]), 0)  # the dark box of the parts' key, in every picture
    assert dark(apart, 0) - key == (dark(first, 0) - key) + (dark(last, 0) - key), "spots at different places keep a number each"


def test_a_spot_just_beside_its_part_is_moved_onto_it(annotated, tmp_path):
    """The evaluation takes the part of the Gaussian nearest a placement. A marked spot whose nearest Gaussian
    belongs to a neighbour (a contact of two parts, a thin part with the surface behind it showing through) would
    make the perfect answer a semantic error, and the guidance would be authored on the neighbour's piece."""
    inst = copy_of(annotated, tmp_path)
    meta = load_json(inst / "object.json")
    a = meta["anchors_gt"][3]  # the portafilter
    assert "snapped_m" not in a and a["on_part"]
    g, labels = load_gaussians_ply(inst / "splat.ply"), np.load(inst / GT_PART_FILE)
    body, X = len(meta["parts"]) - 1, np.asarray(a["position"])
    d = np.linalg.norm(g.means - X, axis=1)
    surface = g.opacities() > AnnotateConfig().opacity_min

    def with_a_hole(radius: float) -> float:
        """The labels as if the part's mask had missed what lies within ``radius`` of the click; returns how far
        the part then is from the spot."""
        gt = labels.copy()
        gt[(gt == a["part_id"]) & (d < radius)] = body
        np.save(inst / GT_PART_FILE, gt)
        return float(d[(gt == a["part_id"]) & surface].min())

    left = with_a_hole(0.004)
    assert 0.004 <= left < 0.009
    rep = run(inst, annotated, ("object", "guidance"), strict=False)  # the labels are not the parts stage's any more
    b = load_json(inst / "object.json")["anchors_gt"][3]
    assert b["status"] == "checked_ok" and b["part_id"] == a["part_id"] and b["on_part"] and b["landed"] == "portafilter"
    assert b["clicked_position"] == a["position"] and b["snapped_m"] == pytest.approx(left) == b["part_distance_m"]
    assert float(np.linalg.norm(np.asarray(b["position"]) - X)) == pytest.approx(left, abs=1e-6)
    assert {"step": 3, "part": "portafilter", "moved_m": b["snapped_m"]} in rep["stages"]["object"]["snapped"]
    assert 3 in load_json(inst / "object.json")["annotation"]["spots"]["snapped"] and rep["stages"]["object"]["off_part"] == []
    assert "moved onto their part: steps" in an.summary(rep)
    row = next(r for r in rep["stages"]["guidance"]["anchors"] if r["step"] == 3)
    assert row["named"] == "portafilter", "the step is authored on a piece of its own part"
    # further than snap_m the click or the mask is wrong, not a contact: the spot is not used (see the test above)
    far = with_a_hole(0.014)
    assert far > AnnotateConfig().snap_m
    rep = run(inst, annotated, ("object",), strict=False)
    c = load_json(inst / "object.json")["anchors_gt"][3]
    assert c["status"] == "off_part" and c["position"] is None and c["clicked_position"] == a["position"]
    assert c["part_distance_m"] == pytest.approx(far) and "snapped_m" not in c and rep["stages"]["object"]["off_part"] == [3]


def test_a_click_on_a_depth_edge_is_told_with_or_without_a_second_view(annotated, tmp_path):
    inst = copy_of(annotated, tmp_path)
    cfg = AnnotateConfig(edge_warn_m=0.0015)  # low enough that some of the fixture's confirmed spots count as on an edge
    rep = run(inst, annotated, ("spots",), cfg=cfg)
    spots = rep["stages"]["spots"]["spots"]
    on_edge = [s for s in spots if s["edge_m"] > 0.0015]
    assert on_edge and all(s["status"] == "checked_ok" for s in spots), "every spot of the fixture has a confirming second view"
    told = [w for w in rep["warnings"] if "the click sits on a depth edge" in w]
    assert len(told) == len(on_edge) and all(any(f"step {s['step'] + 1} ({s['part']})" in w for w in told) for s in on_edge)
    assert not any("add a second view" in w for w in told), "these have one"
    one = copy.deepcopy(annotated["clicks"])
    k = on_edge[0]["step"]
    one["spots"][k]["check"] = None
    rep = run(inst, annotated, ("spots",), one, cfg=cfg)
    assert any(f"step {k + 1} (" in w and "depth edge" in w and w.endswith("add a second view from another side") for w in rep["warnings"])


def test_a_file_with_spots_only_is_read_by_the_spots_stage_alone(annotated, tmp_path):
    """Spots can be proposed before anybody has clicked the parts (scripts/real/propose_spots.py): stage spots reads
    no part clicks, so alone it takes such a file; every other stage still refuses it."""
    task = annotated["task"]
    only = copy.deepcopy(annotated["clicks"])
    only["parts"], only["hidden"] = [], []
    assert validate_clicks(only, task, spots_only=True) == []
    assert sum('has a spot but no clicks under "parts"' in p for p in validate_clicks(only, task)) == len({s["part"] for s in only["spots"]})
    rep = run(copy_of(annotated, tmp_path / "a"), annotated, ("spots",), only)
    full = run(copy_of(annotated, tmp_path / "b"), annotated, ("spots",))
    assert rep["ran"] == ["spots"] and rep["stages"]["spots"]["spots"] == full["stages"]["spots"]["spots"], \
        "the same spots and checks as with the part clicks"
    assert rep["stages"]["spots"]["counts"]["checked_ok"] == len(task["steps"])
    inst = copy_of(annotated, tmp_path / "c")
    for stages in (("spots", "parts"), ("parts",), ("object",), ("spots", "object", "guidance")):
        with pytest.raises(AnnotationError) as e:
            run(inst, annotated, stages, only)
        assert any('has a spot but no clicks under "parts"' in p for p in e.value.problems), stages
    # a file that is wrong in another way is refused for stage spots too
    wrong = copy.deepcopy(only)
    wrong["task"] = "another-task"
    with pytest.raises(AnnotationError):
        run(inst, annotated, ("spots",), wrong)


def test_anchors_from_spots_keeps_part_and_position_together():
    task = {"steps": [{"text": "a", "part": "knob"}, {"text": "b", "part": "lid"}, {"text": "c", "part": "knob"}]}
    table = [{"id": 0, "name": "knob"}, {"id": 1, "name": "body"}]
    spots = {0: {"step": 0, "position": [0.1, 0.2, 0.3], "status": "unchecked", "frame": "f.png", "px": [1, 2], "check": None},
             1: {"step": 1, "position": [0.0, 0.0, 0.1], "status": "checked_ok"}}
    a = an.anchors_from_spots(task, spots, table)
    assert a[0]["part_id"] == 0 and a[0]["position"] == [0.1, 0.2, 0.3] and a[0]["status"] == "unchecked" and a[0]["px"] == [1, 2]
    assert a[1]["part_id"] is None and a[1]["position"] is None and "has no clicks" in a[1]["why"]
    assert a[2]["part_id"] is None and a[2]["position"] is None and a[2]["why"] == "no spot is marked for this step"
    assert [x["status"] for x in a] == ["unchecked", "no_spot", "no_spot"]
    # a spot its second view contradicted is not truth: readers skip an entry without a position, and none reads the status
    bad = {0: {"step": 0, "position": [0.1, 0.2, 0.3], "status": "checked_bad", "px": [1, 2],
               "check": {"why": "the spot falls 40.0 px from the second click (allowed: 12.0 px)"}}}
    b = an.anchors_from_spots(task, bad, table)[0]
    assert b["position"] is None and b["part_id"] is None and b["status"] == "checked_bad"
    assert b["clicked_position"] == [0.1, 0.2, 0.3] and b["px"] == [1, 2]
    assert b["why"] == "the second view did not confirm the spot: the spot falls 40.0 px from the second click (allowed: 12.0 px)"
    k = an.anchors_from_spots(task, bad, table, keep_bad=True)[0]
    assert k["position"] == [0.1, 0.2, 0.3] and k["part_id"] == 0 and k["status"] == "checked_bad" and "clicked_position" not in k


# ----------------------------------------------------------------------------- 2. parts
class StubLifter:
    """Per-view labels of the Gaussians given directly: -1 not observed, 0 observed outside every mask, p + 1
    inside part p's mask (what Lifter.votes returns)."""

    def __init__(self, n: int) -> None:
        self.g = type("G", (), {"n": n})()

    def votes(self, views, pca):
        return np.stack([v.labels for v in views]), None, None


def test_only_frames_with_a_mask_for_a_part_vote_on_it():
    views = [(None, [1, 1, 2, 0, -1, 1, 2, 0], [0, 1]),  # both parts have a mask in this frame
             (None, [1, 0, 1, 0, 1, -1, 0, -1], [0]),  # only part 0
             (None, [0, -1, 2, 2, -1, 2, 2, -1], [1])]  # only part 1
    labels, votes = an.vote_part_labels(StubLifter(8), views, 2, min_share=0.5)
    # Gaussian 2: inside part 0 in one of its two frames (0.5) and inside part 1 in both of its frames: 1 wins.
    # Gaussian 5: 1.0 for part 0 (the second frame does not see it) against 0.5 for part 1.
    # Gaussian 7: observed by one frame of each part, inside neither mask.
    assert labels.tolist() == [0, 0, 1, 1, 0, 0, 1, -1] and labels.dtype == np.int32
    assert votes["observed"].tolist() == [[2, 2, 2, 2, 1, 1, 2, 1], [2, 1, 2, 2, 0, 2, 2, 1]]
    assert votes["inside"].tolist() == [[2, 1, 1, 0, 1, 1, 0, 0], [0, 0, 2, 1, 0, 1, 2, 0]]
    assert votes["seen"].tolist() == [True] * 8 and votes["claimed"].tolist() == [5, 4] and votes["lost"].tolist() == [1, 1]
    strict, _ = an.vote_part_labels(StubLifter(8), views, 2, min_share=0.75)
    assert strict.tolist() == [0, -1, 1, -1, 0, 0, 1, -1]


def test_a_tie_goes_to_the_smaller_part():
    views = [(None, [1, 1, 1, 1, 0], [0]), (None, [2, 0, 0, 0, 2], [1])]
    labels, votes = an.vote_part_labels(StubLifter(5), views, 2)
    assert votes["claimed"].tolist() == [4, 2]
    assert labels.tolist() == [1, 0, 0, 0, 1], "Gaussian 0 is fully inside both: the part claiming fewer Gaussians takes it"
    # equal sizes: the lower id
    even, _ = an.vote_part_labels(StubLifter(3), [(None, [1, 1, 0], [0]), (None, [2, 0, 2], [1])], 2)
    assert even.tolist() == [0, 0, 1]
    nothing, _ = an.vote_part_labels(StubLifter(3), [], 2)
    assert nothing.tolist() == [-1, -1, -1]


def test_a_mask_of_a_larger_part_does_not_out_vote_the_small_part_inside_it():
    """A panel clicked in a frame where the button on it was not clicked has a mask that includes the button, and no
    mask of the button in that frame contradicts it. Gaussians 0 and 1 are the button, 2 to 5 the panel."""
    # the button in three frames (Gaussian 1 inside two of its masks), the panel in one
    a = [(None, [1, 1, 0, 0, 0, 0], [0]), (None, [1, 1, 0, 0, 0, 0], [0]), (None, [1, 0, 0, 0, 0, 0], [0]),
         (None, [2, 2, 2, 2, 2, 2], [1])]
    labels, votes = an.vote_part_labels(StubLifter(6), a, 2)
    assert votes["inside"].tolist() == [[3, 2, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]] and votes["claimed"].tolist() == [2, 6]
    assert labels.tolist() == [0, 0, 1, 1, 1, 1], "2 of 3 frames of the button are not out-voted by 1 of 1 of the panel"
    assert votes["lost"].tolist() == [0, 2]
    # the button in one frame, the panel in three others
    b = [(None, [1, 1, 0, 0, 0, 0], [0])] + [(None, [2, 2, 2, 2, 2, 2], [1])] * 3
    labels, _ = an.vote_part_labels(StubLifter(6), b, 2)
    assert labels.tolist() == [0, 0, 1, 1, 1, 1], "nor is its one frame by three frames of the panel"
    # one of the button's two masks took Gaussian 2 of the panel: half of its frames against all of the panel's
    c = [(None, [1, 1, 1, 0, 0, 0], [0]), (None, [1, 1, 0, 0, 0, 0], [0])] + [(None, [0, 0, 2, 2, 2, 2], [1])] * 3
    labels, votes = an.vote_part_labels(StubLifter(6), c, 2)
    assert votes["claimed"].tolist() == [3, 4] and labels.tolist() == [0, 0, 1, 1, 1, 1], "a split vote yields to a majority"
    # ... and stands when no part has a majority: the better share, then the smaller part
    d = [(None, [1, 1, 1], [0]), (None, [1, 0, 0], [0]), (None, [0, 2, 2], [1]), (None, [0, 0, 0], [1]), (None, [0, 2, 0], [1])]
    labels, votes = an.vote_part_labels(StubLifter(3), d, 2, min_share=0.3)
    assert votes["inside"].tolist() == [[2, 1, 1], [0, 2, 1]]
    assert labels.tolist() == [0, 1, 0], "Gaussian 1: 2 of 3 beats 1 of 2; Gaussian 2: 1 of 2 beats 1 of 3"


def test_two_parts_given_the_same_mask_count_for_neither_in_that_frame():
    tray, grate, button = (np.zeros((10, 10), bool) for _ in range(3))
    tray[2:8, 2:8], grate[2:8, 2:8], button[0, 0] = True, True, True
    grate[2, 2] = False  # smaller by one pixel: the smaller-mask rule would give it everything
    lab, overlaps = an.resolve_overlaps({0: tray, 1: grate, 2: button})
    assert (lab[2:8, 2:8] == 0).all() and lab[0, 0] == 3, "neither tray nor grate is painted; the button is"
    assert overlaps == [{"parts": [0, 1], "pixels": 35, "given_to": None, "iou": 35 / 36, "same": True}]
    lab, overlaps = an.resolve_overlaps({0: tray, 1: grate, 2: button}, same_iou=None)
    assert (lab == 2).sum() == 35 and overlaps[0]["given_to"] == 1, "without the rule, the behaviour before"
    # a third part inside both keeps its pixels, and its overlap with a part left out says nobody else got them
    knob = np.zeros((10, 10), bool)
    knob[4:6, 4:6] = True
    lab, overlaps = an.resolve_overlaps({0: tray, 1: grate, 3: knob})
    assert (lab == 4).sum() == 4 and (lab[2:8, 2:8] == 0).sum() == 32
    assert [o["given_to"] for o in overlaps if not o.get("same")] == [3, 3]


class Twin:
    """Oracle masks, except that in one frame two parts both get the union of their true masks (SAM taking a
    tray and the grate on it as one thing)."""

    def __init__(self, truth: dict, frame: str, parts: tuple[str, str]) -> None:
        self.base = oracle(truth)
        self.labels = {f"train-{Path(f['file']).stem}": f["gt"] for f in truth["train"]}
        ids = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
        self.frame, self.ids = frame, [ids[n] for n in parts]

    def mask(self, image, points, labels, frame=None):
        m = self.base.mask(image, points, labels, frame=frame)
        lab = self.labels[frame.key]
        if frame.name == self.frame and any(m[lab == i].any() for i in self.ids):
            return np.isin(lab, self.ids)
        return m


def test_a_frame_where_two_parts_got_the_same_mask_votes_for_neither(annotated, capture, tmp_path):
    clicks = annotated["clicks"]
    by_frame = {}
    for p in clicks["parts"]:
        for c in p["clicks"]:
            if c["label"] == 1:
                by_frame.setdefault(c["frame"], set()).add(p["name"])
    frame, pair = next((f, tuple(sorted(n))[:2]) for f, n in sorted(by_frame.items()) if len(n - {"body"}) >= 2
                       for n in [n - {"body"}])
    inst = fresh(capture, tmp_path)
    rep = run(inst, annotated, ("parts",), masks=Twin(annotated["truth"], frame, pair))
    st = rep["stages"]["parts"]
    same = st["same_masks"]
    assert [(r["frame"], sorted(r["parts"])) for r in same] == [(frame, sorted(pair))] and same[0]["iou"] == 1.0
    assert not any(o["frame"] == frame and sorted(o["parts"]) == sorted(pair) for o in st["overlaps"])
    row = next(r for r in st["frames"] if r["frame"] == frame)
    assert sorted(row["left_out"]) == sorted(pair) and not set(pair) & set(row["parts"])
    for name in pair:
        assert frame not in st["parts"][name]["frames"], "the frame does not count for either part"
        assert any(m["frame"] == frame and m["left_out"].startswith("the same mask as") for m in st["parts"][name]["masks"])
    assert any(w.startswith(f"{frame}: SAM gave ") and "neither counts in this photo" in w and "not the part" in w
               for w in rep["warnings"])
    assert f"SAME MASK: {same[0]['parts'][0]} and {same[0]['parts'][1]} in {frame}" in an.summary(rep)
    # what the frame would have done with the smaller-mask rule: the part that is larger by a little loses there
    truth_labels = np.load(annotated["instance"] / GT_PART_FILE)
    ids = {p["name"]: p["id"] for p in st["table"]}
    now = np.load(inst / GT_PART_FILE)
    old = fresh(capture, tmp_path / "old")
    run(old, annotated, ("parts",), masks=Twin(annotated["truth"], frame, pair), cfg=AnnotateConfig(same_mask_iou=None))
    before = np.load(old / GT_PART_FILE)
    keep = {n: (float((now[truth_labels == ids[n]] == ids[n]).mean()), float((before[truth_labels == ids[n]] == ids[n]).mean()))
            for n in pair}
    print(f"\nshare of its oracle-run Gaussians each part keeps (same-mask rule, smaller-mask rule): {keep}")
    # the part the smaller-mask rule handed the region against does no worse; the frame's evidence is lost for both
    assert min(k[0] for k in keep.values()) >= min(k[1] for k in keep.values())


def test_overlapping_masks_are_resolved_to_the_smaller_one():
    big, small, other = (np.zeros((6, 8), bool) for _ in range(3))
    big[1:5, 1:7], small[2:4, 2:4], other[0, 0] = True, True, True
    lab, overlaps = an.resolve_overlaps({0: big, 1: small, 2: other})
    assert (lab[2:4, 2:4] == 2).all() and (lab == 1).sum() == 20 and lab[0, 0] == 3 and (lab == 0).sum() == 23
    assert overlaps == [{"parts": [0, 1], "pixels": 4, "given_to": 1, "iou": 4 / 24}]


def test_unseen_gaussians_take_the_label_of_a_near_seen_one():
    means = np.array([[0, 0, 0], [0.004, 0, 0], [0.02, 0, 0], [0.021, 0, 0], [0.5, 0, 0]], np.float32)
    labels = np.array([3, -1, -1, -1, -1], np.int32)
    seen = np.array([True, False, True, False, False])
    out, filled = an.fill_unseen(labels, seen, means, radius=0.006)
    assert out.tolist() == [3, 3, -1, -1, -1], "next to a seen Gaussian without a part, an unseen one stays without"
    assert filled.tolist() == [False, True, False, False, False]
    assert an.fill_unseen(labels, seen, means, radius=0.0)[0].tolist() == labels.tolist()


def test_label_mask_source_and_mask_calls():
    lab = np.full((10, 12), -1)
    lab[2:6, 2:6], lab[2:6, 6:10], lab[7:9, 2:10] = 4, 5, 6
    fr = an.Frame("f.png", "train", Camera(12, 10, 10.0, 10.0, 6.0, 5.0), Path("f.png"))
    src = LabelMaskSource(lambda f: lab, name="toy", window_px=1)
    image = np.zeros((10, 12, 3), np.uint8)
    one = src.mask(image, [[3.5, 3.5]], [1], frame=fr)
    assert one.dtype == bool and (one == (lab == 4)).all()
    both = src.mask(image, [[3.5, 3.5], [7.5, 3.5], [3.5, 7.5]], [1, 1, 0], frame=fr)
    assert (both == ((lab == 4) | (lab == 5))).all(), "the union under the positive clicks, without the negative one's"
    assert not src.mask(image, [[3.5, 3.5], [4.5, 4.5]], [1, 0], frame=fr).any(), "a negative click on the same label wins"
    assert (src.mask(image, [[3.5, 6.5]], [1], frame=fr) == (lab == 4) | (lab == 6)).any(), "a click beside a label takes the nearest"
    assert not src.mask(image, [[11.5, 0.5]], [1], frame=fr).any()
    with pytest.raises(ValueError, match="needs to know the frame"):
        src.mask(image, [[3.5, 3.5]], [1])
    # call_mask hands the frame to sources that take it, and checks what comes back
    assert (an.call_mask(src, image, np.array([[3.5, 3.5]]), np.array([1]), fr) == (lab == 4)).all()
    plain = type("Plain", (), {"mask": lambda self, image, points, labels: np.ones(image.shape[:2], np.uint8)})()
    assert an.call_mask(plain, image, np.array([[3.5, 3.5]]), np.array([1]), fr).dtype == bool
    with pytest.raises(ValueError, match="mask of shape"):
        an.call_mask(lambda image, points, labels: np.ones((3, 3), bool), image, np.array([[1.5, 1.5]]), np.array([1]), fr)


def test_parts_table_order():
    task = {"parts": [{"name": "tank", "concept": "tank", "label": "water tank"}, {"name": "knob_a", "concept": "knob", "label": "A"},
                      {"name": "knob_b", "concept": "knob", "label": "B"}]}
    clicks = {"parts": [{"name": "spout_left"}, {"name": "knob_b"}, {"name": "tank"}, {"name": "lamp", "concept": "light"}]}
    t = an.parts_table(task, clicks)
    assert [(p["id"], p["name"], p["concept"], p["label"]) for p in t] == [
        (0, "tank", "tank", "water tank"), (1, "knob_b", "knob", "B"), (2, "spout_left", "left", "spout left"),
        (3, "lamp", "light", "lamp"), (4, "body", "body", "body")]
    assert [p["name"] for p in an.parts_table(task, clicks, rest=None)] == ["tank", "knob_b", "spout_left", "lamp"]
    # a clicked part with the rest part's name is the rest part
    assert [p["name"] for p in an.parts_table(task, {"parts": [{"name": "body", "concept": "body"}, {"name": "tank"}]})] == ["tank", "body"]


def test_part_labels_against_the_truth(annotated):
    inst, truth, task, rep = (annotated[k] for k in ("instance", "truth", "task", "report"))
    table = rep["stages"]["parts"]["table"]
    names = [p["name"] for p in table]
    assert names == [p["name"] for p in task["parts"] if p["name"] in CLICKED] + [EXTRA, "body"]
    assert [p["id"] for p in table] == list(range(len(table))) and NEVER not in names, "a part nobody clicked is not invented"
    assert table[-1] == {"id": len(table) - 1, "name": "body", "concept": "body", "label": "body"}
    assert table[names.index(EXTRA)] == {"id": 13, "name": EXTRA, "concept": "foot", "label": "foot front left"}
    assert table[names.index("button_1")]["concept"] == "button" and table[names.index("button_1")]["label"] == "button 1"

    gt = np.load(inst / GT_PART_FILE)
    true = truth["g"].extra["gt_part"]
    tid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
    assert gt.dtype == np.int32 and gt.shape == true.shape and gt.min() == 0, "the rest part takes what no clicked part claims"
    want = np.full(len(tid), -9)
    for p in table[:-1]:
        want[tid[p["name"]]] = p["id"]
    of_clicked = want[true] >= 0
    known = np.load(inst / "annotation" / an.SEEN_FILE)
    labelled = gt < len(table) - 1
    recall = float((gt[of_clicked] == want[true[of_clicked]]).mean())
    recall_seen = float((gt[of_clicked & known] == want[true[of_clicked & known]]).mean())
    precision = float((want[true[labelled]] == gt[labelled]).mean())
    print(f"\npart labels of the Gaussians against the truth: {recall:.3f} of the Gaussians of the clicked parts, "
          f"{recall_seen:.3f} of those an annotated frame saw; {precision:.3f} of the labels are right")
    # Three frames per part leave much of a part unseen (the tray sits under the grate), and what shows through
    # a part is inside its mask: these are the limits of labelling by masks, not of the voting.
    assert recall > 0.68 and recall_seen > 0.78 and precision > 0.78
    never = true == tid[NEVER]
    assert (gt[never] == len(table) - 1).mean() > 0.6, "the part nobody clicked is left to the rest part"
    stats = rep["stages"]["parts"]["parts"]
    for p in table[:-1]:
        s = stats[p["name"]]
        assert s["gaussians"] == int((gt == p["id"]).sum()) == s["voted"] + s["filled"] > 0 and len(s["frames"]) == 3
        assert all(m["positives_missed"] == 0 and m["negatives_covered"] == 0 and m["pixels"] > 0 for m in s["masks"])
    assert stats["body"]["rest"] == stats["body"]["gaussians"] == int((gt == len(table) - 1).sum())
    assert rep["stages"]["parts"]["unlabelled"] == 0 and rep["stages"]["parts"]["masks"]["name"] == "oracle"
    # Every part nobody clicked is in the rest part, which touches all others: a placement on one of them counts as
    # a semantic (neighbor) error, not a gross one. The report says how much of the machine that is, and which
    # parts of the task were left out.
    ps = rep["stages"]["parts"]
    g = truth["g"]
    surface = g.opacities() > AnnotateConfig().opacity_min
    assert ps["rest"] == "body" and ps["rest_share"] == pytest.approx(float((gt[surface] == len(table) - 1).mean()))
    assert 0.3 < ps["rest_share"] < 0.9 and ps["task_parts_not_clicked"] == [NEVER]
    assert any(f"parts of the task without clicks: {NEVER}" in w and "the rest part" in w and "click them" in w
               for w in ps["warnings"])
    note = load_json(inst / "object.json")["annotation"]
    assert note["rest_share"] == ps["rest_share"] and note["task_parts_not_clicked"] == [NEVER]
    assert f"rest part body: {ps['rest_share']:.0%} of the surface" in an.summary(rep)
    # the masks that were voted are kept, one label image per annotated frame
    lab = load_label_png(inst / "annotation" / "masks" / f"train-{Path(stats['portafilter']['frames'][0]).stem}.png")
    assert lab.shape == (150, 200) and (lab == names.index("portafilter") + 1).sum() == stats["portafilter"]["masks"][0]["pixels"]


def test_without_a_rest_part_the_housing_is_off_the_object(annotated, capture, tmp_path):
    from cwar.errors.taxonomy import ErrorClass

    inst = fresh(capture, tmp_path)
    rep = run(inst, annotated, ("spots", "parts", "object"), rest=None)
    with_body, without = np.load(annotated["instance"] / GT_PART_FILE), np.load(inst / GT_PART_FILE)
    body = len(annotated["report"]["stages"]["parts"]["table"]) - 1
    assert ((without == -1) == (with_body == body)).all() and (without[without >= 0] == with_body[without >= 0]).all()
    assert rep["stages"]["parts"]["rest"] is None and rep["stages"]["parts"]["unlabelled"] == int((with_body == body).sum())
    assert rep["stages"]["parts"]["rest_share"] is None and not any("parts of the task without clicks" in w for w in rep["warnings"])
    meta = load_json(inst / "object.json")
    assert "body" not in [p["name"] for p in meta["parts"]] and meta["annotation"]["rest"] is None
    assert load_instance_gaussians(inst).extra["gt_part"].min() == -1
    # a placement on the housing, 5 cm or more from every clicked part, for the step on button 1
    t_body, m_body, g = target_truth_of(annotated["instance"])
    t_none, m_none, _ = target_truth_of(inst)
    from scipy.spatial import cKDTree

    op = g.opacities()
    d, _ = cKDTree(g.means[with_body != body]).query(g.means)
    X = g.means[np.nonzero((with_body == body) & (op > 0.3) & (d > 0.05))[0][0]]
    tol = Tolerances()
    out = []
    for t, m in ((t_body, m_body), (t_none, m_none)):
        a = m["anchors_gt"][2]
        out.append(classify(a["part_id"], landed_part_3d(t, X, tol.lookup_m), float(np.linalg.norm(X - a["position"])),
                            tol.correct_m, t))
    assert out[0].landed_part == body and out[0].error_class in (ErrorClass.SEMANTIC, ErrorClass.GROSS)
    assert out[1].landed_part is None and out[1].error_class == ErrorClass.GEOMETRIC and out[1].geometric_kind == "off_object"


class Greedy:
    """A segmenter that takes the whole machine for one part, as SAM can do with a single click."""

    def __init__(self, truth: dict, part: str) -> None:
        self.base = oracle(truth)
        self.labels = {f"train-{Path(f['file']).stem}": f["gt"] for f in truth["train"]}
        self.pid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}[part]

    def mask(self, image, points, labels, frame=None):
        lab = self.labels[frame.key]
        x, y = np.asarray(points)[np.asarray(labels) == 1][0]
        return lab >= 0 if lab[int(y), int(x)] == self.pid else self.base.mask(image, points, labels, frame=frame)


def test_a_mask_that_takes_too_much_loses_the_overlap_and_is_reported(annotated, capture, tmp_path):
    inst = fresh(capture, tmp_path)
    rep = run(inst, annotated, ("parts",), masks=Greedy(annotated["truth"], "pressure_gauge"))
    table = rep["stages"]["parts"]["table"]
    overlaps = rep["stages"]["parts"]["overlaps"]
    assert overlaps and all(o["parts"][0] == "pressure_gauge" and o["given_to"] == o["parts"][1] != "pressure_gauge" for o in overlaps)
    assert all(o["pixels"] > 0 and o["frame"].endswith(".png") for o in overlaps)
    assert any("overlap" in w and "the smaller mask" in w for w in rep["warnings"])
    assert rep["stages"]["parts"]["masks"] == {"name": "Greedy"}
    before, after = np.load(annotated["instance"] / GT_PART_FILE), np.load(inst / GT_PART_FILE)
    gauge = next(p["id"] for p in table if p["name"] == "pressure_gauge")
    kept = {p["name"]: float((after[before == p["id"]] == p["id"]).mean()) for p in table[:-1] if p["id"] != gauge}
    print(f"\nshare of its Gaussians each part keeps beside a mask that takes the whole machine: "
          f"min {min(kept.values()):.2f}, mean {np.mean(list(kept.values())):.2f}")
    # In a frame where both have a mask the smaller one wins. A part still loses the Gaussians that its own frames
    # do not see and the greedy part's frames do, where no mask contradicts the greedy one.
    assert min(kept.values()) > 0.7 and np.mean(list(kept.values())) > 0.85
    assert (after == gauge).sum() > 5 * (before == gauge).sum(), "the greedy part takes the housing, which a person sees in the picture"


# ----------------------------------------------------------------------------- 3. the written instance (contract 1)
def test_a_mask_that_spills_over_the_machine_in_one_photo_is_named_a_spill(annotated, capture, tmp_path):
    clicks = annotated["clicks"]
    frames = sorted({c["frame"] for p in clicks["parts"] if p["name"] == "pressure_gauge" for c in p["clicks"]})
    assert len(frames) >= 2
    spilled = frames[0]

    class SpillIn(Greedy):
        def mask(self, image, points, labels, frame=None):
            if frame.name == spilled:
                return super().mask(image, points, labels, frame=frame)
            return self.base.mask(image, points, labels, frame=frame)

    inst = fresh(capture, tmp_path)
    rep = run(inst, annotated, ("parts",), masks=SpillIn(annotated["truth"], "pressure_gauge"))
    told = [w for w in rep["warnings"] if "SAM took more than the part" in w]
    assert len(told) == 1 and told[0].startswith(f"part pressure_gauge in {spilled}: the mask is ")
    assert "times its size in the other photos" in told[0] and "covers most of" in told[0] and "Shift+click" in told[0]
    recs = rep["stages"]["parts"]["parts"]["pressure_gauge"]["masks"]
    assert [r["frame"] for r in recs if r.get("spill")] == [spilled] and all(r["size_ratio"] > 0 for r in recs)
    assert f"MASK SPILLED: pressure_gauge in {spilled}" in an.summary(rep)
    # the masks of the fixture's oracle run are the true parts: nothing is named a spill there
    assert not any("SAM took more than the part" in w for w in annotated["report"]["warnings"])
    assert "MASK SPILLED" not in an.summary(annotated["report"])
    # a part without "not the part" clicks is named in the summary
    bare = [p["name"] for p in clicks["parts"] if p["name"] != "body" and not any(c["label"] == 0 for c in p["clicks"])]
    text = an.summary(rep)
    assert rep["stages"]["parts"]["parts"]["pressure_gauge"]["negative_clicks"] == sum(
        c["label"] == 0 for p in clicks["parts"] if p["name"] == "pressure_gauge" for c in p["clicks"])
    if bare:
        assert f"parts without \"not the part\" clicks: {', '.join(bare)}" in text
    else:
        assert "parts without" not in text


def spill_warnings(sizes: list[int], spilled: list[int], left_out: tuple = (), shown: tuple = (), part: str = "portafilter",
                   inner: tuple = ("drip_tray", "steam_knob"), elsewhere: int = 0) -> tuple[list[str], list[dict]]:
    """check_spills on one part's masks: the frames in ``spilled`` cover most of the ``inner`` parts' masks, which are
    clicked there, in the frames in ``shown`` (outside the part's mask) and in ``elsewhere`` more frames where the part
    is not clicked."""
    from types import SimpleNamespace

    n = len(sizes) + elsewhere
    frames = {f"f{i}.png": SimpleNamespace(name=f"f{i}.png", split="train", key=f"train-f{i}") for i in range(n)}
    recs = [{"frame": f"f{i}.png", "split": "train", "pixels": p} | ({"left_out": "the same mask as tray"} if i in left_out else {})
            for i, p in enumerate(sizes)]
    covers = {(f"train-f{i}", part): {o: 0.9 for o in inner} for i in spilled}
    per_part = {part: recs} | {o: [{"frame": f"f{i}.png", "split": "train", "pixels": 400}
                                   for i in sorted({*spilled, *shown, *range(len(sizes), n)})] for o in inner}
    told: list[str] = []
    run = SimpleNamespace(cfg=AnnotateConfig(), clicks={"parts": []}, warn=told.append,
                          frames=SimpleNamespace(find=lambda name, split=None: frames[name]))
    an._Run.check_spills(run, per_part, covers)
    return told, recs


def test_a_spill_repeated_in_half_of_the_photos_or_more_is_still_named():
    """A spill that wins the vote is one repeated in half of the part's frames or more: the median of its other
    masks is then itself a spill, so the size is measured against the masks that cover no other part."""
    close = [5950, 2500, 3000, 4000]
    for big in ([50636, 60899, 82515], [50636, 60899, 82515, 70000, 55000], [50000, 60000]):
        sizes = big + close[:1 if len(big) == 2 else 4]
        # the drip tray and the steam knob are clicked in the close photos too, outside the portafilter's mask
        told, recs = spill_warnings(sizes, list(range(len(big))), shown=tuple(range(len(big), len(sizes))))
        assert [r["frame"] for r in recs if r.get("spill")] == [f"f{i}.png" for i in range(len(big))], (sizes, told)
        assert len(told) == len(big) and all("SAM took more than the part" in w for w in told)
        assert all("covers most of drip_tray, steam_knob" in w for w in told)
    # clicked only where the portafilter covers them, they could be inside it: below 3 x spill_ratio that is said
    told, recs = spill_warnings([50000, 60000, 5950], [0, 1])
    assert not any(r.get("spill") for r in recs) and len(told) == 1, told
    assert told[0].startswith("part portafilter in f0.png, f1.png: the mask covers most of drip_tray, steam_knob and is 8 "
                              "to 10 times its size in the photos where it covers no other part")
    # every mask covers most of another part: no photo shows the part's size, and the warning says what it can be
    told, recs = spill_warnings([50000, 60000], [0, 1])
    assert not any(r.get("spill") for r in recs) and len(told) == 1, told
    assert told[0].startswith("part portafilter: each of its 2 mask(s) covers most of another clicked part's mask "
                              "(drip_tray, steam_knob in f0.png; drip_tray, steam_knob in f1.png)")
    assert "unless the portafilter holds those parts on the machine, SAM took more than the part in every photo" in told[0]
    # what stays silent: masks of one size, a part round another in some photos, a close-up, a same-mask frame
    assert spill_warnings([3000, 3200, 2800, 3100], [])[0] == []
    assert spill_warnings([9000, 9500, 8800], [0, 1])[0] == []
    assert spill_warnings([3000, 3200, 2800, 21000], [])[0] == []
    assert spill_warnings([3000, 3000], [1], left_out=(1,))[0] == []


def test_a_part_round_another_clicked_part_is_not_named_a_spill():
    """A panel round its button covers the button in every close-up, and its masks that cover nothing are the distant
    shots without the button: up to 3 x spill_ratio that is a spill only if a photo shows the button outside the panel."""
    for sizes, held in (([5000, 6000, 1200], [0, 1]), ([5000, 6000, 5500, 1200], [0, 1, 2]),
                        ([5000, 6000, 1200, 1300], [1])):
        told, recs = spill_warnings(sizes, [i for i, p in enumerate(sizes) if p >= 5000], part="panel", inner=("button",))
        assert not any(r.get("spill") for r in recs), (sizes, told)
        assert len(told) == 1 and told[0].startswith(f"part panel in {', '.join(f'f{i}.png' for i in held)}: the mask "
                                                     "covers most of button and is "), (sizes, told)
        assert ("no other photo with the panel clicked shows button clicked mostly outside the panel's mask: unless the "
                "panel holds button on the machine") in told[0]
    # a photo with the button clicked outside the panel's mask says the panel does not hold it: the close-ups spill
    told, recs = spill_warnings([5000, 6000, 1200], [0, 1], shown=(2,), part="panel", inner=("button",))
    assert [r["frame"] for r in recs if r.get("spill")] == ["f0.png", "f1.png"], told
    assert len(told) == 2 and all("covers most of button: SAM took more than the part" in w for w in told)
    # the button clicked only in a photo without the panel says nothing about the panel's mask there: still held
    told, recs = spill_warnings([5000, 6000, 1200], [0, 1], part="panel", inner=("button",), elsewhere=1)
    assert not any(r.get("spill") for r in recs) and len(told) == 1, told
    assert told[0].startswith("part panel in f0.png, f1.png: the mask covers most of button and is "), told
    # far above the part's size, a mask is a spill whatever it covers
    told, recs = spill_warnings([50000, 6000, 1200], [0, 1], part="panel", inner=("button",))
    assert [r["frame"] for r in recs if r.get("spill")] == ["f0.png"] and len(told) == 2, told


def test_the_written_instance_is_what_the_readers_expect(annotated, capture, tmp_path):
    from cwar.study.injection import TargetMap

    inst, task, clicks = (annotated[k] for k in ("instance", "task", "clicks"))
    meta = load_json(inst / "object.json")
    assert "params" not in meta and "front" not in meta, "instance_frame takes these for a procedural instance"
    assert (meta["category"], meta["instance"], meta["model"], meta["up"]) == ("espresso", "m1", "Faker 9000", [0, 1, 0])
    assert [p["id"] for p in meta["parts"]] == list(range(len(meta["parts"])))
    assert all(set(p) == {"id", "name", "concept", "label"} and p["name"] and p["concept"] and p["label"] for p in meta["parts"])
    assert meta["task"] == {"id": task["id"], "title": task["title"], "steps": task["steps"]}
    ids = {p["name"]: p["id"] for p in meta["parts"]}
    assert len(meta["anchors_gt"]) == len(task["steps"])
    for k, (a, st) in enumerate(zip(meta["anchors_gt"], task["steps"])):
        assert a["step"] == k and a["part"] == st["part"] and a["part_id"] == ids[st["part"]] and len(a["position"]) == 3
        assert a["part_distance_m"] < 0.01, "every spot lies on its part or within millimetres of it"
    note = meta["annotation"]
    assert note["masks"] == {"name": "oracle", "impl": "label-image", "window_px": 4} and note["rest"] == "body"
    assert note["digests"] == {"splat": an.file_digest(inst / "splat.ply"), "clicks": an.digest(clicks), "task": an.digest(task),
                               "gt_part": an.file_digest(inst / GT_PART_FILE)}
    assert note["config"]["min_share"] == 0.5 and note["config"]["tolerances"]["lookup_m"] == 0.02
    assert note["config"]["lift"]["min_visibility"] == 0.2
    assert note["spots"]["status"] == {str(k): "checked_ok" for k in range(10)} and note["spots"]["counts"]["checked_ok"] == 10
    assert set(note["parts"]) == set(ids) and all("masks" not in s and s["gaussians"] > 0 for s in note["parts"].values())
    assert note["rule"] == task["rule"] and note["notes"] == clicks["notes"] and note["tool"] == "cwar.capture.annotate"
    assert meta["n_gaussians"] == annotated["truth"]["g"].n

    # splat.ply stays the trainer's file byte for byte; the labels are beside it and reach readers through the helper
    assert (inst / "splat.ply").read_bytes() == (capture["instance"] / "splat.ply").read_bytes()
    assert "gt_part" not in load_gaussians_ply(inst / "splat.ply").extra
    g, gt = load_instance_gaussians(inst), np.load(inst / GT_PART_FILE)
    assert gt.dtype == np.int32 and gt.shape == (g.n,) and g.extra["gt_part"].dtype == np.int32
    assert (g.extra["gt_part"] == gt).all() and set(np.unique(gt)) == set(ids.values())

    # the frame is what prep.json says, and without prep.json the instance is not taken for a procedural one
    assert instance_frame(inst) == {"canonical": False, "source": "prep"}
    assert instance_frame(tmp_path, meta) == {"canonical": False, "source": "unknown"}

    # the target export carries the spots, the task and the model, and the runtime's target map reads them
    web = export_web(inst, tmp_path / "target", use_gt_parts=True)
    assert (web["task"], web["model"], web["role"], web["category"], web["instance"]) == ("espresso-shot", "Faker 9000", "target",
                                                                                         "espresso", "m1")
    assert web["frame"] == {"canonical": False, "source": "prep"} and [p["name"] for p in web["parts"]] == list(ids)
    assert web["spots"] == [{"step": a["step"], "part": a["part"], "part_id": a["part_id"], "position": a["position"]}
                            for a in meta["anchors_gt"]]
    tm = TargetMap.load(tmp_path / "target" / "partmap.json")
    assert tm.task == "espresso-shot" and sorted(tm.spots) == list(range(10)) and tm.names == list(ids)
    pkg = load_json(guidance_file(inst))
    for anchor in pkg["anchors"]:
        pid, pos, source = tm.anchor_truth(anchor, pkg["task"])
        a = meta["anchors_gt"][anchor["content"]["step"] - 1]
        assert source == "spot" and pid == a["part_id"] and np.allclose(pos, a["position"])
    # the reference export is tied to the part map the guidance was authored on
    ref = export_web(inst, tmp_path / "reference")
    assert ref["partmap_stamp"] == pkg["partmap"] and ref["task"] == "espresso-shot" and ref["role"] == "reference"


def test_the_evaluation_scores_against_the_annotation(annotated):
    from cwar.evaluation.run import CategoryEval, EvalConfig, target_truth
    from cwar.perception.features import build_extractor

    inst, task = annotated["instance"], annotated["task"]
    meta = load_json(inst / "object.json")
    truth, _, _ = target_truth(inst)
    assert truth.names == [p["name"] for p in meta["parts"]] and all(len(P) for P in truth.points)
    cfg = EvalConfig(methods=("full", "manual", "canonical"), masks="gt", features="handcrafted", device="cpu",
                     calibrate=False, n_boot=0)
    ce = CategoryEval(None, "espresso", cfg, build_extractor("handcrafted", "cpu"), ref_dir=inst, target_dirs=[inst])
    assert ce.guidance["id"] == "espresso-shot-m1" and not ce.ref_canonical
    tg = ce.target(inst)
    assert tg.hidden == {} and tg.name == "m1"
    recs = ce.run()
    frames = [f["name"] for f in split_frames(inst, "live")]
    # prep.json does not say the frame is canonical (ref_canonical above); whether a machine against its own frames
    # still gets the canonical baseline is the evaluation's rule, not the annotation's
    assert {"full", "manual"} <= {r["method"] for r in recs} <= {"full", "manual", "canonical"}
    for method in ("full", "manual"):
        mine = [r for r in recs if r["method"] == method]
        assert sorted((r["frame"], r["step"]) for r in mine) == sorted((f, k) for f in frames for k in range(1, 11))
        assert all(r["target_part"] == task["steps"][r["step"] - 1]["part"] and r["target"] == "m1" for r in mine)
    full = [r for r in recs if r["method"] == "full" and r["gt_visible"]]
    correct = float(np.mean([r["error_class"] == "correct" for r in full]))
    hit = float(np.mean([bool(r["part_hit"]) for r in full]))
    print(f"\nthe machine against itself on its held-out frames, full matcher, {len(full)} visible spots: "
          f"{correct:.2f} correct, {hit:.2f} on the right part")
    assert len(full) >= 35 and correct > 0.6 and hit > 0.6


# ----------------------------------------------------------------------------- 4. live/
def test_live_frames_are_the_heldout_views_with_rendered_depth_and_labels(annotated):
    inst, truth = annotated["instance"], annotated["truth"]
    frames = split_frames(inst, "live")
    assert [f["name"] for f in frames] == [Path(r["file"]).stem for r in truth["heldout"]] and len(frames) == 5
    assert [c.name for c in load_cameras(inst / "live" / "cameras.json")] == [c.name for c in load_cameras(inst / "heldout" / "cameras.json")]
    table = load_json(inst / "object.json")["parts"]
    tid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
    ious: dict[str, list] = {}
    for fr, row in zip(frames, truth["heldout"]):
        assert fr["rgb"].name == f"{fr['name']}.png" and fr["gt"] is not None and fr["depth"] is not None
        assert fr["rgb"].read_bytes() == (inst / "heldout" / "rgb" / row["file"]).read_bytes(), "the photo, not a render"
        raw = np.asarray(Image.open(fr["depth"]))
        assert raw.dtype == np.uint16 and np.asarray(Image.open(fr["gt"])).dtype == np.uint16
        depth, lab = load_depth_png(fr["depth"]), load_label_png(fr["gt"])
        assert (np.isfinite(depth) == np.isfinite(row["depth"])).all(), "no surface where the splat's opacity is 0.5 or less"
        assert np.abs(depth - row["depth"])[np.isfinite(depth)].max() <= 0.001, "millimetres along the optical axis"
        assert lab.min() >= 0 and lab.max() <= len(table) and (lab > 0).sum() > 0.9 * np.isfinite(depth).sum()
        for p in table[:-1]:
            mine, true = lab == p["id"] + 1, row["gt"] == tid[p["name"]]
            if true.sum() >= 12:
                ious.setdefault(p["name"], []).append(float((mine & true).sum() / (mine | true).sum()))
    per = {n: float(np.mean(v)) for n, v in ious.items()}
    print(f"\nlive/gt against the true labels, IoU per clicked part over the frames that show it: mean "
          f"{np.mean(list(per.values())):.3f}, lowest {min(per.values()):.3f} ({min(per, key=per.get)})")
    assert len(per) == len(table) - 1 and np.mean(list(per.values())) > 0.93 and min(per.values()) > 0.8
    rep = annotated["report"]["stages"]["live"]
    assert rep["frames"] == 5 and rep["from"] == "heldout" and rep["hidden"] == {} and not (inst / "live" / "hidden.json").exists()


def test_hidden_parts_are_zeroed_in_the_listed_frames_only(annotated, tmp_path):
    inst = copy_of(annotated, tmp_path)
    table = load_json(inst / "object.json")["parts"]
    ids = {p["name"]: p["id"] for p in table}
    before = {f["name"]: (load_label_png(f["gt"]), load_depth_png(f["depth"]), f["gt"].read_bytes(), f["depth"].read_bytes())
              for f in split_frames(inst, "live")}
    # a held-out frame that shows both parts
    stem = max(before, key=lambda s: min(int((before[s][0] == ids[n] + 1).sum()) for n in ("portafilter", "drip_tray")))
    clicks = copy.deepcopy(annotated["clicks"])
    clicks["hidden"] = [{"frame": f"{stem}.png", "parts": ["portafilter", "drip_tray"]}]
    rep = run(inst, annotated, ("live",), clicks)
    assert rep["ran"] == ["live"] and rep["stale"] == {}, "the hidden list is read by stage live alone"
    assert load_json(inst / "live" / "hidden.json") == {stem: ["portafilter", "drip_tray"]}
    gone = np.isin(before[stem][0], [ids["portafilter"] + 1, ids["drip_tray"] + 1])
    assert gone.sum() > 50 and rep["stages"]["live"]["hidden_pixels"] == {stem: int(gone.sum())}
    for f in split_frames(inst, "live"):
        lab, depth = load_label_png(f["gt"]), load_depth_png(f["depth"])
        if f["name"] != stem:
            assert f["gt"].read_bytes() == before[f["name"]][2] and f["depth"].read_bytes() == before[f["name"]][3]
            continue
        assert (lab[gone] == 0).all() and np.isnan(depth[gone]).all(), "label 0 and no depth where the part was"
        assert (lab[~gone] == before[stem][0][~gone]).all()
        assert np.array_equal(depth[~gone], before[stem][1][~gone], equal_nan=True)
    # what the evaluation reads: the parts of that frame are not visible there, whatever the splat shows
    from cwar.evaluation.run import CategoryEval, EvalConfig
    from cwar.perception.features import build_extractor

    ce = CategoryEval(None, "espresso", EvalConfig(methods=("manual",), masks="gt", features="handcrafted", device="cpu",
                                                   calibrate=False, n_boot=0),
                      build_extractor("handcrafted", "cpu"), ref_dir=inst, target_dirs=[inst])
    assert ce.target(inst).hidden == {stem: {"portafilter", "drip_tray"}}
    recs = ce.run()
    flagged = {(r["frame"], r["target_part"]) for r in recs if r["gt_hidden"]}
    assert flagged == {(stem, "portafilter"), (stem, "drip_tray")}
    assert not any(r["gt_visible"] for r in recs if r["gt_hidden"])
    # taking the list away again restores the frame
    run(inst, annotated, ("live",))
    assert not (inst / "live" / "hidden.json").exists()
    assert all(f["gt"].read_bytes() == before[f["name"]][2] for f in split_frames(inst, "live"))


def test_live_is_never_built_from_the_training_views(annotated, capture, tmp_path):
    inst = fresh(capture, tmp_path)
    shutil.rmtree(inst / "heldout")
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, an.STAGES)
    msg = e.value.problems[0]
    assert "has no heldout/ views" in msg and "never built from train/" in msg and "--holdout-every" in msg
    assert "prep_instance.py" in msg and "--stages spots,parts,object,names,guidance" in msg
    assert not (inst / "annotation").exists() and not (inst / "live").exists(), "refused before anything was written"
    with pytest.raises(AnnotationError, match="has no heldout/ views"):
        an.build_live(inst, None, np.zeros(0, np.int32), [])
    # the other stages do not need held-out views
    rep = run(inst, annotated, ("spots", "parts", "object", "names", "guidance"))
    assert rep["ran"] == ["spots", "parts", "object", "names", "guidance"] and not (inst / "live").exists()
    assert guidance_file(inst).exists()


# ----------------------------------------------------------------------------- 5. names and guidance
def test_lifted_pieces_are_named_after_the_physical_parts(annotated, capture):
    inst, truth, rep = annotated["instance"], annotated["truth"], annotated["report"]["stages"]["names"]
    pm, raw = PartMap.load(inst / "lifted"), PartMap.load(capture["instance"] / "lifted")
    assert all(p.name == "" for p in raw.parts) and (pm.gaussian_part == raw.gaussian_part).all(), "naming moves no Gaussian"
    by = {p["name"]: p for p in load_json(inst / "object.json")["parts"]}
    true, true_names = truth["g"].extra["gt_part"], [p["name"] for p in truth["meta"]["parts"]]
    named = [p for p in pm.parts if p.name]
    for p in named:
        members = true[pm.gaussian_part == p.id]
        assert true_names[np.bincount(members).argmax()] == p.name, "the piece is most of that part in truth as well"
        assert (p.concept, p.label) == (by[p.name]["concept"], by[p.name]["label"])
        assert p.gt["name"] == p.name and p.gt["id"] == by[p.name]["id"] and p.gt["share"] >= 0.6
    assert {p.name for p in named} == set(CLICKED) | {EXTRA}, "every clicked part has a piece; the rest part names nothing"
    assert all(p.gt is None or p.gt["name"] == "body" for p in pm.parts if not p.name)
    assert rep["unmatched"] == [] and rep["named"] == len(named) and rep["lifted_parts"] == pm.n_parts and "body" not in rep["parts"]
    for name, r in rep["parts"].items():
        assert r["pieces"] == [p.id for p in named if p.name == name] and r["gaussians"] > 0 and 0.6 < r["covered"] <= 1.0
    print(f"\n{rep['named']} of {rep['lifted_parts']} lifted pieces named; share of a physical part's known Gaussians inside its "
          f"named pieces: lowest {min(r['covered'] for r in rep['parts'].values()):.2f}")


def toy_partmap(assignment, n_parts: int) -> PartMap:
    from cwar.lifting.parts import Part

    return PartMap([Part(i, name="old", concept="old", label="old") for i in range(n_parts)], np.asarray(assignment, np.int32),
                   np.zeros((n_parts, n_parts), np.float32), np.zeros((n_parts, n_parts), np.int32),
                   np.zeros((n_parts, 4), np.float32))


def test_naming_rules():
    table = [{"id": 0, "name": "knob", "concept": "knob", "label": "steam knob"},
             {"id": 1, "name": "tray", "concept": "tray", "label": "drip tray"},
             {"id": 2, "name": "lamp", "concept": "light", "label": "lamp"}, {"id": 3, "name": "body", "concept": "body", "label": "body"}]
    # pieces: 0 and 1 on the knob, 2 is 55% tray, 3 the housing, 4 is 60% tray; four Gaussians in no piece
    z = [0] * 10 + [1] * 6 + [2] * 20 + [3] * 10 + [4] * 10 + [-1] * 4
    gt = [0] * 10 + [0] * 5 + [3] + [1] * 11 + [3] * 9 + [3] * 10 + [1] * 6 + [3] * 4 + [0, 0, -1, -1]
    pm = toy_partmap(z, 5)
    rep = an.name_lifted_parts(pm, np.array(gt), table)
    assert [(p.name, p.concept, p.label) for p in pm.parts] == [
        ("knob", "knob", "steam knob"), ("knob", "knob", "steam knob"), ("", "", ""), ("", "", ""), ("tray", "tray", "drip tray")]
    assert rep["parts"]["knob"] == {"pieces": [0, 1], "gaussians": 17, "covered": 15 / 17}, "every piece, not only the largest"
    assert rep["parts"]["tray"] == {"pieces": [4], "gaussians": 17, "covered": 6 / 17}, "a piece with 55% of a part is not named"
    assert rep["parts"]["lamp"] == {"pieces": [], "gaussians": 0, "covered": 0.0} and rep["unmatched"] == ["lamp"]
    assert "body" not in rep["parts"] and rep["named"] == 3 and rep["lifted_parts"] == 5
    assert pm.parts[2].gt == {"id": 1, "name": "tray", "concept": "tray", "share": 0.55} and pm.parts[3].gt["name"] == "body"
    # options
    assert an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, largest_only=True)["parts"]["knob"]["pieces"] == [0]
    assert an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, min_share=0.5)["parts"]["tray"]["pieces"] == [2, 4]
    with_rest = toy_partmap(z, 5)
    assert an.name_lifted_parts(with_rest, np.array(gt), table, name_rest=True)["parts"]["body"]["pieces"] == [3]
    assert with_rest.parts[3].name == "body"
    no_rest = an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, rest=None)
    assert no_rest["parts"]["body"]["pieces"] == [3], "without a rest part, a part called body is a part like any other"
    # Gaussians no annotated frame saw carry the rest part's label by default, which says nothing about a piece
    known = np.ones(len(z), bool)
    known[27:36] = False  # the nine housing Gaussians of piece 2 were never seen
    seen = an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, known=known)
    assert seen["parts"]["tray"]["pieces"] == [2, 4] and seen["parts"]["tray"]["covered"] == 1.0
    few = an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, known=known, min_known=12)
    assert few["parts"]["tray"]["pieces"] == [], "a piece of which fewer than min_known Gaussians were seen is not named"
    with pytest.raises(AnnotationError, match="the part map has 60 Gaussians and the labels 59"):
        an.name_lifted_parts(toy_partmap(z, 5), np.array(gt[:-1]), table)
    # a part without a piece says which piece holds most of it, and what else is in that piece
    strict = an.name_lifted_parts(toy_partmap(z, 5), np.array(gt), table, min_share=0.7)
    assert strict["unmatched"] == ["tray", "lamp"] and "closest" not in strict["parts"]["lamp"]
    assert strict["parts"]["tray"]["closest"] == {"piece": 2, "holds": 11 / 17, "share": 0.55, "known": 20,
                                                  "makeup": [["tray", 0.55], ["body", 0.45]]}
    assert few["parts"]["tray"]["closest"]["known"] == 11 and few["parts"]["tray"]["closest"]["share"] == 1.0


def test_a_part_that_is_not_the_largest_share_of_its_piece_is_explained_at_any_share():
    """A piece is named after the part holding most of it. With a --name-min-share below one half, a part can hold
    more than that share of its piece and still go unnamed, because a neighbour holds more: the names stage must
    say so, as it does at the default share (on the real Hamilton, power_button is 47% of a piece, body 53%)."""
    table = [{"id": 0, "name": "knob", "concept": "knob", "label": "steam knob"},
             {"id": 1, "name": "tray", "concept": "tray", "label": "drip tray"}, {"id": 2, "name": "body", "concept": "body", "label": "body"}]
    z = [0] * 15 + [1] * 10  # piece 0: 8 Gaussians of the neighbour and 7 of the knob; piece 1: the tray
    for other, named in (("body", False), ("tray", True)):
        gt = [{"body": 2, "tray": 1}[other]] * 8 + [0] * 7 + [1] * 10
        rep = an.name_lifted_parts(toy_partmap(z, 2), np.array(gt), table, min_share=0.45)
        assert rep["unmatched"] == ["knob"] and (rep["parts"]["tray"]["pieces"] == ([0, 1] if named else [1]))
        c = rep["parts"]["knob"]["closest"]
        assert c["piece"] == 0 and abs(c["share"] - 7 / 15) < 1e-9 and c["makeup"][0][0] == other
        why = an.unnamed_part_warning("knob", c, 0.45, 1)
        assert why == (f"knob: lifted piece 0 holds 100% of it but is 47% knob (53% {other}, 47% knob), and a piece is "
                       "named after its largest share: the lifting put it in one piece with its neighbour. Clicks cannot "
                       "change this unless the part's labels are too small; a finer lifting can (no --name-min-share "
                       f"can: {other} is the larger share of the piece)")
        # at the default share the explanation is the one the names stage gave before
        assert an.unnamed_part_warning("knob", c, 0.6, 1).startswith(
            f"knob: lifted piece 0 holds 100% of it but is only 47% knob (53% {other}, 47% knob; needed 60%): ")
    # the part that is the largest share: a lower share helps; too few seen: more photos; no piece at all
    largest = {"piece": 2, "holds": 0.65, "share": 0.55, "known": 20, "makeup": [["tray", 0.55], ["body", 0.45]]}
    assert an.unnamed_part_warning("tray", largest, 0.6, 1).endswith("a finer lifting can, or a lower --name-min-share")
    assert an.unnamed_part_warning("tray", largest, 0.5, 30) == (
        "tray: lifted piece 2 is 55% tray, but only 20 of its Gaussians were seen by an annotated frame (needed 30): "
        "click the part in more photos")
    assert an.unnamed_part_warning("tray", largest, 0.5, 1) is None
    assert an.unnamed_part_warning("lamp", None, 0.6, 1) == "lamp: no lifted piece holds any of its Gaussians"


def test_the_guidance_package_is_authored_from_the_spots(annotated):
    inst, task = annotated["instance"], annotated["task"]
    assert guidance_file(inst) == inst / "guidance.json"
    pkg, meta, pm = load_json(guidance_file(inst)), load_json(inst / "object.json"), PartMap.load(inst / "lifted")
    assert pkg["task"] == task["id"] == "espresso-shot" and pkg["id"] == "espresso-shot-m1" and an.SAFE_ID.match(pkg["id"])
    assert pkg["partmap"] == partmap_stamp(pm) and pkg["reference_instance"] == "espresso/m1" and pkg["title"] == task["title"]
    assert [a["content"]["step"] for a in pkg["anchors"]] == list(range(1, 11)), "anchors count steps from 1"
    moved = []
    for a in pkg["anchors"]:
        spot = meta["anchors_gt"][a["content"]["step"] - 1]
        assert spot["step"] == a["content"]["step"] - 1 and a["gt_part_name"] == spot["part"]
        assert a["content"]["text"] == task["steps"][spot["step"]]["text"] and a["part_name"] == pm.parts[a["part_id"]].name
        moved.append(float(np.linalg.norm(np.asarray(a["position"]) - spot["position"])))
    print(f"\nguidance anchors against the marked spots, mm: median {1000 * np.median(moved):.1f}, max {1000 * max(moved):.1f}")
    assert max(moved) < 0.01, "an anchor is the spot snapped onto its lifted part"
    rows = annotated["report"]["stages"]["guidance"]
    assert rows["file"] == "guidance.json" and rows["id"] == pkg["id"] and rows["partmap"] == pkg["partmap"]
    assert [r["step"] for r in rows["anchors"]] == list(range(10)) and np.allclose([r["moved_m"] for r in rows["anchors"]], moved)
    # every step is authored on a lifted piece named after its own part: the piece the part matcher has to find
    assert all(r["named"] == r["part"] for r in rows["anchors"]) and rows["warnings"] == []
    assert all(a["part_name"] == a["gt_part_name"] for a in pkg["anchors"])


def test_without_spots_no_guidance_package_is_written(annotated, tmp_path):
    """The De'Longhi seed has part clicks and no spots. An empty package beside the instance would be found by
    guidance_file and taken for a usable reference package."""
    inst = copy_of(annotated, tmp_path)
    assert guidance_file(inst).exists()
    clicks = changed(annotated["clicks"], lambda c: c.update(spots=[]))
    rep = run(inst, annotated, ("spots", "object", "guidance"), clicks)
    assert rep["ran"] == ["spots", "object", "guidance"] and rep["stages"]["object"]["spots"] == 0
    assert not guidance_file(inst).exists(), "the package of the earlier spots is taken away as well"
    gu = rep["stages"]["guidance"]
    assert gu["file"] is None and gu["anchors"] == [] and gu["skipped"] == "no step has a spot" and gu["id"] == "espresso-shot-m1"
    assert any("no step has a spot: no guidance package was written" in w and "target only" in w for w in rep["warnings"])
    assert "guidance: no package (no step has a spot)" in an.summary(rep) and rep["stale"] == {}
    # as a target it is still read: labels, live frames, and no spots
    assert export_web(inst, tmp_path / "web", use_gt_parts=True)["spots"] == []
    # with the spots back, so is the package
    run(inst, annotated, ("spots", "object", "guidance"))
    assert len(load_json(guidance_file(inst))["anchors"]) == 10


def test_a_part_whose_piece_is_shared_with_a_neighbour_is_explained(annotated, tmp_path):
    """The lifting can put a small part and its neighbour in one piece: no click changes that, and the warnings say
    which piece, how much of each part is in it, and what can (a finer lifting, a lower --name-min-share)."""
    inst = copy_of(annotated, tmp_path)
    rep = run(inst, annotated, ("names", "guidance"), cfg=AnnotateConfig(name_min_share=0.995))
    names = rep["stages"]["names"]
    assert names["unmatched"], "with a share this high some part has no piece"
    assert any("closest" in names["parts"][n] for n in names["unmatched"]), "the closest piece is recorded"
    for name in names["unmatched"]:
        c = names["parts"][name].get("closest")
        if c is None:
            continue
        assert c["share"] < 0.995 and c["makeup"][0][1] >= c["makeup"][-1][1]
        tail = "a lower --name-min-share" if c["makeup"][0][0] == name else "no --name-min-share can"
        assert any(w.startswith(f"{name}: lifted piece {c['piece']} holds {c['holds']:.0%} of it but is only "
                                f"{c['share']:.0%} {name} (") and tail in w for w in rep["warnings"])
    moved = [a for a in rep["stages"]["guidance"]["anchors"] if a["named"] != a["part"]]
    assert moved, "some anchor lies on a piece that is not named after its part"
    for a in moved:
        assert a["piece_makeup"] and abs(sum(s for _, s in a["piece_makeup"]) - 1) < 0.35
        want = (f"step {a['step'] + 1} ({a['part']}): the anchor is on unnamed lifted piece {a['lifted_part']} ("
                if not a["named"] else f"step {a['step'] + 1} ({a['part']}): the anchor is on lifted piece {a['lifted_part']}, ")
        assert any(w.startswith(want) for w in rep["warnings"]), want
    assert not any("will look for the wrong piece" in w for w in rep["warnings"])


def test_names_and_guidance_on_another_part_map_folder(annotated, tmp_path):
    inst = copy_of(annotated, tmp_path)
    shutil.copytree(capture_lifted := inst / "lifted", inst / "lifted_raw")
    before = {p.name: p.read_bytes() for p in capture_lifted.iterdir()} | {"guidance": guidance_file(inst).read_bytes()}
    raw = PartMap.load(inst / "lifted_raw")
    for p in raw.parts:
        p.name = p.concept = p.label = ""
    raw.save(inst / "lifted_raw")
    rep = run(inst, annotated, ("names", "guidance"), lifted="lifted_raw")
    assert guidance_file(inst, "lifted_raw") == inst / "guidance.lifted_raw.json"
    pkg = load_json(inst / "guidance.lifted_raw.json")
    named = PartMap.load(inst / "lifted_raw")
    assert pkg["partmap"] == partmap_stamp(named) and pkg["id"] == "espresso-shot-m1"
    assert sum(bool(p.name) for p in named.parts) == rep["stages"]["names"]["named"] == 14
    assert rep["lifted"] == "lifted_raw" and rep["stale"] == {} and rep["digests"]["partmap"] == partmap_stamp(named)
    assert rep["stages"]["names"]["inputs"]["lifted"] == rep["stages"]["guidance"]["inputs"]["lifted"] == "lifted_raw"
    assert rep["stages"]["guidance"]["file"] == "guidance.lifted_raw.json"
    after = {p.name: p.read_bytes() for p in capture_lifted.iterdir()} | {"guidance": guidance_file(inst).read_bytes()}
    assert after == before, "lifted/ and its guidance.json are left alone"
    with pytest.raises(AnnotationError, match="no part map in .*lifted_x.*lift the instance first"):
        run(inst, annotated, ("names",), lifted="lifted_x")


# ----------------------------------------------------------------------------- 6. validation messages
def toy_task() -> dict:
    return {"format": "cw-task", "version": 1, "id": "toy", "title": "Toy",
            "steps": [{"text": "Press the button", "part": "brew_button"}, {"text": "Turn the knob", "part": "steam_knob"}],
            "parts": [{"name": "brew_button", "concept": "button", "label": "brew button"},
                      {"name": "steam_knob", "concept": "knob", "label": "steam knob"},
                      {"name": "power_button", "concept": "button", "label": "power button"}],
            "rule": "The spot is where the finger goes."}


def toy_clicks() -> dict:
    return {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "X1", "task": "toy", "frame_size": [20, 15],
            "spots": [{"step": 0, "part": "brew_button", "frame": "a.png", "px": [10, 12], "check": {"frame": "b.png", "px": [12, 11]}},
                      {"step": 1, "part": "steam_knob", "frame": "a.png", "px": [5, 6], "check": None}],
            "parts": [{"name": "brew_button", "clicks": [{"frame": "a.png", "px": [10, 12], "label": 1},
                                                         {"frame": "a.png", "px": [3, 12], "label": 0}]},
                      {"name": "steam_knob", "clicks": [{"frame": "b.png", "px": [5, 6], "label": 1}]},
                      {"name": "lamp", "concept": "light", "clicks": [{"frame": "b.png", "px": [1, 2], "label": 1}]}],
            "hidden": [{"frame": "h.png", "parts": ["steam_knob"]}]}


def toy_instance(root: Path, size=(20, 15)) -> Path:
    """An instance folder with photos and cameras only: what the clicks are checked against."""
    inst = root / "m1"
    for split, names in (("train", ["a.png", "b.png", "c.png"]), ("heldout", ["h.png", "i.png"])):
        (inst / split / "rgb").mkdir(parents=True)
        for n in names:
            Image.new("RGB", size, (90, 90, 90)).save(inst / split / "rgb" / n)
        save_cameras(inst / split / "cameras.json", [Camera(size[0], size[1], 30.0, 30.0, size[0] / 2, size[1] / 2, name=n)
                                                     for n in names])
    return inst


def changed(base: dict, edit) -> dict:
    out = copy.deepcopy(base)
    edit(out)
    return out


def drop(d: dict, key: str) -> None:
    del d[key]


TASK_PROBLEMS = [
    (lambda t: t.update(format="cw-clicks"), 'the task file must start with "format": "cw-task", "version": 1 (found \'cw-clicks\', 1)'),
    (lambda t: t.update(version=2), 'the task file must start with "format": "cw-task", "version": 1 (found \'cw-task\', 2)'),
    (lambda t: t.update(id="pull a shot!"), '"id" must be a name of letters, digits, "_", "." and "-" (found \'pull a shot!\')'),
    (lambda t: drop(t, "title"), '"title" is missing: give the task a title to show in the app'),
    (lambda t: t.update(parts=[]), '"parts" must list the parts of the task'),
    (lambda t: drop(t["parts"][1], "name"), 'parts[1]: needs a "name"'),
    (lambda t: t["parts"].append(dict(t["parts"][0])), 'parts[3]: the part "brew_button" is listed twice'),
    (lambda t: drop(t["parts"][0], "concept"), 'parts[0] ("brew_button"): needs a "concept"'),
    (lambda t: t["parts"][2].update(label=""), 'parts[2] ("power_button"): needs a "label"'),
    (lambda t: t.update(steps=[]), '"steps" must list the steps of the task'),
    (lambda t: drop(t["steps"][0], "text"), 'steps[0]: needs a "text"'),
    (lambda t: drop(t["steps"][1], "part"), 'steps[1] ("Turn the knob"): needs a "part"'),
    (lambda t: t["steps"][1].update(part="steam_nob"),
     'steps[1] ("Turn the knob"): its part "steam_nob" is not under "parts" (closest: steam_knob)'),
    (lambda t: drop(t, "rule"), '"rule" is missing: write down what counts as the right spot of a step'),
]

CLICKS_PROBLEMS = [  # (edit, the one message it must give); checked without the instance's photos
    (lambda c: c.update(format="clicks"), 'the clicks file must start with "format": "cw-clicks", "version": 1 (found \'clicks\', 1)'),
    (lambda c: drop(c, "instance"), '"instance" is missing: name the machine the clicks were made on'),
    (lambda c: drop(c, "model"), '"model" is missing: give the product model'),
    (lambda c: c.update(task="other"), "the clicks are for task 'other', but the task file is \"toy\""),
    (lambda c: c.update(frame_size=[20]), '"frame_size" must be [width, height] of the photos in pixels (found [20])'),
    (lambda c: c.update(frame_size=[20.0, 15.0]), '"frame_size" must be [width, height] of the photos in pixels'),
    (lambda c: c.update(spots={}), '"spots" must be a list (empty when no spot is marked yet)'),
    (lambda c: c["spots"].append("x"), "spots[2]: must be an object"),
    (lambda c: c["spots"][1].update(step=2), 'spots[1]: "step" 2 is not a step of the task (in the file steps count from 0 to 1; the click page shows them as Step 1 to 2)'),
    (lambda c: c["spots"][1].update(step="1"), 'spots[1]: "step" \'1\' is not a step of the task'),
    (lambda c: c["spots"].append(dict(c["spots"][0])),
     'spots[2] (step 1 of 2, "Press the button"): step 1 already has a spot (spots[0]): keep one of the two'),
    (lambda c: c["spots"][1].update(part="power_button"),
     'spots[1] (step 2 of 2, "Turn the knob"): the spot names part \'power_button\', but the step is on part "steam_knob"'),
    (lambda c: drop(c["spots"][0], "frame"), 'spots[0] (step 1 of 2, "Press the button"): needs a "frame"'),
    (lambda c: c["spots"][0].update(split="test"), '"split" must be "train" or "heldout" (found \'test\')'),
    (lambda c: c["spots"][0].update(px=[10.5, 12]), '"px" must be [u, v], the column and row of the clicked pixel as whole numbers'),
    (lambda c: c["spots"][0].update(px=[10]), '"px" must be [u, v]'),
    (lambda c: c["spots"][0].update(px=[20, 12]), 'spots[0] (step 1 of 2, "Press the button"): pixel [20, 12] is outside the frame of 20 x 15'),
    (lambda c: c["spots"][0].update(px=[10, -1]), "pixel [10, -1] is outside the frame of 20 x 15"),
    (lambda c: c["spots"][0].update(check="b.png"), '"check" must be null or {"frame", "px"}'),
    (lambda c: c["spots"][0]["check"].update(frame="a.png"), "the check is in the same frame as the spot; click the spot again in another view"),
    (lambda c: c["spots"][0]["check"].update(frame="a"), "the check is in the same frame as the spot"),
    (lambda c: c["spots"][0]["check"].update(px=[12, 15]),
     'spots[0] (step 1 of 2, "Press the button"), check: pixel [12, 15] is outside the frame of 20 x 15'),
    (lambda c: c.update(parts=None), '"parts" must be a list of {"name", "clicks"}'),
    (lambda c: drop(c["parts"][2], "name"), 'parts[2]: needs a "name"'),
    (lambda c: c["parts"].append(dict(c["parts"][2])), 'parts[3] ("lamp"): the part is listed twice: put all its clicks in one entry'),
    (lambda c: drop(c["parts"][2], "concept"),
     'parts[2] ("lamp"): not a part of the task: correct the name, or give the entry a "concept" to add it as an extra part'),
    (lambda c: c["parts"][2].update(name="power_buton", concept=""),
     'parts[2] ("power_buton"): not a part of the task (closest: power_button, brew_button): correct the name'),
    (lambda c: c["parts"][2].update(clicks=[]), 'parts[2] ("lamp"): has no clicks; click on the part at least once (label 1)'),
    (lambda c: c["parts"][2]["clicks"].append([1, 2]), 'parts[2] ("lamp"), clicks[1]: must be an object'),
    (lambda c: c["parts"][2]["clicks"][0].update(label=2),
     'parts[2] ("lamp"), clicks[0]: "label" must be 1 (on the part) or 0 (not on the part), found 2'),
    (lambda c: c["parts"][0]["clicks"].append({"frame": "a.png", "px": [10, 12], "label": 0}),
     'parts[0] ("brew_button"), clicks[2]: pixel [10, 12] of "a.png" is clicked both on and off the part'),
    (lambda c: c["parts"][1]["clicks"][0].update(label=0), 'parts[1] ("steam_knob"): has no positive click'),
    (lambda c: (c["parts"].pop(1), c.update(hidden=[])),
     'part "steam_knob" has a spot but no clicks under "parts": click on the part'),
    (lambda c: c.update(hidden={}), '"hidden" must be a list of {"frame", "parts"}'),
    (lambda c: c["hidden"].append("h.png"), "hidden[1]: must be an object"),
    (lambda c: c["hidden"].append(dict(c["hidden"][0])), 'hidden[1]: frame "h.png" is listed twice: put its hidden parts in one entry'),
    (lambda c: c["hidden"].append({"frame": "h", "parts": ["brew_button"]}),  # the same photo, named by its stem
     'hidden[1]: frame "h" is listed twice: put its hidden parts in one entry'),
    (lambda c: c["hidden"].append({"frame": "h", "split": "heldout", "parts": ["brew_button"]}),
     'hidden[1]: frame "h" is listed twice: put its hidden parts in one entry'),
    (lambda c: c["hidden"][0].update(parts=[]), 'hidden[0]: "parts" must list the parts removed or covered in that frame'),
    (lambda c: c["hidden"][0].update(parts=["steam_nob"]),
     "hidden[0]: part 'steam_nob' has no clicks under \"parts\" (closest: steam_knob): only a labelled part can be hidden"),
]

FRAME_PROBLEMS = [  # these need the instance's photos
    (lambda c: c["spots"][0].update(frame="z.png"),
     'spots[0] (step 1 of 2, "Press the button"): frame "z.png" is not in train/rgb or heldout/rgb of the instance'),
    (lambda c: c["parts"][1]["clicks"][0].update(frame="bb.png"),
     'parts[1] ("steam_knob"), clicks[0]: frame "bb.png" is not in train/rgb or heldout/rgb of the instance (closest: b.png'),
    (lambda c: c["spots"][1].update(split="heldout"), 'frame "a.png" is not in heldout/rgb of the instance'),
    (lambda c: c["hidden"][0].update(frame="c.png"),
     'hidden[0]: frame "c.png" is a training view; "hidden" lists held-out frames only, because live/ is built from heldout/'),
    (lambda c: c.update(frame_size=[40, 30]),
     '"frame_size" is 40 x 30, but train/rgb/a.png is 20 x 15: clicks must be in pixels of the photo at its native size'),
]


def test_a_task_file_says_what_is_wrong_with_it(tmp_path):
    assert validate_task(toy_task()) == []
    assert validate_task([toy_task()]) == ["the task file must hold one JSON object"]
    for edit, message in TASK_PROBLEMS:
        problems = validate_task(changed(toy_task(), edit))
        assert len(problems) == 1 and message in problems[0], (message, problems)
    # every problem at once, and the loader raises them all
    bad = changed(toy_task(), lambda t: (t.update(id="a b"), drop(t, "rule"), t["steps"][0].update(part="nothing")))
    dump_json(bad, tmp_path / "task.json")
    with pytest.raises(AnnotationError) as e:
        an.load_task(tmp_path / "task.json")
    assert len(e.value.problems) == 3 and e.value.problems == validate_task(bad) and "task file" in str(e.value)
    assert all(p in str(e.value) for p in e.value.problems)
    with pytest.raises(AnnotationError, match="cannot read"):
        an.load_task(tmp_path / "missing.json")
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(AnnotationError, match="cannot read"):
        an.load_task(tmp_path / "broken.json")
    dump_json(toy_task(), tmp_path / "good.json")
    assert an.load_task(tmp_path / "good.json") == toy_task()


def test_a_clicks_file_says_what_is_wrong_with_it(tmp_path):
    task = toy_task()
    assert validate_clicks(toy_clicks(), task) == [] and validate_clicks(toy_clicks(), task, instance="m1") == []
    assert validate_clicks("x", task) == ["the clicks file must hold one JSON object"]
    for edit, message in CLICKS_PROBLEMS:
        problems = validate_clicks(changed(toy_clicks(), edit), task)
        assert len(problems) == 1 and message in problems[0], (message, problems)
    other = validate_clicks(toy_clicks(), task, instance="m2")
    assert other == ['the clicks are for instance "m1", but this instance is "m2": pass the clicks file of this machine '
                     '(or correct "instance" in the file)']
    # an empty file of the right format is fine: nothing is marked yet
    empty = {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "", "task": "toy", "frame_size": [20, 15],
             "spots": [], "parts": []}
    assert validate_clicks(empty, task) == []

    # against the photos of the instance
    inst = toy_instance(tmp_path)
    frames = Frames(inst)
    assert frames.names() == ["a.png", "b.png", "c.png", "h.png", "i.png"] and frames.names("heldout") == ["h.png", "i.png"]
    assert frames.find("a.png").split == "train" and frames.find("h").name == "h.png" and frames.find("h.png", "train") is None
    assert frames.find("a.png").key == "train-a" and frames.image_size(frames.find("i.png")) == (20, 15)
    assert validate_clicks(toy_clicks(), task, frames, "m1") == []
    for edit, message in FRAME_PROBLEMS:
        problems = validate_clicks(changed(toy_clicks(), edit), task, frames, "m1")
        assert message in problems[0], (message, problems)
    assert len(validate_clicks(changed(toy_clicks(), FRAME_PROBLEMS[4][0]), task, frames)) == 3, "once per clicked photo"
    by_stem = changed(toy_clicks(), lambda c: (c["spots"][1].update(frame="a"), c["hidden"][0].update(frame="h", split="heldout")))
    assert validate_clicks(by_stem, task, frames, "m1") == [], "a frame may be named without its extension, and with its split"
    twice = changed(toy_clicks(), lambda c: c["hidden"].append({"frame": "h", "parts": ["brew_button"]}))
    assert validate_clicks(twice, task, frames, "m1") == ['hidden[1]: frame "h" is listed twice: put its hidden parts in one entry']
    other = changed(toy_clicks(), lambda c: c["hidden"].append({"frame": "i", "parts": ["brew_button"]}))
    assert validate_clicks(other, task, frames, "m1") == []
    # a task file other than the one the clicks were made with: one line says so before the per-spot messages
    swapped = changed(task, lambda t: (t["steps"][0].update(part="steam_knob"), t["steps"][1].update(part="brew_button")))
    problems = validate_clicks(toy_clicks(), swapped, frames, "m1")
    assert problems[0].startswith("2 of 2 spots name another part than their step: the task file's steps are not those "
                                  "the clicks were made with") and len(problems) == 3, problems
    # an instance without heldout/: a test photo cannot be renamed onto a training photo, as a closest-name hint said
    bare = tmp_path / "bare" / "m1"
    shutil.copytree(inst, bare)
    shutil.rmtree(bare / "heldout")
    on_test = changed(toy_clicks(), lambda c: c["hidden"].append({"frame": "i.png", "parts": ["brew_button"]}))
    problems = validate_clicks(on_test, task, Frames(bare), "m1")
    assert len(problems) == 1 and "closest" not in problems[0], problems
    assert problems[0].startswith('2 reference(s) to test photos (hidden[0] ("h.png"), hidden[1] ("i.png")), but this '
                                  "instance has no heldout/ folder, so its test photos are missing: run "
                                  "scripts/real/prep_instance.py with held-out views, or remove the hidden marks")
    # a name found nowhere is a test photo or a typo: the message says both, with the closest training photos
    spot_on_test = changed(toy_clicks(), lambda c: (c["spots"][1].update(frame="i.png"), c.update(hidden=[])))
    assert validate_clicks(spot_on_test, task, Frames(bare), "m1") == [
        'spots[1] (step 2 of 2, "Turn the knob"): frame "i.png" is not in train/rgb of the instance, which has no '
        'heldout/ folder (its test photos are missing); if the name is a typo of a training photo (closest: c.png, '
        'b.png, a.png), correct it']
    unlike = changed(toy_clicks(), lambda c: (c["spots"][1].update(frame="zzzzzzzz.jpg"), c.update(hidden=[])))
    assert validate_clicks(unlike, task, Frames(bare), "m1") == [
        'spots[1] (step 2 of 2, "Turn the knob"): frame "zzzzzzzz.jpg" is not in train/rgb of the instance, which has '
        'no heldout/ folder (its test photos are missing)']
    # a spot on a test photo is not a hidden mark: the message does not tell to remove hidden marks
    spot_split = changed(toy_clicks(), lambda c: (c["spots"][1].update(frame="i.png", split="heldout"), c.update(hidden=[])))
    assert validate_clicks(spot_split, task, Frames(bare), "m1") == [
        '1 reference(s) to test photos (spots[1] (step 2 of 2, "Turn the knob") ("i.png")), but this instance has no '
        "heldout/ folder, so its test photos are missing: run scripts/real/prep_instance.py with held-out views, or "
        "remove those references"]
    # a photo whose camera has another size: the instance was prepared wrongly
    cams = load_cameras(inst / "train" / "cameras.json")
    cams[0].width = 21
    save_cameras(inst / "train" / "cameras.json", cams)
    assert validate_clicks(toy_clicks(), task, Frames(inst), "m1") == [
        "train/rgb/a.png is 20 x 15, but its camera in train/cameras.json is 21 x 15: run scripts/real/prep_instance.py again"]
    # a camera without a photo is no frame
    (inst / "heldout" / "rgb" / "i.png").unlink()
    assert Frames(inst).names("heldout") == ["h.png"]

    # the loader raises every problem at once
    bad = changed(toy_clicks(), lambda c: (c["spots"][0].update(px=[99, 0]), c["parts"][2].update(clicks=[]), c.update(task="x")))
    dump_json(bad, tmp_path / "clicks.json")
    with pytest.raises(AnnotationError) as e:
        an.load_clicks(tmp_path / "clicks.json", task)
    assert len(e.value.problems) == 3 and e.value.problems == validate_clicks(bad, task) and "clicks file" in str(e.value)
    with pytest.raises(AnnotationError, match="cannot read"):
        an.load_clicks(tmp_path / "nothing.json", task)
    dump_json(toy_clicks(), tmp_path / "good.json")
    assert an.load_clicks(tmp_path / "good.json", task) == toy_clicks()


def test_an_instance_that_cannot_be_annotated_is_refused(capture, tmp_path):
    task, clicks = toy_task(), toy_clicks()
    inst = toy_instance(tmp_path)
    with pytest.raises(AnnotationError, match="has no splat.ply: it is not an instance folder"):
        annotate_instance(inst, clicks, task, masks="lifted")
    (inst / "splat.ply").write_bytes(b"ply")  # every check below is made before the splat is read

    def refused(**kw) -> list[str]:
        args = {"clicks": clicks, "task": task, "masks": "lifted", **kw}
        with pytest.raises(AnnotationError) as e:
            annotate_instance(inst, args.pop("clicks"), args.pop("task"), **args)
        assert not (inst / "annotation").exists(), "a refused call writes nothing"
        return e.value.problems

    assert refused(stages=("spots", "labels", "export")) == [
        "unknown stage(s) labels, export: the stages are spots, parts, object, live, names, guidance"]
    assert refused(task=changed(task, lambda t: drop(t, "rule"))) == ['"rule" is missing: write down what counts as the right spot of a step']
    two = refused(clicks=changed(clicks, lambda c: (c["spots"][0].update(px=[99, 0]), c["spots"][1].update(frame="zz.png"))))
    assert len(two) == 2 and "pixel [99, 0] is outside the frame of 20 x 15" in two[0] and 'frame "zz.png" is not in' in two[1]
    assert 'this instance is "m1"' in refused(clicks=changed(clicks, lambda c: c.update(instance="m7")))[0]
    assert "cannot read" in refused(clicks=tmp_path / "no_such_clicks.json")[0]
    assert "cannot read" in refused(task=tmp_path / "no_such_task.json")[0]
    assert refused(rest="") == ["rest must be a part name or None"]
    assert refused(masks="magic") == ['unknown mask source \'magic\': use "sam" or "lifted"']
    shutil.rmtree(inst / "heldout")
    assert "has no heldout/ views" in refused(clicks=changed(clicks, lambda c: c.update(hidden=[])))[0]
    # a generated instance has its ground truth already: annotating it would replace that
    dump_json({"category": "espresso", "instance": "m1", "params": {}, "front": [0, 0, 1], "up": [0, 1, 0]}, inst / "object.json")
    assert "belongs to a procedural instance" in refused(stages=("spots",))[0]
    assert load_json(inst / "object.json")["params"] == {}
    # the lifted masks need a part map
    bare = fresh(capture, tmp_path / "bare")
    shutil.rmtree(bare / "lifted")
    with pytest.raises(AnnotationError, match="no part map in .*lifted: lift the instance first"):
        annotate_instance(bare, capture["clicks"], capture["task"], stages=("parts",), masks="lifted", device="cpu", pictures=False)
    assert not (bare / GT_PART_FILE).exists()


# ----------------------------------------------------------------------------- 7. one stage again, and stale outputs
def test_one_stage_can_be_run_again_alone(annotated, tmp_path):
    inst = copy_of(annotated, tmp_path)
    first = load_json(inst / "annotation" / "report.json")
    meta = load_json(inst / "object.json")
    files = ("gt_part.npy", "guidance.json", "live/cameras.json", "live/gt/live_002.png", "annotation/seen.npy")
    before = {n: an.file_digest(inst / n) for n in files}
    for stage in ("guidance", "object", "live", "names", "spots", "parts"):  # each alone, in any order of calls
        rep = run(inst, annotated, (stage,))
        assert rep["ran"] == [stage] == rep["requested"]
        assert rep["stale"] == {}, f"stage {stage} again on the same inputs leaves the stages after it valid"
        assert rep["stages"][stage]["output"] == first["stages"][stage]["output"]
        assert set(rep["stages"]) == set(an.STAGES), "the other stages' records are kept"
    again = load_json(inst / "object.json")
    assert {k: v for k, v in again.items() if k != "annotation"} == {k: v for k, v in meta.items() if k != "annotation"}
    assert {n: an.file_digest(inst / n) for n in files} == before
    assert load_json(inst / "annotation" / "report.json")["ran"] == ["parts"]
    # the stages run in their own order, whatever order they are asked in
    assert run(inst, annotated, ("guidance", "object", "spots"))["ran"] == ["spots", "object", "guidance"]
    # a key somebody else keeps in object.json survives the object stage and makes nothing stale
    again["owner_note"] = "checked by hand"
    dump_json(again, inst / "object.json")
    rep = run(inst, annotated, ("object",))
    assert load_json(inst / "object.json")["owner_note"] == "checked by hand" and rep["stale"] == {}
    assert rep["stages"]["object"]["output"] == first["stages"]["object"]["output"]
    # model and category can be given by hand; they are part of what the object stage writes
    rep = run(inst, annotated, ("object",), model="Faker 9000 Pro", category="espresso-real")
    meta = load_json(inst / "object.json")
    assert (meta["model"], meta["category"]) == ("Faker 9000 Pro", "espresso-real")
    assert rep["stale"] == {"guidance": ["stage guidance is out of date: stage object ran again"]}
    rep = run(inst, annotated, ("guidance",), model="Faker 9000 Pro")
    assert rep["stale"] == {} and load_json(guidance_file(inst))["reference_instance"] == "espresso-real/m1"


def test_a_stage_refuses_outputs_that_are_out_of_date(annotated, capture, tmp_path):
    inst = copy_of(annotated, tmp_path)
    report = inst / "annotation" / "report.json"
    clicks = copy.deepcopy(annotated["clicks"])
    clicks["spots"][3]["px"][0] += 1  # one click was made again
    kept = (report.read_bytes(), (inst / "annotation" / "clicks.json").read_bytes(), (inst / "object.json").read_bytes())
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("object",), clicks)
    assert e.value.problems == ["stage object cannot run: stage spots is out of date: the spots in the clicks file changed. "
                                "Run the earlier stages first (--stages spots,object)"]
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("guidance",), clicks)
    assert "Run the earlier stages first (--stages spots,object,guidance)" in e.value.problems[0]
    assert kept == (report.read_bytes(), (inst / "annotation" / "clicks.json").read_bytes(), (inst / "object.json").read_bytes()), \
        "a refused call changes nothing"
    # strict=False (--force) runs on the old spots and says so; the stage stays marked out of date
    rep = run(inst, annotated, ("object",), clicks, strict=False)
    assert rep["ran"] == ["object"] and rep["strict"] is False
    assert any(w.startswith("stage object runs on outputs that are out of date: stage spots is out of date") for w in rep["warnings"])
    assert set(rep["stale"]) == {"spots", "object", "guidance"}
    assert load_json(inst / "annotation" / "clicks.json") == clicks, "the clicks of the latest call that ran a stage"
    # the spots stage with the new clicks: what was built on the old spots is listed as out of date
    rep = run(inst, annotated, ("spots",), clicks)
    assert rep["stale"] == {"object": ["stage object is out of date: stage spots ran again"],
                            "guidance": ["stage guidance is out of date: stage object ran again",  # with other clicks
                                         "stage object is out of date: stage spots ran again"]}
    assert "OUT OF DATE: object (stage object is out of date: stage spots ran again): run it again" in an.summary(rep)
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("guidance",), clicks)
    assert e.value.problems == ["stage guidance cannot run: stage object is out of date: stage spots ran again. "
                                "Run the earlier stages first (--stages object,guidance)"]
    assert run(inst, annotated, ("object", "guidance"), clicks)["stale"] == {}
    # part clicks, the task's parts and the hidden list each reach the stages that read them
    more = copy.deepcopy(clicks)
    more["parts"][0]["clicks"][0]["px"][0] += 1
    with pytest.raises(AnnotationError, match="stage parts is out of date: the part clicks in the clicks file changed"):
        run(inst, annotated, ("live",), more)
    with pytest.raises(AnnotationError, match=r"stage parts is out of date: the part clicks .*\(--stages parts,names\)"):
        run(inst, annotated, ("names",), more)
    retitled = changed(annotated["task"], lambda t: t.update(title="Pull a double shot"))
    with pytest.raises(AnnotationError, match="stage object is out of date: the task file changed"):
        annotate_instance(inst, clicks, retitled, stages=("guidance",), masks=oracle(annotated["truth"]), device="cpu")

    # labels that are not the file the parts stage wrote
    labels = np.load(inst / GT_PART_FILE)
    np.save(inst / GT_PART_FILE, np.zeros_like(labels))
    with pytest.raises(AnnotationError, match="gt_part.npy is not the file stage parts wrote"):
        run(inst, annotated, ("live",), clicks)
    np.save(inst / GT_PART_FILE, labels)
    assert run(inst, annotated, ("live",), clicks)["ran"] == ["live"]

    # a part map that changed after it was named: the guidance is authored on the map as it is, with a warning
    pm = PartMap.load(inst / "lifted")
    pm.gaussian_part[pm.gaussian_part == pm.n_parts - 1] = -1
    pm.save(inst / "lifted")
    rep = run(inst, annotated, ("guidance",), clicks)
    assert any("carry no names from the current labels" in w and "run stage names before guidance" in w for w in rep["warnings"])
    assert rep["stale"] == {"names": ["stage names is out of date: the part map changed"]}
    assert load_json(guidance_file(inst))["partmap"] == partmap_stamp(pm) == rep["digests"]["partmap"]
    assert run(inst, annotated, ("names", "guidance"), clicks)["stale"] == {}
    # object.json edited by hand after the stage wrote it
    meta = load_json(inst / "object.json")
    meta["anchors_gt"][0]["position"][1] += 0.001
    dump_json(meta, inst / "object.json")
    rep = run(inst, annotated, ("guidance",), clicks)
    assert any("object.json was changed after stage object wrote it" in w for w in rep["warnings"])
    # a part map of another splat
    pm.gaussian_part = pm.gaussian_part[:-3]
    pm.save(inst / "lifted")
    with pytest.raises(AnnotationError, match="it was lifted on another splat"):
        run(inst, annotated, ("names",), clicks)

    # the splat was trained again: nothing made from the old one is used
    g = load_gaussians_ply(inst / "splat.ply")
    g.means[0] += 0.001
    save_gaussians_ply(inst / "splat.ply", g, include_extra=False)
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("object",), clicks)
    assert e.value.problems == ["stage object cannot run: stage spots is out of date: splat.ply changed; stage parts is out of "
                                "date: splat.ply changed. Run the earlier stages first (--stages spots,parts,object)"]
    with pytest.raises(AnnotationError, match=r"stage parts is out of date: splat.ply changed.*\(--stages parts,live\)"):
        run(inst, annotated, ("live",), clicks)
    with pytest.raises(ValueError, match="another splat"):
        np.save(inst / GT_PART_FILE, labels[:-1])
        load_instance_gaussians(inst)

    # trained again with another number of Gaussians, the usual outcome: the old labels do not fit, and the stages
    # that make new ones run; the others say what to run instead of failing on the old file
    np.save(inst / GT_PART_FILE, labels)
    shutil.rmtree(inst / "lifted")
    shutil.copytree(annotated["instance"] / "lifted", inst / "lifted")  # the part map of the old splat, whole again
    g = load_gaussians_ply(inst / "splat.ply")
    g = g.subset(np.arange(g.n - 10))
    assert g.n == len(labels) - 10
    save_gaussians_ply(inst / "splat.ply", g, include_extra=False)
    with pytest.raises(AnnotationError, match=r"stage parts is out of date: splat.ply changed.*\(--stages parts,live\)"):
        run(inst, annotated, ("live",), clicks)
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("live",), clicks, strict=False)
    assert e.value.problems == [f"stage live cannot run: gt_part.npy is missing or was made on another splat (splat.ply has "
                                f"{g.n} Gaussians). Run stage parts first (--stages parts,live)"]
    rep = run(inst, annotated, ("spots", "parts", "object", "live"), clicks)
    assert rep["ran"] == ["spots", "parts", "object", "live"] and np.load(inst / GT_PART_FILE).shape == (g.n,)
    assert load_instance_gaussians(inst).extra["gt_part"].shape == (g.n,) and load_json(inst / "object.json")["n_gaussians"] == g.n
    assert set(rep["stale"]) == {"names", "guidance"}
    with pytest.raises(AnnotationError, match="it was lifted on another splat. Run the lifting again"):
        run(inst, annotated, ("names",), clicks)

    # a report cut off while it was written, or edited by hand
    whole = report.read_bytes()
    report.write_text("{ not json")
    with pytest.raises(AnnotationError) as e:
        run(inst, annotated, ("object",), clicks)
    assert "annotation/report.json cannot be read" in e.value.problems[0]
    assert "delete it and run all stages again (--stages spots,parts,object,live,names,guidance)" in e.value.problems[0]
    report.write_bytes(whole)
    assert run(inst, annotated, ("object",), clicks)["ran"] == ["object"]
    assert not list((inst / "annotation").glob("*.tmp")), "the report is written beside itself and moved into place"

    # a stage that never ran is an error with strict=False as well
    bare = fresh(capture, tmp_path / "bare")
    with pytest.raises(AnnotationError) as e:
        run(bare, annotated, ("object",), strict=False)
    assert e.value.problems == ["stage object cannot run: stage spots has not run on this instance; stage parts has not run on "
                                "this instance. Run the earlier stages first (--stages spots,parts,object)"]
    assert not (bare / "annotation").exists() and not (bare / "object.json").exists()
    # a stage that fails after others ran leaves a report of those
    shutil.rmtree(bare / "lifted")
    with pytest.raises(AnnotationError, match="no part map"):
        run(bare, annotated, ("spots", "parts", "names"))
    rep = load_json(bare / "annotation" / "report.json")
    assert rep["ran"] == ["spots", "parts"] and rep["requested"] == ["spots", "parts", "names"] and set(rep["stages"]) == {"spots", "parts"}


# ----------------------------------------------------------------------------- the report, the pictures, the script
def test_the_report_and_the_check_pictures(annotated):
    inst, rep, clicks, task = (annotated[k] for k in ("instance", "report", "clicks", "task"))
    folder = inst / "annotation"
    saved = load_json(folder / "report.json")
    assert saved["format"] == "cw-annotation-report" and saved["version"] == 1 and saved["instance"] == inst.resolve().as_posix()
    assert saved["ran"] == saved["requested"] == list(an.STAGES) and saved["stale"] == {} and saved["strict"] is True
    assert saved["masks_requested"] == "LabelMaskSource" and saved["lifted"] == "lifted"
    assert saved["digests"] == {"splat": an.file_digest(inst / "splat.ply"), "clicks": an.digest(clicks), "task": an.digest(task),
                                "partmap": partmap_stamp(PartMap.load(inst / "lifted"))}
    assert saved["config"]["min_share"] == 0.5 and saved["config"]["name_min_share"] == 0.6 and saved["config"]["fill_radius"] == 3.0
    for stage in an.STAGES:
        rec = saved["stages"][stage]
        assert {"at", "inputs", "output", "warnings"} <= set(rec) and isinstance(rec["output"], str)
    assert saved["stages"]["spots"]["inputs"]["splat"] == saved["stages"]["parts"]["inputs"]["splat"] == saved["digests"]["splat"]
    assert saved["stages"]["names"]["inputs"]["partmap"] == saved["digests"]["partmap"] == saved["stages"]["guidance"]["partmap"]
    assert saved["warnings"] == [w for s in an.STAGES for w in saved["stages"][s]["warnings"]] == rep["warnings"]
    # the clicks and the task that were used
    assert load_json(folder / "clicks.json") == clicks and load_json(folder / "task.json") == task
    # one picture per photo that has a part click, a spot or a check: masks and clicks left, labels and spots right
    used = {c["frame"] for p in clicks["parts"] for c in p["clicks"]} | {s["frame"] for s in clicks["spots"]} \
        | {s["check"]["frame"] for s in clicks["spots"]}
    assert sorted(saved["pictures"]) == sorted(f"check/train-{Path(f).stem}.jpg" for f in used)
    for name in saved["pictures"]:
        with Image.open(folder / name) as im:
            assert im.size == (400, 150)
    masked = {c["frame"] for p in clicks["parts"] for c in p["clicks"]}
    assert sorted(p.name for p in (folder / "masks").glob("*.png")) == sorted(f"train-{Path(f).stem}.png" for f in masked)
    text = an.summary(saved)
    assert "ran spots, parts, object, live, names, guidance" in text and "spots: 10 checked, 0 failed the check" in text
    assert "parts (oracle masks): " in text and "live/: 5 frames from heldout/" in text and "14 of 23 lifted parts named" in text
    assert "guidance: guidance.json (id espresso-shot-m1, 10 anchors)" in text and "OUT OF DATE" not in text


def test_a_check_picture_shows_masks_clicks_and_spots():
    image = np.full((60, 80, 3), 100, np.uint8)
    table = [{"id": 0, "name": "knob"}, {"id": 1, "name": "tray"}, {"id": 2, "name": "body"}]
    masks = np.zeros((60, 80), np.int32)
    masks[20:40, 30:50] = 1
    masks[45:55, 30:70] = 3  # the rest part is not tinted
    one = np.asarray(an.check_picture(image, table, masks))
    assert one.shape == (60, 80, 3) and (one[30, 45] != 100).any() and (one[50, 60] == 100).all() and (one[58, 78] == 100).all()
    rendered = np.zeros((60, 80), np.int32)
    rendered[5:15, 60:75] = 2
    two = np.asarray(an.check_picture(image, table, masks, clicks=[{"part": "knob", "px": [35, 25], "label": 1},
                                                                   {"part": "tray", "px": [70, 30], "label": 0}],
                                      spots=[{"step": 0, "px": [40, 30], "kind": "spot"}, {"step": 1, "px": [60, 10], "kind": "check"}],
                                      rendered=rendered, projected=[{"step": 0, "uv": [40.5, 30.5], "status": "checked_ok"}]))
    assert two.shape == (60, 160, 3), "photo with masks | photo with the Gaussians' labels"
    assert (two[10, 80 + 65] != 100).any() and (two[45, 80 + 45] == 100).all(), "the right panel shows the labels, not the masks"
    assert (two[30 - 4:30 + 5, 80 + 40 - 4:80 + 40 + 5] == (0, 255, 0)).all(-1).any(), "a confirmed spot is drawn green"
    assert (two[25, 35] != one[25, 35]).any(), "the click is drawn"


def script(*args, code: str | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-c", code] if code else [sys.executable]
    return subprocess.run(cmd + [str(a) for a in args], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "CWAR_DEVICE": "cpu"})


def test_the_script_annotates_and_reports_problems(capture, tmp_path):
    inst = fresh(capture, tmp_path)
    dump_json(capture["task"], tmp_path / "task.json")
    dump_json(capture["clicks"], tmp_path / "clicks.json")
    bad = changed(capture["clicks"], lambda c: (c["spots"][0].update(px=[999, 5]), c["parts"][0]["clicks"][0].update(frame="nope.png")))
    dump_json(bad, tmp_path / "bad.json")
    tool = REAL / "annotate_instance.py"
    r = script(tool, inst, "--clicks", tmp_path / "bad.json", "--task", tmp_path / "task.json", "--masks", "lifted", "--device", "cpu")
    assert r.returncode == 2 and r.stdout == ""
    lines = r.stderr.strip().splitlines()
    assert lines[0] == "annotate_instance: stopped on 2 problem(s):" and len(lines) == 3
    assert lines[1].startswith('  - spots[0] (step 1 of 10, "') and "pixel [999, 5] is outside the frame of 200 x 150" in lines[1]
    assert 'frame "nope.png" is not in train/rgb or heldout/rgb of the instance' in lines[2]
    assert not (inst / "annotation").exists() and not (inst / "object.json").exists()
    # the lifted parts under the clicks as masks (what name_parts.py did with one click), without a rest part
    r = script(tool, inst, "--clicks", tmp_path / "clicks.json", "--task", tmp_path / "task.json", "--masks", "lifted",
               "--stages", "spots,parts,object", "--rest", "none", "--model", "Faker 9000 (unit 2)", "--category", "espresso-real",
               "--device", "cpu")
    assert r.returncode == 0, r.stderr
    assert "ran spots, parts, object" in r.stdout and "parts (lifted masks): " in r.stdout
    assert f"report: {(inst / 'annotation' / 'report.json').as_posix()}" in r.stdout
    meta = load_json(inst / "object.json")
    assert (meta["model"], meta["category"], meta["annotation"]["rest"]) == ("Faker 9000 (unit 2)", "espresso-real", None)
    assert meta["annotation"]["masks"] == {"name": "lifted", "impl": "label-image", "window_px": 4}
    assert "body" not in [p["name"] for p in meta["parts"]] and sum(a["position"] is not None for a in meta["anchors_gt"]) == 10
    lifted = np.load(inst / GT_PART_FILE)
    assert lifted.min() == -1 and not (inst / "live").exists() and not guidance_file(inst).exists()
    # this part map was lifted from the true masks, so its pieces under the clicks are nearly the true parts
    truth, table = capture["truth"], meta["parts"]
    tid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
    true = truth["g"].extra["gt_part"]
    right = float(np.mean([(true[lifted == p["id"]] == tid[p["name"]]).mean() for p in table]))
    print(f"\nlifted masks: mean share of a part's labelled Gaussians that are truly its own {right:.3f}")
    assert right > 0.8
    # a stage on outputs that are out of date stops with what to run; --force goes on
    moved = changed(capture["clicks"], lambda c: c["spots"][0]["px"].__setitem__(0, c["spots"][0]["px"][0] + 1))
    dump_json(moved, tmp_path / "moved.json")
    again = [tool, inst, "--clicks", tmp_path / "moved.json", "--task", tmp_path / "task.json", "--stages", "object", "--rest", "none",
             "--device", "cpu"]
    r = script(*again)
    assert r.returncode == 2 and "stage spots is out of date: the spots in the clicks file changed" in r.stderr
    assert "(--stages spots,object)" in r.stderr
    r = script(*again, "--force")
    assert r.returncode == 0 and "warning: stage object runs on outputs that are out of date" in r.stdout
    assert "OUT OF DATE: spots" in r.stdout
    # from inside the instance folder, with a space after a comma: "." is the folder's name, not an empty one
    here = subprocess.run([sys.executable, str(tool), ".", "--clicks", str(tmp_path / "clicks.json"), "--task", str(tmp_path / "task.json"),
                           "--masks", "lifted", "--stages", "spots, object", "--rest", "none", "--device", "cpu", "--keep-bad-spots"],
                          cwd=inst, capture_output=True, text=True, env={**os.environ, "CWAR_DEVICE": "cpu"})
    assert here.returncode == 0, here.stderr
    assert "ran spots, object" in here.stdout and load_json(inst / "object.json")["instance"] == "m1"
    assert load_json(inst / "annotation" / "report.json")["config"]["keep_bad_spots"] is True
    assert load_json(inst / "annotation" / "report.json")["instance"] == inst.resolve().as_posix()


# name_parts.py and author_steps.py render on the GPU; here the same source runs with the one device name replaced
ON_CPU = ("import sys; path = sys.argv[1]; src = open(path, encoding='utf-8').read(); assert src.count(\"device='cuda'\") == 1; "
          "sys.argv = sys.argv[1:]; exec(compile(src.replace(\"device='cuda'\", \"device='cpu'\"), path, 'exec'))")


def test_the_older_scripts_take_a_part_map_folder_and_stamp_the_package(capture, tmp_path):
    import py_compile

    for name in ("annotate_instance.py", "name_parts.py", "author_steps.py"):
        py_compile.compile(str(REAL / name), cfile=str(tmp_path / f"{name}c"), doraise=True)
    inst = fresh(capture, tmp_path)
    shutil.copytree(inst / "lifted", inst / "lifted_raw")
    clicks, task = capture["clicks"], capture["task"]
    main = clicks["spots"][0]["frame"]
    labels = [{"name": p["name"], "px": p["clicks"][0]["px"], "frame": p["clicks"][0]["frame"]} for p in clicks["parts"][:5]]
    steps = [{"text": task["steps"][s["step"]]["text"], "part": s["part"], "px": s["px"], "frame": s["frame"]} for s in clicks["spots"][:4]]
    dump_json(labels, tmp_path / "labels.json")
    dump_json(steps, tmp_path / "steps.json")
    # the command lines of scripts/real/README.md, unchanged
    r = script(REAL / "name_parts.py", inst, main, tmp_path / "labels.json", tmp_path / "named.jpg", code=ON_CPU)
    assert r.returncode == 0, r.stderr
    named = {p.name for p in PartMap.load(inst / "lifted").parts if p.name}
    assert named == {l["name"] for l in labels} and (tmp_path / "named.jpg").exists()
    assert not any(p.name for p in PartMap.load(inst / "lifted_raw").parts)
    r = script(REAL / "author_steps.py", inst, main, "fake-real", "espresso-real/m1", tmp_path / "g" / "old.json", tmp_path / "old.jpg",
               tmp_path / "steps.json", "Four steps", code=ON_CPU)
    assert r.returncode == 0, r.stderr
    old = load_json(tmp_path / "g" / "old.json")
    assert old["partmap"] == partmap_stamp(PartMap.load(inst / "lifted")) and "task" not in old
    assert (old["id"], old["title"], old["reference_instance"], len(old["anchors"])) == ("fake-real", "Four steps", "espresso-real/m1", 4)
    # the new flags, anywhere on the line
    pm = PartMap.load(inst / "lifted_raw")
    pm.gaussian_part[pm.gaussian_part == pm.n_parts - 1] = -1  # another map than lifted/
    pm.save(inst / "lifted_raw")
    r = script(REAL / "name_parts.py", inst, "--lifted", "lifted_raw", main, tmp_path / "labels.json", tmp_path / "named_raw.jpg", code=ON_CPU)
    assert r.returncode == 0, r.stderr
    assert {p.name for p in PartMap.load(inst / "lifted_raw").parts if p.name} == named
    r = script(REAL / "author_steps.py", inst, main, "fake-real", "espresso-real/m1", "--task", "espresso-shot", tmp_path / "g" / "new.json",
               tmp_path / "new.jpg", tmp_path / "steps.json", "--lifted", "lifted_raw", code=ON_CPU)
    assert r.returncode == 0, r.stderr
    new = load_json(tmp_path / "g" / "new.json")
    assert new["task"] == "espresso-shot" and new["partmap"] == partmap_stamp(pm) != old["partmap"]
    assert new["title"] == "Hamilton Beach: six steps (real capture)" and [a["content"]["step"] for a in new["anchors"]] == [1, 2, 3, 4]


# ----------------------------------------------------------------------------- 9. the seed files
def test_the_seed_files_are_the_old_label_files_in_the_new_formats():
    task = an.load_task(REAL / "task_espresso.json")
    old_steps, old_h, old_d = (load_json(REAL / n) for n in ("steps_hamilton.json", "labels_hamilton.json", "labels_delonghi.json"))
    assert set(task) == {"format", "version", "id", "title", "steps", "parts", "rule", "notes"} and validate_task(task) == []
    assert task["steps"] == [{"text": s["text"], "part": s["part"]} for s in old_steps] and len(task["steps"]) == 7
    assert [p["name"] for p in task["parts"]] == [l["name"] for l in old_h] == [l["name"] for l in old_d]
    assert all(p["concept"] == p["name"].split("_")[-1] and p["label"] == p["name"].replace("_", " ") for p in task["parts"])
    concept = {p["name"]: p["concept"] for p in task["parts"]}
    assert concept["power_button"] == concept["brew_button"] == "button", "swapping them is a repeated-part error (open question 2)"
    assert "open question 2" in task["notes"] and "power_button" in task["notes"] and "change one \"concept\"" in task["notes"]
    assert task["rule"].startswith("DRAFT") and "study owner" in task["rule"] and "open question 1" in task["notes"]
    assert an.SAFE_ID.match(task["id"])

    ham = an.load_clicks(REAL / "clicks_hamilton.json", task)
    dlg = an.load_clicks(REAL / "clicks_delonghi.json", task)
    for c, name in ((ham, "hamilton-beach"), (dlg, "delonghi")):  # the instance folders of scripts/real/README.md
        assert validate_clicks(c, task, instance=name) == [] and c["instance"] == name and c["task"] == task["id"]
        assert c["frame_size"] == [540, 960] and c["hidden"] == [] and c["model"]
        assert "first run" in c["notes"] and "second-angle click" in c["notes"] and "at least 3 photos" in c["notes"]
    assert ham["model"] != dlg["model"]
    # the pixels are the old files', exactly
    assert [(s["step"], s["part"], s["frame"], s["px"]) for s in ham["spots"]] == [
        (k, s["part"], s.get("frame", "07311.png"), s["px"]) for k, s in enumerate(old_steps)]
    assert all(s["check"] is None and s.get("note") is None for s in ham["spots"]), "there is no second view yet"
    assert [s["frame"] for s in ham["spots"]] == ["05520.png"] + ["07311.png"] * 6, "the tank is marked on another frame"
    assert [(p["name"], p["clicks"]) for p in ham["parts"]] == [
        (l["name"], [{"frame": l.get("frame", "07311.png"), "px": l["px"], "label": 1}]) for l in old_h]
    assert [(p["name"], p["clicks"]) for p in dlg["parts"]] == [
        (l["name"], [{"frame": "04591.png", "px": l["px"], "label": 1}]) for l in old_d]
    assert dlg["spots"] == [] and "No spot is marked on this machine yet" in dlg["notes"]
    assert all(0 <= c["px"][0] < 540 and 0 <= c["px"][1] < 960 for f in (ham, dlg) for p in f["parts"] for c in p["clicks"])
    # the tables an annotation would start from
    assert [p["name"] for p in an.parts_table(task, dlg)] == [p["name"] for p in task["parts"]] + ["body"]


# ----------------------------------------------------------------------------- 8. SAM (only when asked for)
needs_sam = pytest.mark.skipif(os.environ.get("CWAR_TEST_SAM") != "1",
                               reason="loads SAM from the models folder: set CWAR_TEST_SAM=1 to run")


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


@needs_sam
def test_sam_prompted_with_clicks_on_a_rendered_image(capture):
    from cwar.perception.sam_prompt import SamPrompter

    truth = capture["truth"]
    pid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
    row = max(truth["train"], key=lambda f: int((f["gt"] == pid["portafilter"]).sum()))
    image = np.asarray(Image.open(capture["instance"] / "train" / "rgb" / row["file"]).convert("RGB"))
    sam = SamPrompter(device="cpu")
    assert sam.info() == {"name": "sam", "impl": "prompt", "model": "facebook/sam-vit-base"} and sam.size == 1024
    emb, resized, size = sam.embed(image)
    assert tuple(emb.shape) == (1, 256, 64, 64) and resized == (768, 1024) and size == (150, 200)
    assert sam.embed(image.copy())[0] is emb, "an image is encoded once, whatever array holds it"
    target = row["gt"] == pid["portafilter"]
    ys, xs = np.nonzero(target)
    i = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
    click = [[xs[i] + 0.5, ys[i] + 0.5]]
    cands = sam.candidates(image, click, [1])
    assert len(cands) == 4 and sorted(c["output"] for c in cands) == [0, 1, 2, 3], "the single mask and the three alternatives"
    assert [c["score"] for c in cands] == sorted((c["score"] for c in cands), reverse=True)
    for c in cands:
        assert c["mask"].shape == (150, 200) and c["mask"].dtype == bool and c["area"] == int(c["mask"].sum())
        assert c["positives_in"] == int(c["mask"][ys[i], xs[i]]) and c["negatives_in"] == 0 and c["fits"] == bool(c["positives_in"])
    mask = sam.mask(image, click, [1])
    assert mask.dtype == bool and mask[ys[i], xs[i]] and sam.last["fits"] and sam.last["broken_clicks"] == 0
    assert len(sam.last["candidates"]) == 4 and sam.last["area"] == int(mask.sum())
    fitting = [c for c in cands if c["fits"]]
    assert sam.last["score"] == max(c["score"] for c in fitting), "the best-scored candidate that holds the click"
    print(f"\nSAM on a rendered 200 x 150 view, one click on the portafilter: taken mask IoU {iou(mask, target):.2f} with the true "
          f"part (output {sam.last['output']}, score {sam.last['score']:.2f}); candidates: "
          + ", ".join(f"output {c['output']} area {c['area']} score {c['score']:.2f} IoU {iou(c['mask'], target):.2f}" for c in cands))
    assert iou(mask, target) > 0.6
    # a negative click keeps what it marks out of the mask
    oy, ox = np.nonzero(row["gt"] == pid["body"])
    j = int(np.argmin((oy - ys[i]) ** 2 + (ox - xs[i]) ** 2))
    both = sam.mask(image, click + [[ox[j] + 0.5, oy[j] + 0.5]], [1, 0])
    assert sam.last["fits"] and both[ys[i], xs[i]] and not both[oy[j], ox[j]] and iou(both, target) > 0.6
    with pytest.raises(ValueError, match="at least one point"):
        sam.candidates(image, [], [])
    with pytest.raises(ValueError, match="point labels are 1"):
        sam.mask(image, click, [2])
    with pytest.raises(ValueError, match="8-bit RGB"):
        sam.embed(image.astype(np.float32) / 255.0)


@needs_sam
def test_sam_masks_through_the_parts_stage(annotated, capture, tmp_path):
    inst = fresh(capture, tmp_path)
    rep = run(inst, annotated, ("parts",), masks="sam")
    parts = rep["stages"]["parts"]
    assert parts["masks"] == {"name": "sam", "impl": "prompt", "model": "facebook/sam-vit-base"} and rep["masks_requested"] == "sam"
    records = [m for s in parts["parts"].values() for m in s["masks"]]
    assert len(records) >= 40 and all(len(m["candidates"]) == 4 and 0 <= m["sam_output"] <= 3 and m["score"] > 0 for m in records)
    truth, table = annotated["truth"], parts["table"]
    gt, true = np.load(inst / GT_PART_FILE), truth["g"].extra["gt_part"]
    tid = {p["name"]: p["id"] for p in truth["meta"]["parts"]}
    want = np.full(len(tid), -9)
    for p in table[:-1]:
        want[tid[p["name"]]] = p["id"]
    of_clicked, labelled = want[true] >= 0, gt < len(table) - 1
    recall = float((gt[of_clicked] == want[true[of_clicked]]).mean())
    precision = float((want[true[labelled]] == gt[labelled]).mean())
    same = float((gt == np.load(annotated["instance"] / GT_PART_FILE)).mean())
    broken = sum(m["positives_missed"] + m["negatives_covered"] for m in records)
    print(f"\nSAM masks through the parts stage ({len(records)} masks, {broken} clicks not honoured, {len(parts['overlaps'])} "
          f"overlaps): {recall:.3f} of the Gaussians of the clicked parts labelled right, {precision:.3f} of the labels right, "
          f"{same:.3f} of all Gaussians as with the true masks")
    assert recall > 0.4 and precision > 0.5
