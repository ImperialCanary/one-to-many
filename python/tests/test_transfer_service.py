"""The live transfer service: the frame the matching runs in, the canonical decision, methods and the default
method by kind of pair, calibration, truth from marked spots, stamps and stale caches, and the response that
the web app reads.

Everything runs on the CPU on the procedural cabinet of ``tiny_data`` with handcrafted features and an injected
segmenter (the ground-truth masks, or no segment at all). Tests that write (exports, part maps, calibration
files, pooled spot descriptors) work on a private copy of the data root and of the reference capture.
"""
import copy
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import itertools

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from cwar.io.cameras import Camera, load_cameras
from cwar.lifting.merge import partmap_stamp
from cwar.lifting.parts import PartMap
from cwar.perception.features import HandcraftedFeatures
from cwar.perception.masks import relabel
from cwar.pipeline import author_guidance, export_web, load_image
from cwar.server import app as server
from cwar.server.app import (DEFAULT_METHOD, PAIR_KINDS, TransferService, calibrated_configs, calibration_lookup,
                             canonical_decision, create_app, is_rigid, pair_kind, parse_calibration, parse_canonical,
                             same_capture, transfer_method)
from cwar.evaluation import pairs as pair_evaluation
from cwar.study.design import StudyConfig
from cwar.study.injection import TargetMap
from cwar.synth.dataset import load_depth_png, load_label_png
from cwar.transfer.dense import DenseConfig, spot_cache_path
from cwar.transfer.matching import FeatureMismatch, MatchConfig, as_3d_frame, check_features
from cwar.transfer.placement import Placement
from cwar.transfer.regions import live_regions
from cwar.util import dump_json, load_json

ROOT = Path(__file__).resolve().parents[2]
REF, TGT = "cabinet/ref", "cabinet/t1"
THRESHOLD = StudyConfig("s", "t", "anchoring", [], []).confirm_threshold
CONTRACT_TOP = {"placements", "n_segments", "n_inliers", "model", "model_source", "support", "chance_support",
                "fallback_hit_rate", "method", "method_requested", "method_source", "method_fallback", "frame",
                "canonical", "canonical_reason", "calibration", "truth_points"}
CONTRACT_PLACEMENT = {"anchor_id", "ref_part", "region", "region_id", "uv", "xyz", "xyz_object", "confidence", "source",
                      "p_not_visible", "model_source", "confirm_required", "candidates"}
CONTRACT_SCORED = {"target_part", "landed_part", "error_class", "semantic_kind", "geometric_kind", "distance_m",
                   "true_position", "truth_source", "placement_iou", "placement_purity", "placement_coverage", "true_rank"}
CONTRACT_CANDIDATE = {"region", "region_id", "prob", "uv", "xyz", "xyz_object"}


# ----------------------------------------------------------------------------- data and helpers
def make_world(tiny_data, root: Path) -> SimpleNamespace:
    """A private copy of the server data root and of the reference capture, the export pointing at the copy."""
    data, ref = root / "data", root / "ref"
    shutil.copytree(tiny_data["data"] / "instances", data / "instances")
    shutil.copytree(tiny_data["ref"], ref, ignore=shutil.ignore_patterns("spots"))
    export = data / "instances" / "cabinet" / "ref" / "partmap.json"
    web = load_json(export)
    web["source"] = ref.as_posix()
    dump_json(web, export, indent=None)
    guidance = copy.deepcopy(tiny_data["guidance"])
    dump_json(guidance, data / "guidance" / f"{guidance['id']}.json")
    return SimpleNamespace(root=root, data=data, ref=ref, guidance=guidance, ref_export=export,
                           tgt_export=data / "instances" / "cabinet" / "t1" / "partmap.json")


@pytest.fixture(scope="module")
def shared(tiny_data, tmp_path_factory):
    """One copy for the tests that only read it (or only add pooled spot descriptors to it)."""
    return make_world(tiny_data, tmp_path_factory.mktemp("transfer-shared"))


@pytest.fixture
def world(tiny_data, tmp_path):
    """A copy of its own for a test that edits exports, part maps, packages or the calibration file."""
    return make_world(tiny_data, tmp_path / "w")


@pytest.fixture(scope="module")
def frames(tiny_data):
    """The target's live frames: camera (in the target's object frame), image, png bytes, depth, ground-truth labels."""
    live = tiny_data["target"] / "live"
    out = []
    for cam in load_cameras(live / "cameras.json"):
        stem = Path(cam.name).stem
        out.append(SimpleNamespace(cam=cam, image=load_image(live / "rgb" / f"{stem}.png"),
                                   png=(live / "rgb" / f"{stem}.png").read_bytes(),
                                   depth=load_depth_png(live / "depth" / f"{stem}.png"),
                                   gt=load_label_png(live / "gt" / f"{stem}.png")))
    return out


def no_segments(image):
    return np.zeros(image.shape[:2], np.int32)


def service(data: Path, frame=None, **kw) -> TransferService:
    """A service with handcrafted features; it segments ``frame`` by its ground-truth masks, or nothing at all."""
    seg = no_segments if frame is None else (lambda image: relabel(frame.gt))
    return TransferService(data, extractor=HandcraftedFeatures(device="cpu"), segmenter=seg, **kw)


def run(svc: TransferService, w, fr, target=TGT, o2w=None, guidance=None, depth="frame", cam=None, method="parts",
        **kw) -> dict:
    """One transfer through the service. It asks for the part matcher unless told otherwise (``method=None`` asks
    for no method): most tests here are about the part matcher and were written when "parts" was the default for
    every pair. The default by kind of pair has its own tests (section 8b)."""
    return svc.run(REF, guidance or w.guidance, fr.image, cam or fr.cam, fr.depth if isinstance(depth, str) else depth,
                   target, o2w, method=method, **kw)


def client_for(data: Path, frame=None) -> TestClient:
    c = TestClient(create_app(data))
    svc = c.app.state.transfer
    svc.extractor = HandcraftedFeatures(device="cpu")
    svc.segmenter = no_segments if frame is None else (lambda image: relabel(frame.gt))
    return c


def post(client: TestClient, fr, guidance: str, depth=True, cam=None, method="parts", **form):
    """One transfer through the endpoint. Like ``run`` it asks for the part matcher unless told otherwise;
    ``method=None`` sends no method field."""
    files = {"image": ("f.png", fr.png, "image/png")}
    if depth:
        files["depth"] = ("d.f32", np.nan_to_num(fr.depth).astype(np.float32).tobytes(), "application/octet-stream")
    data = {"camera": json.dumps((cam or fr.cam).to_dict()), "reference": REF, "guidance": guidance, **form}
    if method:
        data["method"] = method
    return client.post("/api/transfer", files=files, data=data)


def pose(yaw_deg: float, tilt_deg: float, shift) -> tuple[np.ndarray, np.ndarray]:
    """A rigid object -> world pose and its inverse, written out by hand: a turn about +Y, then a tilt about +X."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    ct, st = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    R = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    t = np.asarray(shift, float)
    T, Ti = np.eye(4), np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    Ti[:3, :3], Ti[:3, 3] = R.T, -R.T @ t
    return T, Ti


def project(cam: Camera, X) -> tuple[np.ndarray, float]:
    """Pixel and depth along the optical axis of a point in the camera's world frame, written out by hand."""
    xc = cam.w2c[:3, :3] @ np.asarray(X, float) + cam.w2c[:3, 3]
    return np.array([cam.fx * xc[0] / xc[2] + cam.cx, cam.fy * xc[1] / xc[2] + cam.cy]), float(xc[2])


def edit_json(path: Path, change) -> dict:
    js = load_json(path)
    change(js)
    dump_json(js, path, indent=None)
    return js


# ----------------------------------------------------------------------------- small helpers of the service
def test_is_rigid():
    assert is_rigid(np.eye(4))
    assert is_rigid(pose(30, 0, [0.4, 0.0, -1.2])[0]) and is_rigid(pose(-70, 25, [1, 2, 3])[0])
    scaled = pose(30, 0, [0.4, 0.0, -1.2])[0]
    scaled[:3, :3] *= 1.02
    assert not is_rigid(scaled), "a scale of 2% is not a rigid pose"
    nearly = pose(30, 0, [0, 0, 0])[0]
    nearly[:3, :3] *= 1.0002
    assert is_rigid(nearly), "rounding in a pose sent as JSON stays within the tolerance"
    shear = np.eye(4)
    shear[0, 1] = 0.05
    assert not is_rigid(shear)
    assert not is_rigid(np.diag([1.0, 1.0, -1.0, 1.0])), "a mirror has a negative determinant"
    bottom = np.eye(4)
    bottom[3, 0] = 0.1
    assert not is_rigid(bottom)
    assert not is_rigid(np.eye(3)) and not is_rigid(np.full((4, 4), np.nan))


def test_parse_canonical_and_method(monkeypatch):
    assert parse_canonical(None) is None and parse_canonical("auto") is None and parse_canonical(" Auto ") is None
    assert all(parse_canonical(t) is True for t in ("true", "1", "on", "TRUE"))
    assert all(parse_canonical(t) is False for t in ("false", "0", "off", "Off"))
    with pytest.raises(ValueError, match="canonical must be"):
        parse_canonical("maybe")
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    assert transfer_method("Hybrid") == ("hybrid", "request") and transfer_method(" parts ", "different_model") == ("parts", "request")
    # nobody chose: the kind of the pair does, and a pair nothing is known about is a different model
    assert set(DEFAULT_METHOD) == set(PAIR_KINDS)
    assert [transfer_method(None, k) for k in ("same_machine", "same_model", "different_model")] == \
        [("parts", "pair_kind"), ("parts", "pair_kind"), ("hybrid", "pair_kind")]
    assert transfer_method() == transfer_method("") == ("hybrid", "pair_kind")
    monkeypatch.setenv("CWAR_TRANSFER_METHOD", "dense")
    assert all(transfer_method(None, k) == ("dense", "environment") for k in PAIR_KINDS), "the environment wins over the kind of pair"
    assert transfer_method("parts", "different_model") == ("parts", "request"), "the argument wins over the environment"
    with pytest.raises(ValueError, match="unknown transfer method"):
        transfer_method("sparse")
    monkeypatch.setenv("CWAR_TRANSFER_METHOD", "nope")
    with pytest.raises(ValueError, match="unknown transfer method"):
        transfer_method()
    assert transfer_method("hybrid") == ("hybrid", "request"), "a request is not held up by a bad environment variable"
    monkeypatch.setenv("CWAR_TRANSFER_METHOD", "")
    assert transfer_method(None, "same_model") == ("parts", "pair_kind"), "an empty variable is no variable"


def test_pair_kind():
    a, b = {"source": "/x/hamilton", "model": "HB 40792"}, {"source": "/x/hamilton-2", "model": "HB 40792"}
    other, none = {"source": "/x/delonghi", "model": "EC 155"}, {"source": "/x/proc", "model": None}
    assert pair_kind("e/a", a, "e/a", a) == "same_machine"
    assert pair_kind("e/a", a, "e/a-gt", dict(a)) == "same_machine", "two exports of one capture folder"
    assert pair_kind("e/a", a, "e/b", b) == "same_model"
    assert pair_kind("e/a", a, "e/o", other) == "different_model"
    assert pair_kind("e/n", none, "e/m", {"source": "/x/proc2", "model": None}) == "different_model"
    assert pair_kind("e/n", {"model": ""}, "e/m", {"model": ""}) == "different_model", "no model is not the same model"
    assert pair_kind("e/a", a, None, None) == "different_model", "without a target: the cautious kind"


def test_one_capture_is_its_folder_and_what_was_in_it():
    """Two exports are one capture only when they name one capture folder and agree about the splat that was
    in it. Names from object.json and the last part of the export key say nothing: with the same-machine rule
    of the canonical decision, taking two captures for one would align them without any evidence."""
    box = {"min": [-0.2, 0.0, -0.1], "max": [0.2, 0.4, 0.1]}
    ref = {"source": "/x/espresso/m1", "instance": "m1", "category": "espresso", "model": "Faker 9000",
           "frame": {"canonical": False, "source": "prep"}, "bounds": box}
    assert same_capture("espresso/m1", ref, "espresso/m1", ref), "one export"
    assert same_capture("espresso/m1", ref, "espresso-t/m1", copy.deepcopy(ref)), "reference and target export of one folder"
    assert same_capture("espresso/m1", ref, "espresso-t/m1", {**ref, "source": "/x/espresso/m1/"}), "a trailing slash"
    # another capture that calls itself the same: same instance name, category, model and export name
    twin = {**ref, "source": "/y/espresso/m1"}
    assert not same_capture("espresso/m1", ref, "espresso-t/m1", twin)
    assert pair_kind("espresso/m1", ref, "espresso-t/m1", twin) == "same_model"
    assert pair_kind("espresso/m1", {**ref, "model": None}, "espresso-t/m1", {**twin, "model": None}) == "different_model"
    # the folder was rebuilt or prepared again between the two exports: another splat, another frame
    rebuilt = {**ref, "bounds": {"min": [-0.25, 0.0, -0.1], "max": [0.2, 0.4, 0.1]}}
    assert not same_capture("espresso/m1", ref, "espresso-t/m1", rebuilt)
    assert pair_kind("espresso/m1", ref, "espresso-t/m1", rebuilt) == "same_model", "one product, two captures"
    prepared = {**ref, "frame": {"canonical": True, "source": "prep", "ambiguous": False}}
    assert not same_capture("espresso/m1", ref, "espresso-t/m1", prepared)
    assert not same_capture("espresso/m1", ref, "espresso-t/m1", {**ref, "bounds": {"min": [0, 0, 0]}}), "a box that cannot be read"
    # exports from before a key was written are compared by what they have
    old = {"source": "/x/espresso/m1"}
    assert same_capture("espresso/m1", ref, "espresso-t/m1", old) and same_capture("a", old, "b", dict(old))
    assert not same_capture("a", {"instance": "m1"}, "b", {"instance": "m1"}), "no capture folder: nothing to compare"
    assert not same_capture("a", {"source": ""}, "b", {"source": ""})
    # the bounds of an export are those of its splat, so two exports of one folder agree to the last digit
    assert canonical_decision(None, "object", True, ref, twin, pair_kind("espresso/m1", ref, "espresso-t/m1", twin)) == \
        (False, "reference frame not canonical")
    assert canonical_decision(None, "object", True, ref, rebuilt, pair_kind("espresso/m1", ref, "espresso-t/m1", rebuilt)) == \
        (False, "reference frame not canonical")


def test_canonical_decision_vocabulary():
    yes, no = {"frame": {"canonical": True}}, {"frame": {"canonical": False, "source": "prep"}}
    unsure = {"frame": {"canonical": True, "source": "prep", "ambiguous": True}}
    assert canonical_decision(None, "object", True, yes, yes) == (True, "both frames canonical")
    assert canonical_decision(None, "object", True, yes, None) == (False, "no target given")
    assert canonical_decision(None, "object", True, no, yes) == (False, "reference frame not canonical")
    assert canonical_decision(None, "object", True, yes, no) == (False, "target frame not canonical")
    assert canonical_decision(None, "world", True, yes, yes) == (False, "object_to_world is not rigid")
    assert canonical_decision(None, "object", False, yes, yes) == (False, "no depth map")
    assert canonical_decision(None, "object", True, unsure, yes) == (True, "both frames canonical, reference frame ambiguous")
    assert canonical_decision(None, "object", True, yes, unsure) == (True, "both frames canonical, target frame ambiguous")
    assert canonical_decision(None, "object", True, unsure, unsure) == (True, "both frames canonical, both frames ambiguous")
    assert canonical_decision(True, "object", True, no, None) == (True, "forced on")
    assert canonical_decision(False, "object", True, yes, yes) == (False, "forced off")
    assert canonical_decision(False, "world", False, no, None) == (False, "forced off")
    with pytest.raises(ValueError, match="object frame"):
        canonical_decision(True, "world", True, yes, yes)
    with pytest.raises(ValueError, match="depth map"):
        canonical_decision(True, "object", False, yes, yes)
    # an export from before the frame was recorded: asked through its capture folder, else not known to be canonical
    assert canonical_decision(None, "object", True, {"source": "/no/such/folder"}, yes) == (False, "reference frame not canonical")
    assert canonical_decision(None, "object", True, yes, {}) == (False, "target frame not canonical")
    # a machine against itself shares its frame, canonical or not; the checks before it and the request still count
    assert canonical_decision(None, "object", True, no, no, "same_machine") == (True, "same machine")
    assert canonical_decision(None, "object", True, yes, yes, "same_machine") == (True, "same machine")
    assert canonical_decision(None, "object", True, no, no, "same_model") == (False, "reference frame not canonical")
    assert canonical_decision(None, "object", True, yes, yes, "different_model") == (True, "both frames canonical")
    assert canonical_decision(None, "world", True, no, no, "same_machine") == (False, "object_to_world is not rigid")
    assert canonical_decision(None, "object", False, no, no, "same_machine") == (False, "no depth map")
    assert canonical_decision(None, "object", True, no, None, "same_machine") == (False, "no target given")
    assert canonical_decision(False, "object", True, no, no, "same_machine") == (False, "forced off")
    assert canonical_decision(True, "object", True, no, no, "same_machine") == (True, "forced on")


def test_plain_makes_numpy_json_safe():
    raw = {"i": np.int64(3), "f": np.float32(0.5), "b": np.bool_(True), "a": np.arange(3), "nan": float("nan"),
           "inf": np.float64("inf"), "nested": [(np.int32(1), {"p": Path("a/b")})], 7: None}
    plain = server._plain(raw)
    assert plain == {"i": 3, "f": 0.5, "b": True, "a": [0, 1, 2], "nan": None, "inf": None,
                     "nested": [[1, {"p": "a/b"}]], "7": None}
    assert type(plain["i"]) is int and type(plain["b"]) is bool and type(plain["f"]) is float
    json.dumps(plain, allow_nan=False)


# ----------------------------------------------------------------------------- 1. the frame the matching runs in
@pytest.mark.parametrize("yaw,tilt,shift", [(30.0, 0.0, [0.4, 0.0, -1.2]), (-50.0, 20.0, [-0.3, 0.8, 2.0])],
                         ids=["yaw-and-shift", "tilted-object"])
def test_matching_runs_in_the_object_frame(shared, frames, yaw, tilt, shift):
    """A target standing anywhere in the world gives the placements it gives in its own frame.

    The second pose tips the object over: its up axis is then not the world's, and only a matcher that works
    in the object frame (where up is +Y) can treat the two cases alike.
    """
    fr = frames[0]
    T, Ti = pose(yaw, tilt, shift)
    world_cam = Camera(fr.cam.width, fr.cam.height, fr.cam.fx, fr.cam.fy, fr.cam.cx, fr.cam.cy, fr.cam.w2c @ Ti, fr.cam.name)
    svc = service(shared.data, fr)
    own = run(svc, shared, fr, o2w=np.eye(4))
    bare = run(svc, shared, fr)  # no object_to_world: the camera is taken to be in the object frame
    moved = run(svc, shared, fr, o2w=T, cam=world_cam)
    assert own["frame"] == bare["frame"] == moved["frame"] == "object"
    assert own["canonical"] and moved["canonical"] and moved["canonical_reason"] == "both frames canonical"
    assert bare["placements"] == own["placements"]
    placed = others = 0
    for a, b in zip(own["placements"], moved["placements"]):
        assert (a["anchor_id"], a["source"], a["region"], a.get("error_class")) == \
               (b["anchor_id"], b["source"], b["region"], b.get("error_class"))
        assert a["confidence"] == pytest.approx(b["confidence"], abs=1e-6)
        assert a["xyz"] == a["xyz_object"], "with the identity the two frames are one"
        if b["xyz"] is None:
            assert a["xyz"] is None and b["xyz_object"] is None
            continue
        placed += 1
        assert np.allclose(b["xyz_object"], a["xyz_object"], atol=1e-6)
        assert np.allclose(b["xyz"], T[:3, :3] @ np.asarray(b["xyz_object"]) + T[:3, 3], atol=1e-9)
        # independent of the service: the world point lies on the ray of its pixel in the camera that was sent,
        # and the object point on the same ray of the camera in the object frame
        uv_w, z_w = project(world_cam, b["xyz"])
        uv_o, z_o = project(fr.cam, b["xyz_object"])
        assert np.allclose(uv_w, b["uv"], atol=1e-4) and np.allclose(uv_o, b["uv"], atol=1e-4)
        assert z_w == pytest.approx(z_o, abs=1e-6)
        if b["source"] == "match":  # a matched placement is a back-projected pixel: it sits at the depth map's depth
            assert z_w == pytest.approx(float(fr.depth[int(b["uv"][1]), int(b["uv"][0])]), abs=1e-5)
        assert a["true_rank"] == b["true_rank"]
        for ca, cb in zip(a["candidates"], b["candidates"]):
            assert (ca["xyz"] is None) == (cb["xyz"] is None)
            assert ca["part"] == cb["part"], "the part a candidate lies on is looked up in the object frame"
            others += cb["part"] is not None and not cb.get("placed")
            if cb["xyz"] is not None:
                assert np.allclose(cb["xyz_object"], ca["xyz_object"], atol=1e-6)
                assert np.allclose(cb["xyz"], T[:3, :3] @ np.asarray(cb["xyz_object"]) + T[:3, 3], atol=1e-9)
    assert placed >= 8 and any(p["source"] == "match" for p in moved["placements"])
    assert others >= 3, "alternatives that lie on a target part"


def test_a_pose_with_a_scale_keeps_the_cameras_frame(shared, frames):
    fr = frames[0]
    T = np.diag([1.5, 1.5, 1.5, 1.0])
    T[:3, 3] = [0.2, 0.0, -0.5]
    out = run(service(shared.data, fr), shared, fr, o2w=T)
    assert (out["frame"], out["canonical"], out["canonical_reason"]) == ("world", False, "object_to_world is not rigid")
    placed = [p for p in out["placements"] if p["xyz"] is not None]
    assert placed
    for p in placed:
        assert np.allclose(project(fr.cam, p["xyz"])[0], p["uv"], atol=1e-4), "xyz is in the frame of the camera sent"
        assert np.allclose(p["xyz_object"], (np.asarray(p["xyz"]) - T[:3, 3]) / 1.5, atol=1e-9)
    with pytest.raises(ValueError, match="object frame"):
        run(service(shared.data, fr), shared, fr, o2w=T, canonical=True)
    with pytest.raises(ValueError, match="singular"):
        run(service(shared.data, fr), shared, fr, o2w=np.diag([0.0, 0.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="last row must be 0 0 0 1"):
        run(service(shared.data, fr), shared, fr, o2w=np.zeros((4, 4)))
    just_past = np.eye(4)
    just_past[3, 3] = 1 + 2e-6
    with pytest.raises(ValueError, match=r"got 0 0 0 1\.000002$"):
        run(service(shared.data, fr), shared, fr, o2w=just_past)  # the message shows why it was refused


def test_scoring_in_the_world_frame_maps_everything_back_to_the_object(shared, frames):
    """A target shown at 1.2 times its size (a pose with a scale): the matching runs in the camera's world
    frame, and the positions and the points of the matched segment go back through the inverse pose before
    they are compared with the target's parts."""
    fr, s = frames[2], 1.2
    T, _ = pose(30, 0, [0.4, 0.0, -1.2])
    R, t = T[:3, :3], T[:3, 3]
    o2w = np.eye(4)
    o2w[:3, :3], o2w[:3, 3] = s * R, t
    # the camera that sees the scaled object exactly as fr.cam sees the object: x_cam' = s * x_cam
    w2c = np.eye(4)
    w2c[:3, :3] = fr.cam.w2c[:3, :3] @ R.T
    w2c[:3, 3] = s * fr.cam.w2c[:3, 3] - w2c[:3, :3] @ t
    world_cam = Camera(fr.cam.width, fr.cam.height, fr.cam.fx, fr.cam.fy, fr.cam.cx, fr.cam.cy, w2c, fr.cam.name)
    svc = service(shared.data, fr)
    out = run(svc, shared, fr, o2w=o2w, cam=world_cam, depth=fr.depth * s)
    own = run(svc, shared, fr, canonical=False)
    assert (out["frame"], out["canonical"]) == ("world", False)
    by_region = {(p["anchor_id"], p["region"]): p for p in own["placements"] if p["source"] == "match"}
    compared, purest = 0, 0.0
    for p in out["placements"]:
        if p["xyz"] is None:
            continue
        back = R.T @ (np.asarray(p["xyz"]) - t) / s  # the inverse pose, written out
        assert np.allclose(p["xyz_object"], back, atol=1e-9)
        assert np.allclose(project(fr.cam, p["xyz_object"])[0], p["uv"], atol=1e-3), "a point on the object as fr.cam sees it"
        q = by_region.get((p["anchor_id"], p["region"])) if p["source"] == "match" else None
        if q is None:
            continue
        compared += 1
        assert np.allclose(p["xyz_object"], q["xyz_object"], atol=1e-6)
        assert (p["landed_part"], p["error_class"], p["true_rank"]) == (q["landed_part"], q["error_class"], q["true_rank"])
        assert [c["part"] for c in p["candidates"]][0] == q["candidates"][0]["part"]
        for k in ("placement_purity", "placement_coverage", "placement_iou"):
            assert p[k] == pytest.approx(q[k], abs=0.02), k
        purest = max(purest, p["placement_purity"])
    assert compared >= 3 and purest > 0.9, "a matched segment whose points lie on the target part, in the object frame"


@pytest.mark.parametrize("method", ["dense", "hybrid"])
def test_dense_methods_run_in_the_object_frame(shared, frames, method):
    """Spot matching unprojects its pixels with the camera of the object frame too, and hybrid takes the
    geometric prediction (an object-frame point) as its search prior there."""
    fr = frames[1]
    T, Ti = pose(30, 0, [0.4, 0.0, -1.2])
    world_cam = Camera(fr.cam.width, fr.cam.height, fr.cam.fx, fr.cam.fy, fr.cam.cx, fr.cam.cy, fr.cam.w2c @ Ti, fr.cam.name)
    svc = service(shared.data)  # no segments: with hybrid every anchor is a fallback that dense matching re-places
    own = run(svc, shared, fr, method=method)
    moved = run(svc, shared, fr, o2w=T, cam=world_cam, method=method)
    assert moved["frame"] == "object" and moved["method"] == method and len(moved["placements"]) == len(own["placements"])
    for a, b in zip(own["placements"], moved["placements"]):
        assert a["source"] == b["source"] == "dense" and a["uv"] == b["uv"]
        assert a["confidence"] == pytest.approx(b["confidence"], abs=1e-6)
        assert np.allclose(b["xyz_object"], a["xyz_object"], atol=1e-6)
        assert np.allclose(b["xyz"], T[:3, :3] @ np.asarray(b["xyz_object"]) + T[:3, 3], atol=1e-9)
        # independent of the service: the object point is the placed pixel at the depth map's depth, seen from fr.cam
        uv, z = project(fr.cam, b["xyz_object"])
        assert np.allclose(uv, b["uv"], atol=1e-3)
        assert z == pytest.approx(float(fr.depth[int(b["uv"][1]), int(b["uv"][0])]), abs=1e-5)
        assert np.allclose(project(world_cam, b["xyz"])[0], b["uv"], atol=1e-3)
        assert (a["landed_part"], a["error_class"], a["true_rank"]) == (b["landed_part"], b["error_class"], b["true_rank"])
        assert [c["part"] for c in a["candidates"]] == [c["part"] for c in b["candidates"]]


def test_a_frame_without_depth_is_placed_in_the_image_only(shared, frames):
    """Without depth nothing is 3D: no canonical alignment, pixels only, and the server cannot score positions."""
    fr = frames[0]
    for method, svc in (("parts", service(shared.data, fr)), ("hybrid", service(shared.data, fr)), ("dense", service(shared.data))):
        out = run(svc, shared, fr, depth=None, method=method)
        assert out["frame"] == "object" and out["canonical"] is False
        assert out["canonical_reason"] == ("not used by method dense" if method == "dense" else "no depth map")
        placed = [p for p in out["placements"] if p["uv"] is not None]
        assert len(placed) >= 5
        for p in placed:
            assert p["xyz"] is None and p["xyz_object"] is None and p["error_class"] == "missing" and p["landed_part"] is None
            assert 0 <= p["uv"][0] <= fr.cam.width and 0 <= p["uv"][1] <= fr.cam.height
            first = p["candidates"][0]
            assert first["placed"] is True and first["uv"] == p["uv"] and first["xyz_object"] is None and first["part"] is None
            assert p["confirm_required"] is (p["source"] != "match" or p["confidence"] < THRESHOLD)
        json.dumps(out, allow_nan=False)


def test_sizes_that_disagree_are_refused(shared, frames):
    fr = frames[0]
    svc = service(shared.data, fr)
    small = fr.cam.resized(80, 60)
    with pytest.raises(ValueError, match="depth map"):
        run(svc, shared, fr, cam=small)
    with pytest.raises(ValueError, match="image"):
        run(svc, shared, fr, cam=small, depth=None, method="dense")
    bad = copy.deepcopy(shared.guidance)
    bad.pop("partmap")
    bad["anchors"][0]["part_id"] = 99
    with pytest.raises(ValueError, match="part 99"):
        run(svc, shared, fr, guidance=bad)


# ----------------------------------------------------------------------------- 2. the canonical decision
def test_canonical_decision_through_run(shared, frames):
    fr = frames[0]
    svc = service(shared.data)  # no segments: the canonical model is then the only source of a placement
    T, Ti = pose(30, 0, [0.4, 0.0, -1.2])
    cam = Camera(fr.cam.width, fr.cam.height, fr.cam.fx, fr.cam.fy, fr.cam.cx, fr.cam.cy, fr.cam.w2c @ Ti, "w")

    def decided(**kw):
        out = run(svc, shared, fr, o2w=T, cam=cam, **kw)
        return out["canonical"], out["canonical_reason"], {p["source"] for p in out["placements"]}

    assert decided() == (True, "both frames canonical", {"geometry"})
    assert decided(target=None) == (False, "no target given", {"none"})
    assert decided(target=None, canonical=True) == (True, "forced on", {"geometry"})
    assert decided(canonical=False) == (False, "forced off", {"none"})
    assert decided(depth=None) == (False, "no depth map", {"none"})
    with pytest.raises(ValueError, match="depth map"):
        decided(depth=None, canonical=True)


def test_canonical_needs_both_exports_to_say_so(world, frames):
    fr = frames[0]
    svc = service(world.data)
    says = lambda: (lambda o: (o["canonical"], o["canonical_reason"]))(run(svc, world, fr))  # noqa: E731
    assert says() == (True, "both frames canonical")
    edit_json(world.tgt_export, lambda js: js.update(frame={"canonical": False, "source": "prep"}))
    assert says() == (False, "target frame not canonical")
    edit_json(world.ref_export, lambda js: js.update(frame={"canonical": False, "source": "prep"}))
    assert says() == (False, "reference frame not canonical")
    assert (lambda o: (o["canonical"], o["canonical_reason"]))(run(svc, world, fr, canonical=True)) == (True, "forced on")
    edit_json(world.ref_export, lambda js: js.update(frame={"canonical": True, "source": "prep", "ambiguous": True}))
    edit_json(world.tgt_export, lambda js: js.update(frame={"canonical": True, "source": "prep"}))
    assert says() == (True, "both frames canonical, reference frame ambiguous")


def test_an_old_export_without_a_frame_is_asked_through_its_capture_folder(world, frames):
    fr = frames[0]
    svc = service(world.data)
    edit_json(world.ref_export, lambda js: js.pop("frame"))
    edit_json(world.tgt_export, lambda js: js.pop("frame"))
    out = run(svc, world, fr)
    assert (out["canonical"], out["canonical_reason"]) == (True, "both frames canonical"), "procedural capture folders"
    edit_json(world.tgt_export, lambda js: js.update(source=(world.root / "gone").as_posix()))
    out = run(svc, world, fr)
    assert (out["canonical"], out["canonical_reason"]) == (False, "target frame not canonical")


# ----------------------------------------------------------------------------- 3. a frame without any segment
def test_empty_frame_is_a_3d_frame(frames):
    fr = frames[0]
    dense = HandcraftedFeatures(device="cpu").dense(fr.image)
    empty = live_regions(no_segments(fr.image), dense, fr.cam, fr.depth, use_3d=True)
    assert len(empty) == 0 and empty.space == "3d" and empty.centroids.shape == (0, 3) and empty.points == []
    assert empty.centroids3d.shape == (0, 3) and empty.points3d == []
    assert as_3d_frame(empty) is empty, "nothing left for as_3d_frame to repair"
    assert live_regions(no_segments(fr.image), dense, fr.cam, fr.depth, use_3d=False).space == "2d"
    assert live_regions(no_segments(fr.image), dense, fr.cam, None, use_3d=True).space == "2d", "no depth: no 3D frame"
    assert live_regions(no_segments(fr.image), dense, None, fr.depth, use_3d=True).space == "2d"
    full = live_regions(relabel(fr.gt), dense, fr.cam, fr.depth, use_3d=True)
    assert len(full) > 3 and full.space == "3d" and full.centroids.shape == (len(full), 3)


def test_frame_without_segments_falls_back_to_the_canonical_positions(shared, frames):
    fr = frames[1]
    out = run(service(shared.data), shared, fr, o2w=np.eye(4))
    assert out["n_segments"] == 0 and out["canonical"] and out["model_source"] == "canonical" and out["n_inliers"] == 0
    assert np.allclose(out["model"]["M"], np.eye(3)) and np.allclose(out["model"]["t"], 0)
    assert out["fallback_hit_rate"] == MatchConfig().fallback_hit_rate
    assert len(out["placements"]) == len(shared.guidance["anchors"])
    for p, a in zip(out["placements"], shared.guidance["anchors"]):
        assert p["anchor_id"] == a["id"] and p["source"] == "geometry" and p["model_source"] == "canonical"
        assert np.allclose(p["xyz_object"], a["position"], atol=1e-4), "the authored position, read in the target's frame"
        assert p["confidence"] == out["fallback_hit_rate"] and p["p_not_visible"] == 1.0
        assert p["confirm_required"] is True
        assert len(p["candidates"]) == 1, "'not visible' cannot be drawn; the placement is the one entry"
        first = p["candidates"][0]
        assert first["placed"] is True and first["xyz_object"] == p["xyz_object"] and first["prob"] == p["confidence"]
        assert first["part"] == p["landed_part"]
    # without the canonical frame nothing can be said about a frame without segments
    off = run(service(shared.data), shared, fr, o2w=np.eye(4), canonical=False)
    assert off["model"] is None and off["model_source"] == "none"
    for p in off["placements"]:
        assert p["source"] == "none" and p["xyz"] is None and p["confidence"] == 0.0 and p["confirm_required"] is False
        assert p["candidates"] == [] and p["error_class"] == "missing" and p["true_rank"] is None
        assert p["true_position"] is not None and p["truth_source"] == "spot"


# ----------------------------------------------------------------------------- 4. candidates and the true rank
@pytest.fixture(scope="module")
def spots_on_parts(shared):
    """The target map, a marked spot that lies on its own part, and points on two other parts."""
    tm = TargetMap.load(shared.tgt_export)
    step, spot = next((k, s) for k, s in sorted(tm.spots.items()) if tm.landed(np.asarray(s["position"]), 0.02) == s["part_id"])
    target = spot["part_id"]
    others = []
    for pid, P in enumerate(tm.points):
        hit = next((x for x in P if pid != target and tm.landed(x, 0.02) == pid
                    and np.linalg.norm(x - np.asarray(spot["position"])) > 0.1), None)
        if hit is not None and not tm.truth.same_concept(target, pid):
            others.append((pid, hit.tolist()))
    assert len(others) >= 2
    anchor = {"id": "a1", "part_name": "no-such-part", "offset": [0, 0, 0], "content": {"step": step + 1}}
    return SimpleNamespace(tm=tm, anchor=anchor, target=target, spot=list(spot["position"]), other=others[0], third=others[1])


def cand(region, prob, xyz=None, uv=None):
    return {"region": region, "region_id": None if region < 0 else region + 1, "prob": prob, "uv": uv, "xyz": xyz}


def test_true_rank_of_a_fallback_counts_the_placement_first(spots_on_parts):
    """The matcher's first candidate is on the target part, but the fallback was put elsewhere: the display
    shows the fallback first, so the true part is the second thing a user is offered, not the first."""
    s = spots_on_parts
    cands = [cand(4, 0.55, s.spot, [50.0, 60.0]), cand(-1, 0.3), cand(2, 0.15, s.third[1], [10.0, 20.0])]
    pl = Placement("a1", 0, -1, None, [33.0, 44.0], s.other[1], 0.07, "geometry", cands, p_not_visible=0.3)
    rec = TransferService.placement_record(pl, s.anchor, None, s.tm, s.tm.task)
    assert [c.get("placed", False) for c in rec["candidates"]] == [True, False, False]
    assert [c["part"] for c in rec["candidates"]] == [s.other[0], s.target, s.third[0]]
    assert rec["candidates"][0]["xyz_object"] == rec["xyz_object"] == s.other[1] and rec["candidates"][0]["prob"] == 0.07
    assert rec["landed_part"] == s.other[0] and rec["target_part"] == s.target and rec["true_rank"] == 2
    assert rec["error_class"] in ("semantic", "gross") and rec["confirm_required"] is True
    assert rec["truth_source"] == "spot" and rec["true_position"] == s.spot
    assert [c["region"] for c in pl.candidates] == [4, -1, 2], "the placement itself keeps the matcher's order"
    # the same fallback when it did land on the target part
    hit = Placement("a1", 0, -1, None, [33.0, 44.0], s.spot, 0.07, "geometry",
                    [cand(4, 0.55, s.other[1], [50.0, 60.0]), cand(-1, 0.3)], p_not_visible=0.3)
    rec = TransferService.placement_record(hit, s.anchor, None, s.tm, s.tm.task)
    assert rec["true_rank"] == 1 and rec["landed_part"] == s.target and rec["error_class"] == "correct"
    assert rec["distance_m"] == pytest.approx(0.0, abs=1e-12) and rec["confirm_required"] is True


def test_true_rank_of_a_second_choice_match(spots_on_parts):
    """The one-to-one assignment gave the part its second-best segment, and that one is on the target part."""
    s = spots_on_parts
    cands = [cand(4, 0.55, s.other[1], [50.0, 60.0]), cand(2, 0.30, s.spot, [10.0, 20.0]), cand(-1, 0.15)]
    pl = Placement("a1", 0, 2, 3, [10.0, 20.0], s.spot, 0.30, "match", cands, p_not_visible=0.15)
    rec = TransferService.placement_record(pl, s.anchor, None, s.tm, s.tm.task)
    assert [(c["region"], c.get("placed", False), c["part"]) for c in rec["candidates"]] == \
           [(2, True, s.target), (4, False, s.other[0])]
    assert rec["true_rank"] == 1 and rec["landed_part"] == s.target and rec["error_class"] == "correct"
    # and the other way round: placed on the wrong part, the right one listed after it
    wrong = Placement("a1", 0, 4, 5, [50.0, 60.0], s.other[1], 0.55, "match", copy.deepcopy(cands), p_not_visible=0.15)
    rec = TransferService.placement_record(wrong, s.anchor, None, s.tm, s.tm.task)
    assert [c["region"] for c in rec["candidates"]] == [4, 2] and rec["true_rank"] == 2 and rec["landed_part"] == s.other[0]
    # nothing on the target part among what is shown
    lost = Placement("a1", 0, 4, 5, [50.0, 60.0], s.other[1], 0.55, "match", [cand(4, 0.55, s.other[1], [50.0, 60.0])])
    assert TransferService.placement_record(lost, s.anchor, None, s.tm, s.tm.task)["true_rank"] is None


def test_an_unplaced_anchor_has_no_true_rank(spots_on_parts):
    """Nothing was placed (no model, and the part got no segment), but the matcher's list still holds a region
    on the target part. No display is made of it, so it is not "the first thing the user is offered"."""
    s = spots_on_parts
    pl = Placement("a1", 0, -1, None, None, None, 0.0, "none",
                   [cand(4, 0.4, s.spot, [50.0, 60.0]), cand(-1, 0.6)], p_not_visible=0.6)
    rec = TransferService.placement_record(pl, s.anchor, None, s.tm, s.tm.task)
    assert (rec["source"], rec["xyz_object"], rec["error_class"], rec["confirm_required"]) == ("none", None, "missing", False)
    assert rec["target_part"] == s.target and rec["true_position"] == s.spot and rec["landed_part"] is None
    assert rec["true_rank"] is None
    assert [(c["part"], c.get("placed", False)) for c in rec["candidates"]] == [(s.target, False)], "listed, nothing pinned"


def test_candidates_of_a_response_are_in_display_order(shared, frames):
    seen = set()
    for fr in frames:
        for method, svc in (("parts", service(shared.data, fr)), ("hybrid", service(shared.data)), ("dense", service(shared.data))):
            out = run(svc, shared, fr, method=method)
            for p in out["placements"]:
                seen.add(p["source"])
                cands = p["candidates"]
                assert all(CONTRACT_CANDIDATE | {"part"} <= set(c) for c in cands)
                assert all(c["uv"] is not None or c["xyz"] is not None for c in cands), "entries without a position are left out"
                assert sum(bool(c.get("placed")) for c in cands) == (1 if p["uv"] is not None or p["xyz"] is not None else 0)
                if p["xyz"] is not None:
                    assert cands[0]["placed"] is True and cands[0]["xyz_object"] == p["xyz_object"] and cands[0]["uv"] == p["uv"]
                    assert cands[0]["part"] == p["landed_part"]
                if p["target_part"] is not None and p["xyz_object"] is not None:
                    assert (p["true_rank"] == 1) == (p["landed_part"] == p["target_part"])
                    on_target = [i + 1 for i, c in enumerate(cands) if c["part"] == p["target_part"]]
                    assert p["true_rank"] == (on_target[0] if on_target else None)
    assert {"match", "dense"} <= seen


# ----------------------------------------------------------------------------- 5. the confirm rule
def test_confirm_rule():
    assert server.confirm_threshold() == THRESHOLD == 0.6, "read from StudyConfig, the rule of study plans"
    at = dict(uv=[10.0, 20.0], xyz=[0.1, 0.2, 0.3])
    rule = lambda source, conf, **pos: TransferService.placement_record(  # noqa: E731
        Placement("a1", 0, 2 if source == "match" else -1, None, confidence=conf, source=source, **(pos or at)),
        {"id": "a1"})["confirm_required"]
    assert rule("match", 0.9) is False, "a confident match"
    assert rule("match", THRESHOLD) is False and rule("match", THRESHOLD - 0.01) is True, "a weak match"
    assert rule("geometry", 0.07) is True and rule("geometry", 0.95) is True, "a fallback is a guess whatever its number"
    assert rule("dense", 0.32) is True and rule("dense", 0.99) is True
    assert rule("none", 0.0, uv=None, xyz=None) is False, "nothing placed: nothing to confirm"
    assert rule("match", 0.2, uv=[10.0, 20.0], xyz=None) is True, "a pixel alone is a position"
    assert Placement("a", 0, 1, 2, [1.0, 2.0], None, 0.5, "match").needs_confirmation(0.4) is False
    assert Placement("a", 0, 1, 2, [1.0, 2.0], None, 0.5, "match").needs_confirmation(0.51) is True


def test_confirm_flags_of_a_response_follow_the_rule(shared, frames):
    for method, svc in (("parts", service(shared.data, frames[0])), ("hybrid", service(shared.data)), ("parts", service(shared.data))):
        out = run(svc, shared, frames[0], method=method)
        assert out["confirm_threshold"] == THRESHOLD
        for p in out["placements"]:
            has_position = p["uv"] is not None or p["xyz"] is not None
            assert p["confirm_required"] is (has_position and (p["source"] != "match" or p["confidence"] < THRESHOLD))


# ----------------------------------------------------------------------------- 6. truth from the marked spots
def offset_point(web: dict, anchor: dict) -> list:
    """The anchor's box offset on the target part of the same name, snapped to the part's exported points (by hand)."""
    part = next(p for p in web["parts"] if p["name"] == anchor["part_name"])
    q = np.asarray(part["box_center"]) + np.asarray(anchor["offset"]) * np.asarray(part["box_half"])
    P = np.asarray(web["points"][str(part["id"])])
    return P[int(np.argmin(((P - q) ** 2).sum(1)))].tolist()


def test_truth_is_the_marked_spot_when_the_tasks_agree(tiny_data, world, frames):
    fr = frames[0]
    marked = {a["step"]: a for a in load_json(tiny_data["target"] / "object.json")["anchors_gt"]}
    web = load_json(world.tgt_export)
    assert web["task"] == world.guidance["task"] and len(web["spots"]) == len(marked)
    out = run(service(world.data, fr), world, fr)
    for p, a in zip(out["placements"], world.guidance["anchors"]):
        spot = marked[a["content"]["step"] - 1]  # anchors count steps from 1, spots from 0
        assert spot["part"] == a["gt_part_name"]
        assert p["truth_source"] == "spot" and p["target_part"] == spot["part_id"]
        assert np.allclose(p["true_position"], spot["position"], atol=1e-9)
        if p["xyz_object"] is not None:
            d = float(np.linalg.norm(np.asarray(p["xyz_object"]) - np.asarray(spot["position"])))
            assert p["distance_m"] == pytest.approx(d, abs=1e-9)
            assert (p["error_class"] == "correct") == (p["landed_part"] == spot["part_id"] and d <= 0.03)
    # a step whose spot is not marked on this target falls back to the box offset on the part of the same name
    gone = world.guidance["anchors"][0]["content"]["step"] - 1
    edit_json(world.tgt_export, lambda js: js.update(spots=[s for s in js["spots"] if s["step"] != gone]))
    out = run(service(world.data, fr), world, fr)
    first, rest = out["placements"][0], out["placements"][1:]
    assert first["truth_source"] == "offset" and np.allclose(first["true_position"], offset_point(web, world.guidance["anchors"][0]))
    assert all(p["truth_source"] == "spot" for p in rest)


def test_truth_is_the_box_offset_when_the_tasks_differ(world, frames):
    fr = frames[0]
    web = load_json(world.tgt_export)
    names = {p["name"]: p["id"] for p in web["parts"]}
    other = dict(copy.deepcopy(world.guidance), task="another-task")
    old = {k: v for k, v in copy.deepcopy(world.guidance).items() if k != "task"}  # a package from before tasks were named
    for guidance in (other, old):
        out = run(service(world.data, fr), world, fr, guidance=guidance)
        assert len(out["placements"]) == len(guidance["anchors"])
        for p, a in zip(out["placements"], guidance["anchors"]):
            assert a["part_name"] in names, "the tiny reference's anchors are all on parts the target has too"
            assert p["truth_source"] == "offset" and p["target_part"] == names[a["part_name"]]
            assert np.allclose(p["true_position"], offset_point(web, a), atol=1e-9)
    # the box offset and the marked spot are different truths: here four steps sit on hinges the lifted map lacks
    spot_run = run(service(world.data, fr), world, fr)
    assert sum(a["target_part"] != b["target_part"] for a, b in zip(out["placements"], spot_run["placements"])) >= 4


def partly_labelled_target(tiny_data, w, keep: int = 3) -> tuple[Path, int]:
    """The target capture copied, one part's labels taken off (-1, as on a hand-annotated machine), and its
    export pointing at the copy with only ``keep`` points per part: the export's sample (at most 400 points
    per part on a real machine) is then far coarser than the labels, as it is on a real machine's body."""
    from cwar.io.ply import load_gaussians_ply, save_gaussians_ply

    tdir = w.root / "t1"
    shutil.copytree(tiny_data["target"], tdir)
    web = load_json(w.tgt_export)
    spot_parts = {s["part_id"] for s in web.get("spots") or []}
    g = load_gaussians_ply(tdir / "splat.ply")
    gp = g.extra["gt_part"].astype(np.int32)
    counts = np.bincount(gp[gp >= 0], minlength=len(web["parts"]))
    bare = int(max((i for i in range(len(counts)) if i not in spot_parts), key=lambda i: counts[i]))
    gp[gp == bare] = -1
    g.extra["gt_part"] = gp.astype(g.extra["gt_part"].dtype)
    save_gaussians_ply(tdir / "splat.ply", g)
    web["source"] = tdir.as_posix()
    web["points"] = {k: v[:keep] for k, v in web["points"].items()}
    dump_json(web, w.tgt_export, indent=None)
    return tdir, bare


def test_placements_are_scored_against_the_capture_labels_like_the_evaluation(tiny_data, world, frames):
    """The landed part and the error class are the evaluation's (CategoryEval._classify on target_truth), not
    the export sample's: every labelled Gaussian counts, and a placement on a surface without a label is
    'gross' with landed part -1 (UNLABELLED). Placements at 300 Gaussians of the capture, every step's anchor."""
    from cwar.evaluation.run import UNLABELLED, AnchorTruth, CategoryEval, EvalConfig, landed_3d, target_truth
    from cwar.pipeline import load_instance_gaussians

    tdir, _ = partly_labelled_target(tiny_data, world)
    svc = service(world.data, frames[0])
    tm, truth = svc.target_scoring(TGT)
    assert truth is not None and truth.unlabelled is not None
    ce = CategoryEval(None, "cabinet", EvalConfig(methods=("full",), masks="gt", features="handcrafted", device="cpu"),
                      svc.extractor, ref_dir=world.ref, target_dirs=[tdir])
    etruth = ce.target(tdir).truth
    for t in (truth, etruth):
        # as body on a real machine: the last part is next to every part. classify(target, -1) would then read
        # every unlabelled landing (-1) as that part, "semantic"; the evaluation calls it "gross"
        t.adjacency[-1, :] = t.adjacency[:, -1] = True
        np.fill_diagonal(t.adjacency, False)
    pts = np.concatenate([P for P in target_truth(tdir)[0].points if len(P)])
    g = load_instance_gaussians(tdir)
    rest = g.means[(g.extra["gt_part"] < 0) & (g.opacities() > 0.3)]
    rng = np.random.default_rng(1)
    xyzs = np.concatenate([pts[rng.choice(len(pts), 200)], rest[rng.choice(len(rest), 100)]])
    xyzs = xyzs + rng.normal(0, 0.004, xyzs.shape)
    task = world.guidance.get("task")
    differs = unlabelled = 0
    for k, x in enumerate(xyzs):
        a = world.guidance["anchors"][k % len(world.guidance["anchors"])]
        pl = Placement(a["id"], a["part_id"], -1, None, None, x.tolist(), 0.5, "geometry")
        rec = TransferService.placement_record(pl, a, None, tm, task, truth=truth)
        assert rec["truth_points"] == "capture"
        if rec["target_part"] is None:
            continue
        at = AnchorTruth(rec["target_part"], np.asarray(rec["true_position"]), np.zeros(2), True)
        _, _, c, dist = ce._classify(SimpleNamespace(uv=None, xyz=x.tolist()), at, None, None, None, etruth, 1.0)
        assert rec["error_class"] == c.error_class.value and rec["semantic_kind"] == c.semantic_kind, (k, rec, c)
        assert rec["landed_part"] == landed_3d(etruth, x, 0.02) and math.isclose(rec["distance_m"], dist)
        assert rec["candidates"][0]["part"] == rec["landed_part"], "the placed entry lies where the placement lies"
        if rec["landed_part"] == UNLABELLED:
            assert (rec["error_class"], rec["semantic_kind"]) == ("gross", None), rec
            unlabelled += truth.adjacent(rec["target_part"], truth.n - 1)
        old = TransferService.placement_record(pl, a, None, tm, task)
        assert old["truth_points"] == "export sample"
        differs += (old["landed_part"], old["error_class"]) != (rec["landed_part"], rec["error_class"])
    assert unlabelled >= 20, "placements on the part whose labels were taken off, for steps next to the last part"
    assert differs >= 50, "the export's sample alone scores many of these placements otherwise"
    # the overlap measures too: a matched segment made of the step's own labelled part is pure against the
    # labels; against the export's three points per part most of it lies near no sample at all
    a = world.guidance["anchors"][0]
    tpid = tm.anchor_truth(a, task)[0]
    seg = truth.points[tpid]
    pl = Placement(a["id"], a["part_id"], -1, None, None, seg[0].tolist(), 0.5, "geometry")
    rec = TransferService.placement_record(pl, a, None, tm, task, segment=seg, truth=truth)
    assert rec["placement_purity"] == 1.0 and rec["placement_coverage"] > 0.9, rec
    assert TransferService.part_overlap(seg, tm, tpid)["placement_purity"] < 0.5, "the export's sample would differ"
    # end to end: the response says what it was scored against, and agrees with the evaluation
    out = run(svc, world, frames[0])
    assert out["truth_points"] == "capture"
    for p in out["placements"]:
        assert p["truth_points"] == "capture"
        if p["xyz_object"] is not None and p["target_part"] is not None:
            at = AnchorTruth(p["target_part"], np.asarray(p["true_position"]), np.zeros(2), True)
            _, _, c, _ = ce._classify(SimpleNamespace(uv=None, xyz=p["xyz_object"]), at, None, None, None, etruth, 1.0)
            assert p["error_class"] == c.error_class.value and p["landed_part"] == landed_3d(etruth, p["xyz_object"],
                                                                                              0.02)


def test_scoring_falls_back_to_the_export_sample_and_says_so(tiny_data, world, frames):
    """Without the capture's labels (folder gone, a lifted export, labels naming other parts) the export's
    points stand in, and "truth_points" says "export sample"; labels edited later are read again."""
    from cwar.io.ply import load_gaussians_ply, save_gaussians_ply

    tdir, bare = partly_labelled_target(tiny_data, world, keep=10_000)
    svc = service(world.data, frames[0])
    assert run(svc, world, frames[0])["truth_points"] == "capture"
    assert svc.target_scoring(TGT)[1].unlabelled is not None
    g = load_gaussians_ply(tdir / "splat.ply")
    g.extra["gt_part"] = np.where(g.extra["gt_part"] < 0, bare, g.extra["gt_part"]).astype(g.extra["gt_part"].dtype)
    save_gaussians_ply(tdir / "splat.ply", g)
    assert svc.target_scoring(TGT)[1].unlabelled is None, "labels written after the first request are read again"
    meta = load_json(tdir / "object.json")
    meta["parts"][0]["name"] = "renamed"
    dump_json(meta, tdir / "object.json")
    assert svc.target_scoring(TGT)[1] is None, "labels that name other parts than the export cannot stand for it"
    assert run(svc, world, frames[0])["truth_points"] == "export sample"
    meta["parts"][0]["name"] = load_json(world.tgt_export)["parts"][0]["name"]
    dump_json(meta, tdir / "object.json")
    assert run(svc, world, frames[0])["truth_points"] == "capture", "the names agree again: each change below alone"
    web = load_json(world.tgt_export)
    for change in ({"source": (world.root / "gone").as_posix()}, {"role": "reference"}, {"source": None}):
        dump_json({**web, **change}, world.tgt_export, indent=None)
        out = run(service(world.data, frames[0]), world, frames[0])
        assert out["truth_points"] == "export sample", change
        assert all(p["truth_points"] == "export sample" for p in out["placements"])
    assert run(service(world.data, frames[0]), world, frames[0], target=None)["truth_points"] is None


def test_labels_beside_the_splat_are_read_again_when_they_change(tiny_data, world, frames):
    """A real capture keeps its labels in gt_part.npy beside the splat, not in it: a new labels file alone
    (splat.ply untouched) is read again, and the placements are scored against it."""
    from cwar.io.ply import load_gaussians_ply, save_gaussians_ply
    from cwar.pipeline import GT_PART_FILE

    tdir, bare = partly_labelled_target(tiny_data, world, keep=10_000)
    g = load_gaussians_ply(tdir / "splat.ply")
    gp = g.extra.pop("gt_part").astype(np.int32)
    save_gaussians_ply(tdir / "splat.ply", g)
    np.save(tdir / GT_PART_FILE, gp)
    svc = service(world.data, frames[0])
    assert svc.target_scoring(TGT)[1].unlabelled is not None, "the labels beside the splat, with one part taken off"
    np.save(tdir / GT_PART_FILE, np.where(gp < 0, bare, gp).astype(np.int32))
    assert svc.target_scoring(TGT)[1].unlabelled is None, "a new labels file alone is read again"
    assert run(svc, world, frames[0])["truth_points"] == "capture"


def test_a_step_without_spot_and_without_named_part_is_not_scored(world, frames):
    fr = frames[0]
    guidance = dict(copy.deepcopy(world.guidance), task="another-task")
    guidance["anchors"][0]["part_name"] = "part-the-target-does-not-have"
    guidance["anchors"][1]["part_name"] = ""  # an unnamed reference part has no counterpart by name
    out = run(service(world.data, fr), world, fr, guidance=guidance)
    for p in out["placements"][:2]:
        assert CONTRACT_SCORED <= set(p), "the scoring keys are always there with a target"
        assert all(p[k] is None for k in CONTRACT_SCORED), p
        assert all("part" in c for c in p["candidates"]), "candidates still say which part they lie on"
    assert all(p["truth_source"] == "offset" for p in out["placements"][2:])
    # without a target nothing is scored and no scoring key is sent
    bare = run(service(world.data, fr), world, fr, target=None)
    assert all(not (CONTRACT_SCORED & set(p)) and all("part" not in c for c in p["candidates"]) for p in bare["placements"])


def test_a_marked_spot_without_a_position_is_no_spot(world, frames):
    """The annotation tool gives a null position to a spot it could not confirm: the step is then not scored
    against a spot (the box offset on the part of the anchor's name stands in), and the request is answered."""
    fr = frames[0]
    web = load_json(world.tgt_export)
    a0, a1 = world.guidance["anchors"][:2]
    unconfirmed, unnamed = a0["content"]["step"] - 1, a1["content"]["step"] - 1
    assert unconfirmed != unnamed and {unconfirmed, unnamed} <= {s["step"] for s in web["spots"]}

    def blank(js):
        for s in js["spots"]:
            if s["step"] == unconfirmed:
                s["position"] = None
            if s["step"] == unnamed:
                s["part_id"] = None
    edit_json(world.tgt_export, blank)
    with client_for(world.data, fr) as client:
        r = post(client, fr, world.guidance["id"], target=TGT)
    assert r.status_code == 200, r.text
    out = r.json()["placements"]
    for p, a in zip(out[:2], (a0, a1)):
        assert p["truth_source"] == "offset" and np.allclose(p["true_position"], offset_point(web, a), atol=1e-9)
        assert p["target_part"] == next(q["id"] for q in web["parts"] if q["name"] == a["part_name"])
    assert all(p["truth_source"] == "spot" for p in out[2:])
    # and where the target has no part of the anchor's name either, the step is not scored at all
    guidance = copy.deepcopy(world.guidance)
    guidance["anchors"][0]["part_name"] = "a_part_the_target_lacks"
    first = run(service(world.data, fr), world, fr, guidance=guidance)["placements"][0]
    assert first["truth_source"] is None and first["target_part"] is None and first["error_class"] is None


def test_target_map_reads_spots_and_tolerates_bad_ones(shared):
    web = load_json(shared.tgt_export)
    tm = TargetMap(web)
    assert tm.task == "cabinet-doors" and sorted(tm.spots) == sorted(s["step"] for s in web["spots"])
    assert tm.spot(0)["part_id"] == web["spots"][0]["part_id"] and tm.spot(999) is None
    broken = dict(web, spots=[{"step": 0, "part_id": 999, "position": [0, 0, 0]}, {"step": 1, "part_id": 2, "position": None},
                              {"step": "2", "part_id": 2, "position": [0, 0, 0]}, {"step": 3, "part_id": 2, "position": [1, 2, 3]}])
    assert sorted(TargetMap(broken).spots) == [3], "a spot on a part the export does not have is no spot"
    plain = TargetMap({k: v for k, v in web.items() if k not in ("spots", "task")})
    assert plain.task is None and plain.spots == {}
    anchor = {"id": "a1", "part_name": web["parts"][2]["name"], "offset": [0, 0, 0], "content": {"step": 1}}
    assert plain.anchor_truth(anchor, "cabinet-doors")[2] == "offset"
    assert tm.anchor_truth(anchor, "cabinet-doors")[2] == "spot" and tm.anchor_truth(anchor, None)[2] == "offset"
    assert tm.anchor_truth(dict(anchor, content={}), "cabinet-doors")[2] == "offset"
    assert tm.anchor_truth({"id": "a1", "part_name": "", "offset": [0, 0, 0]}, None) == (None, None, None)


# ----------------------------------------------------------------------------- 7. stamps and stale caches
def test_an_export_from_another_part_map_is_refused(world, frames):
    fr = frames[0]
    with client_for(world.data, fr) as client:
        gid = world.guidance["id"]
        assert post(client, fr, gid, target=TGT).status_code == 200
        edit_json(world.ref_export, lambda js: js["partmap_stamp"].update(assignment="0" * 16))
        r = post(client, fr, gid, target=TGT)
        assert r.status_code == 409 and "another part map" in r.json()["detail"] and "xport" in r.json()["detail"]
        assert post(client, fr, gid, target=TGT).status_code == 409, "the refusal is not cached away"
        edit_json(world.ref_export, lambda js: js.pop("partmap_stamp"))
        assert post(client, fr, gid, target=TGT).status_code == 200, "an export without a stamp is accepted as before"


def test_a_package_from_another_part_map_is_refused(world, frames):
    fr = frames[0]
    with client_for(world.data, fr) as client:
        stale = copy.deepcopy(world.guidance)
        stale["partmap"]["parts"] += 1
        dump_json(dict(stale, id="stale"), world.data / "guidance" / "stale.json")
        r = post(client, fr, "stale", target=TGT)
        assert r.status_code == 409 and "remap_guidance" in r.json()["detail"] and "uthor" in r.json()["detail"]
        unstamped = {k: v for k, v in world.guidance.items() if k != "partmap"}
        dump_json(dict(unstamped, id="unstamped"), world.data / "guidance" / "unstamped.json")
        assert post(client, fr, "unstamped", target=TGT).status_code == 200, "a package without a stamp is accepted"
    with pytest.raises(HTTPException) as e:
        run(service(world.data, fr), world, fr, guidance=stale)
    assert e.value.status_code == 409


def test_a_changed_part_map_is_not_served_from_the_cache(world, frames):
    """A re-lifted or merged part map has other ids: the server must notice without a restart."""
    fr = frames[0]
    svc = service(world.data, fr)
    before = run(svc, world, fr)
    pm, regions = svc.reference(REF)
    assert svc.reference(REF)[0] is pm, "unchanged files: the cached reference"
    changed = PartMap.load(world.ref / "lifted")
    moved = np.nonzero(changed.gaussian_part == 0)[0][:5]
    changed.gaussian_part[moved] = -1  # as a second lift would: the same Gaussians, assigned differently
    changed.save(world.ref / "lifted")
    assert partmap_stamp(changed) != partmap_stamp(pm)
    with pytest.raises(HTTPException) as e:  # the export still names the old map
        run(svc, world, fr)
    assert e.value.status_code == 409 and "another part map" in e.value.detail
    export_web(world.ref, world.ref_export.parent, changed)
    with pytest.raises(HTTPException) as e:  # the export fits again, the steps do not
        run(svc, world, fr)
    assert e.value.status_code == 409 and "remap_guidance" in e.value.detail
    again = author_guidance(world.ref, changed, out=world.root / "g.json")
    after = run(svc, world, fr, guidance=again)
    new_pm, _ = svc.reference(REF)
    assert new_pm is not pm and partmap_stamp(new_pm) == partmap_stamp(changed)
    assert int((new_pm.gaussian_part == -1).sum()) == int((pm.gaussian_part == -1).sum()) + 5
    assert len(after["placements"]) == len(before["placements"])


def test_an_edited_target_export_is_read_again(world, frames):
    svc = service(world.data, frames[0])
    tm = svc.target(TGT)
    assert svc.target(TGT) is tm
    edit_json(world.tgt_export, lambda js: js["parts"][0].update(name="renamed_part"))
    assert svc.target(TGT) is not tm and svc.target(TGT).names[0] == "renamed_part"
    with pytest.raises(HTTPException) as e:
        svc.target("cabinet/nope")
    assert e.value.status_code == 404
    with pytest.raises(HTTPException) as e:
        svc.reference("../outside")
    assert e.value.status_code == 400


def test_signature_sees_a_change_of_time_or_of_size(tmp_path):
    """A cached input is stale when its file's modification time or its size changed; either alone is enough
    (a rewrite within one tick of the clock keeps the time, a copy with preserved times keeps it too)."""
    f = tmp_path / "partmap.json"
    assert server._signature([f]) == ((str(f), None, None),), "a missing file has a signature too"
    f.write_text("{}", encoding="utf-8")
    first = server._signature([f])
    assert first != ((str(f), None, None),) and server._signature([f]) == first
    st = f.stat()
    f.write_text('{"parts": []}', encoding="utf-8")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))  # the same time, another size
    assert f.stat().st_mtime_ns == st.st_mtime_ns and server._signature([f]) != first
    second = server._signature([f])
    f.write_text('{"parts": {}}', encoding="utf-8")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))  # the same size, another time
    assert f.stat().st_size == second[0][2] and server._signature([f]) != second


def test_changed_training_views_or_splat_rebuild_the_reference_and_its_spots(world, frames, monkeypatch):
    """The pooled spot descriptors are made from the reference's training views. When those change, the
    descriptors kept in memory are dropped with the reference, so that the next transfer asks for them again
    (``cached_spot_descriptors`` then decides whether its file still fits)."""
    import cwar.transfer.dense as dense_module

    calls = []
    real = dense_module.cached_spot_descriptors
    monkeypatch.setattr(dense_module, "cached_spot_descriptors", lambda *a, **k: calls.append(k.get("key")) or real(*a, **k))
    svc = service(world.data)
    run(svc, world, frames[0], method="dense")
    run(svc, world, frames[1], method="dense")
    pm = svc.reference(REF)[0]
    assert len(calls) == 1

    def touch(path: Path) -> None:
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 3_000_000_000))

    touch(world.ref / "train" / "cameras.json")
    run(svc, world, frames[0], method="dense")
    assert len(calls) == 2, "the training views changed: the spots are asked for again"
    again = svc.reference(REF)[0]
    assert again is not pm and svc.reference(REF)[0] is again
    touch(world.ref / "splat.ply")
    assert svc.reference(REF)[0] is not again, "another splat: the reference regions are rebuilt"
    newest = svc.reference(REF)[0]
    edit_json(world.ref_export, lambda js: js.update(model="Maker 9"))
    assert svc.reference(REF)[0] is not newest and svc._reference(REF).web["model"] == "Maker 9", "the export is one of its files"


def test_an_export_that_cannot_be_read_is_the_servers_fault(world, frames):
    """A half-written partmap.json is a JSON error, which is a ValueError: it must not come back as a 400
    ("your request is wrong"). The answer names the file, and the next request reads the repaired one."""
    fr, gid = frames[0], world.guidance["id"]
    with client_for(world.data, fr) as client:
        assert post(client, fr, gid, target=TGT).status_code == 200
        for export in (world.ref_export, world.tgt_export):
            whole = export.read_text(encoding="utf-8")
            for broken in (whole[: len(whole) // 2], "[1, 2]", ""):
                export.write_text(broken, encoding="utf-8")
                r = post(client, fr, gid, target=TGT)
                assert r.status_code == 500, (export.name, broken[:10], r.status_code)
                assert "cannot be read" in r.json()["detail"] and export.as_posix() in r.json()["detail"]
            export.write_text(whole, encoding="utf-8")
            assert post(client, fr, gid, target=TGT).status_code == 200, "repaired: read again without a restart"


def test_a_package_the_transfer_cannot_read_is_a_bad_request(world, frames):
    fr = frames[0]
    good = world.guidance
    packages = {"none": {k: v for k, v in good.items() if k != "anchors"}, "text": dict(good, anchors="a1"),
                "noid": dict(good, anchors=[{k: v for k, v in good["anchors"][0].items() if k != "id"}]),
                "nopart": dict(good, anchors=[dict(good["anchors"][0], part_id=None)] + good["anchors"][1:]),
                "far": dict(good, anchors=[dict(good["anchors"][0], part_id=999)]),
                "nooffset": dict(good, anchors=[{k: v for k, v in good["anchors"][0].items() if k != "offset"}])}
    with client_for(world.data, fr) as client:
        for name, package in packages.items():
            dump_json(dict(package, id=name), world.data / "guidance" / f"{name}.json")
            r = post(client, fr, name, target=TGT)
            assert r.status_code == 400, (name, r.status_code, r.text[:200])
        assert "anchors" in post(client, fr, "none", target=TGT).json()["detail"]
        assert "part 999" in post(client, fr, "far", target=TGT).json()["detail"]
        assert "integer part_id" in post(client, fr, "nopart", target=TGT).json()["detail"]
        # spot matching places by the authored position alone: a part id is not needed for it
        r = post(client, fr, "nopart", target=TGT, method="dense")
        assert r.status_code == 200 and len(r.json()["placements"]) == len(good["anchors"])
        assert post(client, fr, "none", target=TGT, method="dense").status_code == 400
    with pytest.raises(ValueError, match="anchors"):
        run(service(world.data, fr), world, fr, guidance=packages["none"])


# ----------------------------------------------------------------------------- 8. methods, through the endpoint
def test_hybrid_and_dense_through_the_endpoint(shared, frames, monkeypatch):
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr, gid = frames[0], shared.guidance["id"]
    n = len(shared.guidance["anchors"])
    with client_for(shared.data, fr) as client:
        r = post(client, fr, gid, target=TGT, method="hybrid")
        assert r.status_code == 200, r.text
        hybrid = r.json()
        assert hybrid["method"] == "hybrid" and len(hybrid["placements"]) == n and hybrid["n_segments"] > 3
        assert {p["source"] for p in hybrid["placements"]} <= {"match", "dense", "geometry", "none"}
        parts = post(client, fr, gid, target=TGT).json()
        assert parts["method"] == "parts"
        for h, p in zip(hybrid["placements"], parts["placements"]):
            if p["source"] == "match":
                assert h == p, "a matched anchor keeps its part placement"
            else:
                assert h["source"] in ("dense", p["source"])

        r = post(client, fr, gid, target=TGT, method="dense")
        assert r.status_code == 200, r.text
        dense = r.json()
        assert CONTRACT_TOP <= set(dense) and dense["method"] == "dense"
        assert all(dense[k] is None for k in ("n_segments", "n_inliers", "model", "model_source", "support",
                                               "chance_support", "fallback_hit_rate")), "nothing was segmented or matched"
        assert (dense["canonical"], dense["canonical_reason"]) == (False, "not used by method dense")
        assert len(dense["placements"]) == n
        for p in dense["placements"]:
            assert p["source"] == "dense" and p["region"] == -1 and p["confirm_required"] is True
            assert 0 < p["confidence"] <= DenseConfig().max_confidence + 1e-9
            assert {"similarity", "peak_share", "raw_confidence"} <= set(p) and p["similarity"] is not None
            assert p["candidates"][0]["placed"] is True and p["candidates"][0]["xyz_object"] == p["xyz_object"]
            assert CONTRACT_SCORED <= set(p) and p["error_class"] in ("correct", "geometric", "semantic", "gross")

        r = post(client, fr, gid, target=TGT, method="sparse")
        assert r.status_code == 400 and "unknown transfer method" in r.json()["detail"]
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", "dense")
        assert post(client, fr, gid, target=TGT, method=None).json()["method"] == "dense", "the environment sets the default"
        assert post(client, fr, gid, target=TGT, method="parts").json()["method"] == "parts"
    assert list((shared.ref / "spots").glob("*.npz")), "the pooled descriptors are kept next to lifted/"


def test_hybrid_replaces_fallbacks_by_dense_matches(shared, frames):
    """No segment at all: every anchor is a canonical fallback, and hybrid re-places each by its spot's look."""
    fr = frames[1]
    with client_for(shared.data) as client:
        r = post(client, fr, shared.guidance["id"], target=TGT, method="hybrid")
        assert r.status_code == 200, r.text
        out = r.json()
    assert out["n_segments"] == 0 and out["model_source"] == "canonical" and out["canonical"]
    geometry = run(service(shared.data), shared, fr, method="parts")
    moved = 0
    for p, g, a in zip(out["placements"], geometry["placements"], shared.guidance["anchors"]):
        assert g["source"] == "geometry"
        assert p["source"] == "dense" and p["region"] == -1 and p["confirm_required"] is True
        assert p["p_not_visible"] == 1.0 and p["model_source"] == "canonical", "what the matcher said about the part is kept"
        assert p["ref_part"] == g["ref_part"]
        assert 0 < p["confidence"] <= DenseConfig().max_confidence + 1e-9 and p["similarity"] is not None
        assert p["candidates"][0]["placed"] is True
        assert float(fr.depth[int(p["uv"][1]), int(p["uv"][0])]) > 0, "a dense placement lands where the frame has depth"
        moved += p["uv"] != g["uv"]
    assert moved, "dense matching chose its own pixels"


def test_spot_descriptors_are_pooled_once_per_package(shared, frames, monkeypatch):
    import cwar.transfer.dense as dense_module

    calls = []
    real = dense_module.cached_spot_descriptors
    monkeypatch.setattr(dense_module, "cached_spot_descriptors", lambda *a, **k: calls.append(k.get("key")) or real(*a, **k))
    svc = service(shared.data)
    run(svc, shared, frames[0], method="dense")
    run(svc, shared, frames[1], method="hybrid")
    assert calls == [shared.guidance["id"]], "memoised per reference, package and anchors"
    moved = copy.deepcopy(shared.guidance)
    moved["anchors"][0]["position"][0] += 0.01
    run(svc, shared, frames[0], method="dense", guidance=moved)
    assert len(calls) == 2, "re-authored anchors are pooled again"
    run(svc, shared, frames[0], method="parts")
    assert len(calls) == 2, "method parts needs no spot descriptors"


def test_dense_without_training_views_is_a_clear_error(world, frames):
    shutil.rmtree(world.ref / "train")
    with pytest.raises(HTTPException) as e:
        run(service(world.data), world, frames[0], method="dense")
    assert e.value.status_code == 400 and "training views" in e.value.detail
    assert run(service(world.data, frames[0]), world, frames[0], method="parts")["method"] == "parts"


# ----------------------------------------------------------------------------- 8b. the method nobody chose
def how(out: dict) -> tuple:
    """What a response says about its method: what ran, what was asked for, who chose, and the kind of the pair."""
    return out["method"], out["method_requested"], out["method_source"], out["calibration"]["pair_kind"]


def test_the_default_method_follows_the_kind_of_the_pair(world, frames, monkeypatch):
    """No method asked for and no CWAR_TRANSFER_METHOD: hybrid on a different model (and without a target, which
    counts as one), the part matcher on the same machine and on the same model."""
    import cwar.transfer.dense as dense_module

    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    pooled = []
    real = dense_module.cached_spot_descriptors
    monkeypatch.setattr(dense_module, "cached_spot_descriptors", lambda *a, **k: pooled.append(k.get("key")) or real(*a, **k))
    fr = frames[0]
    svc = service(world.data, fr)

    same = run(svc, world, fr, target=REF, method=None)  # the reference as its own target
    assert how(same) == ("parts", None, "pair_kind", "same_machine") and same["method_fallback"] is None
    assert same["placements"] == run(svc, world, fr, target=REF)["placements"], "what the part matcher gives when asked for"
    assert not pooled, "the part matcher needs no spot descriptors"

    other = run(svc, world, fr, method=None)  # two procedural instances carry no product model
    assert how(other) == ("hybrid", None, "pair_kind", "different_model") and other["method_fallback"] is None
    asked = run(svc, world, fr, method="hybrid")
    assert how(asked) == ("hybrid", "hybrid", "request", "different_model")
    assert other["placements"] == asked["placements"] and other["calibration"] == asked["calibration"]
    assert pooled == [world.guidance["id"]]
    bare = run(svc, world, fr, target=None, method=None)
    assert how(bare) == ("hybrid", None, "pair_kind", "different_model"), "without a target: the cautious kind"

    edit_json(world.ref_export, lambda js: js.update(model="Maker 123"))
    edit_json(world.tgt_export, lambda js: js.update(model="Maker 123"))
    twin = run(svc, world, fr, method=None)
    assert how(twin) == ("parts", None, "pair_kind", "same_model") and twin["method_fallback"] is None
    assert twin["n_segments"] > 3 and {p["source"] for p in twin["placements"]} <= {"match", "geometry", "none"}
    for out in (same, other, bare, twin):
        json.dumps(out, allow_nan=False)


def test_the_default_on_a_frame_without_depth_is_hybrid_in_the_image(shared, frames, monkeypatch):
    """The headset sends no depth. On a different model the default is hybrid there too: an anchor the part
    matcher left to its geometric guess is placed by spot matching in the image, and nothing is placed in 3D."""
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr = frames[0]
    svc = service(shared.data, fr)
    out = run(svc, shared, fr, depth=None, method=None)
    assert how(out) == ("hybrid", None, "pair_kind", "different_model") and out["method_fallback"] is None
    assert (out["canonical"], out["canonical_reason"]) == (False, "no depth map")
    assert out["placements"] == run(svc, shared, fr, depth=None, method="hybrid")["placements"]
    parts = run(svc, shared, fr, depth=None, method="parts")["placements"]
    for p, q in zip(out["placements"], parts):
        assert p["uv"] is not None and p["xyz"] is None and p["xyz_object"] is None and p["error_class"] == "missing"
        if q["source"] == "match":
            assert p == q, "a matched anchor keeps its part placement"
        else:
            assert p["source"] in ("dense", q["source"])
    assert {"match", "dense"} <= {p["source"] for p in out["placements"]} and "geometry" in {q["source"] for q in parts}
    json.dumps(out, allow_nan=False)


def test_a_request_and_the_environment_win_over_the_kind_of_the_pair(shared, frames, monkeypatch):
    """Through the endpoint, as the runtime calls it: a method field wins, then CWAR_TRANSFER_METHOD, and only then
    the kind of the pair. The response tells the three apart, which is what a live step logs."""
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr, gid = frames[0], shared.guidance["id"]
    with client_for(shared.data, fr) as client:
        said = lambda **form: how(post(client, fr, gid, **form).json())  # noqa: E731
        assert said(target=TGT, method=None) == ("hybrid", None, "pair_kind", "different_model")
        assert said(target=REF, method=None) == ("parts", None, "pair_kind", "same_machine")
        # a request wins over the kind of the pair, both ways
        assert said(target=TGT, method="parts") == ("parts", "parts", "request", "different_model")
        assert said(target=REF, method="Hybrid") == ("hybrid", "hybrid", "request", "same_machine")
        assert said(target=TGT, method="dense") == ("dense", "dense", "request", "different_model")
        # the environment variable wins over the kind of the pair, both ways, and a request wins over it
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", "parts")
        assert said(target=TGT, method=None) == ("parts", None, "environment", "different_model")
        assert said(target=TGT, method="hybrid") == ("hybrid", "hybrid", "request", "different_model")
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", "hybrid")
        assert said(target=REF, method=None) == ("hybrid", None, "environment", "same_machine")
        assert said(target=REF, method="parts") == ("parts", "parts", "request", "same_machine")
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", "nope")
        r = post(client, fr, gid, target=TGT, method=None)
        assert r.status_code == 400 and "unknown transfer method" in r.json()["detail"]
        # nothing fell back in any of these
        monkeypatch.delenv("CWAR_TRANSFER_METHOD")
        assert all(post(client, fr, gid, target=TGT, method=m).json()["method_fallback"] is None for m in (None, "parts", "hybrid"))


def test_default_hybrid_falls_back_to_the_part_matcher_when_it_cannot_run(world, frames, monkeypatch, caplog):
    """The reference has no training views, so no spot descriptors can be pooled. Hybrid as the default of the
    pair's kind must not fail the step: the part matcher runs and the response says so. Hybrid that was asked
    for, by the request or by the environment, is refused as before."""
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    # a calibration as the pair evaluation writes it for the part matcher: its show threshold is not hybrid's
    dump_json(calibration(show_method="full"), world.data / "calibration" / "transfer.json")
    shutil.rmtree(world.ref / "train")
    fr = frames[0]
    svc = service(world.data, fr)
    with caplog.at_level(logging.WARNING, logger="cwar"):
        out = run(svc, world, fr, method=None)
    assert how(out) == ("parts", None, "pair_kind", "different_model")
    why = out["method_fallback"]
    assert one_line(why, "hybrid, the default for a different_model pair, could not run", "no training views",
                    world.ref.as_posix(), "parts ran instead")
    assert f"transfer on reference {REF}: {why}" in [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    asked = run(svc, world, fr, method="parts")
    assert asked["method_fallback"] is None and asked["method_source"] == "request"
    assert out["placements"] == asked["placements"] and out["n_segments"] == asked["n_segments"] > 3
    assert out["calibration"] == asked["calibration"] and out["calibration"]["source"]["show_threshold"] != "other method", \
        "the calibration is looked up for the method that ran"
    json.dumps(out, allow_nan=False)
    assert run(svc, world, fr, target=REF, method=None)["method_fallback"] is None, "the part matcher by default: nothing fell back"

    with pytest.raises(HTTPException) as e:
        run(svc, world, fr, method="hybrid")
    assert e.value.status_code == 400 and "training views" in e.value.detail
    monkeypatch.setenv("CWAR_TRANSFER_METHOD", "hybrid")
    with pytest.raises(HTTPException) as e:
        run(svc, world, fr, method=None)
    assert e.value.status_code == 400 and "training views" in e.value.detail, "the environment asked for hybrid"
    monkeypatch.delenv("CWAR_TRANSFER_METHOD")
    with client_for(world.data, fr) as client:  # the step of a live block: answered, not failed
        r = post(client, fr, world.guidance["id"], target=TGT, method=None)
        assert r.status_code == 200 and r.json()["method"] == "parts" and r.json()["method_fallback"] == why
        assert post(client, fr, world.guidance["id"], target=TGT, method="hybrid").status_code == 400


def test_default_hybrid_falls_back_on_any_failure_to_build_the_spots(shared, frames, monkeypatch, caplog):
    """Whatever stops the pooling (here an error from inside it), and an image of another size than the camera
    in a request without depth, which only the part matcher takes."""
    import cwar.transfer.dense as dense_module

    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr = frames[0]

    def broken(*a, **k):
        raise RuntimeError("out of memory while pooling")

    with monkeypatch.context() as m:
        m.setattr(dense_module, "cached_spot_descriptors", broken)
        svc = service(shared.data, fr)  # a service of its own: nothing pooled is remembered
        out = run(svc, shared, fr, method=None)
        assert how(out) == ("parts", None, "pair_kind", "different_model")
        assert one_line(out["method_fallback"], "could not run (RuntimeError: out of memory while pooling); parts ran instead")
        with pytest.raises(RuntimeError, match="out of memory"):
            run(svc, shared, fr, method="hybrid")
        m.setenv("CWAR_TRANSFER_METHOD", "dense")
        with pytest.raises(RuntimeError, match="out of memory"):
            run(svc, shared, fr, method=None)
    svc = service(shared.data, fr)
    with monkeypatch.context() as m:
        m.setattr(svc, "spot_descriptors", broken)
        assert run(svc, shared, fr, method=None)["method"] == "parts"
    assert how(run(svc, shared, fr, method=None))[0] == "hybrid", "the next step tries again: a failure is not remembered"

    small = fr.cam.resized(80, 60)
    with caplog.at_level(logging.WARNING, logger="cwar"):
        out = run(svc, shared, fr, cam=small, depth=None, method=None)
    assert how(out) == ("parts", None, "pair_kind", "different_model")
    assert one_line(out["method_fallback"], "could not run (the image is (120, 160), the camera is (60, 80) (height, width)); "
                                            "parts ran instead")
    assert out["method_fallback"] in caplog.text
    assert out["placements"] == run(svc, shared, fr, cam=small, depth=None, method="parts")["placements"]
    with pytest.raises(ValueError, match="the image is"):
        run(svc, shared, fr, cam=small, depth=None, method="hybrid")
    with pytest.raises(ValueError, match="depth map"):
        run(svc, shared, fr, cam=small, method=None)  # a depth map of another size is refused for every method


def test_a_method_of_blanks_is_refused_as_before(shared, frames, monkeypatch):
    """A method of blanks names no method. It was refused before the default followed the kind of the pair
    ("unknown transfer method ''") and still is: it must not run the default and come back as a request for ""
    that the kind of the pair chose. Only no method at all (None, "", no form field) asks for the default, and
    "method_requested" is then null: a log tells a default from a request by that."""
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr, gid = frames[0], shared.guidance["id"]
    svc = service(shared.data, fr)
    for blank in ("  ", "\t"):
        with pytest.raises(ValueError, match="unknown transfer method ''"):
            run(svc, shared, fr, method=blank)
    with pytest.raises(ValueError, match="unknown transfer method '3'"):
        run(svc, shared, fr, method=3)
    assert how(run(svc, shared, fr, method="")) == ("hybrid", None, "pair_kind", "different_model")
    assert how(run(svc, shared, fr, method=" Parts ")) == ("parts", "parts", "request", "different_model")
    with client_for(shared.data, fr) as client:
        for env in (None, "parts"):  # the request is read first, as before: the environment does not rescue it
            if env:
                monkeypatch.setenv("CWAR_TRANSFER_METHOD", env)
            r = post(client, fr, gid, target=TGT, method=" ")
            assert r.status_code == 400 and "unknown transfer method ''" in r.json()["detail"], r.text
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", " ")  # blanks in the environment were refused before too
        r = post(client, fr, gid, target=TGT, method=None)
        assert r.status_code == 400 and "unknown transfer method ''" in r.json()["detail"], r.text
        monkeypatch.setenv("CWAR_TRANSFER_METHOD", " Hybrid ")
        assert how(post(client, fr, gid, target=REF, method=None).json()) == ("hybrid", None, "environment", "same_machine")


def test_the_fallback_is_one_line_whatever_the_error_says(shared, frames, monkeypatch, caplog):
    """An error with line breaks (a CUDA error has three lines) still gives one line, in the response and in the
    server's log."""
    import cwar.transfer.dense as dense_module

    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr = frames[0]

    def broken(*a, **k):
        raise RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported.\n"
                           "  For debugging consider passing CUDA_LAUNCH_BLOCKING=1\r\n")

    monkeypatch.setattr(dense_module, "cached_spot_descriptors", broken)
    with caplog.at_level(logging.WARNING, logger="cwar"):
        out = run(service(shared.data, fr), shared, fr, method=None)
    assert how(out) == ("parts", None, "pair_kind", "different_model")
    assert out["method_fallback"] == (
        "hybrid, the default for a different_model pair, could not run (RuntimeError: CUDA error: out of memory "
        "CUDA kernel errors might be asynchronously reported. For debugging consider passing CUDA_LAUNCH_BLOCKING=1); "
        "parts ran instead")
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "could not run" in r.getMessage()]
    assert said == [f"transfer on reference {REF}: {out['method_fallback']}"] and one_line(said[0])


# ----------------------------------------------------------------------------- 9. the calibration file
def calibration(**kw) -> dict:
    base = {"format": "cw-transfer-calibration", "version": 1, "matcher": "full", "temperature": 0.1, "null_frac": 0.5,
            "fallback_hit_rate": {"pooled": 0.2, "same_machine": 0.6, "same_model": None, "different_model": 0.11},
            "dense_max_confidence": {"pooled": 0.25, "same_machine": 0.5},
            "show_threshold": {"pooled": {"threshold": 0.4, "precision": 0.8, "coverage": 0.5}, "different_model": None},
            "counts": {"fallback": {"pooled": 300}}, "insufficient": ["fallback_hit_rate.same_model", "temperature",
                                                                       "dense_max_confidence.same_machine",
                                                                       "fallback_hit_rate.same_machine"],
            "created_from": {"note": "test"}}
    base.update(kw)
    return base


def test_calibration_lookup_rule():
    table = {"pooled": 0.2, "same_model": None, "different_model": 0.11}
    assert calibration_lookup(table, "different_model") == (0.11, "different_model")
    assert calibration_lookup(table, "same_model") == (0.2, "pooled"), "null falls back to pooled"
    assert calibration_lookup(table, "same_machine") == (0.2, "pooled"), "a missing key falls back to pooled"
    assert calibration_lookup({"pooled": None}, "same_model") == (None, "default")
    assert calibration_lookup(None, "same_model") == (None, "default") and calibration_lookup({}, "x") == (None, "default")
    values = parse_calibration(calibration())
    m, d, rep = calibrated_configs(values, "different_model")
    assert (m.temperature, m.null_frac, m.fallback_hit_rate, d.max_confidence) == (0.1, 0.5, 0.11, 0.25)
    assert rep["source"] == {"temperature": "file", "null_frac": "file", "fallback_hit_rate": "different_model",
                             "dense_max_confidence": "pooled", "show_threshold": "pooled"}
    assert rep["show_threshold"] == {"threshold": 0.4, "precision": 0.8, "coverage": 0.5} and rep["insufficient"] == ["temperature"]
    m, d, rep = calibrated_configs(values, "same_model")
    assert m.fallback_hit_rate == 0.2 and rep["source"]["fallback_hit_rate"] == "pooled"
    assert rep["insufficient"] == ["fallback_hit_rate.same_model", "temperature"], "why the pooled value stands in"
    m, d, rep = calibrated_configs(values, "same_machine")
    assert (m.fallback_hit_rate, d.max_confidence) == (0.6, 0.5)
    assert rep["insufficient"] == ["temperature", "dense_max_confidence.same_machine", "fallback_hit_rate.same_machine"]
    base_m, base_d = MatchConfig(chance_margin=0.0, fallback_hit_rate=0.3), DenseConfig(max_confidence=0.13, score="max")
    m, d, rep = calibrated_configs(None, "same_model", base_m, base_d)
    assert (m.chance_margin, m.fallback_hit_rate, m.temperature, d.max_confidence, d.score) == (0.0, 0.3, 0.06, 0.13, "max")
    assert set(rep["source"].values()) == {"default"} and rep["insufficient"] == [] and rep["show_threshold"] is None
    m, d, _ = calibrated_configs(values, "different_model", base_m, base_d)
    assert (m.chance_margin, m.fallback_hit_rate, d.max_confidence, d.score) == (0.0, 0.11, 0.25, "max")
    assert (base_m.fallback_hit_rate, base_d.max_confidence) == (0.3, 0.13), "the service's own configurations are not changed"


@pytest.mark.parametrize("bad", [
    [], {"format": "nope"}, calibration(version=2), calibration(temperature="hot"), calibration(temperature=0),
    calibration(temperature=True), calibration(null_frac=float("inf")), calibration(fallback_hit_rate=[0.1]),
    calibration(fallback_hit_rate={"pooled": 1.5}), calibration(dense_max_confidence={"pooled": -0.1}),
    calibration(dense_max_confidence={"pooled": "0.3"}), calibration(show_threshold={"pooled": 0.4}),
    calibration(show_threshold={"pooled": {"precision": 0.8}}), calibration(insufficient="temperature")])
def test_malformed_calibration_is_refused_as_a_whole(bad):
    with pytest.raises(ValueError):
        parse_calibration(bad)


def test_calibration_values_at_the_edges():
    """A hit rate of 0 is a measurement, not a mistake; a nan from the fitting code means "no value", like null."""
    values = parse_calibration(calibration(temperature=float("nan"), fallback_hit_rate={"pooled": 0, "same_model": float("nan")},
                                           dense_max_confidence={"different_model": 0.0, "pooled": 1}))
    assert values["temperature"] is None and values["fallback_hit_rate"] == {"pooled": 0.0, "same_model": None}
    m, d, rep = calibrated_configs(values, "same_model")
    assert (m.temperature, m.fallback_hit_rate, d.max_confidence) == (MatchConfig().temperature, 0.0, 1.0)
    assert rep["source"]["temperature"] == "default" and rep["source"]["fallback_hit_rate"] == "pooled"
    assert calibrated_configs(values, "different_model")[1].max_confidence == 0.0
    minimal = parse_calibration({"format": "cw-transfer-calibration"})
    assert minimal == {"matcher": None, "temperature": None, "null_frac": None, "fallback_hit_rate": {},
                       "dense_max_confidence": {}, "show_threshold": {}, "insufficient": [], "dense_method": None,
                       "show_method": None, "dense_max_confidence_by_method": {}}
    # a show threshold that the fit could not give is no threshold; the rest of the file still counts
    values = parse_calibration(calibration(show_threshold={"pooled": {"threshold": float("nan"), "precision": None},
                                                           "same_model": {"threshold": None}, "different_model": None}))
    assert values["show_threshold"] == {"pooled": None, "same_model": None, "different_model": None}
    m, _, rep = calibrated_configs(values, "same_model")
    assert rep["show_threshold"] is None and rep["source"]["show_threshold"] == "default" and m.temperature == 0.1


def test_the_dense_ceiling_is_the_one_fitted_for_the_method():
    """The pair evaluation fits one ceiling per dense method: hybrid's counts the anchors the matcher left
    unmatched, dense's all of them. A method takes the tables the file holds for it (its by-method table, then
    the main table when that is its own or the file does not say whose it is), and never the other method's
    number: without a value of its own the code default stays and the report says "default"."""
    values = parse_calibration(calibration(
        dense_method="hybrid", dense_max_confidence={"pooled": 0.12, "same_machine": 0.3},
        dense_max_confidence_by_method={"hybrid": {"pooled": 0.12, "same_machine": 0.3},
                                        "dense": {"pooled": 0.2, "same_machine": None, "same_model": 0.28}},
        insufficient=["dense_max_confidence.pooled", "dense_max_confidence_by_method.dense.same_model", "temperature",
                      "dense_max_confidence_by_method.hybrid.pooled", "dense_max_confidence_by_method.dense.pooled"]))
    ceiling = lambda kind, method: (lambda d, rep: (d.max_confidence, rep["dense_method"], rep["source"]["dense_max_confidence"],
                                                    rep["insufficient"]))(*calibrated_configs(values, kind, method=method)[1:])  # noqa: E731
    assert ceiling("different_model", "hybrid") == (0.12, "hybrid", "pooled",
                                                    ["temperature", "dense_max_confidence_by_method.hybrid.pooled"])
    assert ceiling("same_machine", "hybrid") == (0.3, "hybrid", "same_machine", ["temperature"])
    assert ceiling("different_model", "dense") == (0.2, "dense", "pooled", ["temperature", "dense_max_confidence_by_method.dense.pooled"])
    assert ceiling("same_model", "dense") == (0.28, "dense", "same_model",
                                              ["dense_max_confidence_by_method.dense.same_model", "temperature"])
    assert ceiling("same_machine", "dense")[:3] == (0.2, "dense", "pooled"), "null in the method's table: its pooled value"
    assert ceiling("different_model", "parts")[:3] == (0.12, "hybrid", "pooled"), "parts places nothing densely: the file's table"
    assert ceiling("different_model", None)[:3] == (0.12, "hybrid", "pooled")
    default = DenseConfig().max_confidence
    assert default not in (0.12, 0.2, 0.25, 0.28, 0.3, 0.5)
    # a file that names its one table as hybrid's: hybrid takes it, dense keeps the code default (no borrowed ceiling)
    plain = parse_calibration(calibration(dense_method="hybrid", insufficient=["dense_max_confidence.pooled", "temperature"]))
    of = lambda values, kind, method: (lambda d, rep: (d.max_confidence, rep["dense_method"], rep["source"]["dense_max_confidence"],  # noqa: E731
                                                       rep["insufficient"]))(*calibrated_configs(values, kind, method=method)[1:])
    assert of(plain, "different_model", "hybrid") == (0.25, "hybrid", "pooled", ["dense_max_confidence.pooled", "temperature"])
    assert of(plain, "same_machine", "hybrid") == (0.5, "hybrid", "same_machine", ["temperature"])
    assert of(plain, "different_model", "dense") == (default, None, "default", ["temperature"]), \
        "hybrid's ceiling and hybrid's counts say nothing about dense"
    assert of(plain, "same_machine", "dense") == (default, None, "default", ["temperature"])
    # the method's own table has nothing for this pair: the default again, and the entries on its own table explain it
    sparse = parse_calibration(calibration(dense_method="hybrid", dense_max_confidence_by_method={"dense": {"pooled": None}},
                                           insufficient=["dense_max_confidence.different_model", "dense_max_confidence.pooled",
                                                         "dense_max_confidence_by_method.dense.different_model",
                                                         "dense_max_confidence_by_method.dense.same_model"]))
    assert of(sparse, "different_model", "dense") == (default, None, "default",
                                                      ["dense_max_confidence_by_method.dense.different_model"])
    assert of(sparse, "different_model", "hybrid")[:3] == (0.25, "hybrid", "pooled")
    # the main table is dense's and there is no by-method table: dense takes it, hybrid does not
    dense_file = parse_calibration(calibration(dense_method="dense"))
    assert of(dense_file, "different_model", "dense")[:3] == (0.25, "dense", "pooled")
    assert of(dense_file, "same_machine", "hybrid")[:3] == (default, None, "default")
    # the by-method table comes first, kind then pooled, before the main table is asked at all
    both = parse_calibration(calibration(dense_method="dense", dense_max_confidence={"pooled": 0.25, "same_model": 0.5},
                                         dense_max_confidence_by_method={"dense": {"pooled": 0.2}}))
    assert of(both, "same_model", "dense")[:3] == (0.2, "dense", "pooled")
    # a file with the one table of the contract and no word on its method (written before the key existed):
    # as before, the table serves whichever method runs and the report cannot name it
    unnamed = parse_calibration(calibration())
    assert [of(unnamed, "different_model", m)[:3] for m in ("hybrid", "dense", "parts", None)] == [(0.25, None, "pooled")] * 4
    assert of(plain, "different_model", "parts")[:3] == (0.25, "hybrid", "pooled"), "reported, not applied: parts places nothing densely"
    nothing = calibrated_configs(parse_calibration(calibration(dense_method="hybrid", dense_max_confidence={})),
                                 "different_model", method="hybrid")
    assert (nothing[1].max_confidence, nothing[2]["dense_method"]) == (DenseConfig().max_confidence, None), "the code default"
    for bad in (calibration(dense_method=3), calibration(dense_max_confidence_by_method=[0.2]),
                calibration(dense_max_confidence_by_method={"dense": 0.2}),
                calibration(dense_max_confidence_by_method={"dense": {"pooled": 1.2}})):
        with pytest.raises(ValueError):
            parse_calibration(bad)


def test_calibration_file_is_applied_by_pair_kind(world, frames, monkeypatch):
    import cwar.transfer.matching as matching

    fr = frames[1]
    seen = []
    real = matching.match
    monkeypatch.setattr(matching, "match", lambda ref, live, cfg=None, canonical=None: seen.append(cfg) or real(ref, live, cfg, canonical))
    svc = service(world.data)  # no segments and canonical frames: every placement is a fallback
    out = run(svc, world, fr)
    uncapped = {m: max(p["confidence"] for p in run(svc, world, fr, method=m)["placements"]) for m in ("hybrid", "dense")}
    assert min(uncapped.values()) > 0.25, "the ceilings of the file below are lower than what the defaults give here"
    assert out["calibration"] == {"file": None, "pair_kind": "different_model", "matcher": None, "temperature": 0.06,
                                  "null_frac": 0.42, "fallback_hit_rate": 0.07, "dense_max_confidence": 0.32,
                                  "dense_method": None, "show_threshold": None, "show_method": None, "insufficient": [],
                                  "source": {k: "default" for k in ("temperature", "null_frac", "fallback_hit_rate",
                                                                    "dense_max_confidence", "show_threshold")}}
    path = dump_json(calibration(), world.data / "calibration" / "transfer.json")
    out = run(svc, world, fr)  # the same service: the file is noticed without a restart
    cal = out["calibration"]
    assert cal["file"] == path.as_posix() and cal["pair_kind"] == "different_model" and cal["matcher"] == "full"
    assert (cal["temperature"], cal["null_frac"], cal["fallback_hit_rate"], cal["dense_max_confidence"]) == (0.1, 0.5, 0.11, 0.25)
    assert cal["source"]["fallback_hit_rate"] == "different_model" and cal["source"]["dense_max_confidence"] == "pooled"
    assert cal["show_threshold"]["threshold"] == 0.4 and cal["insufficient"] == ["temperature"] and "error" not in cal
    assert out["fallback_hit_rate"] == 0.11 and all(p["confidence"] == 0.11 for p in out["placements"])
    assert (seen[-1].temperature, seen[-1].null_frac, seen[-1].fallback_hit_rate, seen[-1].canonical_frames) == (0.1, 0.5, 0.11, True)
    dense = run(svc, world, fr, method="dense")
    assert dense["calibration"]["dense_max_confidence"] == 0.25 and dense["calibration"]["dense_method"] is None
    assert max(p["confidence"] for p in dense["placements"]) == pytest.approx(0.25)
    hybrid = run(svc, world, fr, method="hybrid")  # every fallback re-placed by its spot, under the file's ceiling
    assert {p["source"] for p in hybrid["placements"]} == {"dense"} and hybrid["calibration"]["dense_max_confidence"] == 0.25
    assert max(p["confidence"] for p in hybrid["placements"]) == pytest.approx(0.25)

    # two machines of one model: its own value is null, so the pooled one is used
    edit_json(world.ref_export, lambda js: js.update(model="Maker 123"))
    edit_json(world.tgt_export, lambda js: js.update(model="Maker 123"))
    out = run(svc, world, fr)
    assert out["calibration"]["pair_kind"] == "same_model" and out["calibration"]["source"]["fallback_hit_rate"] == "pooled"
    assert out["fallback_hit_rate"] == 0.2 and all(p["confidence"] == 0.2 for p in out["placements"])
    assert out["calibration"]["insufficient"] == ["fallback_hit_rate.same_model", "temperature"]
    # the reference as its own target
    out = run(svc, world, fr, target=REF)
    assert out["calibration"]["pair_kind"] == "same_machine" and out["fallback_hit_rate"] == 0.6
    assert (out["canonical"], out["canonical_reason"]) == (True, "same machine")
    assert run(svc, world, fr, target=REF, method="dense")["calibration"]["dense_max_confidence"] == 0.5
    # without a target the cautious kind
    out = run(svc, world, fr, target=None, canonical=True)
    assert out["calibration"]["pair_kind"] == "different_model" and out["fallback_hit_rate"] == 0.11

    # a newer file replaces it; the modification time is what the service looks at
    path = dump_json(calibration(temperature=None, fallback_hit_rate={"pooled": None}), path)
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
    out = run(svc, world, fr)
    assert out["calibration"]["temperature"] == 0.06 and out["calibration"]["source"]["temperature"] == "default"
    assert out["fallback_hit_rate"] == 0.07 and out["calibration"]["null_frac"] == 0.5

    # a file that keeps one ceiling per dense method: each method runs under its own
    path = dump_json(calibration(dense_method="hybrid", dense_max_confidence={"pooled": 0.12},
                                 dense_max_confidence_by_method={"hybrid": {"pooled": 0.12}, "dense": {"pooled": 0.2}}), path)
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 9_000_000_000))
    for method, top in (("hybrid", 0.12), ("dense", 0.2)):
        out = run(svc, world, fr, method=method)
        assert (out["calibration"]["dense_max_confidence"], out["calibration"]["dense_method"]) == (top, method)
        assert max(p["confidence"] for p in out["placements"]) == pytest.approx(top)


@pytest.mark.parametrize("text", ["{not json", json.dumps({"format": "something-else"}), json.dumps([1, 2]),
                                  json.dumps(calibration(fallback_hit_rate={"pooled": "high"})), ""])
def test_a_malformed_calibration_file_means_defaults_and_a_note(world, frames, text):
    fr = frames[1]
    path = world.data / "calibration" / "transfer.json"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with client_for(world.data) as client:
        r = post(client, fr, world.guidance["id"], target=TGT)
        assert r.status_code == 200, r.text
        out = r.json()
        cal = out["calibration"]
        assert cal["file"] == path.as_posix() and cal["error"], "the file is named, and why it was not used"
        assert (cal["temperature"], cal["null_frac"], cal["fallback_hit_rate"], cal["dense_max_confidence"]) == \
               (MatchConfig().temperature, MatchConfig().null_frac, MatchConfig().fallback_hit_rate, DenseConfig().max_confidence)
        assert set(cal["source"].values()) == {"default"} and out["fallback_hit_rate"] == MatchConfig().fallback_hit_rate
        dump_json(calibration(), path)  # repaired while the server runs
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
        cal = post(client, fr, world.guidance["id"], target=TGT).json()["calibration"]
        assert "error" not in cal and cal["fallback_hit_rate"] == 0.11


# ----------------------------------------------------------------------------- 10. the endpoint's form fields
def test_endpoint_form_fields(shared, frames, monkeypatch):
    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)
    fr, gid = frames[0], shared.guidance["id"]
    T, Ti = pose(30, 0, [0.4, 0.0, -1.2])
    cam = Camera(fr.cam.width, fr.cam.height, fr.cam.fx, fr.cam.fy, fr.cam.cx, fr.cam.cy, fr.cam.w2c @ Ti, "w")
    o2w = json.dumps(T.ravel(order="F").tolist())  # column-major, as three.js sends it
    with client_for(shared.data, fr) as client:
        says = lambda **form: (lambda r: (r.status_code, r.json().get("canonical"), r.json().get("canonical_reason")))(  # noqa: E731
            post(client, fr, gid, cam=cam, object_to_world=o2w, **form))
        assert says(target=TGT) == (200, True, "both frames canonical")
        assert says(target=TGT, canonical="auto") == (200, True, "both frames canonical")
        assert says() == (200, False, "no target given")
        for text in ("true", "1", "on"):
            assert says(canonical=text) == (200, True, "forced on")
        for text in ("false", "0", "off"):
            assert says(target=TGT, canonical=text) == (200, False, "forced off")
        r = post(client, fr, gid, cam=cam, object_to_world=o2w, target=TGT, canonical="maybe")
        assert r.status_code == 400 and "canonical must be" in r.json()["detail"]
        assert post(client, fr, gid, cam=cam, object_to_world=o2w, target=TGT, method="bogus").status_code == 400
        # a ValueError of run(): canonical forced on with a pose that has a scale
        scaled = json.dumps(np.diag([2.0, 2.0, 2.0, 1.0]).ravel(order="F").tolist())
        r = post(client, fr, gid, object_to_world=scaled, target=TGT, canonical="true")
        assert r.status_code == 400 and "object frame" in r.json()["detail"]
        r = post(client, fr, gid, object_to_world=scaled, target=TGT)
        assert r.status_code == 200 and r.json()["frame"] == "world" and r.json()["canonical"] is False
        # requests that cannot be read at all
        assert post(client, fr, gid, object_to_world="[1, 2, 3]", target=TGT).status_code == 400
        r = post(client, fr, gid, cam=fr.cam.resized(80, 60), target=TGT)
        assert r.status_code == 400, "depth of another size"
        assert r.json()["detail"] == (f"the depth file has {4 * 160 * 120} bytes; the camera (80 x 60) needs "
                                      f"{4 * 80 * 60} (float32, row-major, metres)")
        # the same pose sent row-major (numpy's default flatten) has its shift in the last row: refused, not run
        # in a meaningless 'world' frame
        r = post(client, fr, gid, cam=cam, object_to_world=json.dumps(T.ravel().tolist()), target=TGT)
        assert r.status_code == 400 and "the last row must be 0 0 0 1 (send the 16 numbers column-major)" in \
            r.json()["detail"], r.text
        assert post(client, fr, "no-such-guidance", target=TGT).status_code == 404
        assert client.post("/api/transfer", files={"image": ("f.png", fr.png, "image/png")},
                           data={"camera": json.dumps(fr.cam.to_dict()), "reference": "cabinet/nope", "guidance": gid}).status_code == 404
        moved = post(client, fr, gid, cam=cam, object_to_world=o2w, target=TGT, method="parts").json()
        own = post(client, fr, gid, target=TGT).json()
    for a, b in zip(own["placements"], moved["placements"]):
        assert (a["xyz"] is None) == (b["xyz"] is None)
        if a["xyz"] is not None:
            assert np.allclose(a["xyz_object"], b["xyz_object"], atol=1e-6)
            assert np.allclose(b["xyz"], T[:3, :3] @ np.asarray(b["xyz_object"]) + T[:3, 3], atol=1e-9)


def test_response_follows_the_contract_for_every_method(shared, frames):
    fr, gid = frames[0], shared.guidance["id"]
    with client_for(shared.data, fr) as client:
        for method in ("parts", "hybrid", "dense"):
            r = post(client, fr, gid, target=TGT, method=method, object_to_world=json.dumps(np.eye(4).ravel(order="F").tolist()))
            assert r.status_code == 200, r.text
            out = r.json()
            assert CONTRACT_TOP <= set(out), CONTRACT_TOP - set(out)
            assert out["method"] == method and out["frame"] == "object" and isinstance(out["canonical"], bool)
            assert {"file", "pair_kind"} <= set(out["calibration"]) and out["calibration"]["pair_kind"] == "different_model"
            for p in out["placements"]:
                assert CONTRACT_PLACEMENT | CONTRACT_SCORED <= set(p), (CONTRACT_PLACEMENT | CONTRACT_SCORED) - set(p)
                assert p["source"] in ("match", "geometry", "dense", "none") and isinstance(p["confirm_required"], bool)
                assert p["truth_source"] in ("spot", "offset", None)
                for c in p["candidates"]:
                    assert CONTRACT_CANDIDATE | {"part"} <= set(c)
            without = post(client, fr, gid, method=method).json()
            assert all(not (CONTRACT_SCORED & set(p)) for p in without["placements"])


# ----------------------------------------------------------------------------- scripts/real/build_plan.py
def build_plan(tmp_path: Path, world, transfer: dict, technique: str) -> dict:
    """Run the script as the README does, from a folder whose data/instances holds the exports."""
    cwd = tmp_path / f"cwd-{technique}"
    shutil.copytree(world.data / "instances", cwd / "data" / "instances")
    dump_json(transfer, cwd / "transfer.json")
    dump_json(world.guidance, cwd / "guidance.json")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"))
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "real" / "build_plan.py"), "transfer.json", "guidance.json",
                           TGT, REF, technique, "plan.json"], cwd=cwd, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return load_json(cwd / "plan.json")


def test_build_plan_pins_the_placement_and_uses_the_servers_confirm_flag(world, frames, tmp_path):
    fr = frames[0]
    out = run(service(world.data, fr), world, fr)
    fallback = run(service(world.data), world, frames[1])  # every step a geometry fallback
    out["placements"][-1] = fallback["placements"][-1]
    assert {"match", "geometry"} <= {p["source"] for p in out["placements"]}
    out["placements"][0]["confirm_required"] = True  # the server's flag is used as it is, not recomputed
    plan = build_plan(tmp_path, world, out, "confirm")
    steps = plan["blocks"][0]["steps"]
    assert len(steps) == len(out["placements"])
    for st, p in zip(steps, out["placements"]):
        d = st["display"]
        assert d["position"] == p["xyz_object"] and d["source"] == p["source"] and d["confidence"] == p["confidence"]
        assert st["confirm_required"] is p["confirm_required"]
        assert d["candidates"][0]["placed"] is True and d["candidates"][0]["position"] == p["xyz_object"]
        assert [c["position"] for c in d["candidates"]] == [c["xyz_object"] for c in p["candidates"] if c["xyz_object"]]
        assert sum(c["position"] == p["xyz_object"] for c in d["candidates"]) == 1, "the placement is listed once"
    assert steps[0]["confirm_required"] is True and steps[-1]["confirm_required"] is True
    assert not any(st["confirm_required"] for st in build_plan(tmp_path, world, out, "candidates")["blocks"][0]["steps"])


def test_build_plan_still_reads_transfer_files_from_before(world, tmp_path):
    """A file without 'placed' and 'confirm_required': candidates in the matcher's order, 'not visible' included."""
    spot, other, third = [0.1, 0.5, 0.2], [0.3, 0.2, 0.1], [0.0, 0.9, 0.0]
    old_cand = lambda region, prob, xyz: {"region": region, "region_id": None, "prob": prob, "uv": None, "xyz": xyz,  # noqa: E731
                                          "xyz_object": xyz}
    base = {"ref_part": 0, "region_id": None, "uv": [1.0, 2.0], "p_not_visible": 0.2, "target_part": 6, "landed_part": 6,
            "error_class": "correct", "true_position": spot, "distance_m": 0.0}
    ids = [a["id"] for a in world.guidance["anchors"]]
    placements = [
        dict(base, anchor_id=ids[0], source="geometry", region=-1, xyz_object=spot, confidence=0.78,  # P(not visible), as then
             candidates=[old_cand(-1, 0.78, None), old_cand(4, 0.2, other)]),
        dict(base, anchor_id=ids[1], source="match", region=2, xyz_object=spot, confidence=0.3,  # the part's second choice
             candidates=[old_cand(4, 0.55, other), old_cand(2, 0.3, spot), old_cand(-1, 0.15, None)]),
        dict(base, anchor_id=ids[2], source="match", region=4, xyz_object=other, confidence=0.9,
             candidates=[old_cand(4, 0.9, other), old_cand(2, 0.05, third)]),
        dict(base, anchor_id=ids[3], source="none", region=-1, xyz_object=None, uv=None, confidence=0.9, error_class="missing",
             candidates=[old_cand(-1, 0.9, None)]),
    ]
    steps = build_plan(tmp_path, world, {"placements": placements}, "confirm")["blocks"][0]["steps"]
    shown = [[(c["position"], c.get("placed", False)) for c in st["display"]["candidates"]] if st["display"] else None for st in steps]
    assert shown[0] == [(spot, True), (other, False)], "a fallback is listed first as its own entry"
    assert steps[0]["display"]["candidates"][0]["prob"] == 0.78 and steps[0]["display"]["candidates"][0]["part"] == 6
    assert shown[1] == [(spot, True), (other, False)], "a second-choice match moves to the front, without a duplicate"
    assert shown[2] == [(other, True), (third, False)]
    assert shown[3] is None and steps[3]["display"] is None, "nothing placed: no display, and nothing to crash on"
    assert [st["confirm_required"] for st in steps] == [True, True, False, False], \
        "a fallback asks whatever number it carries; a weak match asks; a confident match and a missing step do not"


def test_build_plan_names_the_part_the_step_was_scored_against(world, tmp_path):
    """The step's target is the part of the marked spot, not the part named like the piece the anchor was authored on."""
    web = load_json(world.data / "instances" / TGT / "partmap.json")
    names = {p["id"]: p["name"] for p in web["parts"]}
    a0, a1, a2 = world.guidance["anchors"][:3]
    planned = next(p["id"] for p in web["parts"] if p["name"] == a0["part_name"])
    scored = next(i for i in names if i != planned and names[i] != a0["part_name"])
    spot = [0.1, 0.5, 0.2]
    cand = {"region": -1, "region_id": None, "prob": 0.07, "uv": [1.0, 2.0], "xyz": spot, "xyz_object": spot, "placed": True}
    base = {"ref_part": 0, "region": -1, "region_id": None, "uv": [1.0, 2.0], "xyz_object": spot, "confidence": 0.07,
            "source": "geometry", "p_not_visible": 0.5, "confirm_required": True}
    unscored = {"target_part": None, "landed_part": None, "error_class": None, "true_position": None, "distance_m": None}
    placements = [
        dict(base, anchor_id=a0["id"], target_part=scored, landed_part=scored, error_class="correct", true_position=spot,
             distance_m=0.0, candidates=[dict(cand, part=scored)]),
        # no truth for the step, and the fallback lies on no part: the server sends nulls
        dict(base | unscored, anchor_id=a1["id"], candidates=[dict(cand, part=None)]),
        dict(base | unscored, anchor_id=a2["id"], candidates=[dict(cand, part=None)]),
    ]
    guidance = copy.deepcopy(world.guidance)
    guidance["anchors"][2]["part_name"] = "a_part_the_target_lacks"
    cwd_world = SimpleNamespace(data=world.data, guidance=guidance)
    steps = build_plan(tmp_path, cwd_world, {"placements": placements}, "confirm")["blocks"][0]["steps"]
    assert (steps[0]["target_part"], steps[0]["part_name"]) == (scored, names[scored])
    assert (steps[0]["display"]["target_part"], steps[0]["display"]["target_name"]) == (scored, names[scored])
    # without truth the step keeps the target's part of the anchor's name, so the confirm prompt can name it
    assert steps[1]["confirm_required"] is True
    assert steps[1]["target_part"] == next(p["id"] for p in web["parts"] if p["name"] == a1["part_name"])
    assert steps[1]["part_name"] == steps[1]["display"]["target_name"] == a1["part_name"]
    # and where the target has no such part, or the placement lies on none, the id is -1, never null
    assert (steps[2]["target_part"], steps[2]["part_name"]) == (-1, "a_part_the_target_lacks")
    assert steps[2]["display"]["target_part"] == -1
    for st in steps[1:]:
        assert st["display"]["displayed_part"] == -1 and st["display"]["candidates"][0]["part"] == -1


# ----------------------------------------------------------------------------- the canonical decision, as a table
def machine(folder: str, model: str | None, canonical: bool) -> pair_evaluation.Instance:
    """An instance as the pair evaluation sees it: a folder, a model and whether its frame is canonical."""
    return pair_evaluation.Instance(Path(folder), Path(folder).name, "espresso", model, "espresso-shot", "espresso-shot",
                                    canonical, ["f0"], None, None)


def as_export(m: pair_evaluation.Instance) -> dict:
    """What ``cwar export`` records about that instance, for the reference export and for the target export."""
    return {"source": m.dir.as_posix(), "model": m.model, "instance": m.name, "category": m.category,
            "frame": {"canonical": m.canonical, "source": "prep"}, "bounds": {"min": [0, 0, 0], "max": [1, 1, 1]}}


def canonical_cases():
    """Every combination of frame, depth, target, pair kind, the two frames and the request. One capture has one
    frame, so a machine against itself has no case with two different frames."""
    for frame, depth, target, kind, ref_c, tgt_c, request in itertools.product(
            ("object", "world"), (True, False), (True, False), pair_evaluation.PAIR_KINDS, (True, False), (True, False),
            (None, True, False)):
        if kind == "same_machine" and ref_c != tgt_c:
            continue
        asked = {None: "auto", True: "on", False: "off"}[request]
        yield pytest.param(frame, depth, target, kind, ref_c, tgt_c, request,
                           id=f"{frame}-{'depth' if depth else 'nodepth'}-{'target' if target else 'notarget'}-{kind}-"
                              f"ref{int(ref_c)}-tgt{int(tgt_c)}-{asked}")


@pytest.mark.parametrize("frame,depth,target,kind,ref_c,tgt_c,request_", list(canonical_cases()))
def test_server_and_evaluation_decide_the_canonical_frame_alike(frame, depth, target, kind, ref_c, tgt_c, request_):
    """The table of ``canonical_decision``. The evaluation always matches in the target's object frame, with
    depth and with a target; there the server must give the evaluation's answer (``list_pairs``, which
    ``CategoryEval.target`` follows), whatever the pair, the frames and the request. Outside that, auto is off
    and forcing it on is refused when nothing 3D could be aligned."""
    r = machine("/caps/m1", "Faker 9000", ref_c)
    t = {"same_machine": r, "same_model": machine("/caps/m3", "Faker 9000", tgt_c),
         "different_model": machine("/caps/m2", "Other 2", tgt_c)}[kind]
    (pair,), skipped = pair_evaluation.list_pairs([r] if t is r else [dataclass_only(r, "reference"), dataclass_only(t, "target")],
                                                  request_)
    assert not skipped and pair.kind == kind == pair_evaluation.pair_kind(r, t)
    ref_web, tgt_web = as_export(r), as_export(t)
    assert pair_kind("espresso/m1", ref_web, f"espresso-t/{t.name}", tgt_web) == kind, "the server names the pair as the evaluation does"
    served = pair_kind("espresso/m1", ref_web, f"espresso-t/{t.name}" if target else None, tgt_web if target else None)
    args = (request_, frame, depth, ref_web, tgt_web if target else None, served)
    if request_ is True and (frame != "object" or not depth):
        with pytest.raises(ValueError):
            canonical_decision(*args)
        return
    on, reason = canonical_decision(*args)
    if request_ is not None:
        assert (on, reason) == (request_, "forced on" if request_ else "forced off")
    elif frame != "object" or not depth or not target:
        assert on is False and reason == ("object_to_world is not rigid" if frame != "object" else
                                          "no depth map" if not depth else "no target given")
    else:
        assert reason == ("same machine" if kind == "same_machine" else "both frames canonical" if ref_c and tgt_c else
                          "reference frame not canonical" if not ref_c else "target frame not canonical")
    if frame == "object" and depth and target:
        assert on == pair.canonical, "the evaluation's answer for this pair"
        assert on == (request_ if request_ is not None else (kind == "same_machine" or (ref_c and tgt_c)))


def dataclass_only(m: pair_evaluation.Instance, role: str) -> pair_evaluation.Instance:
    """The instance in one role only, so that ``list_pairs`` gives the one ordered pair asked for."""
    other = {"reference": "target_reason", "target": "reference_reason"}[role]
    return pair_evaluation.Instance(**{**{f: getattr(m, f) for f in m.__dataclass_fields__}, other: "not in this test"})


def test_a_machine_against_itself_shares_its_frame_through_run(world, frames):
    """Reference export and target export of ONE capture folder, neither normalised: the canonical alignment is
    on, as in the evaluation. Another capture under the same names is not taken for it."""
    fr = frames[0]
    svc = service(world.data)  # no segments: only the canonical model can place anything
    not_normalised = {"canonical": False, "source": "prep"}
    edit_json(world.ref_export, lambda js: js.update(frame=not_normalised))
    twin = world.data / "instances" / "cabinet-t" / "ref" / "partmap.json"  # the reference's own capture, exported as a target
    export_web(world.ref, twin.parent, use_gt_parts=True)
    edit_json(twin, lambda js: js.update(frame=not_normalised))
    assert load_json(twin)["source"] == load_json(world.ref_export)["source"] and load_json(twin)["bounds"] == load_json(world.ref_export)["bounds"]

    def decided(target, **kw):
        out = run(svc, world, fr, target=target, **kw)
        return out["canonical"], out["canonical_reason"], out["calibration"]["pair_kind"], {p["source"] for p in out["placements"]}

    assert decided("cabinet-t/ref") == (True, "same machine", "same_machine", {"geometry"})
    assert decided(REF) == (True, "same machine", "same_machine", {"geometry"})
    assert decided("cabinet-t/ref", canonical=False) == (False, "forced off", "same_machine", {"none"})
    assert decided("cabinet-t/ref", depth=None)[:2] == (False, "no depth map")
    assert decided("cabinet-t/ref", o2w=np.diag([1.2, 1.2, 1.2, 1.0]))[:2] == (False, "object_to_world is not rigid")
    dense = run(svc, world, fr, target="cabinet-t/ref", method="dense")
    assert (dense["canonical"], dense["canonical_reason"]) == (False, "not used by method dense")
    assert decided(TGT)[:3] == (False, "reference frame not canonical", "different_model"), "another machine"
    # the capture folder was rebuilt after the target was exported: the old export is another capture
    edit_json(twin, lambda js: js["bounds"]["max"].__setitem__(0, js["bounds"]["max"][0] + 0.01))
    assert decided("cabinet-t/ref")[:3] == (False, "reference frame not canonical", "different_model")
    # another capture whose object.json gives the same instance name and category
    edit_json(world.tgt_export, lambda js: js.update(instance=load_json(world.ref_export)["instance"], frame=not_normalised))
    assert load_json(world.tgt_export)["category"] == load_json(world.ref_export)["category"]
    assert decided(TGT)[:3] == (False, "reference frame not canonical", "different_model")


# ----------------------------------------------------------------------------- the show threshold belongs to one method
def test_the_show_threshold_is_reported_for_its_method_only(world, frames):
    entry = {"threshold": 0.6, "precision": 0.7, "coverage": 0.4, "n_shown": 40, "n": 100}
    unreached = {"threshold": 1.0, "precision": 0.31, "coverage": 0.0, "n_shown": 0, "n": 80, "unreached": True}
    values = parse_calibration(calibration(show_method="hybrid", show_threshold={"pooled": entry, "different_model": unreached,
                                                                                 "same_model": None},
                                           insufficient=["show_threshold.different_model", "show_threshold.pooled", "temperature"]))
    assert values["show_method"] == "hybrid"
    shown = lambda kind, method: (lambda rep: (rep["show_threshold"], rep["show_method"], rep["source"]["show_threshold"],  # noqa: E731
                                               rep["insufficient"]))(calibrated_configs(values, kind, method=method)[2])
    assert shown("same_machine", "hybrid") == (entry, "hybrid", "pooled", ["show_threshold.pooled", "temperature"])
    assert shown("different_model", "hybrid") == (unreached, "hybrid", "different_model", ["show_threshold.different_model", "temperature"]), \
        "threshold 1.0, unreached: show nothing, and not the pooled threshold"
    assert shown("same_model", "hybrid")[::2] == (entry, "pooled")
    for method in ("dense", "parts"):
        for kind in ("same_machine", "same_model", "different_model"):
            assert shown(kind, method) == (None, "hybrid", "other method", ["temperature"]), (method, kind)
    assert shown("same_machine", None)[:3] == (entry, "hybrid", "pooled"), "no method named: the file's entry, as before"
    # the evaluation calls the server's method "parts" "full"
    full = parse_calibration(calibration(show_method="full", show_threshold={"pooled": entry}))
    by = {m: calibrated_configs(full, "same_model", method=m)[2] for m in ("parts", "hybrid", "dense")}
    assert (by["parts"]["show_threshold"], by["parts"]["source"]["show_threshold"]) == (entry, "pooled")
    assert [(by[m]["show_threshold"], by[m]["source"]["show_threshold"], by[m]["show_method"]) for m in ("hybrid", "dense")] == \
        [(None, "other method", "full")] * 2
    # a file from before the key existed: the entry for every method, and no method to name
    old = parse_calibration(calibration())
    assert [calibrated_configs(old, "same_model", method=m)[2]["show_threshold"]["threshold"] for m in ("parts", "hybrid", "dense")] == [0.4] * 3
    assert calibrated_configs(old, "same_model", method="dense")[2]["show_method"] is None
    assert calibrated_configs(None, "same_model", method="dense")[2]["show_method"] is None
    with pytest.raises(ValueError, match="show_method"):
        parse_calibration(calibration(show_method=["hybrid"]))
    # through the service, with a file as the pair evaluation writes it
    dump_json(calibration(show_method="hybrid", dense_method="hybrid", show_threshold={"pooled": entry, "different_model": unreached},
                          dense_max_confidence_by_method={"hybrid": {"pooled": 0.25}}), world.data / "calibration" / "transfer.json")
    svc = service(world.data)
    cal = {m: run(svc, world, frames[0], method=m)["calibration"] for m in ("parts", "hybrid", "dense")}
    assert (cal["hybrid"]["show_threshold"], cal["hybrid"]["show_method"], cal["hybrid"]["source"]["show_threshold"]) == \
        (unreached, "hybrid", "different_model")
    for m in ("parts", "dense"):
        assert (cal[m]["show_threshold"], cal[m]["show_method"], cal[m]["source"]["show_threshold"]) == (None, "hybrid", "other method")
    assert (cal["dense"]["dense_max_confidence"], cal["dense"]["dense_method"], cal["dense"]["source"]["dense_max_confidence"]) == \
        (DenseConfig().max_confidence, None, "default"), "hybrid's ceiling is not borrowed by method dense"
    assert (cal["hybrid"]["dense_max_confidence"], cal["hybrid"]["dense_method"]) == (0.25, "hybrid")


# ----------------------------------------------------------------------------- features that do not match
class WideFeatures(HandcraftedFeatures):
    """Another extractor than the one the reference was lifted with (handcrafted, 18 numbers). It must never be
    asked for a frame: the mismatch is to be reported before anything is embedded or segmented."""
    name, dim = "wide", 24

    def dense(self, image, size=None, grid=None):
        raise AssertionError("a frame was embedded before the features were checked")


class PaddedFeatures(HandcraftedFeatures):
    """An extractor of another size that works: the handcrafted features with six zeros appended."""
    name, dim = "padded", 24

    def dense(self, image, size=None, grid=None):
        f = super().dense(image, size, grid)
        return torch.cat([f, f.new_zeros(*f.shape[:-1], 6)], dim=-1)


class UnsizedFeatures(PaddedFeatures):
    """An extractor that does not say how many numbers it gives, so that nothing can be checked up front."""
    name, dim = "unsized", 0


def must_not_segment(image):
    raise AssertionError("a frame was segmented before the features were checked")


def one_line(text: str, *parts: str) -> bool:
    return "\n" not in text and "Traceback" not in text and all(x in text for x in parts)


WHAT_IS_WRONG = ("reference", "18 numbers (handcrafted)", "wide gives 24", "lift it again", "--features wide")


def test_check_features_says_what_is_wrong_and_what_to_do():
    check_features(18, HandcraftedFeatures(device="cpu"), "reference ref")
    check_features(18, {"name": "x", "dim": 18}, "reference ref")
    check_features(18, {"name": "x"}, "reference ref")  # an extractor that does not say: nothing to compare
    with pytest.raises(FeatureMismatch) as e:
        check_features(18, WideFeatures(device="cpu"), "reference ref (/caps/ref/lifted)", {"name": "handcrafted", "dim": 18})
    assert one_line(str(e.value), "reference ref (/caps/ref/lifted)", *WHAT_IS_WRONG[1:], "or run with the features it was lifted with "
                    "(--features handcrafted)")
    assert isinstance(e.value, ValueError)
    with pytest.raises(FeatureMismatch) as e:
        check_features(384, {"name": "dinov2", "model": "facebook/dinov2-base", "dim": 768}, "reference m1",
                       {"name": "dinov2", "model": "facebook/dinov2-small", "dim": 384}, can_choose=False)
    assert one_line(str(e.value), "384 numbers (dinov2-small)", "dinov2-base gives 768", "cwar lift --features dinov2-base")
    assert "or run with" not in str(e.value)


def test_the_service_answers_a_feature_mismatch_in_one_line(world, frames):
    fr, gid = frames[0], world.guidance["id"]
    svc = TransferService(world.data, extractor=WideFeatures(device="cpu"), segmenter=must_not_segment)
    for method in ("parts", "hybrid", None):  # None: hybrid as the default of this pair is refused like hybrid asked for
        with pytest.raises(HTTPException) as e:
            run(svc, world, fr, method=method)
        assert e.value.status_code == 400 and one_line(e.value.detail, f"reference {REF} ({world.ref.as_posix()}/lifted)",
                                                       *WHAT_IS_WRONG[1:], "or use method dense")
    with client_for(world.data, fr) as client:
        client.app.state.transfer.extractor = WideFeatures(device="cpu")
        client.app.state.transfer.segmenter = must_not_segment
        r = post(client, fr, gid, target=TGT)
        assert r.status_code == 400 and one_line(r.json()["detail"], *WHAT_IS_WRONG), r.text
        # an extractor that does not say its size cannot be checked up front: the matcher's own check answers, still a 400
        client.app.state.transfer.extractor = UnsizedFeatures(device="cpu")
        client.app.state.transfer.segmenter = lambda image: relabel(fr.gt)
        r = post(client, fr, gid, target=TGT)
        assert r.status_code == 400 and one_line(r.json()["detail"], "18 numbers", "24", "lift the reference again"), r.text
    with pytest.raises(FeatureMismatch):  # a ValueError: what the endpoint answers with a 400
        run(TransferService(world.data, extractor=UnsizedFeatures(device="cpu"), segmenter=lambda image: relabel(fr.gt)), world, fr)


def test_dense_spots_follow_the_extractor_in_use(world, frames):
    """Method dense needs no part descriptors, and its pooled spot descriptors are kept per extractor: with
    another extractor they are pooled again, also when a file of the first one lies where the second looks."""
    fr = frames[0]
    first = run(service(world.data), world, fr, method="dense")
    assert {p["source"] for p in first["placements"]} == {"dense"}
    gid = world.guidance["id"]
    made = spot_cache_path(world.ref, gid, HandcraftedFeatures(device="cpu"))
    assert made.exists()
    padded = PaddedFeatures(device="cpu")
    shutil.copy(made, spot_cache_path(world.ref, gid, padded))  # descriptors of 18 numbers under the padded extractor's name
    svc = TransferService(world.data, extractor=padded, segmenter=lambda image: relabel(fr.gt))
    out = run(svc, world, fr, method="dense")
    assert {p["source"] for p in out["placements"]} == {"dense"}
    assert svc.spot_descriptors(REF, world.guidance).dim == 24
    for a, b in zip(first["placements"], out["placements"]):  # six zeros change no cosine: the same pixels
        assert a["uv"] == b["uv"]
    with pytest.raises(HTTPException) as e:  # the part descriptors are still those of the lift
        run(svc, world, fr, method="hybrid")
    assert e.value.status_code == 400 and one_line(e.value.detail, "18 numbers (handcrafted)", "padded gives 24")


def test_eval_says_a_feature_mismatch_in_one_line(tiny_data, tmp_path, monkeypatch):
    from cwar.cli import main
    from cwar.evaluation import run as evaluation_run

    monkeypatch.setattr(evaluation_run, "build_extractor", lambda name, device=None: WideFeatures(device="cpu"))
    with pytest.raises(SystemExit) as e:
        main(["--device", "cpu", "eval", "--root", str(tiny_data["synth"]), "--categories", "cabinet", "--out",
              str(tmp_path / "out"), "--masks", "gt", "--features", "handcrafted", "--boot", "0"])
    assert one_line(str(e.value.code), "eval: reference ref (", "/cabinet/ref/lifted)", *WHAT_IS_WRONG[1:],
                    "or run with the features it was lifted with (--features handcrafted)")
    assert not (tmp_path / "out").exists(), "nothing was evaluated"
    # dense spot matching alone compares no part descriptor, so it is not refused up front
    evaluation_run.CategoryEval(tiny_data["synth"], "cabinet", evaluation_run.EvalConfig(methods=("dense", "manual"), masks="gt",
                                                                                         device="cpu"), WideFeatures(device="cpu"))
    with pytest.raises(FeatureMismatch):
        evaluation_run.CategoryEval(tiny_data["synth"], "cabinet", evaluation_run.EvalConfig(methods=("single_frame",), masks="gt",
                                                                                             device="cpu"), WideFeatures(device="cpu"))


def test_eval_pairs_says_a_feature_mismatch_in_one_line(tiny_data, tmp_path, monkeypatch):
    from cwar.cli import main

    monkeypatch.setattr(pair_evaluation, "build_extractor", lambda name, device=None: WideFeatures(device="cpu"))
    with pytest.raises(SystemExit) as e:
        main(["--device", "cpu", "eval-pairs", "--root", str(tiny_data["synth"] / "cabinet"), "--out", str(tmp_path / "out"),
              "--masks", "gt", "--features", "handcrafted", "--boot", "0"])
    assert one_line(str(e.value.code), "eval-pairs: reference ref (", "/cabinet/ref/lifted)", *WHAT_IS_WRONG[1:],
                    "or run with the features it was lifted with (--features handcrafted)")
    assert not (tmp_path / "out").exists(), "nothing was evaluated"

