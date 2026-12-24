"""API, session logging and the WebSocket relay."""
import json

import pytest
from fastapi.testclient import TestClient

from cwar.server.app import create_app


@pytest.fixture
def client(tiny_data):
    # Entering the client shares one event loop between all WebSocket sessions, as uvicorn does.
    with TestClient(create_app(tiny_data["data"])) as c:
        yield c


def test_instances_and_assets(client):
    inst = client.get("/api/instances").json()
    ids = {i["id"] for i in inst}
    assert {"cabinet/ref", "cabinet/t1"} <= ids
    pm = client.get("/api/instances/cabinet/t1/partmap").json()
    assert pm["role"] == "target"
    r = client.get("/api/instances/cabinet/ref/splat")
    assert r.status_code == 200 and r.content[:4] == b"CWS1"
    assert client.get("/api/instances/..%2F..%2Fetc/x/partmap").status_code in (400, 404)


def test_part_edit_and_merge(client, tiny_data):
    pm = client.get("/api/instances/cabinet/ref/partmap").json()
    pid = pm["parts"][0]["id"]
    r = client.patch(f"/api/instances/cabinet/ref/parts/{pid}", json={"label": "renamed part"})
    assert r.status_code == 200 and r.json()["label"] == "renamed part"
    other = pm["parts"][1]["id"]
    r = client.post("/api/instances/cabinet/ref/merge", json={"keep": pid, "merge": [other]})
    assert r.json()["aliases"][str(other)] == pid


def test_guidance_roundtrip(client, tiny_data):
    gid = tiny_data["guidance"]["id"]
    g = client.get(f"/api/guidance/{gid}").json()
    g["title"] = "edited"
    assert client.put(f"/api/guidance/{gid}", json=g).json()["ok"]
    assert client.get(f"/api/guidance/{gid}").json()["title"] == "edited"
    assert client.put(f"/api/guidance/{gid}", json={"format": "nope"}).status_code == 400


def test_plans_endpoint_and_session_flow(client, tiny_data):
    gid = tiny_data["guidance"]["id"]
    rep = client.post("/api/studies/study1/plans", json={"tasks": [f"{gid}@cabinet/t1"], "n_participants": 2,
                                                         "steps_per_block": 6}).json()
    assert rep["n_plans"] == 2
    plan = client.get("/api/studies/study1/plans/P01").json()
    assert plan["participant"] == "P01" and len(plan["blocks"]) == 5
    s = client.post("/api/sessions", json={"study": "study1", "participant": "P01", "mode": "test", "device": "pytest"}).json()
    sid = s["session"]
    assert s["plan"]["participant"] == "P01"
    client.post(f"/api/sessions/{sid}/events", json={"events": [{"type": "session_start", "t": 1, "participant": "P01"}]})
    q = client.post(f"/api/sessions/{sid}/questionnaire", json={"instrument": "nasa_tlx", "block": 0,
                                                                "responses": {k: 50 for k in ("mental", "physical", "temporal",
                                                                                              "performance", "effort", "frustration")}})
    assert q.json()["scores"]["tlx_raw"] == 50
    with client.websocket_connect(f"/ws/{sid}?role=console") as console, client.websocket_connect(f"/ws/{sid}?role=runtime") as rt:
        assert json.loads(console.receive_text())["type"] == "presence"
        rt.send_text(json.dumps({"type": "event", "event": {"type": "step_start", "t": 2, "block": 0, "step": 0}}))
        got = json.loads(console.receive_text())
        while got["type"] == "presence":
            got = json.loads(console.receive_text())
        assert got["type"] == "event" and got["from"] == "runtime"
        console.send_text(json.dumps({"type": "command", "cmd": "complete_step"}))
        got = json.loads(rt.receive_text())
        while got["type"] == "presence":
            got = json.loads(rt.receive_text())
        assert got["cmd"] == "complete_step"
    events = client.get(f"/api/sessions/{sid}?tail=10").json()["events"]
    types = [e["type"] for e in events]
    assert types == ["session_start", "questionnaire", "step_start"]
    assert all(e["session"] == sid for e in events)
    assert client.get("/api/instruments").json()["trust_jian"]["items"][0]["reverse"] is True


def test_live_transfer_endpoint_scores_placements(client, tiny_data):
    """The live pipeline on a target frame: placements come back in world and object coordinates and are
    classified against the annotated target (oracle segmentation, handcrafted features for speed)."""

    import numpy as np
    from PIL import Image

    from cwar.io.cameras import load_cameras
    from cwar.perception.features import HandcraftedFeatures
    from cwar.perception.masks import relabel
    from cwar.synth.dataset import load_label_png

    live = tiny_data["target"] / "live"
    cam = load_cameras(live / "cameras.json")[0]
    gt = load_label_png(live / "gt" / f"{cam.name}.png")
    service = client.app.state.transfer
    service.extractor = HandcraftedFeatures(device="cpu")
    service.segmenter = lambda img: relabel(gt)
    depth_mm = np.asarray(Image.open(live / "depth" / f"{cam.name}.png")).astype(np.float32) / 1000.0
    depth_mm[depth_mm <= 0] = np.nan
    img = (live / "rgb" / f"{cam.name}.png").read_bytes()
    r = client.post("/api/transfer", files={"image": ("f.png", img, "image/png"),
                                             "depth": ("d.f32", depth_mm.astype(np.float32).tobytes(), "application/octet-stream")},
                    data={"camera": json.dumps(cam.to_dict()), "reference": "cabinet/ref", "guidance": tiny_data["guidance"]["id"],
                          "target": "cabinet/t1", "object_to_world": json.dumps(np.eye(4).ravel(order="F").tolist())})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["n_segments"] > 3 and len(out["placements"]) == len(tiny_data["guidance"]["anchors"])
    scored = [p for p in out["placements"] if p.get("error_class") not in (None, "missing")]
    assert scored, out["placements"][:2]
    for p in scored:
        assert p["error_class"] in ("correct", "geometric", "semantic", "gross")
        assert len(p["xyz_object"]) == 3 and 0 <= p["confidence"] <= 1
        assert 0.0 <= p["placement_iou"] <= 1.0
    # a continuous 3D placement IoU (not just 0/1) for matched segments, as H3's study-side test needs
    assert any(p.get("placement_purity") is not None for p in scored)


def test_live_transfer_response_is_what_the_web_app_reads(client, tiny_data, monkeypatch):
    """The response of POST /api/transfer as the runtime uses it: where the matching ran, whether the canonical
    frame was used, the confirm flag, and candidates in display order (python/tests/test_transfer_service.py
    tests each of these in depth)."""
    import numpy as np

    monkeypatch.delenv("CWAR_TRANSFER_METHOD", raising=False)

    from cwar.io.cameras import load_cameras
    from cwar.perception.features import HandcraftedFeatures
    from cwar.perception.masks import relabel
    from cwar.synth.dataset import load_depth_png, load_label_png

    live = tiny_data["target"] / "live"
    cam = load_cameras(live / "cameras.json")[0]
    gt = load_label_png(live / "gt" / f"{cam.name}.png")
    service = client.app.state.transfer
    service.extractor = HandcraftedFeatures(device="cpu")
    service.segmenter = lambda img: relabel(gt)
    depth = np.nan_to_num(load_depth_png(live / "depth" / f"{cam.name}.png")).astype(np.float32)
    files = {"image": ("f.png", (live / "rgb" / f"{cam.name}.png").read_bytes(), "image/png"),
             "depth": ("d.f32", depth.tobytes(), "application/octet-stream")}
    form = {"camera": json.dumps(cam.to_dict()), "reference": "cabinet/ref", "guidance": tiny_data["guidance"]["id"]}
    r = client.post("/api/transfer", files=files, data={**form, "target": "cabinet/t1"})
    assert r.status_code == 200, r.text
    out = r.json()
    # no method was sent and CWAR_TRANSFER_METHOD is not set: the kind of the pair chooses, hybrid on a different model
    assert (out["method"], out["method_requested"], out["method_source"], out["method_fallback"]) == \
        ("hybrid", None, "pair_kind", None)
    assert out["frame"] == "object"
    assert (out["canonical"], out["canonical_reason"]) == (True, "both frames canonical"), "two procedural instances"
    assert out["model_source"] in ("ransac", "canonical") and out["fallback_hit_rate"] == 0.07
    assert {"support", "chance_support", "n_segments", "n_inliers", "model"} <= set(out)
    assert out["calibration"]["file"] is None and out["calibration"]["pair_kind"] == "different_model"
    for p in out["placements"]:
        assert p["truth_source"] == "spot", "the guidance package and the target name the same task"
        placed = p["xyz_object"] is not None
        assert p["confirm_required"] is (placed and (p["source"] != "match" or p["confidence"] < 0.6))
        assert [bool(c.get("placed")) for c in p["candidates"]] == ([True] + [False] * (len(p["candidates"]) - 1) if placed else
                                                                    [False] * len(p["candidates"]))
        if placed:
            assert p["candidates"][0]["xyz_object"] == p["xyz_object"] and p["xyz"] == p["xyz_object"]
            assert (p["true_rank"] == 1) == (p["landed_part"] == p["target_part"])
    # without a target nothing is known about the frame the camera is in, and nothing is scored
    bare = client.post("/api/transfer", files=files, data=form).json()
    assert (bare["canonical"], bare["canonical_reason"]) == (False, "no target given")
    assert all("error_class" not in p and "confirm_required" in p for p in bare["placements"])
    assert client.post("/api/transfer", files=files, data={**form, "canonical": "sometimes"}).status_code == 400
    assert client.post("/api/transfer", files=files, data={**form, "method": "magic"}).status_code == 400
    # a method that was asked for runs, and the response says that it was asked for
    asked = client.post("/api/transfer", files=files, data={**form, "target": "cabinet/t1", "method": "parts"}).json()
    assert (asked["method"], asked["method_requested"], asked["method_source"]) == ("parts", "parts", "request")


def test_live_blocks_in_plans(client, tiny_data):
    gid = tiny_data["guidance"]["id"]
    cfg = {"title": "live pilot", "factor": "anchoring", "conditions": ["live", "correct"], "tasks": [f"{gid}@cabinet/t1"],
           "n_participants": 2, "steps_per_block": 4}
    rep = client.post("/api/studies/livepilot/plans", json={"config": cfg}).json()
    assert rep["n_plans"] == 2
    plan = client.get("/api/studies/livepilot/plans/P01").json()
    live = [b for b in plan["blocks"] if b["condition"] == "live"][0]
    assert live["source"] == "live" and all(s["live"] and s["display"] is None for s in live["steps"])
