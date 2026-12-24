"""Helpers shared by the server, the evaluation and the annotation of real instances: candidates in display
order, ground-truth labels kept beside a splat, instance frames, guidance files and part-map stamps."""
import copy
import shutil

import numpy as np
import pytest

from cwar.io.ply import load_gaussians_ply, save_gaussians_ply
from cwar.lifting.merge import partmap_stamp
from cwar.pipeline import (GT_PART_FILE, author_guidance, guidance_file, instance_frame, load_instance_gaussians)
from cwar.transfer.placement import Placement
from cwar.util import dump_json, load_json


def cand(region, prob, xyz=None, uv=None):
    return {"region": region, "region_id": None if region < 0 else region + 1, "prob": prob, "uv": uv, "xyz": xyz}


A = cand(4, 0.55, [0.5, 0.5, 0.5], [50.0, 60.0])
B = cand(2, 0.30, [0.1, 0.2, 0.3], [10.0, 20.0])
HIDDEN = cand(-1, 0.78)


# ----------------------------------------------------------------------------- candidates in display order
def test_a_fallback_is_listed_first_as_its_own_candidate():
    """A fallback has no entry among the matcher's candidates; the first of those is another spot."""
    cands = [copy.deepcopy(HIDDEN), copy.deepcopy(A), copy.deepcopy(B)]
    pl = Placement("a1", 0, -1, None, [33.0, 44.0], [0.3, 0.4, 0.5], 0.07, "geometry", cands, p_not_visible=0.78)
    shown = pl.display_candidates()
    assert shown[0] == {"region": -1, "region_id": None, "prob": 0.07, "uv": [33.0, 44.0], "xyz": [0.3, 0.4, 0.5],
                        "placed": True}
    assert shown[1:] == [A, B], "the others keep the matcher's order; 'not visible' cannot be drawn and is left out"
    assert pl.candidates == [HIDDEN, A, B], "the placement's own list is not changed"


def test_a_first_choice_match_stays_first():
    pl = Placement("a1", 0, 4, 5, A["uv"], A["xyz"], 0.55, "match", [copy.deepcopy(A), copy.deepcopy(HIDDEN),
                                                                    copy.deepcopy(B)])
    shown = pl.display_candidates()
    assert shown == [dict(A, placed=True), B]
    assert all("placed" not in c for c in pl.candidates)


def test_a_second_choice_match_moves_to_the_front_without_a_duplicate():
    """The one-to-one assignment can give a part its second-best segment."""
    pl = Placement("a1", 0, 2, 3, B["uv"], B["xyz"], 0.30, "match", [copy.deepcopy(A), copy.deepcopy(B),
                                                                    copy.deepcopy(HIDDEN)])
    shown = pl.display_candidates()
    assert shown == [dict(B, placed=True), A]
    # the own entry is found by its region, not by where it lies
    moved = Placement("a1", 0, 2, 3, [11.0, 21.0], [0.11, 0.2, 0.3], 0.30, "match", [copy.deepcopy(A), copy.deepcopy(B)])
    assert moved.display_candidates() == [dict(B, placed=True), A]


def test_a_match_missing_from_a_cut_list_is_added():
    pl = Placement("a1", 0, 7, 8, [70.0, 80.0], [0.7, 0.8, 0.9], 0.12, "match", [copy.deepcopy(A), copy.deepcopy(B)])
    shown = pl.display_candidates()
    assert shown[0] == {"region": 7, "region_id": 8, "prob": 0.12, "uv": [70.0, 80.0], "xyz": [0.7, 0.8, 0.9],
                        "placed": True}
    assert shown[1:] == [A, B]


def test_nothing_placed_means_nothing_flagged():
    pl = Placement("a1", 0, -1, None, None, None, 0.0, "none", [copy.deepcopy(HIDDEN), copy.deepcopy(A)])
    assert pl.display_candidates() == [A]
    assert Placement("a1", 0, -1, None, None, None, 0.0, "none").display_candidates() == []


def test_a_placement_without_a_region_is_found_by_position():
    """Dense placements have no region: their own candidate is the one at the placed spot."""
    own = cand(-1, 0.2, [0.3, 0.4, 0.5], [33.0, 44.0])
    other = cand(-1, 0.25, [0.6, 0.4, 0.5], [90.0, 44.0])
    pl = Placement("a1", 3, -1, None, [33.0, 44.0], [0.3, 0.4, 0.5], 0.2, "dense", [copy.deepcopy(other),
                                                                                    copy.deepcopy(own)])
    assert pl.display_candidates() == [dict(own, placed=True), other]
    # in the image only (no depth): compared in pixels
    own2, other2 = cand(-1, 0.2, None, [33.4, 44.0]), cand(-1, 0.1, None, [36.0, 44.0])
    flat = Placement("a1", 3, -1, None, [33.0, 44.0], None, 0.2, "dense", [copy.deepcopy(other2), copy.deepcopy(own2)])
    assert flat.display_candidates() == [dict(own2, placed=True), other2]
    # 3D decides when both have it: 2 mm away is another spot, although it projects onto the same pixel
    near = cand(-1, 0.2, [0.3, 0.4, 0.502], [33.0, 44.0])
    apart = Placement("a1", 3, -1, None, [33.0, 44.0], [0.3, 0.4, 0.5], 0.2, "dense", [copy.deepcopy(near)])
    shown = apart.display_candidates()
    assert len(shown) == 2 and shown[0]["placed"] and shown[0]["xyz"] == [0.3, 0.4, 0.5] and shown[1] == near
    assert apart.display_candidates(tol_m=0.005) == [dict(near, placed=True)]


def test_a_placement_knows_whether_it_has_a_position_and_needs_confirming():
    """One rule for the server, the evaluation and the scripts: a guess always asks, a match asks when weak."""
    at = dict(uv=[33.0, 44.0], xyz=[0.3, 0.4, 0.5])
    match = Placement("a1", 0, 4, 5, confidence=0.7, source="match", **at)
    assert match.has_position() and not match.needs_confirmation(0.6) and match.needs_confirmation(0.71)
    assert not match.needs_confirmation(0.7), "at the threshold is not below it"
    for source in ("geometry", "dense"):
        guess = Placement("a1", 0, -1, None, confidence=0.99, source=source, **at)
        assert guess.needs_confirmation(0.6), "not a matched segment: a guess whatever number it carries"
    flat = Placement("a1", 0, 4, 5, [33.0, 44.0], None, 0.2, "match")
    assert flat.has_position() and flat.needs_confirmation(0.6), "a pixel without depth is a position"
    nothing = Placement("a1", 0, -1, None, None, None, 0.0, "none")
    assert not nothing.has_position() and not nothing.needs_confirmation(0.6), "nothing placed: nothing to confirm"
    assert "has_position" not in match.to_dict() and set(match.to_dict()) == set(Placement.__dataclass_fields__)


# ----------------------------------------------------------------------------- labels beside the splat
def test_labels_come_from_the_ply_or_from_the_file_beside_it(tiny_data, tmp_path):
    src = tiny_data["target"]
    g = load_gaussians_ply(src / "splat.ply")
    assert np.array_equal(load_instance_gaussians(src).extra["gt_part"], g.extra["gt_part"])
    # a real instance: the trainer's splat has no labels; hand annotation stores them beside it
    save_gaussians_ply(tmp_path / "splat.ply", g, include_extra=False)
    assert "gt_part" not in load_instance_gaussians(tmp_path).extra
    labels = np.asarray(g.extra["gt_part"], np.int64)
    labels[:5] = -1  # unlabelled Gaussians
    np.save(tmp_path / GT_PART_FILE, labels)
    got = load_instance_gaussians(tmp_path)
    assert got.extra["gt_part"].dtype == np.int32 and np.array_equal(got.extra["gt_part"], labels)
    assert np.allclose(got.means, g.means)
    np.save(tmp_path / GT_PART_FILE, labels[:-1])
    with pytest.raises(ValueError, match="another splat"):
        load_instance_gaussians(tmp_path)
    # labels inside the ply win over a file beside it
    both = tmp_path / "both"
    both.mkdir()
    shutil.copy(src / "splat.ply", both / "splat.ply")
    np.save(both / GT_PART_FILE, np.full(g.n, 7, np.int32))
    assert np.array_equal(load_instance_gaussians(both).extra["gt_part"], g.extra["gt_part"])


# ----------------------------------------------------------------------------- instance frames
def test_instance_frame(tiny_data, tmp_path):
    assert instance_frame(tiny_data["ref"]) == {"canonical": True, "source": "synthetic"}
    assert instance_frame(tmp_path) == {"canonical": False, "source": "unknown"}
    # a hand-annotated real instance has an object.json, but no generator parameters
    dump_json({"category": "espresso", "instance": "m1", "parts": [], "anchors_gt": []}, tmp_path / "object.json")
    assert instance_frame(tmp_path) == {"canonical": False, "source": "unknown"}
    # prep.json decides for a real capture, also against a synthetic-looking object.json
    shutil.copy(tiny_data["ref"] / "object.json", tmp_path / "object.json")
    assert instance_frame(tmp_path)["canonical"]
    dump_json({"normalised": None}, tmp_path / "prep.json")
    assert instance_frame(tmp_path) == {"canonical": False, "source": "prep"}
    dump_json({"scale": 1.0}, tmp_path / "prep.json")  # written before the frame could be normalised
    assert instance_frame(tmp_path) == {"canonical": False, "source": "prep"}
    dump_json({"normalised": {"yaw_deg": 19.5}}, tmp_path / "prep.json")
    assert instance_frame(tmp_path) == {"canonical": True, "source": "prep", "ambiguous": False}
    dump_json({"normalised": {"yaw_deg": 19.5, "ambiguous": True}}, tmp_path / "prep.json")
    assert instance_frame(tmp_path) == {"canonical": True, "source": "prep", "ambiguous": True}


# ----------------------------------------------------------------------------- guidance files and stamps
def test_guidance_file_per_part_map_folder(tmp_path):
    assert guidance_file(tmp_path) == tmp_path / "guidance.json"
    assert guidance_file(tmp_path, "lifted") == tmp_path / "guidance.json"
    assert guidance_file(tmp_path, "lifted_merged") == tmp_path / "guidance.lifted_merged.json"


def test_authored_package_names_its_task_and_part_map(tiny_data, tmp_path):
    ref, pm, pkg = tiny_data["ref"], tiny_data["partmap"], tiny_data["guidance"]
    assert pkg["id"] == pkg["task"] == "cabinet-doors"
    assert pkg["partmap"] == partmap_stamp(pm)
    assert [a["content"]["step"] for a in pkg["anchors"]] == [int(a["id"][1:]) for a in pkg["anchors"]]
    named = author_guidance(ref, pm, out=tmp_path / "g.json", guidance_id="cabinet-doors@ref")
    assert named["id"] == "cabinet-doors@ref" and named["task"] == "cabinet-doors"
    assert load_json(tmp_path / "g.json") == named
    assert {k: v for k, v in named.items() if k != "id"} == {k: v for k, v in pkg.items() if k != "id"}


def test_a_task_stored_with_the_instance_is_the_one_authored(tiny_data, tmp_path):
    """A hand-annotated machine carries its task (steps and their parts) in object.json."""
    ref, pm = tiny_data["ref"], tiny_data["partmap"]
    meta = load_json(ref / "object.json")
    assert "steps" not in meta["task"], "procedural instances name the task only; its steps come from TASKS"
    gt = meta["anchors_gt"]
    order = [k for k in (6, 0, 3) if gt[k]["position"] is not None]
    assert len(order) == 3
    meta["task"] = {"id": "own-task", "title": "Own task",
                    "steps": [{"text": f"own step {i}", "part": gt[k]["part"]} for i, k in enumerate(order)]}
    meta["anchors_gt"] = [dict(gt[k], step=i) for i, k in enumerate(order)]
    dump_json(meta, tmp_path / "object.json")
    shutil.copy(ref / "splat.ply", tmp_path / "splat.ply")
    pkg = author_guidance(tmp_path, pm, out=tmp_path / "g.json")
    assert pkg["id"] == pkg["task"] == "own-task" and pkg["title"] == "Own task"
    assert [s["text"] for s in pkg["steps"]] == ["own step 0", "own step 1", "own step 2"]
    assert [s["target_part"] for s in pkg["steps"]] == [gt[k]["part"] for k in order]
    for a, k in zip(pkg["anchors"], order):
        assert np.linalg.norm(np.asarray(a["position"]) - np.asarray(gt[k]["position"])) < 0.05


def test_exports_carry_frame_task_stamp_and_spots(tiny_data):
    data, pm = tiny_data["data"], tiny_data["partmap"]
    ref = load_json(data / "instances" / "cabinet" / "ref" / "partmap.json")
    assert ref["role"] == "reference" and ref["partmap_stamp"] == partmap_stamp(pm)
    assert ref["frame"] == {"canonical": True, "source": "synthetic"} and ref["task"] == "cabinet-doors"
    assert "spots" not in ref, "a reference is authored on; the right spots belong to targets"
    tgt = load_json(data / "instances" / "cabinet" / "t1" / "partmap.json")
    assert tgt["role"] == "target" and "partmap_stamp" not in tgt
    assert tgt["frame"] == {"canonical": True, "source": "synthetic"} and tgt["task"] == "cabinet-doors"
    gt = load_json(tiny_data["target"] / "object.json")["anchors_gt"]
    marked = [a for a in gt if a["position"] is not None]
    assert len(tgt["spots"]) == len(marked) > 0
    names = {p["id"]: p["name"] for p in tgt["parts"]}
    for s, a in zip(tgt["spots"], marked):
        assert s["step"] == a["step"] and s["part"] == a["part"] == names[s["part_id"]]
        assert s["part_id"] == a["part_id"] and np.allclose(s["position"], a["position"])
    assert sorted({s["step"] for s in tgt["spots"]})[0] == 0, "steps count from 0, like the task's steps"
    assert ref["model"] is None and tgt["model"] is None, "procedural instances have no product model"


def test_export_names_the_model_of_a_real_machine(tiny_data, tmp_path):
    from cwar.pipeline import export_web

    inst = tmp_path / "inst"
    inst.mkdir()
    shutil.copy(tiny_data["target"] / "splat.ply", inst / "splat.ply")
    meta = load_json(tiny_data["target"] / "object.json")
    meta["model"] = "Maker 123"
    dump_json(meta, inst / "object.json")
    web = export_web(inst, tmp_path / "out", use_gt_parts=True)
    assert web["model"] == "Maker 123" and load_json(tmp_path / "out" / "partmap.json")["model"] == "Maker 123"
