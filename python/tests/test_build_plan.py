"""scripts/real/build_plan.py on hand-made transfer files: what a baked step says about a placement without truth."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get("CWAR_BUILD_PLAN", ROOT / "scripts" / "real" / "build_plan.py"))
TARGET, REFERENCE = "espresso/t", "espresso/r"
NAMES = {0: "body", 1: "water_tank", 2: "pressure_gauge"}


def bake(tmp_path: Path, placements: list[dict]) -> list[dict]:
    """Run the script as the README does (from a folder whose data/instances holds the target's part map)."""
    inst = tmp_path / "data" / "instances" / TARGET
    inst.mkdir(parents=True)
    (inst / "partmap.json").write_text(json.dumps({"parts": [{"id": i, "name": n} for i, n in NAMES.items()]}))
    anchors = [{"id": p["anchor_id"], "part_name": "water_tank", "content": {"text": f"Step {k + 1}."}}
               for k, p in enumerate(placements)]
    (tmp_path / "guidance.json").write_text(json.dumps({"id": "g", "anchors": anchors}))
    (tmp_path / "transfer.json").write_text(json.dumps({"placements": placements}))
    done = subprocess.run([sys.executable, str(SCRIPT), "transfer.json", "guidance.json", TARGET, REFERENCE, "confirm", "plan.json"],
                          cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads((tmp_path / "plan.json").read_text())["blocks"][0]["steps"]


SPOT, ELSEWHERE = [0.05, 0.3, 0.13], [0.2, 0.1, 0.0]
UNSCORED = {"target_part": None, "landed_part": None, "error_class": None, "semantic_kind": None, "true_position": None,
            "distance_m": None, "truth_source": None}


def placement(anchor: str, **over) -> dict:
    return {"anchor_id": anchor, "ref_part": 0, "region": -1, "region_id": None, "uv": [1.0, 2.0], "xyz_object": SPOT,
            "confidence": 0.3, "source": "dense", "p_not_visible": 0.1, "confirm_required": True,
            "candidates": [{"region": -1, "prob": 0.3, "uv": [1.0, 2.0], "xyz_object": SPOT, "part": 2, "placed": True},
                           {"region": 3, "prob": 0.2, "uv": [5.0, 6.0], "xyz_object": ELSEWHERE, "part": 0}], **over}


def test_a_placement_without_truth_is_baked_as_unscored(tmp_path):
    steps = bake(tmp_path, [
        placement("a1", **UNSCORED),
        placement("a2", **UNSCORED, candidates=[{"region": -1, "prob": 0.3, "xyz_object": SPOT, "part": None, "placed": True}]),
        placement("a3", target_part=1, landed_part=2, error_class="semantic", semantic_kind="neighbor", true_position=ELSEWHERE,
                  distance_m=0.21, truth_source="spot"),
    ])
    d = steps[0]["display"]
    assert steps[0]["scored"] is False
    assert d["kind"] == "unscored" and d["error_class"] == "correct"
    # the marker sits on the part of the placement's own candidate, as the live path shows it
    assert (d["displayed_part"], d["displayed_name"]) == (2, "pressure_gauge")
    assert d["candidates"][0]["placed"] is True and d["candidates"][0]["part"] == 2
    assert d["offset_m"] is None and d["true_position"] is None
    # an own candidate on no part: -1, never null
    assert steps[1]["scored"] is False
    assert (steps[1]["display"]["displayed_part"], steps[1]["display"]["displayed_name"]) == (-1, "")
    # a scored step is baked as the server scored it
    s = steps[2]["display"]
    assert steps[2]["scored"] is True
    assert (s["kind"], s["error_class"], s["semantic_kind"]) == ("semantic", "semantic", "neighbor")
    assert (s["displayed_part"], s["displayed_name"], s["target_part"]) == (2, "pressure_gauge", 1)
    assert s["offset_m"] == 0.21 and s["true_position"] == ELSEWHERE


def test_a_step_with_nothing_placed_has_no_display_and_says_whether_it_had_truth(tmp_path):
    none = {"xyz_object": None, "uv": None, "source": "none", "candidates": []}
    steps = bake(tmp_path, [placement("a1", **UNSCORED, **none),
                            placement("a2", **none, target_part=1, landed_part=None, error_class="missing", true_position=SPOT,
                                      distance_m=None, truth_source="spot")])
    assert [st["display"] for st in steps] == [None, None]
    assert [st["scored"] for st in steps] == [False, True]
    assert [st["confirm_required"] for st in steps] == [False, False]
