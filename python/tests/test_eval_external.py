"""Pin positions read from files (``evaluation.external``, ``cwar eval-pairs --placements``): the file format,
the coverage rule, the scoring through the evaluation's own code, and a run that scores only the files.

On the three small procedural cabinets test_eval_pairs.py builds (a and b are one model, c another, "odd" is
annotated for another task). Handcrafted descriptor, ground-truth masks, CPU.
"""
import copy
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_eval_pairs import FILES, config, evaluated, machines, read_records, strict_json  # noqa: F401  (machines: the fixture)

from cwar.cli import build_parser, main
from cwar.evaluation import pairs as pairs_module
from cwar.evaluation.external import (PLACEMENTS_FORMAT, bind, load_placements, read_placements,
                                      validate_placements)
from cwar.evaluation.pairs import (PairConfig, PairEvaluation, discover_instances, pairs_markdown, prepare_pairs,
                                   validate_calibration)
from cwar.evaluation.run import ALL_METHODS, CategoryEval, external_placement, needs_live, summarize_methods
from cwar.pipeline import split_frames
from cwar.synth.dataset import load_depth_png
from cwar.util import dump_json, load_json

FRAMES = ("live_000", "live_001", "live_002")
STEPS = tuple(range(1, 11))


# ----------------------------------------------------------------------------- helpers
def document(rows: list, method: str = "hand", **top) -> dict:
    return {"format": "cw-placements", "version": 1, "method": method, **top, "placements": rows}


def placements_file(path: Path, rows: list, method: str = "hand", **top) -> str:
    dump_json(document(rows, method, **top), path)
    return str(path)


def right_pixels(root: Path, target: str, frame: str) -> dict:
    """{step counted from 1: [u, v]} of the right spot of every step in a frame of a target, kept inside the
    photo (a spot behind the camera or beside the photo is not asked for by any test)."""
    fr = next(f for f in split_frames(root / target, "live") if f["name"] == frame)
    cam = fr["camera"]
    out = {}
    for g in load_json(root / target / "object.json")["anchors_gt"]:
        uv, _ = cam.project(np.asarray(g["position"], float)[None])
        out[int(g["step"]) + 1] = [float(np.clip(uv[0][0], 0, cam.width - 1)), float(np.clip(uv[0][1], 0, cam.height - 1))]
    return out


def rows_at_the_right_spots(root: Path, target: str, frame: str, steps=STEPS, **more) -> list:
    """One placement per step, at the pixel of its right spot; ``frame`` may carry its extension."""
    px = right_pixels(root, target, Path(frame).stem)
    return [{"target": target, "frame": frame, "step": s, "uv": px[s], **more} for s in steps]


def of(records: list, method: str = "hand", **where) -> list:
    return [r for r in records if r["method"] == method and all(r[k] == v for k, v in where.items())]


def same(a, b) -> bool:
    """Equal values, a nan equal to a nan, lists and records one entry at a time."""
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


@pytest.fixture(scope="module")
def hand(machines, tmp_path_factory):
    """One file scored alone (no method of the evaluation runs), holding one case of every rule:

    * b, live_000: every step at its right pixel, no reference: for every reference of b;
    * b, live_001: steps 1 to 3 only, step 2 said to be "not visible", step 3 with nothing placed (uv null);
    * c, live_002: every step, for the reference a only;
    * nothing else: b live_002, c live_000 and live_001 and every frame of a are not covered.
    Only the placements of b, live_000 carry a confidence."""
    root = machines.root
    rows = rows_at_the_right_spots(root, "b", "live_000", confidence=0.8)
    few = rows_at_the_right_spots(root, "b", "live_001", steps=(1, 2, 3))
    few[1]["visible"] = False
    few[2]["uv"] = None
    rows += few + rows_at_the_right_spots(root, "c", "live_002.png", reference="a")
    base = tmp_path_factory.mktemp("hand")
    file = placements_file(base / "hand.json", rows, note="by hand")
    run = evaluated(machines, base / "out", methods=(), placements=(file,))
    run.file, run.rows = file, rows
    return run


# ----------------------------------------------------------------------------- 1. the file format
def test_a_valid_file_gives_its_placements_with_every_key(tmp_path):
    rows = [{"target": "b", "frame": "live_000", "step": 2, "uv": [612.4, 705], "confidence": 0.9, "visible": True,
             "reference": "a", "note": "the round button"},
            {"target": "b", "frame": "live_001.png", "step": 1, "uv": None}]
    got = validate_placements(document(rows, note="free text", model="anything else is not looked at"))
    assert got == [{"target": "b", "frame": "live_000", "step": 2, "uv": [612.4, 705.0], "confidence": 0.9,
                    "visible": True, "reference": "a"},
                   {"target": "b", "frame": "live_001.png", "step": 1, "uv": None, "confidence": None, "visible": None,
                    "reference": None}]
    m = load_placements(placements_file(tmp_path / "f.json", rows, "ai_text-v2.1", note="free text"))
    assert (m.name, m.note, m.placements, m.path) == ("ai_text-v2.1", "free text", got, (tmp_path / "f.json").as_posix())
    assert m.tables == {} and m.for_pair("a", "b") == {}, "nothing is sorted by pair before the file meets a run"
    assert PLACEMENTS_FORMAT == "cw-placements"


ROW = {"target": "b", "frame": "live_000", "step": 2, "uv": [10.0, 20.0]}


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="cw-clicks"), r"is not a cw-placements file \(its \"format\" is 'cw-clicks'\)"),
    (lambda d: d.update(version=2), "version 2 of cw-placements is not supported"),
    (lambda d: d.update(version=True), "version True of cw-placements is not supported"),
    (lambda d: d.pop("method"), r"\"method\" must be a name .* not None"),
    (lambda d: d.update(method="two words"), r"\"method\" must be a name .* not 'two words'"),
    (lambda d: d.update(method="../up"), r"\"method\" must be a name"),
    (lambda d: d.update(method="None"), r"\"method\" must be a name .* other than none and pooled"),
    (lambda d: d.update(note=3), r"\"note\" must be text"),
    (lambda d: d.pop("placements"), r"\"placements\" must be a list with at least one placement"),
    (lambda d: d.update(placements=[]), r"\"placements\" must be a list with at least one placement"),
    (lambda d: d["placements"].append("b live_000 2"), "placement 2 must be an object"),
    (lambda d: d["placements"][0].update(confidance=0.9), "placement 1 has the unknown key 'confidance'; the keys are target, frame"),
    (lambda d: d["placements"][0].pop("target"), r"placement 1 needs \"target\": the name of the target instance, not None"),
    (lambda d: d["placements"][0].update(frame=7), r"placement 1 needs \"frame\": the name of a frame, not 7"),
    (lambda d: d["placements"][0].update(step=0), r"placement 1 needs \"step\": the step number counted from 1, not 0"),
    (lambda d: d["placements"][0].update(step="2"), r"placement 1 needs \"step\": .* not '2'"),
    (lambda d: d["placements"][0].update(step=1.5), r"placement 1 needs \"step\": .* not 1.5"),
    (lambda d: d["placements"][0].update(step=True), r"placement 1 needs \"step\": .* not True"),
    (lambda d: d["placements"][0].pop("uv"), r"placement 1 needs \"uv\": the pixel \[u, v\], or null when nothing was placed"),
    (lambda d: d["placements"][0].update(uv=[10.0]), r"placement 1: \"uv\" must be two numbers \[u, v\] or null"),
    (lambda d: d["placements"][0].update(uv=["10", 20]), r"placement 1: \"uv\" must be two numbers"),
    (lambda d: d["placements"][0].update(uv=[float("nan"), 20.0]), r"placement 1: \"uv\" must be two numbers"),
    (lambda d: d["placements"][0].update(uv={"u": 1, "v": 2}), r"placement 1: \"uv\" must be two numbers"),
    (lambda d: d["placements"][0].update(confidence=1.5), r"placement 1: \"confidence\" must be a number in \[0, 1\] or left out, not 1.5"),
    (lambda d: d["placements"][0].update(confidence="high"), r"placement 1: \"confidence\" must be a number"),
    (lambda d: d["placements"][0].update(confidence=True), r"placement 1: \"confidence\" must be a number"),
    (lambda d: d["placements"][0].update(visible="no"), r"placement 1: \"visible\" must be true or false or left out, not 'no'"),
    (lambda d: d["placements"][0].update(reference=""), r"placement 1: \"reference\" must be the name of a reference instance"),
])
def test_a_file_that_breaks_the_format_is_refused_in_one_line(change, message):
    d = document([dict(ROW)])
    assert validate_placements(copy.deepcopy(d), "f.json"), "the document is valid before the change"
    change(d)
    with pytest.raises(ValueError, match=message) as stop:
        validate_placements(d, "f.json")
    assert str(stop.value).startswith("f.json") and "\n" not in str(stop.value)
    with pytest.raises(ValueError, match="f.json is not a cw-placements file: not an object"):
        validate_placements([d], "f.json")


def test_a_file_that_cannot_be_read_and_a_name_that_is_taken_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="the placements file .*nowhere.json does not exist"):
        load_placements(tmp_path / "nowhere.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{\"format\": ", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json is not a JSON file: "):
        load_placements(broken)
    one = placements_file(tmp_path / "one.json", [ROW], "hand")
    two = placements_file(tmp_path / "two.json", [ROW], "hand")
    other = placements_file(tmp_path / "other.json", [ROW], "ai_text")
    assert [m.name for m in read_placements([one, other], ALL_METHODS)] == ["hand", "ai_text"]
    with pytest.raises(ValueError, match="two.json and .*one.json are both for the method 'hand': every file needs its own"):
        read_placements([one, other, two], ALL_METHODS)
    for builtin in ("full", "hybrid", "dense", "manual"):
        taken = placements_file(tmp_path / "taken.json", [ROW], builtin)
        with pytest.raises(ValueError, match=f"taken.json: its method is called '{builtin}', the name of a built-in method"):
            read_placements([taken], ALL_METHODS)
    assert read_placements([], ALL_METHODS) == []


def test_method_names_that_differ_only_in_their_case_are_one_name(machines, tmp_path):
    """The method names its profile file, and on a file system that ignores case "Full.json" is "full.json": the
    profile of the file's method replaced that of the built-in one without a word (seen on Windows)."""
    taken = placements_file(tmp_path / "taken.json", [ROW], "Full")
    with pytest.raises(ValueError, match="taken.json: its method is called 'Full', which differs from the built-in "
                                         "method 'full' only in its case; give it another name") as stop:
        read_placements([taken], ALL_METHODS)
    assert "\n" not in str(stop.value)
    one = placements_file(tmp_path / "one.json", [ROW], "AI_text")
    two = placements_file(tmp_path / "two.json", [ROW], "ai_text")
    with pytest.raises(ValueError, match="two.json and .*one.json are for the methods 'ai_text' and 'AI_text', which differ "
                                         "only in their case: every file needs its own method name") as stop:
        read_placements([one, two], ALL_METHODS)
    assert "\n" not in str(stop.value)
    assert [m.name for m in read_placements([one], ALL_METHODS)] == ["AI_text"], "a name may have capitals"
    # the command says it in one line, before anything is written
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--out", str(tmp_path / "out"), "--masks", "gt",
              "--features", "handcrafted", "--methods", "full", "--placements", taken])
    assert str(stop.value).startswith("eval-pairs: ") and "only in its case" in str(stop.value) and "\n" not in str(stop.value)
    assert not (tmp_path / "out").exists()


def test_a_file_saved_with_a_byte_order_mark_is_read(tmp_path):
    """Notepad and PowerShell 5 write "UTF-8" with a byte-order mark; a file a person made there is a valid file."""
    file = tmp_path / "bom.json"
    file.write_text(json.dumps(document([ROW], note="na\u00efve")), encoding="utf-8-sig")
    assert file.read_bytes().startswith(b"\xef\xbb\xbf")
    m = load_placements(file)
    assert (m.name, m.note, len(m.placements)) == ("hand", "na\u00efve", 1)


# ----------------------------------------------------------------------------- 2. a file against a run
@pytest.mark.parametrize("rows, message", [
    ([dict(ROW, target="zzz")], r"placement 1 \(zzz live_000 step 2\) names a target this run does not evaluate; its targets are a, b, c"),
    ([dict(ROW, target="odd")], "names a target this run does not evaluate"),  # annotated for another task: in no pair
    ([dict(ROW, frame="live_009")], r"placement 1 \(b live_009 step 2\) names a frame b/live/ does not have \(its frames are named like 'live_000'\)"),
    ([dict(ROW, reference="zzz")], r"is for the reference 'zzz', which this run does not pair with b; its references are a, b, c"),
    ([dict(ROW, reference="odd")], "is for the reference 'odd', which this run does not pair with b"),
    ([dict(ROW, step=11)], r"placement 1 \(b live_000 step 11\): the guidance has no step 11; its steps are 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"),
    ([dict(ROW, uv=[640.0, 480.0])], r"the pixel \(640, 480\) is outside the 160 x 120 photo; give pixels of the photo as the instance stores it"),
    ([dict(ROW, uv=[-1.0, 5.0])], "is outside the 160 x 120 photo"),
    ([ROW, dict(ROW, step=3), dict(ROW, frame="live_000.png", uv=None)],
     r"placement 3 \(b live_000.png step 2\) is the second placement for that frame and step in the pair a -> b \(the first is placement 1\)"),
    ([dict(ROW, reference="c"), ROW], r"placement 2 .* is the second placement for that frame and step in the pair c -> b \(the first is placement 1\)"),
])
def test_a_file_that_does_not_fit_the_run_is_refused_before_any_frame_is_read(machines, tmp_path, monkeypatch, rows, message):
    def no_frame(*args, **kw):
        raise AssertionError("a frame was read before the placements were checked")
    monkeypatch.setattr(CategoryEval, "frames", no_frame)
    file = placements_file(tmp_path / "f.json", rows)
    with pytest.raises(ValueError, match=message) as stop:
        prepare_pairs(machines.root, config(methods=("full",), placements=(file,), n_boot=0), extractor=machines.ext)
    assert str(stop.value).startswith((tmp_path / "f.json").as_posix() + ": placement ") and "\n" not in str(stop.value)
    # the command says the same in one line and writes nothing
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--out", str(tmp_path / "out"), "--masks", "gt",
              "--features", "handcrafted", "--methods", "none", "--placements", file])
    assert str(stop.value).startswith("eval-pairs: ") and re.search(message, str(stop.value)) and "\n" not in str(stop.value)
    assert not (tmp_path / "out").exists()


def test_bind_sorts_the_placements_by_pair_and_frame():
    """The coverage rule on plain inputs: a placement without a reference goes to every pair of its target, one
    with a reference to that pair only, and a frame is covered for a pair when it holds a placement for it."""
    pairs = {(r, t): {"steps": {1, 2, 3}, "skipped": {3} if t == "c" else set()} for r in "ab" for t in "abc"}
    frames = {t: {"all": {"f0": (160, 120), "f1": (160, 120), "f2": (160, 120)}, "evaluated": {"f0", "f1"}} for t in "abc"}
    rows = [{"target": "b", "frame": "f0", "step": 1, "uv": [1, 2]}, {"target": "b", "frame": "f0.png", "step": 2, "uv": None},
            {"target": "b", "frame": "f1", "step": 1, "uv": [3, 4], "reference": "a"},
            {"target": "c", "frame": "f0", "step": 3, "uv": [5, 6]},  # a step without a usable spot on c
            {"target": "c", "frame": "f2", "step": 1, "uv": [7, 8]},  # a frame the run does not evaluate
            {"target": "a", "frame": "f1", "step": 2, "uv": [160, 120], "reference": "b"}]  # the far corner is inside
    m = load_placements_from(rows)
    assert bind(m, pairs, frames) is m
    entry = {i: m.placements[i] for i in range(len(rows))}
    assert m.tables == {("a", "b"): {"f0": {1: entry[0], 2: entry[1]}, "f1": {1: entry[2]}},
                        ("b", "b"): {"f0": {1: entry[0], 2: entry[1]}},
                        ("a", "c"): {"f0": {3: entry[3]}}, ("b", "c"): {"f0": {3: entry[3]}},
                        ("b", "a"): {"f1": {2: entry[5]}}}
    assert m.for_pair("b", "b") == {"f0": {1: entry[0], 2: entry[1]}} and m.for_pair("a", "a") == {}
    assert m.left_out == {"frame_not_evaluated": 1, "step_without_spot": 1}


def load_placements_from(rows: list, method: str = "hand"):
    from cwar.evaluation.external import ExternalMethod

    return ExternalMethod(method, "f.json", "", validate_placements(document(rows, method), "f.json"))


# ----------------------------------------------------------------------------- 3. coverage
def test_a_method_is_evaluated_only_in_the_frames_its_file_covers(hand):
    recs = hand.records
    assert {r["method"] for r in recs} == {"hand"} and {r["source"] for r in recs} == {"external"}
    covered = {(r["reference"], r["target"], r["frame"]) for r in recs}
    # without a reference: under every reference of b; with one: in that pair alone
    assert covered == {(ref, "b", f) for ref in "abc" for f in ("live_000", "live_001")} | {("a", "c", "live_002")}
    for key in covered:
        got = of(recs, reference=key[0], target=key[1], frame=key[2])
        assert sorted(r["step"] for r in got) == list(STEPS), "one record per step of a covered frame"
    assert len(recs) == 7 * 10
    # the frame named with its extension is the frame
    assert {r["frame"] for r in of(recs, target="c")} == {"live_002"}
    # every record says which pair, which kind of pair and which run it belongs to; nothing was calibrated for it
    kinds = {("a", "b"): "same_model", ("b", "b"): "same_machine", ("c", "b"): "different_model", ("a", "c"): "different_model"}
    for r in recs:
        assert r["pair_kind"] == kinds[(r["reference"], r["target"])] and r["calibrated_on"] == []
        assert r["fold"] == f"leave-out:{r['target']}" and r["split"] == "test" and r["category"] == "cabinet"
        assert (r["model_source"], r["n_inliers"], r["support"], r["true_rank"]) == (None, None, None, None)


def test_a_step_left_out_of_a_covered_frame_is_missing(hand):
    for ref in "abc":
        got = {r["step"]: r for r in of(hand.records, reference=ref, target="b", frame="live_001")}
        assert sorted(got) == list(STEPS)
        for step in (1, 2):
            assert got[step]["placed"] and got[step]["error_class"] != "missing" and got[step]["uv"] is not None
        for step in range(3, 11):  # step 3 was given with uv null, the others not at all: nothing placed either way
            r = got[step]
            assert (r["placed"], r["error_class"], r["uv"], r["xyz"], r["landed_part"]) == (False, "missing", None, None, None)
            assert r["source"] == "external" and r["confidence"] is None and np.isnan(r["distance_m"])
            assert not (r["part_hit"] or r["within_2cm"] or r["within_3cm"] or r["within_5cm"] or r["pck10"])
    # "missing" is in the summary like any method's, over the anchors whose spot is visible
    s = hand.summary["kinds"]["pooled"]["methods"]["hand"]
    visible = [r for r in hand.records if r["gt_visible"]]
    assert s["n"] == len(visible) and s["missing"] == pytest.approx(np.mean([r["error_class"] == "missing" for r in visible]))
    assert s["missing"] > 0 and s["n_placed"] == sum(r["placed"] for r in visible)


def test_what_the_file_says_about_seeing_the_spot_is_recorded_and_the_pin_is_scored(hand):
    said = {(r["frame"], r["step"]): r["p_not_visible"] for r in of(hand.records, reference="a", target="b")}
    assert said[("live_001", 2)] == 1.0, "visible: false"
    assert said[("live_001", 1)] is None and said[("live_000", 1)] is None and said[("live_001", 5)] is None, "not said"
    r = of(hand.records, reference="a", target="b", frame="live_001", step=2)[0]
    assert r["placed"] and r["error_class"] != "missing" and r["uv"] == hand.rows[11]["uv"]
    assert external_placement({"id": "a1", "part_id": 3}, {"uv": [1.0, 2.0], "visible": True}).p_not_visible == 0.0
    pl = external_placement({"id": "a1", "part_id": 3}, None)
    assert (pl.anchor_id, pl.ref_part, pl.uv, pl.xyz, pl.confidence, pl.source, pl.candidates) == ("a1", 3, None, None, None, "external", [])
    entry = hand.summary["external"][0]
    assert entry["said_not_visible"] == 3, "the one placement, under the three references of b"


# ----------------------------------------------------------------------------- 4. scoring
def test_a_pin_is_lifted_with_the_depth_of_the_frame_and_measured_against_the_right_spot(machines, hand):
    """The score of every placed record, recomputed here from the files of the target: the pixel is taken to 3D
    with the depth at it, and the distance is the one to the marked spot of the step."""
    checked = 0
    for target in ("b", "c"):
        spots = {int(g["step"]) + 1: np.asarray(g["position"], float)
                 for g in load_json(machines.root / target / "object.json")["anchors_gt"]}
        for fr in split_frames(machines.root / target, "live"):
            depth, cam = load_depth_png(fr["depth"]), fr["camera"]
            for r in of(hand.records, target=target, frame=fr["name"]):
                if not r["placed"]:
                    continue
                u, v = r["uv"]
                d = depth[int(v), int(u)]
                assert np.isfinite(d), "the right spot of a procedural step is on the object"
                xyz = cam.unproject(np.array([[u, v]]), np.array([d]))[0]
                assert np.allclose(r["xyz"], xyz, atol=1e-9)
                dist = float(np.linalg.norm(xyz - spots[r["step"]]))
                assert r["distance_m"] == pytest.approx(dist, abs=1e-9)
                assert (r["within_2cm"], r["within_3cm"], r["within_5cm"]) == (dist <= 0.02, dist <= 0.03, dist <= 0.05)
                assert r["part_hit"] == (r["landed_part"] == r["target_part"])
                if r["part_hit"]:
                    assert r["error_class"] == ("correct" if dist <= 0.03 else "geometric")
                else:
                    assert r["error_class"] in ("semantic", "gross", "geometric")
                checked += 1
    assert checked == 3 * (10 + 2) + 10
    # pins at the right pixels of spots that can be seen are mostly right, and none is far: the pixels are read in
    # the photo's own frame. Not all are right: a hinge seen through the visibility tolerance has the door's depth.
    seen = [r for r in hand.records if r["gt_visible"] and r["placed"]]
    assert len(seen) >= 20 and np.mean([r["error_class"] == "correct" for r in seen]) > 0.5
    assert max(r["distance_m"] for r in seen) < 0.08


SCORE = ("anchor", "step", "target_part", "gt_visible", "gt_hidden", "placed", "uv", "xyz", "landed_part", "error_class",
         "semantic_kind", "geometric_kind", "distance_m", "distance_px", "distance_norm", "pck05", "pck10", "part_hit",
         "within_2cm", "within_3cm", "within_5cm", "landed_rest", "landed_unlabelled", "confidence", "category",
         "reference", "target", "frame", "split", "canonical", "pair_kind", "fold")


def test_a_pixel_from_a_file_is_scored_exactly_as_the_same_pixel_of_a_method(machines, tmp_path):
    """The single-frame baseline places pixels and nothing else. Its pixels, written to a file and read back,
    must get its scores: the two go through one piece of code. And a file changes nothing for the methods
    that run beside it."""
    kw = dict(names=["a", "b"], methods=("single_frame", "full"), calibration="none", max_frames=2, n_boot=0)
    own = evaluated(machines, tmp_path / "own", **kw)
    pixels = of(own.records, "single_frame")
    assert len(pixels) == 4 * 2 * 10 and len({r["error_class"] for r in pixels}) > 1, "right and wrong pixels"
    file = placements_file(tmp_path / "copy.json", [
        {"target": r["target"], "frame": r["frame"], "step": r["step"], "uv": r["uv"], "confidence": r["confidence"],
         "reference": r["reference"]} for r in pixels], "copy")
    alone = evaluated(machines, tmp_path / "alone", names=["a", "b"], methods=(), placements=(file,), calibration="none",
                      max_frames=2, n_boot=0)
    assert len(alone.records) == len(pixels) and {r["method"] for r in alone.records} == {"copy"}
    for a, b in zip(pixels, alone.records):
        assert all(same(a[k], b[k]) for k in SCORE), [k for k in SCORE if not same(a[k], b[k])]
        assert (b["source"], b["calibrated_on"], b["true_rank"]) == ("external", [], None)
    for key in ("correct", "geometric", "semantic", "gross", "missing", "part_hit", "within_3cm", "n", "auroc_correct", "ece_correct"):
        for kind in ("pooled", "same_machine", "same_model"):
            assert same(alone.summary["kinds"][kind]["methods"]["copy"][key],
                        own.summary["kinds"][kind]["methods"]["single_frame"][key]), key
    # beside the methods: their records are what they are without the file, and the file's are what they are alone
    beside = evaluated(machines, tmp_path / "beside", placements=(file,), **kw)
    assert same([r for r in beside.records if r["method"] != "copy"], own.records)
    assert same(of(beside.records, "copy"), alone.records)
    assert [r["method"] for r in beside.records[:3]] == ["single_frame", "full", "copy"], "after the methods, per anchor"
    assert beside.summary["config"]["methods"] == ["single_frame", "full"]
    assert beside.summary["config"]["placements"] == [Path(file).as_posix()]
    assert set(beside.summary["kinds"]["pooled"]["methods"]) == {"single_frame", "full", "copy"}


def test_nothing_is_fitted_for_or_from_a_file(machines, tmp_path):
    """The calibration, the folds and the show threshold of a run are those of the run without the file, and
    the show threshold cannot be asked for a file's method."""
    rows = [x for t in ("a", "b") for f in FRAMES[:2] for x in rows_at_the_right_spots(machines.root, t, f, confidence=0.99)]
    file = placements_file(tmp_path / "sure.json", rows, "sure")
    kw = dict(names=["a", "b"], methods=("full", "hybrid"), max_frames=2, n_boot=0, min_n=5)
    plain, beside = evaluated(machines, tmp_path / "plain", **kw), evaluated(machines, tmp_path / "beside", placements=(file,), **kw)
    assert beside.summary["folds"] == plain.summary["folds"]
    assert beside.summary["calibration_all_pairs"] == plain.summary["calibration_all_pairs"]
    for key in ("show_threshold", "show_threshold_held_out"):
        assert beside.summary[key] == plain.summary[key] and beside.summary[key]["method"] == "hybrid"
    drop = lambda cal: {k: v for k, v in cal.items() if k != "created_from"}  # noqa: E731  (it holds the time)
    assert drop(beside.calibration) == drop(plain.calibration)
    shown = [json.loads(line) for line in (beside.out / "records_show.jsonl").read_text(encoding="utf-8").splitlines()]
    assert shown and {r["method"] for r in shown} == {"hybrid"}
    assert len(of(beside.records, "sure")) == 4 * 2 * 10 and all(r["calibrated_on"] == [] for r in of(beside.records, "sure"))
    assert all(r["calibrated_on"] for r in beside.records if r["method"] != "sure")
    with pytest.raises(ValueError, match="the show method must be a matcher or a dense method that runs"):
        PairConfig(methods=("full",), placements=(file,), show_method="sure").check()
    with pytest.raises(ValueError, match="the show method must be"):
        PairConfig(methods=(), placements=(file,), show_method="sure").check()


# ----------------------------------------------------------------------------- 5. confidence
def test_a_record_without_a_confidence_is_left_out_of_the_confidence_measures(hand):
    with_conf = [r for r in hand.records if r["confidence"] is not None]
    assert {(r["target"], r["frame"]) for r in with_conf} == {("b", "live_000")} and all(r["confidence"] == 0.8 for r in with_conf)
    assert hand.summary["external"][0]["with_confidence"] == len(with_conf) == 30
    per_pair = {(p["reference"], p["target"]): p["methods"].get("hand") for p in hand.summary["pairs"]}
    none = per_pair[("a", "c")]  # the placements of c carry no confidence at all
    assert none["n_confidence"] == 0 and none["n"] > 0
    for key in ("ece", "auroc_correct", "ece_correct", "auroc_correct_placed", "ece_correct_placed"):
        assert none[key] is None, f"{key}: nothing to grade, and the file says null for what is not a number"
    assert none["by_source"]["external"]["mean_confidence"] is None and none["by_source"]["external"]["n"] == none["n"]
    some = per_pair[("a", "b")]
    visible = [r for r in of(hand.records, reference="a", target="b") if r["gt_visible"]]
    known = [r for r in visible if r["confidence"] is not None]
    assert some["n"] == len(visible) > some["n_confidence"] == len(known) > 0
    assert some["ece_correct"] == pytest.approx(abs(0.8 - np.mean([r["error_class"] == "correct" for r in known])))
    assert some["by_source"]["external"]["mean_confidence"] == pytest.approx(0.8)
    # in the report a measure without a confidence behind it is a dash, not a zero
    only_c = dict(hand.summary, pairs=[p for p in hand.summary["pairs"] if p["target"] == "c"],
                  kinds={k: dict(v, methods={"hand": none} if v["methods"] else {}) for k, v in hand.summary["kinds"].items()})
    row = next(ln for ln in pairs_markdown(only_c).splitlines() if ln.startswith("| different_model | hand |"))
    assert row.split(" | ")[-3:-1] == ["-", "-"], "AUROC and ECE"


def test_the_summary_of_methods_takes_records_with_and_without_a_confidence():
    def rec(method, confidence, error_class, frame):
        return {"method": method, "category": "cabinet", "reference": "a", "target": "b", "frame": frame, "gt_visible": True,
                "error_class": error_class, "confidence": confidence, "source": "external", "placement_iou": float("nan"),
                "distance_m": 0.01 if error_class == "correct" else 0.2, "pck05": True, "pck10": True,
                "part_hit": error_class == "correct", "within_2cm": error_class == "correct",
                "within_3cm": error_class == "correct", "within_5cm": error_class == "correct"}
    recs = [rec("zeta", None, "correct", "f0"), rec("zeta", None, "gross", "f1"), rec("zeta", None, "missing", "f1"),
            rec("alpha", 0.9, "correct", "f0"), rec("alpha", None, "gross", "f1"), rec("alpha", 0.3, "gross", "f1"),
            rec("full", 0.5, "correct", "f0")]
    s = summarize_methods(recs, n_boot=0)
    assert list(s) == ["full", "alpha", "zeta"], "the evaluation's own methods first, then the others by name"
    z, a = s["zeta"]["all"], s["alpha"]["all"]
    assert (z["n"], z["n_placed"], z["n_confidence"], z["correct"]) == (3, 2, 0, pytest.approx(1 / 3))
    assert all(np.isnan(z[k]) for k in ("ece", "auroc_correct", "ece_correct", "auroc_correct_placed", "ece_correct_placed"))
    assert np.isnan(z["by_source"]["external"]["mean_confidence"])
    assert (a["n"], a["n_confidence"], a["auroc_correct"]) == (3, 2, 1.0)
    assert a["ece_correct"] == pytest.approx(0.5 * abs(0.9 - 1.0) + 0.5 * abs(0.3 - 0.0))
    assert a["by_source"]["external"]["mean_confidence"] == pytest.approx(0.6)
    assert s["full"]["all"]["n_confidence"] == 1 and s["full"]["all"]["ece_correct"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------- 6. the report
def test_the_summary_shows_how_much_of_the_photos_a_file_covers(hand):
    s = hand.summary
    assert s["config"]["methods"] == [] and s["config"]["placements"] == [Path(hand.file).as_posix()]
    entry, = s["external"]
    assert {k: entry[k] for k in ("method", "file", "note", "placements", "records", "frames", "left_out")} == {
        "method": "hand", "file": Path(hand.file).as_posix(), "note": "by hand", "placements": 23, "records": 70, "frames": 7,
        "left_out": {"frame_not_evaluated": 0, "step_without_spot": 0}}
    assert {k: s["kinds"][k]["external"]["hand"] for k in s["kinds"]} == {
        "pooled": {"frames": 7, "records": 70}, "same_machine": {"frames": 2, "records": 20},
        "same_model": {"frames": 2, "records": 20}, "different_model": {"frames": 3, "records": 30}}
    for p in s["pairs"]:
        want = {("a", "b"): 2, ("b", "b"): 2, ("c", "b"): 2, ("a", "c"): 1}.get((p["reference"], p["target"]), 0)
        assert p["external"]["hand"] == {"frames": want, "records": 10 * want} and p["n_records"] == 10 * want
        assert ("hand" in p["methods"]) == (want > 0)
    for kind in ("pooled", "same_machine", "same_model", "different_model"):
        got = s["kinds"][kind]["methods"]["hand"]
        sel = [r for r in hand.records if r["gt_visible"] and kind in ("pooled", r["pair_kind"])]
        assert got["n"] == len(sel) and got["correct"] == pytest.approx(np.mean([r["error_class"] == "correct" for r in sel]))
        assert got["n_frames"] == len({(r["target"], r["frame"]) for r in sel})
    md = (hand.out / "summary.md").read_text(encoding="utf-8")
    assert md == pairs_markdown(s) and md.isascii()
    lines = md.splitlines()
    n = s["kinds"]["different_model"]["methods"]["hand"]["n"]
    assert any(ln.startswith(f"| different_model | hand | 4 | 3 of 12 | {n} |") for ln in lines), "covered frames of those of the kind"
    assert any(ln.startswith("| all pairs | hand | 9 | 7 of 27 |") for ln in lines)
    pair_n = {(p["reference"], p["target"]): p["methods"]["hand"]["n"] for p in s["pairs"] if "hand" in p["methods"]}
    assert any(ln.startswith("| a | c | different_model | 3 |") and ln.endswith(f"(n {pair_n[('a', 'c')]}, 1 of 3 frames) |") for ln in lines)
    assert any(ln.startswith("| a | a | same_machine | 3 | 0 | - |") for ln in lines), "a pair the file does not cover"
    at = lines.index("## Placements from files")
    assert "evaluated on a pair only in the frames its file covers" in lines[at + 2]
    assert lines[at + 4].startswith("| method | file | placements in the file | pair frames covered | records | n (visible spots) |")
    total = s["kinds"]["pooled"]["methods"]["hand"]
    assert lines[at + 6].startswith(f"| hand | {Path(hand.file).as_posix()} | 23 | 7 of 27 | 70 | {total['n']} | {total['missing']:.2f} | 30 | 3 | 0 | by hand |")
    assert "No method of the evaluation itself was run" in lines[2] and not any(ln.startswith("Calibration: ") for ln in lines)
    assert "### Show threshold" not in md and "## Leave-machine-out folds" not in md
    assert lines[lines.index("## Calibration (calibration.json)") + 2].startswith("No method of the evaluation itself was run, so nothing was fitted")
    # the pairs of a the file says nothing about are named, with the reason
    for pair in ("a -> a", "b -> a", "c -> a", "b -> c", "c -> c"):
        assert any(w.startswith(f"{pair}: no record (no method of the evaluation runs, and no placements file covers a "
                                f"frame of the pair)") for w in s["warnings"])
    assert not any("fold leave-out" in w or w.startswith("calibration.json") for w in s["warnings"])


def test_the_report_says_when_placements_name_no_reference(machines, hand, tmp_path):
    """A placement without a reference is scored under every reference of its target, so the method's rows for
    two kinds of pair are the same pins and "all pairs" counts each once per reference. The report has to say
    so, or two rows read as two results."""
    assert hand.summary["external"][0]["without_reference"] == 13, "b live_000 (10) and live_001 (3); c names a"
    lines = (hand.out / "summary.md").read_text(encoding="utf-8").splitlines()
    said = [ln for ln in lines if ln.startswith("Placements that name no reference: ")]
    assert len(said) == 1 and said[0].startswith("Placements that name no reference: hand (13 of 23). ")
    assert "hold the same pins, not two results" in said[0] and "once per reference" in said[0]
    assert lines.index(said[0]) > lines.index("## Placements from files")
    # the pins of b, live_000 are the same records under each of its three references, which is what the line says
    per_ref = [[[r["step"], r["uv"], r["error_class"], r["distance_m"]] for r in of(hand.records, reference=ref, target="b",
                                                                                 frame="live_000")] for ref in "abc"]
    assert same(per_ref[0], per_ref[1]) and same(per_ref[0], per_ref[2]) and len(per_ref[0]) == 10
    # a file whose placements all name their reference gets no such line
    rows = rows_at_the_right_spots(machines.root, "b", "live_000", reference="a")
    run = evaluated(machines, tmp_path / "out", names=["a", "b"], methods=(),
                    placements=(placements_file(tmp_path / "named.json", rows),), n_boot=0)
    assert run.summary["external"][0]["without_reference"] == 0
    assert "Placements that name no reference" not in (run.out / "summary.md").read_text(encoding="utf-8")
    # the summary of a run made before the count existed is still printed
    old = copy.deepcopy(hand.summary)
    del old["external"][0]["without_reference"]
    assert "Placements that name no reference" not in pairs_markdown(old)


def test_placements_that_cannot_be_scored_are_counted_and_named(machines, tmp_path):
    """A frame the run leaves out (--frames) and a step without a usable right spot on the target are no
    mistakes of the file: the placements are not scored, and the report says how many."""
    root = tmp_path / "root"
    for name in ("a", "c"):
        shutil.copytree(machines.root / name, root / name, ignore=shutil.ignore_patterns("spots"))
    meta = load_json(root / "c" / "object.json")
    meta["anchors_gt"] = [g for g in meta["anchors_gt"] if g["step"] != 6]  # step 7 has no right spot on c
    dump_json(meta, root / "c" / "object.json")
    rows = [dict(r, uv=[80.0, 60.0]) for f in FRAMES for r in rows_at_the_right_spots(machines.root, "c", f)]
    file = placements_file(tmp_path / "f.json", rows + [{"target": "a", "frame": "live_002", "step": 1, "uv": [80.0, 60.0]}])
    result = PairEvaluation(discover_instances(root, max_frames=2), config(methods=(), placements=(file,), max_frames=2, n_boot=0),
                            machines.ext).evaluate()
    recs, entry = result["records"], result["summary"]["external"][0]
    assert entry["placements"] == 31 and entry["left_out"] == {"frame_not_evaluated": 11, "step_without_spot": 2}
    assert {(r["target"], r["frame"]) for r in recs} == {("c", "live_000"), ("c", "live_001")}
    assert {r["step"] for r in recs} == set(STEPS) - {7} and len(recs) == 2 * 2 * 9, "no method is judged on step 7 of c"
    warnings = result["summary"]["warnings"]
    assert any(w.endswith("11 of its 31 placements are for frames this run does not evaluate and were not scored") for w in warnings)
    assert any(w.endswith("2 of its 31 placements are for steps that have no usable right spot on their target and were "
                          "not scored") for w in warnings)
    md = pairs_markdown(result["summary"])
    assert next(ln for ln in md.splitlines() if ln.startswith("| hand | ")).split(" | ")[-2] == "13"
    # a file of which nothing can be scored is said, not passed over
    late = placements_file(tmp_path / "late.json", [{"target": "a", "frame": "live_002", "step": 1, "uv": [80.0, 60.0]}], "late")
    result = PairEvaluation(discover_instances(root, max_frames=2), config(methods=(), placements=(late,), max_frames=2, n_boot=0),
                            machines.ext).evaluate()
    assert result["records"] == [] and any(w.endswith("none of its 1 placements gave a record") for w in result["summary"]["warnings"])
    assert pairs_markdown(result["summary"]).isascii()


def test_text_from_a_file_cannot_break_the_report(machines, tmp_path):
    file = placements_file(tmp_path / "f.json", rows_at_the_right_spots(machines.root, "b", "live_000"),
                           note="na\u00efve | first try\nsecond line")
    run = evaluated(machines, tmp_path / "out", names=["a", "b"], methods=(), placements=(file,), n_boot=0)
    md = (run.out / "summary.md").read_text(encoding="utf-8")
    assert md.isascii() and "na\\xefve / first try second line |" in md
    assert run.summary["external"][0]["note"] == "na\u00efve | first try\nsecond line", "the summary keeps the text as it is"


# ----------------------------------------------------------------------------- 7. only the files
def test_needs_live_says_which_methods_look_at_the_frame():
    assert not needs_live(()) and not needs_live(("canonical",)) and not needs_live(("manual", "canonical"))
    for m in ALL_METHODS:
        assert needs_live((m,)) == (m not in ("canonical", "manual")) and needs_live(("canonical", m, "manual")) == needs_live((m,))


def test_scoring_only_the_files_needs_no_extractor_and_no_masks(machines, tmp_path, monkeypatch, capsys):
    """--methods none: no feature extractor is built, no frame is segmented or described, and the command needs
    neither --masks nor --features (their defaults are SAM and DINOv2)."""
    a = build_parser().parse_args(["eval-pairs", "--root", "x"])
    assert a.placements is None
    a = build_parser().parse_args(["eval-pairs", "--root", "x", "--placements", "one.json", "--placements", "two.json"])
    assert a.placements == ["one.json", "two.json"]

    def never(*args, **kw):
        raise AssertionError("a model, features or masks were asked for")
    monkeypatch.setattr(pairs_module, "build_extractor", never)
    monkeypatch.setattr(CategoryEval, "live", never)
    monkeypatch.setattr(CategoryEval, "collect_calibration", never)
    file = placements_file(tmp_path / "hand.json", [x for f in FRAMES for x in rows_at_the_right_spots(machines.root, "b", f)])
    other = placements_file(tmp_path / "ai.json", rows_at_the_right_spots(machines.root, "c", "live_001", confidence=0.5), "ai_text")
    out = tmp_path / "out"
    main(["eval-pairs", "--root", str(machines.root), "--out", str(out), "--methods", "none", "--placements", file,
          "--placements", other, "--boot", "50"])
    printed = capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES + ("profiles",))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.strip() in printed.replace("\r\n", "\n") and "No method of the evaluation itself was run" in md
    summary, cal = strict_json(out / "summary.json"), strict_json(out / "calibration.json")
    assert summary["config"]["methods"] == [] and summary["config"]["show_method"] is None
    assert [e["method"] for e in summary["external"]] == ["hand", "ai_text"]
    records = read_records(out)
    assert {r["method"] for r in records} == {"hand", "ai_text"} and len(records) == 3 * 3 * 10 + 3 * 10
    assert (out / "records_show.jsonl").read_text(encoding="utf-8") == "", "no show threshold is chosen on a file"
    # nothing was fitted: the calibration file is valid and holds no value
    assert validate_calibration(cal) and cal["temperature"] is None and cal["null_frac"] is None and cal["show_method"] is None
    assert all(v is None for q in ("fallback_hit_rate", "dense_max_confidence", "show_threshold") for v in cal[q].values())
    assert all(f["n_frames"] == 0 and f["methods"] == {} for f in summary["folds"].values())
    assert "no matcher and no dense method was run, so there is no show threshold" in summary["warnings"]
    # the same through the configuration, without an extractor being handed in
    pe = prepare_pairs(machines.root, PairConfig(methods=(), placements=(file,), n_boot=0))
    assert pe.ext is None and pe.fit_methods == [] and pe.show_method is None and pe.collect() == {p.key: [] for p in pe.pairs}


@pytest.mark.parametrize("args, message", [
    (["--methods", "none"], r"there is nothing to evaluate: name at least one method \(full, .*\) or give a placements file"),
    (["--methods", "none,full"], r"unknown methods \['none'\]"),
    (["--methods", "none", "--placements", "{missing}"], "the placements file .*nowhere.json does not exist"),
    (["--methods", "full", "--placements", "{taken}"], "its method is called 'full', the name of a built-in method"),
    (["--methods", "none", "--placements", "{file}", "--placements", "{file}"], "are both for the method 'hand'"),
    (["--methods", "none", "--placements", "{file}", "--show-method", "hand"], "show method must be"),
])
def test_a_wrong_use_of_the_placements_is_one_line_and_not_a_traceback(machines, tmp_path, args, message):
    names = {"missing": (tmp_path / "nowhere.json").as_posix(),
             "file": placements_file(tmp_path / "hand.json", [dict(ROW)]),
             "taken": placements_file(tmp_path / "taken.json", [dict(ROW)], "full")}
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--out", str(tmp_path / "out"), "--masks", "gt",
              "--features", "handcrafted", *[a.format(**names) for a in args]])
    assert str(stop.value).startswith("eval-pairs: ") and re.search(message, str(stop.value)) and "\n" not in str(stop.value)
    assert not (tmp_path / "out").exists(), "nothing is written for a run that cannot be made"


def test_anywhere_on_the_part_drops_the_distance_test_for_named_parts_only():
    """The study owner's rule of 2026-12-24: on some parts a placement is right anywhere on the part."""
    import numpy as np
    from cwar.errors.taxonomy import ErrorClass, TargetTruth, Tolerances, classify

    tol = Tolerances(anywhere_parts=("water_tank",))
    assert tol.limit("water_tank", tol.correct_m) == float("inf") and tol.limit("power_button", tol.correct_m) == 0.03
    assert Tolerances().limit("water_tank", 0.03) == 0.03                      # off unless asked for
    truth = TargetTruth(["water_tank", "power_button"], ["tank", "button"], np.zeros((2, 2), bool), None)
    far = 0.20
    assert classify(0, 0, far, tol.limit("water_tank", tol.correct_m), truth).error_class is ErrorClass.CORRECT
    assert classify(1, 1, far, tol.limit("power_button", tol.correct_m), truth).error_class is ErrorClass.GEOMETRIC
    assert classify(0, 1, far, tol.limit("water_tank", tol.correct_m), truth).error_class is not ErrorClass.CORRECT
