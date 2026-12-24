"""The evaluation core: any reference against any targets, the canonical frame per pair, the dense and hybrid
methods with their calibration, distances to the right spot with bootstrap intervals, and the command line.

Everything runs on a tiny procedural cabinet built here (a lifted and authored reference, two targets with
live frames), with the handcrafted descriptor and ground-truth masks, on the CPU.
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cwar.cli import build_parser, main
from cwar.errors.profile import SOURCES, ErrorProfile
from cwar.evaluation.metrics import bootstrap_ci
from cwar.errors.taxonomy import landed_part_3d
from cwar.evaluation.run import (ALL_METHODS, BASELINES, CI_METRICS, DENSE_METHODS, MATCHERS, UNLABELLED, AnchorTruth,
                                 CategoryEval, EvalConfig, FrameSample, distance_markdown, evaluate, fit_calibration,
                                 landed_3d, region_truth, smoothed_hit_rate, spot_flags, summarize_methods,
                                 summary_markdown, write_evaluation)
from cwar.io.ply import load_gaussians_ply, save_gaussians_ply
from cwar.lifting.lift import LiftConfig
from cwar.lifting.merge import partmap_stamp
from cwar.lifting.parts import PartMap
from cwar.perception.features import build_extractor
from cwar.pipeline import GT_PART_FILE, author_guidance, guidance_file, instance_frame, lift_instance
from cwar.synth.categories import TASKS
from cwar.synth.dataset import generate_instance, load_label_png, save_label_png
from cwar.transfer.dense import DenseConfig, SpotDescriptors
from cwar.transfer.matching import MatchConfig, rescore
from cwar.transfer.placement import Placement
from cwar.util import dump_json, load_json

NEW_KEYS = {"reference", "canonical", "part_hit", "within_2cm", "within_3cm", "within_5cm", "similarity", "peak_share",
            "raw_confidence", "gt_hidden", "landed_rest", "landed_unlabelled"}
LENIENT = ["--min-comembership", "0", "--min-pair-agreement", "0", "--min-view-share", "0", "--min-coobserved", "0",
           "--no-contact", "--names", "freeze", "--target-parts", "8"]


# ----------------------------------------------------------------------------- data
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A cabinet reference (lifted, authored) and two targets with four live frames each."""
    root = tmp_path_factory.mktemp("evalm")
    synth = root / "synth"
    kw = dict(res=(160, 120), detail=0.5, device="cpu")
    ref = generate_instance("cabinet", "ref", synth, seed=0, reference=True, n_train=16, n_test=0, n_live=0, **kw)
    targets = [generate_instance("cabinet", f"t{k}", synth, seed=10 + k, reference=False, n_train=0, n_test=0, n_live=4,
                                 **kw) for k in (1, 2)]
    pm = lift_instance(ref, masks="gt", features="handcrafted", device="cpu",
                       cfg=LiftConfig(min_part_gaussians=8, min_view_pixels=4))
    pkg = author_guidance(ref, pm)
    return SimpleNamespace(root=root, synth=synth, ref=ref, targets=targets, pm=pm, guidance=pkg,
                           ext=build_extractor("handcrafted", "cpu"))


def config(**kw) -> EvalConfig:
    return EvalConfig(**{"masks": "gt", "features": "handcrafted", "device": "cpu", "n_boot": 200, **kw})


def read_records(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]


def run_all(synth: Path, out: Path, **kw) -> dict:
    summary = evaluate(synth, ["cabinet"], out, config(**kw))
    return {"summary": summary, "records": read_records(out), "out": out}


@pytest.fixture(scope="module")
def procedural(world, tmp_path_factory):
    """evaluate() with every method on the procedural layout."""
    return run_all(world.synth, tmp_path_factory.mktemp("out"))


def keyed(records: list[dict], method: str | None = None) -> dict:
    return {(r["target"], r["frame"], r["method"], r["anchor"]): r for r in records if method in (None, r["method"])}


def same(a, b) -> bool:
    """Equality of two record values; nan equals nan."""
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def differences(a: list[dict], b: list[dict], skip: tuple = ()) -> list:
    """The (record key, field) pairs on which two sets of records differ."""
    A, B = keyed(a), keyed(b)
    out = [(k, "<missing>") for k in set(A) ^ set(B)]
    for k in set(A) & set(B):
        out += [(k, f) for f in set(A[k]) | set(B[k]) if f not in skip and not same(A[k].get(f), B[k].get(f))]
    return sorted(out)


def copy_instance(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("spots"))
    return dst


def category_eval(world, cfg: EvalConfig, **kw) -> CategoryEval:
    return CategoryEval(world.synth, "cabinet", cfg, world.ext, **kw)


# ----------------------------------------------------------------------------- 1. every method runs
def test_all_methods_run_and_records_say_where_they_come_from(procedural):
    recs, summary, out = procedural["records"], procedural["summary"], procedural["out"]
    assert ALL_METHODS == tuple(MATCHERS) + ("hybrid", "dense") + BASELINES == EvalConfig().methods
    assert DENSE_METHODS == ("hybrid", "dense")
    assert {r["method"] for r in recs} == set(ALL_METHODS)
    assert list(summary["test"]) == list(ALL_METHODS) == summary["config"]["methods"]
    for r in recs:
        assert NEW_KEYS <= set(r)
        assert r["reference"] == "ref" and r["category"] == "cabinet" and r["canonical"] is True and r["gt_hidden"] is False
        assert (r["target"], r["split"]) in {("t1", "calib"), ("t2", "test")} and r["frame"].startswith("live_")
        dense = r["source"] == "dense"
        assert all((r[k] is not None) == dense for k in ("similarity", "peak_share", "raw_confidence"))
    assert {r["target"] for r in recs} == {"t1", "t2"}
    # the first table is the one it was; the second one follows it
    md = (out / "summary.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    assert lines[2].startswith("| method | category | n | correct | geometric | semantic | gross | missing | PCK@0.1 |")
    assert lines[2].endswith("| ECE | AUROC (placed) | ECE correct (placed) | fallback share |")
    at = lines.index("## Distance to the right spot")
    assert lines[at + 2] == "| method | category | n | part hit | within 2 cm | within 3 cm | within 5 cm |"
    rows = [ln for ln in lines[at + 4:] if ln.startswith("|")]
    assert len(rows) == 2 * len(ALL_METHODS) and len(lines[4: at - 1]) == 2 * len(ALL_METHODS)
    cell = r"\d\.\d\d( \[\d\.\d\d, \d\.\d\d\])?"
    assert all(re.fullmatch(rf"\| \w+ \| (cabinet|all) \| \d+ \| {cell} \| {cell} \| {cell} \| {cell} \|", ln) for ln in rows)
    assert any("[" in ln for ln in rows), "four test frames are enough for an interval"
    # everything that was written can be read back, and there is a profile per method
    stored = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert stored["config"]["split"] == "live" and stored["config"]["canonical"] is None and stored["config"]["n_boot"] == 200
    assert stored["config"]["lifted"] == "lifted" and set(stored["calibration"]["cabinet"]) == set(MATCHERS) | {"hybrid", "dense"}
    for m in ALL_METHODS:
        prof = json.loads((out / f"profile_{m}.json").read_text(encoding="utf-8"))
        assert prof["method"] == m and set(prof["pooled"]["source_share"]) == set(SOURCES) | {"n"}
        ErrorProfile(prof, "cabinet").class_mix()


def test_unknown_methods_are_refused(world):
    with pytest.raises(ValueError, match="unknown methods.*densest"):
        category_eval(world, config(methods=("full", "densest")))


# ----------------------------------------------------------------------------- 2. dense and hybrid
def test_hybrid_is_dense_exactly_where_the_matcher_did_not_match(world, procedural):
    recs = procedural["records"]
    spots = SpotDescriptors.load(next((world.ref / "spots").glob("*.npz")))
    assert spots.meta["key"] == world.guidance["id"], "pooled once, cached under the guidance id inside the reference"
    unseen = set(spots.unseen())
    full, hybrid = keyed(recs, "full"), keyed(recs, "hybrid")
    assert len(full) == len(hybrid) > 0
    seen = set()
    for (t, f, _, a), h in hybrid.items():
        m = full[(t, f, "full", a)]
        seen.add((m["source"], h["source"]))
        if m["source"] == "match" or a in unseen:
            assert all(same(h[k], m[k]) for k in h if k != "method"), "a matched step is the matcher's placement, untouched"
            continue
        assert h["source"] == "dense" and h["placed"] and h["placement_iou"] != h["placement_iou"]
        # what the matcher said about the part survives, and so does its fit
        assert all(same(h[k], m[k]) for k in ("p_not_visible", "model_source", "n_inliers", "support", "chance_support"))
    assert {("match", "match"), ("geometry", "dense")} <= seen, seen
    assert not any(h == "geometry" for _, h in seen), "no fallback is left where there is a spot descriptor"


def test_dense_confidences_stay_under_the_fitted_ceiling(procedural):
    recs, fitted = procedural["records"], procedural["summary"]["calibration"]["cabinet"]
    prior = DenseConfig().max_confidence
    for name in ("dense", "hybrid"):
        f = fitted[name]
        dense = [r for r in recs if r["method"] == name and r["source"] == "dense"]
        assert dense and all(r["confidence"] <= f["max_confidence"] + 1e-12 for r in dense)
        assert all(0.0 <= r["confidence"] <= r["raw_confidence"] + 1e-12 and 0.0 < r["peak_share"] <= 1.0 for r in dense)
        # the fit is the hit rate of the calibration split's dense placements of visible anchors
        calib = [r for r in dense if r["split"] == "calib" and r["gt_visible"]]
        hits = sum(r["error_class"] == "correct" for r in calib)
        assert (f["n"], f["n_correct"], f["prior"]) == (len(calib), hits, prior)
        assert f["max_confidence"] == pytest.approx(smoothed_hit_rate(hits, len(calib), prior))
    assert fitted["dense"]["n"] > fitted["hybrid"]["n"] > 0, "hybrid's dense placements are the former fallbacks only"
    every = [r for r in recs if r["method"] == "dense"]
    assert all(r["source"] in ("dense", "none") for r in every)
    cap = fitted["dense"]["max_confidence"]
    for r in every:
        if r["source"] == "dense":  # without a prior the placement is the best peak: the ceiling is all that changes it
            assert r["confidence"] == pytest.approx(min(r["raw_confidence"], cap))
            assert r["p_not_visible"] is None and r["n_inliers"] is None and (r["true_rank"] == 1) == r["part_hit"]
    s = procedural["summary"]["all"]
    assert s["dense"]["all"]["by_source"]["dense"]["share"] == 1.0 and s["hybrid"]["all"]["by_source"]["dense"]["n"] > 0
    assert s["hybrid"]["all"]["fallback_share"] == 0.0 and s["full"]["all"]["fallback_share"] > 0.0
    prof = json.loads((procedural["out"] / "profile_hybrid.json").read_text(encoding="utf-8"))
    assert prof["pooled"]["source_share"]["dense"] > 0.0 and prof["pooled"]["source_share"]["geometry"] == 0.0


def test_hybrid_alone_runs_the_full_matcher_behind_it(world, procedural):
    ce = category_eval(world, config(methods=("hybrid",)))
    assert ce.matcher_names == ["full"]
    fitted = ce.calibrate()
    assert set(fitted) == {"full", "hybrid"}
    recs = ce.run()
    assert {r["method"] for r in recs} == {"hybrid"}
    assert differences(recs, [r for r in procedural["records"] if r["method"] == "hybrid"]) == []


def test_spot_cache_keeps_the_reference_folder_untouched(world, tmp_path):
    ref = copy_instance(world.ref, tmp_path / "cabinet" / "ref")
    ce = CategoryEval(None, "cabinet", config(methods=("dense",), spot_cache=str(tmp_path / "cache"), calibrate=False,
                                             max_frames=1),
                      world.ext, ref_dir=ref, target_dirs=world.targets[:1])
    assert ce.run() and not (ref / "spots").exists()
    assert len(list((tmp_path / "cache" / "cabinet" / "ref").glob("*.npz"))) == 1


# ----------------------------------------------------------------------------- 3. an annotated real machine
def as_real_machines(synth: Path, dst: Path) -> Path:
    """The procedural cabinet rewritten the way hand-annotated real captures are stored: the trainer's splat
    without labels and gt_part.npy beside it, no generator parameters but the task with its steps in
    object.json, prep.json saying the frame was normalised, and training views without depth or labels."""
    task = TASKS["cabinet"]
    for name in ("ref", "t1", "t2"):
        src = synth / "cabinet" / name
        out = copy_instance(src, dst / "cabinet" / name)
        g = load_gaussians_ply(src / "splat.ply")
        save_gaussians_ply(out / "splat.ply", g, include_extra=False)
        np.save(out / GT_PART_FILE, g.extra["gt_part"].astype(np.int32))
        meta = load_json(src / "object.json")
        for k in ("params", "front", "seed", "reference", "bounds", "n_gaussians"):
            meta.pop(k)
        meta.update(model="Cabinet 3000", annotation={"by": "test"},
                    task={"id": task["id"], "title": task["title"],
                          "steps": [{"text": s["text"], "part": s["part"]} for s in task["steps"]]})
        dump_json(meta, out / "object.json")
        dump_json({"normalised": {"yaw_deg": 0.0}}, out / "prep.json")
        for sub in ("depth", "gt"):
            shutil.rmtree(out / "train" / sub, ignore_errors=True)
    return dst


def test_an_annotated_real_machine_gives_the_records_of_its_procedural_twin(world, procedural, tmp_path):
    """The proof that annotated real machines can be evaluated: nothing the evaluation reads is tied to the
    procedural layout.

    One thing is not bit-identical. The reference depth is rendered from the splat here and read from files
    there, and the files are rounded to millimetres. Where a spot lies at a depth edge that moves one pixel
    in or out of the patch its descriptor is pooled over, so the scores of dense placements can differ in the
    third decimal (observed: at most 0.003, on 12 of 1100 records). No placement moves and nothing else changes."""
    scores = ("confidence", "similarity", "peak_share", "raw_confidence")
    real = as_real_machines(world.synth, tmp_path / "real")
    ref, t1 = real / "cabinet" / "ref", real / "cabinet" / "t1"
    assert not (ref / "train" / "depth").exists() and not (ref / "train" / "gt").exists()
    assert "gt_part" not in load_gaussians_ply(t1 / "splat.ply").extra
    assert not {"params", "front"} & set(load_json(t1 / "object.json"))
    assert instance_frame(ref) == instance_frame(t1) == {"canonical": True, "source": "prep", "ambiguous": False}
    assert guidance_file(ref) == ref / "guidance.json" and (ref / "guidance.json").exists()
    twin = run_all(real, tmp_path / "out")
    assert len(twin["records"]) == len(procedural["records"])
    assert differences(twin["records"], procedural["records"], skip=scores) == []
    a, b = keyed(twin["records"]), keyed(procedural["records"])
    for key, field in differences(twin["records"], procedural["records"]):
        assert a[key]["source"] == "dense" and abs(a[key][field] - b[key][field]) < 0.01, (key, field)
    exact = [r for r in twin["records"] if r["source"] != "dense"]
    assert len(exact) > 600 and differences(exact, [r for r in procedural["records"] if r["source"] != "dense"]) == []
    assert twin["summary"]["calibration"] == procedural["summary"]["calibration"]


def test_a_target_without_labels_is_refused_with_a_reason(world, tmp_path):
    bare = copy_instance(world.targets[0], tmp_path / "t1")
    save_gaussians_ply(bare / "splat.ply", load_gaussians_ply(world.targets[0] / "splat.ply"), include_extra=False)
    ce = category_eval(world, config(methods=("full",), calibrate=False), target_dirs=[bare])
    with pytest.raises(FileNotFoundError, match="no ground-truth part labels"):
        ce.run()


# ----------------------------------------------------------------------------- 4. the canonical frame per pair
def test_a_pair_that_is_not_canonical_runs_without_the_canonical_frame(world, tmp_path):
    raw = copy_instance(world.targets[1], tmp_path / "t2")
    dump_json({"normalised": None}, raw / "prep.json")  # a real capture whose frame was not normalised
    assert not instance_frame(raw)["canonical"]
    methods = ("full", "no_canonical", "hybrid", "canonical", "manual")
    ce = category_eval(world, config(methods=methods, calibrate=False), target_dirs=[world.targets[0], raw])
    assert ce.matcher_config("full").canonical_frames and not ce.matcher_config("full", canonical=False).canonical_frames
    assert ce.target(world.targets[0]).canonical and not ce.target(raw).canonical
    recs = ce.run()
    by = {t: [r for r in recs if r["target"] == t] for t in ("t1", "t2")}
    assert all(r["canonical"] is True for r in by["t1"]) and all(r["canonical"] is False for r in by["t2"])
    assert {r["method"] for r in by["t1"]} == set(methods)
    assert {r["method"] for r in by["t2"]} == set(methods) - {"canonical"}, "its premise is false there: not run"
    assert any(r["model_source"] == "canonical" for r in by["t1"] if r["method"] == "full")
    full = [r for r in by["t2"] if r["method"] == "full"]
    assert full and all(r["model_source"] != "canonical" for r in full)
    # "full" without the canonical frame is the upright RANSAC alone, which is what "no_canonical" is
    plain = [dict(r, method="full") for r in by["t2"] if r["method"] == "no_canonical"]
    assert differences(full, plain) == []
    # the setting can also be forced either way for every pair
    on = category_eval(world, config(methods=("full", "canonical"), calibrate=False, canonical=True, max_frames=1),
                       target_dirs=[raw]).run()
    assert {r["method"] for r in on} == {"full", "canonical"} and all(r["canonical"] is True for r in on)
    off = category_eval(world, config(methods=("full", "canonical"), calibrate=False, canonical=False, max_frames=1)).run()
    assert {r["method"] for r in off} == {"full"} and all(r["canonical"] is False for r in off)
    assert all(r["model_source"] != "canonical" for r in off)


def test_procedural_pairs_are_canonical(world):
    ce = category_eval(world, config(methods=("full",)))
    assert ce.ref_canonical and all(ce.target(t).canonical for t in ce.targets)
    assert ce.targets == world.targets and ce.reference == "ref"


# ----------------------------------------------------------------------------- 5. steps by number
def test_right_spots_are_found_by_step_number_not_by_list_position(world, tmp_path):
    methods = ("full", "hybrid", "dense", "canonical", "box_offsets")
    ce = category_eval(world, config(methods=methods, calibrate=False))
    plain = ce.run(targets=world.targets[:1])
    mixed = copy_instance(world.targets[0], tmp_path / "t1")
    meta = load_json(mixed / "object.json")
    gt = meta["anchors_gt"]
    marked = [a["step"] for a in gt if a["position"] is not None]
    gap, unmarked = marked[1], marked[3]
    order = np.random.default_rng(5).permutation(len(gt))
    assert list(order) != sorted(order)
    meta["anchors_gt"] = [dict(gt[i], position=None) if gt[i]["step"] == unmarked else gt[i] for i in order
                          if gt[i]["step"] != gap]  # shuffled, one step left out, one not marked yet
    dump_json(meta, mixed / "object.json")
    got = ce.run(targets=[mixed])
    dropped = {gap + 1, unmarked + 1}  # anchors count their steps from 1
    assert {r["step"] for r in plain} - {r["step"] for r in got} == dropped
    assert differences(got, [r for r in plain if r["step"] not in dropped]) == []
    # the pairing itself
    fr = next(ce.frames(mixed))
    truths = ce.anchor_truths(meta["anchors_gt"], fr[0]["camera"], fr[3])
    for an, at in zip(ce.anchors, truths):
        want = next(a for a in gt if a["step"] == an["content"]["step"] - 1)
        if an["content"]["step"] in dropped:
            assert at is None
        else:
            assert at.target == want["part_id"] and np.allclose(at.position, want["position"])
    # how much of the task the target's numbers speak for
    # the report counts steps from 1, like the records and the guidance (anchors_gt counts them from 0)
    unusable = {a["step"] + 1 for a in gt if a["position"] is None or a["part_id"] is None}
    before = ce.step_coverage(world.targets[0])
    assert {x["step"] for x in before["skipped"]} == unusable and before["steps"] == len(ce.anchors)
    cov = ce.step_coverage(mixed)
    assert (cov["steps"], cov["evaluated"]) == (len(ce.anchors), len(ce.anchors) - len(unusable) - 2)
    why = {x["step"]: x["reason"] for x in cov["skipped"]}
    assert set(why) == unusable | dropped and ce.target(mixed).skipped_steps == cov["skipped"]
    assert why[gap + 1] == "anchors_gt has no entry for the step" and why[unmarked + 1] == "the right spot is not marked"
    assert all(x["anchor"] == ce.anchors[[a["content"]["step"] for a in ce.anchors].index(x["step"])]["id"] for x in cov["skipped"])
    assert set(why) == {r["step"] for r in plain} - {r["step"] for r in got} | unusable, "the steps the records lack"
    # a spot the annotation did not confirm carries its reason, and the report passes it on
    meta["anchors_gt"] = [dict(a, position=None, status="checked_bad", why="the second view disagrees by 4 cm")
                          if a["step"] == marked[0] else a for a in gt]
    dump_json(meta, mixed / "object.json")
    again = category_eval(world, config(methods=("full",), calibrate=False, max_frames=1, n_boot=0), target_dirs=[mixed])
    cov = again.step_coverage(mixed)
    assert (marked[0] + 1, "the second view disagrees by 4 cm") in [(x["step"], x["reason"]) for x in cov["skipped"]]
    recs = again.run()
    assert recs and marked[0] + 1 not in {r["step"] for r in recs}, "no record: neither visible nor missing"
    summary = write_evaluation(tmp_path / "out", recs, again.cfg, targets={"cabinet": {"t1": cov}})
    assert summary["targets"] == {"cabinet": {"t1": cov}} == load_json(tmp_path / "out" / "summary.json")["targets"]
    md = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "## Steps without a right spot" in md
    assert f"- cabinet/t1: {len(cov['skipped'])} of {cov['steps']} steps have no usable right spot" in md
    assert f"step {marked[0] + 1}: the second view disagrees by 4 cm" in md, "steps from 1, as in the records"


def test_a_target_annotated_for_another_task_is_refused(world, tmp_path):
    other = copy_instance(world.targets[0], tmp_path / "t1")
    meta = load_json(other / "object.json")
    meta["task"] = {"id": "cabinet-hinges", "title": "Another task"}
    dump_json(meta, other / "object.json")
    assert world.guidance["task"] == "cabinet-doors"
    with pytest.raises(ValueError, match="'cabinet-doors'.*'cabinet-hinges'"):
        category_eval(world, config(methods=("full",)), target_dirs=[other])
    # a package that names no task (written before packages did) is taken on trust
    old = {k: v for k, v in world.guidance.items() if k != "task"}
    assert category_eval(world, config(methods=("full",)), target_dirs=[other], guidance=old).targets == [other]


def test_a_frame_without_labels_or_depth_is_an_error(world, tmp_path):
    ce = category_eval(world, config(methods=("full",), calibrate=False))
    broken = copy_instance(world.targets[0], tmp_path / "t1")
    (broken / "live" / "depth" / "live_002.png").unlink()
    with pytest.raises(FileNotFoundError, match=r"live_002.*no depth \(depth/\)"):
        next(ce.frames(broken))
    (broken / "live" / "gt" / "live_002.png").unlink()
    with pytest.raises(FileNotFoundError, match=r"no ground-truth labels \(gt/\) and no depth"):
        ce.run(targets=[broken])
    shutil.rmtree(broken / "live")
    with pytest.raises(FileNotFoundError, match="no live/cameras.json"):
        next(ce.frames(broken))


def test_a_part_hidden_in_a_frame_is_not_visible_there(world, tmp_path):
    """live/hidden.json lists the parts that were removed or covered when a frame was taken. Labels and depth
    made from the splat still show them; the spot of a step on such a part is not visible all the same."""
    ce = category_eval(world, config(methods=("full", "dense", "manual"), calibrate=False))
    t1 = world.targets[0]
    before = ce.collect_calibration([t1])[1]
    assert before.frame == "live_001"
    tmap = before.matches["full"][1]
    names = {a["id"]: a["gt_part_name"] for a in ce.anchors}
    part = next(names[a["anchor"]] for a in before.anchors
                if a["visible"] and tmap.get(a["ref"], -1) >= 0 and world.pm.parts[a["ref"]].name == names[a["anchor"]])
    ref_part = next(p.id for p in world.pm.parts if p.name == part)
    plain = [r for r in ce.run(targets=[t1]) if r["method"] != "manual"]
    covered = copy_instance(t1, tmp_path / "t1")
    dump_json({"live_001": [part], "live_003": []}, covered / "live" / "hidden.json")
    got = ce.run(targets=[covered])
    hidden = [r for r in got if r["gt_hidden"]]
    assert hidden and all(r["frame"] == "live_001" and r["target_part"] == part and not r["gt_visible"] for r in hidden)
    assert all(r["gt_hidden"] == (r["frame"] == "live_001" and r["target_part"] == part) for r in got)
    assert not any(r["placed"] for r in hidden if r["method"] == "manual"), "nobody can point at what is not there"
    was = keyed(plain)
    assert any(was[(r["target"], r["frame"], r["method"], r["anchor"])]["gt_visible"] for r in hidden if r["method"] == "full")
    # the placements are what they were: only what counts as visible changes
    assert differences([r for r in got if r["method"] != "manual"], plain, skip=("gt_visible", "gt_hidden")) == []
    # and the calibration sees it the same way
    after = ce.collect_calibration([covered])[1]
    assert tmap[ref_part] >= 0 and after.matches["full"][1][ref_part] == -1
    flipped = [(a["anchor"], a["visible"], b["visible"]) for a, b in zip(before.anchors, after.anchors) if a != b]
    assert flipped and all(names[i] == part and was_visible and not now for i, was_visible, now in flipped)
    # a key may be the image's file name; one that names no frame, or a part the machine does not have, is an
    # error: ignored, the part would be judged visible in the frame it was removed from
    cfg = config(methods=("full",), calibrate=False)
    dump_json({"live_001.png": [part]}, covered / "live" / "hidden.json")
    assert category_eval(world, cfg).target(covered).hidden == {"live_001": {part}}
    dump_json({"live_099.png": [part]}, covered / "live" / "hidden.json")
    with pytest.raises(ValueError, match=r"'live_099.png' is no frame of live/ \(frames are named like 'live_000'\)"):
        category_eval(world, cfg).target(covered)
    dump_json({"live_001": [part, "no_such_part"]}, covered / "live" / "hidden.json")
    with pytest.raises(ValueError, match="frame 'live_001' hides 'no_such_part'"):
        category_eval(world, cfg).target(covered)


def test_the_part_map_folder_names_its_guidance_file_and_a_foreign_package_is_refused(world, tmp_path):
    ref = copy_instance(world.ref, tmp_path / "ref")
    shutil.copytree(ref / "lifted", ref / "lifted_b")
    with pytest.raises(FileNotFoundError):  # there is no guidance.lifted_b.json yet
        CategoryEval(None, "cabinet", config(methods=("full",)), world.ext, ref_dir=ref, target_dirs=[], lifted="lifted_b")
    named = dict(world.guidance, id="cabinet-doors@b")
    dump_json(named, guidance_file(ref, "lifted_b"))
    ce = CategoryEval(None, "cabinet", config(methods=("full",)), world.ext, ref_dir=ref, target_dirs=[], lifted="lifted_b")
    assert ce.guidance["id"] == "cabinet-doors@b" and ce.targets == [] and ce.calibrate() == {} and ce.run() == []
    given = CategoryEval(None, "cabinet", config(methods=("full",)), world.ext, ref_dir=ref, target_dirs=[],
                         guidance=dict(world.guidance, id="given"))
    assert given.guidance["id"] == "given"
    foreign = dict(world.guidance, partmap=dict(world.guidance["partmap"], assignment="0" * 16))
    with pytest.raises(ValueError, match="another part map"):
        CategoryEval(None, "cabinet", config(methods=("full",)), world.ext, ref_dir=ref, target_dirs=[], guidance=foreign)
    with pytest.raises(ValueError, match="root .* or ref_dir"):
        CategoryEval(None, "cabinet", config(methods=("full",)), world.ext)


# ----------------------------------------------------------------------------- calibration on chosen targets
@pytest.fixture(scope="module")
def pooled(world):
    """Calibration samples of both targets, and the records made with what was fitted on all of them."""
    ce = category_eval(world, config(methods=("full", "no_geometry", "hybrid", "dense")))
    samples = {t.name: ce.collect_calibration([t]) for t in world.targets}
    fitted = fit_calibration(samples["t1"] + samples["t2"])
    ce.apply_calibration(fitted)
    return SimpleNamespace(ce=ce, samples=samples, fitted=fitted, records=ce.run(label="pooled"))


def test_calibration_samples_describe_one_frame_each(world, pooled):
    s1 = pooled.samples["t1"]
    assert len(s1) == 4 and all(isinstance(s, FrameSample) for s in s1)
    assert [(s.category, s.reference, s.target, s.canonical) for s in s1] == [("cabinet", "ref", "t1", True)] * 4
    assert [s.frame for s in s1] == [f"live_{i:03d}" for i in range(4)]
    for s in s1:
        assert list(s.matches) == ["full", "no_geometry"] and set(s.outcomes) == {"full", "no_geometry", "hybrid", "dense"}
        res, tmap = s.matches["full"]
        assert res.config.temperature == MatchConfig().temperature, "matched with the uncalibrated configuration"
        assert set(tmap) <= set(range(world.pm.n_parts)) and all(v >= -1 for v in tmap.values())
        assert all(len(o) == len(s.anchors) for o in s.outcomes.values())
        for an in s.anchors:
            assert set(an) == {"anchor", "step", "ref", "visible"} and 0 <= an["ref"] < world.pm.n_parts
        assert all(o["source"] == "geometry" for o in s.outcomes["full"]), "the canonical frame always predicts a place"
        assert all(o["source"] == "none" and not o["correct"] for o in s.outcomes["no_geometry"])
        assert all(o["source"] == "dense" and o["raw_confidence"] is not None for o in s.outcomes["dense"] + s.outcomes["hybrid"])
        assert all(set(o) == {"source", "confidence", "correct", "error_class", "part_hit", "distance_m", "similarity",
                              "peak_share", "raw_confidence"} for o in s.outcomes["full"])


def test_fitting_pooled_samples_counts_what_the_records_then_show(world, pooled):
    f, recs = pooled.fitted, pooled.records
    assert all(r["split"] == "pooled" for r in recs) and {r["target"] for r in recs} == {"t1", "t2"}
    assert f["full"]["n_frames"] == f["dense"]["n_frames"] == 8
    assert f["full"]["n_parts"] >= f["full"]["n_parts_visible"] > 0

    def counted(method, source, targets=("t1", "t2")):
        sel = [r for r in recs if r["method"] == method and r["source"] == source and r["gt_visible"] and r["target"] in targets]
        return len(sel), sum(r["error_class"] == "correct" for r in sel)

    assert (f["full"]["n_fallback"], f["full"]["n_fallback_correct"]) == counted("full", "geometry")
    assert (f["hybrid"]["n"], f["hybrid"]["n_correct"]) == counted("hybrid", "dense")
    assert (f["dense"]["n"], f["dense"]["n_correct"]) == counted("dense", "dense")
    assert f["no_geometry"]["n_fallback"] == 0 and f["no_geometry"]["fallback_hit_rate"] == pytest.approx(0.07)
    fb = [r for r in recs if r["method"] == "full" and r["source"] == "geometry"]
    assert fb and all(r["confidence"] == pytest.approx(f["full"]["fallback_hit_rate"]) for r in fb)
    # one kind of pair, counted under the pooled temperature and null score
    kind = fit_calibration(pooled.samples["t2"], fixed=f)
    assert (kind["full"]["temperature"], kind["full"]["null_frac"]) == (f["full"]["temperature"], f["full"]["null_frac"])
    assert (kind["full"]["n_fallback"], kind["full"]["n_fallback_correct"]) == counted("full", "geometry", ("t2",))
    assert (kind["hybrid"]["n"], kind["hybrid"]["n_correct"]) == counted("hybrid", "dense", ("t2",))
    assert kind["full"]["n_frames"] == 4
    own = fit_calibration(pooled.samples["t2"])  # fitted on its own frames, temperature and null score can differ
    assert set(own) == set(kind) == {"full", "no_geometry", "hybrid", "dense"}
    assert fit_calibration([]) == {}


def test_fallbacks_are_counted_under_the_values_in_use(pooled):
    """Which anchors fall back depends on the temperature and the "not visible" score a fit ends with, not on
    the uncalibrated assignment the samples were collected with."""
    samples = pooled.samples["t1"] + pooled.samples["t2"]
    t = pooled.fitted["full"]["temperature"]

    def visible(method: str, source: str) -> int:
        return sum(an["visible"] and o["source"] == source for s in samples for an, o in zip(s.anchors, s.outcomes[method]))

    def by_hand(fit: dict, method: str = "full") -> tuple:
        n = hits = 0
        for s in samples:
            assigned = rescore(s.matches["full"][0], fit["full"]["temperature"], fit["full"]["null_frac"]).assigned
            for an, o in zip(s.anchors, s.outcomes[method]):
                if an["visible"] and assigned[an["ref"]] < 0:
                    n, hits = n + 1, hits + bool(o["correct"])
        return n, hits

    # "not visible" always wins: nothing is matched, every visible anchor falls back
    never = fit_calibration(samples, fixed={"full": {"temperature": t, "null_frac": 100.0}})
    assert never["full"]["n_fallback"] == visible("full", "geometry") > pooled.fitted["full"]["n_fallback"]
    assert never["hybrid"]["n"] == visible("hybrid", "dense") == never["dense"]["n"]
    # "not visible" never wins against a segment: fewer fall back, and hybrid's dense placements are those anchors
    eager = fit_calibration(samples, fixed={"full": {"temperature": t, "null_frac": 0.0}})
    assert eager["full"]["n_fallback"] < never["full"]["n_fallback"] and eager["hybrid"]["n"] < never["hybrid"]["n"]
    for fit in (pooled.fitted, never, eager):
        assert (fit["full"]["n_fallback"], fit["full"]["n_fallback_correct"]) == by_hand(fit)
        assert (fit["hybrid"]["n"], fit["hybrid"]["n_correct"]) == by_hand(fit, "hybrid")
        assert fit["dense"]["n"] == visible("dense", "dense"), "dense alone places every anchor, whatever the matcher does"
    uncalibrated = sum(an["visible"] and s.matches["full"][0].assigned[an["ref"]] < 0 for s in samples for an in s.anchors)
    assert uncalibrated not in (never["full"]["n_fallback"], eager["full"]["n_fallback"])


def test_calibrate_and_run_take_targets_and_keep_the_defaults(world, pooled, procedural):
    ce = category_eval(world, config(methods=("full", "no_geometry", "hybrid", "dense")))
    t1, t2 = world.targets
    # the default is evaluate()'s: fitted on the first target, whose records are "calib"
    first = ce.calibrate()
    assert first == fit_calibration(pooled.samples["t1"])
    assert first["full"] == procedural["summary"]["calibration"]["cabinet"]["full"]
    recs = ce.run()
    assert {(r["target"], r["split"]) for r in recs} == {("t1", "calib"), ("t2", "test")}
    assert differences(recs, [r for r in procedural["records"] if r["method"] in ce.cfg.methods]) == []
    # other targets: what was fitted on is what is labelled
    assert ce.calibrate([t2]) == fit_calibration(pooled.samples["t2"])
    assert {(r["target"], r["split"]) for r in ce.run()} == {("t1", "test"), ("t2", "calib")}
    held = ce.run(targets=[t1], label="heldout")
    assert held and {(r["target"], r["split"]) for r in held} == {("t1", "heldout")}
    # values from elsewhere (a calibration file): missing ones keep the code defaults
    ce.apply_calibration({"full": {"fallback_hit_rate": 0.5, "temperature": None}, "dense": {"max_confidence": 0.11}})
    assert ce.matcher_config("full").fallback_hit_rate == 0.5
    assert ce.matcher_config("full").temperature == MatchConfig().temperature
    assert ce.matcher_config("no_geometry").fallback_hit_rate == MatchConfig().fallback_hit_rate
    assert ce.dense_config("dense").max_confidence == 0.11 and ce.dense_config("hybrid") == DenseConfig()
    recs = ce.run(targets=[t2], label="x")
    assert all(r["confidence"] == 0.5 for r in recs if r["method"] == "full" and r["source"] == "geometry")
    assert max(r["confidence"] for r in recs if r["method"] == "dense") <= 0.11
    # without calibration nothing is fitted and every record is "test", as before
    plain = category_eval(world, config(methods=("full",), calibrate=False, max_frames=1))
    assert plain.calibrate() == {} and {r["split"] for r in plain.run()} == {"test"}


# ----------------------------------------------------------------------------- 6. bootstrap intervals
def test_bootstrap_ci_is_deterministic_and_nan_safe():
    rng = np.random.default_rng(0)
    v, c = rng.uniform(size=60), np.repeat(np.arange(12), 5)
    a = bootstrap_ci(v, c, n_boot=300, seed=3)
    assert a == bootstrap_ci(v, c, n_boot=300, seed=3) and a != bootstrap_ci(v, c, n_boot=300, seed=4)
    assert a[0] < v.mean() < a[1]
    # a constant has no spread, whatever the clusters
    assert bootstrap_ci([0.3] * 12, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]) == (0.3, 0.3)
    assert bootstrap_ci([True] * 7, list("aabbbcc")) == (1.0, 1.0)
    # one cluster, or nothing at all, has no interval
    assert all(np.isnan(bootstrap_ci([0.1, 0.9, 0.4], ["f", "f", "f"])))
    assert all(np.isnan(bootstrap_ci([], []))) and all(np.isnan(bootstrap_ci([0.5], None)))
    assert all(np.isnan(bootstrap_ci(v, c, n_boot=0)))
    # values that are not numbers are left out, together with clusters that hold nothing else
    holes = list(v) + [float("nan"), None, float("inf")]
    assert bootstrap_ci(holes, list(c) + [3, 99, 100], n_boot=300, seed=3) == a
    assert all(np.isnan(bootstrap_ci([0.2, 0.4, float("nan")], ["a", "a", "b"])))
    # clusters can be any hashable, and need not come in order
    keys = [("cabinet", "ref", "t1", f"live_{k:03d}") for k in c]
    perm = rng.permutation(60)
    assert bootstrap_ci(v, keys, n_boot=300, seed=3) == a
    assert bootstrap_ci(v[perm], [keys[i] for i in perm], n_boot=300, seed=3) != a  # another order of clusters
    lo, hi = bootstrap_ci(v[perm], [keys[i] for i in perm], n_boot=4000, seed=3)
    wide = bootstrap_ci(v, keys, n_boot=4000, seed=3)
    assert lo == pytest.approx(wide[0], abs=0.02) and hi == pytest.approx(wide[1], abs=0.02)
    # alpha is the mass left outside
    assert bootstrap_ci(v, c, n_boot=300, alpha=0.5, seed=3)[0] > a[0]


def test_bootstrap_ci_resamples_clusters_whole():
    """Frames differ far more than placements within a frame: the cluster interval covers the true mean at about
    the nominal rate, and the interval that treats every placement as its own observation does not."""
    rng = np.random.default_rng(11)
    n_frames, per_frame, truth = 30, 20, 0.4
    cover = {"cluster": 0, "naive": 0}
    width = {"cluster": 0.0, "naive": 0.0}
    trials = 200
    for t in range(trials):
        p = rng.beta(0.8, 1.2, n_frames)  # hit rate of each frame; its mean is 0.4
        hits = (rng.uniform(size=(n_frames, per_frame)) < p[:, None]).ravel()
        frames = np.repeat(np.arange(n_frames), per_frame)
        for name, clusters in (("cluster", frames), ("naive", None)):
            lo, hi = bootstrap_ci(hits, clusters, n_boot=400, seed=t)
            cover[name] += lo <= truth <= hi
            width[name] += (hi - lo) / trials
    assert 0.88 <= cover["cluster"] / trials <= 0.99, cover
    assert cover["naive"] / trials < 0.6, cover
    assert width["cluster"] > 2.5 * width["naive"], width


def test_bootstrap_ci_is_fast_enough_for_a_summary():
    import time

    rng = np.random.default_rng(0)
    v, c = rng.uniform(size=20000) < 0.3, rng.integers(0, 600, 20000)
    t0 = time.perf_counter()
    for seed in range(20):
        bootstrap_ci(v, c, n_boot=2000, seed=seed)
    assert time.perf_counter() - t0 < 20.0, "2000 resamples of 600 frames, twenty times over"


# ----------------------------------------------------------------------------- 7. distance measures
def test_spot_flags_define_part_hit_and_the_distance_thresholds():
    assert spot_flags(0.02, 3, 3) == {"part_hit": True, "within_2cm": True, "within_3cm": True, "within_5cm": True}
    assert spot_flags(0.0201, 3, 3) == {"part_hit": True, "within_2cm": False, "within_3cm": True, "within_5cm": True}
    assert spot_flags(0.05, 4, 3) == {"part_hit": False, "within_2cm": False, "within_3cm": False, "within_5cm": True}
    assert spot_flags(0.0501, 3, 3) == {"part_hit": True, "within_2cm": False, "within_3cm": False, "within_5cm": False}
    # nothing placed, or a pixel without a 3D position: no distance, so no hit at any threshold
    assert spot_flags(float("nan"), None, 3) == {"part_hit": False, "within_2cm": False, "within_3cm": False, "within_5cm": False}
    assert spot_flags(None, 3, 3) == {"part_hit": True, "within_2cm": False, "within_3cm": False, "within_5cm": False}
    assert spot_flags(0.0, 0, 0)["part_hit"] and not spot_flags(0.0, None, 0)["part_hit"]


def _rec(frame, cls, dist, landed="knob", visible=True, **kw):
    return {"method": "full", "category": "c", "reference": "ref", "target": "t1", "frame": frame, "gt_visible": visible,
            "error_class": cls, "source": "match", "confidence": 0.5, "distance_m": dist, "placement_iou": float("nan"),
            "pck05": False, "pck10": False, "target_part": "knob", "landed_part": landed,
            **spot_flags(dist, 0 if landed == "knob" else (None if landed is None else 1), 0), **kw}


def test_summary_reports_part_hits_and_distances_with_intervals():
    nan = float("nan")
    recs = ([_rec("f1", "correct", 0.01)] * 2 + [_rec("f1", "correct", 0.025)] + [_rec("f1", "geometric", 0.04)]
            + [_rec("f2", "geometric", 0.2)] + [_rec("f2", "semantic", 0.045, landed="button")] * 2
            + [_rec("f2", "missing", nan, landed=None)]
            + [_rec("f3", "geometric", nan, landed=None, uv=[1.0, 2.0])]  # placed in the image only, off the object
            + [_rec("f3", "correct", 0.0)]
            + [_rec("f3", "correct", 0.0, visible=False)] * 5)  # not visible: not counted
    s = summarize_methods(recs, n_boot=500)["full"]["all"]
    assert s["n"] == 10 and s["n_frames"] == 3 and s["correct"] == 0.4
    assert s["part_hit"] == pytest.approx(6 / 10) and s["on_part"] == pytest.approx(7 / 10)  # on_part counts off-object too
    assert (s["within_2cm"], s["within_3cm"], s["within_5cm"]) == (pytest.approx(0.3), pytest.approx(0.4), pytest.approx(0.7))
    assert set(s["ci"]) == set(CI_METRICS) == {"correct", "part_hit", "within_2cm", "within_3cm", "within_5cm"}
    for k in CI_METRICS:
        lo, hi = s["ci"][k]
        assert 0.0 <= lo <= s[k] <= hi <= 1.0 and hi > lo
    frames = [r["frame"] for r in recs if r["gt_visible"]]
    assert tuple(s["ci"]["within_3cm"]) == bootstrap_ci([r["within_3cm"] for r in recs if r["gt_visible"]],
                                                        [("c", "ref", "t1", f) for f in frames], 500)
    # the same frame name on another target, or under another reference, is another cluster
    two = summarize_methods(recs + [dict(r, target="t2") for r in recs] + [dict(r, reference="b") for r in recs], n_boot=50)
    assert two["full"]["all"]["n_frames"] == 9 and two["full"]["all"]["within_3cm"] == pytest.approx(0.4)
    # no resamples asked for, or a single frame: the shares are there, the intervals are not
    for quiet in (summarize_methods(recs, n_boot=0), summarize_methods([r for r in recs if r["frame"] == "f1"])):
        q = quiet["full"]["all"]
        assert q["part_hit"] > 0 and all(np.isnan(q["ci"][k]).all() for k in CI_METRICS)
    md = distance_markdown({"full": {"all": s}}).splitlines()
    assert md[0] == "| method | category | n | part hit | within 2 cm | within 3 cm | within 5 cm |"
    cells = [f"{s[k]:.2f} [{s['ci'][k][0]:.2f}, {s['ci'][k][1]:.2f}]" for k in CI_METRICS[1:]]
    assert md[2] == "| full | all | 10 | " + " | ".join(cells) + " |"
    plain = distance_markdown(summarize_methods(recs, n_boot=0)).splitlines()
    assert plain[2:] == ["| full | c | 10 | 0.60 | 0.30 | 0.40 | 0.70 |", "| full | all | 10 | 0.60 | 0.30 | 0.40 | 0.70 |"]
    both = summary_markdown({"full": {"all": s}})
    assert both.splitlines()[0].startswith("| method | category | n | correct |") and "## Distance to the right spot" in both


def test_records_written_before_the_measures_still_summarise():
    old = [{k: v for k, v in r.items() if k not in ("part_hit", "within_2cm", "within_3cm", "within_5cm", "reference",
                                                    "target", "frame")}
           for r in [_rec("f1", "correct", 0.01), _rec("f1", "semantic", 0.045, landed="button"), _rec("f1", "missing", float("nan"), landed=None)]]
    s = summarize_methods(old)["full"]["all"]
    assert (s["part_hit"], s["within_2cm"], s["within_5cm"]) == (pytest.approx(1 / 3), pytest.approx(1 / 3), pytest.approx(2 / 3))
    bare = [{k: v for k, v in r.items() if k not in ("landed_part", "target_part")} for r in old]
    assert np.isnan(summarize_methods(bare)["full"]["all"]["part_hit"])
    assert distance_markdown(summarize_methods(bare)).splitlines()[-1].startswith("| full | all | 3 | - | 0.33")


def test_without_depth_the_distances_are_not_measured_and_print_as_a_dash():
    """An evaluation without depth has no 3D distance for any placement: within 2 / 3 / 5 cm cannot be measured,
    and 0.00 would read as "never near"."""
    nan = float("nan")
    recs = [_rec("f1", "correct", nan, uv=[1.0, 2.0]), _rec("f2", "geometric", nan, uv=[3.0, 2.0]),
            _rec("f2", "missing", nan, landed=None), _rec("f3", "correct", nan, uv=[1.0, 2.0])]
    s = summarize_methods(recs, n_boot=50)["full"]["all"]
    assert s["part_hit"] == 0.75 and all(np.isfinite(s["ci"]["part_hit"]))
    for k in ("within_2cm", "within_3cm", "within_5cm"):
        assert np.isnan(s[k]) and np.isnan(s["ci"][k]).all()
    row = distance_markdown({"full": {"all": s}}).splitlines()[2]
    assert row.startswith("| full | all | 4 | 0.75 [") and row.endswith("] | - | - | - |")
    assert "nan" not in summary_markdown({"full": {"all": s}}).split("## Distance to the right spot")[1]
    # nothing placed at all is another matter: nothing was near, and the shares say 0
    nothing = summarize_methods([_rec("f1", "missing", nan, landed=None)] * 3, n_boot=0)["full"]["all"]
    assert (nothing["within_2cm"], nothing["within_5cm"]) == (0.0, 0.0)
    # one placement with a distance is enough to measure the others as "not near"
    mixed = summarize_methods(recs + [_rec("f3", "correct", 0.01)], n_boot=0)["full"]["all"]
    assert mixed["within_2cm"] == pytest.approx(1 / 5)


def test_a_frame_judged_under_several_references_is_one_cluster_when_asked():
    """Records that pool references over the same target frames: with the reference in the cluster a frame
    counts once per reference, and the interval shrinks as if there were that many more frames."""
    rng = np.random.default_rng(1)
    base = [_rec(f"f{i}", cls, 0.01) for i in range(30) for cls in [rng.choice(["correct", "gross"])] * 4]
    four = [dict(r, reference=ref) for ref in "abcd" for r in base]  # the same placements under four references
    per_reference = summarize_methods(four, n_boot=400)["full"]["all"]
    per_frame = summarize_methods(four, n_boot=400, cluster_keys=("target", "frame"))["full"]["all"]
    once = summarize_methods(base, n_boot=400, cluster_keys=("target", "frame"))["full"]["all"]
    assert (per_reference["n_frames"], per_frame["n_frames"], once["n_frames"]) == (120, 30, 30)
    assert per_reference["correct"] == per_frame["correct"] == once["correct"]
    assert per_frame["ci"]["correct"] == pytest.approx(once["ci"]["correct"]), "counting a frame four times adds nothing"

    def width(s: dict) -> float:
        return s["ci"]["correct"][1] - s["ci"]["correct"][0]

    assert width(per_reference) < 0.65 * width(per_frame), "about half: four times the clusters"
    default = summarize_methods(base, n_boot=400)["full"]["all"]
    assert default["ci"] == summarize_methods(base, n_boot=400, cluster_keys=("category", "reference", "target", "frame"))["full"]["all"]["ci"]


def test_record_measures_agree_with_the_distance_and_the_parts(procedural):
    for r in procedural["records"]:
        d = r["distance_m"]
        for key, lim in (("within_2cm", 0.02), ("within_3cm", 0.03), ("within_5cm", 0.05)):
            assert r[key] == (d == d and d <= lim)
        assert r["part_hit"] == (r["landed_part"] is not None and r["landed_part"] == r["target_part"])
        if r["error_class"] == "correct":
            assert r["part_hit"] and (r["within_3cm"] or d != d)  # correct in 3D means within the 3 cm tolerance
        if not r["placed"]:
            assert not (r["part_hit"] or r["within_5cm"])
    for m, cats in procedural["summary"]["test"].items():
        s = cats["all"]
        test = [r for r in procedural["records"] if r["method"] == m and r["split"] == "test" and r["gt_visible"]]
        assert s["n"] == len(test) and s["n_frames"] == len({r["frame"] for r in test})
        for k in CI_METRICS[1:]:
            assert s[k] == pytest.approx(np.mean([r[k] for r in test]))
            assert np.isnan(s["ci"][k]).all() or s["ci"][k][0] <= s[k] + 1e-9 <= s["ci"][k][1] + 2e-9


# ----------------------------------------------------------------------------- 8. command line
def test_new_options_parse():
    p = build_parser()
    a = p.parse_args(["eval"])
    assert (a.fallback_confidence, a.canonical, a.boot, a.spot_cache, a.lifted) == ("hit_rate", "auto", 2000, None, "lifted")
    a = p.parse_args(["eval", "--fallback-confidence", "not_visible", "--canonical", "off", "--boot", "50",
                      "--spot-cache", "cache", "--lifted", "lifted_merged"])
    assert (a.fallback_confidence, a.canonical, a.boot, a.spot_cache, a.lifted) == ("not_visible", "off", 50, "cache",
                                                                                    "lifted_merged")
    for bad in (["eval", "--canonical", "maybe"], ["eval", "--fallback-confidence", "p"], ["eval-pairs"]):
        with pytest.raises(SystemExit):
            p.parse_args(bad)
    a = p.parse_args(["author", "inst", "--id", "task@machine", "--lifted", "lifted_merged"])
    assert (a.instance, a.id, a.lifted, a.out) == ("inst", "task@machine", "lifted_merged", None)
    a = p.parse_args(["author", "inst"])
    assert (a.id, a.lifted) == (None, "lifted")
    a = p.parse_args(["merge-parts", "inst"])
    assert (a.source, a.out, a.in_place, a.overwrite, a.add_evidence, a.masks) == ("lifted", "lifted_merged", False, False,
                                                                                  False, "sam")
    assert all(getattr(a, k) is None for k in ("min_comembership", "min_pair_agreement", "min_view_share", "min_coobserved",
                                               "contact_gap", "max_group_size", "target_parts", "names", "guidance",
                                               "guidance_out"))
    a = p.parse_args(["merge-parts", "inst", "--from", "lifted_raw", "--in-place", "--add-evidence", "--masks", "gt",
                      "--min-comembership", "0.7", "--min-pair-agreement", "0.2", "--min-view-share", "0.1",
                      "--min-coobserved", "5", "--contact-gap", "0.3", "--no-contact", "--max-group-size", "9",
                      "--target-parts", "40", "--names", "freeze", "--guidance", "g.json", "--guidance-out", "o.json",
                      "--overwrite"])
    assert (a.source, a.in_place, a.add_evidence, a.masks, a.no_contact, a.overwrite) == ("lifted_raw", True, True, "gt",
                                                                                         True, True)
    assert (a.min_comembership, a.min_pair_agreement, a.min_view_share, a.min_coobserved, a.contact_gap) == (0.7, 0.2, 0.1,
                                                                                                             5, 0.3)
    assert (a.max_group_size, a.target_parts, a.names, a.guidance, a.guidance_out) == (9, 40, "freeze", "g.json", "o.json")
    assert "merge-parts" in p.format_help()


def test_eval_command_passes_its_options_on(world, tmp_path):
    out, cache = tmp_path / "out", tmp_path / "cache"
    main(["--device", "cpu", "eval", "--root", str(world.synth), "--categories", "cabinet", "--out", str(out),
          "--methods", "full, dense", "--masks", "gt", "--features", "handcrafted", "--frames", "2", "--boot", "0",
          "--canonical", "off", "--fallback-confidence", "not_visible", "--spot-cache", str(cache), "--lifted", "lifted/"])
    summary = load_json(out / "summary.json")
    assert summary["config"]["lifted"] == "lifted", "the slash a shell completes a folder with names the same folder"
    assert set(summary["targets"]["cabinet"]) == {"t1", "t2"} and summary["targets"]["cabinet"]["t1"]["steps"] == len(world.guidance["anchors"])
    assert summary["config"]["canonical"] is False and summary["config"]["n_boot"] == 0
    assert summary["config"]["fallback_confidence"] == "not_visible" and summary["config"]["methods"] == ["full", "dense"]
    recs = read_records(out)
    assert {r["method"] for r in recs} == {"full", "dense"} and len({r["frame"] for r in recs}) == 2
    assert all(r["canonical"] is False and r["model_source"] != "canonical" for r in recs if r["method"] == "full")
    assert len(list((cache / "cabinet" / "ref").glob("*.npz"))) == 1
    assert "[" not in (out / "summary.md").read_text(encoding="utf-8").split("## Distance to the right spot")[1]


@pytest.mark.parametrize("args, message", [
    (["--methods", "full,hybird"], r"eval: unknown methods \['hybird'\]"),
    (["--methods", "full, hybird"], r"eval: unknown methods \['hybird'\];"),  # spaces are stripped
    (["--methods", ","], "eval: unknown methods"),
    (["--frames", "0"], "eval: --frames must be at least 1"),
    (["--frames", "-2"], "eval: --frames must be at least 1"),
    (["--out", "{file}"], "eval: --out .* is a file, not a folder"),
])
def test_a_wrong_use_of_eval_is_one_line_before_anything_runs(world, tmp_path, args, message):
    """The checks eval-pairs has: a typo in --methods, --frames 0 (which used to evaluate every frame) and an --out
    that names a file (which used to fail after the whole run, with every result lost)."""
    (tmp_path / "taken").write_text("x", encoding="utf-8")
    args = [a.format(file=(tmp_path / "taken").as_posix()) for a in args]
    out = ["--out", str(tmp_path / "out")] if "--out" not in args else []
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval", "--root", str(world.synth), "--categories", "cabinet", "--masks", "gt",
              "--features", "handcrafted", "--boot", "0", *out, *args])
    assert re.match(message, str(stop.value)), stop.value
    assert not (tmp_path / "out").exists() and (tmp_path / "taken").read_text(encoding="utf-8") == "x"


def test_merge_parts_and_author_commands_end_to_end(world, tmp_path, capsys):
    inst = copy_instance(world.ref, tmp_path / "ref")
    pm = PartMap.load(inst / "lifted")
    for p in pm.parts:  # only the doors keep their hand names, so that there is something to merge
        if not p.name.startswith("door"):
            p.name = p.concept = p.label = ""
    pm.save(inst / "lifted")
    raw_stamp = partmap_stamp(pm)
    pkg = author_guidance(inst, pm)  # authored on the map as it now is
    assert load_json(inst / "guidance.json") == pkg and pkg["partmap"] == raw_stamp
    # a sibling folder, with the package taken over to it
    main(["--device", "cpu", "merge-parts", str(inst), *LENIENT, "--guidance", str(inst / "guidance.json")])
    shown = capsys.readouterr().out
    assert '"parts_before": 12' in shown and '"parts_after": 8' in shown and "anchors remapped" in shown
    merged = PartMap.load(inst / "lifted_merged")
    rep = load_json(inst / "lifted_merged" / "merge_report.json")
    assert merged.n_parts == 8 < pm.n_parts == rep["parts_before"] and rep["config"]["names"] == "freeze"
    assert rep["config"]["require_contact"] is False and rep["config"]["target_parts"] == 8
    moved = load_json(guidance_file(inst, "lifted_merged"))
    assert moved["partmap"] == partmap_stamp(merged) and load_json(inst / "guidance.json") == pkg
    for a, b in zip(pkg["anchors"], moved["anchors"]):
        assert b["part_id"] == rep["mapping"][a["part_id"]] and b["position"] == a["position"] and b["id"] == a["id"]
    # the evaluation runs on the merged map with its own package
    ce = CategoryEval(None, "cabinet", config(methods=("full", "canonical"), calibrate=False, max_frames=1), world.ext,
                      ref_dir=inst, target_dirs=world.targets[:1], lifted="lifted_merged")
    assert ce.pm.n_parts == 8 and ce.guidance == moved and len(ce.run()) > 0
    with pytest.raises(ValueError, match="another part map"):  # the raw map's package does not fit the merged map
        CategoryEval(None, "cabinet", config(methods=("full",)), world.ext, ref_dir=inst, target_dirs=[],
                     lifted="lifted_merged", guidance=pkg)
    with pytest.raises(FileExistsError):
        main(["merge-parts", str(inst), *LENIENT])
    main(["merge-parts", str(inst), *LENIENT, "--overwrite", "--guidance", str(inst / "guidance.json"),
          "--guidance-out", str(tmp_path / "elsewhere.json")])
    assert load_json(tmp_path / "elsewhere.json") == moved
    # in place: lifted/ becomes the merged map, the raw map and its package are kept beside it
    main(["merge-parts", str(inst), *LENIENT, "--in-place", "--guidance", str(inst / "guidance.json")])
    assert partmap_stamp(PartMap.load(inst / "lifted")) == partmap_stamp(merged)
    assert partmap_stamp(PartMap.load(inst / "lifted_raw")) == raw_stamp
    assert load_json(inst / "guidance.json") == moved and load_json(guidance_file(inst, "lifted_raw")) == pkg
    with pytest.raises(FileExistsError, match="raw"):
        main(["merge-parts", str(inst), *LENIENT, "--in-place"])
    main(["merge-parts", str(inst), "--from", "lifted_raw", *LENIENT, "--in-place", "--guidance",
          str(guidance_file(inst, "lifted_raw"))])
    assert load_json(inst / "guidance.json") == moved
    # the package is read and checked before the merge writes anything: a mistyped path, or a package that is
    # not on the map being merged (here: already taken over to the merged one), leaves everything as it was
    lifted = {f.name: f.read_bytes() for f in (inst / "lifted").iterdir() if f.is_file()}
    for wrong, message in ((inst / "guidence.json", "no such file. Nothing was merged"),
                           (inst / "guidance.json", "was not authored on .*Nothing was merged")):
        with pytest.raises(SystemExit, match=message):
            main(["merge-parts", str(inst), "--from", "lifted_raw", *LENIENT, "--in-place", "--overwrite", "--guidance", str(wrong)])
        assert {f.name: f.read_bytes() for f in (inst / "lifted").iterdir() if f.is_file()} == lifted
        assert load_json(inst / "guidance.json") == moved and load_json(guidance_file(inst, "lifted_raw")) == pkg
    fresh = tmp_path / "fresh.json"
    with pytest.raises(SystemExit, match="no such file"):
        main(["merge-parts", str(inst), "--from", "lifted_raw", "--out", "lifted_new", *LENIENT, "--guidance", str(fresh)])
    assert not (inst / "lifted_new").exists()
    # a part map that has no copy anywhere is not merged over without being asked to
    lone = copy_instance(world.ref, tmp_path / "lone")
    shutil.copytree(lone / "lifted", lone / "other")
    with pytest.raises(SystemExit, match="never copied"):
        main(["merge-parts", str(lone), "--from", "other", "--in-place"])
    main(["merge-parts", str(lone), "--from", "other", "--in-place", "--overwrite"])
    # author: a package for a named part-map folder, under a chosen id
    capsys.readouterr()
    main(["author", str(inst), "--lifted", "lifted_raw", "--id", "cabinet-doors@raw", "--out", str(tmp_path / "g.json")])
    assert "guidance cabinet-doors@raw" in capsys.readouterr().out
    named = load_json(tmp_path / "g.json")
    assert named["id"] == "cabinet-doors@raw" and named["task"] == "cabinet-doors" and named["partmap"] == raw_stamp
    assert {k: v for k, v in named.items() if k != "id"} == {k: v for k, v in pkg.items() if k != "id"}
    main(["author", str(inst), "--lifted", "lifted_merged"])
    again = load_json(guidance_file(inst, "lifted_merged"))
    assert again["id"] == "cabinet-doors" and again["partmap"] == partmap_stamp(merged)
    main(["author", str(inst)])
    assert load_json(inst / "guidance.json")["partmap"] == partmap_stamp(PartMap.load(inst / "lifted"))
    # "lifted_raw/" as a shell completes it names the same folder and the same guidance file
    guidance_file(inst, "lifted_raw").unlink()
    main(["author", str(inst), "--lifted", "lifted_raw/"])
    assert load_json(guidance_file(inst, "lifted_raw"))["partmap"] == raw_stamp
    assert not [f for f in inst.iterdir() if f.is_dir() and f.name.startswith("guidance")]
    main(["merge-parts", str(inst), "--from", "lifted_raw/", "--out", "lifted_again", *LENIENT])
    assert partmap_stamp(PartMap.load(inst / "lifted_again")) == partmap_stamp(merged)


# ----------------------------------------------------------------------------- targets that are labelled in part
def test_a_segment_of_an_unlabelled_part_is_nobodys_on_a_partly_labelled_target():
    labels = np.zeros((10, 10), int)
    labels[:, :5], labels[:, 5:] = 1, 2
    gt = np.zeros((10, 10), int)
    gt[:, :5] = 3  # segment 1 lies on part 2
    gt[0, 5] = 3  # segment 2 is an unlabelled part that overlaps part 2 by one pixel
    assert region_truth(labels, gt, [1, 2]) == {1: 2, 2: 2}, "with every part labelled, unlabelled pixels are background"
    assert region_truth(labels, gt, [1, 2], partial=True) == {1: 2, 2: -1}
    gt[:6, 5:] = 3  # more than half of all its pixels: it is that part after all
    assert region_truth(labels, gt, [1, 2], partial=True) == {1: 2, 2: 2}


def test_a_partly_labelled_target_does_not_give_its_unlabelled_parts_to_their_neighbours(world, tmp_path):
    """A hand-annotated machine is labelled on the parts of the steps and their look-alikes only. A placement on
    a part nobody labelled must not count for the nearest labelled part, which next to the step's own part
    would read as "on the right part"."""
    t1 = world.targets[0]
    g = load_gaussians_ply(t1 / "splat.ply")
    meta = load_json(t1 / "object.json")
    gp = g.extra["gt_part"].astype(np.int32)
    step_parts = {a["part_id"] for a in meta["anchors_gt"] if a.get("part_id") is not None}
    drop = [p["id"] for p in meta["parts"] if p["id"] not in step_parts]
    assert drop and step_parts, "some parts carry no step: those stay unlabelled"
    part = copy_instance(t1, tmp_path / "t1")
    save_gaussians_ply(part / "splat.ply", g, include_extra=False)
    np.save(part / GT_PART_FILE, np.where(np.isin(gp, drop), -1, gp).astype(np.int32))
    for f in (part / "live" / "gt").glob("*.png"):
        lab = load_label_png(f)
        lab[np.isin(lab, [d + 1 for d in drop])] = 0
        save_label_png(f, lab)
    ce = category_eval(world, config(methods=("full", "dense", "manual"), calibrate=False), target_dirs=[t1, part])
    whole, partial = ce.target(t1), ce.target(part)
    assert not whole.partial and whole.truth.unlabelled is None and partial.partial and partial.truth.n == whole.truth.n
    tol = ce.cfg.tolerances
    solid = g.opacities() > 0.3
    kept = np.nonzero(solid & ~np.isin(gp, drop) & (gp >= 0))[0]
    gone = np.nonzero(solid & np.isin(gp, drop))[0]
    # the unlabelled surface sample that lies nearest to a labelled one: the old lookup gave it to that neighbour
    from scipy.spatial import cKDTree
    d, _ = cKDTree(g.means[kept]).query(g.means[gone])
    x = g.means[gone[int(np.argmin(d))]]
    neighbour = landed_part_3d(partial.truth, x, tol.lookup_m)
    assert d.min() < tol.lookup_m and neighbour is not None and neighbour not in drop
    assert landed_3d(whole.truth, x, tol.lookup_m) == gp[gone[int(np.argmin(d))]]
    assert landed_3d(partial.truth, x, tol.lookup_m) == UNLABELLED == -1
    y = g.means[kept[0]]
    assert landed_3d(partial.truth, y, tol.lookup_m) == landed_3d(whole.truth, y, tol.lookup_m) == gp[kept[0]]
    assert landed_3d(partial.truth, y + 5.0, tol.lookup_m) is None, "off the machine altogether"
    # as a placement for a step on the neighbouring part
    at = AnchorTruth(int(neighbour), g.means[kept[gp[kept] == neighbour][0]], np.zeros(2), True)
    pl = Placement("a0", 0, -1, None, None, x.tolist(), 0.5, "match")
    c = ce._classify(pl, at, None, None, None, partial.truth, 1.0)[2]
    assert (c.error_class.value, c.landed_part) == ("gross", None), "neither the step's part nor a labelled look-alike"
    assert ce._classify(pl, at, None, None, None, whole.truth, 1.0)[2].landed_part == gp[gone[int(np.argmin(d))]]
    # in the records: flagged, gross, on no part; on a fully labelled target there is no such record
    full_labels = ce.run(targets=[t1])
    assert not any(r["landed_unlabelled"] for r in full_labels)
    partly = ce.run(targets=[part])
    flagged = [r for r in partly if r["landed_unlabelled"]]
    assert flagged and all(r["error_class"] == "gross" and r["landed_part"] is None and not r["part_hit"] for r in flagged)
    assert {r["step"] for r in partly} == {r["step"] for r in full_labels}, "every step part is labelled: no step is lost"
    assert any(r["part_hit"] for r in partly if r["method"] == "manual"), "the labelled parts are found as before"
    s = summarize_methods(partly, n_boot=0)["dense"]["all"]
    seen = [r for r in partly if r["method"] == "dense" and r["gt_visible"]]
    assert s["landed_unlabelled"] == pytest.approx(np.mean([r["landed_unlabelled"] for r in seen]))


def test_records_say_when_a_placement_landed_on_the_rest_part(world, tmp_path):
    """The annotation gives every Gaussian nobody clicked to one rest part ("body"). It touches every other
    part, so a placement on it reads as a "neighbor" confusion whatever lies there: the records say so."""
    t1 = world.targets[0]
    ce = category_eval(world, config(methods=("full", "dense"), calibrate=False))
    plain = ce.run(targets=[t1])
    assert ce.target(t1).rest is None and not any(r["landed_rest"] or r["landed_unlabelled"] for r in plain)
    rest = Counter(r["landed_part"] for r in plain if r["landed_part"] not in (None, r["target_part"])).most_common(1)[0][0]
    marked = copy_instance(t1, tmp_path / "t1")
    dump_json(dict(load_json(t1 / "object.json"), annotation={"rest": rest}), marked / "object.json")
    got = ce.run(targets=[marked])
    assert ce.target(marked).rest == ce.target(marked).truth.index(rest)
    assert differences(got, plain, skip=("landed_rest",)) == []
    assert any(r["landed_rest"] for r in got) and all(r["landed_rest"] == (r["landed_part"] == rest) for r in got)
    s = summarize_methods(got, n_boot=0)["dense"]["all"]
    seen = [r for r in got if r["method"] == "dense" and r["gt_visible"]]
    assert s["landed_rest"] == pytest.approx(np.mean([r["landed_rest"] for r in seen])) and s["landed_rest"] > 0
    assert s["semantic_rest"] == pytest.approx(np.mean([r["landed_rest"] and r["error_class"] == "semantic" for r in seen]))
    assert s["semantic_rest"] <= min(s["landed_rest"], s["semantic"]) and s["landed_unlabelled"] == 0.0
    assert summarize_methods(plain, n_boot=0)["dense"]["all"]["landed_rest"] == 0.0
