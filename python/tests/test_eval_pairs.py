"""The pair evaluation: every ordered pair of machines, a calibration that leaves the target machine out, the
calibration file, the show threshold and the oracle-alignment residual.

Everything runs on three tiny procedural cabinets built here that can each be reference and target (training
views, a part map lifted with ground-truth masks, an authored guidance package, live frames), two of them
units of one model, plus a fourth that is annotated for another task. Handcrafted descriptor, ground-truth
masks, CPU.
"""
import copy
import dataclasses
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cwar.cli import build_parser, main
from cwar.evaluation.pairs import (CALIBRATION_MODES, KIND_PRIOR, KINDS, MIN_SHOWN, PAIR_KINDS, THRESHOLDS, PairConfig,
                                   PairEvaluation, alignment_residuals, calibration_file, calibration_values,
                                   discover_instances, evaluate_pairs, fit_pairs, ignored_folders, list_pairs, lookup,
                                   pair_kind, pair_oracle, pairs_markdown, prepare_pairs, show_threshold,
                                   spot_correspondences, threshold_table, validate_calibration, write_pairs)
from cwar.evaluation.run import CategoryEval, EvalConfig, fit_calibration, smoothed_hit_rate
from cwar.lifting.lift import LiftConfig
from cwar.perception.features import build_extractor
from cwar.pipeline import author_guidance, lift_instance
from cwar.synth.dataset import generate_instance
from cwar.transfer.dense import DenseConfig
from cwar.transfer.geometry import yaw_rotation
from cwar.transfer.matching import MatchConfig, calibrate, rescore
from cwar.util import dump_json, load_json

NAMES = ["a", "b", "c"]
METHODS = ("full", "no_canonical", "hybrid", "dense", "canonical")
FILES = ("records.jsonl", "records_show.jsonl", "summary.json", "summary.md", "calibration.json")


# ----------------------------------------------------------------------------- data
@pytest.fixture(scope="module")
def machines(tmp_path_factory):
    """Cabinets a, b (one model) and c, each a reference and a target, and "odd": c annotated for another task
    and without a part map, so a target only."""
    base = tmp_path_factory.mktemp("pairs")
    for name, seed, reference, model in (("a", 0, True, "Cabinet 3000"), ("b", 11, False, "Cabinet 3000"),
                                         ("c", 12, False, None)):
        d = generate_instance("cabinet", name, base, seed=seed, reference=reference, n_train=8, n_test=0, n_live=3,
                              res=(160, 120), detail=0.4, device="cpu")
        pm = lift_instance(d, masks="gt", features="handcrafted", device="cpu",
                           cfg=LiftConfig(min_part_gaussians=8, min_view_pixels=4))
        author_guidance(d, pm)
        if model:
            dump_json(dict(load_json(d / "object.json"), model=model), d / "object.json")
    root = base / "cabinet"
    odd = root / "odd"
    shutil.copytree(root / "c", odd, ignore=shutil.ignore_patterns("lifted", "guidance.json", "train", "spots"))
    dump_json(dict(load_json(odd / "object.json"), instance="odd", task={"id": "cabinet-hinges", "title": "Another task"}),
              odd / "object.json")
    return SimpleNamespace(root=root, ext=build_extractor("handcrafted", "cpu"))


def config(**kw) -> PairConfig:
    return PairConfig(**{"methods": METHODS, "masks": "gt", "features": "handcrafted", "device": "cpu", "n_boot": 200, **kw})


def read_records(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]


def strict_json(path: Path) -> dict:
    """Read a file that must be strict JSON: no NaN and no Infinity."""
    def refuse(token):
        raise AssertionError(f"{path.name} holds {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def evaluated(machines, out: Path, names=None, **kw) -> SimpleNamespace:
    pe = PairEvaluation(discover_instances(machines.root, names, max_frames=kw.get("max_frames")), config(**kw), machines.ext)
    result = pe.evaluate()
    write_pairs(out, result)
    return SimpleNamespace(pe=pe, out=out, records=read_records(out), summary=strict_json(out / "summary.json"),
                           calibration=strict_json(out / "calibration.json"), result=result)


@pytest.fixture(scope="module")
def lmo(machines, tmp_path_factory):
    """The default protocol on everything under the root: leave the target machine out."""
    return evaluated(machines, tmp_path_factory.mktemp("lmo"))


def fold_of(run, record: dict) -> dict:
    return run.summary["folds"][record["fold"]]


# ----------------------------------------------------------------------------- 1. instances and pairs
def test_every_ordered_pair_is_evaluated_with_its_kind(lmo):
    s = lmo.summary
    want = {(r, t) for r in NAMES for t in NAMES}
    assert [(p["reference"], p["target"]) for p in s["pairs"]] == sorted(want), "the three same-machine pairs included"
    assert {(r["reference"], r["target"]) for r in lmo.records} == want
    kinds = {(p["reference"], p["target"]): p["kind"] for p in s["pairs"]}
    for (r, t), kind in kinds.items():
        assert kind == ("same_machine" if r == t else "same_model" if {r, t} == {"a", "b"} else "different_model")
    assert all(r["pair_kind"] == kinds[(r["reference"], r["target"])] and r["split"] == "test" for r in lmo.records)
    for p in s["pairs"]:
        assert set(p["methods"]) == set(METHODS) and p["frames"] == 3 and p["canonical"] is True
        recs = [r for r in lmo.records if (r["reference"], r["target"]) == (p["reference"], p["target"])]
        assert len(recs) == p["n_records"] > 0 and {r["method"] for r in recs} == set(METHODS)
        assert {r["frame"] for r in recs} <= {"live_000", "live_001", "live_002"}
        visible = [r for r in recs if r["method"] == "full" and r["gt_visible"]]
        assert p["methods"]["full"]["n"] == len(visible)
        assert p["methods"]["full"]["correct"] == pytest.approx(np.mean([r["error_class"] == "correct" for r in visible]))
    # per kind of pair and pooled: the same metrics, over the records of those pairs
    assert {k: s["kinds"][k]["pairs"] for k in KINDS} == {"pooled": 9, "same_machine": 3, "same_model": 2, "different_model": 4}
    assert {k: s["kinds"][k]["frames"] for k in KINDS} == {"pooled": 27, "same_machine": 9, "same_model": 6, "different_model": 12}
    for kind in KINDS:
        for m in METHODS:
            got = s["kinds"][kind]["methods"][m]
            sel = [r for r in lmo.records if r["method"] == m and r["gt_visible"] and kind in ("pooled", r["pair_kind"])]
            assert got["n"] == len(sel) and got["within_3cm"] == pytest.approx(np.mean([r["within_3cm"] for r in sel]))
            assert set(got["ci"]) == {"correct", "part_hit", "within_2cm", "within_3cm", "within_5cm"}
            lo, hi = got["ci"]["correct"]
            assert lo - 1e-9 <= got["correct"] <= hi + 1e-9, "six frames and more give an interval"
            # the bootstrap resamples target frames: a frame judged under three references is one frame
            assert got["n_frames"] == s["kinds"][kind]["target_frames"] == len({(r["target"], r["frame"]) for r in sel})
    assert {k: s["kinds"][k]["target_frames"] for k in KINDS} == {"pooled": 9, "same_machine": 9, "same_model": 6,
                                                                   "different_model": 9}
    for p in s["pairs"]:
        assert p["steps"] == {"steps": 10, "evaluated": 10, "skipped": []}
    # the same-machine control is the easy case, and copying the position is exact on it
    assert s["kinds"]["same_machine"]["methods"]["canonical"]["correct"] == 1.0
    assert s["kinds"]["same_machine"]["methods"]["full"]["correct"] > s["kinds"]["different_model"]["methods"]["full"]["correct"]


def test_a_pair_with_different_tasks_is_left_out_with_its_reason(lmo):
    s = lmo.summary
    assert sorted((x["reference"], x["target"]) for x in s["skipped"]) == [("a", "odd"), ("b", "odd"), ("c", "odd")]
    for x in s["skipped"]:
        assert "different tasks" in x["reason"] and "'cabinet-doors'" in x["reason"] and "'cabinet-hinges'" in x["reason"]
    assert not any("odd" in (r["reference"], r["target"]) for r in lmo.records)
    roles = {i["name"]: i for i in s["instances"]}
    assert list(roles) == ["a", "b", "c", "odd"]
    assert all(roles[n]["roles"] == {"reference": True, "target": True} and roles[n]["frames"] == 3 for n in NAMES)
    assert roles["odd"]["roles"] == {"reference": False, "target": True}
    assert "no part map in lifted/" in roles["odd"]["reasons"]["reference"] and roles["odd"]["reasons"]["target"] is None
    assert roles["a"]["model"] == roles["b"]["model"] == "Cabinet 3000" and roles["c"]["model"] is None
    assert roles["odd"]["task"] == "cabinet-hinges" and roles["a"]["task"] == "cabinet-doors"
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "## Pairs left out" in md and "- a -> odd: different tasks" in md


def test_instances_say_which_role_they_cannot_play_and_why(machines, tmp_path):
    found = {i.name: i for i in discover_instances(machines.root)}
    assert list(found) == ["a", "b", "c", "odd"] and all(i.canonical for i in found.values())
    assert found["a"].reference and found["a"].target and found["a"].frames == ["live_000", "live_001", "live_002"]
    assert found["a"].guidance_task == "cabinet-doors" and found["odd"].guidance_task is None
    assert pair_kind(found["a"], found["a"]) == "same_machine" and pair_kind(found["a"], found["b"]) == "same_model"
    assert pair_kind(found["a"], found["c"]) == pair_kind(found["c"], found["odd"]) == "different_model"
    # the same folders named one by one, and fewer frames
    named = discover_instances(machines.root, ["b", str(machines.root / "a")], max_frames=2)
    assert [i.name for i in named] == ["b", "a"] and named[0].frames == ["live_000", "live_001"]
    pairs, skipped = list_pairs(named)
    assert [p.key for p in pairs] == [("b", "b"), ("b", "a"), ("a", "b"), ("a", "a")] and skipped == []
    assert [p.kind for p in pairs] == ["same_machine", "same_model", "same_model", "same_machine"]
    assert all(p.canonical for p in pairs) and not any(p.canonical for p in list_pairs(named, canonical=False)[0])
    with pytest.raises(FileNotFoundError, match="not an instance folder"):
        discover_instances(machines.root, ["nothing"])
    with pytest.raises(ValueError, match="root folder or a list"):
        discover_instances(None)
    # what a machine lacks decides its roles
    work = tmp_path / "m"
    for name in ("bare", "blind", "unmarked", "nodepth"):
        shutil.copytree(machines.root / "a", work / name, ignore=shutil.ignore_patterns("spots"))
    (work / "bare" / "guidance.json").unlink()
    shutil.rmtree(work / "blind" / "live")
    dump_json(dict(load_json(work / "unmarked" / "object.json"), anchors_gt=[]), work / "unmarked" / "object.json")
    (work / "nodepth" / "live" / "depth" / "live_001.png").unlink()
    shutil.copytree(machines.root / "a", work / "other" / "bare", ignore=shutil.ignore_patterns("spots"))
    got = {i.name: i for i in discover_instances(work)}
    assert list(got) == ["bare", "blind", "nodepth", "unmarked"], "a folder without object.json and splat.ply is no instance"
    assert not got["bare"].reference and "no guidance package guidance.json" in got["bare"].reference_reason
    assert got["bare"].target and got["blind"].reference and got["unmarked"].reference
    assert "no evaluation frames (live/cameras.json)" in got["blind"].target_reason
    assert "no right spot is marked" in got["unmarked"].target_reason
    assert got["nodepth"].target_reason == "frame live_001 of live/ has no depth (depth/)" and got["nodepth"].frames == []
    assert discover_instances(work, ["nodepth"], max_frames=1)[0].target, "the frame without depth is not evaluated"
    with pytest.raises(ValueError, match="two instance folders are called bare"):
        discover_instances(work, ["bare", "other/bare"])
    # nothing that can be paired is an error that says why
    with pytest.raises(ValueError, match="no pair to evaluate.*unmarked: reference - yes, target - no right spot"):
        PairEvaluation(discover_instances(work, ["unmarked"]), config(), machines.ext)
    with pytest.raises(ValueError, match="unknown methods.*densest"):
        PairEvaluation(discover_instances(work, ["bare"]), config(methods=("full", "densest")), machines.ext)
    with pytest.raises(ValueError, match="calibration must be one of"):
        PairEvaluation(discover_instances(work, ["bare"]), config(calibration="leave-one-out"), machines.ext)


# ----------------------------------------------------------------------------- 2. leave the target machine out
def test_no_record_is_calibrated_on_its_target_machine(lmo):
    folds = lmo.summary["folds"]
    assert set(folds) == {f"leave-out:{n}" for n in NAMES}
    for name, fold in folds.items():
        others = sorted(set(NAMES) - {fold["left_out"]})
        assert name == fold["id"] == f"leave-out:{fold['left_out']}"
        assert fold["machines"] == others and fold["n_frames"] == 12
        assert sorted(map(tuple, fold["pairs"])) == sorted((r, t) for r in others for t in others)
        assert set(fold["methods"]) == {"full", "no_canonical", "hybrid", "dense"}
    for r in lmo.records:
        fold = fold_of(lmo, r)
        assert fold["left_out"] == r["target"] and r["calibrated_on"] == fold["machines"]
        assert r["target"] not in fold["machines"] and not any(r["target"] in pair for pair in fold["pairs"])
    for p in lmo.summary["pairs"]:
        (used,) = p["calibration"]
        assert used["fold"] == f"leave-out:{p['target']}" and p["target"] not in used["calibrated_on"]
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "## Leave-machine-out folds" in md and "| leave-out:a | b, c | 4 | 12 |" in md
    assert lmo.summary["protocol"] == {"calibration": "leave-machine-out", "optimistic": False,
                                       "note": lmo.summary["protocol"]["note"]}


def kind_of_pair(r: str, t: str) -> str:
    return "same_machine" if r == t else "same_model" if {r, t} == {"a", "b"} else "different_model"


def shrunk(hits: int, n: int, pooled_rate: float, prior: float = KIND_PRIOR):
    """The rate of one kind of pair, written out again: pulled towards the pooled rate of the same fit by
    ``prior`` pseudo-placements; nothing at all without a placement of the kind."""
    return None if n == 0 else pytest.approx((hits + prior * pooled_rate) / (n + prior))


def counted_by_hand(samples: dict, matcher: str, temperature: float, null_frac: float, source: str = "geometry",
                    outcomes: str | None = None) -> dict:
    """{pair: (n, hits)}: the placements of visible anchors that the matcher leaves without a segment under a
    temperature and a "not visible" score, counted with a plain loop over the samples (rescore, then count)."""
    out = {}
    for key, frames in samples.items():
        n = hits = 0
        for s in frames:
            assigned = rescore(s.matches[matcher][0], temperature, null_frac).assigned
            for an, o in zip(s.anchors, s.outcomes[outcomes or matcher]):
                if an["visible"] and assigned[an["ref"]] < 0 and o["source"] == source:
                    n, hits = n + 1, hits + bool(o["correct"])
        out[key] = (n, hits)
    return out


@pytest.mark.parametrize("left", ["a", "c"])
def test_a_fold_is_what_fitting_without_the_machine_gives(machines, lmo, left):
    """The fold recomputed from the two machines that are not left out: the samples collected again with the
    one-reference evaluation, the temperature fitted on them, and every rate counted by hand."""
    others = [n for n in NAMES if n != left]
    cfg = EvalConfig(methods=METHODS, masks="gt", features="handcrafted", device="cpu", n_boot=0)
    samples = {}
    for r in others:
        ce = CategoryEval(None, "cabinet", cfg, machines.ext, ref_dir=machines.root / r, target_dirs=[])
        for t in others:
            samples[(r, t)] = ce.collect_calibration([machines.root / t])
    assert all(left not in (s.reference, s.target) for v in samples.values() for s in v)
    pool = [s for v in samples.values() for s in v]
    fold = lmo.summary["folds"][f"leave-out:{left}"]
    assert fold["kind_prior"] == KIND_PRIOR == 10.0
    for m in ("full", "no_canonical"):
        got = fold["methods"][m]
        t, nf, _ = calibrate([s.matches[m] for s in pool])
        assert (got["temperature"], got["null_frac"]) == (t, nf), "fitted on the fold's own samples, and on nothing else"
        per_pair = counted_by_hand(samples, m, t, nf)
        n, hits = (sum(v[i] for v in per_pair.values()) for i in (0, 1))
        assert (got["counts"]["fallback"]["pooled"], got["counts"]["fallback_correct"]["pooled"]) == (n, hits)
        pooled_rate = smoothed_hit_rate(hits, n, MatchConfig().fallback_hit_rate)
        assert got["fallback_hit_rate"]["pooled"] == (pytest.approx(pooled_rate) if n else None)
        for kind in PAIR_KINDS:
            nk, hk = (sum(v[i] for k, v in per_pair.items() if kind_of_pair(*k) == kind) for i in (0, 1))
            assert (got["counts"]["fallback"][kind], got["counts"]["fallback_correct"][kind]) == (nk, hk)
            assert got["fallback_hit_rate"][kind] == shrunk(hk, nk, pooled_rate), "towards the pooled rate, not the default"
        assert sum(got["counts"]["fallback"][k] for k in PAIR_KINDS) == got["counts"]["fallback"]["pooled"]
        rows = [c for s in pool for c in s.matches[m][1].values()]
        assert got["counts"]["match"]["pooled"] == sum(c >= 0 for c in rows)
        assert got["counts"]["not_visible"]["pooled"] == sum(c < 0 for c in rows)
    # hybrid: the dense placements of the anchors the full matcher leaves unmatched under the fold's own values
    full = fold["methods"]["full"]
    per_pair = counted_by_hand(samples, "full", full["temperature"], full["null_frac"], "dense", "hybrid")
    n, hits = (sum(v[i] for v in per_pair.values()) for i in (0, 1))
    got = fold["methods"]["hybrid"]
    assert (got["counts"]["dense"]["pooled"], got["counts"]["dense_correct"]["pooled"]) == (n, hits)
    pooled_top = smoothed_hit_rate(hits, n, DenseConfig().max_confidence)
    assert got["max_confidence"]["pooled"] == pytest.approx(pooled_top)
    for kind in PAIR_KINDS:
        nk, hk = (sum(v[i] for k, v in per_pair.items() if kind_of_pair(*k) == kind) for i in (0, 1))
        assert got["counts"]["dense"][kind] == nk and got["max_confidence"][kind] == shrunk(hk, nk, pooled_top)
    # dense alone: every visible anchor
    dense = fold["methods"]["dense"]
    assert dense["counts"]["dense"]["pooled"] == sum(an["visible"] for s in pool for an in s.anchors)
    # the kind that the left-out machine takes with it is not in the set: its pairs get the pooled value
    absent = "same_model" if left in ("a", "b") else "different_model"
    assert full["counts"]["match"][absent] == 0 and full["fallback_hit_rate"][absent] is None
    # ... and the records whose target is the left-out machine were made with exactly these values
    seen = 0
    for r in others + [left]:
        kind = kind_of_pair(r, left)
        rate = lookup(full["fallback_hit_rate"], kind)[0]
        top = lookup(dense["max_confidence"], kind)[0]
        recs = [x for x in lmo.records if (x["reference"], x["target"]) == (r, left)]
        fallbacks = [x for x in recs if x["method"] == "full" and x["source"] == "geometry"]
        assert all(x["confidence"] == pytest.approx(rate) for x in fallbacks)
        seen += len(fallbacks)
        placed = [x for x in recs if x["method"] == "dense" and x["source"] == "dense"]
        assert placed and all(x["confidence"] == pytest.approx(min(x["raw_confidence"], top)) for x in placed)
    assert seen > 0, "some step fell back to geometry on the left-out machine"


def test_a_left_out_pair_is_matched_with_the_temperature_of_its_fold(machines, lmo):
    """The leak the protocol forbids, where it is hardest to see: the temperature and the "not visible" score
    decide which anchors are matched at all, and the fit on all pairs has seen the target machine. So the
    records of every left-out pair are made again with the one-reference evaluation under the fold's values,
    and must be the same. On this tiny data the folds can end at the temperature of the fit on all pairs, so
    one pair is also run under a fold whose "not visible" score always wins: nothing may be matched then."""
    fields = ("confidence", "source", "error_class", "placed", "landed_part")
    for fold in lmo.summary["folds"].values():
        target = fold["left_out"]
        for reference in NAMES:
            kind = kind_of_pair(reference, target)
            ce = CategoryEval(None, "cabinet", EvalConfig(methods=("full", "hybrid"), masks="gt", features="handcrafted",
                                                          device="cpu", n_boot=0),
                              machines.ext, ref_dir=machines.root / reference, target_dirs=[])
            applied = ce.apply_calibration(calibration_values(fold, kind))
            assert (applied["full"]["temperature"], applied["full"]["null_frac"]) == \
                (fold["methods"]["full"]["temperature"], fold["methods"]["full"]["null_frac"])
            want = {(r["frame"], r["method"], r["anchor"]): r for r in ce.run(targets=[machines.root / target], label="test")}
            got = [r for r in lmo.records if (r["reference"], r["target"]) == (reference, target) and r["method"] in ("full", "hybrid")]
            assert len(got) == len(want) > 0
            for r in got:
                w = want[(r["frame"], r["method"], r["anchor"])]
                assert all(r[f] == w[f] for f in fields), (reference, target, r["anchor"])
    # the values a pair runs with are the fold's, whatever the fit on all pairs says
    pe = lmo.pe
    pair = next(p for p in pe.pairs if p.key == ("a", "b"))
    usual = [r for r in lmo.records if (r["reference"], r["target"]) == ("a", "b") and r["method"] in ("full", "hybrid")]
    assert any(r["source"] == "match" for r in usual)
    fold = copy.deepcopy(lmo.summary["folds"]["leave-out:b"])
    fold["methods"]["full"]["null_frac"] = 100.0
    recs, values = pe._run(pair, fold, methods=("full", "hybrid"))
    assert values["full"]["null_frac"] == 100.0 and len(recs) == len(usual)
    assert not any(r["source"] == "match" for r in recs), "under this fold nothing is matched"
    assert all(r["fold"] == "leave-out:b" and r["calibrated_on"] == ["a", "c"] and r["pair_kind"] == "same_model" for r in recs)
    # ... and the next pair is not run with what the last one left behind
    again, _ = pe._run(pair, lmo.summary["folds"]["leave-out:b"], methods=("full", "hybrid"))
    assert [(r["source"], r["confidence"]) for r in again] == [(r["source"], r["confidence"]) for r in usual]


def test_with_two_machines_a_fold_is_the_other_machine_alone_and_says_so(machines, tmp_path):
    two = evaluated(machines, tmp_path / "out", ["a", "b"], methods=("full", "hybrid"), max_frames=2)
    folds = two.summary["folds"]
    assert {k: v["pairs"] for k, v in folds.items()} == {"leave-out:a": [["b", "b"]], "leave-out:b": [["a", "a"]]}
    assert all(f["n_frames"] == 2 for f in folds.values())
    by = {(p["reference"], p["target"]): p for p in two.summary["pairs"]}
    assert set(by) == {("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")}
    for (r, t), p in by.items():
        (used,) = p["calibration"]
        assert used["calibrated_on"] == [n for n in ("a", "b") if n != t], "never the target machine"
        fold = folds[used["fold"]]
        for m, v in used["values"].items():
            q = "max_confidence" if m == "hybrid" else "fallback_hit_rate"
            assert (v[q], v["source"][q]) == lookup(fold["methods"][m][q], p["kind"])
            if r != t:  # there is no pair of two machines left: the pooled value, or the default, and a flag
                assert v["source"][q] in ("pooled", "default") and f"{m}.{q}.same_model" in v["insufficient"]
                assert f"{m}.{q}.same_model" in used["insufficient"]
            if v["source"][q] == "pooled":  # the value in use rests on two frames: its own flag comes with it
                assert f"{m}.{q}.pooled" in fold["insufficient"] and f"{m}.{q}.pooled" in v["insufficient"]
                assert f"{m}.{q}.pooled" in used["insufficient"]
    warnings = two.summary["warnings"]
    assert any("fold leave-out:a" in w and "(b>b) holds no same_model pair" in w and "pooled values" in w for w in warnings)
    assert any("fewer than 100 labelled placements" in w and "full.fallback_hit_rate.same_model" in w for w in warnings)


# ----------------------------------------------------------------------------- 3. the calibration file
def test_the_calibration_file_is_valid_and_fitted_on_all_pairs(lmo):
    cal = lmo.calibration
    assert validate_calibration(cal) is cal and cal == strict_json(lmo.out / "calibration.json") == lmo.summary["calibration"]
    assert (cal["format"], cal["version"], cal["matcher"]) == ("cw-transfer-calibration", 1, "full")
    full = fit_pairs(lmo.pe.samples, lmo.pe.kinds)
    assert sorted(map(tuple, full["pairs"])) == sorted((r, t) for r in NAMES for t in NAMES), "no machine left out"
    assert full["machines"] == NAMES and full["n_frames"] == 27 and full["min_n"] == 100
    assert json.loads(json.dumps(full)) == {k: v for k, v in lmo.summary["calibration_all_pairs"].items()}
    m, hybrid, dense = full["methods"]["full"], full["methods"]["hybrid"], full["methods"]["dense"]
    assert (cal["temperature"], cal["null_frac"]) == (m["temperature"], m["null_frac"])
    assert cal["fallback_hit_rate"] == m["fallback_hit_rate"] and set(cal["fallback_hit_rate"]) == set(KINDS)
    # one ceiling in the file: hybrid's, which is what the dense placements of a part matcher's leftovers reach
    assert cal["dense_method"] == "hybrid" and cal["dense_max_confidence"] == hybrid["max_confidence"]
    assert cal["dense_max_confidence_by_method"] == {"hybrid": hybrid["max_confidence"], "dense": dense["max_confidence"]}
    assert cal["counts"]["fallback"] == m["counts"]["fallback"] and cal["counts"]["match"] == m["counts"]["match"]
    assert cal["counts"]["dense"] == hybrid["counts"]["dense"] and cal["counts"]["not_visible"] == m["counts"]["not_visible"]
    for key in ("fallback", "dense", "match", "not_visible"):
        assert sum(cal["counts"][key][k] for k in PAIR_KINDS) == cal["counts"][key]["pooled"] > 0
    # the second ceiling has its own counts and its own flags: it is counted on other placements
    assert cal["counts"]["dense_by_method"] == {"hybrid": hybrid["counts"]["dense"], "dense": dense["counts"]["dense"]}
    assert cal["counts"]["dense_by_method"]["dense"]["pooled"] > cal["counts"]["dense"]["pooled"]
    for name in ("hybrid", "dense"):
        for k in KINDS:
            assert (f"dense_max_confidence_by_method.{name}.{k}" in cal["insufficient"]) == \
                (cal["counts"]["dense_by_method"][name][k] < 100)
    for q, key in (("fallback_hit_rate", "fallback"), ("dense_max_confidence", "dense")):
        assert all((cal[q][k] is None) == (cal["counts"][key][k] == 0) for k in KINDS), "null: nothing was counted"
        assert all(0.0 < cal[q][k] < 1.0 for k in KINDS if cal[q][k] is not None)
    # the pooled values are those of one fit on every sample there is
    every = fit_calibration([s for v in lmo.pe.samples.values() for s in v])
    assert (cal["temperature"], cal["null_frac"]) == (every["full"]["temperature"], every["full"]["null_frac"])
    assert cal["fallback_hit_rate"]["pooled"] == pytest.approx(every["full"]["fallback_hit_rate"])
    assert cal["counts"]["fallback"]["pooled"] == every["full"]["n_fallback"]
    assert cal["dense_max_confidence"]["pooled"] == pytest.approx(every["hybrid"]["max_confidence"])
    made = cal["created_from"]
    assert len(made["pairs"]) == 9 and ["a", "b", "same_model"] in made["pairs"] and made["n_frames"] == 27
    assert made["show_threshold_records"] == "all-pairs values (in sample)" and made["held_out_records"] == "leave-machine-out"
    assert made["masks"] == "gt" and len(made["instances"]) == 4
    assert (cal["min_n"], cal["show_method"], cal["target_precision"]) == (100, "hybrid", 0.5)
    assert (cal["held_out_protocol"], cal["held_out_optimistic"]) == ("leave-machine-out", False)
    assert (cal["kind_prior"], cal["min_shown"]) == (KIND_PRIOR, MIN_SHOWN)
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "## Calibration (calibration.json, fitted on all pairs)" in md
    assert f"| fallback hit rate (full) | {cal['fallback_hit_rate']['pooled']:.3f} (n {cal['counts']['fallback']['pooled']})" in md


def test_lookup_takes_the_kind_then_pooled_then_the_code_default():
    table = {"pooled": 0.2, "same_machine": 0.5, "same_model": None}
    assert lookup(table, "same_machine") == (0.5, "same_machine")
    assert lookup(table, "same_model") == (0.2, "pooled"), "null is no value"
    assert lookup(table, "different_model") == (0.2, "pooled"), "nor is a missing key"
    assert lookup({"pooled": None, "same_model": None}, "same_model") == (None, "default")
    assert lookup({}, "same_machine") == lookup(None, "same_machine") == (None, "default")
    assert lookup({"pooled": 0.0}, "same_model") == (0.0, "pooled"), "zero is a value"
    shown = {"threshold": 0.3, "precision": 0.6, "coverage": 0.5}
    assert lookup({"pooled": shown, "different_model": None}, "different_model") == (shown, "pooled")


def test_every_pair_is_evaluated_with_the_value_of_its_kind(lmo):
    sources = set()
    for p in lmo.summary["pairs"]:
        (used,) = p["calibration"]
        fold = lmo.summary["folds"][used["fold"]]
        assert used["values"] == json.loads(json.dumps(calibration_values(fold, p["kind"])))
        for m, v in used["values"].items():
            if m in ("hybrid", "dense"):
                assert (v["max_confidence"], v["source"]["max_confidence"]) == lookup(fold["methods"][m]["max_confidence"], p["kind"])
                continue
            assert (v["temperature"], v["null_frac"]) == (fold["methods"][m]["temperature"], fold["methods"][m]["null_frac"])
            rate, source = lookup(fold["methods"][m]["fallback_hit_rate"], p["kind"])
            assert (v["fallback_hit_rate"], v["source"]["fallback_hit_rate"]) == (rate, source)
            sources.add(source)
            if source == p["kind"]:
                assert fold["methods"][m]["counts"]["fallback"][p["kind"]] > 0
            else:
                assert fold["methods"][m]["counts"]["fallback"][p["kind"]] == 0
            # what the records show is that value, or the code default when there is none
            want = MatchConfig().fallback_hit_rate if rate is None else rate
            recs = [r for r in lmo.records if (r["reference"], r["target"], r["method"]) == (p["reference"], p["target"], m)
                    and r["source"] == "geometry"]
            assert all(r["confidence"] == pytest.approx(want) for r in recs)
    assert {"pooled"} < sources and sources & set(PAIR_KINDS), sources


def test_a_quantity_fitted_on_too_few_placements_is_listed_as_insufficient(lmo):
    samples, kinds = lmo.pe.samples, lmo.pe.kinds
    base = fit_pairs(samples, kinds, min_n=1)
    counts = base["methods"]["full"]["counts"]
    n = counts["fallback"]["pooled"]
    assert n > 1
    # with one placement asked for, only what counted nothing at all is insufficient
    tables = (("full", "fallback_hit_rate", "fallback"), ("no_canonical", "fallback_hit_rate", "fallback"),
              ("hybrid", "max_confidence", "dense"), ("dense", "max_confidence", "dense"))

    def empty(fitted: dict) -> set:
        return {f"{m}.{q}.{k}" for m, q, c in tables for k in KINDS if fitted["methods"][m]["counts"][c][k] == 0}

    assert set(base["insufficient"]) == empty(base)
    alone = fit_pairs(samples, kinds, [("a", "a"), ("c", "c")], min_n=1)  # no pair of two machines to count on
    assert alone["pairs"] == [["a", "a"], ["c", "c"]] and alone["machines"] == ["a", "c"] and alone["n_frames"] == 6
    assert set(alone["insufficient"]) == empty(alone) >= {f"{m}.{q}.{k}" for m, q, _ in tables
                                                         for k in ("same_model", "different_model")}
    assert alone["methods"]["full"]["fallback_hit_rate"]["same_model"] is None
    assert alone["methods"]["dense"]["counts"]["dense"]["same_machine"] == alone["methods"]["dense"]["counts"]["dense"]["pooled"] > 0
    # exactly at the count it is enough, one above it is not
    assert "full.fallback_hit_rate.pooled" not in fit_pairs(samples, kinds, min_n=n)["insufficient"]
    assert "full.fallback_hit_rate.pooled" in fit_pairs(samples, kinds, min_n=n + 1)["insufficient"]
    seen = counts["match"]["pooled"]
    assert "full.temperature" not in fit_pairs(samples, kinds, min_n=seen)["insufficient"]
    assert "full.temperature" in fit_pairs(samples, kinds, min_n=seen + 1)["insufficient"]
    least = min(seen, counts["not_visible"]["pooled"])
    assert "full.null_frac" not in fit_pairs(samples, kinds, min_n=least)["insufficient"]
    assert "full.null_frac" in fit_pairs(samples, kinds, min_n=least + 1)["insufficient"], "it needs both kinds of row"
    # far above every count everything is insufficient, and the values themselves do not change
    huge = fit_pairs(samples, kinds, min_n=10 ** 6)
    names = {f"{m}.{q}" for m in ("full", "no_canonical") for q in ("temperature", "null_frac")}
    names |= {f"{m}.fallback_hit_rate.{k}" for m in ("full", "no_canonical") for k in KINDS}
    names |= {f"{m}.max_confidence.{k}" for m in ("hybrid", "dense") for k in KINDS}
    assert set(huge["insufficient"]) == names and len(huge["insufficient"]) == len(names)
    assert huge["methods"] == base["methods"]
    # the file says the same, under the names its readers know
    show = lmo.summary["show_threshold"]
    by_method = {f"dense_max_confidence_by_method.{m}.{k}": (m, k) for m in ("hybrid", "dense") for k in KINDS}
    low = calibration_file(base, dict(show, min_n=1))
    assert low["min_n"] == 1 and validate_calibration(json.loads(json.dumps(low)))
    assert set(low["insufficient"]) == {f"{q}.{k}" for q, c in (("fallback_hit_rate", "fallback"), ("dense_max_confidence", "dense"),
                                                                 ("show_threshold", "show")) for k in KINDS if low["counts"][c][k] == 0} \
        | {name for name, (m, k) in by_method.items() if low["counts"]["dense_by_method"][m][k] == 0}
    high = calibration_file(huge, show)
    assert set(high["insufficient"]) == {"temperature", "null_frac"} | set(by_method) | {
        f"{q}.{k}" for q in ("fallback_hit_rate", "dense_max_confidence", "show_threshold") for k in KINDS}
    assert validate_calibration(json.loads(json.dumps(high)))
    # the file flags a quantity below min_n, not at it
    at = calibration_file(fit_pairs(samples, kinds, min_n=n))
    above = calibration_file(fit_pairs(samples, kinds, min_n=n + 1))
    assert at["counts"]["fallback"]["pooled"] == n and "fallback_hit_rate.pooled" not in at["insufficient"]
    assert "fallback_hit_rate.pooled" in above["insufficient"]
    nd = at["counts"]["dense_by_method"]["dense"]["pooled"]
    assert "dense_max_confidence_by_method.dense.pooled" not in calibration_file(fit_pairs(samples, kinds, min_n=nd))["insufficient"]
    assert "dense_max_confidence_by_method.dense.pooled" in calibration_file(fit_pairs(samples, kinds, min_n=nd + 1))["insufficient"]
    # and so does the run: with the default of 100 the tiny data is flagged where it is reported
    cal = lmo.calibration
    for q, c in (("fallback_hit_rate", "fallback"), ("dense_max_confidence", "dense"), ("show_threshold", "show")):
        assert all((f"{q}.{k}" in cal["insufficient"]) == (cal["counts"][c][k] < 100) for k in KINDS)
    # a show threshold rests on the placements it shows, not on all the placements of the kind
    for k in KINDS:
        entry = cal["show_threshold"][k]
        assert cal["counts"]["show"][k] == (entry["n"] if entry.get("unreached") else entry["n_shown"]) <= entry["n"]
    assert ("temperature" in cal["insufficient"]) == (cal["counts"]["match"]["pooled"] < 100)
    for fold in lmo.summary["folds"].values():
        assert "full.fallback_hit_rate.pooled" in fold["insufficient"], "at most a few dozen fallbacks per fold"
    for p in lmo.summary["pairs"]:
        assert f"full.fallback_hit_rate.{p['kind']}" in p["calibration"][0]["insufficient"]
    assert any(w.startswith("calibration.json: fitted on fewer than 100") for w in lmo.summary["warnings"])
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "A value marked * rests on fewer than 100 labelled placements" in md and " *" in md and "## Warnings" in md
    # the folds table marks every value of a fold that rests on too little, as the calibration table does
    for fold in lmo.summary["folds"].values():
        line = next(ln for ln in md.splitlines() if ln.startswith(f"| {fold['id']} |"))
        cells = [c.strip() for c in line.strip("|").split("|")]
        full = fold["methods"]["full"]
        assert cells[4] == f"{full['temperature']:.3f}" + (" *" if "full.temperature" in fold["insufficient"] else "")
        for cell, k in zip(cells[6:10], KINDS):
            flagged = f"full.fallback_hit_rate.{k}" in fold["insufficient"]
            assert cell.endswith(" *") == flagged and f"(n {full['counts']['fallback'][k]})" in cell
        assert any(c.endswith(" *") for c in cells[6:10])
    # a method that nothing was fitted for is named all the same, with nothing in it
    none = fit_pairs({}, {}, methods=["full", "hybrid"])
    assert none["pairs"] == [] and none["machines"] == [] and none["n_frames"] == 0
    assert none["methods"]["full"]["temperature"] is None and none["methods"]["full"]["fallback_hit_rate"] == dict.fromkeys(KINDS)
    assert none["methods"]["hybrid"]["max_confidence"] == dict.fromkeys(KINDS) and len(none["insufficient"]) == 10
    assert calibration_values(none, "same_model")["full"]["source"] == {"fallback_hit_rate": "default", "temperature": "default",
                                                                        "null_frac": "default"}
    blank = calibration_file(none)
    assert validate_calibration(blank)["temperature"] is None and blank["show_threshold"] == dict.fromkeys(KINDS)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="cw-calibration"), "not a cw-transfer-calibration file"),
    (lambda d: d.update(version=2), "version 2 .* is not supported"),
    (lambda d: d.pop("counts"), "has no 'counts'"),
    (lambda d: d.pop("insufficient"), "has no 'insufficient'"),
    (lambda d: d.update(matcher=None), "matcher must name a matcher"),
    (lambda d: d.update(temperature=0.0), r"temperature = 0.0 is outside \(0.0, 100.0\]"),
    (lambda d: d.update(temperature="0.06"), "temperature must be a number or null"),
    (lambda d: d.update(null_frac=float("nan")), "null_frac must be a number or null"),
    (lambda d: d["fallback_hit_rate"].update(pooled=1.2), r"fallback_hit_rate.pooled = 1.2 is outside \[0.0, 1.0\]"),
    (lambda d: d["fallback_hit_rate"].update(same_brand=0.1), "fallback_hit_rate has the unknown pair kind 'same_brand'"),
    (lambda d: d.update(dense_max_confidence=[0.3]), "dense_max_confidence must be an object keyed by pair kind"),
    (lambda d: d["dense_max_confidence"].update(pooled=True), "dense_max_confidence.pooled must be a number or null"),
    (lambda d: d["show_threshold"].update(pooled=0.3), "show_threshold.pooled must be an object or null"),
    (lambda d: d["show_threshold"].update(pooled={"threshold": 0.3, "precision": 0.6}), "show_threshold.pooled has no 'coverage'"),
    (lambda d: d["show_threshold"].update(pooled={"threshold": 1.5, "precision": 0.6, "coverage": 0.1}),
     "show_threshold.pooled.threshold = 1.5 is outside"),
    (lambda d: d["show_threshold"].update(pooled={"threshold": 0.3, "precision": None, "coverage": 0.1}),
     "show_threshold.pooled has no 'precision'"),  # only an unreached entry may lack a precision
    (lambda d: d["show_threshold"].update(pooled={"threshold": 1.0, "coverage": 0.0, "unreached": True}),
     "show_threshold.pooled has no 'precision'"),
    (lambda d: d["counts"].pop("match"), "counts has no 'match'"),
    (lambda d: d["counts"]["fallback"].update(pooled=3.5), "counts.fallback.pooled must be a whole number"),
    (lambda d: d["counts"]["dense"].update(pooled=-1), "counts.dense.pooled must be a whole number"),
    (lambda d: d["insufficient"].append("fallback_hit_rate.same_brand"), "unknown quantity 'fallback_hit_rate.same_brand'"),
    (lambda d: d["insufficient"].append("dense_max_confidence_by_method.full.pooled"), "unknown quantity"),
    (lambda d: d.update(dense_max_confidence_by_method={"full": {}}), "dense_max_confidence_by_method must be an object keyed by dense"),
    (lambda d: d["dense_max_confidence_by_method"]["dense"].update(pooled=2.0), r"by_method.dense.pooled = 2.0 is outside"),
    (lambda d: d.update(insufficient="temperature"), "insufficient must be a list"),
    (lambda d: d.update(created_from="eval-pairs"), "created_from must be an object"),
])
def test_validate_calibration_says_what_is_wrong(lmo, change, message):
    bad = copy.deepcopy(lmo.calibration)
    change(bad)
    with pytest.raises(ValueError, match=message):
        validate_calibration(bad)


def test_validate_calibration_accepts_what_the_format_allows(lmo):
    with pytest.raises(ValueError, match="not an object"):
        validate_calibration([1, 2])
    ok = copy.deepcopy(lmo.calibration)
    ok.update(temperature=None, null_frac=None, fallback_hit_rate={}, dense_max_confidence={"pooled": None},
              show_threshold={"pooled": None, "different_model": {"threshold": 1.0, "precision": 0.2, "coverage": 0.0,
                                                                  "n_shown": 0, "unreached": True},
                              "same_model": {"threshold": 1.0, "precision": None, "coverage": 0.0, "n_shown": 0,
                                             "unreached": True}},
              insufficient=["temperature", "show_threshold.pooled", "dense_max_confidence_by_method.dense.same_model"],
              something_else=1)
    assert validate_calibration(ok) is ok, "values may be null, kinds may be missing, further keys are not looked at"
    del ok["dense_max_confidence_by_method"]
    ok["insufficient"] = ["temperature"]
    assert validate_calibration(ok) is ok, "a file without the second ceiling is a file all the same"


def test_the_server_reads_the_file_the_same_way(lmo):
    """The transfer service parses the file with its own reader; both sides have to mean the same by it."""
    try:
        from cwar.server.app import calibration_lookup, parse_calibration
    except (ImportError, AttributeError):
        pytest.skip("the server has no calibration reader to check against")
    cal = lmo.calibration
    parsed = parse_calibration(cal)
    assert (parsed["temperature"], parsed["null_frac"], parsed["matcher"]) == (cal["temperature"], cal["null_frac"], "full")
    assert parsed["insufficient"] == cal["insufficient"]
    for q in ("fallback_hit_rate", "dense_max_confidence", "show_threshold"):
        for kind in PAIR_KINDS:
            assert calibration_lookup(parsed[q], kind) == lookup(cal[q], kind)
    assert parsed["dense_max_confidence_by_method"] == cal["dense_max_confidence_by_method"] and parsed["dense_method"] == "hybrid"
    # a kind whose placements never reach the precision: the reader must not fall back to the pooled threshold
    never = show_threshold([dict(r, pair_kind="different_model", error_class="gross") for r in lmo.records
                            if r["method"] == "hybrid"][:60] + [r for r in lmo.records if r["method"] == "hybrid"
                                                                and r["pair_kind"] == "same_machine"], "hybrid", n_boot=0)
    unreached = calibration_file(lmo.summary["calibration_all_pairs"], never)
    assert "different_model" in unreached["show_unreached"] and "same_machine" not in unreached["show_unreached"]
    entry, source = calibration_lookup(parse_calibration(json.loads(json.dumps(unreached)))["show_threshold"], "different_model")
    assert source == "different_model" and entry["threshold"] == 1.0 and entry["unreached"] is True, "show nothing"


# ----------------------------------------------------------------------------- 4. the oracle-alignment residual
def test_the_oracle_residual_of_a_pure_turn_and_shift_is_known():
    rng = np.random.default_rng(3)
    src = rng.uniform(-0.2, 0.2, (7, 3))
    t = np.array([0.05, -0.02, 0.11])
    dst = src @ yaw_rotation(np.radians(25.0)).T + t
    res = alignment_residuals(src, dst, labels=range(7))
    assert res["n"] == 7 and res["labels"] == [str(i) for i in range(7)]
    up = res["upright"]
    assert up["in_sample"]["max"] < 1e-12 and up["leave_one_out"]["max"] < 1e-12 and up["reason"] is None
    assert up["yaw_deg"] == pytest.approx(25.0) and up["scale"] == pytest.approx(1.0) and np.allclose(up["shift"], t)
    # as they are, the two frames are apart by what each point was moved
    moved = np.linalg.norm(dst - src, axis=1)
    ident = res["identity"]
    assert [ident["in_sample"]["per"][str(i)] for i in range(7)] == pytest.approx(moved)
    assert ident["in_sample"]["median"] == pytest.approx(np.median(moved)) and ident["in_sample"]["max"] == pytest.approx(moved.max())
    assert ident["in_sample"]["mean"] == pytest.approx(moved.mean()) and ident["leave_one_out"] == ident["in_sample"]
    sim = res["similarity"]
    assert sim["in_sample"]["max"] < 1e-12 and sim["leave_one_out"]["max"] < 1e-9 and sim["scale"] == pytest.approx(1.0)
    assert sim["tilt_deg"] == pytest.approx(0.0, abs=1e-5) and sim["yaw_deg"] == pytest.approx(25.0)
    # a shift alone moves every point by its length
    shifted = alignment_residuals(src, src + t)
    assert list(shifted["identity"]["in_sample"]["per"].values()) == pytest.approx([np.linalg.norm(t)] * 7)
    assert shifted["upright"]["in_sample"]["max"] < 1e-12 and shifted["upright"]["yaw_deg"] == pytest.approx(0.0, abs=1e-9)
    # a change of size is what the upright model cannot take up and the similarity can
    grown = alignment_residuals(src, 1.2 * src @ yaw_rotation(0.3).T + t)
    assert grown["similarity"]["in_sample"]["max"] < 1e-12 and grown["similarity"]["scale"] == pytest.approx(1.2)
    assert grown["upright"]["in_sample"]["median"] > 0.01


def test_leave_one_out_is_never_smaller_than_in_sample():
    rng = np.random.default_rng(8)
    for trial in range(20):
        n = int(rng.integers(4, 9))
        src = rng.uniform(-0.2, 0.2, (n, 3))
        dst = src @ yaw_rotation(rng.uniform(-1, 1)).T + rng.uniform(-0.1, 0.1, 3) + rng.normal(0, 0.03, (n, 3))
        res = alignment_residuals(src, dst)
        for kind in ("upright", "similarity"):
            inside, held = res[kind]["in_sample"], res[kind]["leave_one_out"]
            assert held["n"] == inside["n"] == n
            assert all(held["per"][k] >= inside["per"][k] - 1e-12 for k in inside["per"]), (trial, kind)
            assert held["median"] >= inside["median"] - 1e-12 and held["mean"] > inside["mean"] and held["max"] >= inside["max"] - 1e-12
        # more freedom fits the points it was given at least as well
        assert res["similarity"]["in_sample"]["mean"] <= res["upright"]["in_sample"]["mean"] + 0.02
        assert np.sum(np.square(list(res["upright"]["in_sample"]["per"].values()))) <= \
            np.sum(np.square(list(res["identity"]["in_sample"]["per"].values()))) + 1e-12


def test_too_few_correspondences_give_null_with_the_reason():
    p = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.1], [0.1, 0.2, 0.0]])
    none = alignment_residuals(np.zeros((0, 3)), np.zeros((0, 3)))
    assert none["n"] == 0 and all(none[k]["in_sample"] is None and none[k]["leave_one_out"] is None for k in ("identity", "upright", "similarity"))
    assert none["identity"]["reason"] == "0 correspondences: the identity model needs 1"
    one = alignment_residuals(p[:1], p[:1] + 0.05)
    assert one["identity"]["in_sample"]["n"] == 1 and one["identity"]["in_sample"]["median"] == pytest.approx(0.05 * np.sqrt(3))
    assert one["upright"]["in_sample"] is None and one["upright"]["reason"] == "1 correspondence: the upright model needs 2"
    two = alignment_residuals(p[:2], p[:2] + 0.05)
    assert two["upright"]["in_sample"]["max"] < 1e-12 and two["upright"]["leave_one_out"] is None
    assert two["upright"]["reason"] == "leave-one-out needs 3 correspondences, there are 2"
    assert two["similarity"]["in_sample"] is None and two["similarity"]["reason"] == "2 correspondences: the similarity model needs 3"
    three = alignment_residuals(p[:3], p[:3] + 0.05)
    assert three["upright"]["leave_one_out"]["n"] == 3 and three["similarity"]["in_sample"]["n"] == 3
    assert three["similarity"]["leave_one_out"] is None and "needs 4 correspondences" in three["similarity"]["reason"]
    four = alignment_residuals(p, p + 0.05)
    assert four["similarity"]["leave_one_out"]["n"] == 4 and four["similarity"]["reason"] is None
    # points above one another fix no turn about the vertical
    pole = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.3, 0.0]])
    assert alignment_residuals(pole, pole)["upright"]["in_sample"] is None
    assert "undetermined" in alignment_residuals(pole, pole)["upright"]["reason"]
    # two frames that are not both canonical cannot be compared as they are
    raw = alignment_residuals(p, p + 0.05, canonical=False)
    assert raw["identity"]["in_sample"] is None and "not both canonical" in raw["identity"]["reason"]
    assert raw["upright"]["in_sample"]["max"] < 1e-12
    with pytest.raises(ValueError, match="must correspond"):
        alignment_residuals(p, p[:3])


def test_the_oracle_residual_of_every_pair(machines, lmo):
    for p in lmo.summary["pairs"]:
        assert set(p["oracle"]) == {"spots", "parts"}
        spots, parts = p["oracle"]["spots"], p["oracle"]["parts"]
        assert (spots["by"], parts["by"]) == ("step", "part") and spots["n"] == 10 and parts["n"] >= 10
        for o in (spots, parts):
            for kind in ("identity", "upright", "similarity"):
                inside, held = o[kind]["in_sample"], o[kind]["leave_one_out"]
                assert inside["n"] == held["n"] == o["n"] and set(inside["per"]) == set(o["labels"])
                assert all(held["per"][k] >= inside["per"][k] - 1e-9 for k in inside["per"]), "leave-one-out is the honest one"
                if p["reference"] == p["target"]:  # a machine against itself: nothing is left
                    assert inside["max"] < 1e-9 and held["max"] < 1e-9
                else:
                    assert held["median"] > 1e-3
    by = {(p["reference"], p["target"]): p["oracle"]["spots"] for p in lmo.summary["pairs"]}
    # a rigid alignment leaves the same in both directions
    assert by[("a", "c")]["upright"]["in_sample"]["median"] == pytest.approx(by[("c", "a")]["upright"]["in_sample"]["median"])
    assert by[("a", "c")]["identity"]["in_sample"]["per"] == pytest.approx(by[("c", "a")]["identity"]["in_sample"]["per"])
    # the numbers are those of the marked spots themselves, under their step counted from 1 (anchors_gt: from 0)
    a, c = load_json(machines.root / "a" / "object.json"), load_json(machines.root / "c" / "object.json")
    want = {str(x["step"] + 1): float(np.linalg.norm(np.subtract(x["position"], y["position"])))
            for x, y in zip(a["anchors_gt"], c["anchors_gt"])}
    assert by[("a", "c")]["identity"]["in_sample"]["per"] == pytest.approx(want)
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "## Oracle-alignment residual" in md and "| a | a | same_machine | spots | 10 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |" in md


def test_spots_correspond_by_step_number_and_parts_by_name(machines):
    found = {i.name: i for i in discover_instances(machines.root, ["a", "c"])}
    a, c = found["a"], found["c"]
    gt = c.meta["anchors_gt"]
    order = np.random.default_rng(5).permutation(len(gt))
    mixed = dict(c.meta, anchors_gt=[dict(gt[i], position=None) if gt[i]["step"] == 4 else gt[i] for i in order
                                     if gt[i]["step"] != 2])  # shuffled, step 2 left out, step 4 not marked
    steps, src, dst = spot_correspondences(a.meta, mixed)
    assert steps == [0, 1, 3, 5, 6, 7, 8, 9]
    assert np.allclose(src, [a.meta["anchors_gt"][s]["position"] for s in steps])
    assert np.allclose(dst, [gt[s]["position"] for s in steps])
    shuffled = pair_oracle(a, SimpleNamespace(meta=mixed, centroids=c.centroids, name="c"))
    whole = pair_oracle(a, c)
    assert shuffled["spots"]["labels"] == [str(s + 1) for s in steps] and whole["spots"]["n"] == 10
    assert all(shuffled["spots"]["identity"]["in_sample"]["per"][k] == pytest.approx(whole["spots"]["identity"]["in_sample"]["per"][k])
               for k in shuffled["spots"]["labels"])
    # parts: the centroids of the physical parts both machines have, by name
    assert whole["parts"]["labels"] == sorted(set(a.centroids) & set(c.centroids)) and set(c.centroids) - set(a.centroids)
    # without labels on one side there are no part centroids, and the reason says whose are missing
    bare = pair_oracle(SimpleNamespace(meta=a.meta, centroids=None, name="a"), c)
    assert bare["parts"] == {"by": "part", "n": 0, "labels": [], "reason": "a has no ground-truth part labels"}
    assert bare["spots"]["n"] == 10
    assert pair_oracle(a, c, canonical=False)["spots"]["identity"]["in_sample"] is None


# ----------------------------------------------------------------------------- 5. the show threshold
def check_table(table: dict, target: float) -> None:
    """What a threshold table promises, whatever went into it."""
    rows = table["rows"]
    assert [r["threshold"] for r in rows] == pytest.approx([0.05 * i for i in range(20)])
    coverage = [r["coverage"] for r in rows]
    assert coverage[0] == 1.0 and all(b <= a for a, b in zip(coverage, coverage[1:])), "coverage only falls"
    assert all(r["n_shown"] == round(r["coverage"] * table["n"]) for r in rows)
    assert all((r["precision"] is None) == (r["n_shown"] == 0) for r in rows)
    reach = [r for r in rows if r["precision"] is not None and r["precision"] >= target]
    if not reach:
        assert table["chosen"] is None
        return
    chosen = table["chosen"]
    assert chosen["threshold"] == reach[0]["threshold"] == min(r["threshold"] for r in reach), "the smallest that reaches it"
    assert chosen["precision"] >= target and chosen["precision"] == reach[0]["precision"]
    assert chosen["coverage"] == reach[0]["coverage"] == max(r["coverage"] for r in reach), "so it shows the most"
    assert all(r["precision"] < target for r in rows if r["threshold"] < chosen["threshold"])


def test_the_show_threshold_is_the_smallest_that_reaches_the_precision():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0, 1, 400)
    correct = rng.uniform(0, 1, 400) < conf  # a calibrated confidence: precision rises with the threshold
    frames = rng.integers(0, 40, 400)
    table = threshold_table(conf, correct, frames, target_precision=0.7, n_boot=200)
    check_table(table, 0.7)
    assert table["n"] == 400 and table["n_correct"] == int(correct.sum()) and 0.2 <= table["chosen"]["threshold"] <= 0.6
    for r in table["rows"]:
        shown = conf >= r["threshold"]
        assert r["n_shown"] == int(shown.sum()) and r["precision"] == pytest.approx(correct[shown].mean())
        assert r["coverage_ci"][0] <= r["coverage"] <= r["coverage_ci"][1]
        assert r["precision_ci"][0] <= r["precision"] <= r["precision_ci"][1]
    assert table == threshold_table(conf, correct, frames, target_precision=0.7, n_boot=200), "the same for the same seed"
    # everything is shown at the lowest target, and nothing reaches a precision the data never has
    assert threshold_table(conf, correct, frames, 0.0, n_boot=0)["chosen"]["threshold"] == 0.0
    assert threshold_table(conf, correct, frames, 1.01, n_boot=0)["chosen"] is None
    never = threshold_table(conf, np.zeros(400, bool), frames, 0.5, n_boot=0)
    assert never["chosen"] is None and never["n_correct"] == 0
    check_table(never, 0.5)
    # precision need not rise with the threshold: the smallest threshold that reaches the target is taken all the same
    bumpy = threshold_table([0.02] * 6 + [0.12] * 4 + [0.6] * 2, [True] * 6 + [False] * 4 + [True] * 2, None, 0.6, n_boot=0)
    check_table(bumpy, 0.6)
    assert {k: v for k, v in bumpy["chosen"].items() if k != "precision_ci"} == {
        "threshold": 0.0, "precision": pytest.approx(8 / 12), "coverage": 1.0, "n_shown": 12}
    late = threshold_table([0.02] * 6 + [0.12] * 4 + [0.6] * 2, [False] * 6 + [False] * 4 + [True] * 2, None, 0.6, n_boot=0)
    assert late["chosen"]["threshold"] == pytest.approx(0.15) and late["chosen"]["n_shown"] == 2
    # confidences that end below the last threshold show nothing there: no precision, and no interval
    low = threshold_table([0.1, 0.2, 0.3], [True, False, False], ["f", "g", "h"], 0.99, n_boot=50)
    assert low["rows"][-1]["n_shown"] == 0 and low["rows"][-1]["precision"] is None and low["chosen"] is None
    assert all(np.isnan(low["rows"][-1]["precision_ci"]))
    # one placement that is right reaches any precision: the threshold that shows it alone is chosen, and says so
    lone = threshold_table([0.1, 0.2, 0.3], [True, False, True], ["f", "g", "h"], 0.99, n_boot=50)
    assert {k: v for k, v in lone["chosen"].items() if k != "precision_ci"} == {
        "threshold": 0.25, "precision": 1.0, "coverage": pytest.approx(1 / 3), "n_shown": 1}
    assert all(np.isnan(lone["chosen"]["precision_ci"])), "one frame gives no interval, and the entry shows that"
    # ... unless a threshold has to show a minimum of placements to be chosen at all
    assert threshold_table([0.1, 0.2, 0.3], [True, False, True], ["f", "g", "h"], 0.99, n_boot=0, min_shown=2)["chosen"] is None
    few = threshold_table([0.02] * 6 + [0.12] * 4 + [0.6] * 2, [False] * 6 + [True] * 3 + [False] + [True] * 2, None, 0.7,
                          n_boot=0, min_shown=3)
    assert few["chosen"]["threshold"] == pytest.approx(0.05) and few["chosen"]["n_shown"] == 6, "0.15 shows two: too few"
    assert few["best_precision"] == pytest.approx(5 / 6) and late["best_precision"] == 1.0 and never["best_precision"] == 0.0
    empty = threshold_table([], [], None, 0.5, n_boot=0)
    assert empty["n"] == 0 and empty["chosen"] is None and empty["best_precision"] is None


def test_the_precision_of_a_threshold_counts_every_pin_that_is_shown():
    """A viewer sees the pin of a spot that is not visible like any other, so it counts in the precision; the
    coverage is the share of the visible spots that get their pin."""
    conf = [0.9, 0.8, 0.7, 0.6, 0.2, 0.2]
    correct = [True, True, False, False, True, False]
    visible = [True, True, True, False, True, False]
    t = threshold_table(conf, correct, None, 0.6, n_boot=0, visible=visible)
    assert (t["n"], t["n_visible"], t["n_correct"]) == (6, 4, 3)
    first, half = t["rows"][0], t["rows"][10]
    assert (first["n_shown"], first["n_shown_visible"], first["coverage"], first["precision"]) == (6, 4, 1.0, 0.5)
    assert (half["n_shown"], half["n_shown_visible"], half["coverage"], half["precision"]) == (4, 3, 0.75, 0.5)
    assert t["chosen"]["threshold"] == pytest.approx(0.65) and t["chosen"]["precision"] == pytest.approx(2 / 3)
    seen_only = threshold_table([c for c, v in zip(conf, visible) if v], [c for c, v in zip(correct, visible) if v], None, 0.6, n_boot=0)
    assert seen_only["chosen"]["threshold"] == 0.0, "over the visible spots alone the same pins look good enough at once"

    def rec(conf, cls, visible=True, placed=True, hidden=False, kind="different_model", frame="f0", method="hybrid"):
        return {"method": method, "confidence": conf, "error_class": cls, "gt_visible": visible, "placed": placed,
                "gt_hidden": hidden, "pair_kind": kind, "reference": "a", "target": "b", "frame": frame}

    recs = ([rec(0.8, "correct", frame=f"f{i}") for i in range(4)]
            + [rec(0.8, "gross", visible=False, frame=f"f{i}") for i in range(3)]       # pins for spots out of sight
            + [rec(0.8, "correct", visible=False, hidden=True)]                        # right place, but the part was removed
            + [rec(0.0, "missing", placed=False, frame=f"f{i}") for i in range(5)]     # nothing was shown: no part of it
            + [rec(0.9, "correct", method="full")])
    table = show_threshold(recs, "hybrid", n_boot=0)["tables"]["different_model"]
    assert (table["n"], table["n_visible"], table["n_correct"]) == (8, 4, 4), "the eight pins; the removed part is no hit"
    assert table["rows"][0]["precision"] == 0.5 and table["rows"][0]["coverage"] == 1.0
    assert show_threshold(recs, "hybrid", target_precision=0.6, n_boot=0)["tables"]["different_model"]["chosen"] is None
    assert show_threshold(recs, "hybrid", n_boot=0)["tables"]["same_model"] is None
    assert show_threshold(recs, None, n_boot=0)["tables"] == dict.fromkeys(KINDS)


def test_a_show_threshold_rests_on_what_it_shows():
    """Three hundred wrong placements and one lucky one: the threshold that shows the lucky one alone is not
    chosen when a minimum is asked for, and without a minimum it is flagged, whatever the kind holds in all."""
    def rec(conf, cls, i):
        return {"method": "hybrid", "confidence": conf, "error_class": cls, "gt_visible": True, "placed": True,
                "gt_hidden": False, "pair_kind": "different_model", "reference": "a", "target": "b", "frame": f"f{i % 30}"}

    recs = [rec(0.30, "gross", i) for i in range(300)] + [rec(0.97, "correct", 300)]
    lucky = show_threshold(recs, "hybrid", min_n=100, n_boot=20)["tables"]["different_model"]
    assert lucky["chosen"]["n_shown"] == 1 and lucky["n"] == 301 and lucky["insufficient"] is True
    full = fit_pairs({}, {}, methods=["full", "hybrid"])
    cal = calibration_file(full, show_threshold(recs, "hybrid", min_n=100, n_boot=20))
    entry = cal["show_threshold"]["different_model"]
    assert entry["n_shown"] == 1 and entry["n"] == 301 and cal["counts"]["show"]["different_model"] == 1
    assert "show_threshold.different_model" in cal["insufficient"], "one shown placement is what the precision rests on"
    assert all(np.isnan(entry["precision_ci"])), "and the entry carries the interval that says so"
    guarded = show_threshold(recs, "hybrid", min_n=100, n_boot=0, min_shown=MIN_SHOWN)
    assert guarded["min_shown"] == MIN_SHOWN == 10 and guarded["tables"]["different_model"]["chosen"] is None
    assert guarded["tables"]["different_model"]["insufficient"] is False, "301 placements say that nothing reaches it"
    cal = calibration_file(full, guarded)
    assert cal["show_threshold"]["different_model"] == {"threshold": 1.0, "precision": pytest.approx(1 / 301), "coverage": 0.0,
                                                        "n_shown": 0, "n": 301, "unreached": True}
    assert cal["show_unreached"] == ["pooled", "different_model"] and cal["show_threshold"]["same_model"] is None
    assert cal["counts"]["show"] == {"pooled": 301, "same_machine": 0, "same_model": 0, "different_model": 301}
    assert "show_threshold.different_model" not in cal["insufficient"] and "show_threshold.same_model" in cal["insufficient"]
    assert validate_calibration(json.loads(json.dumps(cal)))
    # with enough shown placements behind it a threshold is sufficient, and the held-out numbers stand beside it
    good = [rec(0.30, "gross", i) for i in range(300)] + [rec(0.80, "correct", i) for i in range(150)]
    held = [rec(0.30, "gross", i) for i in range(300)] + [rec(0.80, "correct", i) for i in range(100)] + \
           [rec(0.80, "gross", i) for i in range(50)]
    cal = calibration_file(full, show_threshold(good, "hybrid", n_boot=0, min_shown=10),
                           held_out=show_threshold(held, "hybrid", n_boot=0, min_shown=10), held_out_protocol="within-target")
    entry = cal["show_threshold"]["different_model"]
    assert (entry["threshold"], entry["precision"], entry["n_shown"]) == (pytest.approx(0.35), 1.0, 150)
    assert entry["held_out"]["precision"] == pytest.approx(100 / 150) and entry["held_out"]["n_shown"] == 150
    assert entry["held_out"]["coverage"] == pytest.approx(150 / 450) and entry["held_out"]["n"] == 450
    assert "show_threshold.different_model" not in cal["insufficient"]
    assert (cal["held_out_protocol"], cal["held_out_optimistic"]) == ("within-target", True)
    assert calibration_file(full)["held_out_protocol"] is None and calibration_file(full)["held_out_optimistic"] is None


def test_the_show_threshold_of_the_run_is_in_the_summary_and_the_file(machines, lmo):
    show, held, cal = lmo.summary["show_threshold"], lmo.summary["show_threshold_held_out"], lmo.calibration
    assert (show["method"], show["target_precision"], show["min_n"], show["min_shown"]) == ("hybrid", 0.5, 100, MIN_SHOWN)
    assert set(show["tables"]) == set(held["tables"]) == set(KINDS)
    # the held-out tables are those of the protocol's records: every pin of the method, seen or not
    for kind in KINDS:
        table = held["tables"][kind]
        sel = [r for r in lmo.records if r["method"] == "hybrid" and r["placed"] and kind in ("pooled", r["pair_kind"])]
        seen = [r for r in sel if r["gt_visible"]]
        assert len(sel) > len(seen) > 0, "hybrid also pins steps whose spot is out of sight"
        assert (table["n"], table["n_visible"]) == (len(sel), len(seen))
        assert table["n_correct"] == sum(r["error_class"] == "correct" for r in sel)
        for row in table["rows"]:
            shown = [r for r in sel if r["confidence"] >= row["threshold"]]
            assert row["n_shown"] == len(shown) and row["n_shown_visible"] == sum(r["gt_visible"] for r in shown)
            assert row["coverage"] == pytest.approx(row["n_shown_visible"] / len(seen))
            if shown:
                assert row["precision"] == pytest.approx(np.mean([r["error_class"] == "correct" for r in shown]))
        coverage = [r["coverage"] for r in table["rows"]]
        assert coverage[0] == 1.0 and all(b <= a for a, b in zip(coverage, coverage[1:])), "coverage only falls"
    assert held["tables"]["pooled"]["n"] == sum(held["tables"][k]["n"] for k in PAIR_KINDS)
    # the file's threshold is chosen on confidences made with the file's own values: every pair once more under
    # the fit on all pairs, which is what a server that reads the file produces
    everything = lmo.summary["calibration_all_pairs"]
    own = []
    for reference in NAMES:
        ce = CategoryEval(None, "cabinet", EvalConfig(methods=("hybrid",), masks="gt", features="handcrafted", device="cpu",
                                                      n_boot=0),
                          machines.ext, ref_dir=machines.root / reference, target_dirs=[])
        for target in NAMES:
            kind = kind_of_pair(reference, target)
            ce.apply_calibration(calibration_values(everything, kind))
            own += [dict(r, pair_kind=kind) for r in ce.run(targets=[machines.root / target], label="test")]
    again = show_threshold(own, "hybrid", 0.5, 100, n_boot=0, min_shown=MIN_SHOWN)
    # those records are written, so that the threshold can be checked from the output files alone
    written = [json.loads(line) for line in (lmo.out / "records_show.jsonl").read_text(encoding="utf-8").splitlines()]
    assert written and {(r["method"], r["fold"]) for r in written} == {("hybrid", "all-pairs")}
    assert not any(r["fold"] == "all-pairs" for r in lmo.records), "never part of the protocol's records"
    key = lambda r: (r["reference"], r["target"], r["frame"], r["step"])  # noqa: E731
    assert sorted(map(key, written)) == sorted(map(key, own))
    assert [(key(r), r["confidence"], r["error_class"]) for r in sorted(written, key=key)] == \
        [(key(r), pytest.approx(r["confidence"]), r["error_class"]) for r in sorted(own, key=key)]
    from_file = show_threshold(written, "hybrid", 0.5, 100, n_boot=0, min_shown=MIN_SHOWN)
    for kind in KINDS:
        got, want_chosen = ((t[kind] or {}).get("chosen") or {} for t in (from_file["tables"], show["tables"]))
        assert {k: got.get(k) for k in ("threshold", "precision", "coverage", "n_shown")} == \
            {k: want_chosen.get(k) for k in ("threshold", "precision", "coverage", "n_shown")}
    differs = False
    for kind in KINDS:
        table, want = show["tables"][kind], again["tables"][kind]
        assert [(r["n_shown"], r["precision"], r["coverage"]) for r in table["rows"]] == \
            [(r["n_shown"], r["precision"], r["coverage"]) for r in want["rows"]]
        differs |= [r["n_shown"] for r in table["rows"]] != [r["n_shown"] for r in held["tables"][kind]["rows"]]
        chosen, entry = table["chosen"], cal["show_threshold"][kind]
        assert (chosen and chosen["threshold"]) == (want["chosen"] and want["chosen"]["threshold"])
        assert (kind in cal["show_unreached"]) == (chosen is None) == bool(entry.get("unreached"))
        if chosen is None:
            assert (entry["threshold"], entry["coverage"], entry["n_shown"], entry["n"]) == (1.0, 0.0, 0, table["n"])
            if table["best_precision"] is None:  # no threshold shows MIN_SHOWN: no precision to quote
                assert entry["precision"] is None
            else:
                assert entry["precision"] == pytest.approx(table["best_precision"]) and entry["precision"] < 0.5
            assert "held_out" not in entry
            continue
        assert chosen["precision"] >= 0.5 and chosen["n_shown"] >= MIN_SHOWN
        assert all(r["precision"] < 0.5 or r["n_shown"] < MIN_SHOWN for r in table["rows"] if r["threshold"] < chosen["threshold"])
        assert {k: entry[k] for k in ("threshold", "precision", "coverage", "n_shown")} == \
            {k: chosen[k] for k in ("threshold", "precision", "coverage", "n_shown")} and entry["n"] == table["n"]
        # beside it, what the records made without the target machine give at that threshold
        row = next(r for r in held["tables"][kind]["rows"] if r["threshold"] == chosen["threshold"])
        assert entry["held_out"] == {"precision": row["precision"], "precision_ci": row["precision_ci"], "coverage": row["coverage"],
                                     "n_shown": row["n_shown"], "n": held["tables"][kind]["n"]}
        assert table["insufficient"] == (chosen["n_shown"] < 100)
    rates = {f["methods"]["hybrid"]["max_confidence"]["pooled"] for f in lmo.summary["folds"].values()}
    assert differs or rates == {everything["methods"]["hybrid"]["max_confidence"]["pooled"]}, \
        "folds with other ceilings put confidences elsewhere than the file's values do"
    # the method can be chosen; one that was not run has nothing to show
    full = show_threshold(lmo.records, "full", n_boot=0)
    assert full["method"] == "full" and full["tables"]["pooled"]["n"] <= held["tables"]["pooled"]["n"]
    assert show_threshold(lmo.records, "manual", n_boot=0)["tables"] == dict.fromkeys(KINDS)
    one = show_threshold([r for r in lmo.records if r["pair_kind"] == "same_machine"], "hybrid", n_boot=0)["tables"]
    assert one["same_model"] is None and one["different_model"] is None and one["pooled"]["n"] == one["same_machine"]["n"]
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert "### Show threshold of hybrid" in md and "| threshold | pooled (coverage / precision) |" in md
    assert "| show threshold (hybrid, precision >= 0.5; n = shown) |" in md and md.isascii(), "the report is printed on any console"
    assert "| pair kind | threshold | precision in sample | precision held out | coverage held out |" in md or cal["show_unreached"] == list(KINDS)
    assert "### Pins for spots that are not visible" in md and "its records are records_show.jsonl" in md
    # a kind that no threshold reaches shows nothing: its cell says so and gives the placements it was sought over,
    # not a count of shown placements
    never = show_threshold([dict(r, pair_kind="different_model", error_class="gross") for r in lmo.records
                            if r["method"] == "hybrid"][:60], "hybrid", n_boot=0, min_shown=MIN_SHOWN)
    unreached = calibration_file(lmo.summary["calibration_all_pairs"], never)
    entry = unreached["show_threshold"]["different_model"]
    assert entry["unreached"] and entry["n_shown"] == 0 and 0 < entry["n"] <= 60
    row = next(line for line in pairs_markdown(dict(lmo.summary, calibration=unreached)).splitlines()
               if line.startswith("| show threshold (hybrid"))
    cell = row.split("|")[-2].strip()  # the different_model column
    assert cell.startswith(f"none reaches it (best precision {entry['precision']:.2f} over {entry['n']} placements)"), row
    assert f"(n {entry['n']})" not in cell
    # fewer placements than min_shown, every one correct: no threshold shows enough of them, so there is no best
    # precision to quote -- null in the file and said in the cell, never a precision of 0
    few = show_threshold([dict(r, pair_kind="different_model", error_class="correct", gt_visible=True, confidence=0.9)
                          for r in lmo.records if r["method"] == "hybrid" and r["placed"]][:5],
                         "hybrid", n_boot=0, min_shown=MIN_SHOWN)
    assert few["tables"]["different_model"]["n"] == 5 and few["tables"]["different_model"]["best_precision"] is None
    short = calibration_file(lmo.summary["calibration_all_pairs"], few)
    entry = short["show_threshold"]["different_model"]
    assert entry["unreached"] and entry["precision"] is None and (entry["n_shown"], entry["n"]) == (0, 5)
    assert validate_calibration(json.loads(json.dumps(short)))
    row = next(line for line in pairs_markdown(dict(lmo.summary, calibration=short)).splitlines()
               if line.startswith("| show threshold (hybrid"))
    cell = row.split("|")[-2].strip()
    assert cell.startswith(f"none reaches it (no threshold shows {MIN_SHOWN} of its 5 placements)"), row
    assert "precision" not in cell
    nv = lmo.summary["kinds"]["pooled"]["not_visible"]["hybrid"]
    hidden = [r for r in lmo.records if r["method"] == "hybrid" and not r["gt_visible"]]
    assert nv == {"n": len(hidden), "placed": pytest.approx(np.mean([r["placed"] for r in hidden]))}


# ----------------------------------------------------------------------------- 6. the other two protocols
def test_within_target_fits_on_one_half_of_a_pair_and_says_it_is_optimistic(machines, tmp_path):
    run = evaluated(machines, tmp_path / "out", ["a", "b"], methods=("full", "hybrid"), calibration="within-target")
    s = run.summary
    assert s["config"]["calibration"] == "within-target"
    assert s["protocol"]["calibration"] == "within-target" and s["protocol"]["optimistic"] is True
    assert "optimistic for a new machine" in s["protocol"]["note"]
    assert any(w.startswith("calibration within-target:") and "optimistic for a new machine" in w for w in s["warnings"])
    assert any("held-out numbers beside the show threshold are from records made with calibration within-target" in w
               for w in s["warnings"])
    md = (run.out / "summary.md").read_text(encoding="utf-8")
    assert "Calibration: within-target (" in md and "optimistic for a new machine" in md and "## Leave-machine-out folds" not in md
    pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
    assert set(s["folds"]) == {f"within:{r}>{t}:{half}" for r, t in pairs for half in ("even", "odd")}
    for fold in s["folds"].values():
        r, t = fold["pairs"][0]
        assert fold["pairs"] == [[r, t]] and fold["machines"] == sorted({r, t})
        even = fold["id"].endswith(":even")
        assert fold["fit_frames"] == (["live_000", "live_002"] if even else ["live_001"])
        assert fold["test_frames"] == (["live_001"] if even else ["live_000", "live_002"])
        assert fold["n_frames"] == len(fold["fit_frames"])
    for r in run.records:
        fold = fold_of(run, r)
        assert fold["pairs"] == [[r["reference"], r["target"]]] and r["calibrated_on"] == fold["machines"]
        assert r["frame"] in fold["test_frames"] and r["frame"] not in fold["fit_frames"], "tested on the other half"
    for p in s["pairs"]:
        recs = [r for r in run.records if (r["reference"], r["target"]) == (p["reference"], p["target"])]
        assert [c["fold"].rsplit(":", 1)[1] for c in p["calibration"]] == ["even", "odd"]
        assert {r["frame"] for r in recs} == {"live_000", "live_001", "live_002"}, "every frame is tested once"
        assert [r["frame"] for r in recs] == sorted(r["frame"] for r in recs)
        assert len({(r["frame"], r["method"], r["anchor"]) for r in recs}) == len(recs) == p["n_records"]
    # one fold, fitted again from the samples of its frames alone
    key = ("a", "b")
    fold = s["folds"]["within:a>b:even"]
    again = fit_calibration([x for x in run.pe.samples[key] if x.frame in ("live_000", "live_002")])
    assert len(run.pe.samples[key]) == 3 and fold["methods"]["full"]["temperature"] == again["full"]["temperature"]
    assert fold["methods"]["full"]["null_frac"] == again["full"]["null_frac"]
    assert fold["methods"]["full"]["counts"]["fallback"]["same_model"] == again["full"]["n_fallback"]
    assert fold["methods"]["full"]["counts"]["fallback"]["same_machine"] == 0
    assert "full.temperature" in fold["insufficient"], "half a pair is far from a hundred placements"
    # the file is fitted on all pairs whatever the protocol, and names how its show threshold was measured
    cal = run.calibration
    assert validate_calibration(cal) and cal["created_from"]["held_out_records"] == "within-target"
    assert (cal["held_out_protocol"], cal["held_out_optimistic"]) == ("within-target", True), "a reader of the file sees it"
    assert cal["temperature"] == fit_calibration([x for v in run.pe.samples.values() for x in v])["full"]["temperature"]
    # a pair with a single frame has nothing to fit the tested half on: no record, and a warning that says so
    lone = evaluated(machines, tmp_path / "lone", ["a"], methods=("full",), calibration="within-target", max_frames=1)
    assert lone.records == [] and lone.summary["pairs"][0]["n_records"] == 0 and lone.summary["pairs"][0]["calibration"] == []
    assert any("a -> a: no record (the pair has a single frame" in w for w in lone.summary["warnings"])
    assert validate_calibration(lone.calibration)


def test_without_calibration_the_code_defaults_are_used_and_named(machines, tmp_path):
    run = evaluated(machines, tmp_path / "out", ["a", "b"], methods=("full", "hybrid", "dense"), calibration="none", max_frames=2)
    s = run.summary
    assert s["protocol"] == {"calibration": "none", "optimistic": False, "note": s["protocol"]["note"]}
    assert "code defaults" in s["protocol"]["note"] and any(w.startswith("calibration none:") for w in s["warnings"])
    assert set(s["folds"]) == {"none"} and s["folds"]["none"]["pairs"] == [] and s["folds"]["none"]["methods"] == {}
    assert run.records and all(r["fold"] == "none" and r["calibrated_on"] == [] for r in run.records)
    assert all(p["calibration"] == [{"fold": "none", "calibrated_on": [], "values": {}, "insufficient": []}] for p in s["pairs"])
    assert all(p["frames"] == 2 for p in s["pairs"]) and {r["frame"] for r in run.records} == {"live_000", "live_001"}
    fallbacks = [r for r in run.records if r["method"] == "full" and r["source"] == "geometry"]
    assert fallbacks and all(r["confidence"] == MatchConfig().fallback_hit_rate for r in fallbacks)
    top = DenseConfig().max_confidence
    dense = [r for r in run.records if r["method"] == "dense" and r["source"] == "dense"]
    assert dense and all(r["confidence"] == pytest.approx(min(r["raw_confidence"], top)) for r in dense)
    # in hybrid a prior may place a pixel that looks worse than another one: lower still, never above the ceiling
    mixed = [r for r in run.records if r["method"] == "hybrid" and r["source"] == "dense"]
    assert mixed and all(r["confidence"] <= min(r["raw_confidence"], top) + 1e-9 for r in mixed)
    # the same records as the one-reference evaluation gives without calibration
    ce = CategoryEval(None, "cabinet", EvalConfig(methods=("full", "hybrid", "dense"), masks="gt", features="handcrafted",
                                                  device="cpu", max_frames=2, calibrate=False),
                      machines.ext, ref_dir=machines.root / "a", target_dirs=[machines.root / "b"])
    plain = {(r["frame"], r["method"], r["anchor"]): r for r in ce.run()}
    got = [r for r in run.records if (r["reference"], r["target"]) == ("a", "b")]
    assert len(got) == len(plain) > 0
    for r in got:
        want = plain[(r["frame"], r["method"], r["anchor"])]
        assert (r["confidence"], r["source"], r["error_class"], r["uv"]) == (want["confidence"], want["source"],
                                                                             want["error_class"], want["uv"])
    # the file is still fitted, on all pairs: it is for a server, not for these records
    assert validate_calibration(run.calibration) and run.calibration["temperature"] is not None
    assert run.calibration["created_from"]["held_out_records"] == "none" and CALIBRATION_MODES[2] == "none"
    assert (run.calibration["held_out_protocol"], run.calibration["held_out_optimistic"]) == ("none", True)
    assert "Calibration: none (" in (run.out / "summary.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- 7. outputs and the command line
def test_the_four_files_hold_what_the_evaluation_returned(lmo):
    # beside the files, the folder of error profiles (test_pair_profiles.py)
    assert sorted(p.name for p in lmo.out.iterdir()) == sorted(FILES + ("profiles",))
    assert lmo.summary == lmo.result["summary"] and lmo.calibration == lmo.result["calibration"]
    assert len(lmo.records) == len(lmo.result["records"]) == sum(p["n_records"] for p in lmo.summary["pairs"])
    assert set(lmo.summary) == {"config", "protocol", "instances", "ignored", "pairs", "skipped", "kinds", "folds",
                                "show_threshold", "show_threshold_held_out", "calibration", "calibration_all_pairs",
                                "external", "profiles", "warnings"}
    # no placements file was given (test_eval_external.py): nothing of one in the report
    assert lmo.summary["external"] == [] and lmo.summary["config"]["placements"] == []
    assert "## Placements from files" not in (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert all(p["external"] == {} for p in lmo.summary["pairs"]) and all(k["external"] == {} for k in lmo.summary["kinds"].values())
    cfg = lmo.summary["config"]
    assert cfg["methods"] == list(METHODS) and (cfg["masks"], cfg["features"], cfg["split"], cfg["lifted"]) == ("gt", "handcrafted", "live", "lifted")
    assert (cfg["calibration"], cfg["min_n"], cfg["target_precision"], cfg["show_method"], cfg["n_boot"]) == ("leave-machine-out", 100, 0.5, "hybrid", 200)
    for r in lmo.records:
        assert {"reference", "target", "pair_kind", "fold", "calibrated_on", "category", "frame", "method", "within_3cm"} <= set(r)
    md = (lmo.out / "summary.md").read_text(encoding="utf-8")
    assert md == pairs_markdown(lmo.summary)
    lines = md.splitlines()
    at = lines.index("## By kind of pair")
    assert lines[at + 2] == ("| pair kind | method | pairs | frames | n | correct | part hit | within 2 cm | within 3 cm | within 5 cm "
                             "| AUROC (placed) | ECE correct (placed) | fallback share |")
    rows = lines[at + 4: lines.index("", at + 4)]
    assert len(rows) == 4 * len(METHODS) and rows[0].startswith("| same_machine | full | 3 | 9 |")
    assert rows[-1].startswith("| all pairs | canonical | 9 | 27 |") and all("[" in ln for ln in rows)
    at = lines.index("## By pair")
    assert lines[at + 4] == "| reference | target | kind | frames | n | " + " | ".join(METHODS) + " |"
    assert len([ln for ln in lines[at + 6: lines.index("## Oracle-alignment residual") - 1]]) == 9
    assert "3 machines, 9 pairs, 27 pair frames" not in md and "4 machines, 9 pairs, 27 pair frames" in md, "odd is a target too"
    assert "| odd | - | cabinet-hinges | yes | 3 | no: no part map in lifted/ (cwar lift) | yes |" in md


def test_the_command_runs_on_a_root_and_writes_the_four_files(machines, tmp_path, capsys):
    a = build_parser().parse_args(["eval-pairs", "--root", "x"])
    assert (a.calibration, a.min_n, a.target_precision, a.boot, a.split, a.lifted) == ("leave-machine-out", 100, 0.5, 2000, "live", "lifted")
    assert (a.instances, a.methods, a.masks, a.features, a.frames, a.no_depth, a.spot_cache, a.show_method) == \
        (None, None, "sam", None, None, False, None, None)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval-pairs"])  # there is no default root to guess
    with pytest.raises(SystemExit):
        build_parser().parse_args(["eval-pairs", "--root", "x", "--calibration", "leave-frame-out"])
    out, cache = tmp_path / "out", tmp_path / "spots"
    before = {p.name for p in (machines.root / "a").iterdir()}
    main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--instances", "a, b", "--out", str(out),
          "--methods", "full,hybrid", "--masks", "gt", "--features", "handcrafted", "--frames", "2", "--boot", "50",
          "--min-n", "5", "--target-precision", "0.4", "--show-method", "full", "--spot-cache", str(cache)])
    printed = capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES + ("profiles",))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.strip() in printed.replace("\r\n", "\n") and md.startswith("# Pair evaluation (every ordered pair of machines)")
    summary, cal = strict_json(out / "summary.json"), strict_json(out / "calibration.json")
    cfg = summary["config"]
    assert cfg["methods"] == ["full", "hybrid"] and (cfg["max_frames"], cfg["n_boot"], cfg["min_n"]) == (2, 50, 5)
    assert (cfg["target_precision"], cfg["show_method"], cfg["calibration"]) == (0.4, "full", "leave-machine-out")
    assert [(p["reference"], p["target"]) for p in summary["pairs"]] == [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
    assert validate_calibration(cal) and (cal["min_n"], cal["show_method"], cal["target_precision"]) == (5, "full", 0.4)
    records = read_records(out)
    assert {r["method"] for r in records} == {"full", "hybrid"} and {r["frame"] for r in records} == {"live_000", "live_001"}
    assert len(list(cache.rglob("*.npz"))) == 2 and {p.name for p in (machines.root / "a").iterdir()} == before
    # the same through the function, with the folders given as paths
    again = evaluate_pairs(None, tmp_path / "again", config(methods=("full", "hybrid"), max_frames=2, n_boot=50, min_n=5,
                                                             target_precision=0.4, show_method="full", spot_cache=str(cache)),
                           instances=[machines.root / "a", machines.root / "b"], extractor=machines.ext)
    assert again["kinds"] == summary["kinds"] and again["folds"] == summary["folds"]


@pytest.mark.parametrize("args, message", [
    (["--root", "{missing}"], "is not a folder"),
    (["--root", "{root}", "--methods", "full,manual", "--show-method", "manual"], "show method must be a matcher or a dense method"),
    (["--root", "{root}", "--show-method", "hybird"], "show method must be"),
    (["--root", "{root}", "--target-precision", "50"], "target precision is a share"),
    (["--root", "{root}", "--methods", "full,hybird"], "unknown methods"),
    (["--root", "{root}", "--min-n", "0"], "min_n must be at least 1"),
    (["--root", "{root}", "--frames", "0"], "frames per target must be at least 1"),
    (["--root", "{root}", "--instances", "a, nothing"], "nothing is not an instance folder"),
    (["--root", "{root}/a"], "no pair to evaluate"),
])
def test_a_wrong_use_of_the_command_is_one_line_and_not_a_traceback(machines, tmp_path, args, message):
    args = [a.format(root=machines.root.as_posix(), missing=(tmp_path / "nowhere").as_posix()) for a in args]
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--out", str(tmp_path / "out"), "--masks", "gt", "--features", "handcrafted", *args])
    assert str(stop.value).startswith("eval-pairs: ") and re.search(message, str(stop.value)), stop.value
    assert not (tmp_path / "out").exists(), "nothing is written for a run that cannot be made"


def test_an_out_that_is_a_file_is_refused_before_the_run(machines, tmp_path):
    """The results are written at the end: an --out that names a file used to fail after the whole evaluation."""
    taken = tmp_path / "taken"
    taken.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--out", str(taken), "--masks", "gt",
              "--features", "handcrafted", "--frames", "1", "--boot", "0", "--methods", "full"])
    assert str(stop.value) == f"eval-pairs: --out {taken} is a file, not a folder"
    assert taken.read_text(encoding="utf-8") == "x"


def test_a_wrong_target_is_found_before_any_frame_is_read(machines, tmp_path, monkeypatch):
    """A hidden.json that names a part (or a frame) the target does not have is a wrong use of the run: it is
    found while the pairs are prepared, in one line, and not in a traceback after other pairs' frames."""
    root = tmp_path / "root"
    for name in ("a", "b"):
        shutil.copytree(machines.root / name, root / name, ignore=shutil.ignore_patterns("spots"))
    dump_json({"live_000": ["door_left_typo"]}, root / "b" / "live" / "hidden.json")

    def no_frame(*args, **kw):
        raise AssertionError("a frame was read before the targets were checked")
    monkeypatch.setattr(CategoryEval, "frames", no_frame)
    with pytest.raises(ValueError, match=r"^b cannot be used as a target: .*hidden\.json: frame 'live_000' hides "
                                         r"'door_left_typo'"):
        prepare_pairs(root, config(methods=("full",), max_frames=1, n_boot=0), extractor=machines.ext)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        main(["--device", "cpu", "eval-pairs", "--root", str(root), "--out", str(out), "--masks", "gt",
              "--features", "handcrafted", "--frames", "1", "--boot", "0", "--methods", "full"])
    assert str(stop.value).startswith("eval-pairs: b cannot be used as a target: ") and "\n" not in str(stop.value)
    assert not out.exists()
    # a broken file is a wrong use too, said the same way
    (root / "b" / "live" / "hidden.json").write_text("{live_000: [", encoding="utf-8")
    with pytest.raises(ValueError, match="^b cannot be used as a target: "):
        prepare_pairs(root, config(methods=("full",), max_frames=1, n_boot=0), extractor=machines.ext)


# ----------------------------------------------------------------------------- findings of the review
def test_a_machine_that_was_not_normalised_shares_a_frame_only_with_itself(machines, tmp_path):
    """The same-machine control of a capture whose frame was not normalised: its own held-out frames are in its
    own frame all the same, so the canonical frame holds for that pair and for no other pair with it."""
    root = tmp_path / "root"
    for name, src in (("raw", "a"), ("c", "c")):
        shutil.copytree(machines.root / src, root / name, ignore=shutil.ignore_patterns("spots"))
    dump_json({"normalised": None}, root / "raw" / "prep.json")
    found = discover_instances(root)
    assert {i.name: i.canonical for i in found} == {"c": True, "raw": False}
    assert {p.key: p.canonical for p in list_pairs(found)[0]} == {("c", "c"): True, ("c", "raw"): False,
                                                                  ("raw", "c"): False, ("raw", "raw"): True}
    assert all(p.canonical for p in list_pairs(found, canonical=True)[0])
    assert not any(p.canonical for p in list_pairs(found, canonical=False)[0])
    result = PairEvaluation(found, config(methods=("full", "canonical"), calibration="none", max_frames=2, n_boot=0),
                            machines.ext).evaluate()
    by = {(p["reference"], p["target"]): p for p in result["summary"]["pairs"]}
    assert set(by) == {("c", "c"), ("c", "raw"), ("raw", "c"), ("raw", "raw")}
    for key, p in by.items():
        recs = [r for r in result["records"] if (r["reference"], r["target"]) == key]
        same = key[0] == key[1]
        assert recs and p["canonical"] is same and all(r["canonical"] is same for r in recs)
        assert ("canonical" in {r["method"] for r in recs}) == same, "the baseline's premise holds for one machine only"
        identity = p["oracle"]["spots"]["identity"]
        if same:
            assert identity["in_sample"]["max"] < 1e-9 and p["methods"]["canonical"]["correct"] == 1.0
            assert any(r["model_source"] == "canonical" for r in recs if r["method"] == "full")
        else:
            assert identity["in_sample"] is None and "not both canonical" in identity["reason"]
            assert p["oracle"]["parts"]["identity"]["in_sample"] is None
            assert p["oracle"]["spots"]["upright"]["in_sample"]["n"] == 10
            assert all(r["model_source"] != "canonical" for r in recs if r["method"] == "full")
    # the control is what it is for the same capture when it is normalised
    plain = PairEvaluation(discover_instances(machines.root, ["a"], max_frames=2),
                           config(methods=("full", "canonical"), calibration="none", max_frames=2, n_boot=0),
                           machines.ext).evaluate()["summary"]["pairs"][0]
    assert by[("raw", "raw")]["methods"]["full"]["correct"] == plain["methods"]["full"]["correct"]
    # the one-reference evaluation decides the same way
    ce = CategoryEval(None, "cabinet", EvalConfig(methods=("full",), masks="gt", features="handcrafted", device="cpu"),
                      machines.ext, ref_dir=root / "raw", target_dirs=[])
    assert not ce.ref_canonical and ce.target(root / "raw").canonical and not ce.target(root / "c").canonical


def test_a_reference_that_cannot_be_built_and_a_folder_that_is_no_instance_are_reported(machines, tmp_path):
    root = tmp_path / "root"
    for name in ("a", "stale"):
        shutil.copytree(machines.root / "a", root / name, ignore=shutil.ignore_patterns("spots"))
    pkg = load_json(root / "stale" / "guidance.json")
    dump_json(dict(pkg, partmap=dict(pkg["partmap"], assignment="0" * 16)), root / "stale" / "guidance.json")
    for name in ("prepared", "half", "notes"):
        (root / name).mkdir()
    dump_json({"normalised": None}, root / "prepared" / "prep.json")  # prepared, trained, never annotated
    (root / "prepared" / "splat.ply").write_bytes(b"ply")
    dump_json({"category": "cabinet"}, root / "half" / "object.json")
    ignored = [{"name": "half", "reason": "no splat.ply"},
               {"name": "prepared", "reason": "no object.json: the capture is not annotated"}]
    assert ignored_folders(root) == ignored, "a folder that holds nothing of a capture is nobody's business"
    pe = prepare_pairs(root, config(methods=("full",), calibration="none", max_frames=1, n_boot=0), extractor=machines.ext)
    stale = next(i for i in pe.instances if i.name == "stale")
    assert not stale.reference and "another part map" in stale.reference_reason and stale.target
    assert [p.key for p in pe.pairs] == [("a", "a"), ("a", "stale")]
    assert sorted((x["reference"], x["target"]) for x in pe.skipped) == [("stale", "a"), ("stale", "stale")]
    summary = pe.evaluate()["summary"]
    roles = {i["name"]: i for i in summary["instances"]}
    assert roles["stale"]["roles"] == {"reference": False, "target": True}
    assert "another part map" in roles["stale"]["reasons"]["reference"], "its roles agree with the pairs left out"
    assert summary["ignored"] == ignored
    assert any("the folder prepared is not an instance and was ignored" in w for w in summary["warnings"])
    md = pairs_markdown(summary)
    assert "| stale | Cabinet 3000 | cabinet-doors | yes | 1 | no: the guidance package" in md
    assert "| prepared | - | - | - | 0 | no: no object.json: the capture is not annotated |" in md
    with pytest.raises(FileNotFoundError, match="is not a folder"):
        prepare_pairs(root / "nowhere", config())
    with pytest.raises(ValueError, match="target precision"):
        prepare_pairs(root / "nowhere", config(target_precision=50))


def test_a_reference_whose_guidance_names_no_task_is_paired_by_its_own(machines):
    found = {i.name: i for i in discover_instances(machines.root, ["a", "odd"])}
    assert found["a"].guidance_task == found["a"].task == "cabinet-doors" and found["odd"].task == "cabinet-hinges"
    silent = dataclasses.replace(found["a"], guidance_task=None)  # a package written before packages named their task
    pairs, skipped = list_pairs([silent, found["odd"]])
    assert [p.key for p in pairs] == [("a", "a")] and [(x["reference"], x["target"]) for x in skipped] == [("a", "odd")]
    assert "'cabinet-doors'" in skipped[0]["reason"] and "'cabinet-hinges'" in skipped[0]["reason"]
    untold = dataclasses.replace(silent, task=None)  # neither says: taken on trust, as the one-reference evaluation does
    assert [p.key for p in list_pairs([untold, found["odd"]])[0]] == [("a", "a"), ("a", "odd")]


def test_the_similarity_left_with_points_on_one_line_is_undetermined():
    """Three buttons in a row and one knob: without the knob the turn about the row is free, so nothing can be
    said about where the knob would be predicted."""
    src = np.array([[0.0, 0.1, 0.0], [0.1, 0.1, 0.0], [0.2, 0.1, 0.0], [0.1, 0.25, 0.05]])
    dst = 1.1 * src @ yaw_rotation(0.4).T + np.array([0.03, -0.01, 0.2])
    res = alignment_residuals(src, dst, labels=["b1", "b2", "b3", "knob"])
    sim = res["similarity"]
    assert sim["in_sample"]["max"] < 1e-9 and sim["scale"] == pytest.approx(1.1)
    assert set(sim["leave_one_out"]["per"]) == {"b1", "b2", "b3"} and sim["leave_one_out"]["max"] < 1e-9
    assert sim["reason"] == "leave-one-out: the fit without knob is undetermined"
    assert set(res["upright"]["leave_one_out"]["per"]) == {"b1", "b2", "b3", "knob"} and res["upright"]["reason"] is None
    row = alignment_residuals(src[:3], dst[:3])
    assert row["similarity"]["in_sample"] is None and "they lie on one line" in row["similarity"]["reason"]
    assert row["upright"]["in_sample"]["n"] == 3, "a turn about the vertical is fixed by a level row"


def test_a_step_without_a_usable_spot_is_left_out_for_that_target_and_counted(machines, tmp_path):
    """A spot the annotation did not confirm has no position: the step gets no record on that machine (it is
    neither visible nor missing), and the report says how many steps a target's numbers speak for."""
    root = tmp_path / "root"
    for name in ("a", "c"):
        shutil.copytree(machines.root / name, root / name, ignore=shutil.ignore_patterns("spots"))
    meta = load_json(root / "c" / "object.json")
    why = "the second view disagrees by 4.1 cm"
    meta["anchors_gt"] = [dict(g, position=None, status="checked_bad", why=why) if g["step"] == 3 else g
                          for g in meta["anchors_gt"] if g["step"] != 6]
    dump_json(meta, root / "c" / "object.json")
    result = PairEvaluation(discover_instances(root), config(methods=("full", "manual"), calibration="none", max_frames=2,
                                                             n_boot=0), machines.ext).evaluate()
    summary = result["summary"]
    for p in summary["pairs"]:
        # anchors_gt counts steps from 0; the report counts them from 1, like the records and the guidance
        gone = [(4, why), (7, "anchors_gt has no entry for the step")] if p["target"] == "c" else []
        assert [(x["step"], x["reason"]) for x in p["steps"]["skipped"]] == gone
        assert (p["steps"]["steps"], p["steps"]["evaluated"]) == (10, 10 - len(gone))
        recs = [r for r in result["records"] if (r["reference"], r["target"]) == (p["reference"], p["target"])]
        assert {r["step"] for r in recs} == set(range(1, 11)) - {step for step, _ in gone}
    assert any(w.startswith("a -> c: 2 of 10 steps have no usable right spot on c and are not evaluated") and
               f"step 4: {why}; step 7: anchors_gt has no entry for the step" in w for w in summary["warnings"])
    assert not any(w.startswith("a -> a:") for w in summary["warnings"])
    oracle = {(p["reference"], p["target"]): p["oracle"]["spots"] for p in summary["pairs"]}
    assert oracle[("a", "c")]["n"] == 8 and oracle[("a", "a")]["n"] == 10
    assert oracle[("a", "c")]["labels"] == [str(s) for s in (1, 2, 3, 5, 6, 8, 9, 10)], "steps from 1, as in the records"


def test_noisy_masks_are_drawn_once_per_frame(machines):
    """"gt-noisy" masks come from a running generator. The records of a frame must be made on the segments its
    calibration samples were made on, whatever the reference: one draw per frame is kept."""
    found = discover_instances(machines.root, ["a", "b"], max_frames=2)
    pe = PairEvaluation(found, config(methods=("full",), masks="gt-noisy", calibration="none", max_frames=2, n_boot=0), machines.ext)
    samples = pe.collect()
    assert len(pe._labels) == 4, "two frames of two machines, under two references each"
    fr, img, _, _ = next(pe.evals["a"].frames(machines.root / "b"))
    assert pe.evals["a"].mask_fn(fr, img) is pe.evals["b"].mask_fn(fr, img)
    full = fit_pairs(samples, pe.kinds)
    recs = [r for p in pe.pairs for r in pe._run(p, dict(full, id="all-pairs"))[0]]
    fallbacks = [r for r in recs if r["source"] == "geometry" and r["gt_visible"]]
    counts = full["methods"]["full"]["counts"]
    assert (len(fallbacks), sum(r["error_class"] == "correct" for r in fallbacks)) == \
        (counts["fallback"]["pooled"], counts["fallback_correct"]["pooled"]), "what was fitted is what the records show"
    plain = PairEvaluation(found, config(methods=("full",), calibration="none", max_frames=2, n_boot=0), machines.ext)
    assert plain._labels == {} and all(ce.labels is None for ce in plain.evals.values()), "other masks are the same on every call"
