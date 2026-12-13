"""Designs, error injection, plans, simulation -> processing -> analysis."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from cwar.errors.profile import ErrorProfile, default_profile
from cwar.study.design import STUDY1, STUDY2, StudyConfig, balance_report, williams_design
from cwar.study.injection import KIND_CLASS, RUNNER_UP_MAX, TargetMap, candidate_probs, feasible_kinds, inject
from cwar.study.instruments import all_instruments, score_jian, score_tlx
from cwar.study.plan import load_task, make_plans, mix_counts


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_williams_design_is_balanced(n):
    rows = williams_design(n)
    rep = balance_report(rows)
    assert rep["position_balanced"] and rep["carryover_balanced"], rep
    assert len(rows) == (n if n % 2 == 0 else 2 * n)


def test_balance_warning_for_n24_with_five_conditions():
    cfg = StudyConfig(**STUDY2.to_dict())
    cfg.n_participants = 24
    cfg.tasks = ["a", "b", "c", "d", "e"]
    assert any("not a multiple" in w for w in cfg.balance_warnings())
    cfg.n_participants = 20
    assert not any("not a multiple" in w for w in cfg.balance_warnings())


def test_mix_counts_keeps_majority_correct():
    c = mix_counts({"correct": 0.3, "geometric": 0.2, "semantic": 0.4, "gross": 0.1}, 10, 0.6)
    assert sum(c.values()) == 10 and c["correct"] >= 6


def test_instruments_and_scoring():
    inst = all_instruments()
    assert {"nasa_tlx", "trust_jian", "demographics", "post_study"} <= set(inst)
    assert len(inst["trust_jian"]["items"]) == 12
    tlx = score_tlx({"mental": 50, "physical": 10, "temporal": 30, "performance": 20, "effort": 40, "frustration": 0})
    assert tlx["tlx_raw"] == pytest.approx(25.0)
    full = {f"j{i}": 7 for i in range(1, 13)}
    # agreeing with every distrust item and every trust item cancels out
    assert score_jian(full)["trust"] == pytest.approx((5 * 1 + 6 * 7) / 11)


def test_injection_produces_verified_classes(tiny_data):
    tm = TargetMap.load(tiny_data["data"] / "instances" / "cabinet" / "t1" / "partmap.json")
    prof = ErrorProfile(default_profile())
    rng = np.random.default_rng(0)
    target = tm.part_id("hinge_left_upper")
    assert target is not None
    kinds = feasible_kinds(target, tm)
    assert {"semantic", "gross", "geo_small", "geo_large"} <= kinds
    for kind in ("correct", "geo_small", "geo_large", "semantic", "gross"):
        d = inject(kind, target, [0, 0, 1], tm, prof, rng, confidence=0.8)
        assert d["verified_class"] == KIND_CLASS[kind]
        assert d["candidates"][0]["part"] == d["displayed_part"]
        if kind.startswith("geo"):
            assert d["offset_m"] > 0.03
        if kind == "semantic":
            assert d["semantic_kind"] in ("repeated", "neighbor")
    small = inject("geo_small", target, [0, 0, 1], tm, prof, rng, 0.8)["offset_m"]
    large = inject("geo_large", target, [0, 0, 1], tm, prof, rng, 0.8)["offset_m"]
    assert large > small


def test_candidate_probs_rule():
    for n in (1, 2, 3, 4):
        for c in np.linspace(0.01, 0.99, 393):
            p = candidate_probs(float(c), n)
            assert len(p) == n and p[0] == c
            assert all(a > b for a, b in zip(p, p[1:])) and sum(p) <= 1.0, (n, c, p)
            if n > 1:
                assert p[1] <= RUNNER_UP_MAX * c, (n, c, p)
    # high confidence keeps the 2:1 split of 90% of the rest; low confidence caps the runner-up
    assert candidate_probs(0.8, 3)[1:] == pytest.approx([0.12, 0.06])
    assert candidate_probs(0.2, 3)[1:] == pytest.approx([0.18, 0.09])
    # two candidates: the old split (0.9 * 0.55 = 0.495) would outrank 0.45
    assert candidate_probs(0.45, 2) == pytest.approx([0.45, 0.405])


@pytest.mark.parametrize("topk", [2, 3])
@pytest.mark.parametrize("confidence", [0.01, 0.16, 0.39, 0.41, 0.45, 0.49, 0.8, 0.99])
def test_candidate_probabilities_fall_down_the_list(tiny_data, confidence, topk):
    tm = TargetMap.load(tiny_data["data"] / "instances" / "cabinet" / "t1" / "partmap.json")
    prof = ErrorProfile(default_profile())
    target = tm.part_id("hinge_left_upper")
    for kind in ("correct", "geo_small", "semantic", "gross"):
        d = inject(kind, target, [0, 0, 1], tm, prof, np.random.default_rng(1), confidence=confidence, topk=topk)
        p = [c["prob"] for c in d["candidates"]]
        assert len(p) == topk and p[0] == confidence
        assert all(a > b for a, b in zip(p, p[1:])), (kind, p)
        assert p[1] <= RUNNER_UP_MAX * p[0] and sum(p) <= 1.0


def _tasks(tiny_data):
    gid = tiny_data["guidance"]["id"]
    return [load_task(f"{gid}@cabinet/t1", tiny_data["data"])]


def test_study1_plans(tiny_data, tmp_path):
    cfg = StudyConfig(**STUDY1.to_dict())
    cfg.tasks = [f"{tiny_data['guidance']['id']}@cabinet/t1"]
    cfg.n_participants = 10
    cfg.steps_per_block = 8
    rep = make_plans(cfg, _tasks(tiny_data), tmp_path / "s1")
    assert rep["n_plans"] == 10
    plans = [json.loads(p.read_text()) for p in sorted((tmp_path / "s1" / "plans").glob("*.json"))]
    firsts = Counter(pl["blocks"][0]["condition"] for pl in plans)
    assert len(firsts) == 5  # every condition opens a session equally often across the 10 Williams rows
    for pl in plans:
        for blk in pl["blocks"]:
            kinds = [s["display"]["kind"] for s in blk["steps"]]
            if blk["condition"] == "correct":
                assert set(kinds) == {"correct"}
            else:
                assert 1 <= kinds.count(blk["condition"]) <= cfg.errors_per_block
                assert kinds[0] == "correct"  # first step is never manipulated
                for s in blk["steps"]:
                    assert s["display"]["verified_class"] == s["display"]["error_class"]


def test_study2_blocks_share_the_error_mix(tiny_data, tmp_path):
    cfg = StudyConfig(**STUDY2.to_dict())
    cfg.tasks = [f"{tiny_data['guidance']['id']}@cabinet/t1"]
    cfg.n_participants = 2
    cfg.steps_per_block = 8
    make_plans(cfg, _tasks(tiny_data), tmp_path / "s2")
    pl = json.loads((tmp_path / "s2" / "plans" / "P01.json").read_text())
    mixes = {tuple(sorted(Counter(s["display"]["error_class"] for s in b["steps"]).items())) for b in pl["blocks"]}
    assert len(mixes) == 1, mixes
    mix = dict(next(iter(mixes)))
    assert mix.get("correct", 0) >= 0.6 * 8
    confirm = [b for b in pl["blocks"] if b["technique"] == "confirm"][0]
    for s in confirm["steps"]:
        assert s["confirm_required"] == (s["display"]["confidence"] < cfg.confirm_threshold)


@pytest.mark.parametrize("study", ["study1", "study2"])
def test_simulate_process_analyze(tiny_data, tmp_path, study):
    from cwar.study.analysis import analyze
    from cwar.study.process import process_sessions
    from cwar.study.simulate import simulate_study

    base = STUDY1 if study == "study1" else STUDY2
    cfg = StudyConfig(**base.to_dict())
    cfg.tasks = [f"{tiny_data['guidance']['id']}@cabinet/t1"]
    cfg.n_participants = 12
    cfg.steps_per_block = 8
    make_plans(cfg, _tasks(tiny_data), tmp_path / study)
    simulate_study(tmp_path / study / "plans", tmp_path / "sessions", seed=1)
    stats = process_sessions(tmp_path / "sessions", tmp_path / "res", study)
    assert stats["n_sessions"] == 12 and stats["n_trials"] == 12 * 5 * 8 and stats["n_blocks"] == 12 * 5
    trials = pd.read_csv(tmp_path / "res" / "trials.csv")
    assert set(trials["error_class"]) >= {"correct", "semantic"}
    assert (trials["step_time"] > 0).all()
    res = analyze(tmp_path / "res", study)
    assert (tmp_path / "res" / f"{study}_report.md").exists()
    if study == "study1":
        assert res["step_time"]["lmm"]["omnibus"]["df"] == 4
        assert res["detected"]["participant"]["friedman"]["p"] < 0.05  # the simulated effect is recovered
        assert "semantic_less_detected_than_gross" in res["H1"]
    else:
        assert res["detected_any_error"]["participant"] is not None
        assert res["step_time_correct"]["lmm"]["omnibus"]["df"] == 4
