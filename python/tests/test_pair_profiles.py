"""The error profiles of the pair evaluation (``cwar eval-pairs``): one per method and kind of pair, in the
format the study plans read, with the calibration protocol their confidences come from.

On the three small procedural cabinets test_eval_pairs.py builds (a and b are one model, c another).
Handcrafted descriptor, ground-truth masks, CPU.
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from test_eval_external import placements_file, rows_at_the_right_spots, same
from test_eval_pairs import config, evaluated, machines, read_records, strict_json  # noqa: F401  (machines: the fixture)

from cwar.cli import main
from cwar.errors.profile import ErrorProfile, build_profile, summarize
from cwar.errors.taxonomy import ERROR_CLASSES
from cwar.evaluation.pairs import PAIR_KINDS, pair_profiles, pairs_markdown, profile_row
from cwar.study.design import STUDY1, StudyConfig
from cwar.study.plan import load_task, make_plans
from cwar.util import load_json

METHODS = ("full", "dense")
FRAMES = ("live_000", "live_001", "live_002")


@pytest.fixture(scope="module")
def run(machines, tmp_path_factory):
    """Every pair of a, b and c under leave-machine-out, with two methods and a placements file ("hand": every
    step of every frame of b and c at its right pixel, with a confidence on b only)."""
    base = tmp_path_factory.mktemp("profiles")
    rows = [x for f in FRAMES for x in rows_at_the_right_spots(machines.root, "b", f, confidence=0.7)]
    rows += [x for f in FRAMES for x in rows_at_the_right_spots(machines.root, "c", f)]
    file = placements_file(base / "hand.json", rows)
    out = evaluated(machines, base / "out", methods=METHODS, placements=(file,), n_boot=0, min_n=20)
    out.file = file
    return out


def records_of(run, kind: str, method: str) -> list:
    return [r for r in run.records if r["pair_kind"] == kind and r["method"] == method and r["gt_visible"]]


def class_mix(records: list) -> dict:
    placed = [r for r in records if r["error_class"] != "missing"]
    return {c: sum(r["error_class"] == c for r in placed) / len(placed) for c in ERROR_CLASSES}


# ----------------------------------------------------------------------------- 1. the files
def test_every_method_has_a_profile_of_every_kind_of_pair(run):
    folder = run.out / "profiles"
    assert sorted(p.name for p in folder.iterdir()) == sorted(PAIR_KINDS), "one folder per kind, and none of all pairs together"
    for kind in PAIR_KINDS:
        assert sorted(p.name for p in (folder / kind).iterdir()) == ["dense.json", "full.json", "hand.json"]
    assert {k: sorted(v) for k, v in run.result["profiles"].items()} == {k: ["dense", "full", "hand"] for k in PAIR_KINDS}
    report = run.summary["profiles"]
    assert list(report["kinds"]) == list(PAIR_KINDS) and (report["min_n"], report["calibration"]) == (20, "leave-machine-out")
    for kind, k in report["kinds"].items():
        assert list(k["methods"]) == ["full", "dense", "hand"], "the methods in their order, the files' after them"
        for m, row in k["methods"].items():
            assert row["file"] == f"profiles/{kind}/{m}.json" and (run.out / row["file"]).is_file()
            assert row["external"] == (m == "hand")


def test_a_profile_loads_with_the_loader_of_the_plans_and_has_the_class_mix_of_its_records(run):
    rng = np.random.default_rng(0)
    for kind in PAIR_KINDS:
        for m in ("full", "dense", "hand"):
            profile = load_json(run.out / "profiles" / kind / f"{m}.json")  # as `cwar plan --profile` reads it
            assert (profile["format"], profile["version"], profile["method"], profile["units"]) == \
                ("cw-error-profile", 1, m, {"distance": "m"})
            recs = records_of(run, kind, m)
            assert recs, "a profile is written only for a method that has records of the kind"
            block = profile["pooled"]
            placed = [r for r in recs if r["error_class"] != "missing"]
            assert (block["n"], block["n_placed"]) == (len(recs), len(placed))
            assert block["missing_rate"] == pytest.approx(1 - len(placed) / len(recs))
            mix = class_mix(recs)
            assert block["class_freq"] == pytest.approx(mix)
            assert block["class_counts"] == {c: sum(r["error_class"] == c for r in placed) for c in ERROR_CLASSES}
            for category in (None, "cabinet"):  # a plan takes the section of its task's category
                ep = ErrorProfile(profile, category=category)
                assert ep.class_mix() == pytest.approx(mix), (kind, m)
                assert 0.0 < ep.offset_magnitude("small") <= ep.offset_magnitude("large")
                conf = ep.sample_confidence("correct", 6, rng)
                assert conf.shape == (6,) and ((conf >= 0.01) & (conf <= 0.99)).all()
                assert ep.sample_true_rank(rng) in (None, 1, 2, 3, 4, 5)
            assert same(profile["categories"], {"cabinet": block}), "every pair here is of one category"
            # the project's own builder on the records of that kind, and nothing else
            built = build_profile([r for r in run.records if r["pair_kind"] == kind], m)
            for key in ("format", "version", "method", "units", "categories", "pooled"):
                assert same(json.loads(json.dumps(built[key])), profile[key]), (kind, m, key)
    # the kinds differ, which is why there is no profile of all pairs together
    mixes = {kind: load_json(run.out / "profiles" / kind / "full.json")["pooled"]["class_freq"] for kind in PAIR_KINDS}
    assert mixes["same_machine"]["correct"] > mixes["different_model"]["correct"]


def test_a_profile_says_what_it_was_made_from(run):
    for kind in PAIR_KINDS:
        want = [[p["reference"], p["target"]] for p in run.summary["pairs"] if p["kind"] == kind]
        for m in ("full", "dense", "hand"):
            profile = load_json(run.out / "profiles" / kind / f"{m}.json")
            made = profile["created_from"]
            assert (made["command"], made["pair_kind"], made["pairs"], made["split"]) == ("cwar eval-pairs", kind, want, "live")
            assert profile["source"] == f"cwar eval-pairs, {kind} pairs: " + ", ".join(f"{r} -> {t}" for r, t in want)
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", made["created"])
            if m == "hand":  # a file's confidences are its own: no protocol, and nothing borrowed
                assert made["placements_file"] == Path(run.file).as_posix() and made["calibration"] is None
                assert "borrowed_pairs" not in made and "fitted_on_kinds" not in made
            else:
                assert made["placements_file"] is None and made["calibration"] == "leave-machine-out"
                k = run.summary["profiles"]["kinds"][kind]
                lists = ("fitted_on_kinds", "borrowed_pairs", "borrowed_from_kinds", "default_pairs")
                assert {q: made[q] for q in lists} == {q: k[q] for q in lists}


def test_the_profiles_of_a_finished_run_can_be_built_from_its_files(run):
    """``pair_profiles`` takes the records and the summary as the run wrote them."""
    summary = load_json(run.out / "summary.json")
    profiles, report = pair_profiles(read_records(run.out), {k: v for k, v in summary.items() if k != "profiles"})
    assert report == summary["profiles"]
    for kind in PAIR_KINDS:
        for m in ("full", "dense", "hand"):
            written = load_json(run.out / "profiles" / kind / f"{m}.json")
            again = json.loads(json.dumps(profiles[kind][m]))
            for p in (written, again):
                p.pop("created"), p["created_from"].pop("created")
            assert same(again, written)
    # a summary from before placement files existed has no "external": its methods are all the evaluation's own
    old = {k: v for k, v in summary.items() if k not in ("profiles", "external")}
    assert {k: sorted(v) for k, v in pair_profiles(read_records(run.out), old)[0].items()} == \
        {k: ["dense", "full"] for k in PAIR_KINDS}


def test_a_plan_can_be_made_from_a_profile_of_the_pairs(run, tiny_data, tmp_path):
    profile = load_json(run.out / "profiles" / "different_model" / "full.json")
    cfg = StudyConfig(**STUDY1.to_dict())
    cfg.tasks = [f"{tiny_data['guidance']['id']}@cabinet/t1"]
    cfg.n_participants, cfg.steps_per_block = 2, 8
    rep = make_plans(cfg, [load_task(cfg.tasks[0], tiny_data["data"])], tmp_path / "s1", profile)
    assert rep["n_plans"] == 2
    plan = json.loads((tmp_path / "s1" / "plans" / "P01.json").read_text(encoding="utf-8"))
    kinds = {s["display"]["kind"] for b in plan["blocks"] for s in b["steps"]}
    assert {"correct", "geo_small", "geo_large", "semantic", "gross"} <= kinds


# ----------------------------------------------------------------------------- 2. where the confidences come from
def test_the_report_says_which_kinds_borrowed_their_confidences(run):
    """Leave-machine-out with a, b (one model) and c: a pair's values are fitted on the pairs without its
    target. Without c only a and b are left: no different-model pair. Without a or b the other and c are left:
    no same-model pair. So a -> c and b -> c run with values of other kinds, and so do a -> b and b -> a."""
    kinds = run.summary["profiles"]["kinds"]
    assert kinds["same_machine"]["borrowed_pairs"] == [] and kinds["same_machine"]["default_pairs"] == []
    assert kinds["same_machine"]["fitted_on_kinds"] == ["different_model", "same_machine", "same_model"]
    assert kinds["same_model"]["pairs"] == [["a", "b"], ["b", "a"]] == kinds["same_model"]["borrowed_pairs"]
    assert kinds["same_model"]["fitted_on_kinds"] == ["different_model", "same_machine"]
    assert kinds["different_model"]["pairs"] == [["a", "c"], ["b", "c"], ["c", "a"], ["c", "b"]]
    assert kinds["different_model"]["borrowed_pairs"] == [["a", "c"], ["b", "c"]]
    # c -> a and c -> b had different-model pairs to fit on, so the kind's "fitted_on_kinds" holds the kind itself;
    # what the two borrowed pairs were fitted on is the fold without c: a and b alone
    assert kinds["different_model"]["fitted_on_kinds"] == ["different_model", "same_machine", "same_model"]
    assert kinds["different_model"]["borrowed_from_kinds"] == ["same_machine", "same_model"]
    assert kinds["same_model"]["borrowed_from_kinds"] == ["different_model", "same_machine"]
    assert kinds["same_machine"]["borrowed_from_kinds"] == []
    # what was said agrees with what the pairs were evaluated with
    for p in run.summary["pairs"]:
        key = [p["reference"], p["target"]]
        sources = {v["source"]["fallback_hit_rate"] for a in p["calibration"] for m, v in a["values"].items() if m == "full"}
        assert (key in kinds[p["kind"]]["borrowed_pairs"]) == (sources == {"pooled"}), (key, sources)
    md = (run.out / "summary.md").read_text(encoding="utf-8")
    assert md == pairs_markdown(run.summary) and md.isascii()
    lines = md.splitlines()
    at = lines.index("## Error profiles (profiles/<kind of pair>/<method>.json)")
    assert at < lines.index("## Calibration (calibration.json, fitted on all pairs)")
    text = "\n".join(lines[at:])
    assert "The confidences in the other profiles are those of this run's calibration, leave-machine-out: every pair is " \
           "evaluated with confidences fitted on the pairs in which its target machine plays no role." in text
    assert "depends on that protocol more than on anything else in it" in text
    assert "The confidences of hand are those of the placement files; no calibration touched them." in text
    section = lambda kind: "\n".join(lines[lines.index(f"### {kind}"):][:6])  # noqa: E731
    assert "Borrowed confidences" not in section("same_machine")
    assert ("Borrowed confidences: the calibration of these pairs was fitted on no same_model pair, only on "
            "different_model, same_machine pairs.") in section("same_model")
    # the kinds named are those the borrowed pairs were fitted on: "on no different_model pair, only on
    # different_model, ... pairs" (the kinds of every pair of the kind) contradicted itself
    assert ("Borrowed confidences: the calibration of a -> c, b -> c was fitted on no different_model pair, only on "
            "same_machine, same_model pairs.") in section("different_model")
    # the summary of a run made before "borrowed_from_kinds" existed is still printed
    old = json.loads(json.dumps(run.summary))
    for k in old["profiles"]["kinds"].values():
        del k["borrowed_from_kinds"]
    assert "Borrowed confidences: the calibration of these pairs was fitted on no same_model pair" in pairs_markdown(old)
    assert "(those of the placement files apart) are what that other kind of pair gives, not a measurement of this one." in text


def test_two_machines_borrow_every_different_model_confidence_from_the_same_machine_pairs(machines, tmp_path):
    """The case of the two real machines: each fold is the other machine against itself."""
    two = evaluated(machines, tmp_path / "two", names=["a", "c"], methods=("full",), max_frames=2, n_boot=0)
    kinds = two.summary["profiles"]["kinds"]
    assert list(kinds) == ["same_machine", "different_model"], "no pair of one model, so no profile of that kind"
    assert not (two.out / "profiles" / "same_model").exists()
    assert kinds["different_model"]["borrowed_pairs"] == [["a", "c"], ["c", "a"]] == kinds["different_model"]["pairs"]
    assert kinds["different_model"]["fitted_on_kinds"] == ["same_machine"] == kinds["same_machine"]["fitted_on_kinds"]
    assert kinds["same_machine"]["borrowed_pairs"] == []
    made = load_json(two.out / "profiles" / "different_model" / "full.json")["created_from"]
    assert made["borrowed_pairs"] == [["a", "c"], ["c", "a"]] and made["calibration"] == "leave-machine-out"
    md = (two.out / "summary.md").read_text(encoding="utf-8")
    assert ("Borrowed confidences: the calibration of these pairs was fitted on no different_model pair, only on "
            "same_machine pairs. The confidences in the profiles of this kind are what that other kind of pair gives, "
            "not a measurement of this one.") in md
    assert "The confidences in these profiles are those of this run's calibration, leave-machine-out:" in md


def test_the_other_protocols_are_named_and_borrow_nothing(machines, tmp_path):
    within = evaluated(machines, tmp_path / "within", names=["a", "c"], methods=("full",), calibration="within-target", n_boot=0)
    for kind, k in within.summary["profiles"]["kinds"].items():
        assert (k["borrowed_pairs"], k["default_pairs"], k["fitted_on_kinds"]) == ([], [], [kind]), "fitted on the pair itself"
    md = (within.out / "summary.md").read_text(encoding="utf-8")
    assert "those of this run's calibration, within-target: the confidences of a pair are fitted on every second frame" in md
    assert "Borrowed confidences" not in md
    assert load_json(within.out / "profiles" / "different_model" / "full.json")["created_from"]["calibration"] == "within-target"
    none = evaluated(machines, tmp_path / "none", names=["a", "c"], methods=("full",), calibration="none", max_frames=2, n_boot=0)
    for k in none.summary["profiles"]["kinds"].values():
        assert (k["borrowed_pairs"], k["default_pairs"], k["fitted_on_kinds"]) == ([], k["pairs"], [])
    md = (none.out / "summary.md").read_text(encoding="utf-8")
    assert "those of this run's calibration, none: no calibration: every confidence comes from the code defaults" in md
    assert "Borrowed confidences" not in md and "Nothing was fitted for" not in md, "the protocol line has said it"
    # only a placements file: nothing is fitted, so nothing is said to be fitted, borrowed or left at the defaults
    file = placements_file(tmp_path / "hand.json", rows_at_the_right_spots(machines.root, "c", "live_000"))
    files = evaluated(machines, tmp_path / "files", names=["a", "c"], methods=(), placements=(file,), n_boot=0)
    kinds = files.summary["profiles"]["kinds"]
    assert sorted(kinds) == ["different_model", "same_machine"] and files.summary["profiles"]["calibration"] == "leave-machine-out"
    for k in kinds.values():
        assert (k["borrowed_pairs"], k["default_pairs"], k["fitted_on_kinds"]) == ([], [], [])
        assert list(k["methods"]) == ["hand"] and k["methods"]["hand"]["external"] is True
    md = (files.out / "summary.md").read_text(encoding="utf-8")
    assert "Borrowed confidences" not in md and "those of the placement files; no calibration touched them" in md


# ----------------------------------------------------------------------------- 3. the table
def test_the_table_shows_the_mix_the_two_offsets_and_what_rests_on_too_few_placements(run):
    report = run.summary["profiles"]
    lines = (run.out / "summary.md").read_text(encoding="utf-8").splitlines()
    assert any("A value marked * rests on fewer than 20 placements (n)." in ln for ln in lines)
    marks = 0
    for kind, k in report["kinds"].items():
        at = lines.index(f"### {kind}")
        head = next(i for i in range(at, len(lines)) if lines[i].startswith("| method |"))
        assert lines[head] == ("| method | class mix: correct / geometric / semantic / gross | missing | offsets: median / "
                               "90th percentile (cm) | mean confidence: correct / geometric / semantic / gross |")
        for i, (m, row) in enumerate(k["methods"].items()):
            profile = load_json(run.out / row["file"])
            assert same(row, {**profile_row(profile, 20), "file": row["file"], "external": m == "hand"})
            block = profile["pooled"]
            recs = records_of(run, kind, m)
            offsets = [r["distance_m"] for r in recs if r["error_class"] == "geometric" and r["geometric_kind"] == "on_part"]
            assert row["n_offsets"] == block["offset_counts"]["geometric"] == len(offsets)
            if offsets:
                assert row["offset_small_m"] == pytest.approx(np.quantile(offsets, 0.5))
                assert row["offset_large_m"] == pytest.approx(np.quantile(offsets, 0.9))
            else:
                assert row["offset_small_m"] is None and row["offset_large_m"] is None
            for c in ERROR_CLASSES:
                conf = [r["confidence"] for r in recs if r["error_class"] == c and r["confidence"] is not None]
                assert row["n_confidence"][c] == len(conf)
                assert (row["confidence_mean"][c] is None) if not conf else row["confidence_mean"][c] == pytest.approx(np.mean(conf))
            few = {"class_mix": row["n_placed"] < 20, "missing_rate": row["n"] < 20, "offsets": row["n_offsets"] < 20,
                   **{f"confidence.{c}": row["n_confidence"][c] < 20 for c in ERROR_CLASSES}}
            assert row["insufficient"] == [q for q, v in few.items() if v]
            cells = lines[head + 2 + i].strip("| ").split(" | ")
            assert cells[0] == m and len(cells) == 5
            mix = " / ".join(f"{row['class_freq'][c]:.2f}" for c in ERROR_CLASSES)
            assert cells[1] == f"{mix} (n {row['n_placed']})" + (" *" if few["class_mix"] else "")
            assert cells[2] == f"{row['missing_rate']:.2f} (n {row['n']})" + (" *" if few["missing_rate"] else "")
            size = "-" if not offsets else f"{100 * row['offset_small_m']:.1f} / {100 * row['offset_large_m']:.1f}"
            assert cells[3] == f"{size} (n {len(offsets)})" + (" *" if few["offsets"] else "")
            assert cells[4] == " / ".join(
                "-" if row["confidence_mean"][c] is None else
                f"{row['confidence_mean'][c]:.2f} (n {row['n_confidence'][c]})" + (" *" if few[f"confidence.{c}"] else "")
                for c in ERROR_CLASSES)
            marks += sum(few.values())
    rows = [r for k in report["kinds"].values() for r in k["methods"].values()]
    assert marks > 0 and any("class_mix" not in r["insufficient"] for r in rows), "some values are marked and some are not"
    # the file's placements of c carry no confidence: the different-model profile of "hand" has fewer than its records
    hand = report["kinds"]["different_model"]["methods"]["hand"]
    assert 0 < sum(hand["n_confidence"].values()) < hand["n_placed"]
    only_c = report["kinds"]["same_machine"]["methods"]["hand"]
    assert sum(only_c["n_confidence"].values()) < only_c["n_placed"]


def test_profile_row_reads_the_two_levels_and_marks_what_is_thin():
    def rec(error_class, distance, confidence=0.5, kind="on_part"):
        return {"method": "m", "category": "cabinet", "gt_visible": True, "error_class": error_class, "distance_m": distance,
                "confidence": confidence, "geometric_kind": kind if error_class == "geometric" else None,
                "semantic_kind": "neighbor" if error_class == "semantic" else None, "true_rank": None, "source": "external",
                "placement_iou": float("nan")}
    recs = ([rec("correct", 0.01, 0.9)] * 6 + [rec("geometric", d) for d in (0.04, 0.05, 0.06, 0.08, 0.20)]
            + [rec("geometric", 0.5, kind="off_object"), rec("semantic", 0.3, None), rec("missing", float("nan"), None)])
    block = summarize(recs)
    assert block["offset_counts"] == {"geometric": 5, "off_object": 1, "correct": 6}
    assert summarize([])["offset_counts"] == {"geometric": 0, "off_object": 0, "correct": 0}
    profile = build_profile(recs, "m")
    row = profile_row(profile, min_n=6)
    assert (row["n"], row["n_placed"], row["n_offsets"]) == (14, 13, 5)
    assert row["missing_rate"] == pytest.approx(1 / 14) and row["class_freq"]["geometric"] == pytest.approx(6 / 13)
    assert (row["offset_small_m"], row["offset_large_m"]) == (pytest.approx(0.06), pytest.approx(np.quantile([0.04, 0.05, 0.06, 0.08, 0.20], 0.9)))
    assert row["offset_small_m"] == ErrorProfile(profile).offset_magnitude("small")
    assert row["offset_large_m"] == ErrorProfile(profile).offset_magnitude("large")
    assert row["confidence_mean"] == {"correct": pytest.approx(0.9), "geometric": pytest.approx(0.5), "semantic": None, "gross": None}
    assert row["n_confidence"] == {"correct": 6, "geometric": 6, "semantic": 0, "gross": 0}
    assert row["insufficient"] == ["offsets", "confidence.semantic", "confidence.gross"]
    assert profile_row(profile, min_n=14)["insufficient"] == ["class_mix", "offsets"] + [f"confidence.{c}" for c in ERROR_CLASSES]
    assert profile_row(profile, min_n=15)["insufficient"][:2] == ["class_mix", "missing_rate"]
    # a profile written before the counts existed is read as having no offsets to rest on
    del profile["pooled"]["offset_counts"]
    assert profile_row(profile, min_n=1)["n_offsets"] == 0 and "offsets" in profile_row(profile, min_n=1)["insufficient"]


# ----------------------------------------------------------------------------- 4. the command
def test_the_command_writes_the_profiles_beside_the_other_files(machines, tmp_path):
    out = tmp_path / "out"
    main(["--device", "cpu", "eval-pairs", "--root", str(machines.root), "--instances", "a,c", "--out", str(out),
          "--methods", "full,canonical", "--masks", "gt", "--features", "handcrafted", "--frames", "2", "--boot", "0",
          "--min-n", "3"])
    assert sorted(p.relative_to(out).as_posix() for p in (out / "profiles").rglob("*.json")) == [
        "profiles/different_model/canonical.json", "profiles/different_model/full.json",
        "profiles/same_machine/canonical.json", "profiles/same_machine/full.json"]
    summary = strict_json(out / "summary.json")
    assert summary["profiles"]["min_n"] == 3
    records = read_records(out)
    for kind in ("same_machine", "different_model"):
        profile = load_json(out / "profiles" / kind / "canonical.json")
        recs = [r for r in records if r["pair_kind"] == kind and r["method"] == "canonical" and r["gt_visible"]]
        assert ErrorProfile(profile, "cabinet").class_mix() == pytest.approx(class_mix(recs))
    # copying a position is exact on the machine itself: its profile has nothing but correct placements
    same_machine = summary["profiles"]["kinds"]["same_machine"]["methods"]["canonical"]
    assert same_machine["class_freq"]["correct"] == 1.0 and same_machine["n_offsets"] == 0
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "A value marked * rests on fewer than 3 placements (n)." in md
    row = next(ln for ln in md.splitlines() if ln.startswith("| canonical | 1.00 / 0.00 / 0.00 / 0.00 (n "))
    assert "| - (n 0) * |" in row, "no geometric error, so no offset level: a plan falls back to the literature default"
