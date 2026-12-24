"""scripts/real/extend_task.py: the clicks of a task with more steps, made from the clicks of a task on the same
parts. On hand-made clicks files, on the two espresso task files, and on a procedural machine posing as a real
capture (the one of test_annotate.py), annotated again with the longer task."""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cwar.capture.annotate import annotate_instance, validate_clicks, validate_task
from cwar.pipeline import GT_PART_FILE, guidance_file
from cwar.util import dump_json, load_json

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "scripts" / "real"
TOOL = REAL / "extend_task.py"
SEVEN, TEN = REAL / "task_espresso.json", REAL / "task_espresso_script.json"
# the ten steps as (text, the step of the seven-step task it takes its spot from, counted from 0)
TEN_STEPS = [("Remove the water tank", 0), ("Turn on the power", 1), ("Remove the portafilter", 2),
             ("Lock the portafilter in", 2), ("Press the brew button", 3), ("Pull out the drip tray", 4),
             ("Swing the steam wand out", 5), ("Open the steam knob", 6), ("Close the steam knob", 6),
             ("Turn off the power", 1)]

spec = importlib.util.spec_from_file_location("extend_task", TOOL)
et = importlib.util.module_from_spec(spec)
spec.loader.exec_module(et)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seven_clicks() -> dict:
    """A clicks file of the seven-step task as the click page downloads it: a spot with its second photo per step
    (one with a note, one on a test photo), part clicks with an extra part, hidden marks and notes."""
    task = load_json(SEVEN)
    spots = [{"step": k, "part": st["part"], "frame": f"0{k}100.png", "px": [100 + k, 200 + 2 * k],
              "check": {"frame": f"0{k}900.png", "px": [300 + k, 400 + k]}} for k, st in enumerate(task["steps"])]
    spots[6]["note"] = "One knob for both steam and hot water."
    spots[4]["split"] = "train"
    parts = [{"name": p["name"], "clicks": [{"frame": "04000.png", "px": [10 + i, 20], "label": 1},
                                            {"frame": "04000.png", "px": [50 + i, 60], "label": 0}]}
             for i, p in enumerate(task["parts"])]
    parts.append({"name": "steam_button", "concept": "button", "clicks": [{"frame": "04000.png", "px": [5, 5], "label": 1}]})
    return {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "Faker 9000", "task": task["id"],
            "frame_size": [540, 960], "spots": spots, "parts": parts,
            "hidden": [{"frame": "00300.png", "parts": ["water_tank"]}], "notes": "Every spot is the labeller's own click."}


def small_task(steps: list[tuple[str, str]], tid: str = "longer", parts=("tank", "button", "knob", "steam_wand")) -> dict:
    return {"format": "cw-task", "version": 1, "id": tid, "title": "A longer task",
            "steps": [{"text": t, "part": p} for t, p in steps],
            "parts": [{"name": p, "concept": p.split("_")[-1], "label": p.replace("_", " ")} for p in parts],
            "rule": "The spot is where the hand goes."}


def small_clicks(spots: list[tuple[str, list[int]]], task: str = "short") -> dict:
    return {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "", "task": task, "frame_size": [200, 150],
            "spots": [{"step": k, "part": p, "frame": "a.png", "px": px, "check": {"frame": "b.png", "px": [px[0] + 9, px[1]]}}
                      for k, (p, px) in enumerate(spots)],
            "parts": [{"name": p, "clicks": [{"frame": "a.png", "px": [1, 1], "label": 1}]}
                      for p in dict.fromkeys(p for p, _ in spots)], "hidden": [], "notes": ""}


def tool(*args, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL)] + [str(a) for a in args], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, "CWAR_DEVICE": "cpu"})


def refused(r: subprocess.CompletedProcess) -> str:
    """The one line a refusal prints (exit code 2, nothing on stdout)."""
    assert r.returncode == 2 and r.stdout == "", (r.returncode, r.stdout, r.stderr)
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("extend_task: "), r.stderr
    return lines[0]


# ----------------------------------------------------------------------------- the ten-step task file
def test_the_ten_step_task_keeps_the_seven_steps_and_has_its_own_id():
    seven, ten = load_json(SEVEN), load_json(TEN)
    assert validate_task(ten) == []
    assert seven["id"] == "espresso-basics" and ten["id"] != seven["id"], "the click page autosaves under the task's id"
    assert [s["text"] for s in ten["steps"]] == [t for t, _ in TEN_STEPS]
    assert all(set(s) == {"text", "part"} for s in ten["steps"])
    # the seven steps: same wording, same part, same order; the three new ones are on their parts
    assert [s for s in ten["steps"] if s in seven["steps"]] == seven["steps"]
    assert [ten["steps"][k]["part"] for k in (2, 8, 9)] == ["portafilter", "steam_knob", "power_button"]
    assert all(ten["steps"][k]["part"] == seven["steps"][src]["part"] for k, (_, src) in enumerate(TEN_STEPS))
    assert ten["parts"] == seven["parts"] and ten["rule"] == seven["rule"]
    assert 8 <= len(ten["steps"]) <= 12 and len(ten["steps"]) == load_json(ROOT / "study" / "configs" / "study1.json")["steps_per_block"]


# ----------------------------------------------------------------------------- the reuse of spots
def test_every_step_takes_the_spot_of_the_old_step_on_its_part():
    old, ten = seven_clicks(), load_json(TEN)
    before = copy.deepcopy(old)
    assert validate_clicks(old, load_json(SEVEN)) == []
    new = et.extend_clicks(old, ten, "seven.json")
    assert old == before, "the clicks passed in are not changed"
    assert validate_clicks(new, ten) == [], "the result is a clicks file of the new task"
    assert new["task"] == ten["id"] and [s["step"] for s in new["spots"]] == list(range(10))
    for k, (text, src) in enumerate(TEN_STEPS):
        spot, was = new["spots"][k], old["spots"][src]
        assert spot["part"] == ten["steps"][k]["part"] == was["part"] and ten["steps"][k]["text"] == text
        # the photo, the pixel, its second-photo check, and a note or a split when the old spot has one
        assert {key: v for key, v in spot.items() if key != "step"} == {key: v for key, v in was.items() if key != "step"}
    assert new["spots"][7]["note"] == new["spots"][8]["note"] == old["spots"][6]["note"]
    assert new["spots"][5]["split"] == "train" and "note" not in new["spots"][0]
    # the three new steps: the spots of lock the portafilter, open the steam knob and turn on the power
    assert new["spots"][2]["px"] == old["spots"][2]["px"] == new["spots"][3]["px"]
    assert new["spots"][8]["check"] == old["spots"][6]["check"] and new["spots"][9]["px"] == old["spots"][1]["px"]
    # a spot is its own copy: correcting one step later does not move the other step on the part
    new["spots"][9]["check"]["px"][0] += 1
    assert new["spots"][1]["check"] == old["spots"][1]["check"]


def test_parts_hidden_marks_and_notes_are_carried_over():
    old, ten = seven_clicks(), load_json(TEN)
    new = et.extend_clicks(old, ten, "seven.json")
    assert list(new) == list(old), "the same keys in the same order: the cw-clicks format as it is"
    for key in ("format", "version", "instance", "model", "frame_size", "parts", "hidden"):
        assert new[key] == old[key], key
    assert new["parts"][-1]["concept"] == "button", "a part that is not in the task keeps its concept"
    kept, added = new["notes"].split("\n")
    assert kept == old["notes"]
    assert 'task "espresso-script"' in added and "seven.json" in added and '(task "espresso-basics")' in added
    assert "new step from old step: 1 from 1, 2 from 2, 3 from 3, 4 from 3, 5 from 4, 6 from 5, 7 from 6, 8 from 7, 9 from 7, 10 from 2" in added
    # no notes before: only the line
    bare = dict(old, notes="")
    assert et.extend_clicks(bare, ten)["notes"].startswith('Clicks of task "espresso-script"')


def test_steps_can_be_reordered_dropped_and_extended_again():
    """The steps of the new task are free, as long as each is on a part with a spot (the study owner may change them)."""
    old = small_clicks([("tank", [10, 10]), ("button", [20, 20]), ("knob", [30, 30])])
    task = small_task([("Open the knob", "knob"), ("Press", "button"), ("Close the knob", "knob"), ("Press again", "button")])
    new = et.extend_clicks(old, task)
    assert [(s["step"], s["part"], s["px"]) for s in new["spots"]] == [(0, "knob", [30, 30]), (1, "button", [20, 20]),
                                                                      (2, "knob", [30, 30]), (3, "button", [20, 20])]
    assert validate_clicks(new, task) == [] and len(new["parts"]) == 3, "the tank keeps its clicks without a step"
    # the file this wrote has two steps per part with one spot each: it can be the old file of a still longer task
    longer = small_task([("Open the knob", "knob"), ("Press", "button"), ("Close the knob", "knob"), ("Press again", "button"),
                         ("Open the knob once more", "knob")], tid="longest")
    again = et.extend_clicks(new, longer)
    assert [s["px"] for s in again["spots"]] == [[30, 30], [20, 20], [30, 30], [20, 20], [30, 30]]
    # ... but only for the parts that still have a spot: the tank's went with its step
    with pytest.raises(et.Refusal, match='no spot in the clicks file for the part of step 1 \\("Lift the tank", tank\\)'):
        et.extend_clicks(new, small_task([("Lift the tank", "tank"), ("Press", "button")], tid="longest"))
    # clicks on a part the new task does not list do not fit it (the annotation would refuse them as well)
    with pytest.raises(et.Refusal, match='the clicks of the clicks file do not fit the new task: parts\\[0\\] \\("tank"\\): not a part of the task'):
        et.extend_clicks(old, small_task([("Press", "button"), ("Open the knob", "knob")], parts=("button", "knob")))


# ----------------------------------------------------------------------------- each refusal
def test_a_step_on_a_part_without_a_spot_is_refused():
    old = small_clicks([("tank", [10, 10]), ("button", [20, 20])])
    task = small_task([("Lift the tank", "tank"), ("Turn the knob", "knob"), ("Press", "button"), ("Swing the wand", "steam_wand")])
    with pytest.raises(et.Refusal) as e:
        et.extend_clicks(old, task, "old.json")
    msg = str(e.value)
    assert msg == ('no spot in old.json for the part of step 2 ("Turn the knob", knob), step 4 ("Swing the wand", steam_wand): '
                   'click a spot on that part on the click page of the old task first, or take the step out of the new task')
    # a step that was left without a spot on this machine (the machine has no such part) is such a step
    seven = seven_clicks()
    del seven["spots"][5]
    with pytest.raises(et.Refusal, match='step 7 \\("Swing the steam wand out", steam_wand\\)'):
        et.extend_clicks(seven, load_json(TEN))


def test_two_old_steps_on_one_part_with_different_spots_are_refused():
    old = small_clicks([("tank", [10, 10]), ("button", [20, 20]), ("knob", [30, 30]), ("button", [25, 20])])
    task = small_task([("Lift the tank", "tank"), ("Press", "button"), ("Press again", "button")])
    with pytest.raises(et.Refusal) as e:
        et.extend_clicks(old, task, "old.json")
    msg = str(e.value)
    assert msg.startswith('steps 2 and 4 of old.json are both on part "button" but have different spots '
                          "(a.png [20, 20], second photo b.png [29, 20]; a.png [25, 20], second photo b.png [34, 20]): ")
    assert msg.endswith("give them the same spot, or remove one, so that the new steps on that part know which to take")
    # the same click with another second photo, or without one, is another spot
    old["spots"][3]["px"] = [20, 20]
    old["spots"][3]["check"] = None
    with pytest.raises(et.Refusal, match="second photo b.png \\[29, 20\\]; a.png \\[20, 20\\], no second photo"):
        et.extend_clicks(old, task)
    old["spots"][3]["check"] = copy.deepcopy(old["spots"][1]["check"])
    assert len(et.extend_clicks(old, task)["spots"]) == 3, "the same spot twice is one spot"
    # two spots on a part that no step of the new task is on: nothing has to be chosen
    old["spots"][3]["px"] = [25, 20]
    other = small_task([("Lift the tank", "tank"), ("Turn the knob", "knob"), ("Turn it back", "knob")])
    assert [s["part"] for s in et.extend_clicks(old, other)["spots"]] == ["tank", "knob", "knob"]


def test_files_that_are_not_what_they_should_be_are_refused():
    ten = load_json(TEN)
    with pytest.raises(et.Refusal, match="is not a clicks file"):
        et.extend_clicks(load_json(SEVEN), ten, "task_espresso.json")
    with pytest.raises(et.Refusal, match='"spots" must be a list of spots'):
        et.extend_clicks(dict(seven_clicks(), spots=[{"part": "water_tank"}]), ten)
    # the task of the clicks itself: its id is the click page's autosave key, and stays the old task's
    with pytest.raises(et.Refusal, match='the new task has the id of the task the clicks were made for \\("espresso-basics"\\)'):
        et.extend_clicks(seven_clicks(), dict(ten, id="espresso-basics"))


def test_the_tool_writes_only_the_file_it_is_told_to_and_never_its_input(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(SEVEN, work / "task7.json")
    shutil.copy(TEN, work / "task10.json")
    (work / "clicks7.json").write_text(json.dumps(seven_clicks(), indent=1) + "\n", encoding="utf-8", newline="\n")
    before = {p.name: (sha(p), p.stat().st_mtime_ns) for p in work.iterdir()}
    repo = {p: sha(p) for p in (SEVEN, TEN)}
    listing = sorted(p.name for p in REAL.iterdir() if p.name != "__pycache__")

    def unchanged() -> bool:
        return {p.name: (sha(p), p.stat().st_mtime_ns) for p in work.iterdir() if p.name in before} == before

    # the output would overwrite its input: the clicks file, however it is spelled, or the task file
    spellings = [work / "clicks7.json", work / "sub" / ".." / "clicks7.json"]
    if os.name == "nt":  # one file under both names there
        spellings.append(work / "CLICKS7.JSON")
    for out in spellings:
        line = refused(tool(work / "clicks7.json", "--task", work / "task10.json", "--out", out, "--overwrite"))
        assert "is the clicks file it reads: name another file to write" in line
    line = refused(tool(work / "clicks7.json", "--task", work / "task10.json", "--out", work / "task10.json", "--overwrite"))
    assert "is the task file: name another file to write" in line
    assert unchanged() and sorted(p.name for p in work.iterdir()) == sorted(before)
    # refusals of the clicks and the task: one line each, nothing written
    line = refused(tool(work / "clicks7.json", "--task", work / "task7.json", "--out", work / "out" / "x.json"))
    assert 'the new task has the id of the task the clicks were made for ("espresso-basics")' in line
    line = refused(tool(work / "nope.json", "--task", work / "task10.json", "--out", work / "out" / "x.json"))
    assert line.startswith(f"extend_task: cannot read {(work / 'nope.json').as_posix()}: ")
    line = refused(tool(work / "clicks7.json", "--task", work / "clicks7.json", "--out", work / "out" / "x.json"))
    assert "task file" in line and '"format": "cw-task"' in line
    assert not (work / "out").exists() and unchanged()
    # it runs, and writes the one file (its folder is made)
    out = work / "out" / "clicks10.json"
    r = tool(work / "clicks7.json", "--task", work / "task10.json", "--out", out)
    assert r.returncode == 0 and r.stderr == "", r.stderr
    assert r.stdout.strip() == (f'{out.as_posix()}: 10 spots for task "espresso-script" from the 7 of "espresso-basics" (3 more), '
                                "8 parts and 1 hidden marks carried over")
    assert unchanged(), "the seven-step clicks and both task files are as they were, bytes and time"
    assert sorted(p.name for p in work.iterdir()) == sorted([*before, "out"]) and [p.name for p in out.parent.iterdir()] == ["clicks10.json"]
    text = out.read_text(encoding="utf-8")
    new = json.loads(text)
    assert text == json.dumps(new, indent=1, ensure_ascii=False) + "\n", "written the way the click page saves a clicks file"
    assert new == et.extend_clicks(seven_clicks(), load_json(TEN), (work / "clicks7.json").as_posix())
    assert validate_clicks(new, load_json(TEN)) == [] and validate_clicks(load_json(work / "clicks7.json"), load_json(SEVEN)) == []
    # a file that exists is kept, unless told otherwise
    first = sha(out)
    line = refused(tool(work / "clicks7.json", "--task", work / "task10.json", "--out", out))
    assert line == f"extend_task: {out.as_posix()} exists: name another file, or pass --overwrite to replace it"
    assert sha(out) == first
    out.write_text(json.dumps(dict(new, notes="an earlier run"), indent=1) + "\n", encoding="utf-8", newline="\n")
    assert tool(work / "clicks7.json", "--task", work / "task10.json", "--out", out, "--overwrite").returncode == 0
    assert sha(out) == first and unchanged()
    # from another folder, with the repository's own task files: they and the folder they are in stay as they were
    r = tool(work / "clicks7.json", "--task", TEN, "--out", "here.json", cwd=tmp_path)
    assert r.returncode == 0 and (tmp_path / "here.json").exists(), r.stderr
    assert {p: sha(p) for p in (SEVEN, TEN)} == repo
    assert sorted(p.name for p in REAL.iterdir() if p.name != "__pycache__") == listing


def test_overwrite_replaces_only_an_earlier_clicks_file_of_the_same_task_and_machine(tmp_path):
    """--overwrite is for running the script again after the steps changed. A mistyped --out must not cost hand
    work: the seven-step clicks of another machine, the seven-step task file, or anything else that is there."""
    (tmp_path / "clicks7.json").write_text(json.dumps(seven_clicks(), indent=1) + "\n", encoding="utf-8")
    (tmp_path / "other7.json").write_text(json.dumps(dict(seven_clicks(), instance="m2"), indent=1) + "\n", encoding="utf-8")
    shutil.copy(SEVEN, tmp_path / "task7.json")
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    # the ten-step clicks of the other machine, written by the script itself
    assert tool(tmp_path / "other7.json", "--task", TEN, "--out", tmp_path / "other10.json").returncode == 0
    kept = {p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()}
    for name in ("other7.json", "task7.json", "other10.json", "empty.json", "folder"):
        line = refused(tool(tmp_path / "clicks7.json", "--task", TEN, "--out", tmp_path / name, "--overwrite"))
        assert line == (f'extend_task: {(tmp_path / name).as_posix()} is not a clicks file of task "espresso-script" for "m1", so '
                        "--overwrite does not replace it: name another file, or delete that one yourself if it should go"), name
    assert {p.name: sha(p) for p in tmp_path.iterdir() if p.is_file()} == kept and list((tmp_path / "folder").iterdir()) == []
    # an earlier file of this task and machine is what it replaces
    out = tmp_path / "clicks10.json"
    assert tool(tmp_path / "clicks7.json", "--task", TEN, "--out", out).returncode == 0
    first = sha(out)
    out.write_text(json.dumps(dict(load_json(out), spots=[]), indent=1) + "\n", encoding="utf-8", newline="\n")
    assert tool(tmp_path / "clicks7.json", "--task", TEN, "--out", out, "--overwrite").returncode == 0 and sha(out) == first


def test_an_output_that_cannot_be_written_is_refused_in_one_line(tmp_path):
    (tmp_path / "clicks7.json").write_text(json.dumps(seven_clicks(), indent=1) + "\n", encoding="utf-8")
    (tmp_path / "a-file").write_text("not a folder", encoding="utf-8")
    line = refused(tool(tmp_path / "clicks7.json", "--task", TEN, "--out", tmp_path / "a-file" / "clicks10.json"))
    assert line.startswith(f"extend_task: cannot write {(tmp_path / 'a-file' / 'clicks10.json').as_posix()}: ")
    assert line.endswith(": name a file in a folder that can be written")
    assert (tmp_path / "a-file").read_text(encoding="utf-8") == "not a folder"


# ----------------------------------------------------------------------------- annotated again, on a procedural machine
@pytest.fixture(scope="module")
def seven_of_ten(tmp_path_factory):
    """The procedural machine of test_annotate.py, annotated with the first seven steps of its ten-step task (oracle
    masks), and the ten-step task under another id: the seven-step task and its clicks as the real machines have them."""
    from test_annotate import build_capture, oracle  # the helpers that fake a real capture

    root = tmp_path_factory.mktemp("extend")
    cap = build_capture(root)
    long = dict(cap["task"], id="espresso-long")
    short = dict(cap["task"], steps=cap["task"]["steps"][:7])
    clicks = dict(cap["clicks"], spots=[s for s in cap["clicks"]["spots"] if s["step"] < 7])
    inst = cap["instance"]
    annotate_instance(inst, clicks, short, masks=oracle(cap["truth"]), device="cpu", pictures=False)
    yield {"instance": inst, "short": short, "long": long, "clicks": clicks, "all_clicks": cap["clicks"], "root": root}
    shutil.rmtree(root, ignore_errors=True)


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def test_a_copy_annotated_with_the_longer_task_keeps_labels_and_shared_spots(seven_of_ten, tmp_path):
    s = seven_of_ten
    src, short, long = s["instance"], s["short"], s["long"]
    # the longer task: the seven steps, and three more on parts of theirs (as the real ten-step task has)
    parts7 = [st["part"] for st in short["steps"]]
    assert len(set(parts7)) == 7, "the procedural task's first seven steps are on seven parts"
    more = [{"text": f"Again: {short['steps'][k]['text']}", "part": parts7[k]} for k in (2, 6, 1)]
    task = dict(long, steps=short["steps"][:3] + more[:1] + short["steps"][3:] + more[1:])
    source = [0, 1, 2, 2, 3, 4, 5, 6, 6, 1]
    assert validate_clicks(s["all_clicks"], task) != [], "the ten-step clicks of the procedural task are for other steps"
    dump_json(s["clicks"], tmp_path / "clicks7.json")
    dump_json(task, tmp_path / "task10.json")
    r = tool(tmp_path / "clicks7.json", "--task", tmp_path / "task10.json", "--out", tmp_path / "clicks10.json")
    assert r.returncode == 0, r.stderr
    # annotate a copy with the new clicks: the spots, object.json and the guidance; the parts stay
    inst = tmp_path / "espresso" / "m1"
    shutil.copytree(src, inst)
    original = tree(src)
    rep = annotate_instance(inst, tmp_path / "clicks10.json", tmp_path / "task10.json", stages=("spots", "object", "guidance"),
                            masks="sam", device="cpu")  # the mask source is never asked: stage parts does not run
    assert tree(src) == original, "the seven-step instance is as it was"
    assert rep["ran"] == ["spots", "object", "guidance"] and rep["stale"] == {}, "nothing is left out of date"
    assert rep["stages"]["spots"]["counts"] == {"checked_ok": 10, "checked_bad": 0, "unchecked": 0, "no_spot": 0, "not_marked": 0}
    after = tree(inst)
    changed = sorted(k for k in set(original) | set(after) if original.get(k) != after.get(k) and not k.startswith("annotation/check/"))
    assert changed == ["annotation/clicks.json", "annotation/report.json", "annotation/task.json", "guidance.json", "object.json"]
    assert np.array_equal(np.load(inst / GT_PART_FILE), np.load(src / GT_PART_FILE))
    old, new = load_json(src / "object.json"), load_json(inst / "object.json")
    assert new["parts"] == old["parts"] and new["task"]["id"] == "espresso-long" and len(new["anchors_gt"]) == 10
    for k, a in enumerate(new["anchors_gt"]):
        was = old["anchors_gt"][source[k]]
        assert a["step"] == k and a["status"] == was["status"] == "checked_ok" and a["part"] == was["part"]
        assert a["position"] == was["position"] and a["part_id"] == was["part_id"], f"step {k + 1} is where step {source[k] + 1} was"
    # the guidance: ten anchors, named after the new task, on the same lifted pieces as before
    g_old, g_new = load_json(guidance_file(src)), load_json(guidance_file(inst))
    assert (g_new["id"], g_new["task"], len(g_new["anchors"]), len(g_new["steps"])) == ("espresso-long-m1", "espresso-long", 10, 10)
    assert g_new["partmap"] == g_old["partmap"] and len(g_old["anchors"]) == 7
    for k, a in enumerate(g_new["anchors"]):
        was = g_old["anchors"][source[k]]
        assert a["content"] == {"type": "instruction", "text": task["steps"][k]["text"], "step": k + 1}
        assert (a["part_id"], a["position"]) == (was["part_id"], was["position"])
