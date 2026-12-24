"""The click page (scripts/real/click_page.py): the tool a person marks spots and parts with on a real machine.
The page must be self-contained, show every frame at its native size, and write exactly the clicks file; the
headless check (scripts/real/click_page_check.mjs) clicks known pixels in a real browser when Node is there."""
import base64
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "real" / "click_page.py"
CHECK = ROOT / "scripts" / "real" / "click_page_check.mjs"

TASK = {
    "format": "cw-task", "version": 1, "id": "cabinet-doors-real", "title": "Align the doors </script> & more",
    "steps": [{"text": "Open the left door", "part": "door_left"},
              {"text": "Loosen the top hinge", "part": "hinge_top"},
              {"text": "Close the right door", "part": "door_right"}],
    "parts": [{"name": "door_left", "concept": "door", "label": "left door"},
              {"name": "door_right", "concept": "door", "label": "right door"},
              {"name": "hinge_top", "concept": "hinge", "label": "top hinge"},
              {"name": "hinge_bottom", "concept": "hinge", "label": "bottom hinge"}],
    "rule": "The spot is where the hand goes. <script>alert(1)</script> Not the label; caf\u00e9 \u2028 ok.",
}


@pytest.fixture(scope="module")
def cp():
    spec = importlib.util.spec_from_file_location("click_page", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["click_page"] = mod          # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def instance(tiny_data, tmp_path_factory):
    """A capture-like instance: the training frames of the tiny reference, and a heldout/ split made of three
    copies. One copy keeps its file name, so that name exists in both splits."""
    src = Path(tiny_data["ref"]) / "train"
    inst = tmp_path_factory.mktemp("click") / "machine"
    shutil.copytree(src / "rgb", inst / "train" / "rgb")
    shutil.copy(src / "cameras.json", inst / "train" / "cameras.json")
    cams = {c["name"]: c for c in json.loads((src / "cameras.json").read_text())["cameras"]}
    held = []
    (inst / "heldout" / "rgb").mkdir(parents=True)
    for stem, new in (("train_003", "train_003"), ("train_007", "walk_a"), ("train_012", "walk_b")):
        shutil.copy(src / "rgb" / f"{stem}.png", inst / "heldout" / "rgb" / f"{new}.png")
        held.append({**cams[stem], "name": f"{new}.png"})
    (inst / "heldout" / "cameras.json").write_text(json.dumps({"format": "cw-cameras", "cameras": held}))
    return inst


@pytest.fixture(scope="module")
def task_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("task") / "task.json"
    path.write_text(json.dumps(TASK), encoding="utf-8")
    return path


def seed_clicks(size=(160, 120)):
    """Clicks as another tool would seed them: one spot per step and one click per part, no second views."""
    return {"format": "cw-clicks", "version": 1, "instance": "machine-a", "model": "Model X", "task": TASK["id"],
            "frame_size": list(size),
            "spots": [{"step": 0, "part": "door_left", "frame": "train_000.png", "px": [40, 60], "check": None},
                      {"step": 2, "part": "door_right", "frame": "train_005.png", "px": [159, 119],
                       "check": {"frame": "train_003.png", "split": "heldout", "px": [0, 0]}, "note": "from the seed"}],
            "parts": [{"name": "door_left", "concept": "door",
                       "clicks": [{"frame": "train_000.png", "px": [41, 61], "label": 1},
                                  {"frame": "train_000.png", "px": [100, 61], "label": 0}]},
                      {"name": "knob", "clicks": [{"frame": "walk_a.png", "px": [5, 6], "label": 1}]}],
            "hidden": [{"frame": "walk_b.png", "parts": ["hinge_top"]}],
            "notes": "seeded"}


def frames_of(cp, n_train, n_held, also=()):
    """Frame records without images, for the selection rules."""
    out = [cp.Frame(f"{k:05d}.png", "train", Path(f"train/rgb/{k:05d}.png")) for k in range(n_train)]
    out += [cp.Frame(f"{k + 90000:05d}.png", "heldout", Path(f"heldout/rgb/{k + 90000:05d}.png")) for k in range(n_held)]
    return out + list(also)


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


# ----------------------------------------------------------------------------- the page
def test_page_is_self_contained_and_embeds_the_frames_at_native_size(cp, instance):
    frames, _ = cp.list_frames(instance)
    chosen, warnings = cp.select_frames(frames, train_frames=4)
    assert not warnings
    clicks = seed_clicks()
    page = cp.build_page(TASK, chosen, instance="machine-a", model="Model X", clicks=clicks, jpeg_quality=0,
                         notes=["a build note"])
    assert page.isascii(), "ASCII only, so no browser can misread the encoding"

    parser = _Tags()
    parser.feed(page)
    names = [t for t, _ in parser.tags]
    assert not {"link", "iframe", "object", "embed", "base", "form", "video", "audio", "source"} & set(names)
    scripts = [a for t, a in parser.tags if t == "script"]
    assert len(scripts) == 3 and all("src" not in a for a in scripts), "two data blocks and one inline script"
    assert [a.get("id") for a in scripts[:2]] == ["cw-config", "cw-images"]
    for tag, attrs in parser.tags:
        for key in ("src", "href", "srcset", "action", "poster", "data"):
            assert key not in attrs, f"<{tag} {key}=...> in the static page"
    csp = next(a["content"] for t, a in parser.tags if t == "meta" and a.get("http-equiv") == "Content-Security-Policy")
    assert "default-src 'none'" in csp and "img-src data: blob:" in csp, "the browser itself refuses any other source"
    code = re.sub(r'(<script type="application/json" id="cw-\w+">).*?(</script>)', r"\1\2", page, flags=re.S)
    assert len(code) < 100_000 and "<script>alert(1)</script>" not in code, "the task text cannot become markup"
    for banned in ("http://", "https://", "url(", "@import", "fetch(", "XMLHttpRequest", "WebSocket", "EventSource",
                   "sendBeacon", "import(", "importScripts", ".src = '", "//cdn", "eval("):
        assert banned not in code, banned

    config, images = cp.read_page(page)
    assert config["instance"] == "machine-a" and config["model"] == "Model X"
    assert config["task"] == TASK, "the task, with its rule, unchanged"
    assert config["clicks"] == clicks, "preloaded clicks unchanged"
    assert config["frame_size"] == [160, 120] and config["notes"] == ["a build note"]
    assert config["storage_key"] == cp.storage_key("machine-a", TASK["id"]) == "cw-clicks:machine-a:cabinet-doors-real"
    assert [(f["name"], f["split"]) for f in config["frames"]] == [(f.name, f.split) for f in chosen]
    assert [f["split"] for f in config["frames"]] == ["train"] * 4 + ["heldout"] * 3
    assert {f["name"] for f in config["frames"] if f["ambiguous"]} <= {"train_003.png"}
    held = dict(config["frames"][4])
    cam = held.pop("cam")
    assert held == {"name": "train_003.png", "split": "heldout", "width": 160, "height": 120, "ambiguous": True}
    assert [len(cam[k]) for k in ("f", "r", "c")] == [4, 9, 3] and all("cam" in f for f in config["frames"]), \
        "each photo's camera, for the angle under the thumbnails and the line of the second-angle click"
    assert len(config["center"]) == 3 and config["min_check_deg"] == cp.CHECK_MIN_DEG
    assert config["check_tol_px"] == cp.check_tolerance_px((160, 120)) == 3.0, "the floor of the reader's tolerance"
    assert len(images) == len(chosen)
    for f, meta, uris in zip(chosen, config["frames"], images):
        head, _, data = uris["image"].partition(",")
        assert head == "data:image/png;base64"
        shown = Image.open(io.BytesIO(base64.b64decode(data)))
        source = Image.open(f.path).convert("RGB")
        assert shown.size == source.size == (meta["width"], meta["height"])
        assert np.array_equal(np.asarray(shown.convert("RGB")), np.asarray(source)), "quality 0 is lossless"
        thumb = Image.open(io.BytesIO(base64.b64decode(uris["thumb"].partition(",")[2])))
        assert thumb.size[1] == cp.THUMB_HEIGHT


def test_jpeg_frames_keep_the_native_pixel_grid(cp, instance):
    frames, _ = cp.list_frames(instance, ["train"])
    page = cp.build_page(TASK, frames[:2], instance="m")
    config, images = cp.read_page(page)
    assert config["clicks"] is None and config["model"] == ""
    for f, uris in zip(frames[:2], images):
        assert uris["image"].startswith("data:image/jpeg;base64,")
        shown = Image.open(io.BytesIO(base64.b64decode(uris["image"].partition(",")[2])))
        source = np.asarray(Image.open(f.path).convert("RGB")).astype(int)
        assert shown.size == (160, 120)
        assert np.abs(np.asarray(shown.convert("RGB")).astype(int) - source).mean() < 6, "same picture, re-encoded"


def test_build_page_refuses_what_would_make_clicks_wrong(cp, instance, tmp_path):
    frames, _ = cp.list_frames(instance, ["train"])
    with pytest.raises(ValueError, match="no frames"):
        cp.build_page(TASK, [], instance="m")
    with pytest.raises(ValueError, match="not a task file"):
        cp.build_page({**TASK, "format": "other"}, frames[:1], instance="m")
    with pytest.raises(ValueError, match="no steps"):
        cp.build_page({**TASK, "steps": []}, frames[:1], instance="m")
    # a frame of another size: one frame_size cannot describe both
    small = tmp_path / "small.png"
    Image.new("RGB", (80, 60)).save(small)
    with pytest.raises(ValueError, match="different sizes"):
        cp.build_page(TASK, [frames[0], cp.Frame("small.png", "train", small)], instance="m")
    # an image that is not the size its camera says: its pixels are not the camera's
    with pytest.raises(ValueError, match="camera"):
        cp.build_page(TASK, [cp.Frame("small.png", "train", small, camera_size=(160, 120))], instance="m")
    with pytest.raises(ValueError, match="another|task"):
        cp.build_page(TASK, frames[:1], instance="m", clicks={**seed_clicks(), "task": "espresso"})
    with pytest.raises(ValueError, match="540 x 960"):
        cp.build_page(TASK, frames[:1], instance="m", clicks={**seed_clicks(), "frame_size": [540, 960]})
    with pytest.raises(ValueError, match="not a clicks file"):
        cp.build_page(TASK, frames[:1], instance="m", clicks={"spots": []})


def test_check_clicks_lists_the_entries_the_page_will_skip(cp):
    good = seed_clicks()
    assert cp.check_clicks(good, TASK, (160, 120)) == []
    assert cp.clicks_frames(good) == ["train_000.png", "train_005.png", "heldout/train_003.png", "walk_a.png", "walk_b.png"]
    bad = seed_clicks()
    bad["spots"][0]["px"] = [160, 0]                       # one past the last column
    bad["spots"][1]["step"] = 3                            # the task has three steps
    bad["spots"].append({"step": 0, "part": "door_right", "frame": "a.png", "px": [1, 1.5]})
    bad["parts"][0]["clicks"][0]["label"] = 2
    bad["hidden"].append({"frame": "x.png"})
    problems = cp.check_clicks(bad, TASK, (160, 120))
    assert len(problems) == 7, problems
    text = " | ".join(problems)
    for needle in ("spots[0]", "spots[1]: step 3", "spots[2]: a second spot", "'door_right'", "parts[0] (door_left).clicks[0]",
                   "hidden[1]"):
        assert needle in text, needle
    assert cp.check_clicks(bad, TASK) != [] and "spots[0]" not in " ".join(cp.check_clicks(bad, TASK)), \
        "without a frame size a pixel cannot be out of range"


# ----------------------------------------------------------------------------- which frames
def test_spread_and_natural_order(cp):
    assert cp.spread(100, 12) == [0, 9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99]
    assert cp.spread(5, 12) == [0, 1, 2, 3, 4] and cp.spread(7, 1) == [3] and cp.spread(7, 0) == [] and cp.spread(0, 3) == []
    assert cp.spread(3, 2) == [0, 2]
    assert sorted(["10.png", "9.png", "a2.png", "a10.png", "100.png"], key=cp.natural_key) == \
        ["9.png", "10.png", "100.png", "a2.png", "a10.png"]


def test_default_selection_spreads_training_frames_and_takes_every_heldout_frame(cp):
    frames = frames_of(cp, 100, 5)
    chosen, warnings = cp.select_frames(frames)
    assert warnings == []
    assert [f.name for f in chosen if f.split == "train"] == [f"{k:05d}.png" for k in cp.spread(100, 12)]
    assert [f.name for f in chosen if f.split == "heldout"] == [f"{k + 90000:05d}.png" for k in range(5)]
    assert [f.split for f in chosen] == ["train"] * 12 + ["heldout"] * 5, "train first, each split in capture order"
    few, warnings = cp.select_frames(frames_of(cp, 3, 0))
    assert len(few) == 3 and warnings == []
    none, _ = cp.select_frames(frames, train_frames=0)
    assert [f.split for f in none] == ["heldout"] * 5


def test_the_cap_thins_heldout_frames_first_and_says_what_was_left_out(cp):
    frames = frames_of(cp, 100, 30)
    chosen, warnings = cp.select_frames(frames)                  # 12 + 30 > 40
    assert len(chosen) == 40 and sum(f.split == "train" for f in chosen) == 12
    kept = {f.name for f in chosen}
    left = [f.name for f in frames if f.split == "heldout" and f.name not in kept]
    assert len(left) == 2 and len(warnings) == 1
    assert "--max-frames 40" in warnings[0] and "2 held-out frame(s)" in warnings[0]
    assert all(name in warnings[0] for name in left), "the warning names every frame that was left out"
    assert "90000.png" in kept and "90029.png" in kept, "the thinning keeps both ends"

    chosen, warnings = cp.select_frames(frames, max_frames=8)
    assert [f.split for f in chosen] == ["train"] * 8, "under a tight cap the frames for spots and parts come first"
    assert "30 held-out frame(s)" in warnings[0] and "4 training frame(s)" in warnings[0] and "more)" in warnings[0]

    chosen, warnings = cp.select_frames(frames, max_frames=2, named=["00050", "90003.png", "90004.png"])
    assert [f.name for f in chosen] == ["00050.png", "90003.png", "90004.png"], "named frames are never dropped"
    assert any("named frames alone exceed" in w for w in warnings)


def test_named_frames_are_added_by_file_name_stem_or_split(cp):
    twin = cp.Frame("00007.png", "heldout", Path("heldout/rgb/00007.png"), ambiguous=True)
    frames = frames_of(cp, 100, 4, also=[twin])
    chosen, warnings = cp.select_frames(frames, named=["00050.png", "00051", "heldout/00007.png"])
    names = [(f.split, f.name) for f in chosen]
    assert ("train", "00050.png") in names and ("train", "00051.png") in names and ("heldout", "00007.png") in names
    assert sum(s == "train" for s, _ in names) == 12, "a named training frame counts toward --train-frames"
    assert warnings == [] and chosen == sorted(chosen, key=lambda f: (cp.SPLITS.index(f.split), cp.natural_key(f.name)))
    assert cp.find_frame(frames, "00007.png").split == "train", "a bare name is the training frame, as readers resolve it"
    assert cp.find_frame(frames, "heldout/00007").split == "heldout"
    assert cp.find_frame(frames, " 90001 ").name == "90001.png"
    for bad in ("12345.png", "heldout/00050.png", "test/00050.png"):
        with pytest.raises(ValueError, match="not found|unknown split"):
            cp.select_frames(frames, named=[bad])
    with pytest.raises(ValueError, match="12345.png"):
        cp.find_frame(frames, "12345.png")


def test_frames_are_listed_from_the_instance(cp, instance, tmp_path):
    frames, notes = cp.list_frames(instance)
    assert notes == []
    assert [f.name for f in frames if f.split == "train"] == [f"train_{k:03d}.png" for k in range(16)]
    assert [f.name for f in frames if f.split == "heldout"] == ["train_003.png", "walk_a.png", "walk_b.png"]
    assert {f.key for f in frames if f.ambiguous} == {"train/train_003.png", "heldout/train_003.png"}
    assert all(f.camera_size == (160, 120) and f.path.is_file() for f in frames)
    only_held, _ = cp.list_frames(instance, ["heldout"])
    assert only_held[0].ambiguous, "the name is ambiguous for readers of the file even when the page shows one split"

    # an image without a camera cannot be used; a split without cameras.json lists everything, with a note
    partial = tmp_path / "partial"
    shutil.copytree(instance / "train", partial / "train")
    Image.new("RGB", (160, 120)).save(partial / "train" / "rgb" / "extra.png")
    frames, notes = cp.list_frames(partial)
    assert "extra.png" not in {f.name for f in frames} and len(frames) == 16
    assert any("without a camera" in n for n in notes) and any("no heldout/" in n for n in notes)
    (partial / "train" / "cameras.json").unlink()
    frames, notes = cp.list_frames(partial, ["train"])
    assert len(frames) == 17 and any("cameras.json is missing" in n for n in notes)
    with pytest.raises(ValueError, match="unknown split"):
        cp.list_frames(instance, ["train", "test"])

    empty = tmp_path / "empty"
    (empty / "train" / "rgb").mkdir(parents=True)
    frames, notes = cp.list_frames(empty)
    assert frames == []
    with pytest.raises(ValueError, match="no frames"):
        cp.select_frames(frames)


def test_the_page_predicts_the_second_view_check_of_the_reader(cp):
    from cwar.capture.annotate import AnnotateConfig
    cfg = AnnotateConfig()
    assert cfg.check_tol_px is None, "the reader's tolerance is the fraction of the longer side that the page uses"
    assert (cp.CHECK_MIN_DEG, cp.CHECK_TOL_FRAC, cp.CHECK_TOL_MIN_PX) == (cfg.check_min_parallax_deg, cfg.check_tol_frac,
                                                                         cfg.check_tol_min_px)
    assert cp.check_tolerance_px((540, 960)) == 12.0

    def frame(name, rows, centre):
        t = [-sum(rows[i][j] * centre[j] for j in range(3)) for i in range(3)]   # t = -R C
        w2c = [list(rows[i]) + [t[i]] for i in range(3)] + [[0, 0, 0, 1]]
        pose = cp._pose({"fx": 500, "fy": 500, "cx": 270, "cy": 480, "w2c": w2c})
        assert pose[13:16] == pytest.approx(centre), "the camera centre is -R^T t"
        return cp.Frame(name, "train", Path(name), pose=pose)

    # two cameras whose optical axes (the third row of world-to-camera) cross at (0.2, 0, 0.3)
    front = frame("a.png", [(1, 0, 0), (0, 1, 0), (0, 0, 1)], (0.2, 0, -1))      # looks along +z
    side = frame("b.png", [(0, 0, 1), (0, 1, 0), (-1, 0, 0)], (1.5, 0, 0.3))     # looks along -x
    assert cp.look_centre([front, side]) == pytest.approx([0.2, 0, 0.3], abs=1e-6)
    assert cp.look_centre([front]) is None and cp.look_centre([front, frame("c.png", [(1, 0, 0), (0, 1, 0), (0, 0, 1)], (0.5, 0, -1))]) is None, \
        "one camera, or parallel axes, give no centre"
    assert cp._pose({"fx": 1, "fy": 1, "cx": 0, "cy": 0}) is None, "no w2c: no pose, and the page shows no angles"


# ----------------------------------------------------------------------------- the command line
def test_command_line_builds_a_page_and_reports(cp, instance, task_file, tmp_path, capsys):
    out = tmp_path / "pages" / "page.html"
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps(seed_clicks()))
    code = cp.main([str(instance), "--task", str(task_file), "--out", str(out), "--train-frames", "4", "--max-frames", "6",
                    "--frames", "train_009,heldout/walk_b.png", "--clicks", str(seeds), "--jpeg-quality", "0"])
    printed = capsys.readouterr()
    assert code == 0, printed.err
    config, images = cp.read_page(out.read_text(encoding="utf-8"))
    names = [(f["split"], f["name"]) for f in config["frames"]]
    for needed in (("train", "train_009.png"), ("heldout", "walk_b.png"), ("train", "train_000.png"), ("train", "train_005.png"),
                   ("heldout", "train_003.png"), ("heldout", "walk_a.png")):
        assert needed in names, f"{needed} is named by --frames or used by --clicks"
    assert len(names) == 6 and len(images) == 6, "three named training frames, one more to make four, cut by the cap"
    assert config["instance"] == "machine-a" and config["model"] == "Model X", "taken from the clicks file"
    assert config["clicks"] == seed_clicks()
    assert "6 frames" in printed.out and "160 x 120" in printed.out
    assert "warning: --max-frames 6: left out 1 training frame(s): train_008.png" in printed.out
    assert "warning: the clicks file will name the instance 'machine-a', but the folder is 'machine'" in printed.out, \
        "the reader compares the name with the folder's"
    assert not any("--" in n for n in config["notes"]), "the page's notes are for the person who labels: no options"
    assert any('"machine-a"' in n and '"machine"' in n and "refused" in n for n in config["notes"]), \
        "the page says that its clicks file would be refused"

    # names: --instance and --model win; without them and without clicks the folder name is used
    plain = tmp_path / "plain.html"
    assert cp.main([str(instance), "--task", str(task_file), "--out", str(plain), "--splits", "train",
                    "--train-frames", "2"]) == 0
    config, _ = cp.read_page(plain.read_text(encoding="utf-8"))
    assert config["instance"] == "machine" and config["model"] == "" and len(config["frames"]) == 2
    assert "warning" not in capsys.readouterr().out and config["notes"] == []
    assert cp.main([str(instance), "--task", str(task_file), "--out", str(plain), "--instance", "hb-2", "--model", "HB 40792",
                    "--clicks", str(seeds), "--train-frames", "1"]) == 0
    config, _ = cp.read_page(plain.read_text(encoding="utf-8"))
    assert (config["instance"], config["model"]) == ("hb-2", "HB 40792")
    capsys.readouterr()

    # test photos that the cap leaves out: the page says that hidden parts cannot be marked on them
    capped = tmp_path / "capped.html"
    assert cp.main([str(instance), "--task", str(task_file), "--out", str(capped), "--train-frames", "2", "--max-frames", "3"]) == 0
    config, _ = cp.read_page(capped.read_text(encoding="utf-8"))
    shown = {Path(f["name"]).stem for f in config["frames"] if f["split"] == "heldout"}
    out = [s for s in ("train_003", "walk_a", "walk_b") if s not in shown]
    assert len(out) == 2 and config["notes"] == [f"2 test photos are not on this page ({', '.join(out)}): parts taken out or "
                                                 "covered in them cannot be marked here."]
    assert "warning: --max-frames 3: left out 2 held-out frame(s)" in capsys.readouterr().out


def test_command_line_errors_leave_no_page(cp, instance, task_file, tmp_path, capsys):
    out = tmp_path / "page.html"
    base = [str(instance), "--task", str(task_file), "--out", str(out)]
    other_task = tmp_path / "other.json"
    other_task.write_text(json.dumps({**seed_clicks(), "task": "espresso-shot"}))
    empty = tmp_path / "empty"
    (empty / "heldout").mkdir(parents=True)
    wrong_size = tmp_path / "wrong"
    shutil.copytree(instance / "train", wrong_size / "train")
    Image.new("RGB", (80, 60)).save(wrong_size / "train" / "rgb" / "train_000.png")
    cases = [(base + ["--frames", "nope.png"], "nope.png"),
             (base + ["--clicks", str(other_task)], "espresso-shot"),
             (base + ["--splits", "train,test"], "unknown split"),
             (base + ["--jpeg-quality", "200"], "--jpeg-quality"),
             ([str(empty), "--task", str(task_file), "--out", str(out)], "no frames"),
             ([str(tmp_path / "missing"), "--task", str(task_file), "--out", str(out)], "not a folder"),
             ([str(wrong_size), "--task", str(task_file), "--out", str(out)], "camera"),
             ([str(instance), "--task", str(tmp_path / "no-task.json"), "--out", str(out)], "no-task.json")]
    for argv, needle in cases:
        assert cp.main(argv) == 2, argv
        assert needle in capsys.readouterr().err, needle
        assert not out.exists()
    # a clicks file that names a frame the instance does not have still builds: the clicks are kept, with a warning
    seeds = seed_clicks()
    seeds["parts"][1]["clicks"][0]["frame"] = "gone.png"
    seeds["spots"][0]["px"] = [999, 0]
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps(seeds))
    assert cp.main(base + ["--clicks", str(path), "--train-frames", "2"]) == 0
    printed = capsys.readouterr().out
    assert "gone.png" in printed and "spots[0]" in printed and "skips this entry" in printed
    assert cp.read_page(out.read_text(encoding="utf-8"))[0]["clicks"] == seeds


# ----------------------------------------------------------------------------- in a real browser
# The pixels click_page_check.mjs clicks, as fractions of the frame (its FR table).
FR = {"spot0": (0.30, 0.40), "spot0moved": (0.31, 0.42), "check0": (0.52, 0.47), "spotLast": (0.75, 0.20),
      "partA1": (0.40, 0.60), "partA0": (0.60, 0.30), "partB0": (0.20, 0.80), "partB1": (0.45, 0.55),
      "part2A": (0.10, 0.90), "part3": (0.35, 0.25)}


def expected_export(config: dict) -> dict:
    """The clicks file the headless check must end with, derived here from the page's configuration alone."""
    w, h = config["frame_size"]
    steps, frames = config["task"]["steps"], config["frames"]
    defs: list[dict] = []
    for p in [*config["task"].get("parts", []), *({"name": s["part"]} for s in steps)]:
        if all(d["name"] != p["name"] for d in defs):
            defs.append({"name": p["name"], "concept": p.get("concept", "")})

    def at(key):
        return [min(w - 1, math.floor(w * FR[key][0])), min(h - 1, math.floor(h * FR[key][1]))]

    def ref(i):
        return {"frame": frames[i]["name"], **({"split": frames[i]["split"]} if frames[i]["ambiguous"] else {})}

    def part(d, clicks):
        return {"name": d["name"], **({"concept": d["concept"]} if d["concept"] else {}), "clicks": clicks}

    a, b = 0, 1
    held = next((i for i, f in enumerate(frames) if f["split"] == "heldout"), -1)
    spots = [{"step": 0, "part": steps[0]["part"], **ref(a), "px": at("spot0moved"),
              "check": {**ref(b), "px": at("check0")}, "note": "note of the check"}]
    if len(steps) >= 2:
        spots.append({"step": 1, "part": steps[1]["part"], **ref(a), "px": [0, 0],
                      "check": {**ref(b), "px": [w - 1, h - 1]}})
    if len(steps) >= 3:
        spots.append({"step": len(steps) - 1, "part": steps[-1]["part"], **ref(b), "px": at("spotLast"), "check": None})
    parts = [part(defs[0], [{**ref(a), "px": at("partA1"), "label": 1}, {**ref(a), "px": at("partA0"), "label": 0},
                            {**ref(b), "px": at("partB0"), "label": 0}, {**ref(b), "px": at("partB1"), "label": 1}])]
    if len(defs) >= 2:
        parts.append(part(defs[1], [{**ref(a), "px": at("part2A"), "label": 1}, {**ref(b), "px": [w - 1, 0], "label": 1}]))
    # every other part with a spot gets one click, because the reader refuses a spot on a part without clicks
    more = [n for n in dict.fromkeys(s["part"] for s in spots) if all(p["name"] != n for p in parts)]
    for j, name in enumerate(more):
        px = [min(w - 1, at("part3")[0] + j), at("part3")[1]]
        parts.append(part(next(d for d in defs if d["name"] == name), [{**ref(a), "px": px, "label": 1}]))
    hidden = [{**ref(held), "parts": [defs[0]["name"]]}] if held > 1 else []
    return {"format": "cw-clicks", "version": 1, "instance": config["instance"], "model": config["model"],
            "task": config["task"]["id"], "frame_size": [w, h], "spots": spots, "parts": parts, "hidden": hidden,
            "notes": "checked by click_page_check"}


def run_check(page: Path, expected: Path, *extra: str) -> str:
    node = os.environ.get("CWAR_NODE") or shutil.which("node")
    if not node or not Path(node).exists():
        pytest.skip("Node is not available (set CWAR_NODE or put node on the PATH)")
    saved = page.with_suffix(".export.json")
    done = subprocess.run([node, str(CHECK), str(page), str(expected), "--save", str(saved),
                           "--save-partial", str(page.with_suffix(".partial.json")), *extra],
                          capture_output=True, text=True, timeout=420)
    if done.returncode == 3:
        pytest.skip("Playwright or its browser is not available: " + done.stderr.strip())
    assert done.returncode == 0, done.stdout + done.stderr
    assert "checks passed" in done.stdout and "FAIL" not in done.stdout
    assert json.loads(saved.read_text(encoding="utf-8")) == json.loads(expected.read_text(encoding="utf-8")), \
        "the file the browser downloaded is the file computed here"
    return done.stdout


def test_headless_check_on_the_tiny_reference_with_preloaded_clicks(cp, instance, tmp_path):
    """Clicks in a real browser, on a page that starts from seeded clicks. The first held-out frame has a file
    name that also exists in train/, so its entries must carry "split"."""
    frames, _ = cp.list_frames(instance)
    chosen, _ = cp.select_frames(frames, train_frames=5)
    page = tmp_path / "page.html"
    page.write_text(cp.build_page(TASK, chosen, instance="machine-a", model="Model X", clicks=seed_clicks()),
                    encoding="utf-8", newline="\n")
    config, _ = cp.read_page(page.read_text(encoding="utf-8"))
    expected = expected_export(config)
    assert expected["hidden"] == [{"frame": "train_003.png", "split": "heldout", "parts": ["door_left"]}]
    assert all("split" not in s for s in expected["spots"]), "frames with a unique name are written without a split"
    assert [p["name"] for p in expected["parts"]] == ["door_left", "door_right", "hinge_top"], "every part with a spot"
    path = tmp_path / "expected.json"
    path.write_text(json.dumps(expected))
    out = run_check(page, path)
    assert "device scale factor 1.5" in out
    # this page's second-angle click is too far round: the status shows that trouble, not the depth note
    assert "second-angle click: the page predicts it fails, so the trouble is shown and no depth note" in out, out
    for needle in ("a click on a squeezed canvas", "typed just before leaving", "refused by the reader",
                   "listed twice under", "hidden in a training frame", "angle words: too close, just, good up to 45",
                   "the guide says the depth is checked only by annotate_instance.py",
                   "after a second-angle click, the status and the next step say that only annotate_instance.py"):
        assert needle in CHECK.read_text(encoding="utf-8"), f"the check no longer covers: {needle}"

    # The other end of the clicks file: what the browser downloaded is what the reader of track H accepts,
    # and what the page says the reader refuses in an unfinished file is what the reader refuses.
    from cwar.capture.annotate import Frames, validate_clicks
    photos = Frames(instance)
    exported = json.loads(page.with_suffix(".export.json").read_text(encoding="utf-8"))
    assert validate_clicks(exported, TASK, photos, "machine-a") == []
    assert validate_clicks(exported, TASK, photos, "machine") != [], "the reader checks the instance name"
    partial = json.loads(page.with_suffix(".partial.json").read_text(encoding="utf-8"))
    assert partial["clicks"]["parts"] == [] and len(partial["clicks"]["spots"]) == 3
    problems = validate_clicks(partial["clicks"], TASK, photos, "machine-a")
    assert len(problems) == len(partial["refusals"]) == 3, (problems, partial["refusals"])
    labels = {p["name"]: p["label"] for p in TASK["parts"]}   # the page names a part by the label a person reads
    for name in ("door_left", "hinge_top", "door_right"):
        assert any(f'part "{name}" has a spot but no clicks' in t for t in problems)
        assert any(t.startswith(f"The {labels[name]} has a spot but no clicks") for t in partial["refusals"])


def test_headless_check_at_the_size_of_the_real_frames(cp, tmp_path):
    """540 x 960 frames whose colour encodes the pixel, embedded lossless: the check compares the colour shown
    under the pointer with the frame's own pixel, at a zoom below one screen pixel per frame pixel and above."""
    u, v = np.meshgrid(np.arange(540), np.arange(960))
    inst = tmp_path / "machine"
    for split, names in (("train", ["05000.png", "05037.png", "05074.png"]), ("heldout", ["09000.png"])):
        (inst / split / "rgb").mkdir(parents=True)
        cams = []
        for k, name in enumerate(names):
            img = np.stack([u % 256, v % 256, (u >> 8) + ((v >> 8) << 4) + 64 * k], -1).astype(np.uint8)
            Image.fromarray(img).save(inst / split / "rgb" / name)
            cams.append({"name": name, "width": 540, "height": 960})
        (inst / split / "cameras.json").write_text(json.dumps({"format": "cw-cameras", "cameras": cams}))
    frames, notes = cp.list_frames(inst)
    assert notes == [] and not any(f.ambiguous for f in frames)
    page = tmp_path / "page.html"
    page.write_text(cp.build_page(TASK, frames, instance="machine", jpeg_quality=0), encoding="utf-8", newline="\n")
    config, _ = cp.read_page(page.read_text(encoding="utf-8"))
    expected = expected_export(config)
    assert expected["spots"][1]["check"]["px"] == [539, 959] and expected["hidden"][0]["frame"] == "09000.png"
    path = tmp_path / "expected.json"
    path.write_text(json.dumps(expected))
    out = run_check(page, path, "--dsf", "1.25")
    assert "second-angle click: the depth note is shown in the status and the next step" in out, out
    exact = re.search(r"(\d+) checked against the frame's exact colour, (\d+) of them on a pixel that differs", out)
    assert exact and int(exact.group(1)) >= 5 and int(exact.group(2)) >= 4, out
