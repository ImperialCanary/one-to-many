"""The first-pass labeller (scripts/real/propose_spots.py): a folder of photos with rulers that an AI model works
through, and the way from its answers to a clicks file that scripts/real/annotate_instance.py reads. No AI runs
here: the answers are made from known points of a small synthetic machine (a box of Gaussians, photos of noise)."""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cwar.capture.annotate import AnnotateConfig, Frames, validate_clicks, view_angle_deg
from cwar.gs.model import GaussianCloud
from cwar.io.cameras import Camera, save_cameras
from cwar.io.ply import save_gaussians_ply

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "real" / "propose_spots.py"
LO, HI = np.array([-0.10, 0.0, -0.15]), np.array([0.10, 0.30, 0.15])  # the machine: a box standing on the table
SIZE, SCALE = (120, 160), 4  # the stored photos, and how much larger the full-resolution frames are

TASK = {
    "format": "cw-task", "version": 1, "id": "box-basics", "title": "A box with two controls",
    "steps": [{"text": "Press the front button", "part": "front_button"},
              {"text": "Lift the lid", "part": "lid"},
              {"text": "Turn the side knob", "part": "side_knob"}],
    "parts": [{"name": "front_button", "concept": "button", "label": "front button"},
              {"name": "lid", "concept": "lid", "label": "lid"},
              {"name": "side_knob", "concept": "knob", "label": "side knob"}],
    "rule": "The right spot is where the hand goes.\n- a button: the centre of its face\n- the lid: where it is gripped",
}
SPOTS = {0: [0.03, 0.20, 0.15], 1: [0.0, 0.30, 0.05], 2: [0.10, 0.15, 0.02]}  # on the front, the top, the right side


@pytest.fixture(scope="module")
def ps():
    spec = importlib.util.spec_from_file_location("propose_spots", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["propose_spots"] = mod
    spec.loader.exec_module(mod)
    return mod


def ring(n: int, up_deg: float, start_deg: float = 0.0) -> np.ndarray:
    """Unit directions of ``n`` cameras evenly round the machine, ``up_deg`` above level."""
    az, el = np.radians(start_deg + np.arange(n) * 360.0 / n), np.radians(up_deg)
    return np.stack([np.sin(az) * np.cos(el), np.full(n, np.sin(el)), np.cos(az) * np.cos(el)], 1)


def make_instance(root: Path, name: str = "m1", splat: bool = True, canonical: bool = True, bounds: bool = True) -> Path:
    """An instance folder as scripts/real/prep_instance.py leaves it, made of arrays: 16 training photos in two
    rounds (15 and 32 degrees above level), 2 held-out ones, photos of noise so that every pixel can be told,
    a splat of points on the box's faces plus faint ones far away, prep.json."""
    inst = root / "espresso" / name
    rng = np.random.default_rng(3)
    centre = (LO + HI) / 2
    dirs = np.concatenate([ring(8, 15.0), ring(8, 32.0, 22.5)])
    for split, picks in (("train", range(16)), ("heldout", (1, 9))):
        (inst / split / "rgb").mkdir(parents=True)
        cams = []
        for i in picks:
            stem = f"{(i if split == 'train' else 90 + i) * 100:05d}"
            cams.append(Camera.look_at(centre + 0.8 * dirs[i], centre, width=SIZE[0], height=SIZE[1], name=f"{stem}.png"))
            Image.fromarray(rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8)).save(inst / split / "rgb" / f"{stem}.png")
        save_cameras(inst / split / "cameras.json", cams)
    if splat:
        n = 6000
        p = LO + rng.random((n, 3)) * (HI - LO)
        axis, side = rng.integers(0, 3, n), rng.integers(0, 2, n)
        p[np.arange(n), axis] = np.where(side == 1, HI[axis], LO[axis])  # on the faces of the box
        far = np.array([0.0, 0.15, 0.0]) + 0.28 * ring(40, 5.0)  # faint Gaussians round it: not the machine
        means = np.concatenate([p, far])
        logits = np.concatenate([np.full(n, 3.0), np.full(len(far), -3.0)])
        g = GaussianCloud(means, np.full((len(means), 3), -5.0), np.tile([1.0, 0, 0, 0], (len(means), 1)), logits,
                          np.zeros((len(means), 1, 3)))
        save_gaussians_ply(inst / "splat.ply", g)
    prep = {"clip": "fake", "normalised": {"ambiguous": False} if canonical else None}
    if bounds:
        prep["bounds_m"] = [LO.tolist(), HI.tolist()]
    (inst / "prep.json").write_text(json.dumps(prep))
    return inst


@pytest.fixture(scope="module")
def instance(tmp_path_factory):
    return make_instance(tmp_path_factory.mktemp("propose"))


@pytest.fixture(scope="module")
def task_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("task") / "task.json"
    path.write_text(json.dumps(TASK), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def full_frames(instance, tmp_path_factory):
    """Full-resolution frames: every stored photo enlarged SCALE times without smoothing, so that a stored pixel
    is a block of SCALE x SCALE equal pixels."""
    folder = tmp_path_factory.mktemp("frames")
    for p in sorted((instance / "train" / "rgb").glob("*.png")):
        a = np.asarray(Image.open(p))
        Image.fromarray(a.repeat(SCALE, 0).repeat(SCALE, 1)).save(folder / p.name)
    return folder


@pytest.fixture(scope="module")
def prepared(ps, instance, task_file, full_frames, tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared") / "folder"
    key, lines = ps.prepare(instance, task_file, out, frames_4k=full_frames, views=8)
    return {"out": out, "key": key, "lines": lines}


def stored(instance: Path, frame: str) -> np.ndarray:
    return np.asarray(Image.open(instance / "train" / "rgb" / frame).convert("RGB"))


def answers_for(ps, key: dict, shift: dict | None = None) -> list[dict]:
    """Answers a careful model would give: every spot of SPOTS in the two photos that face it best, read off
    their rulers. ``shift`` moves the second point of a step by so many stored pixels."""
    out = []
    for k, X in SPOTS.items():
        seen = []
        for p in key["photos"]:
            cam = Camera.from_dict(p["camera"])
            uv, _ = cam.project(np.array([X]))
            towards = (np.asarray(cam.center) - X) / np.linalg.norm(np.asarray(cam.center) - X)
            normal = np.array([[0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0]][k])
            seen.append((float(towards @ normal), p, [int(uv[0, 0]), int(uv[0, 1])]))
        (_, p1, px1), (_, p2, px2) = sorted(seen, key=lambda t: -t[0])[:2]
        if shift and k in shift:
            px2 = [px2[0] + shift[k], px2[1]]
        a, b = ps.stored_to_cut(p1, px1), ps.stored_to_cut(p2, px2)
        out.append({"step": k + 1, "spot": {"photo": p1["id"], "x": a[0], "y": a[1]},
                    "check": {"photo": p2["id"], "x": b[0], "y": b[1]}, "confidence": 0.8, "basis": "its shape", "note": ""})
    return out


def clicks_with_parts(key: dict) -> dict:
    """A clicks file of the same machine with part clicks and a hidden mark, and spots of its own."""
    f = [p["frame"] for p in key["photos"]]
    return {"format": "cw-clicks", "version": 1, "instance": "m1", "model": "Box 3000", "task": TASK["id"],
            "frame_size": list(SIZE),
            "spots": [{"step": 0, "part": "front_button", "frame": f[0], "px": [1, 2], "check": None}],
            "parts": [{"name": n, "clicks": [{"frame": f[i], "px": [60, 80], "label": 1}, {"frame": f[i], "px": [5, 5], "label": 0}]}
                      for i, n in enumerate(("front_button", "lid", "side_knob"))],
            "hidden": [{"frame": "09100.png", "parts": ["lid"]}], "notes": "Every spot is the labeller's own click."}


# ----------------------------------------------------------------------------- the choice of photos
def test_the_photos_are_spread_round_the_machine_and_every_side_is_seen_twice(ps):
    dirs = np.concatenate([ring(40, 18.0), ring(41, 31.0, 4.0)])  # two rounds, as the real captures were walked
    chosen = ps.choose_views(dirs, 8)
    assert len(chosen) == len(set(chosen)) == 8
    assert all(c["covered"] for c in ps.side_coverage(dirs, chosen)), "front, back, both sides and the top, twice each"
    ang = np.degrees(np.arccos(np.clip(dirs[chosen] @ dirs[chosen].T, -1, 1)))
    assert ang[~np.eye(8, dtype=bool)].min() >= ps.SEP_DEG, "no two chosen photos are near each other"
    az = [ps.round_and_up(dirs[i])[0] % 360 for i in chosen]
    assert az == sorted(az), "the photos are listed in order round the machine"
    gaps = np.diff(np.concatenate([az, [az[0] + 360]]))
    assert gaps.max() <= 100, "no quarter of the round is left without a photo"
    assert chosen == ps.choose_views(dirs, 8), "the same capture gives the same photos"


def test_frames_named_to_include_are_chosen_and_frames_to_skip_never(ps):
    dirs = np.concatenate([ring(40, 18.0), ring(41, 31.0, 4.0)])
    plain = ps.choose_views(dirs, 8)
    with_two = ps.choose_views(dirs, 8, include=[3, 50])
    assert {3, 50} <= set(with_two) and len(with_two) == 8
    without = ps.choose_views(dirs, 8, skip=plain)
    assert not set(without) & set(plain) and len(without) == 8
    assert all(c["covered"] for c in ps.side_coverage(dirs, without)), "the capture has other photos of every side"
    assert sorted(ps.choose_views(dirs[:5], 8)) == [0, 1, 2, 3, 4], "fewer photos than asked for: all of them"


def test_a_side_the_capture_never_shows_twice_is_told_not_made_up(ps):
    az = np.radians(np.linspace(-80, 80, 30))  # the camera never went behind the machine, and stayed low
    dirs = np.stack([np.sin(az) * np.cos(0.2), np.full(30, np.sin(0.2)), np.cos(az) * np.cos(0.2)], 1)
    chosen = ps.choose_views(dirs, 8)
    cover = dict(zip([s[0] for s in ps.SIDES], ps.side_coverage(dirs, chosen)))
    assert cover["front"]["covered"] and cover["left side"]["covered"] and cover["right side"]["covered"]
    assert not cover["back"]["covered"] and cover["back"]["photos"] == []
    assert not cover["top"]["covered"]
    # two photos are too few for every side even where the capture has them
    two = ps.choose_views(np.concatenate([ring(40, 18.0), ring(41, 31.0, 4.0)]), 2)
    assert sum(c["covered"] for c in ps.side_coverage(np.concatenate([ring(40, 18.0), ring(41, 31.0, 4.0)]), two)) <= 1


def test_prepare_chooses_training_photos_only_and_says_which(ps, prepared, instance):
    key, lines = prepared["key"], prepared["lines"]
    train = sorted(p.name for p in (instance / "train" / "rgb").glob("*.png"))
    assert len(key["photos"]) == 8 and all(p["frame"] in train and p["split"] == "train" for p in key["photos"])
    assert [p["id"] for p in key["photos"]] == [f"p{k:02d}" for k in range(1, 9)]
    text = "\n".join(lines)
    assert all(p["frame"] in text for p in key["photos"]), "the operator is told every frame, to look at it first"
    assert "--skip" in text and "--display" in text and "person" in text
    assert text.count("is seen from two clearly different angles") == 5 and "NOT" not in text
    assert key["frame_size"] == list(SIZE) and key["instance"] == "m1" and key["canonical_frame"] is True
    assert all(deg >= 0 for _, _, deg in key["pairs"]) and len(key["pairs"]) == 28


def test_skip_and_include_reach_the_choice(ps, instance, task_file, prepared, tmp_path):
    first = [p["frame"] for p in prepared["key"]["photos"]]
    left_out = [n for n in sorted(p.name for p in (instance / "train" / "rgb").glob("*.png")) if n not in first][:2]
    key, lines = ps.prepare(instance, task_file, tmp_path / "again", views=6, skip=first[:3], include=[Path(left_out[0]).stem])
    frames = [p["frame"] for p in key["photos"]]
    assert len(frames) == 6 and not set(frames) & set(first[:3]) and left_out[0] in frames
    assert "3 left out by --skip" in lines[0]


# ----------------------------------------------------------------------------- the cut, the ruler, the way back
def test_ruler_coordinates_and_stored_pixels_go_both_ways_exactly(ps):
    for scale, box in (((4.0, 4.0), [526, 1066, 2160, 2721]), ((1.0, 1.0), [7, 9, 120, 160]), ((2.5, 2.5), [3, 4, 300, 400])):
        photo = {"scale": list(scale), "box": box, "size": [box[2] - box[0], box[3] - box[1]]}
        for x in range(0, photo["size"][0], 7):  # a ruler point is one pixel of the source image, in one stored pixel
            u, v = ps.cut_to_stored(photo, x, x % photo["size"][1])
            assert u == int((box[0] + x + 0.5) // scale[0]) and v == int((box[1] + x % photo["size"][1] + 0.5) // scale[1])
        for u in range(int(np.ceil(box[0] / scale[0])), int(box[2] / scale[0])):
            for v in (int(np.ceil(box[1] / scale[1])), int(box[3] / scale[1]) - 1):
                at = ps.stored_to_cut(photo, [u, v])
                assert at is not None and ps.cut_to_stored(photo, *at) == [u, v]
        assert ps.cut_to_stored(photo, 10.9, 20.2) == ps.cut_to_stored(photo, 10, 20), "a point is the pixel it lies in"
        assert ps.stored_to_cut(photo, [-5, 0]) is None, "a stored pixel the cut does not hold"


def test_a_ruler_point_names_the_stored_pixel_that_is_seen_there(ps, prepared, instance):
    """The photo the model looks at, the key and the stored photo agree pixel for pixel: what is at (x, y) of the
    cut is what is at cut_to_stored(x, y) of the stored photo."""
    rng = np.random.default_rng(0)
    for p in prepared["key"]["photos"]:
        assert p["source_kind"] == "full" and p["scale"] == [SCALE, SCALE]
        assert p["size"] == [p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]]
        clean = np.asarray(Image.open(prepared["out"] / p["id"] / "clean.png").convert("RGB"))
        photo = np.asarray(Image.open(prepared["out"] / p["id"] / "photo.png").convert("RGB"))
        assert clean.shape[:2] == (p["size"][1], p["size"][0])
        assert photo.shape[:2] == (p["size"][1] + ps.PAD + ps.EDGE, p["size"][0] + ps.PAD + ps.EDGE)
        img = stored(instance, p["frame"])
        cam = Camera.from_dict(p["camera"])
        inside = ps.outline_mask(ps.machine_bounds(instance)[2], cam)
        n = 0
        for x, y in zip(rng.integers(0, p["size"][0], 400), rng.integers(0, p["size"][1], 400)):
            u, v = ps.cut_to_stored(p, x, y)
            if inside[max(0, v - 1):v + 2, max(0, u - 1):u + 2].all():  # well inside the machine's outline
                assert (clean[y, x] == img[v, u]).all()
                assert np.abs(photo[y + ps.PAD, x + ps.PAD].astype(int) - img[v, u]).max() <= 80, "only the faint lines differ"
                n += 1
        assert n > 20
        assert (photo[:ps.PAD - 15, :5] == 255).all() and (photo[-ps.EDGE:, -ps.EDGE:] == 255).all(), "the border is white"


def test_the_cut_holds_the_machine_and_follows_its_bounds(ps, prepared):
    corners = np.array([[x, y, z] for x in (LO[0], HI[0]) for y in (LO[1], HI[1]) for z in (LO[2], HI[2])])
    for p in prepared["key"]["photos"]:
        uv, _ = Camera.from_dict(p["camera"]).project(corners)
        uv = uv * SCALE
        x0, y0, x1, y1 = p["box"]
        assert x0 <= uv[:, 0].min() and uv[:, 0].max() <= x1 and y0 <= uv[:, 1].min() and uv[:, 1].max() <= y1
        assert x1 - x0 < 0.8 * SIZE[0] * SCALE, "cut to the machine, not the whole photo"
    cam = Camera.from_dict(prepared["key"]["photos"][0]["camera"])
    inside_cam = Camera.look_at((LO + HI) / 2, HI, width=SIZE[0], height=SIZE[1])  # a camera inside the bounds
    assert ps.cut_box(inside_cam, LO, HI, (1.0, 1.0), SIZE) == [0, 0, *SIZE]
    assert ps.cut_box(cam, LO, HI, (1.0, 1.0), SIZE, margin=0.0)[0] >= ps.cut_box(cam, LO, HI, (1.0, 1.0), SIZE)[0]


# ----------------------------------------------------------------------------- what is hidden
def test_everything_outside_the_machines_outline_is_grey_by_default(ps, prepared, instance):
    points = ps.machine_bounds(instance)[2]
    assert len(points) == 6000, "only the opaque Gaussians draw the outline"
    for p in prepared["key"]["photos"]:
        assert p["masked"]
        cam = Camera.from_dict(p["camera"])
        inside = ps.outline_mask(points, cam)
        uv, z = cam.project(points)
        assert inside[uv[:, 1].astype(int), uv[:, 0].astype(int)].all(), "the outline holds every point of the machine"
        assert 0.03 < inside.mean() < 0.5
        clean = np.asarray(Image.open(prepared["out"] / p["id"] / "clean.png").convert("RGB"))
        grey = (clean == np.array(ps.GREY)).all(-1)
        ys, xs = np.nonzero(grey)
        back = np.array([ps.cut_to_stored(p, x, y) for x, y in zip(xs[::97], ys[::97])])
        assert not inside[back[:, 1], back[:, 0]].all() and inside[back[:, 1], back[:, 0]].mean() < 0.1
        assert 0.05 < grey.mean() < 0.9, "the surroundings are grey, the machine is not"
    text = (prepared["out"] / "instructions.md").read_text(encoding="utf-8")
    assert "Grey areas are the surroundings" in text


def test_the_switch_and_an_instance_without_a_splat_leave_the_photos_ungreyed_and_say_so(ps, instance, task_file, tmp_path):
    key, lines = ps.prepare(instance, task_file, tmp_path / "open", views=4, mask=False)
    assert not any(p["masked"] for p in key["photos"]) and any("NOT GREYED (--no-mask)" in line for line in lines)
    p = key["photos"][0]
    clean = np.asarray(Image.open(tmp_path / "open" / p["id"] / "clean.png").convert("RGB"))
    x0, y0, x1, y1 = p["box"]
    assert p["source_kind"] == "stored" and p["scale"] == [1.0, 1.0]
    assert (clean == stored(instance, p["frame"])[y0:y1, x0:x1]).all(), "the cut is the stored photo, untouched"
    assert "Grey areas" not in (tmp_path / "open" / "instructions.md").read_text(encoding="utf-8")

    bare = make_instance(tmp_path / "bare", splat=False)
    key2, lines2 = ps.prepare(bare, task_file, tmp_path / "bare-out", views=4)
    assert not any(p["masked"] for p in key2["photos"])
    assert any("NOT GREYED: the instance has no splat.ply" in line for line in lines2)
    assert [p["box"] for p in key2["photos"]] == [p["box"] for p in ps.prepare(bare, task_file, tmp_path / "b2", views=4)[0]["photos"]]
    assert np.allclose(key2["bounds"]["min"], LO) and np.allclose(key2["bounds"]["max"], HI), "the bounds of prep.json"


def test_a_display_copy_is_preferred_to_the_full_frame(ps, instance, task_file, full_frames, prepared, tmp_path):
    frame = prepared["key"]["photos"][2]["frame"]
    display = tmp_path / "display"
    display.mkdir()
    a = np.asarray(Image.open(full_frames / frame)).copy()
    a[...] = 255 - a  # a copy that differs everywhere, as a blurred one differs where it matters
    Image.fromarray(a).save(display / frame)
    key, lines = ps.prepare(instance, task_file, tmp_path / "out", frames_4k=full_frames, display=display, views=8)
    kinds = {p["frame"]: p["source_kind"] for p in key["photos"]}
    assert kinds[frame] == "display" and sorted(set(kinds.values())) == ["display", "full"]
    p = next(p for p in key["photos"] if p["frame"] == frame)
    clean = np.asarray(Image.open(tmp_path / "out" / p["id"] / "clean.png").convert("RGB"))
    shown = clean[(clean != np.array(ps.GREY)).any(-1)]
    cut = a[p["box"][1]:p["box"][3], p["box"][0]:p["box"][2]]
    assert (shown == cut[(clean != np.array(ps.GREY)).any(-1)]).all(), "the machine's pixels are the display copy's"
    assert any("the display copy" in line and frame in line for line in lines)


# ----------------------------------------------------------------------------- the folder
def test_the_folder_holds_what_a_model_needs_and_tells_it_to_stay_inside(ps, prepared):
    out, key = prepared["out"], prepared["key"]
    names = sorted(p.name for p in out.iterdir())
    assert names == ["instructions.md", "key.json"] + [p["id"] for p in key["photos"]] + ["zoom.py"]
    assert json.loads((out / "key.json").read_text(encoding="utf-8")) == json.loads(json.dumps(key))
    assert (out / "zoom.py").read_bytes() == (SCRIPT.parent / "propose_spots_zoom.py").read_bytes()
    text = (out / "instructions.md").read_text(encoding="utf-8")
    assert f"Work only inside this folder ({out.resolve().as_posix()})" in text and "outside it" in text
    for k, s in enumerate(TASK["steps"]):
        assert f"{k + 1}. {s['text']}" in text
    for line in TASK["rule"].splitlines():
        assert f"> {line}" in text, "the rule is the task file's, word for word"
    assert all(f"| {p['id']} |" in text for p in key["photos"])
    assert "TWO of the photos" in text and "clearly different angles" in text and "SAME physical point" in text
    assert "zoom.py" in text and "--mark" in text and "answers.json" in text and '"check"' in text
    assert "do not describe them" in text
    assert not any(p["frame"] in text for p in key["photos"]), "the model works with photo ids; the frames are the key's"


def test_the_instructions_allow_every_pair_of_photos_the_check_can_confirm(ps, prepared):
    """The check needs its least angle (15 degrees) at the spot, so a pair of photos that far apart everywhere on the
    machine can confirm any spot both show. The choice of photos aims at more (SEP_DEG), which is no reason to forbid
    a pair: with twelve photos round a machine the neighbours are 15 to 20 degrees apart, and a spot in a recess is
    often seen by neighbours only."""
    key = copy.deepcopy(prepared["key"])
    need = key["check"]["min_parallax_deg"]
    assert need < ps.SEP_DEG
    for pair in key["pairs"]:
        pair[2] = 40.0
    key["pairs"][0][2], key["pairs"][1][2] = need + 1.5, need - 1.5  # p01 with p02, p01 with p03
    lines = ps.instructions(key, prepared["out"], sys.executable).splitlines()
    mine = next(line for line in lines if line.startswith("- p01 with "))
    assert "p02" in mine and "p03" not in mine and "p04" in mine
    assert any(f"at least {need:.0f} degrees apart everywhere on the machine" in line for line in lines)
    key["pairs"][1][2] = need + 0.5
    text = ps.instructions(key, prepared["out"], sys.executable)
    assert "Any two of these photos" in text and "- p01 with" not in text


def test_the_command_takes_twelve_photos_when_not_told_how_many(ps, instance, task_file, tmp_path, capsys):
    """Twelve is what the blind test used. With eight, the spot a person gave the De'Longhi's water tank (a grip
    in a recess at the back) is seen in one photo only, and no second photo can confirm it."""
    out = tmp_path / "twelve"
    assert ps.main(["prepare", "--instance", str(instance), "--task", str(task_file), "--out", str(out)]) == 0
    assert "12 of the 16 training photos" in capsys.readouterr().out
    assert len(json.loads((out / "key.json").read_text(encoding="utf-8"))["photos"]) == 12


def test_the_zoom_tool_of_the_folder_keeps_the_photos_coordinates(ps, prepared):
    out = prepared["out"]
    p = prepared["key"]["photos"][0]
    x0, y0 = p["size"][0] // 4, p["size"][1] // 4
    run = subprocess.run([sys.executable, "-I", str(out / "zoom.py"), p["id"], str(x0), str(y0), str(x0 + 60), str(y0 + 80),
                          "--mark", f"{x0 + 30},{y0 + 40}"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    name = out / p["id"] / f"zoom_{x0}_{y0}_{x0 + 60}_{y0 + 80}_mark_{x0 + 30}_{y0 + 40}.png"
    assert name.is_file() and name.as_posix() in run.stdout and "4.0x" in run.stdout and "every 10 px" in run.stdout
    big = np.asarray(Image.open(name).convert("RGB"))
    assert big.shape[:2] == (80 * 4 + ps.PAD + ps.EDGE, 60 * 4 + ps.PAD + ps.EDGE)
    # the cross sits on the pixel that was named: its arms meet at PAD + (x - x0 + 0.5) * 4
    magenta = (big == np.array([255, 0, 255])).all(-1)
    ys, xs = np.nonzero(magenta)
    assert abs(xs.mean() - (ps.PAD + 30.5 * 4)) <= 1.5 and abs(ys.mean() - (ps.PAD + 40.5 * 4)) <= 1.5
    assert not magenta[ps.PAD + 162 - 6:ps.PAD + 162 + 6, ps.PAD + 122 - 6:ps.PAD + 122 + 6].any(), "the point itself stays in view"
    plain = subprocess.run([sys.executable, "-I", str(out / "zoom.py"), p["id"], "0", "0", "40", "40"], capture_output=True, text=True)
    assert plain.returncode == 0 and (out / p["id"] / "zoom_0_0_40_40.png").is_file()
    for args, word in (([p["id"], "0", "0", "5", "5"], "smaller than"), (["p99", "0", "0", "50", "50"], "no photo"),
                       (["../x", "0", "0", "50", "50"], "no photo"), ([p["id"], "0", "0", "inf", "50"], "must be numbers"),
                       ([p["id"], "nan", "0", "50", "50"], "must be numbers"),
                       ([p["id"], "0", "0", "50", "50", "--mark", "nan,5"], "--mark takes X,Y"),
                       ([p["id"], "0", "0", "50", "50", "--mark", "1e400,5"], "--mark takes X,Y")):
        bad = subprocess.run([sys.executable, "-I", str(out / "zoom.py"), *args], capture_output=True, text=True)
        assert bad.returncode == 2 and word in bad.stderr and "Traceback" not in bad.stderr, bad.stderr


# ----------------------------------------------------------------------------- import
def test_imported_answers_are_a_clicks_file_that_annotate_accepts(ps, prepared, instance):
    key = prepared["key"]
    answers = answers_for(ps, key)
    clicks_in = clicks_with_parts(key)
    before = copy.deepcopy(clicks_in)
    clicks, lines = ps.import_answers(answers, key, clicks_in, "person.json")
    assert clicks_in == before, "the clicks file that was read is not changed"
    assert validate_clicks(clicks, TASK, Frames(instance), "m1") == []
    assert list(clicks) == ["format", "version", "instance", "model", "task", "frame_size", "spots", "parts", "hidden", "notes"]
    assert (clicks["format"], clicks["version"], clicks["instance"], clicks["model"], clicks["task"]) == \
        ("cw-clicks", 1, "m1", "Box 3000", TASK["id"])
    assert clicks["parts"] == clicks_in["parts"] and clicks["hidden"] == clicks_in["hidden"]
    assert [s["step"] for s in clicks["spots"]] == [0, 1, 2], "the file counts steps from 0"
    photos = {p["id"]: p for p in key["photos"]}
    for s, a in zip(clicks["spots"], answers):
        assert set(s) == {"step", "part", "frame", "px", "check"} and set(s["check"]) == {"frame", "px"}
        assert s["part"] == TASK["steps"][s["step"]]["part"]
        for ref, given in ((s, a["spot"]), (s["check"], a["check"])):
            p = photos[given["photo"]]
            assert ref["frame"] == p["frame"] and ref["px"] == ps.cut_to_stored(p, given["x"], given["y"])
            cam = Camera.from_dict(p["camera"])
            uv, _ = cam.project(np.array([SPOTS[s["step"]]]))
            assert ref["px"] == [int(uv[0, 0]), int(uv[0, 1])], "the stored pixel under the true spot"
            assert all(isinstance(v, int) for v in ref["px"])
    assert clicks["spots"][0]["px"] != clicks_in["spots"][0]["px"], "the spots of --clicks-in are not copied"
    assert "no person has confirmed them" in clicks["notes"] and "person.json" in clicks["notes"]
    assert clicks["notes"].endswith(clicks_in["notes"])
    text = "\n".join(lines)
    assert "3 of 3 steps have a spot, 3 with a second photo" in text
    assert "CANNOT PASS" not in text and "UNCHECKED" not in text and "confidence 0.8" in text
    # and back: the answers made from the file are the answers that were given
    assert [{k: a[k] for k in ("step", "spot", "check")} for a in answers] == ps.answers_from_clicks(clicks, key)


def test_without_a_clicks_file_the_import_has_spots_only_and_says_what_annotate_does(ps, prepared, instance):
    key = prepared["key"]
    answers = answers_for(ps, key)
    answers[1] = {"step": 2, "spot": None, "check": None, "note": "this box has no lid"}
    answers[2]["note"] = "one knob for two jobs"
    del answers[2]["check"]
    clicks, lines = ps.import_answers(answers, key)
    assert clicks["parts"] == [] and clicks["hidden"] == [] and clicks["model"] == ""
    assert [s["step"] for s in clicks["spots"]] == [0, 2]
    assert clicks["spots"][1]["check"] is None and clicks["spots"][1]["note"] == "one knob for two jobs"
    assert "Step 2 (Lift the lid): the model gave no spot: this box has no lid" in clicks["notes"]
    problems = validate_clicks(clicks, TASK, Frames(instance), "m1")
    assert len(problems) == 2 and all('has a spot but no clicks under "parts"' in p for p in problems), \
        "all annotate has against the file is that its parts are not clicked"
    text = "\n".join(lines)
    assert "2 of 3 steps have a spot, 1 with a second photo" in text
    assert "checks it with --stages spots alone" in text and "refuses it for every other stage" in text
    assert "click_page.py --clicks" in text
    assert "NO SECOND PHOTO" in text and "step 2 (lid): no spot given" in text


def test_the_import_says_what_the_cameras_alone_tell_about_the_check(ps, prepared):
    key = prepared["key"]
    photos = {p["id"]: p for p in key["photos"]}
    good = answers_for(ps, key)
    a = good[0]
    cam1, cam2 = (Camera.from_dict(photos[a[k]["photo"]]["camera"]) for k in ("spot", "check"))
    px1, px2 = (ps.cut_to_stored(photos[a[k]["photo"]], a[k]["x"], a[k]["y"]) for k in ("spot", "check"))
    pred = ps.predict_check(cam1, px1, cam2, px2)
    assert pred["miss_px"] < 1.5 and pred["gap_m"] < 0.01 and pred["ahead"]
    assert abs(pred["parallax_deg"] - view_angle_deg(SPOTS[0], cam1, cam2)) < 2.0
    assert pred["parallax_deg"] >= AnnotateConfig().check_min_parallax_deg and pred["tol_px"] == 3.0
    assert ps.predict_check(cam1, px1, cam1, px1)["parallax_deg"] < 1e-6, "the same photo is no second angle"
    # a second point that is another spot: the first point's line of sight passes it by
    _, lines = ps.import_answers(answers_for(ps, key, shift={0: 9}), key)
    assert "CANNOT PASS the check" in lines[1] and "CANNOT PASS" not in lines[2]
    # two photos too close together
    near = Camera.look_at(np.asarray(cam1.center) + [0.02, 0, 0], (LO + HI) / 2, width=SIZE[0], height=SIZE[1])
    uv, _ = near.project(np.array([SPOTS[0]]))
    assert ps.predict_check(cam1, px1, near, [int(uv[0, 0]), int(uv[0, 1])])["parallax_deg"] < 5


@pytest.mark.parametrize("change, said", [
    (lambda a: a[0]["spot"].update(photo="p77"), "is not a photo of the folder"),
    (lambda a: a[0]["spot"].update(photo=["p01"]), "is not a photo of the folder"),
    (lambda a: a[0]["check"].update(photo={"id": "p01"}), "is not a photo of the folder"),
    (lambda a: a[0]["spot"].update(x=100000), "is outside"),
    (lambda a: a[0]["spot"].update(y=-1), "is outside"),
    (lambda a: a[0]["spot"].update(x="12"), "must be numbers"),
    (lambda a: a[0]["check"].update(a[0]["spot"]), "the same photo as the spot"),
    (lambda a: a[1].update(step=1), "answered twice"),
    (lambda a: a[1].update(step=0), "is not a step of the task"),
    (lambda a: a[1].update(step=4), "is not a step of the task"),
    (lambda a: a[1].update(step=True), "is not a step of the task"),
    (lambda a: a[2].update(spot=None), 'has a "check" but no "spot"'),
    (lambda a: a[2].update(spot=[1, 2]), 'must be null or {"photo", "x", "y"}'),
])
def test_answers_that_cannot_be_used_are_refused_with_what_to_do(ps, prepared, change, said):
    answers = answers_for(ps, prepared["key"])
    change(answers)
    with pytest.raises(ps.ProposeError) as e:
        ps.import_answers(answers, prepared["key"])
    assert len(e.value.problems) == 1 and said in e.value.problems[0] and "\n" not in e.value.problems[0]


def test_the_import_refuses_another_machines_files(ps, prepared):
    key = prepared["key"]
    answers = answers_for(ps, key)
    with pytest.raises(ps.ProposeError, match="one object per step"):
        ps.import_answers({"step": 1}, key)
    with pytest.raises(ps.ProposeError, match="key.json of a prepared folder"):
        ps.import_answers(answers, {"photos": []})
    with pytest.raises(ps.ProposeError, match="key.json of a prepared folder"):  # the first lines of a key, cut off
        ps.import_answers(answers, {"format": ps.KEY_FORMAT, "version": 1, "instance": "m1"})
    for field, value, said in (("instance", "m2", "for instance 'm2'"), ("task", "other", "for task 'other'"),
                               ("frame_size", [540, 960], "photos of")):
        other = clicks_with_parts(key) | {field: value}
        with pytest.raises(ps.ProposeError) as e:
            ps.import_answers(answers, key, other)
        assert said in e.value.problems[0]
    with pytest.raises(ps.ProposeError, match="not a clicks file"):
        ps.import_answers(answers, key, {"spots": []})
    # a clicks file whose own parts annotate would refuse stops the import: nothing half-right is written
    broken = clicks_with_parts(key)
    broken["parts"][0]["clicks"][0]["frame"] = "nowhere.png"
    with pytest.raises(ps.ProposeError, match="would not be read by annotate_instance.py"):
        ps.import_answers(answers, key, broken)


def test_the_import_command_writes_a_new_file_and_never_over_one(ps, prepared, tmp_path, capsys):
    key_file = prepared["out"] / "key.json"
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(answers_for(ps, prepared["key"])), encoding="utf-8")
    person = tmp_path / "person.json"
    person.write_text(json.dumps(clicks_with_parts(prepared["key"]), indent=1) + "\n", encoding="utf-8")
    before = person.read_bytes()
    out = tmp_path / "new" / "proposed.json"
    assert ps.main(["import", "--answers", str(answers), "--key", str(key_file), "--out", str(out), "--clicks-in", str(person)]) == 0
    assert "wrote" in capsys.readouterr().out
    text = out.read_bytes().decode("utf-8")
    assert text.endswith("}\n") and text.startswith('{\n "format": "cw-clicks"') and "\r" not in text, \
        "written as the click page writes it"
    assert validate_clicks(json.loads(text), TASK, None, "m1") == []
    assert person.read_bytes() == before
    written = out.read_bytes()
    for target in (out, person):
        assert ps.main(["import", "--answers", str(answers), "--key", str(key_file), "--out", str(target)]) == 2
        err = capsys.readouterr().err
        assert "exists" in err and "never written over" in err
    assert out.read_bytes() == written and person.read_bytes() == before
    assert ps.main(["import", "--answers", str(tmp_path / "none.json"), "--key", str(key_file), "--out", str(tmp_path / "x.json")]) == 2
    assert "cannot read the answers file" in capsys.readouterr().err and not (tmp_path / "x.json").exists()
    # an answers file that starts with a byte-order mark, as Windows PowerShell writes "utf8", is the same answers
    marked = tmp_path / "marked.json"
    marked.write_bytes(b"\xef\xbb\xbf" + answers.read_bytes())
    assert ps.main(["import", "--answers", str(marked), "--key", str(key_file), "--out", str(tmp_path / "m.json")]) == 0, \
        capsys.readouterr().err
    assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["spots"] == json.loads(written)["spots"]


# ----------------------------------------------------------------------------- prepare's refusals
def test_prepare_refuses_what_it_cannot_use_and_writes_nothing(ps, instance, task_file, full_frames, prepared, tmp_path, capsys):
    out = tmp_path / "out"
    frame = prepared["key"]["photos"][0]["frame"]

    def refused(said: str, **kw) -> None:
        args = {"instance": instance, "task_file": task_file, "out": out} | kw
        with pytest.raises(ps.ProposeError) as e:
            ps.prepare(**args)
        assert said in e.value.problems[0] and all("\n" not in p for p in e.value.problems), e.value.problems
        assert not out.exists() or not any(out.iterdir())

    refused("exists and is not empty", out=prepared["out"])
    refused("no train/cameras.json", instance=tmp_path)
    refused("--skip: 00042.png is not in train/rgb", skip=["00042.png"])
    refused("--include: nope is not in train/rgb", include=["nope"])
    refused("named by both --skip and --include", skip=[frame], include=[frame])
    refused("--views must be at least 2", views=1)
    names = sorted(p.name for p in (instance / "train" / "rgb").glob("*.png"))
    refused("at least two", skip=names)  # no photo is left
    refused("at least two", skip=names[1:])  # one photo is left: no spot can be given in a second one
    refused("fewer than the 3 frames of --include", views=2, include=[p["frame"] for p in prepared["key"]["photos"][:3]])
    refused("is not a folder", frames_4k=tmp_path / "missing")
    bad_task = tmp_path / "bad.json"
    bad_task.write_text(json.dumps({k: v for k, v in TASK.items() if k != "rule"}))
    refused('"rule" is missing', task_file=bad_task)
    refused("cannot read the task file", task_file=tmp_path / "no-task.json")
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    for p in prepared["key"]["photos"]:  # frames of another shape than the stored photos
        Image.new("RGB", (SIZE[0] * 4, SIZE[1] * 3)).save(wrong / p["frame"])
    refused("is not the stored photo", frames_4k=wrong, views=8)
    nothing = make_instance(tmp_path / "nothing", splat=False, bounds=False)
    refused("neither object.json nor prep.json gives the machine's bounds", instance=nothing)
    # the command prints the problems, one line each, and exits with 2
    assert ps.main(["prepare", "--instance", str(instance), "--task", str(task_file), "--out", str(out), "--skip", "00042"]) == 2
    err = capsys.readouterr().err
    assert "stopped on 1 problem(s)" in err and "--skip: 00042 is not in train/rgb" in err


def test_an_instance_whose_front_is_not_known_names_no_front(ps, task_file, tmp_path):
    inst = make_instance(tmp_path / "raw", canonical=False)
    key, lines = ps.prepare(inst, task_file, tmp_path / "out", views=4)
    text = (tmp_path / "out" / "instructions.md").read_text(encoding="utf-8")
    assert key["canonical_frame"] is False and "front" not in text.split("## The photos")[1].split("## Two photos")[0]
    assert any("not known to be canonical" in line for line in lines)
    assert ps.direction_words(40.0, 22.0, True).startswith("the front right (40 degrees round to the right of the front")
    assert ps.direction_words(-100.0, 20.0, True).startswith("the left (100 degrees round to the left")
    assert ps.direction_words(179.0, 20.0, True).startswith("the back (")


# ----------------------------------------------------------------------------- compare
def annotation(root: Path, name: str, spots: list, steps=TASK["steps"], splat: str = "abc", instance: str = "m1",
               clicks: str | None = None) -> Path:
    """An annotated instance as far as compare reads it: object.json with anchors_gt."""
    folder = root / name / "m1"
    folder.mkdir(parents=True)
    anchors = []
    for k, (st, s) in enumerate(zip(steps, spots)):
        a = {"step": k, "part": st["part"], "part_id": None, "position": None, "status": "no_spot", "why": None}
        if s is not None:
            status, pos = s
            a["status"] = status
            if status in ("checked_bad", "off_part"):
                a["clicked_position"] = pos
            else:
                a.update(position=pos, part_id=k)
        anchors.append(a)
    (folder / "object.json").write_text(json.dumps({"instance": instance, "n_gaussians": 10, "anchors_gt": anchors[::-1],
                                                    "annotation": {"digests": {"splat": splat} | ({"clicks": clicks} if clicks else {})}}))
    return folder


def test_compare_gives_the_distance_and_the_check_of_every_step(ps, tmp_path, capsys):
    a = annotation(tmp_path, "person", [("checked_ok", [0.0, 0.1, 0.2]), ("checked_ok", [0.1, 0.1, 0.1]), ("unchecked", [0, 0, 0])])
    b = annotation(tmp_path, "model", [("checked_ok", [0.0, 0.1, 0.212]), ("checked_bad", [0.1, 0.16, 0.18]), None])
    r = ps.compare(a, b)
    assert [row["step"] for row in r["rows"]] == [0, 1, 2]
    assert r["rows"][0]["distance_m"] == pytest.approx(0.012) and r["rows"][0]["unused"] == []
    assert (r["rows"][0]["a"], r["rows"][0]["b"]) == ("checked_ok", "checked_ok")
    assert r["rows"][1]["distance_m"] == pytest.approx(0.10) and r["rows"][1]["unused"] == ["b"] and r["rows"][1]["b"] == "checked_bad"
    assert r["rows"][2]["distance_m"] is None and (r["rows"][2]["a"], r["rows"][2]["b"]) == ("unchecked", "no_spot")
    assert (r["both"], r["within"], r["tol_m"]) == (1, 1, 0.03) and r["median_m"] == pytest.approx(0.012) and r["warnings"] == []
    assert r["sources"] == ["object", "object"]
    assert ps.main(["compare", "--a", str(a), "--b", str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[3].split() == ["1", "front_button", "passed", "passed", "1.2", "cm"]
    assert out[4].split()[:6] == ["2", "lid", "passed", "failed", "10.0", "cm"] and "the point of b is not used" in out[4]
    assert out[5].split() == ["3", "side_knob", "unchecked", "no", "spot", "-"]
    assert out[6] == "1 of 3 steps have a spot in both; 1 of them within 3 cm; median 1.2 cm, largest 1.2 cm"
    same = ps.compare(a, a)
    assert [row["distance_m"] for row in same["rows"]] == [0.0, 0.0, 0.0] and same["within"] == 3


def test_compare_refuses_what_is_not_two_annotations_of_one_task_and_warns_of_another_splat(ps, tmp_path, capsys):
    a = annotation(tmp_path, "person", [("checked_ok", [0, 0, 0])] * 3)
    other = annotation(tmp_path, "other", [("checked_ok", [0, 0, 0])] * 2, steps=TASK["steps"][:2])
    with pytest.raises(ps.ProposeError, match="different steps"):
        ps.compare(a, other)
    (tmp_path / "empty").mkdir()
    assert ps.main(["compare", "--a", str(a), "--b", str(tmp_path / "empty")]) == 2
    assert "not an annotated instance" in capsys.readouterr().err
    turned = annotation(tmp_path, "turned", [("checked_ok", [0, 0, 0.01])] * 3, splat="xyz")
    r = ps.compare(a, turned)
    assert len(r["warnings"]) == 1 and "different splats" in r["warnings"][0]
    assert "warning: " in ps.compare_text(r, a, turned)
    another = annotation(tmp_path, "another", [("checked_ok", [0, 0, 0])] * 3, instance="m2")
    assert ['a is the instance "m1" and b "m2"' in w for w in ps.compare(a, another)["warnings"]] == [True]


def spots_stage_only(folder: Path, spots: list, stale: bool = False, clicks: str | None = None) -> None:
    """What annotate_instance.py --stages spots leaves in annotation/: the report with the spots, and the task."""
    (folder / "annotation").mkdir(parents=True, exist_ok=True)
    recs = [{"step": k, "part": TASK["steps"][k]["part"], "position": pos, "status": status}
            for k, s in enumerate(spots) if s is not None for status, pos in [s]]
    (folder / "annotation" / "report.json").write_text(json.dumps({
        "format": "cw-annotation-report", "version": 1, "instance": folder.as_posix(),
        "digests": {"splat": "abc"} | ({"clicks": clicks} if clicks else {}),
        "stages": {"spots": {"spots": recs}}, "stale": {"object": ["stage spots ran again"]} if stale else {}}))
    (folder / "annotation" / "task.json").write_text(json.dumps(TASK))


def test_compare_reads_a_folder_on_which_only_the_spots_stage_ran(ps, tmp_path, capsys):
    a = annotation(tmp_path, "person", [("checked_ok", [0.0, 0.1, 0.2]), ("checked_ok", [0.1, 0.1, 0.1]), ("checked_ok", [0, 0, 0])])
    b = tmp_path / "copy" / "m1"
    spots_stage_only(b, [("checked_ok", [0.0, 0.1, 0.25]), ("checked_bad", [0.1, 0.1, 0.11]), None])
    r = ps.compare(a, b)
    assert r["sources"] == ["object", "spots"] and r["warnings"] == []
    assert [row["b"] for row in r["rows"]] == ["checked_ok", "checked_bad", "no_spot"]
    assert r["rows"][0]["distance_m"] == pytest.approx(0.05) and r["rows"][1]["unused"] == ["b"] and r["rows"][2]["distance_m"] is None
    assert (r["both"], r["within"]) == (1, 0)
    assert ps.main(["compare", "--a", str(a), "--b", str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "stage spots only" in out[1] and "stage spots only" not in out[0]
    # an object.json older than the spots is not read: the copy of a person's instance, spots made again
    stale = annotation(tmp_path, "stale", [("checked_ok", [0.0, 0.1, 0.2])] * 3)
    spots_stage_only(stale, [("checked_ok", [0.0, 0.1, 0.23])] * 3, stale=True)
    r = ps.compare(a, stale)
    assert r["sources"] == ["object", "spots"] and r["rows"][0]["distance_m"] == pytest.approx(0.03)
    fresh = annotation(tmp_path, "fresh", [("checked_ok", [0.0, 0.1, 0.2])] * 3)
    spots_stage_only(fresh, [("checked_ok", [0.0, 0.1, 0.23])] * 3)
    assert ps.compare(a, fresh)["sources"] == ["object", "object"], "an object.json that is current is the annotation"


def test_compare_does_not_take_an_object_file_that_came_with_a_copy_for_the_spots_made_there(ps, tmp_path):
    """A copy of a person's instance that kept object.json but not annotation/, on which stage spots then ran with a
    model's clicks: the report knows no stage object, so nothing is marked out of date, and object.json still holds
    the person's spots. Read from it, the person's spots would be compared with themselves: 0.0 cm on every step."""
    person = [("checked_ok", [0.0, 0.1, 0.2]), ("checked_ok", [0.1, 0.1, 0.1]), ("checked_ok", [0, 0, 0])]
    a = annotation(tmp_path, "person", person, clicks="the-persons-clicks")
    copy_ = annotation(tmp_path, "copy", person, clicks="the-persons-clicks")
    spots_stage_only(copy_, [("checked_ok", [0.0, 0.1, 0.24]), ("checked_bad", [0.1, 0.1, 0.1]), ("checked_ok", [0, 0.02, 0])],
                     clicks="the-models-clicks")
    r = ps.compare(a, copy_)
    assert r["sources"] == ["object", "spots"], "the spots of the copy are the model's, not those of its object.json"
    assert [row["distance_m"] for row in r["rows"]] == pytest.approx([0.04, 0.0, 0.02])
    assert [row["b"] for row in r["rows"]] == ["checked_ok", "checked_bad", "checked_ok"] and (r["both"], r["within"]) == (2, 1)
    # the same clicks in both: object.json is of those clicks and stays the annotation
    same = annotation(tmp_path, "same", person, clicks="the-persons-clicks")
    spots_stage_only(same, person, clicks="the-persons-clicks")
    assert ps.compare(a, same)["sources"] == ["object", "object"]
