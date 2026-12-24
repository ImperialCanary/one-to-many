"""Rebuilding a capture's work folder from the video and the committed exports (cwar.capture.rebuild).

The project's environment has neither OpenCV nor pycolmap, so most tests here replace the five functions that
touch them with numpy stand-ins (a "video" is an .npy stack of frames, the model is read back by the small parser
below). The tests at the end use the real decoder and the real pycolmap and are skipped without them; they take
nothing but `tmp_path`, so that a plain script can call them in the environment that has both.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cwar.capture import rebuild as rb
from cwar.capture import sfm

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "real" / "rebuild_work.py"
WH = (240, 400)  # portrait, as a phone capture
PRM = [600.0, 120.0, 200.0, 0.02]  # SIMPLE_RADIAL f, cx, cy, k
WINDOW = 5


# ----------------------------------------------------------------------------- a made-up capture
def rot(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def render(pts: np.ndarray, cols: np.ndarray, w2c: np.ndarray, seed: int) -> np.ndarray:
    """RGB image: each point a 3 x 3 block of its colour at the pixel `colour_error` looks at, on grey noise."""
    f, cx, cy, k = PRM
    img = np.random.default_rng(seed).integers(100, 140, (WH[1], WH[0], 3)).astype(np.uint8)
    X = pts @ w2c[:3, :3].T + w2c[:3, 3]
    x, y = X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]
    d = 1 + k * (x * x + y * y)
    u, v = np.floor(f * x * d + cx).astype(int), np.floor(f * y * d + cy).astype(int)
    for ui, vi, c in zip(u, v, cols):
        if 1 <= ui < WH[0] - 1 and 1 <= vi < WH[1] - 1:
            img[vi - 1:vi + 2, ui - 1:ui + 2] = c
    return img


def blur(img: np.ndarray) -> np.ndarray:
    """5 x 5 box blur: what a frame that was not the sharpest of its window looks like."""
    p = np.pad(img.astype(np.float64), ((2, 2), (2, 2), (0, 0)), mode="edge")
    out = sum(p[dy:dy + img.shape[0], dx:dx + img.shape[1]] for dy in range(5) for dx in range(5)) / 25
    return out.astype(np.uint8)


def make_scene(n: int = 24, seed: int = 0, moving: bool = True) -> dict:
    """`n` cameras on an arc around a ball of coloured points; one sharp frame per window of the video."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(1500, 3))
    pts = 0.45 * pts / np.linalg.norm(pts, axis=1, keepdims=True) * rng.uniform(0.3, 1.0, (1500, 1)) ** (1 / 3)
    cols = rng.integers(0, 256, (1500, 3))
    w2c = np.zeros((n, 4, 4))
    for i in range(n):
        R = rot([0.1, 1.0, 0.05], np.radians(6.0 * i if moving else 0.0)) @ rot([1, 0, 0], 0.2)
        w2c[i, :3, :3], w2c[i, :3, 3], w2c[i, 3, 3] = R, [0.02, -0.03, 3.0], 1
    w2c = np.round(w2c, 7)  # as export_cameras
    offsets = rng.integers(1, WINDOW, n)
    indices = [int(w * WINDOW + o) for w, o in enumerate(offsets)]
    return {"pts": pts.astype(np.float32).astype(np.float64), "cols": cols, "w2c": w2c, "indices": indices,
            "names": [f"{k:05d}.jpg" for k in indices]}


def video_frames(scene: dict) -> np.ndarray:
    """[T, H, W, 3] BGR: in window w, the frame at the registered index is the sharp render of pose w."""
    n = len(scene["indices"])
    out = np.zeros((n * WINDOW, WH[1], WH[0], 3), np.uint8)
    rng = np.random.default_rng(7)
    for w in range(n):
        sharp = render(scene["pts"], scene["cols"], scene["w2c"][w], seed=w)[:, :, ::-1]
        soft = blur(sharp)
        for j in range(WINDOW):
            k = w * WINDOW + j
            out[k] = sharp if k == scene["indices"][w] else np.clip(soft.astype(int) + rng.integers(-2, 3, soft.shape), 0, 255)
    return out


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> int:
    """Through the real `export_points_ply`, fed with what it reads from a reconstruction."""
    rec = SimpleNamespace(points3D={i + 1: SimpleNamespace(xyz=p, color=c) for i, (p, c) in enumerate(zip(pts, cols))})
    return sfm.export_points_ply(rec, path)


def write_capture(root: Path, scene: dict, video_bytes: int, *, drop: tuple[int, ...] = (), cameras: list | None = None,
                  clips: tuple[str, ...] = ("-",), main_model: int | None = 0) -> Path:
    """report.json, cameras.json and points3D.ply as `cwar capture` leaves them; `drop` are frames COLMAP did not register."""
    root.mkdir(parents=True, exist_ok=True)
    keep = [i for i in range(len(scene["names"])) if i not in drop]
    cams = [{"name": scene["names"][i], "width": WH[0], "height": WH[1], "fx": round(PRM[0], 3), "fy": round(PRM[0], 3),
             "cx": round(PRM[1], 3), "cy": round(PRM[2], 3), "w2c": scene["w2c"][i].tolist()} for i in keep]
    (root / "cameras.json").write_text(json.dumps({"format": "cw-cameras", "cameras": cams}, indent=0))
    n_pts = write_ply(root / "points3D.ply", scene["pts"], scene["cols"])
    n = len(scene["names"])
    model = {"id": 0, "registered": len(keep), "points": n_pts,
             "cameras": cameras if cameras is not None else
             [{"id": 1, "model": "SIMPLE_RADIAL", "width": WH[0], "height": WH[1], "params": PRM}]}
    sfm_block: dict = {"images": n, "timings_s": {"map_s": 10178}, "models": [model] if main_model is not None else [],
                       "settings": {"camera_model": "SIMPLE_RADIAL"}}
    if main_model is not None:
        sfm_block.update({"main_model": main_model, "main_model_dir": f"work/sfm/sparse/{main_model}",
                          "missing_spans": [{"clip": "", "start_s": 1.0, "end_s": 1.5, "frames": len(drop)}] if drop else [],
                          "per_clip": {"-": {"selected": n, "registered": len(keep)}},
                          "object_frame": {"cam_dist_median": 3.0}, "sparse_points_exported": n_pts})
    clip = {"meta": {"file": "take.npy", "bytes": video_bytes},
            "frames": {"fps": 10.0, "decoded_frames": n * WINDOW, "frame_wh": list(WH), "window_frames": WINDOW, "selected_frames": n}}
    (root / "report.json").write_text(json.dumps({"name": root.name, "clips": {c: clip for c in clips}, "sfm": sfm_block}),
                                      encoding="utf-8")
    return root


def parse_text_model(sparse: Path) -> dict:
    """A reader of COLMAP's text model, written for these tests; returns what `rebuild.read_model_back` returns."""
    def rows(name: str) -> list[list[str]]:
        raw = (sparse / name).read_bytes()
        assert b"\r" not in raw, f"{name} must have unix line ends on every platform"
        return [ln.split() for ln in raw.decode("utf-8").split("\n") if ln and not ln.startswith("#")]

    cams = rows("cameras.txt")
    assert len(cams) == 1 and cams[0][1] == "SIMPLE_RADIAL"
    poses = {}
    for r in rows("images.txt"):
        assert len(r) == 10 and r[8] == cams[0][0]
        q = np.array([float(v) for v in r[1:5]])
        assert abs(np.linalg.norm(q) - 1) < 1e-12 and q[0] >= 0
        poses[r[9]] = np.c_[quat_to_matrix(q), [float(v) for v in r[5:8]]]
    lines = (sparse / "images.txt").read_text().split("\n")[1:]
    assert all(ln == "" for ln in lines[1::2]), "every image line is followed by an empty line of 2D points"
    pts = rows("points3D.txt")
    assert all(len(r) == 8 for r in pts)
    return {"poses": poses, "points": len(pts), "camera_params": [float(v) for v in cams[0][4:]],
            "camera_wh": (int(cams[0][2]), int(cams[0][3])), "version": "test parser",
            "xyz": np.array([[float(v) for v in r[1:4]] for r in pts]), "rgb": np.array([[int(v) for v in r[4:7]] for r in pts])}


@pytest.fixture
def numpy_backend(monkeypatch):
    """Replace the five functions that need OpenCV or pycolmap by numpy stand-ins."""
    def sharpness(fr: np.ndarray) -> float:
        g = fr.astype(np.float64).mean(axis=2)
        return float((g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]).var())

    def write(path, fr) -> None:
        with open(path, "wb") as f:
            np.save(f, fr)

    def read(path):
        try:
            with open(path, "rb") as f:
                return np.load(f)[:, :, ::-1]
        except OSError:
            return None

    monkeypatch.setattr(rb, "missing_modules", lambda: [])
    monkeypatch.setattr(rb, "iter_video_frames", lambda video: iter(np.load(video)))
    monkeypatch.setattr(rb, "frame_sharpness", sharpness)
    monkeypatch.setattr(rb, "write_jpeg", write)
    monkeypatch.setattr(rb, "read_image_rgb", read)
    monkeypatch.setattr(rb, "decoder_version", lambda: "numpy stand-in")
    monkeypatch.setattr(rb, "read_model_back", parse_text_model)


def numpy_capture(tmp_path: Path, scene: dict | None = None, **kw) -> tuple[Path, Path, dict]:
    scene = scene or make_scene()
    video = tmp_path / "take.npy"
    np.save(video, video_frames(scene))
    root = write_capture(tmp_path / "caps" / "CLIP", scene, video.stat().st_size, **kw)
    return root, video, scene


def tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)).replace("\\", "/"): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def quiet(_line: str) -> None:
    pass


# ----------------------------------------------------------------------------- the pure parts
def test_ply_reader_reads_what_the_export_writes(tmp_path):
    rng = np.random.default_rng(1)
    pts, cols = rng.normal(size=(257, 3)) * 5, rng.integers(0, 256, (257, 3))
    assert write_ply(tmp_path / "p.ply", pts, cols) == 257
    xyz, rgb = rb.read_points_ply(tmp_path / "p.ply")
    assert xyz.dtype == np.float64 and rgb.dtype == np.int64
    assert np.array_equal(xyz, pts.astype(np.float32).astype(np.float64)) and np.array_equal(rgb, cols)
    write_ply(tmp_path / "empty.ply", pts[:0], cols[:0])
    assert rb.read_points_ply(tmp_path / "empty.ply")[0].shape == (0, 3)


def test_ply_reader_refuses_other_layouts(tmp_path):
    head = "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
    colour = "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    body = struct.pack("<fffBBB", 1, 2, 3, 4, 5, 6) * 2
    cases = {"normals.ply": (head + "property float nx\n" + colour + "end_header\n").encode() + body,
             "ascii.ply": (head.replace("binary_little_endian", "ascii") + colour + "end_header\n").encode() + b"1 2 3 4 5 6\n",
             "short.ply": (head + colour + "end_header\n").encode() + body[:20],
             "noheader.ply": b"not a ply file at all\n"}
    for name, data in cases.items():
        (tmp_path / name).write_bytes(data)
        with pytest.raises(rb.RebuildRefused):
            rb.read_points_ply(tmp_path / name)
    (tmp_path / "good.ply").write_bytes((head + colour + "end_header\n").encode() + body)
    assert rb.read_points_ply(tmp_path / "good.ply")[1].tolist() == [[4, 5, 6], [4, 5, 6]]


def test_quaternion_of_rotations_rounded_as_the_export_rounds_them():
    rng = np.random.default_rng(2)
    cases = [np.eye(3)]
    for _ in range(300):
        cases.append(rot(rng.normal(size=3), rng.uniform(-np.pi, np.pi)))
    for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -2, 3], [-1, 0.001, 0.001], [0.3, 0.3, -0.9]):
        for angle in (np.pi, np.pi - 1e-4, np.pi - 1e-7, -np.pi + 1e-5, np.pi - 1e-2, 1e-7):
            cases.append(rot(axis, angle))
    worst = 0.0
    for R in cases:
        Rr = np.round(R, 7)
        q = rb.quat_wxyz(Rr)
        assert abs(np.linalg.norm(q) - 1) < 1e-12 and q[0] >= 0
        worst = max(worst, float(np.abs(quat_to_matrix(q) - Rr).max()))
    assert worst < 2e-7, worst  # the read-back check allows 5e-7
    with pytest.raises(rb.RebuildRefused):
        rb.quat_wxyz(np.diag([1.0, 1.0, -1.0]))


def test_text_model_reads_back_with_the_poses_of_the_export(tmp_path):
    scene = make_scene()
    ex = rb.read_exports(write_capture(tmp_path / "CLIP", scene, 1))
    sparse = tmp_path / "sparse" / "0"
    rb.write_text_model(sparse, ex)
    assert sorted(p.name for p in sparse.iterdir()) == ["cameras.txt", "images.txt", "points3D.txt"]
    back = parse_text_model(sparse)
    assert sorted(back["poses"]) == scene["names"]
    assert max(np.abs(back["poses"][n] - M[:3, :4]).max() for n, M in zip(scene["names"], scene["w2c"])) < 2e-7
    assert back["camera_params"] == PRM and back["camera_wh"] == WH
    assert np.allclose(back["xyz"], scene["pts"], rtol=1e-8, atol=0) and np.array_equal(back["rgb"], scene["cols"])
    ok, detail = rb.model_reads_back(back, ex)
    assert ok and detail["registered"] == 24 and detail["points"] == 1500 and detail["max_pose_difference"] < 2e-7

    moved = {**back, "poses": {**back["poses"]}}
    moved["poses"][scene["names"][3]] = back["poses"][scene["names"][3]] + 1e-5
    assert not rb.model_reads_back(moved, ex)[0]
    assert not rb.model_reads_back({**back, "points": 1499}, ex)[0]
    assert not rb.model_reads_back({**back, "camera_params": [600.0, 120.0, 200.0, 0.0]}, ex)[0]
    renamed = {**back, "poses": {("x" + k if i == 0 else k): v for i, (k, v) in enumerate(back["poses"].items())}}
    assert not rb.model_reads_back(renamed, ex)[0]


def test_sfm_json_is_the_report_block_with_the_names_and_the_note(tmp_path):
    scene = make_scene()
    root = write_capture(tmp_path / "CLIP", scene, 1)
    ex = rb.read_exports(root)
    out = rb.sfm_json(ex, "take.MOV")
    block = json.loads((root / "report.json").read_text())["sfm"]
    assert {k: v for k, v in out.items() if k not in ("registered_names", "rebuilt")} == block
    assert out["registered_names"] == scene["names"]
    assert out["rebuilt"]["video"] == "take.MOV" and "cameras.json" in out["rebuilt"]["from"] and "other_video" not in out["rebuilt"]
    assert rb.sfm_json(ex, "copy.mp4", {"bytes": 5, "report_bytes": 1})["rebuilt"]["other_video"] == {"bytes": 5, "report_bytes": 1}
    assert "rebuilt" not in ex.sfm, "the exports themselves are not changed"


def test_selection_check_fails_for_a_series_shifted_by_one_frame():
    rng = np.random.default_rng(3)
    sharp = rng.uniform(20, 200, 30 * 100 + 7)  # the last window is short, as at the end of a video
    chosen = rb.selected_frames(sharp, 30)
    assert len(chosen) == 101 and all(k // 30 == w for w, k in enumerate(chosen))
    registered = [k for i, k in enumerate(chosen) if i % 10 != 3]  # some selected frames were not registered
    ok, detail = rb.selection_check(sharp, registered, 30)
    assert ok and detail["sharpest_of_window"] == len(registered) and detail["not_reproduced"] == []
    for shifted in (np.roll(sharp, 1), np.roll(sharp, -1), sharp[1:], np.r_[sharp[:1], sharp]):
        ok, detail = rb.selection_check(shifted, registered, 30)
        assert not ok and detail["sharpest_of_window"] < 0.2 * len(registered), detail
    ties = sharp.copy()
    ties[chosen[0] + 1] = ties[chosen[0]]  # the first of two equal frames is kept, as in scan_video
    assert rb.selected_frames(ties, 30)[0] == chosen[0]
    one_off = sharp.copy()
    one_off[registered[5]] = 0.0  # one miss in 91 is within the 2% that another decoder build may differ by
    assert rb.selection_check(one_off, registered, 30) == (True, {"sharpest_of_window": len(registered) - 1,
                                                                 "registered": len(registered), "window_frames": 30,
                                                                 "not_reproduced": [registered[5]]})
    two_off = one_off.copy()
    two_off[registered[9]] = 0.0
    assert not rb.selection_check(two_off, registered, 30)[0]
    assert not rb.selection_check(sharp, [], 30)[0]


def test_frame_size_error_names_an_unrotated_decoder():
    assert rb.frame_size_error((2160, 3840), (2160, 3840)) is None
    turned = rb.frame_size_error((3840, 2160), (2160, 3840))
    assert "rotation" in turned and "3840 x 2160" in turned and "guess" in turned
    other = rb.frame_size_error((1920, 1080), (2160, 3840))
    assert "rotation" not in other and "not the video" in other
    assert rb.frame_size_error((500, 500), (500, 500)) is None


def test_colour_check_prefers_the_own_pose_and_a_swapped_pose_loses():
    scene = make_scene()
    images = {n: render(scene["pts"], scene["cols"], M, seed=i) for i, (n, M) in enumerate(zip(scene["names"], scene["w2c"]))}
    args = (scene["names"], scene["w2c"], PRM, scene["pts"], scene["cols"], 0.06)
    own, n_in = rb.colour_error(images[scene["names"][4]], scene["w2c"][4], PRM, scene["pts"], scene["cols"])
    other, _ = rb.colour_error(images[scene["names"][4]], scene["w2c"][5], PRM, scene["pts"], scene["cols"])
    assert n_in > 1000 and own < 0.5 * other, (own, other)
    ok, detail = rb.frames_match_poses(images.get, *args)
    assert ok and detail["tested_moving_frames"] >= 20 and detail["own_pose_best"] == detail["tested_moving_frames"]
    assert detail["median_margin_grey_levels"] > 10

    names = scene["names"]
    shifted = {n: images[names[(i + 1) % len(names)]] for i, n in enumerate(names)}  # every frame under its neighbour's pose
    ok, detail = rb.frames_match_poses(shifted.get, *args)
    assert not ok and detail["own_pose_best"] <= 2, detail
    mirrored = {n: im[:, ::-1] for n, im in images.items()}
    assert not rb.frames_match_poses(mirrored.get, *args)[0]
    upside_down = {n: im[::-1, ::-1] for n, im in images.items()}
    assert not rb.frames_match_poses(upside_down.get, *args)[0]
    assert rb.frames_match_poses(lambda n: None, *args) == (False, {"unreadable_frame": names[0]})


def test_colour_check_cannot_pass_on_tripod_frames_alone():
    scene = make_scene(moving=False)
    images = {n: render(scene["pts"], scene["cols"], M, seed=0) for n, M in zip(scene["names"], scene["w2c"])}
    ok, detail = rb.frames_match_poses(images.get, scene["names"], scene["w2c"], PRM, scene["pts"], scene["cols"], 0.06)
    assert not ok and detail == {"tested_moving_frames": 0, "own_pose_best": 0, "median_margin_grey_levels": None,
                                 "decisive_frames": 0, "decisive_own_pose_best": 0}
    few = rb.colour_error(images[scene["names"][0]], scene["w2c"][0], PRM, scene["pts"][:50], scene["cols"][:50])
    assert few == (None, 50)


def test_colour_error_projects_with_the_radial_term():
    """Points near the corners of a wide image, where k = 0.05 moves the pixel by 5 to 13 px."""
    prm = [200.0, 120.0, 200.0, 0.05]
    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, (WH[1], WH[0], 3)).astype(np.uint8)
    uu, vv = np.meshgrid(np.r_[2:40:3, 200:238:3], np.r_[2:60:3, 340:398:3])
    u, v = uu.ravel(), vv.ravel()
    xd, yd = (u + 0.5 - prm[1]) / prm[0], (v + 0.5 - prm[2]) / prm[0]
    x, y = xd.copy(), yd.copy()
    for _ in range(50):  # undo the distortion: x (1 + k r^2) = xd
        d = 1 + prm[3] * (x * x + y * y)
        x, y = xd / d, yd / d
    pts = np.c_[x, y, np.ones_like(x)] * 2.0
    cols = rng.integers(0, 256, (len(u), 3))
    img[v, u] = cols
    shift = prm[0] * np.hypot(x, y) * prm[3] * (x * x + y * y)
    assert len(u) > 200 and shift.min() > 4.5, shift.min()
    right, n = rb.colour_error(img, np.eye(4), prm, pts, cols)
    assert n == len(u) and right == 0.0
    wrong, _ = rb.colour_error(img, np.eye(4), prm[:3] + [0.0], pts, cols)
    assert wrong > 40, wrong


def test_frame_colours_tells_swapped_and_lost_channels():
    scene = make_scene()
    images = {n: render(scene["pts"], scene["cols"], M, seed=i) for i, (n, M) in enumerate(zip(scene["names"], scene["w2c"]))}

    def run(read, cols=scene["cols"], names=scene["names"]):
        return rb.frame_colours(read, names, scene["w2c"], PRM, scene["pts"], cols)

    ok, detail = run(images.get)
    assert ok and detail["frames"] == 24 and detail["decisive_axes"] == 2 and min(detail["chroma_correlation"]) > 0.6
    assert detail["needed"] == rb.MIN_CHROMA_CORRELATION and len(detail["bias_rgb"]) == 3
    ok, detail = run(lambda n: images[n][:, :, ::-1])  # red and blue swapped
    assert not ok and detail["chroma_correlation"][0] < -0.6 and detail["chroma_correlation"][1] > 0.6
    ok, detail = run(lambda n: images[n][:, :, [1, 0, 2]])  # red and green swapped
    assert not ok and detail["chroma_correlation"][1] < 0
    ok, detail = run(lambda n: np.repeat(images[n].mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8))  # grey decode
    assert not ok and detail["chroma_correlation"] == [0.0, 0.0]
    brighter = run(lambda n: np.clip(images[n].astype(int) * 1.2 + 10, 0, 255).astype(np.uint8))
    assert brighter[0], "brightness and contrast are not judged: a phone's exposure moves them from frame to frame"

    grey = np.repeat(scene["cols"][:, :1], 3, axis=1)  # points without colour cannot tell the channels apart
    grey_images = {n: render(scene["pts"], grey, M, seed=i) for i, (n, M) in enumerate(zip(scene["names"], scene["w2c"]))}
    ok, detail = run(lambda n: grey_images[n][:, :, ::-1], cols=grey)
    assert ok and detail["decisive_axes"] == 0
    assert run(images.get, names=scene["names"][:7])[0] is False, "fewer than 8 frames with points say nothing"
    assert run(lambda n: None) == (False, {"unreadable_frame": scene["names"][0]})


def test_colour_check_counts_only_frames_that_decide(monkeypatch):
    """Errors as on IMG_1843: clear wins, and two frames that lose by less than a grey level with large errors."""
    n = 14
    names = [f"{i:05d}.jpg" for i in range(n)]
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, 0, 3] = -np.arange(n)  # camera i stands at x = i: every neighbour is far away

    def check(own: list[float], neighbour: list[float]) -> tuple[bool, dict]:
        def fake(img, pose, *_a):
            i, j = int(img), int(round(-pose[0, 3]))
            return (own[i] if i == j else neighbour[i]), 5000

        monkeypatch.setattr(rb, "colour_error", fake)
        return rb.frames_match_poses(lambda name: int(name[:5]), names, w2c, PRM, np.zeros((1, 3)), np.zeros((1, 3)), 0.5)

    ok, detail = check([40.0] * 12 + [80.23, 64.93], [55.0] * 12 + [79.38, 64.44])
    assert ok and detail == {"tested_moving_frames": 14, "own_pose_best": 12, "median_margin_grey_levels": 15.0,
                             "decisive_frames": 12, "decisive_own_pose_best": 12}
    ok, detail = check([40.0] * 12 + [80.0, 65.0], [55.0] * 12 + [70.0, 55.0])  # two frames clearly fit a neighbour
    assert not ok and detail["decisive_frames"] == 14 and detail["decisive_own_pose_best"] == 12
    ok, detail = check([40.0] * 7 + [60.0] * 7, [55.0] * 7 + [60.5] * 7)  # too few frames that decide
    assert not ok and detail["decisive_frames"] == 7 and detail["own_pose_best"] == 14
    ok, detail = check([60.0] * 14, [61.0, 59.0] * 7)  # a turned image: no pose fits, nothing decides
    assert not ok and detail["decisive_frames"] == 0
    ok, detail = check([55.0] * 14, [40.0] * 14)  # every frame under its neighbour's pose
    assert not ok and detail["decisive_own_pose_best"] == 0


# ----------------------------------------------------------------------------- what is refused
def test_read_exports_refuses_what_cannot_be_rebuilt(tmp_path):
    scene = make_scene()

    def refused(root: Path, *words: str) -> None:
        with pytest.raises(rb.RebuildRefused) as e:
            rb.read_exports(root)
        assert all(w in str(e.value) for w in words), str(e.value)

    refused(tmp_path / "absent", "not a capture folder")
    (tmp_path / "empty").mkdir()
    refused(tmp_path / "empty", "no report.json")
    joint = tmp_path / "joint"
    joint.mkdir()
    (joint / "report.json").write_text(json.dumps({"name": "joint", "reference": "A", "clips": ["A", "B"], "alignments": {}}))
    refused(joint, "joint capture")
    refused(write_capture(tmp_path / "two", scene, 1, clips=("a", "b")), "2 clips")
    refused(write_capture(tmp_path / "nomodel", scene, 1, main_model=None), "no model", "nothing to rebuild")
    cam = {"id": 1, "model": "SIMPLE_RADIAL", "width": WH[0], "height": WH[1], "params": PRM}
    refused(write_capture(tmp_path / "twocams", scene, 1, cameras=[cam, {**cam, "id": 2}]), "2 cameras")
    refused(write_capture(tmp_path / "pinhole", scene, 1, cameras=[{**cam, "model": "PINHOLE", "params": [600.0, 600.0, 120.0, 200.0]}]),
            "PINHOLE", "SIMPLE_RADIAL")
    refused(write_capture(tmp_path / "opencv", scene, 1, cameras=[{**cam, "model": "OPENCV", "params": [1.0] * 8}]), "OPENCV")
    refused(write_capture(tmp_path / "focal", scene, 1, cameras=[{**cam, "params": [650.0, 120.0, 200.0, 0.02]}]), "do not belong together")
    refused(write_capture(tmp_path / "size", scene, 1, cameras=[{**cam, "width": WH[1], "height": WH[0]}]), "do not belong together")

    def edit(name: str, change) -> Path:
        root = write_capture(tmp_path / name, scene, 1)
        doc = json.loads((root / "cameras.json").read_text())
        change(doc["cameras"])
        (root / "cameras.json").write_text(json.dumps(doc))
        return root

    refused(edit("prefix", lambda c: [x.update(name="clipA/" + x["name"]) for x in c]), "clip folder", "several clips")
    refused(edit("named", lambda c: c[0].update(name="front.jpg")), "frame number")
    refused(edit("unsorted", lambda c: c.reverse()), "sorted")
    refused(edit("fewer", lambda c: c.pop()), "do not belong together", "23 cameras")
    for name, gone in (("nocams", "cameras.json"), ("noply", "points3D.ply")):
        root = write_capture(tmp_path / name, scene, 1)
        (root / gone).unlink()
        refused(root, f"no {gone}")
    root = write_capture(tmp_path / "morepoints", scene, 1)
    write_ply(root / "points3D.ply", scene["pts"][:100], scene["cols"][:100])
    refused(root, "do not belong together", "100 points")
    root = write_capture(tmp_path / "oldreport", scene, 1)
    doc = json.loads((root / "report.json").read_text())
    del doc["clips"]["-"]["frames"]["window_frames"]
    (root / "report.json").write_text(json.dumps(doc))
    refused(root, "window_frames")
    (root / "report.json").write_text("{ cut off")
    refused(root, "not what cwar capture writes")
    root = write_capture(tmp_path / "nopose", scene, 1)
    doc = json.loads((root / "cameras.json").read_text())
    del doc["cameras"][4]["w2c"]
    (root / "cameras.json").write_text(json.dumps(doc))
    refused(root, "not what cwar capture writes", "w2c")

    ex = rb.read_exports(write_capture(tmp_path / "fine", scene, 1, drop=(2, 9)))
    assert len(ex.names) == 22 and ex.selected == 24 and ex.main == 0 and ex.params == PRM
    assert ex.indices == {int(n[:5]): n for n in ex.names}


def test_work_state_tells_a_rebuilt_folder_from_a_real_model(tmp_path):
    scene = make_scene()
    ex = rb.read_exports(write_capture(tmp_path / "CLIP", scene, 1))
    work = tmp_path / "CLIP" / "work"
    assert rb.work_state(work, 0) == "none"
    work.mkdir()
    assert rb.work_state(work, 0) == "none"
    rb.write_text_model(work / "sfm" / "sparse" / "0", ex)
    assert rb.work_state(work, 0) == "rebuilt", "a rebuild that was cut off before work/sfm.json may be run again"
    (work / "sfm.json").write_text(json.dumps(rb.sfm_json(ex, "v")))
    assert rb.work_state(work, 0) == "rebuilt"
    (work / "sfm" / "sparse" / "0" / "points3D.bin").write_bytes(b"colmap")  # pycolmap would read this one first
    assert rb.work_state(work, 0) == "colmap"
    (work / "sfm" / "sparse" / "0" / "points3D.bin").unlink()
    (work / "sfm.json").write_text(json.dumps(ex.sfm))  # as stage_sfm writes it: no note
    assert rb.work_state(work, 0) == "colmap"
    (work / "sfm.json").write_text("{ cut off")
    assert rb.work_state(work, 0) == "colmap"

    real = tmp_path / "real" / "work"
    (real / "sfm" / "sparse" / "0").mkdir(parents=True)
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        (real / "sfm" / "sparse" / "0" / f).write_bytes(b"colmap " + f.encode())
    assert rb.work_state(real, 0) == "colmap", "a model folder without work/sfm.json is still a real model"
    (real / "sfm.json").write_text(json.dumps({"main_model": 0}))
    assert rb.move_model_aside(real, 0) == ["sfm.json -> sfm.colmap.json", "0 -> 0.colmap"]
    assert (real / "sfm.colmap.json").read_text() == json.dumps({"main_model": 0})
    assert (real / "sfm" / "sparse" / "0.colmap" / "images.bin").read_bytes() == b"colmap images.bin"
    assert rb.work_state(real, 0) == "none"
    (real / "sfm.json").write_text(json.dumps({"main_model": 0}))
    with pytest.raises(rb.RebuildRefused, match="already exists"):
        rb.move_model_aside(real, 0)
    assert (real / "sfm.json").is_file(), "a refused move moves nothing"


# ----------------------------------------------------------------------------- the whole rebuild, numpy stand-ins
def test_a_text_model_without_the_rebuilt_header_is_a_real_model(tmp_path, numpy_backend):
    """COLMAP's model_converter writes the same three text files: without "# rebuilt from" they are not ours."""
    root, video, scene = numpy_capture(tmp_path)
    work = root / "work"
    ex = rb.read_exports(root)
    sparse = work / "sfm" / "sparse" / "0"
    rb.write_text_model(sparse, ex)
    for f in ("cameras.txt", "images.txt", "points3D.txt"):
        lines = (sparse / f).read_text().split("\n")
        (sparse / f).write_text("\n".join(["# Exported by COLMAP"] + lines[1:]))
    assert rb.work_state(work, 0) == "colmap"
    before = tree(work)
    with pytest.raises(rb.RebuildRefused, match="--force"):
        rb.rebuild(root, video, log=quiet)
    assert tree(work) == before
    res = rb.rebuild(root, video, force=True, log=quiet)
    assert res["usable"] and res["moved_aside"] == ["0 -> 0.colmap"]
    assert tree(work)["sfm/sparse/0.colmap/cameras.txt"] == before["sfm/sparse/0/cameras.txt"]


def test_a_decode_with_red_and_blue_swapped_fails(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    swapped = tmp_path / "swapped.npy"
    np.save(swapped, np.load(video)[..., ::-1])
    assert swapped.stat().st_size == video.stat().st_size
    res = rb.rebuild(root, swapped, log=quiet)
    assert res["failed"] == ["frame_colours"] and res["checks"]["frames_match_poses"]["ok"], res["checks"]
    assert "frames_sha256" in res, "the frames are the video's frames; their colours are what is wrong"
    assert not (root / "work" / "sfm.json").exists() and not res["usable"]


def test_rebuild_writes_the_work_folder_and_twice_gives_the_same(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    before = tree(root)
    lines: list[str] = []
    res = rb.rebuild(root, video, log=lines.append)
    assert res["failed"] == [] and res["not_run"] == {} and res["usable"] and res["written"]
    assert list(res["checks"]) == ["video_bytes", "model_reads_back", "decode", "selection_reproduced",
                                   "frames_match_poses", "frame_colours"]
    assert all(c["ok"] for c in res["checks"].values())
    assert res["checks"]["decode"]["decoded"] == 120 and res["checks"]["decode"]["saved"] == 24
    assert res["checks"]["decode"]["frame_wh"] == list(WH)
    assert res["checks"]["frames_match_poses"]["tested_moving_frames"] >= 20
    assert res["checks"]["frame_colours"]["decisive_axes"] == 2 and min(res["checks"]["frame_colours"]["chroma_correlation"]) > 0.6
    assert res["not_rebuilt"]["not_registered"] == 0 and res["not_rebuilt"]["frame_indices"] == []
    assert sum(ln.startswith("ok     ") for ln in lines) == 6 and not any(ln.startswith("FAILED") for ln in lines)
    assert res["frames_sha256"] == {n: rb.sha256_file(root / "work" / "frames" / n) for n in scene["names"]}

    work = root / "work"
    assert sorted(p.name for p in (work / "frames").iterdir()) == scene["names"]
    frames = np.load(video)
    for k, n in zip(scene["indices"], scene["names"]):
        with open(work / "frames" / n, "rb") as f:
            assert np.array_equal(np.load(f), frames[k]), "the saved frame is the frame with that index"
    assert np.load(work / "sharpness.npy").shape == (120,)
    saved = json.loads((work / "sfm.json").read_text())
    assert saved == rb.sfm_json(rb.read_exports(root), "take.npy") and saved["registered_names"] == scene["names"]
    assert json.loads((work / "rebuild.json").read_text()) == json.loads(json.dumps(res))
    assert b"\r" not in (work / "sfm.json").read_bytes() + (work / "rebuild.json").read_bytes()
    assert {k: v for k, v in tree(root).items() if not k.startswith("work/")} == before, "the exports are only read"
    assert rb.work_state(work, 0) == "rebuilt"

    first = tree(work)
    again = rb.rebuild(root, video, log=quiet)
    second = tree(work)
    assert again["failed"] == [] and sorted(first) == sorted(second)
    assert {k: v for k, v in first.items() if k != "rebuild.json"} == {k: v for k, v in second.items() if k != "rebuild.json"}


def test_rebuild_never_replaces_a_real_model_unless_forced(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    work = root / "work"
    real_sparse = work / "sfm" / "sparse" / "0"
    real_sparse.mkdir(parents=True)
    (real_sparse / "images.bin").write_bytes(b"three hours and fifty minutes")
    (work / "sfm.json").write_text(json.dumps({"main_model": 0, "registered_names": scene["names"]}))
    (work / "sfm" / "database.db").write_bytes(b"db")
    (work / "frames").mkdir()
    for n in scene["names"] + ["00000.jpg"]:  # the mapped frames, a selected frame that was not registered among them
        (work / "frames" / n).write_bytes(b"frame of the COLMAP run " + n.encode())
    (work / "sharpness.npy").write_bytes(b"sharpness of the COLMAP run")
    before = tree(work)
    with pytest.raises(rb.RebuildRefused, match="--force"):
        rb.rebuild(root, video, log=quiet)
    with pytest.raises(rb.RebuildRefused, match="real COLMAP model"):
        rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert tree(work) == before, "a refusal writes nothing"

    res = rb.rebuild(root, video, force=True, log=quiet)
    assert res["failed"] == [] and res["usable"] and res["moved_aside"] == [
        "sfm.json -> sfm.colmap.json", "0 -> 0.colmap", "frames -> frames.colmap", "sharpness.npy -> sharpness.colmap.npy"]
    after = tree(work)
    assert after["sfm.colmap.json"] == before["sfm.json"]
    assert {k[len("frames.colmap/"):]: v for k, v in after.items() if k.startswith("frames.colmap/")} == \
        {k[len("frames/"):]: v for k, v in before.items() if k.startswith("frames/")}, "the mapped frames are kept as they were"
    assert after["sharpness.colmap.npy"] == before["sharpness.npy"]
    assert sorted(p.name for p in (work / "frames").iterdir()) == scene["names"], "the rebuild's frames, none of the old"

    assert after["sfm/sparse/0.colmap/images.bin"] == b"three hours and fifty minutes" and after["sfm/database.db"] == b"db"
    assert sorted(k for k in after if k.startswith("sfm/sparse/0/")) == [f"sfm/sparse/0/{f}" for f in ("cameras.txt", "images.txt", "points3D.txt")]
    assert "rebuilt" in json.loads(after["sfm.json"])
    assert rb.rebuild(root, video, log=quiet)["failed"] == [], "a rebuilt folder is rebuilt again without --force"
    assert tree(work)["sfm.colmap.json"] == before["sfm.json"]

    (work / "sfm.json").write_text(json.dumps({"main_model": 0}))  # another real model, while the first copy is there
    kept = tree(work)
    with pytest.raises(rb.RebuildRefused, match="already exists"):
        rb.rebuild(root, video, force=True, log=quiet)
    assert tree(work) == kept, "a refused move moves nothing, the frames included"


def real_model_folder(root: Path, scene: dict) -> Path:
    """work/ as a COLMAP run leaves it: a binary model, sfm.json without the note, the mapped frames, the sharpness."""
    work = root / "work"
    (work / "sfm" / "sparse" / "0").mkdir(parents=True)
    (work / "sfm" / "sparse" / "0" / "images.bin").write_bytes(b"three hours and fifty minutes")
    (work / "sfm.json").write_text(json.dumps({"main_model": 0, "registered_names": scene["names"]}))
    (work / "frames").mkdir()
    for n in scene["names"]:
        (work / "frames" / n).write_bytes(b"frame of the COLMAP run " + n.encode())
    (work / "sharpness.npy").write_bytes(b"sharpness of the COLMAP run")
    return work


def test_force_refuses_before_any_rename_when_only_a_later_copy_exists(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    work = real_model_folder(root, scene)
    (work / "frames.colmap").mkdir()  # left by an earlier --force; sfm.colmap.json and 0.colmap are not there
    (work / "frames.colmap" / "00001.jpg").write_bytes(b"older copy")
    before = tree(work)
    with pytest.raises(rb.RebuildRefused, match="frames.colmap already exists"):
        rb.rebuild(root, video, force=True, log=quiet)
    assert tree(work) == before and rb.work_state(work, 0) == "colmap", "nothing was renamed before the refusal"


def test_force_with_a_locked_frame_moves_everything_back(tmp_path, numpy_backend, monkeypatch):
    """On Windows a frame open in a viewer makes the rename of work/frames fail after sfm.json and sparse/0 moved;
    half a move looked like an empty folder, and a plain rerun then decoded over the real run's frames."""
    root, video, scene = numpy_capture(tmp_path)
    work = real_model_folder(root, scene)
    before = tree(work)
    rename = Path.rename

    def locked(self, target):
        if self.name == "frames":
            raise PermissionError(13, "Access is denied", str(self))
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(rb.RebuildRefused, match=r"frames could not be moved to frames\.colmap.*moved back"):
        rb.rebuild(root, video, force=True, log=quiet)
    assert tree(work) == before and rb.work_state(work, 0) == "colmap"
    with pytest.raises(rb.RebuildRefused, match="--force"):
        rb.rebuild(root, video, log=quiet)
    assert tree(work) == before, "a plain rerun is still refused and the real run's frames are untouched"

    monkeypatch.setattr(Path, "rename", rename)
    if sys.platform == "win32":  # the real lock, as a viewer holds it
        with open(work / "frames" / scene["names"][0], "rb"):
            with pytest.raises(rb.RebuildRefused, match="moved back"):
                rb.rebuild(root, video, force=True, log=quiet)
        assert tree(work) == before and rb.work_state(work, 0) == "colmap"
    assert rb.rebuild(root, video, force=True, log=quiet)["usable"], "once nothing is open, --force goes through"
    assert tree(work)["frames.colmap/" + scene["names"][0]] == before["frames/" + scene["names"][0]]


def test_frames_that_were_not_registered_are_not_rebuilt_and_reported(tmp_path, numpy_backend):
    scene = make_scene()
    root, video, _ = numpy_capture(tmp_path, scene, drop=(5, 17))
    lines: list[str] = []
    res = rb.rebuild(root, video, log=lines.append)
    assert res["failed"] == [] and res["usable"]
    gone = [scene["indices"][5], scene["indices"][17]]
    nr = res["not_rebuilt"]
    assert (nr["selected_frames"], nr["registered_frames"], nr["not_registered"]) == (24, 22, 2)
    assert nr["frame_indices"] == gone and nr["missing_spans"] and "not written" in nr["note"]
    assert json.loads((root / "work" / "rebuild.json").read_text())["not_rebuilt"] == nr
    assert any("2 of 24 selected frames were not registered" in ln for ln in lines)
    names = sorted(p.name for p in (root / "work" / "frames").iterdir())
    assert len(names) == 22 and not {f"{k:05d}.jpg" for k in gone} & set(names)
    assert res["checks"]["selection_reproduced"]["registered"] == 22


def test_an_unrotated_decoder_is_an_error_and_nothing_is_written(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    landscape = tmp_path / "landscape.npy"
    np.save(landscape, np.load(video).transpose(0, 2, 1, 3))
    res = rb.rebuild(root, landscape, allow_other_video=True, log=quiet)
    assert res["failed"] == ["decode"] and not res["written"] and not res["usable"]
    assert "rotation" in res["checks"]["decode"]["error"] and res["checks"]["decode"]["frame_wh"] == [WH[1], WH[0]]
    assert not (root / "work").exists()
    small = tmp_path / "small.npy"
    np.save(small, np.load(video)[:, ::2, ::2])
    res = rb.rebuild(root, small, allow_other_video=True, log=quiet)
    assert res["failed"] == ["decode"] and "not the video" in res["checks"]["decode"]["error"] and not (root / "work").exists()
    empty = tmp_path / "empty.npy"
    np.save(empty, np.load(video)[:0])
    res = rb.rebuild(root, empty, allow_other_video=True, log=quiet)
    assert res["failed"] == ["decode"] and "no frame" in res["checks"]["decode"]["error"] and not (root / "work").exists()

    good = rb.rebuild(root, video, log=quiet)
    kept = tree(root / "work")
    assert good["usable"] and rb.rebuild(root, landscape, allow_other_video=True, log=quiet)["failed"] == ["decode"]
    assert tree(root / "work") == kept, "a good folder is left as it was when the next video is the wrong one"


def test_another_video_is_refused_unless_allowed_and_then_the_checks_decide(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    frames = np.load(video)
    remux = tmp_path / "remux.npy"  # the same frames in a file of another size
    with open(remux, "wb") as f:
        np.save(f, frames)
        f.write(b"\0" * 64)
    assert remux.stat().st_size != video.stat().st_size
    res = rb.rebuild(root, remux, log=quiet)
    assert res["failed"] == ["video_bytes"] and not res["written"] and not (root / "work").exists()
    assert res["checks"]["video_bytes"] == {"ok": False, "video": remux.stat().st_size, "report": video.stat().st_size}

    res = rb.rebuild(root, remux, allow_other_video=True, log=quiet)
    assert res["failed"] == [] and res["usable"]
    assert res["checks"]["video_bytes"]["accepted"] == "--allow-other-video"
    note = json.loads((root / "work" / "sfm.json").read_text())["rebuilt"]
    assert note["video"] == "remux.npy" and note["other_video"] == {"bytes": remux.stat().st_size, "report_bytes": video.stat().st_size}

    shifted = tmp_path / "shifted.npy"  # one frame lost at the start: every index is off by one
    with open(shifted, "wb") as f:
        np.save(f, np.concatenate([frames[1:], frames[-1:]]))
        f.write(b"\0" * 8)
    res = rb.rebuild(root, shifted, allow_other_video=True, log=quiet)
    assert "selection_reproduced" in res["failed"] and not res["usable"] and res["written"]
    assert res["checks"]["selection_reproduced"]["sharpest_of_window"] == 0
    assert not (root / "work" / "sfm.json").exists() and res["removed"] == ["sfm.json"], "a failed folder cannot be trained on"
    assert json.loads((root / "work" / "rebuild.json").read_text())["failed"] == res["failed"]

    shorter = tmp_path / "shorter.npy"
    np.save(shorter, frames[:-3])
    res = rb.rebuild(root, shorter, allow_other_video=True, log=quiet)
    assert "decode" in res["failed"] and res["checks"]["decode"]["decoded"] == 117 and res["checks"]["decode"]["report"] == 120
    assert rb.rebuild(root, video, log=quiet)["usable"], "the right video repairs the folder"


def test_skip_frames_writes_the_model_only(tmp_path, numpy_backend):
    root, video, scene = numpy_capture(tmp_path)
    work = root / "work"
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == [] and not res["usable"] and res["written"]
    assert list(res["checks"]) == ["video_bytes", "model_reads_back"]
    assert sorted(res["not_run"]) == ["decode", "frame_colours", "frames_match_poses", "selection_reproduced"]
    assert (work / "sfm.json").is_file() and not (work / "frames").exists() and not (work / "sharpness.npy").exists()

    full = rb.rebuild(root, video, log=quiet)
    assert full["usable"]
    frames_before = tree(work / "frames")
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == [] and res["usable"] and sorted(res["not_run"]) == ["decode", "selection_reproduced"]
    assert list(res["checks"]) == ["video_bytes", "frames_verified", "model_reads_back", "frames_match_poses", "frame_colours"]
    assert res["checks"]["frames_match_poses"]["ok"] and tree(work / "frames") == frames_before
    assert res["frames_sha256"] == full["frames_sha256"], "the hashes are carried on"
    assert rb.rebuild(root, video, skip_frames=True, log=quiet)["checks"]["frames_verified"]["ok"], "and verify again"

    (work / "frames" / scene["names"][7]).unlink()
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == ["frames_present"] and res["checks"]["frames_present"]["first"] == [scene["names"][7]]
    assert not (work / "sfm.json").exists()

    names = scene["names"]
    assert rb.rebuild(root, video, log=quiet)["usable"]
    stored = {n: (work / "frames" / n).read_bytes() for n in names}
    for i, n in enumerate(names):  # the frames of another take order: each under its neighbour's name
        (work / "frames" / n).write_bytes(stored[names[(i + 1) % len(names)]])
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == ["frames_verified"] and res["checks"]["frames_verified"]["differ"] == 24
    assert res["written"] and res["removed"] == ["sfm.json"] and not (work / "sfm.json").exists()
    assert json.loads((work / "rebuild.json").read_text())["failed"] == ["frames_verified"]
    assert "frames_sha256" not in json.loads((work / "rebuild.json").read_text()), "changed frames are never verified again"
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == ["frames_verified"] and not res["written"] and "no hashes" in res["checks"]["frames_verified"]["error"]


def test_no_hashes_after_a_decode_that_lost_its_last_frames(tmp_path, numpy_backend):
    """Every registered frame saved and the selection reproduced, but fewer frames decoded than the report counts:
    the decode check failed, so the frames must not be recorded as those of a decode that passed."""
    root, video, scene = numpy_capture(tmp_path)
    frames = np.load(video)
    short = tmp_path / "short.npy"
    np.save(short, frames[:scene["indices"][-1] + 1])
    assert len(np.load(short)) < len(frames)
    res = rb.rebuild(root, short, allow_other_video=True, log=quiet)
    assert res["failed"] == ["decode"] and res["checks"]["selection_reproduced"]["ok"]
    assert res["checks"]["decode"]["saved"] == len(scene["names"])
    assert "frames_sha256" not in res and "frames_sha256" not in json.loads((root / "work" / "rebuild.json").read_text())
    assert rb.rebuild(root, video, skip_frames=True, log=quiet)["failed"] == ["frames_verified"]


def test_skip_frames_does_not_take_on_frames_a_failed_decode_left(tmp_path, numpy_backend):
    """A decoder that loses the first frame saves every frame one video frame late; check 4 cannot see that on real
    60 fps frames (IMG_0031), so --skip-frames must not bless what that decode left."""
    root, video, scene = numpy_capture(tmp_path)
    work = root / "work"
    frames = np.load(video)
    late = tmp_path / "late.npy"
    np.save(late, np.concatenate([frames[1:], frames[-1:]]))
    assert late.stat().st_size == video.stat().st_size
    res = rb.rebuild(root, late, log=quiet)
    assert "selection_reproduced" in res["failed"] and "frames_sha256" not in res and not (work / "sfm.json").exists()
    left = tree(work)
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == ["frames_verified"] and not res["written"] and not res["usable"]
    assert tree(work) == left and not (work / "sfm.json").exists(), "nothing is written, the failed record stays"

    old = rb.rebuild(root, video, log=quiet)  # a decode that passes; then the record of a rebuild without hashes
    assert old["usable"]
    doc = json.loads((work / "rebuild.json").read_text())
    del doc["frames_sha256"]
    (work / "rebuild.json").write_text(json.dumps(doc))
    left = tree(work)
    res = rb.rebuild(root, video, skip_frames=True, log=quiet)
    assert res["failed"] == ["frames_verified"] and not res["written"] and tree(work) == left, \
        "a folder rebuilt before the hashes is left as it was: its frames are unverified, not known to be wrong"
    assert rb.rebuild(root, video, log=quiet)["usable"] and rb.rebuild(root, video, skip_frames=True, log=quiet)["usable"]


def test_rebuild_refuses_before_writing(tmp_path, numpy_backend, monkeypatch):
    root, video, _ = numpy_capture(tmp_path)
    with pytest.raises(rb.RebuildRefused, match="not a file"):
        rb.rebuild(root, tmp_path / "absent.MOV", log=quiet)
    monkeypatch.setattr(rb, "missing_modules", lambda: ["cv2", "pycolmap"])
    with pytest.raises(rb.RebuildRefused, match="cv2 and pycolmap cannot be imported"):
        rb.rebuild(root, video, log=quiet)
    assert not (root / "work").exists()

    def broken(_sparse):
        return {"poses": {}, "points": 0, "camera_params": [], "camera_wh": (0, 0), "version": "x"}

    monkeypatch.setattr(rb, "missing_modules", lambda: [])
    monkeypatch.setattr(rb, "read_model_back", broken)
    res = rb.rebuild(root, video, log=quiet)  # a model that does not read back stops before the long decode
    assert res["failed"] == ["model_reads_back"]
    assert sorted(res["not_run"]) == ["decode", "frame_colours", "frames_match_poses", "selection_reproduced"]
    assert not (root / "work" / "frames").exists() and not (root / "work" / "sfm.json").exists()


# ----------------------------------------------------------------------------- the command line
def run_script(*args: str | Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, timeout=600)


def test_script_exits_2_with_one_line_for_a_wrong_use(tmp_path):
    scene = make_scene(n=10)
    write_capture(tmp_path / "caps" / "NOMODEL", scene, 1, main_model=None)
    write_capture(tmp_path / "caps" / "CLIP", scene, 1)
    video = tmp_path / "take.bin"
    video.write_bytes(b"x")
    for clip, word in (("NOMODEL", "no model"), ("ABSENT", "not a capture folder")):
        r = run_script(clip, video, "--captures", tmp_path / "caps")
        assert r.returncode == 2 and r.stdout == "", (r.stdout, r.stderr)
        assert r.stderr.startswith("rebuild_work.py: refused: ") and word in r.stderr and len(r.stderr.strip().splitlines()) == 1
    r = run_script("CLIP", tmp_path / "absent.MOV", "--captures", tmp_path / "caps")
    assert r.returncode == 2 and "not a file" in r.stderr
    assert run_script("CLIP").returncode == 2  # argparse: the video is missing
    assert run_script("CLIP", video, "--rotate", "90").returncode == 2  # there is no flag to turn frames
    assert not (tmp_path / "caps" / "CLIP" / "work").exists()
    if rb.missing_modules():
        r = run_script("CLIP", video, "--captures", tmp_path / "caps")
        assert r.returncode == 2 and "environment-gpu.yml" in r.stderr and not (tmp_path / "caps" / "CLIP" / "work").exists()


def test_module_imports_without_opencv_and_pycolmap():
    code = ("import sys; sys.modules['cv2'] = None; sys.modules['pycolmap'] = None; "
            "import cwar.capture.rebuild as r; print(sorted(m for m in ('cv2', 'pycolmap') if sys.modules.get(m)))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       cwd=str(SCRIPT.parents[2] / "python"))
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stderr


# ----------------------------------------------------------------------------- with the real decoder and pycolmap
def write_avi(path: Path, frames: np.ndarray) -> None:
    import cv2

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (frames.shape[2], frames.shape[1]))
    assert vw.isOpened(), "OpenCV cannot write an MJPG .avi here"
    for fr in frames:
        vw.write(np.ascontiguousarray(fr))
    vw.release()


def test_real_decoder_and_pycolmap_rebuild_a_made_up_capture(tmp_path):
    """The script end to end on a tiny video: exit 0, twice the same, pycolmap reads what train_splat.py reads."""
    pytest.importorskip("cv2")
    pycolmap = pytest.importorskip("pycolmap")
    scene = make_scene()
    video = tmp_path / "take.avi"
    write_avi(video, video_frames(scene))
    root = write_capture(tmp_path / "caps" / "CLIP", scene, video.stat().st_size, drop=(11,))
    r = run_script("CLIP", video, "--captures", tmp_path / "caps")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert r.stdout.strip().splitlines()[-1].startswith("REBUILD OK: ") and "1 of 24 selected frames were not registered" in r.stdout
    work = root / "work"
    res = json.loads((work / "rebuild.json").read_text())
    assert res["failed"] == [] and res["usable"] and all(c["ok"] for c in res["checks"].values()) and len(res["checks"]) == 6
    assert res["checks"]["frame_colours"]["decisive_axes"] == 2 and len(res["frames_sha256"]) == 23
    assert res["checks"]["decode"]["decoded"] == 120 and res["checks"]["decode"]["saved"] == 23
    assert res["checks"]["selection_reproduced"]["sharpest_of_window"] == 23
    assert res["not_rebuilt"]["frame_indices"] == [scene["indices"][11]]
    assert res["checks"]["model_reads_back"]["max_pose_difference"] < 5e-7

    rec = pycolmap.Reconstruction(str(work / "sfm" / "sparse" / "0"))  # as train_splat.py opens it
    names = sorted(rec.image(i).name for i in rec.reg_image_ids())
    assert names == [n for i, n in enumerate(scene["names"]) if i != 11] and len(rec.points3D) == 1500
    cam = rec.cameras[1]
    assert (cam.width, cam.height) == WH and np.allclose(np.asarray(cam.params, float), PRM)
    cols = np.array([p.color for p in rec.points3D.values()])
    assert sorted(map(tuple, cols.tolist())) == sorted(map(tuple, scene["cols"].tolist()))
    assert parse_text_model(work / "sfm" / "sparse" / "0")["points"] == 1500, "the test parser agrees with pycolmap"
    import cv2
    assert cv2.imread(str(work / "frames" / names[0])).shape == (WH[1], WH[0], 3)

    first = tree(work)
    assert run_script("CLIP", video, "--captures", tmp_path / "caps").returncode == 0
    second = tree(work)
    assert sorted(first) == sorted(second)
    assert [k for k in first if k != "rebuild.json" and first[k] != second[k]] == [], "a second run gives the same files"
    r = run_script("CLIP", video, "--captures", tmp_path / "caps", "--skip-frames")
    assert r.returncode == 0 and "REBUILD OK: " in r.stdout and "not run: decode" in r.stdout and "ok     frames_verified" in r.stdout
    assert {k: v for k, v in tree(work).items() if k != "rebuild.json"} == {k: v for k, v in first.items() if k != "rebuild.json"}


def test_real_decoder_failures_exit_1(tmp_path):
    """A landscape video for a portrait capture, another video, a shifted video: exit 1, and what is left behind."""
    pytest.importorskip("cv2")
    pytest.importorskip("pycolmap")
    scene = make_scene()
    frames = video_frames(scene)
    video = tmp_path / "take.avi"
    write_avi(video, frames)
    root = write_capture(tmp_path / "caps" / "CLIP", scene, video.stat().st_size)
    caps = tmp_path / "caps"

    landscape = tmp_path / "landscape.avi"
    write_avi(landscape, frames.transpose(0, 2, 1, 3))
    r = run_script("CLIP", landscape, "--captures", caps)
    assert r.returncode == 1 and "FAILED video_bytes" in r.stdout and "nothing was written" in r.stdout and not (root / "work").exists()
    r = run_script("CLIP", landscape, "--captures", caps, "--allow-other-video")
    assert r.returncode == 1 and "FAILED decode" in r.stdout and "rotation" in r.stdout and not (root / "work").exists()

    r = run_script("CLIP", video, "--captures", caps, "--skip-frames")
    assert r.returncode == 0 and "MODEL ONLY" in r.stdout.strip().splitlines()[-1], r.stdout
    assert run_script("CLIP", video, "--captures", caps).returncode == 0

    shifted = tmp_path / "shifted.avi"
    write_avi(shifted, np.concatenate([frames[1:], frames[-1:]]))
    r = run_script("CLIP", shifted, "--captures", caps, "--allow-other-video")
    assert r.returncode == 1 and "FAILED selection_reproduced" in r.stdout and r.stdout.strip().splitlines()[-1].startswith("REBUILD FAILED: ")
    assert not (root / "work" / "sfm.json").exists()
    assert run_script("CLIP", video, "--captures", caps).returncode == 0 and (root / "work" / "sfm.json").is_file()

    (root / "work" / "sfm.json").write_text(json.dumps({"main_model": 0}))  # as if COLMAP had written it
    r = run_script("CLIP", video, "--captures", caps)
    assert r.returncode == 2 and "--force" in r.stderr
    r = run_script("CLIP", video, "--captures", caps, "--force")
    assert r.returncode == 0 and (root / "work" / "sfm.colmap.json").is_file() and (root / "work" / "sfm" / "sparse" / "0.colmap").is_dir()
    assert len(list((root / "work" / "frames.colmap").iterdir())) == 24 and (root / "work" / "sharpness.colmap.npy").is_file()

    (root / "work" / "rebuild.json").write_text("{}")  # as a rebuild before the hashes were recorded
    r = run_script("CLIP", video, "--captures", caps, "--skip-frames")
    assert r.returncode == 1 and "FAILED frames_verified" in r.stdout and "nothing was written" in r.stdout
    assert "run again without --skip-frames" in r.stdout.strip().splitlines()[-1] and (root / "work" / "sfm.json").is_file()
