"""Rebuild a capture's work folder from the raw video and the committed exports, without running COLMAP again.

`python -m cwar capture` writes, next to each report, the registered camera poses (`cameras.json`, named by source
frame index), the sparse points (`points3D.ply`) and `report.json`, whose "sfm" block is `work/sfm.json` without the
list of registered names. Those hold everything `scripts/real/train_splat.py` and `prep_instance.py` read from the
COLMAP model, so the model is written back from them instead of mapping again (3 h 50 min for one clip):

    work/sfm/sparse/<main>/*.txt   COLMAP text model: one camera, the registered images, the points
    work/frames/<index>.jpg        the registered frames, decoded from the video (JPEG quality 95, as scan_video)
    work/sharpness.npy             the sharpness of every decoded frame (the measure of scan_video)
    work/sfm.json                  report.json["sfm"] + registered_names + a "rebuilt" note; only when every check passed
    work/rebuild.json              what was checked, what was not run, which selected frames are not rebuilt, and the
                                   SHA-256 of every frame of a decode that passed checks 2 and 3

A rebuilt model has no 2D observations and no tracks: it is enough for training and for the instance frame, not for
the analyse and report stages of `cwar capture`, which refuse such a folder (cwar.capture.process.refuse_rebuilt). Frames that were selected but that COLMAP did not register are not
in cameras.json, so they are not rebuilt either.

These checks decide whether the folder may be used (`rebuild` returns them; the script exits 1 when one fails):

1. `video_bytes`: the video has the byte count the report recorded;
2. `decode`: the decoder returns the frame size the cameras describe and the frame count the report recorded, and
   every registered frame was saved;
3. `selection_reproduced`: every registered frame is the sharpest of its window, as when it was selected (the
   measure of `cwar.capture.frames.scan_video`): an off-by-one in the frame index would break this everywhere. It
   is the only check that sees a shift by one video frame;
4. `frames_match_poses`: each tested frame agrees better with its own pose than with a neighbour's (sparse points
   projected into the frame, colour difference), which ties frames to poses and checks the orientation; frames
   for which the two differ by less than 2 grey levels decide nothing. It ties a frame to its pose only to within
   a few video frames: the next video frame of a 60 fps take passes it (IMG_0031, 2026-12-22);
5. `frame_colours`: the colour channels of the frames are the points' channels (red not swapped with blue, colour
   not lost), from the correlation of the two chroma axes between the points and the pixels they project to;
6. `model_reads_back`: pycolmap reads the model back with the same names, poses, camera and number of points.

With `skip_frames` checks 2 and 3 cannot run, so `frames_verified` stands in for them: the frames already in
work/frames must be byte for byte those of the last decode that passed checks 2 and 3 (their hashes are in
work/rebuild.json).

What is refused (`RebuildRefused`, before anything is written): a capture without a model, a joint capture or one
with several clips, several cameras or a camera model other than SIMPLE_RADIAL (the only kind `cwar capture` has
produced, and the only one the colour check and train_splat.py project with), exports that do not belong together,
and a work folder that holds a real COLMAP model (no "rebuilt" note) unless `force`, which moves it aside together
with the frames and the sharpness series it was mapped from.

OpenCV and pycolmap are imported inside the few functions that need them, so this module imports without them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .frames import SHARP_SHORT_SIDE

JPEG_QUALITY = 95  # as scan_video saves the selected frames
REBUILT_KEY = "rebuilt"  # work/sfm.json carries this key when the model was written by this module
SELECTION_MIN_FRACTION = 0.98  # of the registered frames must be the sharpest of their window
MIN_PROJECTED_POINTS = 200  # fewer sparse points in a frame say nothing about its pose
MIN_TESTED_FRAMES = 8
TIE_GREY_LEVELS = 2.0  # two poses whose colour errors differ by less than this are not told apart by a frame
# Chroma (R - B and G - (R + B) / 2) of the pixels under the points must correlate with the points' own by at least
# this much. Measured with frame_colours (40 frames each, 2026-12-22): IMG_0031 0.77 / 0.72, IMG_0030 0.77 / 0.71,
# IMG_1843 0.69 / 0.75; red and blue swapped turns R - B to -0.69 to -0.77 on all three, a grey image gives 0.
MIN_CHROMA_CORRELATION = 0.3
MIN_POINT_CHROMA = 5.0  # grey levels of spread: points with less colour on an axis cannot tell the channels apart
_PLY_LAYOUT = [["float", "x"], ["float", "y"], ["float", "z"], ["uchar", "red"], ["uchar", "green"], ["uchar", "blue"]]
_MODEL_FILES = ("cameras.txt", "images.txt", "points3D.txt")
_REBUILT_HEADER = "# rebuilt from"


class RebuildRefused(Exception):
    """The request cannot or must not be carried out as given; nothing was written (the script exits 2)."""


@dataclass
class Exports:
    """What the committed exports of one capture say, checked to belong together."""

    root: Path
    sfm: dict  # report.json["sfm"]
    meta: dict  # the clip's container metadata ("bytes", "file")
    frames: dict  # the clip's frame scan ("decoded_frames", "window_frames", "selected_frames")
    main: int  # id of the main model: the folder name under work/sfm/sparse
    camera: dict  # {"id", "model", "width", "height", "params"} of the one camera
    names: list[str]  # registered frames, "<index>.jpg", sorted
    w2c: np.ndarray  # [N, 4, 4] world-to-camera, rounded to 7 decimals by the export
    points: np.ndarray  # [P, 3] float64
    colours: np.ndarray  # [P, 3] int64, 0..255

    @property
    def params(self) -> list[float]:
        return [float(v) for v in self.camera["params"]]

    @property
    def indices(self) -> dict[int, str]:
        """Source frame index -> file name of every registered frame."""
        return {int(Path(n).stem): n for n in self.names}

    @property
    def selected(self) -> int:
        """How many frames were selected (and given to COLMAP), registered or not."""
        return int(self.frames.get("selected_frames") or self.sfm.get("images") or len(self.names))


# ----------------------------------------------------------------------------- reading the exports
def read_points_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Points [P, 3] float64 and colours [P, 3] int64 of a PLY written by `cwar.capture.sfm.export_points_ply`.

    Only that layout is read (binary little endian, float x y z, uchar red green blue): any other file is refused
    instead of being read with the wrong offsets.
    """
    path = Path(path)
    with open(path, "rb") as f:
        n, props, fmt, ended = None, [], None, False
        for _ in range(64):
            raw = f.readline()
            if not raw:
                break
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1:]
            elif line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[1:])
            elif line == "end_header":
                ended = True
                break
        if not ended or n is None:
            raise RebuildRefused(f"{path} is not a PLY file with a vertex element")
        if props != _PLY_LAYOUT or fmt != ["binary_little_endian", "1.0"]:
            raise RebuildRefused(f"{path}: unexpected PLY layout {fmt} {props}; only the file cwar capture exports is read")
        data = f.read(n * 15)
    if len(data) != n * 15:
        raise RebuildRefused(f"{path} is cut short: {len(data)} bytes of points, the header announces {n * 15}")
    a = np.frombuffer(data, dtype=np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)]))
    return a["xyz"].astype(np.float64), a["rgb"].astype(np.int64)


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z; w >= 0) of a rotation matrix that was rounded to 7 decimals by the export.

    The rounded matrix is first projected back onto a rotation (SVD): COLMAP normalises what it reads, and a
    quaternion taken from a matrix that is not quite orthogonal would come back as a slightly different pose. The
    branch on the largest diagonal term keeps the division well away from zero for turns near 180 degrees.
    """
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    R = U @ Vt
    if np.linalg.det(R) <= 0:
        raise RebuildRefused("a camera matrix in cameras.json is a reflection, not a rotation")
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def read_exports(root: str | Path) -> Exports:
    """Read report.json, cameras.json and points3D.ply of the capture folder `root`; refuse what cannot be rebuilt.

    Refused, each with the reason: a folder without a report; a joint capture (its report has no model of its
    own); a capture with several clips or with frame names that carry a clip folder (one video cannot give their
    frames); a capture for which COLMAP found no model; several cameras, or a camera model other than
    SIMPLE_RADIAL; exports that disagree with each other (sizes, intrinsics, counts), which would mean that they
    come from different runs.
    """
    root = Path(root)
    if not root.is_dir():
        raise RebuildRefused(f"{root} is not a capture folder: give the clip's name and --captures the folder it is in")
    try:
        return _read_exports(root)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise RebuildRefused(f"{root.name}: report.json or cameras.json is not what cwar capture writes "
                             f"({type(e).__name__}: {e})") from e


def _read_exports(root: Path) -> Exports:
    if not (root / "report.json").is_file():
        raise RebuildRefused(f"{root} has no report.json: only a capture that cwar capture reported on can be rebuilt")
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    clips, sfm = report.get("clips"), report.get("sfm")
    if not isinstance(clips, dict) or not isinstance(sfm, dict):
        raise RebuildRefused(f"{root.name} is a joint capture (or has no sfm block): it has no model of its own; "
                             "rebuild the single clips it was made from")
    if len(clips) != 1:
        raise RebuildRefused(f"{root.name} has {len(clips)} clips ({', '.join(sorted(clips))}): only a capture of "
                             "one video can be rebuilt")
    clip = next(iter(clips.values())) or {}
    meta, frames = clip.get("meta") or {}, clip.get("frames") or {}
    if sfm.get("main_model") is None or not sfm.get("models"):
        raise RebuildRefused(f"COLMAP found no model for {root.name} (report.json lists none): there is nothing to "
                             "rebuild; run python -m cwar capture on the video instead")
    for f in ("cameras.json", "points3D.ply"):
        if not (root / f).is_file():
            raise RebuildRefused(f"{root} has no {f}: the model cannot be rebuilt without the exports")
    main = int(sfm["main_model"])
    model = next((m for m in sfm["models"] if m.get("id") == main), None)
    if model is None:
        raise RebuildRefused(f"{root.name}: report.json names main model {main} but does not describe it")
    cameras = model.get("cameras") or []
    if len(cameras) != 1:
        raise RebuildRefused(f"{root.name}: the model has {len(cameras)} cameras; only a model with one camera can be "
                             "rebuilt (cameras.json does not say which frame has which distortion)")
    cam = cameras[0]
    if cam.get("model") != "SIMPLE_RADIAL":
        raise RebuildRefused(f"{root.name}: camera model {cam.get('model')} is not supported, only SIMPLE_RADIAL "
                             "(what cwar capture uses, and what train_splat.py reads)")
    prm = [float(v) for v in cam["params"]]
    if len(prm) != 4:
        raise RebuildRefused(f"{root.name}: SIMPLE_RADIAL needs 4 parameters, report.json has {len(prm)}")
    cams = json.loads((root / "cameras.json").read_text(encoding="utf-8")).get("cameras") or []
    names = [str(c["name"]) for c in cams]
    if any("/" in n or "\\" in n for n in names):
        raise RebuildRefused(f"{root.name}: the frame names carry a clip folder ({names[0]}): a capture of several "
                             "clips cannot be rebuilt from one video")
    if not names or any(not Path(n).stem.isdigit() for n in names):
        raise RebuildRefused(f"{root.name}: cameras.json must name the frames by their frame number (00123.jpg)")
    if names != sorted(names) or len(set(names)) != len(names) or len({int(Path(n).stem) for n in names}) != len(names):
        raise RebuildRefused(f"{root.name}: the names in cameras.json are not sorted and unique")

    def disagree(what: str) -> RebuildRefused:
        return RebuildRefused(f"{root.name}: cameras.json, points3D.ply and report.json do not belong together "
                              f"({what}); take the three files of one cwar capture run")

    if any((c["width"], c["height"]) != (cam["width"], cam["height"]) for c in cams):
        raise disagree("frame sizes differ")
    if any(abs(c["fx"] - prm[0]) > 1e-2 or abs(c["cx"] - prm[1]) > 1e-2 or abs(c["cy"] - prm[2]) > 1e-2 for c in cams):
        raise disagree("intrinsics differ")
    if len(names) != model.get("registered"):
        raise disagree(f"{len(names)} cameras, {model.get('registered')} registered images")
    w2c = np.array([c["w2c"] for c in cams], dtype=np.float64)
    if w2c.shape != (len(names), 4, 4) or not np.isfinite(w2c).all():
        raise disagree("a pose is not a finite 4 x 4 matrix")
    points, colours = read_points_ply(root / "points3D.ply")
    if len(points) != sfm.get("sparse_points_exported", len(points)):
        raise disagree(f"{len(points)} points in the PLY, {sfm.get('sparse_points_exported')} exported")
    missing = [k for k, d in (("meta.bytes", meta.get("bytes")), ("frames.decoded_frames", frames.get("decoded_frames")),
                              ("frames.window_frames", frames.get("window_frames")),
                              ("sfm.object_frame.cam_dist_median", (sfm.get("object_frame") or {}).get("cam_dist_median")))
               if d is None]
    if missing:
        raise RebuildRefused(f"{root.name}: report.json lacks {', '.join(missing)}, which the checks need")
    return Exports(root=root, sfm=dict(sfm), meta=meta, frames=frames, main=main, camera=cam, names=names, w2c=w2c,
                   points=points, colours=colours)


# ----------------------------------------------------------------------------- the work folder
def work_state(work: str | Path, main: int) -> str:
    """"none", "rebuilt" or "colmap": what `work` holds where the model goes.

    "colmap" is everything that this module did not write itself: a work/sfm.json without the "rebuilt" note, or
    a model folder with other files than the three text files written here (COLMAP's binary model would even be
    read in preference to them). Such a folder cost hours of mapping and must not be replaced silently.
    """
    work = Path(work)
    sparse = work / "sfm" / "sparse" / str(main)
    files = [p for p in sparse.iterdir()] if sparse.is_dir() else []
    ours = True
    if files:
        head = (sparse / "cameras.txt").read_text(encoding="utf-8", errors="replace")[:64] if (sparse / "cameras.txt").is_file() else ""
        ours = all(p.name in _MODEL_FILES and p.is_file() for p in files) and head.startswith(_REBUILT_HEADER)
    sfm_json = work / "sfm.json"
    if sfm_json.is_file():
        try:
            noted = REBUILT_KEY in json.loads(sfm_json.read_text(encoding="utf-8"))
        except (ValueError, TypeError):
            noted = False
        return "rebuilt" if noted and ours else "colmap"
    return "colmap" if not ours else ("rebuilt" if files else "none")


def move_model_aside(work: str | Path, main: int) -> list[str]:
    """Rename a real COLMAP model out of the way (`force`); return what was moved. Nothing is ever deleted.

    work/sfm.json becomes work/sfm.colmap.json and work/sfm/sparse/<main> becomes <main>.colmap, a name that the
    capture stages skip. The frames the model was mapped from go with it (work/frames becomes frames.colmap,
    work/sharpness.npy sharpness.colmap.npy): the rebuild would otherwise write its own frames over them. When such
    a copy is already there the move is refused: two real models are one too many to sort out silently. A rename
    that fails (on Windows, a frame open in a viewer) undoes the ones before it and is refused too.
    """
    work = Path(work)
    sparse = work / "sfm" / "sparse" / str(main)
    moves = []
    sfm_json = work / "sfm.json"
    if sfm_json.is_file():
        try:
            noted = REBUILT_KEY in json.loads(sfm_json.read_text(encoding="utf-8"))
        except (ValueError, TypeError):
            noted = False
        if not noted:
            moves.append((sfm_json, work / "sfm.colmap.json"))
    if sparse.is_dir() and any(sparse.iterdir()):
        moves.append((sparse, sparse.with_name(f"{main}.colmap")))
    if (work / "frames").is_dir() and any((work / "frames").iterdir()):
        moves.append((work / "frames", work / "frames.colmap"))
    if (work / "sharpness.npy").is_file():
        moves.append((work / "sharpness.npy", work / "sharpness.colmap.npy"))
    for _src, dst in moves:
        if dst.exists():
            raise RebuildRefused(f"{dst} already exists: an earlier --force moved a COLMAP model there; move it "
                                 "somewhere else yourself before forcing again")
    done: list[tuple[Path, Path]] = []
    try:
        for src, dst in moves:
            src.rename(dst)
            done.append((src, dst))
    except OSError as e:  # on Windows a frame held open by a viewer locks work/frames
        stuck = []
        for moved, to in reversed(done):  # half a move would leave a folder that work_state takes for an empty one
            try:
                to.rename(moved)
            except OSError:
                stuck.append(f"{to} (was {moved.name})")
        undo = ("everything moved before it was moved back" if not stuck else
                "these could not be moved back and must be renamed by hand: " + ", ".join(stuck))
        raise RebuildRefused(f"{src} could not be moved to {dst.name} ({e.strerror or e}); is a file in it open in "
                             f"another program? {undo}; nothing else was written") from e
    return [f"{src.name} -> {dst.name}" for src, dst in moves]


def write_text_model(sparse: str | Path, ex: Exports) -> None:
    """Write cameras.txt, images.txt and points3D.txt (COLMAP's text model) into `sparse`.

    Images get no 2D points and points no track, which pycolmap reads without complaint. Numbers are written with
    their shortest exact representation, so the poses come back as the export has them. Line ends are "\\n" on
    every platform, as COLMAP writes them.
    """
    sparse = Path(sparse)
    sparse.mkdir(parents=True, exist_ok=True)
    cam = ex.camera
    with open(sparse / "cameras.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{_REBUILT_HEADER} report.json\n{cam['id']} SIMPLE_RADIAL {cam['width']} {cam['height']} "
                + " ".join(repr(v) for v in ex.params) + "\n")
    with open(sparse / "images.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{_REBUILT_HEADER} cameras.json: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, then an empty line (no 2D points)\n")
        for i, (n, M) in enumerate(zip(ex.names, ex.w2c), 1):
            q = quat_wxyz(M[:3, :3])
            f.write(f"{i} {' '.join(repr(float(v)) for v in q)} {' '.join(repr(float(v)) for v in M[:3, 3])} {cam['id']} {n}\n\n")
    with open(sparse / "points3D.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{_REBUILT_HEADER} points3D.ply: POINT3D_ID X Y Z R G B ERROR (no track)\n")
        for i, (p, c) in enumerate(zip(ex.points, ex.colours), 1):
            f.write(f"{i} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {c[0]} {c[1]} {c[2]} 0\n")


def sfm_json(ex: Exports, video_name: str, other_video: dict | None = None) -> dict:
    """The content of work/sfm.json: the report's sfm block, the registered names, and the "rebuilt" note.

    The note is what `work_state` (and a reader) tells a rebuilt folder from a mapped one by. `other_video` is
    recorded when the video did not have the byte count of the report and was accepted on request.
    """
    out = dict(ex.sfm)
    out["registered_names"] = list(ex.names)
    out[REBUILT_KEY] = {"from": "cameras.json, points3D.ply, report.json", "video": video_name,
                        "note": "no 2D observations or tracks: enough for train_splat.py and prep_instance.py, "
                                "not for the analyse/report stages"}
    if other_video:
        out[REBUILT_KEY]["other_video"] = other_video
    return out


def _write_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1))


# ----------------------------------------------------------------------------- checks without OpenCV or pycolmap
def frame_size_error(decoded_wh: tuple[int, int], camera_wh: tuple[int, int]) -> str | None:
    """Why frames of `decoded_wh` cannot be the frames the cameras describe; None when the sizes agree.

    A decoder that ignores the rotation flag of a phone video returns landscape frames for a portrait capture.
    That is named as such and never repaired by turning the frames: which way to turn is a guess, and a wrong
    one gives a splat trained on upside-down views.
    """
    dw, dh = int(decoded_wh[0]), int(decoded_wh[1])
    cw, ch = int(camera_wh[0]), int(camera_wh[1])
    if (dw, dh) == (cw, ch):
        return None
    if (dw, dh) == (ch, cw):
        return (f"the decoder returns {dw} x {dh} frames, the cameras describe {cw} x {ch}: it does not apply the "
                "rotation recorded in the video. Use an OpenCV build that does (opencv-python-headless 5.1 does, see "
                "scripts/real/environment-gpu.yml); the frames are not turned here, because the direction would be a guess")
    return (f"the decoder returns {dw} x {dh} frames, the cameras describe {cw} x {ch}: this is not the video the "
            "capture was made from")


def selected_frames(sharp: np.ndarray, window: int) -> list[int]:
    """The frame `scan_video` keeps in each window of `window` frames: the first of the sharpest."""
    sharp = np.asarray(sharp, dtype=np.float64)
    return [w0 + int(np.argmax(sharp[w0:w0 + window])) for w0 in range(0, len(sharp), window)]


def selection_check(sharp: np.ndarray, registered: list[int], window: int) -> tuple[bool, dict]:
    """Check 3: are the registered frame indices the sharpest of their windows in this decode?

    They were selected that way, so a decoder that drops or repeats a frame, or an index that is off by one, makes
    nearly all of them miss. A few misses are allowed (another decoder build can order two nearly equal frames
    the other way).
    """
    chosen = set(selected_frames(sharp, window))
    hits = [k for k in registered if k in chosen]
    missed = sorted(set(registered) - set(hits))
    ok = bool(registered) and len(hits) >= SELECTION_MIN_FRACTION * len(registered)
    return ok, {"sharpest_of_window": len(hits), "registered": len(registered), "window_frames": int(window),
                "not_reproduced": missed[:12]}


def colour_error(img_rgb: np.ndarray, w2c: np.ndarray, prm: list[float], pts: np.ndarray, cols: np.ndarray,
                 min_points: int = MIN_PROJECTED_POINTS) -> tuple[float | None, int]:
    """Mean absolute colour difference between the sparse points and the pixels they project to (SIMPLE_RADIAL).

    Returns (None, count) when fewer than `min_points` points fall into the image. No occlusion test: hidden
    points raise the error for every pose alike, and only the comparison between poses is used.
    """
    pix, idx = _pixels_under_points(img_rgb, w2c, prm, pts)
    if len(idx) < min_points:
        return None, len(idx)
    return float(np.abs(pix - np.asarray(cols)[idx]).mean()), len(idx)


def _pixels_under_points(img_rgb: np.ndarray, w2c: np.ndarray, prm: list[float], pts: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray]:
    """The pixels [M, 3] int64 that the points in front of the camera project to (SIMPLE_RADIAL), and their indices."""
    f, cx, cy, k = prm
    X = pts @ w2c[:3, :3].T + w2c[:3, 3]
    front = np.flatnonzero(X[:, 2] > 1e-3)
    x, y = X[front, 0] / X[front, 2], X[front, 1] / X[front, 2]
    d = 1 + k * (x * x + y * y)
    u, v = np.floor(f * x * d + cx).astype(int), np.floor(f * y * d + cy).astype(int)
    h, w = img_rgb.shape[:2]
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return img_rgb[v[inb], u[inb]].astype(np.int64), front[inb]


def _chroma(rgb: np.ndarray) -> np.ndarray:
    """[M, 2]: R - B and G - (R + B) / 2, the two axes of colour that brightness does not move."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.c_[rgb[:, 0] - rgb[:, 2], rgb[:, 1] - (rgb[:, 0] + rgb[:, 2]) / 2]


def frame_colours(read_rgb: Callable[[str], np.ndarray | None], names: list[str], w2c: np.ndarray, prm: list[float],
                  pts: np.ndarray, cols: np.ndarray, samples: int = 40,
                  min_points: int = MIN_PROJECTED_POINTS) -> tuple[bool, dict]:
    """Check 5: are the frames' colour channels the channels the points' colours were taken from?

    Pooled over about `samples` frames, the chroma of the pixels under the points must correlate with the points'
    chroma by `MIN_CHROMA_CORRELATION` on each axis along which the points vary by `MIN_POINT_CHROMA` or more: red
    and blue swapped (BGR taken for RGB) turns R - B round, a grey decode leaves none. Red and green swapped is
    caught only where the scene's colours tell G from R: IMG_0030 and IMG_0031 fail it (-0.62, -0.64), IMG_1843
    passes it (0.59). Points with too little colour to tell decide nothing (ok, "decisive_axes" 0).

    Brightness, contrast and a BT.601/BT.709 mix-up are not judged. On correct real frames the pixels are 3 to 35
    grey levels brighter than the points, differently per capture and per channel (no occlusion test, and the
    points' colours come from feature locations), and on IMG_0030 and IMG_0031 the other matrix or range moved the
    mean difference by less than a 20% change of exposure does, and left the chroma correlation within 0.005.
    "bias_rgb" (pixels minus points) is recorded, not judged.
    """
    pix, ref, frames = [], [], 0
    for i in np.unique(np.linspace(0, len(names) - 1, samples).round().astype(int)):
        img = read_rgb(names[i])
        if img is None:
            return False, {"unreadable_frame": names[i]}
        p, idx = _pixels_under_points(img, w2c[i], prm, pts)
        if len(idx) < min_points:
            continue
        frames += 1
        pix.append(p)
        ref.append(np.asarray(cols)[idx])
    if frames < MIN_TESTED_FRAMES:
        return False, {"frames": frames, "needed": MIN_TESTED_FRAMES}
    pix, ref = np.concatenate(pix), np.concatenate(ref)
    cp, cr = _chroma(pix), _chroma(ref)
    spread = cr.std(axis=0)
    corr = []
    for a in range(2):
        dp, dr = cp[:, a] - cp[:, a].mean(), cr[:, a] - cr[:, a].mean()
        den = float(np.sqrt((dp * dp).sum() * (dr * dr).sum()))
        corr.append(float((dp * dr).sum()) / den if den > 0 else 0.0)
    decisive = [a for a in range(2) if spread[a] >= MIN_POINT_CHROMA]
    ok = all(corr[a] >= MIN_CHROMA_CORRELATION for a in decisive)
    return ok, {"frames": frames, "points": int(len(pix)), "chroma_correlation": [round(c, 3) for c in corr],
                "point_chroma_spread": [round(float(s), 2) for s in spread], "decisive_axes": len(decisive),
                "needed": MIN_CHROMA_CORRELATION, "bias_rgb": [round(float(b), 2) for b in (pix - ref).mean(axis=0)]}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frames_verified(frames_dir: str | Path, names: list[str], previous: str | Path) -> tuple[bool, dict, dict | None]:
    """`skip_frames`: are the frames in `frames_dir` those of the last decode that passed checks 2 and 3?

    `previous` is the work/rebuild.json left by the last run: its "frames_sha256" are only ever written by a decode
    that passed `decode` and `selection_reproduced` (or carried on by a run that verified them). A failed decode
    leaves a rebuild.json without them, so frames it saved (perhaps one video frame off, which check 4 cannot see)
    are not taken on. Returns (ok, detail, the hashes to carry on).
    """
    frames_dir = Path(frames_dir)
    try:
        recorded = json.loads(Path(previous).read_text(encoding="utf-8")).get("frames_sha256")
    except (OSError, ValueError, AttributeError):
        recorded = None
    if not isinstance(recorded, dict) or any(n not in recorded for n in names):
        return False, {"error": "work/rebuild.json records no hashes of a decode that passed decode and "
                                "selection_reproduced for these frames: run again without --skip-frames"}, None
    differ = [n for n in names if sha256_file(frames_dir / n) != recorded[n]]
    detail = {"frames": len(names), "differ": len(differ), "first": differ[:12]}
    return not differ, detail, ({n: recorded[n] for n in names} if not differ else None)


def frames_match_poses(read_rgb: Callable[[str], np.ndarray | None], names: list[str], w2c: np.ndarray,
                       prm: list[float], pts: np.ndarray, cols: np.ndarray, far: float, samples: int = 40,
                       min_points: int = MIN_PROJECTED_POINTS) -> tuple[bool, dict]:
    """Check 4: does a frame agree better with its own pose than with the pose of the frame before or after it?

    `read_rgb(name)` returns the saved frame as RGB, or None. About `samples` frames spread over the take are
    tested, and only against neighbours whose camera stood more than `far` away: on the tripod the neighbours
    share the pose and nothing can be told. A frame decides only when the two errors differ by more than
    `TIE_GREY_LEVELS`: at least 8 frames must decide, and 90% of those must prefer their own pose. A frame list
    shifted by one registered frame (a window, 15 to 30 video frames), a mirrored or turned image and a wrong camera
    all fail this. A shift by one video frame does not: on IMG_0031 the frames k + 1 passed (13 of 13 decisive, median
    margin 9.6 against 11.5 for the right frames). Only `selection_check` sees that, or `frames_verified` after it.

    The band for ties is not in the script this module came from, which counted every frame. It was added after
    IMG_1843 (rebuilt on a copy, 2026-12-20): 12 of 14 frames preferred their own pose by 4.5 to 33 grey levels and
    two, next to stretches COLMAP could not register, lost by 0.5 and 0.9 with errors of 65 and 80 for either
    pose, which says that those two frames show little of the model, not that they belong to their neighbours.
    """
    C = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
    tested, own_best, margins = 0, 0, []
    for i in np.unique(np.linspace(0, len(names) - 1, samples).round().astype(int)):
        others = [j for j in (i - 1, i + 1) if 0 <= j < len(names) and np.linalg.norm(C[j] - C[i]) > far]
        if not others:
            continue
        img = read_rgb(names[i])
        if img is None:
            return False, {"unreadable_frame": names[i]}
        own, _n = colour_error(img, w2c[i], prm, pts, cols, min_points)
        alt = [e for e in (colour_error(img, w2c[j], prm, pts, cols, min_points)[0] for j in others) if e is not None]
        if own is None or not alt:
            continue
        tested += 1
        own_best += int(own < min(alt))
        margins.append(min(alt) - own)
    decisive = [m for m in margins if abs(m) > TIE_GREY_LEVELS]
    wins = sum(m > 0 for m in decisive)
    ok = len(decisive) >= MIN_TESTED_FRAMES and wins >= 0.9 * len(decisive)
    return ok, {"tested_moving_frames": tested, "own_pose_best": int(own_best),
                "median_margin_grey_levels": round(float(np.median(margins)), 2) if margins else None,
                "decisive_frames": len(decisive), "decisive_own_pose_best": int(wins)}


def model_reads_back(back: dict, ex: Exports) -> tuple[bool, dict]:
    """Check 6, given what `read_model_back` read: the same names, poses (to 5e-7), camera and number of points."""
    poses = back["poses"]
    diffs = [float(np.abs(poses[n] - M[:3, :4]).max()) for n, M in zip(ex.names, ex.w2c) if n in poses]
    dmax = max(diffs, default=None)
    cam = ex.camera
    ok = (sorted(poses) == ex.names and dmax is not None and dmax < 5e-7 and back["points"] == len(ex.points)
          and len(back["camera_params"]) == 4 and bool(np.allclose(back["camera_params"], ex.params))
          and tuple(back["camera_wh"]) == (cam["width"], cam["height"]))
    return ok, {"registered": len(poses), "expected": len(ex.names), "max_pose_difference": dmax,
                "points": back["points"], "pycolmap": back["version"]}


# ----------------------------------------------------------------------------- the parts that need OpenCV or pycolmap
def missing_modules() -> list[str]:
    """Which of cv2 and pycolmap cannot be imported here (the project's own environment has neither)."""
    return [m for m in ("cv2", "pycolmap") if importlib.util.find_spec(m) is None]


def iter_video_frames(video: str | Path) -> Iterator[np.ndarray]:
    """The frames of `video` in order, BGR, exactly as `scan_video` got them (same call, no seeking)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RebuildRefused(f"cannot open {video} as a video")
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
    finally:
        cap.release()


def frame_sharpness(fr: np.ndarray) -> float:
    """Variance of the Laplacian on a grey copy with a short side of 540 px: the measure of `scan_video`."""
    import cv2

    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    s = SHARP_SHORT_SIDE / min(g.shape)
    small = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else g
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def write_jpeg(path: str | Path, fr: np.ndarray) -> None:
    import cv2

    if not cv2.imwrite(str(path), fr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"could not write {path}")


def read_image_rgb(path: str | Path) -> np.ndarray | None:
    import cv2

    img = cv2.imread(str(path))
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decoder_version() -> str:
    import cv2

    return str(cv2.__version__)


def read_model_back(sparse: str | Path) -> dict:
    """What pycolmap reads from the model folder: {"poses": {name: [3, 4]}, "points", "camera_params", "camera_wh", "version"}."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse))
    poses = {}
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        T = im.cam_from_world() if callable(getattr(im, "cam_from_world", None)) else im.cam_from_world
        poses[im.name.replace("\\", "/")] = np.c_[np.asarray(T.rotation.matrix()), np.asarray(T.translation)]
    cams = list(rec.cameras.values())
    return {"poses": poses, "points": len(rec.points3D), "version": str(pycolmap.__version__),
            "camera_params": [float(v) for v in cams[0].params] if len(cams) == 1 else [],
            "camera_wh": (int(cams[0].width), int(cams[0].height)) if len(cams) == 1 else (0, 0)}


def decode_frames(video: str | Path, frames_dir: str | Path, want: dict[int, str], camera_wh: tuple[int, int],
                  log: Callable[[str], None] = print) -> dict:
    """Decode the whole video once: save the frames whose index is in `want`, measure every frame's sharpness.

    Frames are saved by index, not by being the sharpest of their window, so that a registered frame is rebuilt
    even where this decode would have selected its neighbour (`selection_check` then reports it). Nothing is saved
    when the first frame has another size than the cameras describe: {"error": why} comes back instead.
    """
    frames_dir = Path(frames_dir)
    sharp: list[float] = []
    saved, wh, t0 = 0, None, time.time()
    for i, fr in enumerate(iter_video_frames(video)):
        if wh is None:
            wh = (int(fr.shape[1]), int(fr.shape[0]))
            error = frame_size_error(wh, camera_wh)
            if error:
                return {"error": error, "frame_wh": list(wh), "sharp": np.zeros(0), "saved": 0, "secs": 0}
            frames_dir.mkdir(parents=True, exist_ok=True)
        sharp.append(frame_sharpness(fr))
        if i in want:
            write_jpeg(frames_dir / want[i], fr)
            saved += 1
        if (i + 1) % 1000 == 0:
            log(f"  decoded {i + 1} frames, saved {saved}, {time.time() - t0:.0f} s")
    if wh is None:
        return {"error": f"no frame could be decoded from {video}", "frame_wh": None, "sharp": np.zeros(0), "saved": 0, "secs": 0}
    return {"error": None, "frame_wh": list(wh), "sharp": np.array(sharp), "saved": saved, "secs": round(time.time() - t0)}


# ----------------------------------------------------------------------------- the whole rebuild
def rebuild(root: str | Path, video: str | Path, *, force: bool = False, skip_frames: bool = False,
            allow_other_video: bool = False, log: Callable[[str], None] = print) -> dict:
    """Rebuild `root`/work from `video` and the exports in `root`; return what work/rebuild.json holds.

    The result has "checks" ({name: {"ok", ...}}), "failed" (names), "not_run" ({name: why}), "not_rebuilt" (the
    selected frames COLMAP did not register), "usable" (no check failed, work/sfm.json is there and so is every
    registered frame), "written" (False when a check failed before anything was written: the video's byte
    count, the size of its first frame, or `frames_verified` with no hashes recorded) and, when the frames in
    work/frames are those of a decode that passed checks 2 and 3, "frames_sha256" ({name: hex digest}).

    Order, and why:
    * everything that can be refused is refused first (`RebuildRefused`), then the two checks that need no
      writing, so that a wrong video or a decoder that does not turn the frames leaves the folder untouched;
    * the model is written and read back before the long decode;
    * work/sfm.json is written last and only when no check failed. train_splat.py and prep_instance.py start
      from that file, so a folder that failed a check cannot be trained on by oversight; an earlier rebuilt
      work/sfm.json is removed in that case (its frames may just have been overwritten from another video).

    `skip_frames` writes the model only: the video is not decoded (checks 2 and 3 are not run) and checks 4 and 5
    use the frames already in work/frames; when none of them is there they are not run either, and the result says
    so ("usable" is then False); when only some are there, a check named `frames_present` fails. When all are
    there, they must first pass `frames_verified` (the hashes of the last decode that passed checks 2 and 3, from
    work/rebuild.json). When no hashes are recorded nothing is written: a folder rebuilt before they were recorded
    (2026-12-22), or after a decode that failed, needs one run without `skip_frames` first. When a frame differs
    from its hash, a rebuilt work/sfm.json is removed and rebuild.json records the failure.
    `allow_other_video` accepts a video with another byte count (a re-encoded or re-muxed copy): check 1 is then
    recorded but does not fail, and the other checks decide. `force` moves a real COLMAP model aside, with the
    frames and the sharpness series it was mapped from (`move_model_aside`), instead of refusing.
    """
    root, video = Path(root), Path(video)
    ex = read_exports(root)
    if not video.is_file():
        raise RebuildRefused(f"{video} is not a file: give the raw video of {root.name} "
                             f"(the report names it {ex.meta.get('file', '?')})")
    absent = missing_modules()
    if absent:
        raise RebuildRefused(f"{' and '.join(absent)} cannot be imported in this Python: run the script in the "
                             "environment of scripts/real/environment-gpu.yml")
    work = root / "work"
    state = work_state(work, ex.main)
    if state == "colmap" and not force:
        raise RebuildRefused(f"{work} holds a real COLMAP model (no \"{REBUILT_KEY}\" note in work/sfm.json): it is "
                             "not replaced; give --force to move it aside and rebuild")

    checks: dict[str, dict] = {}
    failed: list[str] = []
    not_run: dict[str, str] = {}
    selected, registered = ex.selected, len(ex.names)
    result = {"clip": root.name, "video": video.name, "checks": checks, "failed": failed, "not_run": not_run,
              "options": {"force": bool(force), "skip_frames": bool(skip_frames), "allow_other_video": bool(allow_other_video)},
              "not_rebuilt": {"selected_frames": selected, "registered_frames": registered,
                              "not_registered": max(0, selected - registered),
                              "missing_spans": ex.sfm.get("missing_spans") or [],
                              "note": "frames that were selected but not registered are not in cameras.json: they have no "
                                      "pose and are not written to work/frames"},
              "usable": False, "written": False}

    def check(name: str, ok: bool, detail: dict) -> bool:
        checks[name] = {"ok": bool(ok), **detail}
        log(("ok     " if ok else "FAILED ") + name + " " + json.dumps(detail))
        if not ok:
            failed.append(name)
        return bool(ok)

    # ---- 1. the video is the one the report describes
    size, recorded = video.stat().st_size, int(ex.meta["bytes"])
    other_video = None
    if size != recorded and allow_other_video:
        other_video = {"bytes": size, "report_bytes": recorded}
        check("video_bytes", True, {"video": size, "report": recorded, "accepted": "--allow-other-video"})
    elif not check("video_bytes", size == recorded, {"video": size, "report": recorded}):
        return result
    # ---- 2, first part: the decoder returns the frames the cameras describe (first frame only, nothing written yet)
    camera_wh = (int(ex.camera["width"]), int(ex.camera["height"]))
    if not skip_frames:
        probe = iter_video_frames(video)
        first = next(probe, None)
        getattr(probe, "close", lambda: None)()  # release the file before the full decode opens it again
        error = f"no frame could be decoded from {video}" if first is None else \
            frame_size_error((first.shape[1], first.shape[0]), camera_wh)
        if error:
            check("decode", False, {"error": error, "frame_wh": None if first is None else [int(first.shape[1]), int(first.shape[0])],
                                    "cameras_wh": list(camera_wh)})
            return result
    # ---- with --skip-frames, the frames already there stand in for checks 2 and 3 only if a decode that passed them
    # wrote them. A real model's frames are moved aside below and never verified. When no hashes are recorded nothing
    # is written (the frames are unverified, not known to be wrong); when frames differ from the recorded hashes they
    # changed since a decode that passed, so the folder is marked failed as after any other check.
    frames_dir = work / "frames"
    verified = None
    if skip_frames and state != "colmap" and all((frames_dir / n).is_file() for n in ex.names):
        ok, detail, verified = frames_verified(frames_dir, ex.names, work / "rebuild.json")
        if not check("frames_verified", ok, detail):
            if "differ" in detail:
                result["written"] = True
                if (work / "sfm.json").is_file() and state == "rebuilt":
                    (work / "sfm.json").unlink()
                    result["removed"] = ["sfm.json"]
                _write_json(result, work / "rebuild.json")
            return result

    # ---- the model, from the exports
    result["written"] = True
    work.mkdir(parents=True, exist_ok=True)
    if state == "colmap":
        result["moved_aside"] = move_model_aside(work, ex.main)
        log("moved aside: " + ", ".join(result["moved_aside"]))
    sparse = work / "sfm" / "sparse" / str(ex.main)
    write_text_model(sparse, ex)
    log(f"model: {registered} images, {len(ex.points)} points -> {sparse}")
    if selected > registered:
        log(f"note: {selected - registered} of {selected} selected frames were not registered by COLMAP: they are not in "
            "cameras.json and are not rebuilt")
    # ---- 6. pycolmap reads it back (before the long decode)
    read_ok = check("model_reads_back", *model_reads_back(read_model_back(sparse), ex))

    if verified is not None:
        result["frames_sha256"] = verified  # carried on: the frames are still those of the decode that passed
    if not read_ok:
        not_run.update({k: "the model did not read back"
                        for k in ("decode", "selection_reproduced", "frames_match_poses", "frame_colours")})
    else:
        # ---- 2 and 3. the frames
        if skip_frames:
            not_run.update({k: "--skip-frames: the video was not decoded" for k in ("decode", "selection_reproduced")})
        else:
            d = decode_frames(video, frames_dir, ex.indices, camera_wh, log)
            if d["error"]:
                check("decode", False, {"error": d["error"], "frame_wh": d["frame_wh"], "cameras_wh": list(camera_wh)})
            else:
                np.save(work / "sharpness.npy", d["sharp"])
                check("decode", len(d["sharp"]) == ex.frames["decoded_frames"] and d["saved"] == registered,
                      {"decoded": len(d["sharp"]), "report": ex.frames["decoded_frames"], "saved": d["saved"],
                       "wanted": registered, "frame_wh": d["frame_wh"], "opencv": decoder_version(), "secs": d["secs"]})
                win = int(ex.frames["window_frames"])
                if check("selection_reproduced", *selection_check(d["sharp"], sorted(ex.indices), win)) \
                        and "decode" not in failed:
                    result["frames_sha256"] = {n: sha256_file(frames_dir / n) for n in ex.names}
                result["not_rebuilt"]["frame_indices"] = sorted(set(selected_frames(d["sharp"], win)) - set(ex.indices))
        # ---- 4 and 5. frames against poses, colours against the points
        absent_frames = [n for n in ex.names if not (frames_dir / n).is_file()]
        if "decode" in failed:
            not_run.update({k: "the decode failed" for k in ("frames_match_poses", "frame_colours")})
        elif skip_frames and len(absent_frames) == registered:
            not_run.update({k: "work/frames has none of the registered frames: run again without --skip-frames"
                            for k in ("frames_match_poses", "frame_colours")})
        elif absent_frames:
            check("frames_present", False, {"missing": len(absent_frames), "registered": registered, "first": absent_frames[:12]})
            not_run.update({k: "registered frames are missing from work/frames"
                            for k in ("frames_match_poses", "frame_colours")})
        else:
            far = 0.02 * float(ex.sfm["object_frame"]["cam_dist_median"])
            check("frames_match_poses", *frames_match_poses(lambda n: read_image_rgb(frames_dir / n), ex.names, ex.w2c,
                                                            ex.params, ex.points, ex.colours, far))
            check("frame_colours", *frame_colours(lambda n: read_image_rgb(frames_dir / n), ex.names, ex.w2c,
                                                  ex.params, ex.points, ex.colours))

    # ---- work/sfm.json only for a folder that passed
    if failed:
        if (work / "sfm.json").is_file() and work_state(work, ex.main) == "rebuilt":
            (work / "sfm.json").unlink()
            result["removed"] = ["sfm.json"]
    else:
        _write_json(sfm_json(ex, video.name, other_video), work / "sfm.json")
        result["usable"] = all((frames_dir / n).is_file() for n in ex.names)  # False for a model without its frames
    _write_json(result, work / "rebuild.json")
    return result
