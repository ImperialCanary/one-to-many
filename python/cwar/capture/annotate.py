"""Hand annotation of a real machine: from a person's clicks to an annotated instance.

The first real transfer was scored against a point the code derives on the target part
(``TargetMap.anchor_point``), 0.3 to 3.7 cm from where a person would point, and against lifted parts named
with one click each. Here a person marks, on photos of the capture, the right spot of every task step (one
click, checked in a second view) and each physical part (a few clicks that a mask source such as SAM turns
into a mask). This module turns that clicks file into what the evaluation and the server score against:

    gt_part.npy     the physical part of every Gaussian of splat.ply (which is never rewritten)
    object.json     parts table, task with its steps, the right spot of every step (anchors_gt)
    live/           the evaluation frames, built from heldout/ (views the splat never saw)
    lifted/         the lifted pieces named after the physical parts they belong to
    guidance.json   the guidance package authored on the lifted map from the marked spots
    annotation/     report.json (everything that was decided), the clicks and task used, masks, check pictures

``annotate_instance`` runs the stages in order; each reads what the earlier ones wrote, so one stage can be run
again alone, and a stage refuses to run on outputs that no longer fit the splat, the clicks or the part map.
The functions under it are plain numpy and run on the CPU.

Pixels: a click is [u, v], the column and row of a pixel of the photo at its native size; the pixel's centre
is (u + 0.5, v + 0.5), as in ``cwar.io.cameras``.
"""
from __future__ import annotations

import difflib
import hashlib
import inspect
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..errors.taxonomy import Tolerances
from ..geometry import part_box
from ..gs.raster import Rasterizer
from ..io.cameras import Camera, load_cameras, save_cameras
from ..io.ply import load_gaussians_ply
from ..lifting.lift import LiftConfig, Lifter, View
from ..lifting.merge import partmap_stamp
from ..lifting.parts import PartMap, distinct_colors
from ..pipeline import GT_PART_FILE, anchor_from_point, author_guidance, guidance_file, load_image
from ..synth.dataset import load_label_png, save_depth_png, save_label_png
from ..util import NumpyJSONEncoder, dump_json, ensure_dir, load_json, log

TASK_FORMAT, CLICKS_FORMAT, REPORT_FORMAT = "cw-task", "cw-clicks", "cw-annotation-report"
STAGES = ("spots", "parts", "object", "live", "names", "guidance")
DEPENDS = {"spots": (), "parts": (), "object": ("spots", "parts"), "live": ("parts",), "names": ("parts",),
           "guidance": ("object",)}
SPLITS = ("train", "heldout")
REST_PART = "body"
SEEN_FILE = "seen.npy"  # in annotation/: the Gaussians some annotated frame saw (the others' labels are not known)
SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")
# the keys of object.json that stage object writes; any other key of an existing file is kept as it is
OBJECT_KEYS = ("category", "instance", "model", "parts", "n_gaussians", "bounds", "up", "task", "anchors_gt", "annotation")
CHANGED = {"splat": "splat.ply changed", "spot_clicks": "the spots in the clicks file changed",
           "part_clicks": "the part clicks in the clicks file changed", "hidden": "the hidden list in the clicks file changed",
           "task": "the task file changed", "spots": "stage spots ran again", "parts": "stage parts ran again",
           "object": "stage object ran again", "partmap": "the part map changed", "lifted": "another part-map folder is used",
           "heldout": "heldout/cameras.json changed", "meta": "the model, category or instance name changed"}


class AnnotationError(ValueError):
    """The clicks, the task or the instance cannot be used as they are. ``problems`` says what to fix, one
    message per problem."""

    def __init__(self, problems: str | list[str], what: str = "annotation") -> None:
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__(f"{what}: " + "; ".join(self.problems))


@dataclass
class AnnotateConfig:
    window_px: int = 4  # a click with no surface under it looks this many pixels around for one
    depth_agree_m: float = 0.01  # nearby depths are the same surface as the nearest one within this ...
    depth_agree_rel: float = 0.02  # ... plus this share of its depth
    edge_warn_m: float = 0.01  # warn when the depths around a click differ by more than this: it sits on a depth edge
    check_tol_px: float | None = None  # second view: allowed reprojection error; None = check_tol_frac of the longer side
    check_tol_frac: float = 0.0125  # 12 px on a 540 x 960 photo, about 1 cm on a machine filling the frame
    check_tol_min_px: float = 3.0
    check_tol_m: float | None = 0.015  # second view: the two clicks, each unprojected in its own view, must lie
    #                                    within this in 3D (half the evaluation's 3 cm) to confirm the spot; None = off
    check_min_parallax_deg: float = 15.0  # a second view closer than this to the first cannot check the depth of
    #                                       the first click: the spot then stays "unchecked"
    occlusion_m: float = 0.03  # second view: visible when |depth - z| < occlusion_m + occlusion_rel * z,
    occlusion_rel: float = 0.02  # the test the evaluation uses (CategoryEval.anchor_truths)
    min_alpha: float = 0.5  # a pixel shows a surface when the splat's opacity there is above this
    min_share: float = 0.5  # a Gaussian is on a part when it is inside the mask in this share of the part's frames that see it
    fill_radius: float = 3.0  # Gaussians no annotated frame sees take the label of the nearest seen one within this
    #                           many median Gaussian spacings; 0 leaves them to the rest part
    name_min_share: float = 0.6  # a lifted piece is named after the physical part holding this share of its Gaussians
    name_min_known: int = 8  # ... counted over the Gaussians an annotated frame saw, of which it needs this many
    name_rest: bool = False  # also name pieces after the rest part
    click_window_px: int = 4  # label-image mask sources: how far a click looks for a labelled pixel
    opacity_min: float = 0.3  # Gaussians that count as surface when a spot's part is looked up, as in the evaluation
    snap_m: float = 0.01  # a spot that lands beside its part, with the part within this, moves onto the part
    same_mask_iou: float | None = 0.9  # two parts' masks in one frame this alike are one mask given to both: neither
    #                                    counts in that frame (resolve_overlaps); None gives it to the smaller one
    spill_ratio: float = 4.0  # warn of a spill when a part's mask is this many times its median size in its other
    spill_cover: float = 0.5  # frames and covers this share of another clicked part's mask there, or when it is
    #                           3 x spill_ratio times that size whatever it covers (a close-up alone stays below)
    keep_bad_spots: bool = False  # True keeps the position of a spot that failed its second view or lies off its part
    tolerances: Tolerances = field(default_factory=Tolerances)
    lift: LiftConfig = field(default_factory=LiftConfig)  # visibility and purity of the per-view votes

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("lift")
        d["lift"] = {k: getattr(self.lift, k) for k in ("min_vis_weight", "min_visibility", "min_purity", "min_labelled")}
        return d


# ----------------------------------------------------------------------------- small helpers
def digest(obj) -> str:
    """Short content digest of a JSON-like value (key order does not matter)."""
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), cls=NumpyJSONEncoder)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def file_digest(path: str | Path) -> str | None:
    """Short digest of a file's bytes; None when there is no such file."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _closest(name: str, known) -> str:
    near = difflib.get_close_matches(str(name), [str(k) for k in known], n=3, cutoff=0.5)
    return f" (closest: {', '.join(near)})" if near else ""


def default_concept(name: str) -> str:
    """The concept of a part when none is given: the last word of its name, so that power_button and
    brew_button are two of a kind (what scripts/real/name_parts.py always did)."""
    return str(name).split("_")[-1]


# ----------------------------------------------------------------------------- the task file (contract 3)
def validate_task(task) -> list[str]:
    """Problems of a task file, each as a message a person can act on (empty when it is usable)."""
    if not isinstance(task, dict):
        return ["the task file must hold one JSON object"]
    out = []
    if task.get("format") != TASK_FORMAT or task.get("version") != 1:
        out.append(f'the task file must start with "format": "{TASK_FORMAT}", "version": 1 '
                   f'(found {task.get("format")!r}, {task.get("version")!r})')
    tid = task.get("id")
    if not isinstance(tid, str) or not SAFE_ID.match(tid):
        out.append(f'"id" must be a name of letters, digits, "_", "." and "-" (found {tid!r}): it names the guidance package')
    if not isinstance(task.get("title"), str) or not task.get("title"):
        out.append('"title" is missing: give the task a title to show in the app')
    parts = task.get("parts")
    names: list[str] = []
    all_named = True  # a part entry without a name is reported once, not again for every step that may be on it
    if not isinstance(parts, list) or not parts:
        out.append('"parts" must list the parts of the task: [{"name", "concept", "label"}, ...]')
        parts = []
    for i, p in enumerate(parts):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p.get("name"):
            out.append(f'parts[{i}]: needs a "name"')
            all_named = False
            continue
        if p["name"] in names:
            out.append(f'parts[{i}]: the part "{p["name"]}" is listed twice')
        names.append(p["name"])
        for key in ("concept", "label"):
            if not isinstance(p.get(key), str) or not p.get(key):
                out.append(f'parts[{i}] ("{p["name"]}"): needs a "{key}"')
    steps = task.get("steps")
    if not isinstance(steps, list) or not steps:
        out.append('"steps" must list the steps of the task: [{"text", "part"}, ...]')
        steps = []
    for k, s in enumerate(steps):
        if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not s.get("text"):
            out.append(f'steps[{k}]: needs a "text"')
            continue
        if not isinstance(s.get("part"), str) or not s.get("part"):
            out.append(f'steps[{k}] ("{s["text"]}"): needs a "part"')
        elif names and all_named and s["part"] not in names:
            out.append(f'steps[{k}] ("{s["text"]}"): its part "{s["part"]}" is not under "parts"{_closest(s["part"], names)}')
    if not isinstance(task.get("rule"), str) or not task.get("rule"):
        out.append('"rule" is missing: write down what counts as the right spot of a step')
    return out


def load_task(path: str | Path) -> dict:
    """Read a task file; raises AnnotationError with every problem found."""
    try:
        task = load_json(path)
    except (OSError, ValueError) as e:
        raise AnnotationError(f"cannot read {path}: {e}", "task") from e
    problems = validate_task(task)
    if problems:
        raise AnnotationError(problems, f"task file {path}")
    return task


# ----------------------------------------------------------------------------- frames
@dataclass
class Frame:
    """One photo of the instance that a click can refer to."""
    name: str  # the image's file name
    split: str  # "train" | "heldout"
    camera: Camera
    path: Path

    @property
    def stem(self) -> str:
        return Path(self.name).stem

    @property
    def key(self) -> str:
        return f"{self.split}-{self.stem}"


class Frames:
    """The photos of an instance: train/ (the views the splat was trained on) and heldout/ (views it never saw)."""

    def __init__(self, instance_dir: str | Path) -> None:
        self.dir = Path(instance_dir)
        self.splits: dict[str, dict[str, Frame]] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        for split in SPLITS:
            cams_file = self.dir / split / "cameras.json"
            if not cams_file.exists():
                continue
            files = {p.stem: p for p in sorted((self.dir / split / "rgb").glob("*")) if p.is_file()}
            found = {}
            for cam in load_cameras(cams_file):
                p = files.get(Path(cam.name).stem)
                if p is not None:
                    found[p.name] = Frame(p.name, split, cam, p)
            self.splits[split] = found

    def names(self, split: str | None = None) -> list[str]:
        return [n for s in SPLITS if split in (None, s) for n in self.splits.get(s, {})]

    def find(self, name: str, split: str | None = None) -> Frame | None:
        """A frame by file name: in the split named, else train first, then heldout. A name without its
        extension is found as well."""
        for s in SPLITS:
            if split not in (None, s):
                continue
            frames = self.splits.get(s, {})
            if name in frames:
                return frames[name]
            for f in frames.values():
                if f.stem == name:
                    return f
        return None

    def image_size(self, frame: Frame) -> tuple[int, int]:
        """(width, height) of the image file."""
        if frame.key not in self._sizes:
            with Image.open(frame.path) as im:
                self._sizes[frame.key] = (int(im.size[0]), int(im.size[1]))
        return self._sizes[frame.key]


# ----------------------------------------------------------------------------- the clicks file (contract 2)
def validate_clicks(clicks, task: dict, frames: Frames | None = None, instance: str | None = None,
                    spots_only: bool = False) -> list[str]:
    """Problems of a clicks file against its task, each as a message a person can act on.

    With ``frames`` the frame names and the frame size are checked against the instance's photos; without,
    only the file itself is checked (the seed files are validated that way). ``instance`` is the name the file
    must be for. ``spots_only``: the file is checked for stage spots alone. That stage reads no part clicks, so
    a part that has a spot and no clicks is no problem then (spots proposed before anybody clicked the parts,
    scripts/real/propose_spots.py); every other stage needs the part clicks and is checked without it.
    """
    if not isinstance(clicks, dict):
        return ["the clicks file must hold one JSON object"]
    out = []
    if clicks.get("format") != CLICKS_FORMAT or clicks.get("version") != 1:
        out.append(f'the clicks file must start with "format": "{CLICKS_FORMAT}", "version": 1 '
                   f'(found {clicks.get("format")!r}, {clicks.get("version")!r})')
    if not isinstance(clicks.get("instance"), str) or not clicks.get("instance"):
        out.append('"instance" is missing: name the machine the clicks were made on')
    elif instance is not None and clicks["instance"] != instance:
        out.append(f'the clicks are for instance "{clicks["instance"]}", but this instance is "{instance}": pass the '
                   'clicks file of this machine (or correct "instance" in the file)')
    if not isinstance(clicks.get("model"), str):
        out.append('"model" is missing: give the product model (two units of one model share it; "" if unknown)')
    if clicks.get("task") != task.get("id"):
        out.append(f'the clicks are for task {clicks.get("task")!r}, but the task file is "{task.get("id")}"')
    size = clicks.get("frame_size")
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(_is_int(x) and x > 0 for x in size)):
        out.append(f'"frame_size" must be [width, height] of the photos in pixels (found {size!r})')
        size = None
    steps = task.get("steps") or []
    task_parts = [p.get("name") for p in task.get("parts") or [] if isinstance(p, dict)]
    used: dict[str, Frame] = {}
    # an instance prepared without held-out views has no test photos: a reference to one cannot be put right by
    # renaming it (the closest names are training views), so such references are reported together, once
    no_heldout = frames is not None and "heldout" not in frames.splits
    to_test: list[tuple[str, bool]] = []  # (where, a hidden mark)

    def frame_of(ref, where: str, heldout_only: bool = False) -> str | None:
        """Check a frame reference; returns what identifies the photo (None when it cannot be told)."""
        name, split = (ref.get("frame"), ref.get("split")) if isinstance(ref, dict) else (None, None)
        if not isinstance(name, str) or not name:
            out.append(f'{where}: needs a "frame" (the file name of the photo that was clicked)')
            return None
        if split not in (None,) + SPLITS:
            out.append(f'{where}: "split" must be "train" or "heldout" (found {split!r})')
            return None
        if frames is None:
            return f"{'heldout' if heldout_only and split is None else split}-{Path(name).stem}"
        fr = frames.find(name, split)
        if fr is None and no_heldout and (heldout_only or split == "heldout"):
            to_test.append((f'{where} ("{name}")', heldout_only))
            return None
        if fr is None and no_heldout and split is None:  # a test photo or a typo: renaming is only one of the fixes
            near = _closest(name, frames.names("train"))
            out.append(f'{where}: frame "{name}" is not in train/rgb of the instance, which has no heldout/ folder (its '
                       'test photos are missing)' + (f'; if the name is a typo of a training photo{near}, correct it'
                                                     if near else ''))
            return None
        if fr is None:
            where_looked = f"{split}/rgb" if split else "train/rgb or heldout/rgb"
            out.append(f'{where}: frame "{name}" is not in {where_looked} of the instance'
                       f'{_closest(name, frames.names(split))}')
            return None
        if heldout_only and fr.split != "heldout":
            out.append(f'{where}: frame "{name}" is a training view; "hidden" lists held-out frames only, because '
                       'live/ is built from heldout/')
        used[fr.key] = fr
        return fr.key

    def px_of(ref, where: str) -> None:
        px = ref.get("px") if isinstance(ref, dict) else None
        if not (isinstance(px, (list, tuple)) and len(px) == 2 and all(_is_int(x) for x in px)):
            out.append(f'{where}: "px" must be [u, v], the column and row of the clicked pixel as whole numbers (found {px!r})')
        elif size is not None and not (0 <= px[0] < size[0] and 0 <= px[1] < size[1]):
            out.append(f'{where}: pixel {list(px)} is outside the frame of {size[0]} x {size[1]}')

    # spots
    spots = clicks.get("spots")
    if not isinstance(spots, list):
        out.append('"spots" must be a list (empty when no spot is marked yet)')
        spots = []
    seen_steps: dict[int, int] = {}
    spot_parts = set()
    mismatch_at, n_mismatch, n_valid = None, 0, 0  # spots whose part is not their step's: the task may be another
    for i, s in enumerate(spots):
        if not isinstance(s, dict):
            out.append(f"spots[{i}]: must be an object")
            continue
        k = s.get("step")
        if not _is_int(k) or not 0 <= k < len(steps):
            out.append(f'spots[{i}]: "step" {k!r} is not a step of the task (in the file steps count from 0 to '
                       f'{len(steps) - 1}; the click page shows them as Step 1 to {len(steps)})')
            where = f"spots[{i}]"
        else:
            # a person reads the step as the click page and the check pictures number it: from 1
            where = f'spots[{i}] (step {k + 1} of {len(steps)}, "{steps[k].get("text")}")'
            n_valid += 1
            if k in seen_steps:
                out.append(f"{where}: step {k + 1} already has a spot (spots[{seen_steps[k]}]): keep one of the two")
            seen_steps.setdefault(k, i)
            if s.get("part") != steps[k].get("part"):
                mismatch_at = len(out) if mismatch_at is None else mismatch_at
                n_mismatch += 1
                out.append(f'{where}: the spot names part {s.get("part")!r}, but the step is on part "{steps[k].get("part")}"')
            else:
                spot_parts.add(s["part"])
        first = frame_of(s, where)
        px_of(s, where)
        chk = s.get("check")
        if chk is not None:
            if not isinstance(chk, dict):
                out.append(f'{where}: "check" must be null or {{"frame", "px"}}')
                continue
            second = frame_of(chk, f"{where}, check")
            px_of(chk, f"{where}, check")
            if first is not None and first == second:
                out.append(f'{where}: the check is in the same frame as the spot; click the spot again in another view')

    if mismatch_at is not None and n_mismatch >= 2 and 2 * n_mismatch > n_valid:
        out.insert(mismatch_at, f"{n_mismatch} of {n_valid} spots name another part than their step: the task file's "
                                "steps are not those the clicks were made with. Use the task file the click page was "
                                "built from")

    # parts
    parts = clicks.get("parts")
    parts_ok = isinstance(parts, list)  # when not, the checks that read the parts would only repeat that
    if not parts_ok:
        out.append('"parts" must be a list of {"name", "clicks"}')
        parts = []
    clicked: list[str] = []
    for i, p in enumerate(parts):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p.get("name"):
            out.append(f'parts[{i}]: needs a "name"')
            continue
        name = p["name"]
        where = f'parts[{i}] ("{name}")'
        if name in clicked:
            out.append(f'{where}: the part is listed twice: put all its clicks in one entry')
        clicked.append(name)
        if name not in task_parts and not (isinstance(p.get("concept"), str) and p.get("concept")):
            out.append(f'{where}: not a part of the task{_closest(name, task_parts)}: correct the name, or give the '
                       'entry a "concept" to add it as an extra part')
        cl = p.get("clicks")
        if not isinstance(cl, list) or not cl:
            out.append(f'{where}: has no clicks; click on the part at least once (label 1)')
            continue
        labels_at: dict[tuple, int] = {}
        for j, c in enumerate(cl):
            cw = f"{where}, clicks[{j}]"
            if not isinstance(c, dict):
                out.append(f"{cw}: must be an object")
                continue
            frame_of(c, cw)
            px_of(c, cw)
            if c.get("label") not in (0, 1) or isinstance(c.get("label"), bool):
                out.append(f'{cw}: "label" must be 1 (on the part) or 0 (not on the part), found {c.get("label")!r}')
                continue
            px = c.get("px")
            if isinstance(px, (list, tuple)) and len(px) == 2:
                at = (c.get("frame"), c.get("split"), px[0], px[1])
                if labels_at.setdefault(at, c["label"]) != c["label"]:
                    out.append(f'{cw}: pixel {list(px)} of "{c.get("frame")}" is clicked both on and off the part')
        readable = all(isinstance(c, dict) and c.get("label") in (0, 1) and not isinstance(c.get("label"), bool) for c in cl)
        if readable and not any(c["label"] == 1 for c in cl):  # an unreadable click is reported above, once
            out.append(f'{where}: has no positive click; click on the part at least once (label 1)')
    for name in sorted(spot_parts - set(clicked)) if parts_ok and not spots_only else ():
        out.append(f'part "{name}" has a spot but no clicks under "parts": click on the part, so that a placement '
                   'can be told to land on it or beside it')

    # hidden
    hidden = clicks.get("hidden", [])
    if not isinstance(hidden, list):
        out.append('"hidden" must be a list of {"frame", "parts"}')
        hidden = []
    seen_hidden = set()
    for i, h in enumerate(hidden):
        where = f"hidden[{i}]"
        if not isinstance(h, dict):
            out.append(f"{where}: must be an object")
            continue
        key = frame_of(h, where, heldout_only=True)  # the photo, however its name is written (file name or stem)
        if key is not None and key in seen_hidden:
            out.append(f'{where}: frame "{h.get("frame")}" is listed twice: put its hidden parts in one entry')
        seen_hidden.add(key)
        hp = h.get("parts")
        if not isinstance(hp, list) or not hp:
            out.append(f'{where}: "parts" must list the parts removed or covered in that frame')
            continue
        for name in hp if parts_ok else ():
            if name not in clicked:
                out.append(f'{where}: part {name!r} has no clicks under "parts"{_closest(name, clicked)}: only a '
                           'labelled part can be hidden')

    if to_test:
        out.append(f"{len(to_test)} reference(s) to test photos ({', '.join(w for w, _ in to_test[:3])}"
                   f"{', ...' if len(to_test) > 3 else ''}), but this instance has no heldout/ folder, so its test photos "
                   "are missing: run scripts/real/prep_instance.py with held-out views, or remove "
                   + ("the hidden marks" if all(h for _, h in to_test) else "those references"))

    # the frame size against the photos that were clicked
    if frames is not None and size is not None:
        for fr in used.values():
            w, h = frames.image_size(fr)
            if (w, h) != (size[0], size[1]):
                out.append(f'"frame_size" is {size[0]} x {size[1]}, but {fr.split}/rgb/{fr.name} is {w} x {h}: clicks '
                           'must be in pixels of the photo at its native size')
            elif (fr.camera.width, fr.camera.height) != (w, h):
                out.append(f'{fr.split}/rgb/{fr.name} is {w} x {h}, but its camera in {fr.split}/cameras.json is '
                           f'{fr.camera.width} x {fr.camera.height}: run scripts/real/prep_instance.py again')
    return out


def load_clicks(path: str | Path, task: dict, frames: Frames | None = None, instance: str | None = None) -> dict:
    """Read a clicks file; raises AnnotationError with every problem found."""
    try:
        clicks = load_json(path)
    except (OSError, ValueError) as e:
        raise AnnotationError(f"cannot read {path}: {e}", "clicks") from e
    problems = validate_clicks(clicks, task, frames, instance)
    if problems:
        raise AnnotationError(problems, f"clicks file {path}")
    return clicks


# ----------------------------------------------------------------------------- spots
def render_depth(ras: Rasterizer, cam: Camera, min_alpha: float = 0.5) -> np.ndarray:
    """Depth of the splat along the optical axis in metres, (H, W) float32; 0 where it shows no surface."""
    out = ras.render(cam, color=False)
    return np.where(out.np("alpha") > min_alpha, out.np("depth"), 0.0).astype(np.float32)


def spot_from_click(depth: np.ndarray, cam: Camera, px, cfg: AnnotateConfig | None = None) -> dict:
    """The 3D point under a clicked pixel, in the instance frame.

    Uses the depth of the clicked pixel when the splat shows a surface there. Otherwise the nearest pixel with
    a surface within ``window_px`` decides which surface is meant, and the depth is the median of the nearby
    depths that agree with it: a plain median over a window that straddles a depth edge would pick a point on
    neither surface. Returns {"position": [x, y, z] | None, "depth_m", "used": "pixel" | "window" | None,
    "n_used", "offset_px" (distance to the nearest pixel with a surface), "edge_m" (spread of the depths in
    the 3 x 3 pixels around the click: large on a depth edge), "why" (when there is no position)}.
    """
    cfg = cfg or AnnotateConfig()
    u, v = int(px[0]), int(px[1])
    H, W = depth.shape
    if not (0 <= u < W and 0 <= v < H):
        return {"position": None, "depth_m": None, "used": None, "n_used": 0, "offset_px": None, "edge_m": None,
                "why": f"pixel [{u}, {v}] is outside the frame of {W} x {H}"}
    valid = np.isfinite(depth) & (depth > 0)
    n3 = depth[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
    n3 = n3[np.isfinite(n3) & (n3 > 0)]
    edge = float(n3.max() - n3.min()) if len(n3) else None
    if valid[v, u]:
        d, used, n_used, off = float(depth[v, u]), "pixel", 1, 0.0
    else:
        w = int(cfg.window_px)
        y0, x0 = max(0, v - w), max(0, u - w)
        win, ok = depth[y0:v + w + 1, x0:u + w + 1], valid[y0:v + w + 1, x0:u + w + 1]
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            return {"position": None, "depth_m": None, "used": None, "n_used": 0, "offset_px": None, "edge_m": edge,
                    "why": f"the splat shows no surface within {w} px of the click"}
        dist2 = (ys + y0 - v) ** 2 + (xs + x0 - u) ** 2
        i = int(np.argmin(dist2))
        d0 = float(win[ys[i], xs[i]])
        near = win[ys, xs]
        agree = near[np.abs(near - d0) <= cfg.depth_agree_m + cfg.depth_agree_rel * d0]
        d, used, n_used, off = float(np.median(agree)), "window", int(len(agree)), float(np.sqrt(dist2[i]))
    X = cam.unproject(np.array([[u + 0.5, v + 0.5]]), np.array([d]))[0]
    return {"position": [float(x) for x in X], "depth_m": d, "used": used, "n_used": n_used, "offset_px": off,
            "edge_m": edge, "why": None}


def check_tolerance_px(cam: Camera, cfg: AnnotateConfig | None = None) -> float:
    """Reprojection error allowed in the second view of a spot, in pixels of that view."""
    cfg = cfg or AnnotateConfig()
    if cfg.check_tol_px is not None:
        return float(cfg.check_tol_px)
    return float(max(cfg.check_tol_min_px, cfg.check_tol_frac * max(cam.width, cam.height)))


def view_angle_deg(position, cam_a: Camera, cam_b: Camera) -> float:
    """The angle at a 3D point between the rays to two cameras, in degrees: the parallax of the two views."""
    X = np.asarray(position, float)
    a, b = np.asarray(cam_a.center, float) - X, np.asarray(cam_b.center, float) - X
    c = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def check_spot(position, cam: Camera, depth: np.ndarray, px, cfg: AnnotateConfig | None = None,
               first_cam: Camera | None = None) -> dict:
    """Check a spot against the same spot clicked in a second view.

    The 3D point is projected into the second view. It must fall inside the image, must not be occluded there
    (the rendered depth at that pixel agrees with the point's depth: the evaluation's visibility test), and must
    land within the pixel tolerance of the second click: failing one of these, the second click contradicts
    the spot ("checked_bad").

    That alone does not confirm the spot's depth. A first click whose depth is centimetres off (a depth edge, a
    thin part) still reprojects within a few pixels in most views. So the second click is unprojected as well,
    and the two 3D points must lie within ``check_tol_m`` of each other; when they do not, the depth of one of
    the two clicks is off and nothing says which (a see-through part renders at another depth in every view),
    so the spot is neither confirmed nor contradicted: "unchecked", with the reason. The same holds for a
    second view from nearly the same direction as the first, where both clicks go through the same rendered
    surface and agree whatever its depth: with ``first_cam`` (the camera of the first click) a view less than
    ``check_min_parallax_deg`` away leaves the spot "unchecked"; without it the angle is not tested (and
    "parallax_deg" is None).

    Returns {"status": "checked_ok" | "checked_bad" | "unchecked", "why", "reprojected_px", "error_px",
    "tol_px", "depth_residual_m" (rendered depth minus the point's depth), "second_position", "distance_m",
    "tol_m", "parallax_deg"}.
    """
    cfg = cfg or AnnotateConfig()
    X = np.asarray(position, float)
    uv, z = cam.project(X[None])
    uv, z = uv[0], float(z[0])
    centre = np.array([px[0] + 0.5, px[1] + 0.5])
    tol = check_tolerance_px(cam, cfg)
    second = spot_from_click(depth, cam, px, cfg)
    out = {"status": "checked_bad", "why": None, "reprojected_px": [float(uv[0]), float(uv[1])],
           "error_px": float(np.linalg.norm(uv - centre)), "tol_px": tol, "depth_residual_m": None,
           "second_position": second["position"],
           "distance_m": None if second["position"] is None else float(np.linalg.norm(np.asarray(second["position"]) - X)),
           "tol_m": cfg.check_tol_m, "parallax_deg": None if first_cam is None else view_angle_deg(X, first_cam, cam)}
    if not cam.in_image(uv[None], np.array([z]))[0]:
        out["why"] = "the spot falls outside the second view" if z > 1e-6 else "the spot is behind the camera of the second view"
        return out
    d = float(depth[int(uv[1]), int(uv[0])])
    if not (np.isfinite(d) and d > 0):
        out["why"] = "the splat shows no surface where the spot falls in the second view"
        return out
    out["depth_residual_m"] = d - z
    if abs(d - z) >= cfg.occlusion_m + cfg.occlusion_rel * z:
        side = "in front of" if d < z else "behind"
        out["why"] = (f"occluded in the second view: the surface there is {abs(d - z) * 100:.1f} cm {side} the spot "
                      "(the first click may sit on a depth edge, or the spot cannot be seen from that side)")
        return out
    if out["error_px"] > tol:
        out["why"] = f"the spot falls {out['error_px']:.1f} px from the second click (allowed: {tol:.1f} px)"
        return out
    if cfg.check_tol_m is not None and out["distance_m"] is not None and out["distance_m"] > cfg.check_tol_m:
        out["status"] = "unchecked"
        out["why"] = (f"the two clicks are {out['distance_m'] * 100:.1f} cm apart in 3D (allowed: "
                      f"{cfg.check_tol_m * 100:.1f} cm): the depth of one of them is off (a depth edge, a thin or "
                      "see-through part), so the second view does not confirm the spot")
        return out
    if out["parallax_deg"] is not None and out["parallax_deg"] < cfg.check_min_parallax_deg:
        out["status"] = "unchecked"
        out["why"] = (f"the second view is only {out['parallax_deg']:.0f} degrees from the first (needed: "
                      f"{cfg.check_min_parallax_deg:.0f}): it is too close to check the depth of the spot")
        return out
    out["status"] = "checked_ok"
    return out


def anchors_from_spots(task: dict, spots: dict[int, dict], table: list[dict], keep_bad: bool = False) -> list[dict]:
    """anchors_gt of object.json: one entry per task step, in step order.

    ``spots`` maps a step (counted from 0) to its record from the spots stage. A step without a marked spot,
    whose click found no surface, or whose part is not in the parts table has position and part_id null (a
    reader skips it); "why" says which. So has a spot whose second view contradicted it ("checked_bad"), unless
    ``keep_bad``: no reader looks at the status, so a point the check found inconsistent must not become the
    truth that placements are scored against. Its point is kept as "clicked_position".
    """
    ids = {p["name"]: int(p["id"]) for p in table}
    out = []
    for k, st in enumerate(task["steps"]):
        rec = dict(spots.get(k) or {})
        pid, pos = ids.get(st["part"]), rec.get("position")
        why = rec.get("why")
        if not rec:
            why = "no spot is marked for this step"
        elif pid is None and pos is not None:
            why = f'part "{st["part"]}" has no clicks, so it is not in the parts table'
        if pos is None or pid is None:
            pid = pos = None
        status = rec.get("status", "no_spot") if pos is not None else "no_spot"
        clicked = None
        if status == "checked_bad" and not keep_bad:
            why = f"the second view did not confirm the spot: {(rec.get('check') or {}).get('why')}"
            clicked, pid, pos = pos, None, None
        entry = {"step": k, "part": st["part"], "part_id": pid, "position": pos, "status": status, "why": why}
        if clicked is not None:
            entry["clicked_position"] = clicked
        for key in ("frame", "split", "px", "depth_m", "used", "n_used", "offset_px", "edge_m", "check", "note"):
            if key in rec:
                entry[key] = rec[key]
        out.append(entry)
    return out


# ----------------------------------------------------------------------------- mask sources
class LabelMaskSource:
    """Masks read off a label image of the frame: the union of the labels under the positive clicks, minus
    those under the negative ones.

    With the lifted part map rendered into the frame this is what scripts/real/name_parts.py does with one
    click; the tests use it with ground-truth label images. ``labels_of(frame)`` returns an (H, W) integer
    image in which negative values mean "nothing here".
    """

    def __init__(self, labels_of, name: str = "labels", window_px: int = 4) -> None:
        self.labels_of, self.name, self.window = labels_of, name, int(window_px)
        self._cache: dict[str, np.ndarray] = {}

    def info(self) -> dict:
        return {"name": self.name, "impl": "label-image", "window_px": self.window}

    def label_at(self, lab: np.ndarray, x: float, y: float) -> int | None:
        """The label under a point; without one there, the most frequent label in the window around it."""
        H, W = lab.shape
        u, v = int(np.floor(x)), int(np.floor(y))
        if not (0 <= u < W and 0 <= v < H):
            return None
        if lab[v, u] >= 0:
            return int(lab[v, u])
        w = self.window
        win = lab[max(0, v - w):v + w + 1, max(0, u - w):u + w + 1].ravel()
        win = win[win >= 0]
        return int(np.bincount(win).argmax()) if len(win) else None

    def mask(self, image: np.ndarray, points, labels, frame: Frame | None = None) -> np.ndarray:
        if frame is None:
            raise ValueError(f"the {self.name!r} mask source needs to know the frame")
        if frame.key not in self._cache:
            self._cache[frame.key] = np.asarray(self.labels_of(frame)).astype(np.int64)
        lab = self._cache[frame.key]
        pts, lbl = np.asarray(points, float).reshape(-1, 2), np.asarray(labels).reshape(-1)
        on = {self.label_at(lab, x, y) for (x, y), l in zip(pts, lbl) if l == 1} - {None}
        off = {self.label_at(lab, x, y) for (x, y), l in zip(pts, lbl) if l == 0} - {None}
        return np.isin(lab, sorted(on - off)) if on - off else np.zeros(lab.shape, bool)


def lifted_mask_source(pm: PartMap, ras: Rasterizer, cfg: AnnotateConfig | None = None) -> LabelMaskSource:
    """Mask source "lifted": the lifted parts under the clicks, rendered into the clicked frame."""
    cfg = cfg or AnnotateConfig()
    return LabelMaskSource(lambda fr: ras.render_labels(fr.camera, pm.gaussian_part, pm.n_parts, min_alpha=cfg.min_alpha),
                           name="lifted", window_px=cfg.click_window_px)


def call_mask(source, image: np.ndarray, points: np.ndarray, labels: np.ndarray, frame: Frame) -> np.ndarray:
    """One mask from a source: ``source.mask(image, points, labels)`` -> bool (H, W). Points are pixel centres
    (x, y); labels 1 = on the part, 0 = not on it. A source that takes ``frame`` is given the frame as well."""
    fn = source.mask if hasattr(source, "mask") else source
    try:
        params = inspect.signature(fn).parameters
        takes_frame = "frame" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        takes_frame = False
    m = fn(image, points, labels, frame=frame) if takes_frame else fn(image, points, labels)
    m = np.asarray(m)
    if m.shape != image.shape[:2]:
        raise ValueError(f"the mask source returned a mask of shape {m.shape} for an image of {image.shape[:2]}")
    return m.astype(bool)


# ----------------------------------------------------------------------------- part labels on the Gaussians
def resolve_overlaps(masks: dict[int, np.ndarray], same_iou: float | None = 0.9) -> tuple[np.ndarray, list[dict]]:
    """One label image from the masks of several parts in a frame: 0 = no mask, p + 1 = part p.

    Where two masks overlap, the pixels go to the smaller mask (a button on a panel: SAM's panel mask often
    includes the button). Every overlap is returned as {"parts": [larger, smaller], "pixels", "given_to", "iou"}.

    Two masks whose IoU is at least ``same_iou`` are not a part inside another but one mask given to both (SAM
    took a tray and the grate on it as one thing): the smaller-mask rule would hand the whole region to
    whichever is smaller by a few pixels, and the frame would then vote against the other part everywhere. Both
    parts are left out of such a frame instead (their pixels stay 0 unless a third part claims them); the
    entry says "same": true and "given_to": None. The caller must leave them out of the frame's present parts
    as well. ``same_iou`` None keeps the smaller-mask rule for every overlap (the behaviour before).
    """
    sizes = {p: int(masks[p].sum()) for p in masks}
    order = sorted(masks, key=lambda p: (-sizes[p], p))  # largest first, so the smaller paints over it
    shape = next(iter(masks.values())).shape if masks else (1, 1)
    lab = np.zeros(shape, np.int32)
    overlaps, same = [], set()
    for i, p in enumerate(order):
        for q in order[:i]:
            n = int((masks[p] & masks[q]).sum())
            if n:
                iou = n / max(sizes[p] + sizes[q] - n, 1)
                if same_iou is not None and iou >= same_iou:
                    same |= {p, q}
                    overlaps.append({"parts": [int(q), int(p)], "pixels": n, "given_to": None, "iou": iou, "same": True})
                else:
                    overlaps.append({"parts": [int(q), int(p)], "pixels": n, "given_to": int(p), "iou": iou})
    for p in order:
        if p not in same:
            lab[masks[p]] = p + 1
    for o in overlaps:  # pixels that a part left out of the frame would have had go to the other part
        if not o.get("same") and o["given_to"] in same:
            o["given_to"] = o["parts"][0] if o["parts"][0] not in same else None
    return lab, overlaps


def vote_part_labels(lifter: Lifter, views: list[tuple[Camera, np.ndarray, list[int]]], n_parts: int,
                     min_share: float = 0.5) -> tuple[np.ndarray, dict]:
    """Part labels of the Gaussians from per-frame masks, with visibility.

    ``views`` holds, per annotated frame, (camera, label image with 0 = no mask and p + 1 = part p, the parts
    that have a mask in the frame). The per-view labels of the Gaussians come from ``Lifter.votes`` (a Gaussian
    is observed when it is not occluded, and inside a mask when the mask holds most of its footprint). Only
    frames with a mask for part p vote on p: a Gaussian qualifies for p when, among those frames in which it is
    observed, the share in which it lies inside p's mask is at least ``min_share``.

    Several parts can qualify, because they are voted on by different frames: a panel clicked in a frame where
    the button on it was not clicked has a mask that includes the button, and nothing in that frame says so.
    A larger part's share is therefore no evidence against a smaller part. Among the parts that hold the
    Gaussian in most of their own frames (more than half), the one that claims fewer Gaussians takes it, the
    rule ``resolve_overlaps`` applies inside a frame; so 2 of the button's 3 frames are not out-voted by 1 of 1
    of the panel, nor 1 of 1 by 3 of 3. A part that holds it in exactly half of its frames (one mask of two
    took too much) gets it only when no part has a majority; then the best share wins, and a tie goes to the
    smaller part. (The rule of the first version, the best raw share with ties to the smaller part, gave the
    button's Gaussian to the panel in the first case.)

    Returns (labels (N,) int32 with -1 = no part, {"observed": (P, N) frames of p that see the Gaussian,
    "inside": (P, N), "seen": (N,) observed in any annotated frame, "claimed": (P,) Gaussians each part
    qualified for, "lost": (P,) of those, how many went to another part}).
    """
    N = lifter.g.n
    observed = np.zeros((n_parts, N), np.int32)
    inside = np.zeros((n_parts, N), np.int32)
    seen = np.zeros(N, bool)
    for cam, lab, present in views:
        per = lifter.votes([View(camera=cam, labels=np.asarray(lab, np.int32))], None)[0][0]
        obs = per >= 0
        seen |= obs
        for p in present:
            observed[p] += obs
            inside[p] += per == p + 1
    share = inside / np.maximum(observed, 1)
    cand = (observed > 0) & (share >= min_share) & (inside > 0)
    claimed = cand.sum(1)
    order = np.lexsort((np.arange(n_parts), claimed))  # fewest claimed Gaussians first, then the lower id
    rank = np.empty(n_parts, np.int64)
    rank[order] = np.arange(n_parts)
    sure = cand & (2 * inside > observed)  # inside the part's mask in most of the part's frames that see it
    pool = np.where(sure.any(0, keepdims=True), sure, cand) if n_parts else cand  # the parts that compete
    score = np.where(pool, np.where(sure, 1.0, share), -1.0)
    tie = pool & (score >= score.max(0, keepdims=True) - 1e-9) if n_parts else cand
    best_rank = np.where(tie, rank[:, None], n_parts).min(0) if n_parts else np.zeros(N, np.int64)
    labels = np.full(N, -1, np.int32)
    has = best_rank < n_parts
    labels[has] = order[best_rank[has]]
    won = np.bincount(labels[has], minlength=n_parts) if n_parts else np.zeros(0, np.int64)
    return labels, {"observed": observed, "inside": inside, "seen": seen, "claimed": claimed, "lost": claimed - won}


def fill_unseen(labels: np.ndarray, seen: np.ndarray, means: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Give Gaussians that no annotated frame sees the label of the nearest seen Gaussian within ``radius``.

    A splat has Gaussians just behind every surface, which no view observes. Left to the rest part they
    would sit between a part's surface and a placement on it, and the placement would be scored as landing on
    the rest part. A seen neighbour without a part passes "no part" on. Returns (labels, filled (N,) bool).
    """
    from scipy.spatial import cKDTree

    out = labels.copy()
    filled = np.zeros(len(labels), bool)
    src, dst = np.nonzero(seen)[0], np.nonzero(~seen)[0]
    if radius <= 0 or len(src) == 0 or len(dst) == 0:
        return out, filled
    d, j = cKDTree(means[src]).query(means[dst], k=1, distance_upper_bound=radius)
    ok = np.isfinite(d)
    out[dst[ok]] = labels[src[j[ok]]]
    filled[dst[ok]] = out[dst[ok]] >= 0
    return out, filled


def parts_table(task: dict, clicks: dict, rest: str | None = REST_PART) -> list[dict]:
    """The parts table of object.json: ids equal to list indices; the task's parts that were clicked, in the
    task's order, then other clicked parts, then the rest part (unless a clicked part already has its name).
    A part that was never clicked is not in the table: nothing says the machine has it."""
    known = {p["name"]: p for p in task["parts"]}
    clicked = {p["name"]: p for p in clicks.get("parts", [])}
    rows = [dict(known[n]) for n in known if n in clicked]
    for n, p in clicked.items():
        if n not in known:
            rows.append({"name": n, "concept": p.get("concept") or default_concept(n),
                         "label": p.get("label") or n.replace("_", " ")})
    if rest and rest not in clicked:
        rows.append({"name": rest, "concept": rest, "label": rest.replace("_", " ")})
    return [{"id": i, "name": r["name"], "concept": r["concept"], "label": r.get("label") or r["name"].replace("_", " ")}
            for i, r in enumerate(rows)]


# ----------------------------------------------------------------------------- names for the lifted parts
def name_lifted_parts(pm: PartMap, gt_part: np.ndarray, table: list[dict], min_share: float = 0.6,
                      rest: str | None = REST_PART, name_rest: bool = False, largest_only: bool = False,
                      known: np.ndarray | None = None, min_known: int = 8) -> dict:
    """Name the lifted parts after the physical parts they belong to (in place; the caller saves the map).

    All names are cleared first. A lifted part then takes the name, concept and label of the physical part
    that holds at least ``min_share`` of its Gaussians. By default every such piece is named, not only the
    largest: the merge treats equal names as one part, and the calibration maps every named piece to its
    physical part. The rest part names nothing unless ``name_rest``. Every lifted part also gets
    ``gt = {"id", "name", "concept", "share"}``, the physical part holding most of it.

    ``known`` (N,) bool marks the Gaussians whose label was decided by a frame that saw them. The others
    carry the rest part's label only because no annotated frame showed them, so they say nothing about a
    piece: with ``known`` the shares are counted over the known Gaussians, of which a piece needs
    ``min_known`` to be named. Without it every labelled Gaussian counts.

    Returns {"parts": {name: {"pieces": [lifted ids], "gaussians", "covered" (share of the physical part's
    Gaussians inside its named pieces)}}, "unmatched": [physical parts without a piece: the part matcher
    cannot find them], "named", "lifted_parts"}. A part without a piece also gets "closest": the lifted piece
    holding most of its Gaussians, {"piece", "holds" (that share of the part), "share" (the part's share of the
    piece), "known" (the piece's Gaussians counted), "makeup" ([[part name, share of the piece], ...], largest
    first)}, so that a person can see why it was not named: a piece shared with a larger part, or too few
    Gaussians seen.
    """
    z = np.asarray(pm.gaussian_part)
    gt = np.asarray(gt_part)
    if z.shape != gt.shape:
        raise AnnotationError(f"the part map has {len(z)} Gaussians and the labels {len(gt)}: the map was lifted on "
                              "another splat. Run the lifting again (python -m cwar lift), then stage names")
    P, Q = pm.n_parts, len(table)
    counts = np.ones(len(gt), bool) if known is None else np.asarray(known, bool)
    if counts.shape != gt.shape:
        raise AnnotationError(f"{len(counts)} known flags for {len(gt)} Gaussians: run stage parts again")
    inter = np.zeros((P, Q), np.int64)
    ok = (z >= 0) & (gt >= 0) & counts
    np.add.at(inter, (z[ok], gt[ok]), 1)
    size = np.bincount(z[(z >= 0) & counts], minlength=P)
    need = 1 if known is None else max(1, int(min_known))
    pieces: dict[int, list[int]] = {q: [] for q in range(Q)}
    for p in pm.parts:
        p.name = p.concept = p.label = ""
        p.gt = None
        if Q == 0 or size[p.id] == 0:
            continue
        q = int(inter[p.id].argmax())
        share = float(inter[p.id, q] / size[p.id])
        if inter[p.id, q] == 0:
            continue
        p.gt = {"id": q, "name": table[q]["name"], "concept": table[q]["concept"], "share": share}
        if share >= min_share and size[p.id] >= need and (name_rest or table[q]["name"] != rest):
            pieces[q].append(p.id)
    if largest_only:
        pieces = {q: sorted(ids, key=lambda i: -inter[i, q])[:1] for q, ids in pieces.items()}
    total = np.bincount(gt[(gt >= 0) & counts], minlength=Q)
    report = {}
    for q, ids in pieces.items():
        t = table[q]
        for i in ids:
            pm.parts[i].name, pm.parts[i].concept, pm.parts[i].label = t["name"], t["concept"], t.get("label", t["name"])
        if t["name"] == rest and not name_rest:
            continue
        report[t["name"]] = {"pieces": [int(i) for i in ids], "gaussians": int(total[q]),
                             "covered": float(inter[ids, q].sum() / total[q]) if total[q] and ids else 0.0}
        if not ids and inter[:, q].sum():
            best = int(inter[:, q].argmax())
            report[t["name"]]["closest"] = {"piece": best, "holds": float(inter[best, q] / inter[:, q].sum()),
                                            "share": float(inter[best, q] / max(size[best], 1)), "known": int(size[best]),
                                            "makeup": piece_makeup(inter[best], table)}
    return {"parts": report, "unmatched": [n for n, r in report.items() if not r["pieces"]],
            "named": int(sum(len(r["pieces"]) for r in report.values())), "lifted_parts": P}


def unnamed_part_warning(name: str, closest: dict | None, min_share: float, need: int) -> str | None:
    """Why a physical part got no lifted piece, from its "closest" record (name_lifted_parts). A piece is named
    after the part holding most of it, so a part that is not the largest share stays unnamed at any min_share;
    a lower one helps only when it is."""
    c = closest
    if c is None:
        return f"{name}: no lifted piece holds any of its Gaussians"
    largest = c["makeup"][0][0]
    if c["share"] < min_share or largest != name:
        short = c["share"] < min_share
        return (f"{name}: lifted piece {c['piece']} holds {c['holds']:.0%} of it but is "
                + (f"only {c['share']:.0%} {name} ({makeup_text(c['makeup'])}; needed {min_share:.0%})" if short else
                   f"{c['share']:.0%} {name} ({makeup_text(c['makeup'])}), and a piece is named after its largest share")
                + ": the lifting put it in one piece with its neighbour. Clicks cannot change this unless the part's "
                "labels are too small; "
                + ("a finer lifting can, or a lower --name-min-share" if largest == name else
                   f"a finer lifting can (no --name-min-share can: {largest} is the larger share of the piece)"))
    if c["known"] < need:
        return (f"{name}: lifted piece {c['piece']} is {c['share']:.0%} {name}, but only {c['known']} of its "
                f"Gaussians were seen by an annotated frame (needed {need}): click the part in more photos")
    return None


def piece_makeup(row: np.ndarray, table: list[dict], top: int = 3) -> list[list]:
    """What a lifted piece is made of: [[physical part name, share of the piece's Gaussians], ...], largest first,
    from its row of Gaussian counts per physical part."""
    row = np.asarray(row, float)
    tot = row.sum()
    if tot <= 0:
        return []
    order = [int(q) for q in np.argsort(-row, kind="stable")[:top] if row[q] > 0]
    return [[table[q]["name"], float(row[q] / tot)] for q in order]


def makeup_text(makeup: list[list]) -> str:
    return ", ".join(f"{share:.0%} {name}" for name, share in makeup)


# ----------------------------------------------------------------------------- live frames from held-out views
def build_live(instance_dir: str | Path, ras: Rasterizer, gt_part: np.ndarray, table: list[dict],
               hidden: dict[str, list[str]] | None = None, cfg: AnnotateConfig | None = None) -> dict:
    """Write <instance>/live/, the evaluation frames, from heldout/ (never from train/: the splat was fitted
    to those views, so a placement scored there is scored in-sample).

    Per held-out view: the photo as rgb/<stem>.png, depth/<stem>.png rendered from the splat (uint16
    millimetres along the optical axis, 0 where the splat shows no surface) and gt/<stem>.png, the physical
    parts rendered from the Gaussian labels (0 = background, k + 1 = part k). ``hidden`` maps a frame's stem to
    the parts removed or covered in it: their pixels get label 0 and depth 0 there, because the splat still
    shows a part the photo does not. It is written to live/hidden.json.
    """
    cfg = cfg or AnnotateConfig()
    inst = Path(instance_dir)
    src = inst / "heldout"
    if not (src / "cameras.json").exists():
        raise AnnotationError(
            f"{inst.as_posix()} has no heldout/ views, and live/ is never built from train/ (the splat was trained on "
            "those). Train the splat with held-out views (scripts/real/train_splat.py ... --holdout-every N "
            "[--heldout-frames a,b,c]), run scripts/real/prep_instance.py again, then lift and annotate again; or "
            "leave the stage out (--stages spots,parts,object,names,guidance)", "live")
    cams = load_cameras(src / "cameras.json")
    files = {p.stem: p for p in sorted((src / "rgb").glob("*")) if p.is_file()}
    missing = [c.name for c in cams if Path(c.name).stem not in files]
    if missing:
        raise AnnotationError(f"heldout/rgb has no image for {', '.join(missing[:5])}: run scripts/real/prep_instance.py "
                              "again", "live")
    ids = {p["name"]: int(p["id"]) for p in table}
    hidden = {Path(k).stem: list(v) for k, v in (hidden or {}).items()}
    unknown = sorted({n for names in hidden.values() for n in names} - set(ids))
    if unknown:
        raise AnnotationError(f"hidden parts without labels: {', '.join(unknown)}", "live")
    not_listed = sorted(set(hidden) - {Path(c.name).stem for c in cams})
    if not_listed:
        raise AnnotationError(f"hidden frames that are not in heldout/: {', '.join(not_listed)}", "live")
    out = inst / "live"
    for sub in ("rgb", "depth", "gt"):  # frames of an earlier run that heldout/ no longer lists
        for old in (out / sub).glob("*.png"):
            old.unlink()
        ensure_dir(out / sub)
    (out / "hidden.json").unlink(missing_ok=True)
    zeroed = {}
    for cam in cams:
        stem = Path(cam.name).stem
        photo = files[stem]
        with Image.open(photo) as im:
            if im.size != (cam.width, cam.height):
                raise AnnotationError(f"heldout/rgb/{photo.name} is {im.size[0]} x {im.size[1]}, but its camera is "
                                      f"{cam.width} x {cam.height}: run scripts/real/prep_instance.py again", "live")
            if photo.suffix.lower() == ".png":
                shutil.copyfile(photo, out / "rgb" / f"{stem}.png")
            else:
                im.convert("RGB").save(out / "rgb" / f"{stem}.png")
        depth = render_depth(ras, cam, cfg.min_alpha)
        lab = ras.render_labels(cam, gt_part, len(table), min_alpha=cfg.min_alpha) + 1
        if stem in hidden:
            gone = np.isin(lab, [ids[n] + 1 for n in hidden[stem]])
            lab[gone] = 0
            depth[gone] = 0.0
            zeroed[stem] = int(gone.sum())
        save_depth_png(out / "depth" / f"{stem}.png", depth)
        save_label_png(out / "gt" / f"{stem}.png", lab)
    save_cameras(out / "cameras.json", cams)
    if hidden:
        dump_json(hidden, out / "hidden.json")
    return {"frames": len(cams), "from": "heldout", "hidden": hidden, "hidden_pixels": zeroed}


# ----------------------------------------------------------------------------- check pictures
def _palette(n: int) -> np.ndarray:
    return (distinct_colors(max(n, 1)) * 255).astype(np.uint8)


def check_picture(image: np.ndarray, table: list[dict], masks: np.ndarray | None = None, clicks: list[dict] | None = None,
                  spots: list[dict] | None = None, rendered: np.ndarray | None = None,
                  projected: list[dict] | None = None, rest: str | None = REST_PART) -> Image.Image:
    """A picture for checking the annotation of one frame by eye.

    Left: the photo with the masks of the clicked parts tinted (``masks``: 0 = none, k + 1 = part k), the part
    clicks (dot = on the part, cross = not on it) and the spots clicked in this frame (ring = the spot, square
    = its second-view check; the number is the step, counted from 1, and steps that share a spot are numbered
    together, "2, 10"). Right, when ``rendered`` is given: the
    photo with the Gaussian labels rendered into the view (same encoding; the rest part is left untinted) and
    the 3D spots projected into it, so that a mask that took the wrong extent or a spot that moved shows.

    ``projected``: {"step", "uv", "status", "used" (default True), "hidden" (default False)}. The ring's colour
    is what the truth does with the spot: green checked, amber unchecked (both used), red not used (with "not
    used"; drawn where it was clicked). A spot hidden from this view (behind the machine, by the evaluation's
    visibility test) is a grey dashed ring marked "(hidden)", so that it is not read as lying on the surface
    in front of it. The legend sits on a dark box.
    """
    pal = _palette(len(table))
    H, W = image.shape[:2]

    def tint(lab: np.ndarray | None) -> np.ndarray:
        out = image[..., :3].astype(np.float32).copy()
        if lab is not None:
            for p in table:
                if p["name"] == rest:
                    continue
                m = lab == p["id"] + 1
                out[m] = 0.45 * out[m] + 0.55 * pal[p["id"]]
        return out.astype(np.uint8)

    panels = [tint(masks)] + ([tint(rendered)] if rendered is not None else [])
    canvas = Image.new("RGB", (W * len(panels), H))
    for i, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (i * W, 0))
    d = ImageDraw.Draw(canvas)
    r = max(2, round(0.006 * max(W, H)))
    ids = {p["name"]: p["id"] for p in table}
    for c in clicks or []:
        u, v = c["px"][0] + 0.5, c["px"][1] + 0.5
        col = tuple(int(x) for x in pal[ids[c["part"]]]) if c["part"] in ids else (255, 255, 255)
        if c["label"] == 1:
            d.ellipse([u - r, v - r, u + r, v + r], fill=col, outline=(255, 255, 255))
        else:
            d.line([u - r, v - r, u + r, v + r], fill=col, width=2)
            d.line([u - r, v + r, u + r, v - r], fill=col, width=2)
    def label(x: float, y: float, text: str, fill) -> None:
        """Text on a dark box, readable on a light photo as on a dark one."""
        b = d.textbbox((x, y), text)
        d.rectangle([b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1], fill=(0, 0, 0))
        d.text((x, y), text, fill=fill)

    def together(items: list[dict], place) -> list[tuple[dict, str]]:
        """The marks drawn at one place, once each, with the numbers of all their steps ("2, 10"): two steps of
        a task can share a spot, and one number drawn over the other would hide the earlier step."""
        groups: dict = {}
        for s in items:
            groups.setdefault(place(s), []).append(s)
        return [(g[0], ", ".join(str(s["step"] + 1) for s in g)) for g in groups.values()]

    for s, steps in together(spots or [], lambda s: (s.get("kind"), s["px"][0], s["px"][1])):
        u, v = s["px"][0] + 0.5, s["px"][1] + 0.5
        box = [u - 2 * r, v - 2 * r, u + 2 * r, v + 2 * r]
        (d.rectangle if s.get("kind") == "check" else d.ellipse)(box, outline=(255, 0, 0), width=2)
        label(u + 2 * r + 2, v - 2 * r, steps, (255, 255, 0))
    for s, steps in together(projected or [], lambda s: (round(s["uv"][0], 1), round(s["uv"][1], 1), s.get("used", True),
                                                         s.get("status"), bool(s.get("hidden")))):
        u, v = W + s["uv"][0], s["uv"][1]
        box = [u - 2 * r, v - 2 * r, u + 2 * r, v + 2 * r]
        used = s.get("used", True)
        col = (255, 0, 0) if not used else {"checked_ok": (0, 255, 0), "checked_bad": (255, 0, 0),
                                            "off_part": (255, 0, 0)}.get(s.get("status"), (255, 200, 0))
        text = steps + ("" if used else " not used")
        if s.get("hidden"):
            for a0 in range(0, 360, 40):  # dashed: hidden from this view, not on the surface it is drawn over
                d.arc(box, a0, a0 + 20, fill=(170, 170, 170), width=2)
            label(u + 2 * r + 2, v - 2 * r, text + " (hidden)", (190, 190, 190))
        else:
            d.ellipse(box, outline=col, width=2)
            label(u + 2 * r + 2, v - 2 * r, text, (255, 255, 0))
    rows = [(p["name"], tuple(int(x) for x in pal[p["id"]])) for p in table
            if p["name"] != rest and not (masks is not None and not (masks == p["id"] + 1).any()
                                          and not (rendered is not None and (rendered == p["id"] + 1).any()))]
    keys = [("rings: green checked, amber unchecked,", None), ("red not used, grey dashed hidden", None)]
    for x0, entries in ((0, rows), (W, keys if projected else [])):  # the parts on the left, the rings' key on the right
        if not entries:
            continue
        width = max(d.textbbox((0, 0), n)[2] for n, _ in entries)
        d.rectangle([x0 + 1, 1, x0 + 16 + width, 3 + 11 * len(entries)], fill=(0, 0, 0))
        for k, (name, col) in enumerate(entries):
            y = 3 + 11 * k
            if col is not None:
                d.rectangle([x0 + 3, y, x0 + 11, y + 8], fill=col)
            d.text((x0 + 14, y - 1), name, fill=(255, 255, 255))
    return canvas


# ----------------------------------------------------------------------------- the stages
class _Run:
    """One call of ``annotate_instance``: the inputs, what is loaded so far, and the report being written."""

    def __init__(self, instance, clicks: dict, task: dict, masks, lifted: str, model, category, rest, device,
                 cfg: AnnotateConfig, strict: bool) -> None:
        self.dir = Path(instance)
        self.name = self.dir.resolve().name  # "." names the folder it is, not nothing
        self.clicks, self.task, self.masks, self.lifted = clicks, task, masks, lifted
        self.rest, self.device, self.cfg, self.strict = rest, device, cfg, strict
        self.frames = Frames(self.dir)
        self.out = self.dir / "annotation"
        old = self.out / "report.json"
        try:
            self.report = load_json(old) if old.exists() else {}
        except (OSError, ValueError) as e:
            # the report is the only record of what the stages did: without it nothing can be told to be current
            raise AnnotationError(f"{old.as_posix()} cannot be read ({e}): delete it and run all stages again "
                                  f"(--stages {','.join(STAGES)})") from e
        if not isinstance(self.report, dict) or self.report.get("format") != REPORT_FORMAT:
            self.report = {"format": REPORT_FORMAT, "version": 1, "stages": {}}
        self.state: dict = self.report["stages"]
        self.warnings: list[str] = []
        self.mark = 0  # where the warnings of the stage that is running start
        existing = load_json(self.dir / "object.json") if (self.dir / "object.json").exists() else {}
        self.model = model if model is not None else clicks.get("model", existing.get("model", ""))
        self.category = category or existing.get("category") or self.dir.resolve().parent.name
        self._g = self._ras = self._lifter = self._splat = None
        self._depth: dict[str, np.ndarray] = {}
        self._images: dict[str, np.ndarray] = {}
        self._stamps: dict[tuple, dict] = {}

    # ------------------------------------------------------------- lazily loaded
    @property
    def g(self):
        """The splat, with the labels of gt_part.npy when they fit it. Labels made on another splat (it was
        trained again) are left out instead of refused: stages spots and parts never read them, and they are
        the stages that have to run then."""
        if self._g is None:
            g = load_gaussians_ply(self.dir / "splat.ply")
            side = self.dir / GT_PART_FILE
            if "gt_part" not in g.extra and side.exists():
                gp = np.load(side)
                if gp.shape == (g.n,):
                    g.extra["gt_part"] = gp.astype(np.int32)
            self._g = g
        return self._g

    def labels(self, stage: str) -> np.ndarray:
        """The part labels of the Gaussians, for a stage that reads them."""
        gt = self.g.extra.get("gt_part")
        if gt is None:
            raise AnnotationError(f"stage {stage} cannot run: {GT_PART_FILE} is missing or was made on another splat "
                                  f"(splat.ply has {self.g.n} Gaussians). Run stage parts first (--stages parts,{stage})",
                                  "stale")
        return gt

    @property
    def ras(self) -> Rasterizer:
        if self._ras is None:
            self._ras = Rasterizer(self.g, device=self.device)
        return self._ras

    @property
    def lifter(self) -> Lifter:
        if self._lifter is None:
            self._lifter = Lifter(self.g, self.cfg.lift, self.device)
        return self._lifter

    @property
    def splat(self) -> str:
        if self._splat is None:
            self._splat = file_digest(self.dir / "splat.ply")
        return self._splat

    def depth(self, fr: Frame) -> np.ndarray:
        if fr.key not in self._depth:
            self._depth[fr.key] = render_depth(self.ras, fr.camera, self.cfg.min_alpha)
        return self._depth[fr.key]

    def image(self, fr: Frame) -> np.ndarray:
        if fr.key not in self._images:
            self._images[fr.key] = load_image(fr.path)
        return self._images[fr.key]

    def frame(self, ref: dict) -> Frame:
        return self.frames.find(ref["frame"], ref.get("split"))

    def partmap(self) -> PartMap:
        folder = self.dir / self.lifted
        if not (folder / "partmap.json").exists():
            raise AnnotationError(f"no part map in {folder.as_posix()}: lift the instance first (python -m cwar lift "
                                  f"{self.dir.as_posix()} --masks sam --features dinov2)")
        pm = PartMap.load(folder)
        if len(pm.gaussian_part) != self.g.n:
            raise AnnotationError(f"the part map in {folder.as_posix()} has {len(pm.gaussian_part)} Gaussians, but "
                                  f"splat.ply has {self.g.n}: it was lifted on another splat. Run the lifting again")
        return pm

    def warn(self, msg: str) -> None:
        log.warning("annotate %s: %s", self.name, msg)
        if msg not in self.warnings:
            self.warnings.append(msg)

    # ------------------------------------------------------------- what a stage depends on
    def stamp(self, lifted: str) -> dict | None:
        """Stamp of the part map in a folder of the instance (None without one); read once per file version."""
        npz = self.dir / lifted / "partmap.npz"
        if not npz.exists() or not (self.dir / lifted / "partmap.json").exists():
            return None
        key = (lifted, npz.stat().st_mtime_ns, npz.stat().st_size)
        if key not in self._stamps:
            self._stamps[key] = partmap_stamp(PartMap.load(self.dir / lifted))
        return self._stamps[key]

    def inputs(self, stage: str, lifted: str | None = None) -> dict:
        """Digests of everything a stage reads, as they are now (``lifted``: the part-map folder it reads)."""
        c, t, st = self.clicks, self.task, self.state
        if stage == "spots":
            return {"splat": self.splat, "spot_clicks": digest([c.get("frame_size"), c.get("spots", [])]),
                    "task": digest(t["steps"])}
        if stage == "parts":
            return {"splat": self.splat, "part_clicks": digest([c.get("frame_size"), c.get("parts", [])]),
                    "task": digest(t["parts"])}
        if stage == "object":
            return {"spots": st.get("spots", {}).get("output"), "parts": st.get("parts", {}).get("output"),
                    "task": digest([t["id"], t["title"], t["steps"]]),
                    "meta": digest([self.model, self.category, self.name])}
        if stage == "live":
            return {"splat": self.splat, "parts": st.get("parts", {}).get("output"), "hidden": digest(c.get("hidden", [])),
                    "heldout": file_digest(self.dir / "heldout" / "cameras.json")}
        lifted = lifted or self.lifted
        stamp = self.stamp(lifted)
        if stage == "names":
            return {"parts": st.get("parts", {}).get("output"), "lifted": lifted, "partmap": stamp}
        if stage == "guidance":
            return {"object": st.get("object", {}).get("output"), "lifted": lifted, "partmap": stamp}
        raise ValueError(f"unknown stage {stage!r}")

    def stale(self, stage: str, done: tuple = ()) -> list[str]:
        """Why the outputs of a stage can no longer be used (empty when they can)."""
        if stage in done:
            return []
        rec = self.state.get(stage)
        if rec is None:
            return [f"stage {stage} has not run on this instance"]
        # a stage that reads the part map is judged against the folder it ran on, not the one asked for now
        why = [f"stage {stage} is out of date: {CHANGED.get(k, k)}"
               for k, v in self.inputs(stage, rec["inputs"].get("lifted")).items() if rec["inputs"].get(k) != v]
        if stage == "parts" and file_digest(self.dir / GT_PART_FILE) != rec.get("file"):
            why.append(f"{GT_PART_FILE} is not the file stage parts wrote")
        for dep in DEPENDS[stage]:
            why += [w for w in self.stale(dep, done) if w not in why]
        return why

    def upstream(self, stage: str) -> set[str]:
        """Every stage whose outputs a stage builds on, directly or through another stage."""
        out: set[str] = set()
        for dep in DEPENDS[stage]:
            out |= {dep} | self.upstream(dep)
        return out

    def require(self, stage: str, done: tuple) -> None:
        """Refuse to run a stage on outputs of earlier stages that are missing or out of date."""
        why = [w for dep in DEPENDS[stage] for w in self.stale(dep, done)]
        why = list(dict.fromkeys(why))
        if not why:
            return
        missing = [w for w in why if "has not run" in w]
        todo = ",".join(s for s in STAGES if s == stage or (s in self.upstream(stage) and self.stale(s, done)))
        msg = f"stage {stage} cannot run: {'; '.join(why)}. Run the earlier stages first (--stages {todo})"
        if self.strict or missing:
            raise AnnotationError(msg, "stale")
        self.warn(msg.replace("cannot run", "runs on outputs that are out of date"))

    def finish(self, stage: str, output: str, **details) -> None:
        """Record a stage that ran: when, the digests of what it read, a digest of what it wrote, what it found,
        and its warnings (the report's own "warnings" are those of the latest call only)."""
        self.state[stage] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "inputs": self.inputs(stage), "output": output,
                             **details, "warnings": self.warnings[self.mark:]}

    # ------------------------------------------------------------- spots
    def run_spots(self) -> None:
        cfg, out = self.cfg, []
        for s in sorted(self.clicks.get("spots", []), key=lambda s: s["step"]):
            fr = self.frame(s)
            rec = {"step": int(s["step"]), "part": s["part"], "frame": fr.name, "split": fr.split, "px": list(s["px"]),
                   **spot_from_click(self.depth(fr), fr.camera, s["px"], cfg)}
            if s.get("note"):
                rec["note"] = s["note"]
            if rec["position"] is None:
                rec.update(status="no_spot", check=None)
                self.warn(f"step {rec['step'] + 1} ({rec['part']}): no spot, {rec['why']}: click again on the part's surface")
            elif s.get("check") is None:
                rec.update(status="unchecked", check=None)
            else:
                fr2 = self.frame(s["check"])
                chk = check_spot(rec["position"], fr2.camera, self.depth(fr2), s["check"]["px"], cfg, first_cam=fr.camera)
                rec.update(status=chk.pop("status"),
                           check={"frame": fr2.name, "split": fr2.split, "px": list(s["check"]["px"]), **chk})
                if rec["status"] == "checked_bad":
                    self.warn(f"step {rec['step'] + 1} ({rec['part']}): the second view does not confirm the spot: "
                              f"{chk['why']}. Click both views again")
                elif rec["status"] == "unchecked":
                    self.warn(f"step {rec['step'] + 1} ({rec['part']}): {chk['why']}. Click the spot again in a frame taken "
                              "from another side")
            # on a depth edge the depth of one pixel is the wrong surface's, and a second view may still agree
            if rec["position"] is not None and rec["edge_m"] is not None and rec["edge_m"] > cfg.edge_warn_m:
                self.warn(f"step {rec['step'] + 1} ({rec['part']}): the click sits on a depth edge (the depths around it "
                          f"differ by {rec['edge_m'] * 100:.1f} cm), so the 3D point may lie between two surfaces: click "
                          "further inside the part, or in a view that faces it"
                          + ("" if rec["status"] == "checked_ok" else ", and add a second view from another side"))
            out.append(rec)
        counts = {k: sum(r["status"] == k for r in out) for k in ("checked_ok", "checked_bad", "unchecked", "no_spot")}
        counts["not_marked"] = len(self.task["steps"]) - len(out)
        if counts["unchecked"]:
            self.warn(f"{counts['unchecked']} spot(s) are not checked by a second view: click each of them again in a "
                      "frame taken from another side")
        self.finish("spots", digest(out), spots=out, counts=counts)

    # ------------------------------------------------------------- parts
    def mask_source(self):
        if not isinstance(self.masks, str):
            return self.masks
        if self.masks == "sam":
            from ..perception.sam_prompt import SamPrompter

            return SamPrompter(device=self.device)
        if self.masks == "lifted":
            return lifted_mask_source(self.partmap(), self.ras, self.cfg)
        raise AnnotationError(f'unknown mask source {self.masks!r}: use "sam" or "lifted"')

    def run_parts(self) -> None:
        cfg = self.cfg
        table = parts_table(self.task, self.clicks, self.rest)
        ids = {p["name"]: p["id"] for p in table}
        source = self.mask_source()
        info = source.info() if hasattr(source, "info") else {"name": type(source).__name__}
        by_frame: dict[str, tuple[Frame, dict[str, list]]] = {}
        for p in self.clicks.get("parts", []):
            for c in p["clicks"]:
                fr = self.frame(c)
                by_frame.setdefault(fr.key, (fr, {}))[1].setdefault(p["name"], []).append(c)
        masks_dir = self.out / "masks"
        shutil.rmtree(masks_dir, ignore_errors=True)
        ensure_dir(masks_dir)
        views, per_part, overlaps, frames_report = [], {n: [] for n in ids}, [], []
        same_masks, covers = [], {}  # covers[(frame key, part)]: {other part: share of its mask covered}
        for key, (fr, parts) in by_frame.items():
            image = self.image(fr)
            masks = {}
            for name, cl in parts.items():
                pts = np.array([[c["px"][0] + 0.5, c["px"][1] + 0.5] for c in cl], float)
                lbl = np.array([c["label"] for c in cl], np.int64)
                if not (lbl == 1).any():
                    self.warn(f"part {name} has only negative clicks in {fr.name}: they are ignored there")
                    continue
                m = call_mask(source, image, pts, lbl, fr)
                inside = m[np.clip(pts[:, 1].astype(int), 0, m.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, m.shape[1] - 1)]
                rec = {"frame": fr.name, "split": fr.split, "pixels": int(m.sum()), "clicks": len(cl),
                       "positives_missed": int((~inside[lbl == 1]).sum()), "negatives_covered": int(inside[lbl == 0].sum())}
                last = getattr(source, "last", None)
                if isinstance(last, dict) and "score" in last:
                    rec.update(score=last["score"], sam_output=last.get("output"),
                               candidates=[{k: c[k] for k in ("score", "area", "output", "fits")}
                                           for c in last.get("candidates", [])])
                per_part[name].append(rec)
                if rec["positives_missed"] or rec["negatives_covered"]:
                    self.warn(f"part {name} in {fr.name}: the mask misses {rec['positives_missed']} positive click(s) and "
                              f"covers {rec['negatives_covered']} negative one(s): look at the check picture and add clicks")
                if not m.any():
                    self.warn(f"part {name} in {fr.name}: the mask is empty, so the frame does not count for the part")
                    continue
                masks[ids[name]] = m
            if not masks:
                continue
            lab, ov = resolve_overlaps(masks, cfg.same_mask_iou)
            dropped: set[int] = set()
            for o in ov:
                (i, j), (a, b) = o["parts"], (table[k]["name"] for k in o["parts"])
                for x, y in ((i, j), (j, i)):
                    covers.setdefault((key, table[x]["name"]), {})[table[y]["name"]] = o["pixels"] / max(int(masks[y].sum()), 1)
                if o.get("same"):
                    dropped |= {i, j}
                    same_masks.append({"frame": fr.name, "split": fr.split, "parts": [a, b], "pixels": o["pixels"],
                                       "iou": o["iou"]})
                    self.warn(f'{fr.name}: SAM gave {a} and {b} the same mask (IoU {o["iou"]:.2f}, {o["pixels"]} px): neither '
                              f'counts in this photo. Add "not the part" clicks (Shift+click) on {b} when marking {a}, and '
                              f"on {a} when marking {b}")
                else:
                    given = None if o["given_to"] is None else table[o["given_to"]]["name"]
                    overlaps.append({"frame": fr.name, "split": fr.split, "parts": [a, b], "pixels": o["pixels"],
                                     "given_to": given})
            for i in dropped:
                for rec in per_part[table[i]["name"]]:
                    if rec["frame"] == fr.name and rec["split"] == fr.split:
                        other = sorted({table[k]["name"] for o in ov if o.get("same") and i in o["parts"] for k in o["parts"]} - {table[i]["name"]})
                        rec["left_out"] = f"the same mask as {', '.join(other)}"
            present = sorted(set(masks) - dropped)
            save_label_png(masks_dir / f"{key}.png", lab)
            if present:
                views.append((fr.camera, lab, present))
            frames_report.append({"frame": fr.name, "split": fr.split, "parts": [table[i]["name"] for i in present]}
                                 | ({"left_out": [table[i]["name"] for i in sorted(dropped)]} if dropped else {}))
        self.check_spills(per_part, covers)
        clicked = {p["name"] for p in self.clicks.get("parts", [])}
        if views:
            labels, votes = vote_part_labels(self.lifter, views, len(table), cfg.min_share)
            labels, filled = fill_unseen(labels, votes["seen"], self.g.means, cfg.fill_radius * self.lifter.spacing)
        else:  # no usable mask at all: nothing is labelled but the rest
            labels, filled = np.full(self.g.n, -1, np.int32), np.zeros(self.g.n, bool)
            votes = {"observed": np.zeros((len(table), self.g.n), np.int32), "lost": np.zeros(len(table), np.int64)}
        voted = np.bincount(labels[(labels >= 0) & ~filled], minlength=len(table))
        rest_id = ids.get(self.rest) if self.rest else None
        unclaimed = labels < 0
        if rest_id is not None:
            labels[unclaimed] = rest_id
        op = self.g.opacities()
        surface = op > cfg.opacity_min
        rest_share = float((labels[surface] == rest_id).mean()) if rest_id is not None and surface.any() else None
        not_clicked = [p["name"] for p in self.task["parts"] if p["name"] not in clicked]
        if not_clicked and rest_id is not None:
            # every part nobody clicked is in the rest part, which touches all others: a placement on one of them
            # is then a semantic (neighbor) error where the true parts would make it a gross one
            self.warn(f"parts of the task without clicks: {', '.join(not_clicked)}. If this machine has them, they are "
                      f"counted as {self.rest} (the rest part, {rest_share:.0%} of the surface), and a placement on one "
                      "of them is scored as landing on a neighbouring part, not as a gross error: click them")
        stats = {}
        for p in table:
            i, name = p["id"], p["name"]
            mine = labels == i
            st = {"id": i, "gaussians": int(mine.sum()), "share_of_splat": float(mine.mean()),
                  "frames": [r["frame"] for r in per_part.get(name, []) if r["pixels"] and not r.get("left_out")],
                  "masks": per_part.get(name, [])}
            if name in clicked:
                st["negative_clicks"] = sum(c["label"] == 0 for q in self.clicks.get("parts", []) if q["name"] == name
                                            for c in q["clicks"])
                seen_p = votes["observed"][i] > 0
                st.update(voted=int(voted[i]), filled=int((filled & mine).sum()), seen=int(seen_p.sum()),
                          lost_to_other_parts=int(votes["lost"][i]))
                if name == self.rest:
                    st["rest"] = int((unclaimed & mine).sum())
                if voted[i]:
                    c, h = part_box(self.g.means[mine & (op > cfg.opacity_min)])
                    near = (np.abs(self.g.means - c) <= h * 1.15).all(1) & ~mine & ~seen_p & (op > cfg.opacity_min)
                    st["unseen_in_box"] = int(near.sum())
                    if len(st["frames"]) < 2:
                        self.warn(f"part {name} is clicked in one frame only: Gaussians hidden in that view cannot be "
                                  "labelled. Add clicks in views from other sides")
                else:
                    self.warn(f"part {name}: no Gaussian was labelled (masks that disagree between frames, or a part "
                              "the splat does not show, such as a translucent tank). Check the picture and the clicks")
            else:
                st["rest"] = int(mine.sum())
            stats[name] = st
        for o in overlaps:
            self.warn(f"{o['frame']}: the masks of {o['parts'][0]} and {o['parts'][1]} overlap in {o['pixels']} px; the "
                      f"pixels went to {o['given_to'] or 'neither'} (the smaller mask)")
        np.save(self.dir / GT_PART_FILE, labels.astype(np.int32))
        known = (votes["seen"] if views else np.zeros(self.g.n, bool)) | filled
        np.save(self.out / SEEN_FILE, known)
        fd = file_digest(self.dir / GT_PART_FILE)
        self.finish("parts", digest([fd, table]), file=fd, seen_file=file_digest(self.out / SEEN_FILE), table=table,
                    rest=self.rest if rest_id is not None else None, rest_share=rest_share,
                    task_parts_not_clicked=not_clicked, masks=info, parts=stats, overlaps=overlaps,
                    same_masks=same_masks, frames=frames_report,
                    unlabelled=int((labels < 0).sum()), gaussians=int(len(labels)), seen=int(known.sum()))
        self._g = None  # the labels beside the splat changed

    def check_spills(self, per_part: dict[str, list[dict]], covers: dict) -> None:
        """Warn of a mask that spilled over the machine: SAM, given a part without "not the part" clicks, can
        return most of the machine. An overlap warning alone reads as a resolved detail, while the spill that no
        other mask covers goes straight into the part's labels. A mask is compared with the same part's masks in
        its other frames: a close-up of the part is several times larger as well, so a spill needs a mask that
        is ``spill_ratio`` times the median and covers most of another clicked part's mask there, or one
        3 x ``spill_ratio`` times the median. The median is taken over the other masks that cover most of no other
        part when there are any: a spill repeated in half of the frames or more would otherwise be its own measure,
        and that is the spill that wins the vote and reaches the part's labels. Covering another part counts only
        when another photo with this part clicked shows that part clicked, with less than ``spill_cover`` of its mask
        under this part's mask (mostly outside it): a panel round its button covers it in every close-up, and its
        masks that cover nothing are then the distant shots without the button. Below 3 x ``spill_ratio`` such a mask
        is told as a spill unless the part holds the other, which only the person can tell. When every mask of a part
        covers most of another part's, no photo shows the part's own size, and the warning says both as well.
        Writes "size_ratio" (and "spill") into the mask records."""
        cfg = self.cfg
        seen: dict[tuple[str, str], set[str]] = {}  # (frame, split): the parts with a mask there
        for n, rs in per_part.items():
            for r in rs:
                if r["pixels"]:
                    seen.setdefault((r["frame"], r["split"]), set()).add(n)
        for name, recs in per_part.items():
            frs = [self.frames.find(r["frame"], r["split"]) for r in recs]
            most_of = [sorted(o for o, share in covers.get((fr.key, name), {}).items() if share >= cfg.spill_cover)
                       for fr in frs]
            held = []  # masks over parts that no other photo with this part clicked shows mostly outside its mask
            for k, rec in enumerate(recs):
                others = [j for j, r in enumerate(recs) if j != k and r["pixels"]]
                if not rec["pixels"] or not others:
                    continue
                clean = [recs[j]["pixels"] for j in others if not most_of[j]]
                med = float(np.median(clean or [recs[j]["pixels"] for j in others]))
                rec["size_ratio"] = ratio = rec["pixels"] / max(med, 1.0)
                fr, most = frs[k], most_of[k]
                apart = any(o in seen.get((recs[j]["frame"], recs[j]["split"]), ()) and o not in most_of[j]
                            for j in others for o in most)
                if not (ratio > cfg.spill_ratio and apart) and ratio <= 3 * cfg.spill_ratio:
                    if most and clean and ratio > cfg.spill_ratio:
                        held.append(k)
                    continue
                rec["spill"] = True
                negs = sum(c["label"] == 0 for q in self.clicks.get("parts", []) if q["name"] == name for c in q["clicks"]
                           if self.frames.find(c["frame"], c.get("split")) is fr)
                self.warn(f"part {name} in {rec['frame']}: the mask is {rec['pixels']} px, {ratio:.0f} times its size in the "
                          f"other photos ({med:.0f} px)" + (f", and covers most of {', '.join(most)}" if most else "")
                          + f": SAM took more than the part. Add \"not the part\" clicks (Shift+click) on what surrounds it "
                          f"in that photo ({negs} there now), or remove its clicks there")
            if held:
                them = ", ".join(sorted({o for k in held for o in most_of[k]}))
                where = ", ".join(recs[k]["frame"] for k in held[:3]) + (", ..." if len(held) > 3 else "")
                lo, hi = (f(recs[k]["size_ratio"] for k in held) for f in (min, max))
                times = f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f} to {hi:.0f}"
                self.warn(f"part {name} in {where}: the mask covers most of {them} and is {times} times its size in the "
                          f"photos where it covers no other part, and no other photo with the {name} clicked shows "
                          f"{them} clicked mostly outside the {name}'s mask: unless the {name} holds {them} on the "
                          f"machine, SAM took more than the part there. Add \"not the part\" clicks (Shift+click) on "
                          f"what surrounds it in those photos")
            sized = [k for k, r in enumerate(recs) if r["pixels"] and not r.get("left_out")]  # same-mask frames are told
            if sized and all(most_of[k] for k in sized) and not any(recs[k].get("spill") for k in sized):
                where = "; ".join(f"{', '.join(most_of[k])} in {recs[k]['frame']}" for k in sized[:3])
                self.warn(f"part {name}: each of its {len(sized)} mask(s) covers most of another clicked part's mask ("
                          + where + ("; ..." if len(sized) > 3 else "") + "), so no photo shows its own size: unless the "
                          f"{name} holds those parts on the machine, SAM took more than the part in every photo. Add "
                          "\"not the part\" clicks (Shift+click) on what surrounds it")

    # ------------------------------------------------------------- object.json
    def run_object(self) -> None:
        cfg = self.cfg
        path = self.dir / "object.json"
        meta = load_json(path) if path.exists() else {}
        parts_state, spots_state = self.state["parts"], self.state["spots"]
        table = parts_state["table"]
        anchors = anchors_from_spots(self.task, {s["step"]: s for s in spots_state["spots"]}, table, cfg.keep_bad_spots)
        for a in anchors:
            if a["status"] == "checked_bad" and a["position"] is None:
                self.warn(f"step {a['step'] + 1} ({a['part']}): the spot is not used ({a['why']}); the step has no spot on "
                          "this machine until both views are clicked again")
        g = self.g
        gt = self.labels("object")
        surf = np.nonzero((gt >= 0) & (g.opacities() > cfg.opacity_min))[0]
        if len(surf):
            from scipy.spatial import cKDTree

            tree = cKDTree(g.means[surf])

            def landing(X: np.ndarray) -> int | None:
                """The part a placement at X lands on, as the evaluation looks it up."""
                d, i = tree.query(X, k=1, distance_upper_bound=cfg.tolerances.lookup_m)
                return int(gt[surf[i]]) if np.isfinite(d) else None

            for a in anchors:
                if a["position"] is None:
                    continue
                X = np.asarray(a["position"], float)
                landed = landing(X)
                own = g.means[surf[gt[surf] == a["part_id"]]]
                dist = np.linalg.norm(own - X, axis=1) if len(own) else None
                # how far the step's own part is: a spot a few millimetres off its part sits at a contact of two
                # parts (or on a thin part whose depth is the surface behind it), one centimetres off was clicked
                # on the wrong thing, or the part's mask is off
                a["part_distance_m"] = None if dist is None else float(dist.min())
                if landed != a["part_id"] and dist is not None and dist.min() <= cfg.snap_m:
                    # The evaluation looks up the part of the nearest Gaussian: left where it is, a placement exactly
                    # on this spot would be scored as landing on the neighbouring part. Move it onto its own part.
                    a["clicked_position"], a["snapped_m"] = a["position"], float(dist.min())
                    X = own[int(dist.argmin())]
                    a["position"] = [float(x) for x in X]
                    landed = landing(X)
                a["landed"] = None if landed is None else table[landed]["name"]
                a["on_part"] = landed == a["part_id"]
                if not a["on_part"]:
                    far = "has no labelled Gaussian" if a["part_distance_m"] is None else \
                        f"is {a['part_distance_m'] * 1000:.0f} mm away"
                    msg = (f"step {a['step'] + 1} ({a['part']}): the nearest labelled Gaussian within "
                           f"{cfg.tolerances.lookup_m * 100:.0f} cm of the spot belongs to {a['landed'] or 'no part'} "
                           f"({a['part']} {far}): the mask of the part or the click is off. ")
                    if cfg.keep_bad_spots:
                        self.warn(msg + "A placement exactly on this spot is scored as landing on the wrong part")
                    else:
                        a.setdefault("clicked_position", a["position"])
                        a.update(position=None, part_id=None, status="off_part",
                                 why=f"the spot does not lie on {a['part']}: the part {far}")
                        self.warn(msg + "The spot is not used; the step has no spot on this machine until the click or "
                                  "the part's clicks are corrected")
        lo, hi = g.bounds()
        meta.update({
            "category": self.category, "instance": self.name, "model": self.model, "parts": table,
            "n_gaussians": g.n, "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "up": [0, 1, 0],
            "task": {"id": self.task["id"], "title": self.task["title"],
                     "steps": [{"text": s["text"], "part": s["part"]} for s in self.task["steps"]]},
            "anchors_gt": anchors,
            "annotation": {
                "tool": "cwar.capture.annotate", "version": 1, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "masks": parts_state["masks"], "rest": parts_state["rest"], "rest_share": parts_state.get("rest_share"),
                "task_parts_not_clicked": parts_state.get("task_parts_not_clicked", []), "config": cfg.to_dict(),
                "digests": {"splat": self.splat, "clicks": digest(self.clicks), "task": digest(self.task),
                            "gt_part": parts_state["file"]},
                "spots": {"counts": spots_state["counts"], "status": {str(a["step"]): a["status"] for a in anchors},
                          "off_part": [a["step"] for a in anchors if a.get("on_part") is False],
                          "snapped": [a["step"] for a in anchors if "snapped_m" in a],
                          "not_used": [a["step"] for a in anchors if a["status"] in ("checked_bad", "off_part")
                                       and a["position"] is None]},
                "parts": {n: {k: v for k, v in s.items() if k != "masks"} for n, s in parts_state["parts"].items()},
                "rule": self.task.get("rule"), "notes": self.clicks.get("notes")}})
        dump_json(meta, path)
        # The digest covers what this stage writes and leaves the time out, so that running the stage again on the
        # same inputs, or a key somebody else keeps in the file, changes nothing downstream.
        content = {k: meta[k] for k in OBJECT_KEYS}
        content["annotation"] = {k: v for k, v in meta["annotation"].items() if k != "at"}
        self.finish("object", digest(content), file=path.name, file_digest=file_digest(path),
                    spots=sum(a["position"] is not None for a in anchors), steps=len(anchors),
                    off_part=[a["step"] for a in anchors if a.get("on_part") is False],
                    snapped=[{"step": a["step"], "part": a["part"], "moved_m": a["snapped_m"]} for a in anchors
                             if "snapped_m" in a],
                    not_used=[{"step": a["step"], "part": a["part"], "status": a["status"], "why": a["why"]}
                              for a in anchors if a["status"] in ("checked_bad", "off_part") and a["position"] is None])

    # ------------------------------------------------------------- live/
    def run_live(self) -> None:
        # one entry per photo: validate_clicks refuses a frame that is listed twice, however its name is written
        hidden = {Path(self.frame(h).name).stem: list(h["parts"]) for h in self.clicks.get("hidden", [])}
        rep = build_live(self.dir, self.ras, self.labels("live"), self.state["parts"]["table"], hidden, self.cfg)
        self.finish("live", digest([file_digest(self.dir / "live" / "cameras.json"), rep["hidden"]]), **rep)

    # ------------------------------------------------------------- names
    def run_names(self) -> None:
        pm = self.partmap()
        known = None
        seen = self.out / SEEN_FILE
        if file_digest(seen) == self.state["parts"].get("seen_file"):
            known = np.load(seen)
        else:
            self.warn(f"annotation/{SEEN_FILE} is missing or not the file stage parts wrote: the lifted pieces are named "
                      "by their share of all Gaussians, which leaves out pieces the annotated frames saw little of")
        rep = name_lifted_parts(pm, self.labels("names"), self.state["parts"]["table"], self.cfg.name_min_share,
                                self.state["parts"]["rest"], self.cfg.name_rest, known=known, min_known=self.cfg.name_min_known)
        pm.save(self.dir / self.lifted)
        if rep["unmatched"]:
            self.warn(f"no lifted piece could be named after: {', '.join(rep['unmatched'])}. The part matcher cannot "
                      "find these parts on this machine (only the dense matcher can)")
        need = max(1, int(self.cfg.name_min_known)) if known is not None else 1
        for name in rep["unmatched"]:
            if why := unnamed_part_warning(name, rep["parts"][name].get("closest"), self.cfg.name_min_share, need):
                self.warn(why)
        self.finish("names", digest(rep), **rep)

    # ------------------------------------------------------------- guidance
    def run_guidance(self, done: tuple) -> None:
        path = self.dir / "object.json"
        if file_digest(path) != self.state["object"].get("file_digest"):
            self.warn("object.json was changed after stage object wrote it; the guidance is authored from the file as it is")
        names = self.state.get("names")
        if "names" not in done and (names is None or names["inputs"].get("lifted") != self.lifted or self.stale("names")):
            self.warn(f"the lifted parts in {self.lifted}/ carry no names from the current labels (stage names has not "
                      "run on this part map, or the labels or the map changed since): run stage names before guidance")
        pm = self.partmap()
        gid = re.sub(r"[^A-Za-z0-9_.\-]", "_", f"{self.task['id']}-{self.name}")
        out = guidance_file(self.dir, self.lifted)
        gt = {a["step"]: a for a in load_json(path)["anchors_gt"]}
        if not any(a.get("position") is not None for a in gt.values()):
            # a package without anchors would sit where the evaluation and the server look for a reference package
            out.unlink(missing_ok=True)
            self.warn(f"no step has a spot: no guidance package was written ({out.name}); this instance can be a "
                      "target only, until spots are marked")
            self.finish("guidance", None, file=None, id=gid, anchors=[], partmap=None, skipped="no step has a spot")
            return
        pkg = author_guidance(self.dir, pm, out=out, guidance_id=gid)
        # author_guidance takes the lifted piece that owns the Gaussian nearest the spot. At a contact of two
        # parts that can be a piece of the neighbour: when a piece named after the step's own part is within the
        # lookup tolerance, the step is authored on that piece, the one the part matcher has to find.
        moved = False
        for a in pkg["anchors"]:
            spot = gt[a["content"]["step"] - 1]
            if a["part_name"] == spot["part"]:
                continue
            idx = np.nonzero(np.isin(pm.gaussian_part, [p.id for p in pm.parts if p.name == spot["part"]]))[0]
            if len(idx) == 0:
                continue
            X = np.asarray(spot["position"], float)
            d = np.linalg.norm(self.g.means[idx] - X, axis=1)
            if d.min() <= self.cfg.tolerances.lookup_m:
                a.update(anchor_from_point(pm, self.g, int(pm.gaussian_part[idx[int(d.argmin())]]), X), reassigned=True)
                moved = True
        if moved:
            dump_json(pkg, out)
        anchors = []
        for a in pkg["anchors"]:
            spot = gt[a["content"]["step"] - 1]
            row = {"step": a["content"]["step"] - 1, "anchor": a["id"], "lifted_part": a["part_id"], "named": a["part_name"],
                   "part": spot["part"], "reassigned": bool(a.get("reassigned", False)),
                   "moved_m": float(np.linalg.norm(np.asarray(a["position"]) - np.asarray(spot["position"])))}
            if row["named"] != row["part"]:
                made = self.makeup(pm, row["lifted_part"])
                row["piece_makeup"] = made
                what = f" ({makeup_text(made)})" if made else ""
                if row["named"]:
                    self.warn(f"step {row['step'] + 1} ({row['part']}): the anchor is on lifted piece {row['lifted_part']}, "
                              f"named {row['named']}{what}: the part matcher looks for a {row['named']} piece on the "
                              f"target, not for {row['part']}")
                else:
                    self.warn(f"step {row['step'] + 1} ({row['part']}): the anchor is on unnamed lifted piece "
                              f"{row['lifted_part']}{what}: the part matcher looks for that piece, and nothing maps it to "
                              f"{row['part']} (see the names stage)")
            anchors.append(row)
        self.finish("guidance", file_digest(out), file=out.name, id=gid, anchors=anchors, partmap=pkg["partmap"])

    def makeup(self, pm: PartMap, piece: int) -> list[list]:
        """What a lifted piece is made of, by the current labels, over the Gaussians an annotated frame saw when
        annotation/seen.npy is the file stage parts wrote (else over all)."""
        gt = self.g.extra.get("gt_part")
        if gt is None or piece is None or piece < 0:
            return []
        mine = np.asarray(pm.gaussian_part) == piece
        seen = self.out / SEEN_FILE
        if file_digest(seen) == self.state.get("parts", {}).get("seen_file"):
            known = np.load(seen)
            if known.shape == mine.shape:
                mine &= known
        table = self.state["parts"]["table"]
        g = gt[mine & (gt >= 0)]
        return piece_makeup(np.bincount(g, minlength=len(table)), table)

    # ------------------------------------------------------------- pictures
    def pictures(self) -> list[str]:
        """Check pictures of every frame that has a part click or a spot, from what the stages left on disk.

        The spots drawn on the right are those of object.json when stage object is current (snapped, and with
        the spots it does not use marked so, at the point that was clicked), else those of stage spots. Each is
        tested for visibility in the view with the evaluation's rule, so a spot behind the machine is not drawn
        as if it lay on the surface in front of it."""
        table = self.state.get("parts", {}).get("table") or parts_table(self.task, self.clicks, self.rest)
        rest = self.state.get("parts", {}).get("rest", self.rest)
        spots = {s["step"]: s for s in self.state.get("spots", {}).get("spots", [])}
        from_object = False
        if "object" in self.state and not self.stale("object") and (self.dir / "object.json").exists():
            try:
                spots = {int(a["step"]): a for a in load_json(self.dir / "object.json").get("anchors_gt", [])}
                from_object = True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        per: dict[str, dict] = {}

        def entry(ref: dict) -> dict:
            fr = self.frame(ref)
            return per.setdefault(fr.key, {"frame": fr, "clicks": [], "spots": []})

        for p in self.clicks.get("parts", []):
            for c in p["clicks"]:
                entry(c)["clicks"].append({"part": p["name"], "px": c["px"], "label": c["label"]})
        for s in self.clicks.get("spots", []):
            entry(s)["spots"].append({"step": s["step"], "px": s["px"], "kind": "spot"})
            if s.get("check"):
                entry(s["check"])["spots"].append({"step": s["step"], "px": s["check"]["px"], "kind": "check"})
        gt = None
        if "parts" in self.state and not self.stale("parts"):
            gt = self.g.extra.get("gt_part")
        folder = self.out / "check"
        shutil.rmtree(folder, ignore_errors=True)
        ensure_dir(folder)
        written = []
        for key, e in per.items():
            fr = e["frame"]
            mfile = self.out / "masks" / f"{key}.png"
            masks = load_label_png(mfile) if mfile.exists() else None
            rendered, projected = None, []
            if gt is not None:
                rendered = self.ras.render_labels(fr.camera, gt, len(table), min_alpha=self.cfg.min_alpha) + 1
                depth = None
                for k, s in spots.items():
                    pos, used = s.get("position"), True
                    if pos is None and from_object and s.get("clicked_position") is not None:
                        pos, used = s["clicked_position"], False  # not used: shown where it was clicked
                    if pos is None:
                        continue
                    uv, z = fr.camera.project(np.asarray(pos, float)[None])
                    if not fr.camera.in_image(uv, z)[0]:
                        continue
                    depth = self.depth(fr) if depth is None else depth
                    H, W = depth.shape
                    dz = float(depth[min(int(uv[0, 1]), H - 1), min(int(uv[0, 0]), W - 1)])
                    zz = float(z[0])
                    hidden = not (dz > 0 and abs(dz - zz) < self.cfg.occlusion_m + self.cfg.occlusion_rel * zz)
                    projected.append({"step": k, "uv": uv[0].tolist(), "status": s.get("status"), "used": used,
                                      "hidden": hidden})
            pic = check_picture(self.image(fr), table, masks, e["clicks"], e["spots"], rendered, projected, rest)
            pic.save(folder / f"{key}.jpg", quality=88)
            written.append(f"check/{key}.jpg")
        return written


def annotate_instance(instance: str | Path, clicks: dict | str | Path, task: dict | str | Path,
                      stages: tuple | list = STAGES, masks="sam", lifted: str = "lifted", model: str | None = None,
                      category: str | None = None, rest: str | None = REST_PART, device: str | None = None,
                      cfg: AnnotateConfig | None = None, strict: bool = True, pictures: bool = True) -> dict:
    """Turn a clicks file into an annotated instance (contract of the evaluation: object.json, gt_part.npy,
    live/, named lifted parts, guidance).

    Stages, always run in this order whatever order they are given in:
      spots     the 3D point of every clicked spot, and its check in the second view
      parts     a mask per part and frame from ``masks``, voted onto the Gaussians -> gt_part.npy
      object    object.json: parts table, task, anchors_gt, provenance
      live      live/ from heldout/: photos, rendered depth and rendered part labels
      names     the lifted parts in ``lifted``/ named after the physical parts
      guidance  the guidance package on that part map (``cwar.pipeline.guidance_file``)
    Each reads what the earlier ones wrote (annotation/report.json, gt_part.npy, object.json), so one stage can
    be run alone. Before it runs, a stage checks the digests recorded by the stages it builds on: when the
    splat, the clicks, the task or the part map changed since, it refuses and names the stages to run first
    (``strict=False`` turns that into a warning; a stage that never ran is always an error). Stage spots, run
    alone, takes a clicks file that has spots and no part clicks; every other stage refuses such a file.

    ``masks``: "sam" (clicks prompt SAM), "lifted" (the lifted parts under the clicks) or any object with
    ``mask(image, points, labels[, frame]) -> bool (H, W)``. ``rest``: the name of the part that takes every
    Gaussian no clicked part claims (None leaves them unlabelled, -1). ``model`` and ``category`` override the
    clicks file's model and the folder's category. Returns the report, also written to
    <instance>/annotation/report.json; raises AnnotationError with the list of problems.
    """
    inst = Path(instance)
    cfg = cfg or AnnotateConfig()
    if not (inst / "splat.ply").exists():
        raise AnnotationError(f"{inst.as_posix()} has no splat.ply: it is not an instance folder (see "
                              "scripts/real/prep_instance.py)")
    existing = load_json(inst / "object.json") if (inst / "object.json").exists() else {}
    if "params" in existing or "front" in existing:
        # cwar.pipeline.instance_frame takes these keys for a generated object, and its ground truth would be replaced
        raise AnnotationError(f'{(inst / "object.json").as_posix()} belongs to a procedural instance (it has "params" or '
                              '"front"): its ground truth is generated. Hand annotation is for real captures')
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise AnnotationError(f"unknown stage(s) {', '.join(map(str, unknown))}: the stages are {', '.join(STAGES)}")
    stages = tuple(s for s in STAGES if s in stages)
    task_d = task if isinstance(task, dict) else load_task(task)
    problems = validate_task(task_d)
    if problems:
        raise AnnotationError(problems, "task")
    frames = Frames(inst)
    try:
        clicks_d = clicks if isinstance(clicks, dict) else load_json(clicks)
    except (OSError, ValueError) as e:
        raise AnnotationError(f"cannot read {clicks}: {e}", "clicks") from e
    problems = validate_clicks(clicks_d, task_d, frames, inst.resolve().name, spots_only=stages == ("spots",))
    if problems:
        raise AnnotationError(problems, "clicks")
    if rest is not None and not (isinstance(rest, str) and rest):
        raise AnnotationError("rest must be a part name or None")
    if isinstance(masks, str) and masks not in ("sam", "lifted"):
        raise AnnotationError(f'unknown mask source {masks!r}: use "sam" or "lifted"')
    if "live" in stages and not (inst / "heldout" / "cameras.json").exists():
        raise AnnotationError(
            f"{inst.as_posix()} has no heldout/ views, and live/ is never built from train/ (the splat was trained on "
            "those). Train the splat with held-out views (scripts/real/train_splat.py ... --holdout-every N "
            "[--heldout-frames a,b,c]), run scripts/real/prep_instance.py again, then lift and annotate again; or "
            "leave the stage out (--stages spots,parts,object,names,guidance)", "live")
    run = _Run(inst, clicks_d, task_d, masks, lifted, model, category, rest, device, cfg, strict)
    done: tuple = ()
    try:
        for stage in stages:
            run.mark = len(run.warnings)
            run.require(stage, done)
            if stage == "guidance":
                run.run_guidance(done)
            else:
                getattr(run, f"run_{stage}")()
            done += (stage,)
    finally:
        # A call that is refused before any stage ran writes nothing: annotation/ stays as the last run left it.
        # One that stops later records the stages that did run.
        if done:
            rep = run.report
            dump_json(clicks_d, run.out / "clicks.json")
            dump_json(task_d, run.out / "task.json")
            rep.update({"instance": inst.resolve().as_posix(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "ran": list(done), "requested": list(stages),
                        "masks_requested": masks if isinstance(masks, str) else type(masks).__name__,
                        "lifted": lifted, "strict": strict, "config": cfg.to_dict(),
                        "digests": {"splat": run.splat, "clicks": digest(clicks_d), "task": digest(task_d),
                                    "partmap": run.stamp(lifted)},
                        "warnings": run.warnings})
            # every stage whose outputs no longer fit: those this call did not run, and with strict=False also
            # those it ran on outputs that were out of date
            rep["stale"] = {s: why for s in STAGES if s in run.state and (why := run.stale(s))}
            if pictures and set(done) & {"spots", "parts", "object"}:
                try:
                    rep["pictures"] = run.pictures()
                except Exception as e:  # noqa: BLE001  a picture must not lose the annotation
                    run.warn(f"the check pictures could not be drawn: {e}")
            dump_json(rep, run.out / "report.json")
    return run.report


def summary(report: dict) -> str:
    """A few lines for the terminal: what ran, what the stages found, what to look at."""
    st = report.get("stages", {})
    lines = [f"annotated {report.get('instance')}: ran {', '.join(report.get('ran', [])) or 'nothing'} (steps are "
             "numbered from 1, as on the click page and in the check pictures; report.json counts them from 0)"]
    if "spots" in st:
        c = st["spots"]["counts"]
        lines.append(f"  spots: {c['checked_ok']} checked, {c['checked_bad']} failed the check, {c['unchecked']} unchecked, "
                     f"{c['no_spot']} without a surface, {c['not_marked']} steps not marked")
    if "parts" in st:
        ps = st["parts"]["parts"]
        lines.append(f"  parts ({st['parts']['masks'].get('name')} masks): " + ", ".join(
            f"{n} {s['gaussians']}" for n, s in ps.items()) + f" Gaussians; {st['parts']['unlabelled']} unlabelled")
        bare = [n for n, s in ps.items() if s.get("negative_clicks") == 0 and n != st["parts"].get("rest")]
        if bare:
            lines.append(f"  parts without \"not the part\" clicks: {', '.join(bare)} (nothing stops a mask from spilling "
                         "over what surrounds them: look at their check pictures)")
        spills = [f"{n} in {r['frame']}" for n, s in ps.items() for r in s.get("masks", []) if r.get("spill")]
        if spills:
            lines.append(f"  MASK SPILLED: {', '.join(spills)} (see the warnings)")
        for r in st["parts"].get("same_masks", []):
            lines.append(f"  SAME MASK: {r['parts'][0]} and {r['parts'][1]} in {r['frame']}: neither counts in that photo")
        if st["parts"].get("rest_share") is not None:
            lines.append(f"  rest part {st['parts']['rest']}: {st['parts']['rest_share']:.0%} of the surface (every part "
                         "nobody clicked is in it)")
    if "object" in st:
        o = st["object"]
        lines.append(f"  object.json: {o['spots']} of {o['steps']} steps have a spot"
                     + (f"; spots off their part: steps {[k + 1 for k in o['off_part']]}" if o["off_part"] else "")
                     + (f"; moved onto their part: steps {[r['step'] + 1 for r in o['snapped']]}" if o.get("snapped") else ""))
        for r in o.get("not_used", []):  # apart from the warnings: these steps are not scored on this machine
            lines.append(f"  SPOT NOT USED: step {r['step'] + 1} ({r['part']}): {r['why']}")
    if "live" in st:
        lines.append(f"  live/: {st['live']['frames']} frames from heldout/"
                     + (f", parts hidden in {len(st['live']['hidden'])}" if st["live"]["hidden"] else ""))
    if "names" in st:
        n = st["names"]
        lines.append(f"  names: {n['named']} of {n['lifted_parts']} lifted parts named"
                     + (f"; no piece for {', '.join(n['unmatched'])}" if n["unmatched"] else ""))
    if "guidance" in st:
        gu = st["guidance"]
        lines.append(f"  guidance: {gu['file']} (id {gu['id']}, {len(gu['anchors'])} anchors)" if gu.get("file") else
                     f"  guidance: no package ({gu.get('skipped')})")
    for s, why in report.get("stale", {}).items():
        lines.append(f"  OUT OF DATE: {s} ({'; '.join(why)}): run it again")
    for w in report.get("warnings", []):
        lines.append(f"  warning: {w}")
    return "\n".join(lines)
