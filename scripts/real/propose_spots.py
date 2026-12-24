"""First-pass labelling of a real machine: an AI model proposes the right spot of every task step, the second-photo
check of scripts/real/annotate_instance.py validates it, and a person only confirms.

Today a person clicks every spot on the click page (scripts/real/click_page.py), twice, in photos from different
angles. This tool has no AI in it and calls no outside service. It prepares a folder that an AI model works
through (for example an agent that is told to follow the folder's instructions.md and to open nothing else), and
it turns the model's answers into a clicks file ("cw-clicks", version 1) that annotate_instance.py reads.

Usage (repo root):
  propose_spots.py prepare --instance INSTANCE --task TASK.json --out FOLDER [--frames-4k DIR] [--display DIR]
                           [--views 12] [--skip a,b,...] [--include a,b,...] [--no-mask]
  propose_spots.py import  --answers ANSWERS.json --key FOLDER/key.json --out CLICKS.json [--clicks-in CLICKS.json]
  propose_spots.py compare --a INSTANCE --b INSTANCE

prepare  chooses --views training photos of the instance spread around the machine, so that every side is seen
         from at least two clearly different angles where the capture allows it; cuts the machine out of each by
         its 3D bounds (from the full-resolution frame DIR/<stem>.jpg when --frames-4k or --display has it, else
         from the stored photo; a --display copy, for example a blurred one, is preferred); greys out everything
         outside the machine's outline when the instance has a splat.ply (--no-mask turns that off; without a
         splat the cut by the bounds is all there is, and the command says so); adds a pixel ruler; and writes
         FOLDER/pNN/photo.png and clean.png, zoom.py (the zoom tool), instructions.md (the task's steps and rule,
         how to read the ruler and to zoom, the answer format) and key.json (which photo is which frame and
         cut). It prints the frames it chose: look at them before the folder goes to a model, and leave one out
         with --skip. --include names frames that must be among the photos. FOLDER must be new or empty.
         Twelve photos are the default: a side counts as seen when a photo looks at it from up to 65 degrees off,
         but a spot in a recess (the grip of a water tank) shows only from nearly straight on, and with eight
         photos round the machine one of the two real machines had such a spot in a single photo.
import   writes CLICKS.json from the answers: per step the spot's frame and px (pixels of the stored photo) and
         its check. Parts, hidden marks and the model name are copied from --clicks-in; its spots are not. Without
         --clicks-in the file has spots only: annotate_instance.py takes that for --stages spots alone (the check
         in the second photo) and refuses it for every other stage (a part with a spot needs clicks), so to build
         an instance seed the click page with it (click_page.py --clicks) and add the part clicks. It never overwrites a
         file and never touches the browser's storage. From the cameras alone it says, per step, how far apart the
         two photos are and whether the two points can be one spot; the check itself needs the splat's depth and
         runs in annotate_instance.py.
compare  prints, per step, the distance in centimetres between the right spots of two annotations of the same
         machine (object.json, anchors_gt), and how each did in its check: a person's spots against a model's. A
         folder on which only stage spots ran (annotate_instance.py --stages spots, which needs neither part
         clicks nor SAM) is read from its annotation/report.json, and the table says so.

Exits with 2 and one line per problem when something cannot be used. Steps are numbered from 1 in the folder, in the
answers and in what this prints, as on the click page; the clicks file counts them from 0."""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cwar.capture.annotate import (CLICKS_FORMAT, AnnotateConfig, Frames, check_tolerance_px, validate_clicks,  # noqa: E402
                                   validate_task, view_angle_deg)
from cwar.errors.taxonomy import Tolerances  # noqa: E402
from cwar.io.cameras import Camera  # noqa: E402
from propose_spots_zoom import EDGE, PAD, font  # noqa: E402

KEY_FORMAT = "cw-spot-proposals"
ZOOM_TOOL = Path(__file__).with_name("propose_spots_zoom.py")
SEP_DEG = 20.0   # two photos are "clearly different" from this angle on; the check itself needs check_min_parallax_deg
SEE_DEG = 65.0   # a photo shows a side when the direction to its camera is within this of the side's outward normal
MARGIN = 0.06    # the cut is the box of the machine's projected 3D bounds, widened by this share on every side
# The outline of the machine in a photo, in shares of the photo's longer side (10 px and 20 px on 540 x 960, the
# sizes that hid the surroundings of the two real machines): the projected Gaussians are widened by GROW, about
# 1 cm, and gaps up to twice CLOSE across are closed.
OPAQUE, GROW, CLOSE = 0.3, 10 / 960, 20 / 960
GREY = (128, 128, 128)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
# Sides of the instance frame (+Y up; +Z the front and +X the right as seen from the front when the frame is
# canonical): what is said when it is, what is said when it is not, the outward normal.
SIDES = (("front", "+Z side", (0.0, 0.0, 1.0)), ("back", "-Z side", (0.0, 0.0, -1.0)),
         ("left side", "-X side", (-1.0, 0.0, 0.0)), ("right side", "+X side", (1.0, 0.0, 0.0)),
         ("top", "top", (0.0, 1.0, 0.0)))
STATUS_WORDS = {"checked_ok": "passed", "checked_bad": "failed", "unchecked": "unchecked", "off_part": "off its part",
                "no_spot": "no spot"}


class ProposeError(ValueError):
    """Something cannot be used as it is. ``problems`` says what to do, one line per problem."""

    def __init__(self, problems: str | list[str]) -> None:
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


def _load(path: str | Path, what: str):
    """Read a JSON file. A byte-order mark at its start is skipped: Windows PowerShell writes one, and a model
    may write its answers with it."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise ProposeError(f"cannot read the {what} {Path(path).as_posix()}: {e}") from e


def _write(path: Path, text: str) -> None:
    """Write a text file with plain line ends on every system, as the click page writes its clicks file."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ----------------------------------------------------------------------------- the choice of photos
def view_directions(cams: list[Camera], centre) -> np.ndarray:
    """Unit vectors from the machine's centre to the cameras, (M, 3)."""
    d = np.array([np.asarray(c.center, float) for c in cams]) - np.asarray(centre, float)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def round_and_up(direction) -> tuple[float, float]:
    """A direction as (degrees round the machine from +Z, positive towards +X; degrees above level)."""
    d = np.asarray(direction, float)
    return float(np.degrees(np.arctan2(d[0], d[2]))), float(np.degrees(np.arcsin(np.clip(d[1], -1.0, 1.0))))


def _angles(dirs: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(dirs @ dirs.T, -1.0, 1.0)))


def sides_seen(dirs: np.ndarray, see_deg: float = SEE_DEG) -> np.ndarray:
    """(number of sides, M) bool: which photo shows which side of SIDES."""
    normals = np.array([n for _, _, n in SIDES])
    return np.degrees(np.arccos(np.clip(normals @ np.asarray(dirs, float).T, -1.0, 1.0))) <= see_deg


def side_coverage(dirs: np.ndarray, chosen: list[int], sep_deg: float = SEP_DEG, see_deg: float = SEE_DEG) -> list[dict]:
    """Per side of SIDES: {"photos": the chosen photos that show it, "covered": two of them are at least
    ``sep_deg`` apart}."""
    dirs = np.asarray(dirs, float)
    ang, sees = _angles(dirs), sides_seen(dirs, see_deg)
    out = []
    for s in range(len(SIDES)):
        mine = [i for i in chosen if sees[s, i]]
        out.append({"photos": mine, "covered": any(ang[i, j] >= sep_deg for i in mine for j in mine)})
    return out


def choose_views(dirs: np.ndarray, n: int, include: list[int] | tuple = (), skip: list[int] | tuple = (),
                 sep_deg: float = SEP_DEG, see_deg: float = SEE_DEG) -> list[int]:
    """Choose ``n`` photos spread around the machine; returns their indices, in order round the machine from +Z.

    ``dirs`` are the unit directions from the machine to the cameras. ``include`` are always chosen, ``skip``
    never. A spot is checked in a second photo from a clearly different angle, so the sides come first: for
    each side of SIDES in turn, photos that show it are added until two of them are at least ``sep_deg`` apart
    (the first is the photo that faces the side best, the next the one farthest from every photo chosen so
    far). What is left of ``n`` goes to the photo farthest, in angle, from every photo chosen so far, which
    spreads the photos over the directions the capture has. A side the capture cannot show twice, or for which
    ``n`` is too small, stays as it is: ``side_coverage`` tells."""
    dirs = np.asarray(dirs, float)
    ang, sees = _angles(dirs), sides_seen(dirs, see_deg)
    chosen = list(dict.fromkeys(int(i) for i in include))
    free = [i for i in range(len(dirs)) if i not in set(skip) and i not in chosen]

    def add(cands: list[int], facing: np.ndarray) -> None:
        # farthest from the chosen photos; with none chosen yet, or among equals, the one that faces best
        gap = ang[np.ix_(cands, chosen)].min(1) if chosen else np.zeros(len(cands))
        best = max(range(len(cands)), key=lambda k: (round(float(gap[k]), 6), float(facing[cands[k]])))
        chosen.append(cands[best])
        free.remove(cands[best])

    for s, (_, _, normal) in enumerate(SIDES):
        facing = dirs @ np.array(normal)
        while len(chosen) < n:
            mine = [i for i in chosen if sees[s, i]]
            if any(ang[i, j] >= sep_deg for i in mine for j in mine):
                break
            cands = [i for i in free if sees[s, i] and all(ang[i, j] >= sep_deg for j in mine)]
            if not cands:
                break
            if mine:
                add(cands, facing)
            else:  # the first photo of a side is the one that faces it best
                best = max(cands, key=lambda i: float(facing[i]))
                chosen.append(best)
                free.remove(best)
    front = dirs @ np.array(SIDES[0][2])
    while len(chosen) < n and free:
        add(free, front)
    return sorted(chosen, key=lambda i: (round_and_up(dirs[i])[0] % 360.0, i))


def least_angle_deg(cam_a: Camera, cam_b: Camera, lo, hi) -> float:
    """The least angle between two photos over the machine: the angle at a point between the rays to the two
    cameras (what the second-photo check measures at the spot), taken over a 3 x 3 x 3 grid of the bounds."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    grid = np.array([[x, y, z] for x in (0.0, 0.5, 1.0) for y in (0.0, 0.5, 1.0) for z in (0.0, 0.5, 1.0)])
    return min(view_angle_deg(lo + g * (hi - lo), cam_a, cam_b) for g in grid)


# ----------------------------------------------------------------------------- the cut, the outline, the ruler
def machine_bounds(instance: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(lowest corner, highest corner, the opaque Gaussians' centres or None) of the machine in the instance
    frame: from splat.ply when there is one (the bounds annotate_instance.py writes into object.json), else
    from object.json, else from prep.json."""
    if (instance / "splat.ply").is_file():
        from cwar.io.ply import load_gaussians_ply

        g = load_gaussians_ply(instance / "splat.ply")
        lo, hi = g.bounds()
        return np.asarray(lo, float), np.asarray(hi, float), np.asarray(g.means, float)[np.asarray(g.opacities()) > OPAQUE]
    if (instance / "object.json").is_file():
        b = _load(instance / "object.json", "object file").get("bounds")
        if isinstance(b, dict) and "min" in b and "max" in b:
            return np.asarray(b["min"], float), np.asarray(b["max"], float), None
    if (instance / "prep.json").is_file():
        b = _load(instance / "prep.json", "prep file").get("bounds_m")
        if isinstance(b, list) and len(b) == 2:
            return np.asarray(b[0], float), np.asarray(b[1], float), None
    raise ProposeError(f"{instance.as_posix()} has no splat.ply, and neither object.json nor prep.json gives the machine's "
                       "bounds: prepare the instance first (scripts/real/prep_instance.py)")


def cut_box(cam: Camera, lo, hi, scale: tuple[float, float], size: tuple[int, int], margin: float = MARGIN) -> list[int]:
    """The cut [x0, y0, x1, y1] in pixels of the source image (``scale`` times the stored photo, ``size`` wide and
    high): the box round the eight projected corners of the machine's bounds, widened by ``margin`` of its width
    and height, kept inside the image. The bounds say nothing about where a step's spot is. A camera inside
    or beside the bounds (a corner behind it) gets the whole image."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    uv, z = cam.project(corners)
    if (z <= 1e-6).any():
        return [0, 0, int(size[0]), int(size[1])]
    u, v = uv[:, 0] * scale[0], uv[:, 1] * scale[1]
    mx, my = margin * (u.max() - u.min()), margin * (v.max() - v.min())
    return [int(max(0, u.min() - mx)), int(max(0, v.min() - my)), int(min(size[0], u.max() + mx)), int(min(size[1], v.max() + my))]


def outline_mask(points: np.ndarray, cam: Camera, grow: float = GROW, close: float = CLOSE) -> np.ndarray:
    """The machine's outline in a stored photo, (H, W) bool: the pixels the points (centres of the opaque
    Gaussians) project to, widened by ``grow`` of the photo's longer side, gaps closed with twice ``close`` of
    it, holes filled. Everything outside it is the surroundings. The closing treats the photo's border as
    machine, so a machine that leaves the photo is not eaten into there."""
    from scipy import ndimage

    H, W = cam.height, cam.width
    uv, z = cam.project(points)
    ok = z > 0.05
    u, v = np.floor(uv[ok, 0]).astype(np.int64), np.floor(uv[ok, 1]).astype(np.int64)
    keep = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    m = np.zeros((H, W), np.uint8)
    m[v[keep], u[keep]] = 1
    g, c = max(1, round(grow * max(W, H))), max(1, round(close * max(W, H)))
    m = ndimage.maximum_filter(m, size=2 * g + 1, mode="constant", cval=0)
    m = ndimage.minimum_filter(ndimage.maximum_filter(m, size=2 * c + 1, mode="constant", cval=0), size=2 * c + 1,
                               mode="constant", cval=1)
    return ndimage.binary_fill_holes(m > 0)


def grey_outside(cut: Image.Image, mask: np.ndarray, box: list[int], source_size: tuple[int, int]) -> Image.Image:
    """The cut with everything outside the outline grey. ``mask`` is in the stored photo's pixels; it is taken
    to the source image's size and cut by the same box. The machine's own pixels are unchanged."""
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    if m.size != tuple(source_size):
        m = m.resize(tuple(source_size), Image.BILINEAR).point(lambda x: 255 if x > 100 else 0)
    return Image.composite(cut, Image.new("RGB", cut.size, GREY), m.crop(tuple(box)))


def ruler_step(size: tuple[int, int]) -> int:
    """The distance between two ruler ticks for a photo of that size, in its pixels."""
    longer = max(size)
    return 100 if longer >= 800 else 50 if longer >= 300 else 20


def ruler(im: Image.Image) -> Image.Image:
    """The photo with a pixel ruler on a white border of PAD pixels along its top and left edges: a tick and a
    number every ``ruler_step`` pixels, and a faint yellow line across the photo at every second tick. The number
    n stands on pixel column (or row) n of the photo; pixel (0, 0) is the photo's top left corner. EDGE white
    pixels along the right and the bottom keep the last numbers whole."""
    W, H = im.size
    step = ruler_step(im.size)
    out = Image.new("RGB", (W + PAD + EDGE, H + PAD + EDGE), "white")
    out.paste(im, (PAD, PAD))
    d = ImageDraw.Draw(out, "RGBA")
    f = font(26 if step == 100 else 18 if step == 50 else 11)
    for x in range(0, W, step):
        d.line([(PAD + x, PAD - 14), (PAD + x, PAD)], fill=(0, 0, 0, 255), width=3 if step == 100 else 1)
        d.text((PAD + x - (22 if step == 100 else 8), 8), str(x), fill=(0, 0, 0, 255), font=f)
        if x % (2 * step) == 0 and x > 0:
            d.line([(PAD + x, PAD), (PAD + x, PAD + H)], fill=(255, 255, 0, 70), width=1)
    for y in range(0, H, step):
        d.line([(PAD - 14, PAD + y), (PAD, PAD + y)], fill=(0, 0, 0, 255), width=3 if step == 100 else 1)
        d.text((2, PAD + y - (14 if step == 100 else 7)), str(y), fill=(0, 0, 0, 255), font=f)
        if y % (2 * step) == 0 and y > 0:
            d.line([(PAD, PAD + y), (PAD + W, PAD + y)], fill=(255, 255, 0, 70), width=1)
    return out


# ----------------------------------------------------------------------------- ruler coordinates and stored pixels
def cut_to_stored(photo: dict, x: float, y: float) -> list[int]:
    """The pixel [u, v] of the stored photo under the point (x, y) of a photo's ruler.

    ``photo`` is the photo's entry in the key: "box" is where the cut sits in the source image, "scale" how
    many source pixels one stored pixel is wide and high. Ruler number n is pixel n of the cut, which is pixel
    box + n of the source image, whose centre lies in exactly one stored pixel."""
    sx, sy = photo["scale"]
    return [int((photo["box"][0] + math.floor(x) + 0.5) / sx), int((photo["box"][1] + math.floor(y) + 0.5) / sy)]


def stored_to_cut(photo: dict, px) -> list[int] | None:
    """The point [x, y] of a photo's ruler at the centre of pixel ``px`` of the stored photo; None when the
    cut does not hold it. ``cut_to_stored`` of the result is ``px`` again."""
    sx, sy = photo["scale"]
    x = math.floor((px[0] + 0.5) * sx) - photo["box"][0]
    y = math.floor((px[1] + 0.5) * sy) - photo["box"][1]
    return [x, y] if 0 <= x < photo["size"][0] and 0 <= y < photo["size"][1] else None


def answers_from_clicks(clicks: dict, key: dict) -> list[dict]:
    """The spots of a clicks file as an answers file for the photos of a key: the way back from ``import_answers``,
    which shows that nothing is lost between the ruler and the stored photo. Refuses a spot whose frame is not
    one of the photos, or that the photo's cut does not hold."""
    by_frame = {Path(p["frame"]).stem: p for p in key["photos"]}
    out, problems = [], []
    for s in sorted(clicks.get("spots", []), key=lambda s: s["step"]):
        row = {"step": s["step"] + 1}
        for name, ref in (("spot", s), ("check", s.get("check"))):
            if ref is None:
                row[name] = None
                continue
            p = by_frame.get(Path(ref["frame"]).stem)
            at = stored_to_cut(p, ref["px"]) if p else None
            if at is None:
                problems.append(f"step {s['step'] + 1}: frame {ref['frame']} is not one of the photos of the key"
                                if p is None else
                                f"step {s['step'] + 1}: pixel {list(ref['px'])} of {ref['frame']} is outside the cut of {p['id']}")
                continue
            row[name] = {"photo": p["id"], "x": at[0], "y": at[1]}
        if s.get("note"):
            row["note"] = s["note"]
        out.append(row)
    if problems:
        raise ProposeError(problems)
    return out


# ----------------------------------------------------------------------------- prepare
def _find_frames(names: list[str], frames: dict[str, object], option: str) -> list[str]:
    """The file names of the training photos named by an option (file names or names without the ending)."""
    by_stem = {Path(n).stem: n for n in frames}
    missing = [n for n in names if n not in frames and n not in by_stem]
    if missing:
        raise ProposeError(f"{option}: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not in train/rgb of the "
                           "instance: give frame names as prepare prints them")
    return [n if n in frames else by_stem[n] for n in names]


def _source(stem: str, stored: Path, display: Path | None, full: Path | None) -> tuple[Path, str]:
    """The image a photo is cut from: the display copy when there is one, else the full-resolution frame, else
    the stored photo."""
    for folder, kind in ((display, "display"), (full, "full")):
        for suffix in IMAGE_SUFFIXES if folder else ():
            if (folder / f"{stem}{suffix}").is_file():
                return folder / f"{stem}{suffix}", kind
    return stored, "stored"


def direction_words(round_deg: float, up_deg: float, canonical: bool) -> str:
    """Where a photo was taken from, in words: "the front right (40 degrees round to the right of the front, 22
    degrees above level)". Without a canonical frame the front is not known, and only the degrees are given."""
    if not canonical:
        return f"{round_deg % 360:.0f} degrees round the machine (from an arbitrary start), {up_deg:.0f} degrees above level"
    names = ("front", "front right", "right", "back right", "back", "back left", "left", "front left")
    name = names[int(((round_deg % 360) + 22.5) // 45) % 8]
    turn = "straight on" if abs(round_deg) < 0.5 else f"{abs(round_deg):.0f} degrees round to the {'right' if round_deg > 0 else 'left'} of the front"
    return f"the {name} ({turn}, {up_deg:.0f} degrees above level)"


def prepare(instance: str | Path, task_file: str | Path, out: str | Path, frames_4k: str | Path | None = None,
            display: str | Path | None = None, views: int = 12, skip: list[str] | tuple = (),
            include: list[str] | tuple = (), mask: bool = True, python: str | None = None) -> tuple[dict, list[str]]:
    """Write the folder an AI model works through; returns (the key, the lines to print).

    See the module's text for what is written. ``python`` is the interpreter the instructions name for the zoom
    tool (default: the one running this). Nothing is written when something is refused."""
    from cwar.pipeline import instance_frame

    inst, out = Path(instance), Path(out)
    if not (inst / "train" / "cameras.json").is_file():
        raise ProposeError(f"{inst.as_posix()} has no train/cameras.json: it is not an instance folder (see "
                           "scripts/real/prep_instance.py)")
    task = _load(task_file, "task file")
    problems = validate_task(task)
    if problems:
        raise ProposeError([f"task file {Path(task_file).as_posix()}: {p}" for p in problems])
    for folder, option in ((frames_4k, "--frames-4k"), (display, "--display")):
        if folder is not None and not Path(folder).is_dir():
            raise ProposeError(f"{option}: {Path(folder).as_posix()} is not a folder")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ProposeError(f"{out.as_posix()} exists and is not empty: give a new folder (a prepared folder is never "
                           "written over, a model may be working in it)")
    if not ZOOM_TOOL.is_file():
        raise ProposeError(f"{ZOOM_TOOL.as_posix()} is missing: it is copied into the folder as its zoom tool")
    train = Frames(inst).splits.get("train", {})
    if not train:
        raise ProposeError(f"{inst.as_posix()} has no training photos (train/rgb with train/cameras.json)")
    names = list(train)
    skip, include = _find_frames(list(skip), train, "--skip"), _find_frames(list(include), train, "--include")
    both = sorted(set(skip) & set(include))
    if both:
        raise ProposeError(f"{', '.join(both)}: named by both --skip and --include")
    if views < 2:
        raise ProposeError("--views must be at least 2: every spot is needed in two photos")
    if views < len(include):
        raise ProposeError(f"--views {views} is fewer than the {len(include)} frames of --include: raise --views")
    lo, hi, points = machine_bounds(inst)
    cams = [train[n].camera for n in names]
    dirs = view_directions(cams, (lo + hi) / 2)
    chosen = choose_views(dirs, views, [names.index(n) for n in include], [names.index(n) for n in skip])
    if len(chosen) < 2:
        raise ProposeError((f"--skip leaves {len(chosen)} of the {len(names)} training photos" if skip else
                            f"{inst.as_posix()} has {len(names)} training photo") + ": every spot is needed in two "
                           "photos, so at least two must be left to choose from")
    canonical = bool(instance_frame(inst).get("canonical"))
    side_names = [s[0] if canonical else s[1] for s in SIDES]
    sees = sides_seen(dirs)

    # everything is read and cut before anything is written
    photos, pictures, sizes = [], [], set()
    for k, i in enumerate(chosen):
        fr = train[names[i]]
        src, kind = _source(fr.stem, fr.path, Path(display) if display else None, Path(frames_4k) if frames_4k else None)
        with Image.open(src) as im:
            im = im.convert("RGB")
        with Image.open(fr.path) as stored:
            stored_size = stored.size
        if stored_size != (fr.camera.width, fr.camera.height):
            raise ProposeError(f"train/rgb/{fr.name} is {stored_size[0]} x {stored_size[1]}, but its camera is "
                               f"{fr.camera.width} x {fr.camera.height}: run scripts/real/prep_instance.py again")
        sizes.add(stored_size)
        scale = (im.width / fr.camera.width, im.height / fr.camera.height)
        if abs(scale[0] - scale[1]) > 1e-3 * scale[0] or scale[0] < 1.0:
            raise ProposeError(f"{src.as_posix()} is {im.width} x {im.height}, which is not the stored photo "
                               f"({fr.camera.width} x {fr.camera.height}) enlarged: it is not the frame of {fr.name}")
        box = cut_box(fr.camera, lo, hi, scale, im.size)
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            raise ProposeError(f"{fr.name} does not show the machine: leave it out with --skip {fr.name}")
        cut = im.crop(tuple(box))
        masked = bool(mask and points is not None)
        if masked:
            cut = grey_outside(cut, outline_mask(points, fr.camera), box, im.size)
        az, el = round_and_up(dirs[i])
        photos.append({"id": f"p{k + 1:02d}", "frame": fr.name, "split": "train", "source": src.resolve().as_posix(),
                       "source_kind": kind, "source_size": list(im.size), "scale": list(scale), "box": box,
                       "size": list(cut.size), "masked": masked, "round_deg": round(az, 1), "up_deg": round(el, 1),
                       "shows": [side_names[s] for s in range(len(SIDES)) if sees[s, i]], "camera": fr.camera.to_dict()})
        pictures.append(cut)
    if len(sizes) != 1:
        raise ProposeError("the chosen training photos have different sizes ("
                           + ", ".join(f"{w} x {h}" for w, h in sorted(sizes)) + "): a clicks file holds one frame size")
    pairs = [[photos[a]["id"], photos[b]["id"], round(least_angle_deg(cams[chosen[a]], cams[chosen[b]], lo, hi), 1)]
             for a in range(len(chosen)) for b in range(a + 1, len(chosen))]
    meta = _load(inst / "object.json", "object file") if (inst / "object.json").is_file() else {}
    cfg = AnnotateConfig()
    key = {"format": KEY_FORMAT, "version": 1, "instance": inst.resolve().name, "instance_dir": inst.resolve().as_posix(),
           "model": meta.get("model", "") if isinstance(meta.get("model", ""), str) else "",
           "task": task, "task_file": Path(task_file).resolve().as_posix(), "frame_size": list(sizes.pop()),
           "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "canonical_frame": canonical,
           "bounds": {"min": lo.tolist(), "max": hi.tolist()},
           "options": {"views": views, "skip": skip, "include": include, "mask": mask, "sep_deg": SEP_DEG,
                       "see_deg": SEE_DEG, "margin": MARGIN, "opaque": OPAQUE, "grow": GROW, "close": CLOSE},
           "check": {"min_parallax_deg": cfg.check_min_parallax_deg, "tol_px": check_tolerance_px(cams[chosen[0]], cfg),
                     "tol_m": cfg.check_tol_m},
           "photos": photos, "pairs": pairs}

    out.mkdir(parents=True, exist_ok=True)
    for p, cut in zip(photos, pictures):
        (out / p["id"]).mkdir()
        cut.save(out / p["id"] / "clean.png")
        ruler(cut).save(out / p["id"] / "photo.png")
    shutil.copyfile(ZOOM_TOOL, out / "zoom.py")
    _write(out / "instructions.md", instructions(key, out, python or sys.executable))
    _write(out / "key.json", json.dumps(key, indent=1, ensure_ascii=False) + "\n")

    # what the operator reads
    kinds = {"display": "the display copy", "full": "the full-resolution frame", "stored": "the stored photo"}
    lines = [f"prepared {out.as_posix()}: {len(photos)} of the {len(names)} training photos of {key['instance']}"
             + (f" ({len(skip)} left out by --skip)" if skip else "")]
    for p in photos:
        lines.append(f"  {p['id']}  {p['frame']}  from {direction_words(p['round_deg'], p['up_deg'], canonical)}; cut "
                     f"{p['size'][0]} x {p['size'][1]} out of {kinds[p['source_kind']]} ({p['scale'][0]:g}x)"
                     + (", surroundings greyed" if p["masked"] else ""))
    if len(photos) < views:
        lines.append(f"  only {len(photos)} photos: the instance has no more training photos to choose from")
    cover = side_coverage(dirs, chosen)
    able = side_coverage(dirs, [i for i in range(len(names)) if names[i] not in skip])
    for s, c in enumerate(cover):
        ids = " ".join(photos[chosen.index(i)]["id"] for i in c["photos"]) or "no photo"
        if c["covered"]:
            lines.append(f"  the {side_names[s]} is seen from two clearly different angles ({ids})")
        else:
            lines.append(f"  the {side_names[s]} is NOT seen from two angles at least {SEP_DEG:.0f} degrees apart ({ids}): "
                         + ("raise --views" if able[s]["covered"] else "the capture has no two such training photos of it")
                         + "; a spot that only shows there cannot be checked")
    if not canonical:
        lines.append("  the instance frame is not known to be canonical (prep_instance.py --normalise): the sides are named "
                     "by the frame's axes, not by the machine's front")
    if points is None:
        lines.append("  NOT GREYED: the instance has no splat.ply, so the photos are only cut by the machine's 3D bounds and "
                     "still show what stands round it")
    elif not mask:
        lines.append("  NOT GREYED (--no-mask): the photos are only cut by the machine's 3D bounds and still show what stands "
                     "round it")
    lines.append(f"  look at the photos before the folder goes to a model ({out.as_posix()}/pNN/photo.png): a photo can show "
                 "a person or a room. Leave one out with --skip NAME (into a new folder), and pass blurred copies with "
                 "--display")
    lines.append(f"  then give a model {out.as_posix()}/instructions.md; its answers go to {out.as_posix()}/answers.json")
    return key, lines


def instructions(key: dict, out: Path, python: str) -> str:
    """instructions.md of a prepared folder: what the model is asked, in the folder's own words. The steps and the
    rule are the task file's."""
    task, photos, canonical = key["task"], key["photos"], key["canonical_frame"]
    folder = out.resolve().as_posix()
    labels = {p["name"]: p.get("label") or p["name"] for p in task["parts"]}
    scale = photos[0]["scale"][0]
    tol_px = key["check"]["tol_px"] * scale
    w, h = photos[0]["size"]
    ex = f'"{Path(python).as_posix()}" -I "{folder}/zoom.py"'
    box = f"{w // 4} {h // 4} {w // 4 + min(400, w // 2)} {h // 4 + min(400, h // 2)}"
    L = [
        "# Find the right spot of every step on this machine",
        "",
        f'This folder holds {len(photos)} photos of one machine ("{key["instance"]}"), taken from different sides. For each '
        "step below, find the right spot on the machine and give it as pixel coordinates in TWO of the photos. A program "
        "then turns your coordinates into a 3D point and checks the first photo against the second; a person confirms "
        "the result. There is no AI in that program: what you give is what is used.",
        "",
        f"Work only inside this folder ({folder}). Do not read, list, search or open any file or folder outside it, and "
        "do not use the network. Work alone: do not start other agents.",
        "",
        "## What is in the folder",
        "",
        "- `pNN/photo.png`: a photo, cut to the machine, with a pixel ruler on a white border along its top and left edges",
        "- `pNN/clean.png`: the same photo without the ruler (the zoom tool reads it; you need not open it)",
        "- `zoom.py`: the zoom tool, see below",
        "- `key.json`: says which photo is which frame of the capture, for the program that reads your answers; you need "
        "not open it",
        "- `answers.json`: your answers; you write this file, and the zoom tool writes its pictures into the photo "
        "folders. Write nothing else",
        "",
        ("Grey areas are the surroundings of the machine, hidden on purpose; the machine itself is unchanged. "
         if all(p["masked"] for p in photos) else "")
        + "If a person or part of a person appears in a photo, do not describe them.",
        "",
        "## The steps",
        "",
    ]
    L += [f"{k + 1}. {s['text']} (part: {labels.get(s['part'], s['part'])})" for k, s in enumerate(task["steps"])]
    L += [
        "",
        "## The rule for the right spot",
        "",
        "This is the rule a person who labels the machine by hand is given, word for word. It was written for a page on "
        'which the person clicks: where it says "click", you give the coordinates of that point; the spot\'s note and '
        'the "Notes about this machine" are the "note" of your answer for that step.',
        "",
    ]
    L += ["> " + line if line else ">" for line in task["rule"].splitlines()]
    L += [
        "",
        "Use what is printed on the machine (words, symbols) to decide which control is which.",
        "",
        "## The photos",
        "",
        "| photo | size in pixels | taken from | shows |",
        "| --- | --- | --- | --- |",
    ]
    L += [f"| {p['id']} | {p['size'][0]} x {p['size'][1]} | {direction_words(p['round_deg'], p['up_deg'], canonical)} | "
          f"{', '.join(p['shows']) or 'no side squarely'} |" for p in photos]
    if canonical:
        L += ["", 'Left and right are as seen by someone who faces the front of the machine. "Shows" lists the sides a '
                  "photo sees at a useful angle; a part can still be hidden behind another part."]
    # A pair can confirm a spot when the two photos are the check's least angle apart at the spot: so every pair
    # that far apart everywhere on the machine is allowed (the choice of photos aims at more, SEP_DEG, but
    # neighbours among twelve photos are closer than that, and a spot in a recess is often seen by neighbours only).
    need = key["check"]["min_parallax_deg"]
    far = {p["id"]: [] for p in photos}
    for a, b, deg in key["pairs"]:
        if deg >= need:
            far[a].append(b)
            far[b].append(a)
    L += [
        "",
        "## Two photos for every step",
        "",
        "Give every spot in two photos taken from clearly different angles, and only in photos that show the spot "
        "clearly: in view, not hidden behind another part, not at the very edge of the part's outline. Both points must "
        "be the SAME physical point of the machine. Do not give a point for a spot you cannot see in that photo; choose "
        "another photo.",
        "",
        f"The check: the program takes the 3D point under your first point and projects it into your second photo. It "
        f"must fall within about {tol_px:.0f} pixels of your second point (about 1 cm on the machine), and the two "
        f"photos must be at least {key['check']['min_parallax_deg']:.0f} degrees apart as seen from the spot.",
        "",
    ]
    if all(len(bs) == len(photos) - 1 for bs in far.values()):
        L += [f"Any two of these photos are at least {need:.0f} degrees apart everywhere on the machine, so any two "
              "that show the spot clearly will do. Prefer two that are well apart."]
    else:
        L += [f"These pairs of photos are at least {need:.0f} degrees apart everywhere on the machine; use one of them "
              "for each step, and prefer two that are well apart:", ""]
        L += [f"- {a} with {', '.join(bs) if bs else 'no other photo'}" for a, bs in far.items()]
    L += [
        "",
        "## How to look",
        "",
        "Open a photo with your image-reading tool. The numbers of the ruler are pixel coordinates of the photo: x to "
        "the right, y downwards, (0, 0) at the photo's top left corner (the white border is not part of the photo). "
        f"Ticks stand every {ruler_step((w, h))} pixels, and faint yellow lines cross the photo at every second tick. "
        "Always read coordinates against the ruler, never against the picture's own pixels: your viewer may show the "
        "picture smaller than it is.",
        "",
        "To look closer, run the zoom tool on a rectangle of a photo, given in the ruler's coordinates:",
        "",
        f"    {ex} <photo> <x0> <y0> <x1> <y1>",
        "",
        f"for example `{ex} {photos[0]['id']} {box}`. It saves an enlarged cut of that rectangle in the photo's folder "
        "and prints its path. The cut carries a ruler in the SAME coordinates as the photo, with finer ticks. Open it "
        "with your image-reading tool. Zoom in at least once on every point you give and read its coordinates on the "
        "fine ruler; zoom again on a smaller rectangle when a printed word or symbol is too small to read.",
        "",
        "To check a point you have read, add `--mark <x>,<y>` to the same command: the cut then has a cross with an "
        "open centre at that point. If the cross is not where you meant, correct the coordinates.",
        "",
        "## The answers",
        "",
        f"Write `{folder}/answers.json`: a JSON list with one object per step, like this (the numbers are made up):",
        "",
        "    [",
        '     {"step": 1,',
        f'      "spot":  {{"photo": "{photos[0]["id"]}", "x": 812, "y": 455}},',
        f'      "check": {{"photo": "{photos[min(2, len(photos) - 1)]["id"]}", "x": 640, "y": 500}},',
        '      "confidence": 0.9,',
        '      "basis": "the word printed under the button",',
        '      "note": ""}',
        "    ]",
        "",
        '- "step": the number of the step, as numbered above.',
        '- "spot": the point in the photo that faces the spot best: the photo\'s id and the point\'s x and y on its '
        "ruler, as whole numbers.",
        '- "check": the same physical point in a second photo, taken from a clearly different angle (see above).',
        '- "confidence": your probability, from 0 to 1, that the point is on the right part and within 3 cm of the right '
        "spot.",
        '- "basis": one short phrase saying what you relied on (which printed word or symbol you read, or the shape of '
        "the part).",
        '- "note": anything the rule asks you to say, or that made the step ambiguous (two controls that could both be '
        'meant); "" when there is nothing.',
        '- If this machine has no part for a step, give "spot": null and "check": null, and say so in "note".',
        "",
        "Write the file after every step, with all your answers so far: you may be cut off before the end. When all "
        "steps are answered, read the file once more against the list of steps, and finish with a short message that "
        "says which steps you answered and what was ambiguous.",
        "",
    ]
    return "\n".join(L)


# ----------------------------------------------------------------------------- import
def predict_check(cam_a: Camera, px_a, cam_b: Camera, px_b, cfg: AnnotateConfig | None = None) -> dict:
    """What the cameras alone say about a spot clicked in two photos, before annotate_instance.py checks it.

    The first click is a line of sight from the first camera, and the spot lies somewhere on it; so it must show
    on one line of the second photo. Returns {"parallax_deg": the angle between the two photos at the point
    where the two lines of sight pass closest (the check needs check_min_parallax_deg), "miss_px": how far the
    second click is from the first click's line, in pixels of the second photo (above "tol_px" the check cannot
    pass), "gap_m": how far apart the two lines of sight pass, "tol_px", "ahead": both closest points lie in
    front of their cameras}. It does not see the splat's depth, so it cannot say that a spot will pass."""
    cfg = cfg or AnnotateConfig()
    o1, d1 = (x[0] for x in cam_a.ray(np.array([[px_a[0] + 0.5, px_a[1] + 0.5]])))
    o2, d2 = (x[0] for x in cam_b.ray(np.array([[px_b[0] + 0.5, px_b[1] + 0.5]])))
    w, b = o1 - o2, float(d1 @ d2)
    den = 1.0 - b * b
    if den < 1e-12:  # the same line of sight: no angle at all
        t1 = t2 = float(np.linalg.norm(w)) or 1.0
    else:
        t1, t2 = (b * float(d2 @ w) - float(d1 @ w)) / den, (float(d2 @ w) - b * float(d1 @ w)) / den
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    uv, _ = cam_b.project(p1[None])
    return {"parallax_deg": view_angle_deg((p1 + p2) / 2, cam_a, cam_b),
            "miss_px": float(np.linalg.norm(uv[0] - np.array([px_b[0] + 0.5, px_b[1] + 0.5]))),
            "gap_m": float(np.linalg.norm(p1 - p2)), "tol_px": check_tolerance_px(cam_b, cfg),
            "ahead": bool(t1 > 0 and t2 > 0)}


def _read_answers(answers, key: dict) -> tuple[dict[int, dict], list[str]]:
    """The answers by step (counted from 0), each {"spot": (photo, [u, v]) | None, "check": ..., "note",
    "confidence", "basis"}, and the problems that stop the import."""
    steps = key["task"]["steps"]
    photos = {p["id"]: p for p in key["photos"]}
    if isinstance(answers, dict) and isinstance(answers.get("answers"), list):
        answers = answers["answers"]
    if not isinstance(answers, list):
        return {}, ['the answers file must hold a JSON list with one object per step: [{"step", "spot", "check", ...}]']
    out: dict[int, dict] = {}
    problems: list[str] = []

    def point(ref, where: str):
        if not isinstance(ref, dict):
            problems.append(f'{where}: must be null or {{"photo", "x", "y"}} (found {ref!r})')
            return None
        p = photos.get(ref.get("photo")) if isinstance(ref.get("photo"), str) else None
        if p is None:
            problems.append(f'{where}: "photo" {ref.get("photo")!r} is not a photo of the folder ({", ".join(photos)})')
            return None
        x, y = ref.get("x"), ref.get("y")
        if not (_is_number(x) and _is_number(y)):
            problems.append(f'{where}: "x" and "y" must be numbers read off the ruler of {p["id"]} (found {x!r}, {y!r})')
            return None
        if not (0 <= x < p["size"][0] and 0 <= y < p["size"][1]):
            problems.append(f'{where}: ({x:g}, {y:g}) is outside {p["id"]}, which is {p["size"][0]} x {p["size"][1]}: read '
                            "the coordinates against the ruler, not against the picture with its white border")
            return None
        return p, cut_to_stored(p, x, y)

    for i, a in enumerate(answers):
        k = a.get("step") if isinstance(a, dict) else None
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= len(steps):
            problems.append(f'answers[{i}]: "step" {k!r} is not a step of the task (steps are numbered 1 to {len(steps)})')
            continue
        where = f'step {k} ("{steps[k - 1]["text"]}")'
        if k - 1 in out:
            problems.append(f"{where}: answered twice: keep one of the two")
            continue
        rec = {"spot": None, "check": None, "note": a.get("note") if isinstance(a.get("note"), str) else "",
               "confidence": a.get("confidence") if _is_number(a.get("confidence")) else None,
               "basis": a.get("basis") if isinstance(a.get("basis"), str) else ""}
        out[k - 1] = rec
        if a.get("spot") is None:
            if a.get("check") is not None:
                problems.append(f'{where}: has a "check" but no "spot": give the spot, or set both to null')
            continue
        rec["spot"] = point(a["spot"], f"{where}, spot")
        if a.get("check") is not None:
            rec["check"] = point(a["check"], f"{where}, check")
            if rec["spot"] and rec["check"] and rec["spot"][0]["frame"] == rec["check"][0]["frame"]:
                problems.append(f"{where}: the check is in the same photo as the spot ({rec['spot'][0]['id']}): give the "
                                "spot again in a photo taken from a clearly different angle")
    return out, problems


def import_answers(answers, key: dict, clicks_in: dict | None = None, clicks_in_name: str = "") -> tuple[dict, list[str]]:
    """A clicks file ("cw-clicks", version 1) from a model's answers; returns (the file's content, the lines to
    print).

    Each spot is {"step" (from 0), "part", "frame", "px", "check": {"frame", "px"} | null, "note"?}, px in pixels
    of the stored photo, exactly as the click page writes it. Parts, hidden marks and the model name come from
    ``clicks_in`` (its spots are not copied: a step the model left out has no spot); without it the file has
    spots only. The result is put through annotate's own validation: a problem other than "a part with a spot
    has no clicks" stops the import. Raises ProposeError with every problem."""
    if (not isinstance(key, dict) or key.get("format") != KEY_FORMAT or key.get("version") != 1
            or not all(isinstance(key.get(k), t) for k, t in (("instance", str), ("task", dict), ("frame_size", list),
                                                                  ("photos", list)))):
        raise ProposeError(f'the key must be the key.json of a prepared folder ("format": "{KEY_FORMAT}", "version": 1), '
                           "whole as prepare wrote it")
    task, name = key["task"], key["instance"]
    if clicks_in is not None:
        if not isinstance(clicks_in, dict) or clicks_in.get("format") != CLICKS_FORMAT or clicks_in.get("version") != 1:
            raise ProposeError(f'--clicks-in is not a clicks file ("format": "{CLICKS_FORMAT}", "version": 1)')
        wrong = [f'--clicks-in is for {what} {clicks_in.get(k)!r}, but the folder was prepared for {mine!r}: pass the '
                 "clicks file of this machine and task" for k, what, mine in
                 (("instance", "instance", name), ("task", "task", task["id"]), ("frame_size", "photos of", key["frame_size"]))
                 if clicks_in.get(k) != mine]
        if wrong:
            raise ProposeError(wrong)
    found, problems = _read_answers(answers, key)
    if problems:
        raise ProposeError(problems)

    cams = {p["id"]: Camera.from_dict(p["camera"]) for p in key["photos"]}
    cfg = AnnotateConfig()
    spots, lines, no_spot = [], [], []
    for k, st in enumerate(task["steps"]):
        a = found.get(k)
        head = f"  step {k + 1} ({st['part']}):"
        if a is None:
            lines.append(f"{head} not answered: the step has no spot")
            continue
        said = "".join([f"; confidence {a['confidence']:g}" if a["confidence"] is not None else "",
                        f"; basis: {a['basis']}" if a["basis"] else "", f"; note: {a['note']}" if a["note"] else ""])
        if a["spot"] is None:
            lines.append(f"{head} no spot given{said}")
            no_spot.append(f"Step {k + 1} ({st['text']}): the model gave no spot" + (f": {a['note']}" if a["note"] else "."))
            continue
        (p1, px1) = a["spot"]
        spot = {"step": k, "part": st["part"], "frame": p1["frame"], "px": px1, "check": None}
        text = f"{head} {p1['id']} {p1['frame']} {px1}"
        if a["check"] is None:
            text += "; NO SECOND PHOTO: annotate_instance.py leaves the spot unchecked"
        else:
            (p2, px2) = a["check"]
            spot["check"] = {"frame": p2["frame"], "px": px2}
            pred = predict_check(cams[p1["id"]], px1, cams[p2["id"]], px2, cfg)
            text += (f", second photo {p2['id']} {p2['frame']} {px2}; {pred['parallax_deg']:.0f} degrees apart, the second "
                     f"point is {pred['miss_px']:.1f} px from the first point's line of sight (allowed: {pred['tol_px']:.0f})")
            if not pred["ahead"] or pred["miss_px"] > pred["tol_px"]:
                text += "; CANNOT PASS the check: the two points are not one spot"
            elif pred["parallax_deg"] < cfg.check_min_parallax_deg:
                text += (f"; WILL STAY UNCHECKED: the two photos are less than {cfg.check_min_parallax_deg:.0f} degrees "
                         "apart at the spot")
        if a["note"]:
            spot["note"] = a["note"]
        spots.append(spot)
        lines.append(text + said)

    src = clicks_in or {}
    notes = (f"Spots: proposed by an AI model and imported by scripts/real/propose_spots.py on "
             f"{time.strftime('%Y-%m-%d %H:%M')}; no person has confirmed them yet.")
    if no_spot:
        notes += " " + " ".join(no_spot)
    if clicks_in is not None:
        notes += (f" Parts and hidden marks: copied from {clicks_in_name or 'an earlier clicks file'}"
                  + (", whose notes follow (what they say about spots is about that file's spots).\n" + src["notes"]
                     if isinstance(src.get("notes"), str) and src["notes"] else "."))
    clicks = {"format": CLICKS_FORMAT, "version": 1, "instance": name,
              "model": src["model"] if isinstance(src.get("model"), str) else key.get("model", ""),
              "task": task["id"], "frame_size": list(key["frame_size"]), "spots": spots,
              "parts": copy.deepcopy(src.get("parts", [])), "hidden": copy.deepcopy(src.get("hidden", [])), "notes": notes}

    inst = Path(key.get("instance_dir", ""))
    frames = Frames(inst) if key.get("instance_dir") and (inst / "train" / "cameras.json").is_file() else None
    found_problems = validate_clicks(clicks, task, frames, name)
    bare = [p for p in found_problems if 'has a spot but no clicks under "parts"' in p]
    other = [p for p in found_problems if p not in bare]
    if other:
        raise ProposeError([f"the clicks file would not be read by annotate_instance.py: {p}" for p in other])
    lines.insert(0, f"{len(spots)} of {len(task['steps'])} steps have a spot, {sum(s['check'] is not None for s in spots)} "
                    "with a second photo" + ("" if frames is not None else
                                             " (the instance folder of the key is gone: frame names were not checked)"))
    if clicks_in is None:
        lines.append("  no --clicks-in: the file has spots only. annotate_instance.py checks it with --stages spots alone "
                     "and refuses it for every other stage (every part with a spot needs clicks under \"parts\"); to build "
                     "an instance, seed the click page with it (click_page.py --clicks) and add the part clicks there, or "
                     "import again with --clicks-in")
    elif bare:
        lines.append(f"  --clicks-in has no clicks for {len(bare)} part(s) with a spot: annotate_instance.py refuses the "
                     "file for every stage but --stages spots alone until they are clicked (" + "; ".join(bare) + ")")
    lines.append("  the lines above come from the cameras alone; the check itself needs the splat: run "
                 "annotate_instance.py on a copy of the instance, and let a person look at its check pictures")
    return clicks, lines


# ----------------------------------------------------------------------------- compare
def _anchors(instance: str | Path) -> dict:
    """The right spots of an annotation, {"anchors" (one per step, in step order), "instance", "splat", "source"}:
    anchors_gt of object.json ("object"). When stage object has not run on the folder, or annotation/report.json
    says it is out of date (the spots were made again since), or object.json came with a copy and is of other
    clicks than the spots stage read in this folder, the spots of stage spots ("spots"): they are
    checked in their second photo but not yet moved onto or tested against their part, which needs the part
    clicks and SAM. A spot its check contradicted is not used, as in object.json."""
    inst = Path(instance)
    report = _load(inst / "annotation" / "report.json", "annotation report") if (inst / "annotation" / "report.json").is_file() else {}
    meta = _load(inst / "object.json", "object file") if (inst / "object.json").is_file() else {}
    stages = report.get("stages") or {}
    spots = (stages.get("spots") or {}).get("spots")
    of_object = (meta.get("annotation") or {}).get("digests") or {}
    # An object.json that stage object did not write in this folder (the report knows no such stage: the file came
    # with a copy of another annotation) and that is of other clicks than the spots stage read here: nothing marks
    # it out of date, but its spots are not those that were checked in this folder.
    copied = (isinstance(spots, list) and "object" not in stages and of_object.get("clicks") is not None
              and (report.get("digests") or {}).get("clicks") not in (None, of_object["clicks"]))
    if (isinstance(meta.get("anchors_gt"), list) and meta["anchors_gt"] and "object" not in (report.get("stale") or {})
            and not copied):
        return {"anchors": sorted(meta["anchors_gt"], key=lambda a: a["step"]), "instance": meta.get("instance"),
                "splat": of_object.get("splat"), "source": "object"}
    if isinstance(spots, list) and (inst / "annotation" / "task.json").is_file():
        by_step = {s["step"]: s for s in spots}
        anchors = []
        for k, st in enumerate(_load(inst / "annotation" / "task.json", "task file")["steps"]):
            s = by_step.get(k, {})
            a = {"step": k, "part": st["part"], "position": s.get("position"), "status": s.get("status", "no_spot")}
            if a["status"] == "checked_bad":
                a["clicked_position"], a["position"] = a["position"], None
            anchors.append(a)
        return {"anchors": anchors, "instance": Path(str(report.get("instance") or inst.resolve())).name,
                "splat": (report.get("digests") or {}).get("splat"), "source": "spots"}
    raise ProposeError(f"{inst.as_posix()} is not an annotated instance (no object.json with anchors_gt, no spots in "
                       "annotation/report.json): run scripts/real/annotate_instance.py on it first, at least --stages spots")


def compare(a: str | Path, b: str | Path, tol_m: float | None = None) -> dict:
    """The right spots of two annotations of the same machine, step by step.

    Returns {"rows": [{"step" (from 0), "part", "a", "b" (the status of each: "checked_ok", ...), "distance_m"
    (None when one of the two has no point), "unused" (the sides whose point is one the annotation does not
    use: it failed its check or lies off its part, and the distance is to where it was clicked)}], "both",
    "within", "tol_m", "median_m", "max_m", "sources" (where the spots of a and b were read: "object" or "spots",
    see ``_anchors``), "warnings"}. The distances mean something only when both annotations are in the same
    frame; a different splat, or another instance name, is told as a warning."""
    tol = Tolerances().correct_m if tol_m is None else float(tol_m)
    ma, mb = _anchors(a), _anchors(b)
    aa, ab = ma["anchors"], mb["anchors"]
    if [(x["step"], x["part"]) for x in aa] != [(x["step"], x["part"]) for x in ab]:
        raise ProposeError("the two annotations have different steps: they are not of the same task ("
                           f"{len(aa)} steps in {Path(a).as_posix()}, {len(ab)} in {Path(b).as_posix()})")
    rows, dists = [], []
    for x, y in zip(aa, ab):
        px, py = (r.get("position") if r.get("position") is not None else r.get("clicked_position") for r in (x, y))
        d = None if px is None or py is None else float(np.linalg.norm(np.asarray(px, float) - np.asarray(py, float)))
        unused = [n for n, r in (("a", x), ("b", y)) if r.get("position") is None and r.get("clicked_position") is not None]
        rows.append({"step": int(x["step"]), "part": x["part"], "a": x.get("status", "no_spot"), "b": y.get("status", "no_spot"),
                     "distance_m": d, "unused": unused})
        if d is not None and not unused:
            dists.append(d)
    warnings = []
    if ma["instance"] != mb["instance"]:
        warnings.append(f'a is the instance "{ma["instance"]}" and b "{mb["instance"]}": the comparison is meant for two '
                        "annotations of one machine")
    if ma["splat"] != mb["splat"]:
        warnings.append("the two annotations are on different splats: the distances mean something only if both instances "
                        "are in the same frame (the same prep_instance.py options)")
    return {"rows": rows, "both": len(dists), "within": sum(d <= tol for d in dists), "tol_m": tol,
            "median_m": float(np.median(dists)) if dists else None, "max_m": max(dists) if dists else None,
            "sources": [ma["source"], mb["source"]], "warnings": warnings}


def compare_text(result: dict, a: str | Path, b: str | Path) -> str:
    """The comparison as a table for the terminal, steps numbered from 1."""
    only = " (stage spots only: checked in the second photo, not yet tested against the part)"
    lines = [f"{n}: {Path(p).as_posix()}{only if src == 'spots' else ''}" for n, p, src in zip("ab", (a, b), result["sources"])]
    lines += ["step  part                  check of a    check of b    distance between the two spots"]
    for r in result["rows"]:
        if r["distance_m"] is None:
            dist = "-"
        else:
            dist = f"{r['distance_m'] * 100:.1f} cm" + (f" (the point of {' and '.join(r['unused'])} is not used: it failed its "
                                                         "check or lies off its part)" if r["unused"] else "")
        lines.append(f"{r['step'] + 1:<5} {r['part']:<21} {STATUS_WORDS.get(r['a'], r['a']):<13} "
                     f"{STATUS_WORDS.get(r['b'], r['b']):<13} {dist}")
    n = len(result["rows"])
    if result["both"]:
        lines.append(f"{result['both']} of {n} steps have a spot in both; {result['within']} of them within "
                     f"{result['tol_m'] * 100:.0f} cm; median {result['median_m'] * 100:.1f} cm, largest "
                     f"{result['max_m'] * 100:.1f} cm")
    else:
        lines.append(f"no step of {n} has a spot in both annotations")
    return "\n".join(lines + [f"warning: {w}" for w in result["warnings"]])


# ----------------------------------------------------------------------------- the command
def _names(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="write the folder an AI model works through")
    p.add_argument("--instance", required=True, help="the instance folder (scripts/real/prep_instance.py)")
    p.add_argument("--task", required=True, help="the task file (cw-task)")
    p.add_argument("--out", required=True, help="the folder to write: new or empty")
    p.add_argument("--frames-4k", default=None, help="folder of full-resolution frames named <stem>.jpg")
    p.add_argument("--display", default=None, help="folder whose frames are preferred, for example blurred copies")
    p.add_argument("--views", type=int, default=12, help="how many photos (default %(default)s)")
    p.add_argument("--skip", default="", help="comma-separated training frames to leave out")
    p.add_argument("--include", default="", help="comma-separated training frames that must be among the photos")
    p.add_argument("--no-mask", action="store_true", help="do not grey out what is outside the machine's outline")
    p = sub.add_parser("import", help="turn a model's answers into a clicks file")
    p.add_argument("--answers", required=True, help="the answers.json the model wrote")
    p.add_argument("--key", required=True, help="key.json of the prepared folder")
    p.add_argument("--out", required=True, help="the clicks file to write; never an existing file")
    p.add_argument("--clicks-in", default=None, help="a clicks file whose parts and hidden marks are copied")
    p = sub.add_parser("compare", help="compare the right spots of two annotations of one machine")
    p.add_argument("--a", required=True, help="an annotated instance folder")
    p.add_argument("--b", required=True, help="another annotation of the same machine")
    a = ap.parse_args(argv)
    try:
        if a.command == "prepare":
            _, lines = prepare(a.instance, a.task, a.out, a.frames_4k, a.display, a.views, _names(a.skip), _names(a.include),
                               mask=not a.no_mask)
            print("\n".join(lines))
        elif a.command == "import":
            out = Path(a.out)
            if out.exists():
                raise ProposeError(f"{out.as_posix()} exists: give a new file name (a clicks file is never written over)")
            clicks, lines = import_answers(_load(a.answers, "answers file"), _load(a.key, "key"),
                                           None if a.clicks_in is None else _load(a.clicks_in, "clicks file"),
                                           "" if a.clicks_in is None else Path(a.clicks_in).name)
            out.parent.mkdir(parents=True, exist_ok=True)
            _write(out, json.dumps(clicks, indent=1, ensure_ascii=False) + "\n")
            print(f"wrote {out.as_posix()}: " + "\n".join(lines))
        else:
            print(compare_text(compare(a.a, a.b), a.a, a.b))
    except ProposeError as e:
        print(f"propose_spots {a.command}: stopped on {len(e.problems)} problem(s):", file=sys.stderr)
        for line in e.problems:
            print(f"  - {line}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
