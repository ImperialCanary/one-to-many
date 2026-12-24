"""Build the click page: one self-contained HTML file on which a person marks, for one real machine, the right
spot of every task step (checked in a second view), clicks for SAM-assisted part masks, and the parts that are
removed or covered in held-out frames. The page works offline from file:// and exports a clicks file
("cw-clicks", version 1) that scripts/real/annotate_instance.py reads.

Usage (repo root):
  click_page.py INSTANCE --task TASK.json --out PAGE.html [--frames a,b,...] [--splits train,heldout]
                [--train-frames 12] [--max-frames 40] [--clicks EXISTING.json] [--model NAME] [--instance NAME]
                [--jpeg-quality 85]

INSTANCE is an instance folder as scripts/real/prep_instance.py writes it: train/ and, with held-out views,
heldout/, each with cameras.json and rgb/. Frames are embedded at their native size, so a click is a pixel
of the frame the cameras describe: px = [u, v] = [column, row], pixel centre (u + 0.5, v + 0.5). Re-encoding
as JPEG changes colours, never the pixel grid; --jpeg-quality 0 embeds lossless PNG. The cameras go into the
page as well, so that it can show how far round a photo is from the photo of a spot, draw the line along which
the spot can appear in another photo, and say when a second-angle click cannot pass the reader's check.

By default the page shows --train-frames training frames spread evenly over the capture, plus every held-out
frame, plus every frame named by --frames or used by --clicks. Above --max-frames, held-out frames are thinned
first, and the script prints which frames were left out.

Standard library and PIL only, so it runs in any of the environments."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

SPLITS = ("train", "heldout")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
CLICKS_FORMAT, TASK_FORMAT, PAGE_FORMAT = "cw-clicks", "cw-task", "cw-click-page"
MIN_PART_FRAMES = 3      # the checklist asks for positive clicks on a part in at least this many frames
THUMB_HEIGHT = 96
# The second-view check of the reader (cwar.capture.annotate.AnnotateConfig), which the page predicts from the cameras:
CHECK_MIN_DEG = 15.0     # check_min_parallax_deg: two views closer than this cannot check the depth of a spot
CHECK_TOL_FRAC = 0.0125  # check_tol_frac and check_tol_min_px: how far, in pixels, the spot may fall from the
CHECK_TOL_MIN_PX = 3.0   # second click; the spot always falls on one line of that photo, so a click farther than
                         # this from the line cannot pass


@dataclass(frozen=True)
class Frame:
    """One image of an instance. `name` is the image file name, which is the "frame" of the clicks file."""

    name: str
    split: str
    path: Path
    ambiguous: bool = False                      # the same file name exists in another split of the instance
    camera_size: tuple[int, int] | None = None   # (width, height) the camera file gives, when it gives one
    pose: tuple[float, ...] | None = None        # fx, fy, cx, cy, world-to-camera rotation by rows, camera centre

    @property
    def key(self) -> str:
        return f"{self.split}/{self.name}"


def natural_key(name: str) -> tuple:
    """Sort key that orders frame names by their numbers (2 before 10), which is capture order."""
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", name) if t)


def _pose(c: dict) -> tuple[float, ...] | None:
    """(fx, fy, cx, cy, the world-to-camera rotation row by row, the camera centre) of a camera entry, or None
    without intrinsics and a "w2c" matrix. The page needs no more to relate a pixel of one photo to another."""
    try:
        k = [float(c[n]) for n in ("fx", "fy", "cx", "cy")]
        m = c["w2c"]
        r = [[float(m[i][j]) for j in range(3)] for i in range(3)]
        t = [float(m[i][3]) for i in range(3)]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    centre = [-sum(r[i][j] * t[i] for i in range(3)) for j in range(3)]   # C = -R^T t
    return tuple(k + [x for row in r for x in row] + centre)


def _camera_entries(split_dir: Path) -> dict[str, tuple[tuple[int, int] | None, tuple[float, ...] | None]] | None:
    """{frame stem: ((width, height) or None, pose or None)} from <split>/cameras.json, or None when there is no
    usable file."""
    path = split_dir / "cameras.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    cams = data.get("cameras") if isinstance(data, dict) else None
    if not isinstance(cams, list):
        return None
    out: dict[str, tuple[tuple[int, int] | None, tuple[float, ...] | None]] = {}
    for c in cams:
        if isinstance(c, dict) and c.get("name"):
            size = (int(c["width"]), int(c["height"])) if "width" in c and "height" in c else None
            out[Path(str(c["name"])).stem] = (size, _pose(c))
    return out


def list_frames(instance: str | Path, splits: Sequence[str] = SPLITS) -> tuple[list[Frame], list[str]]:
    """Every frame of the given splits, in capture order within a split, and notes on what was skipped.

    Only images that have a camera in <split>/cameras.json are listed, because a click without a camera
    cannot be turned into a 3D point. A split without cameras.json lists all its images, with a note."""
    instance = Path(instance)
    for s in splits:
        if s not in SPLITS:
            raise ValueError(f"unknown split {s!r}: a clicks file can only name frames of {' or '.join(SPLITS)}")
    found: list[tuple[str, Path, tuple]] = []
    notes: list[str] = []
    for split in dict.fromkeys(splits):
        d = instance / split
        rgb = d / "rgb"
        if not rgb.is_dir():
            notes.append(f"no {split}/rgb in {instance}" if d.is_dir() else f"no {split}/ in {instance}")
            continue
        files = sorted((p for p in rgb.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: natural_key(p.name))
        entries = _camera_entries(d)
        if entries is None:
            notes.append(f"{split}/cameras.json is missing or not a cw-cameras file: all {len(files)} images are listed")
            found += [(split, p, (None, None)) for p in files]
            continue
        with_camera = [p for p in files if p.stem in entries]
        if len(with_camera) < len(files):
            notes.append(f"{split}: {len(files) - len(with_camera)} image(s) without a camera in cameras.json are not listed")
        missing = sorted(set(entries) - {p.stem for p in files}, key=natural_key)
        if missing:
            notes.append(f"{split}: {len(missing)} camera(s) without an image in rgb/ (first: {missing[0]})")
        found += [(split, p, entries[p.stem]) for p in with_camera]
    count: dict[str, int] = {}
    for split, p, _ in found:
        count[p.name] = count.get(p.name, 0) + 1
    # Ambiguity is judged on the whole instance, not on the listed splits: a reader of the clicks file looks a
    # bare frame name up in train/ first, whichever splits this page shows.
    other = {s: {p.name for p in (instance / s / "rgb").iterdir()} if (instance / s / "rgb").is_dir() else set()
             for s in SPLITS}
    frames = [Frame(p.name, split, p, count[p.name] > 1 or any(p.name in other[s] for s in SPLITS if s != split), cam[0], cam[1])
              for split, p, cam in found]
    return frames, notes


def spread(n: int, k: int) -> list[int]:
    """k indices spread evenly over range(n), ends included; all of them when k >= n."""
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def find_frame(frames: Sequence[Frame], name: str) -> Frame:
    """The frame a name refers to: "<split>/<file>", a file name or a stem. Without a split, train comes first
    and then heldout, which is the rule readers of the clicks file use. Raises ValueError when there is none."""
    name = name.strip().replace("\\", "/")
    split, _, rest = name.rpartition("/")
    if split and split not in SPLITS:
        raise ValueError(f"frame {name!r}: unknown split {split!r}")
    for s in ([split] if split else SPLITS):
        for f in frames:
            if f.split == s and (f.name == rest or Path(f.name).stem == rest):
                return f
    where = split or " or ".join(sorted({f.split for f in frames}) or SPLITS)
    raise ValueError(f"frame {name!r} not found in {where} (frames are named like "
                     f"{frames[0].name if frames else '00000.png'})")


def _order(frames: Iterable[Frame]) -> list[Frame]:
    return sorted(frames, key=lambda f: (SPLITS.index(f.split), natural_key(f.name)))


def _names(frames: Sequence[Frame], limit: int = 12) -> str:
    shown = ", ".join(f.name for f in frames[:limit])
    return shown + (f", ... ({len(frames) - limit} more)" if len(frames) > limit else "")


def select_frames(frames: Sequence[Frame], *, train_frames: int = 12, max_frames: int = 40,
                  named: Sequence[str] = ()) -> tuple[list[Frame], list[str]]:
    """The frames the page shows, in page order (train, then heldout, each in capture order), and warnings.

    Default: `train_frames` training frames spread evenly, every held-out frame, and every `named` frame.
    Named frames are always kept. When that is more than `max_frames`, held-out frames are thinned evenly
    first (spots and part clicks go on training frames, which the splat has seen), then training frames; a
    warning says which frames were left out. Raises ValueError for an unknown name or when there is no frame."""
    if train_frames < 0 or max_frames < 1:
        raise ValueError("--train-frames must be 0 or more and --max-frames 1 or more")
    if not frames:
        raise ValueError("the instance has no frames: expected <instance>/train/rgb or <instance>/heldout/rgb "
                         "with images, as scripts/real/prep_instance.py writes them")
    keep: dict[str, Frame] = {}
    for n in named:
        if n.strip():
            f = find_frame(frames, n)
            keep[f.key] = f
    train = [f for f in _order(frames) if f.split == "train" and f.key not in keep]
    held = [f for f in _order(frames) if f.split == "heldout" and f.key not in keep]
    # The spread counts the named training frames, so naming one does not add a thirteenth.
    n_named_train = sum(f.split == "train" for f in keep.values())
    pick_train = [train[i] for i in spread(len(train), max(0, train_frames - n_named_train))]
    warnings: list[str] = []
    if len(keep) + len(pick_train) + len(held) > max_frames:
        budget = max(0, max_frames - len(keep))
        kept_train = [pick_train[i] for i in spread(len(pick_train), min(budget, len(pick_train)))]
        kept_held = [held[i] for i in spread(len(held), budget - len(kept_train))]
        out_held = [f for f in held if f not in kept_held]
        out_train = [f for f in pick_train if f not in kept_train]
        parts = []
        if out_held:
            parts.append(f"{len(out_held)} held-out frame(s): {_names(out_held)} (hidden parts cannot be marked on them)")
        if out_train:
            parts.append(f"{len(out_train)} training frame(s): {_names(out_train)}")
        warnings.append(f"--max-frames {max_frames}: left out {' and '.join(parts)}. "
                        "Raise --max-frames or build a second page with --frames to cover them.")
        if len(keep) > max_frames:
            warnings.append(f"the {len(keep)} named frames alone exceed --max-frames {max_frames}; all of them are kept")
        pick_train, held = kept_train, kept_held
    return _order([*keep.values(), *pick_train, *held]), warnings


def load_task(path: str | Path) -> dict:
    """Read and check a task file ("cw-task", version 1): id, title, steps [{text, part}], parts, rule."""
    task = json.loads(Path(path).read_text(encoding="utf-8"))
    check_task(task)
    return task


def check_task(task: dict) -> None:
    if not isinstance(task, dict) or task.get("format") != TASK_FORMAT or task.get("version") != 1:
        raise ValueError(f'not a task file: expected "format": "{TASK_FORMAT}", "version": 1')
    if not isinstance(task.get("id"), str) or not task["id"]:
        raise ValueError("the task has no id")
    steps = task.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("the task has no steps")
    for k, s in enumerate(steps):
        if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not isinstance(s.get("part"), str) or not s["part"]:
            raise ValueError(f"task step {k}: expected {{\"text\": str, \"part\": str}}")
    for k, p in enumerate(task.get("parts") or []):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
            raise ValueError(f"task part {k}: expected {{\"name\": str, ...}}")


def _is_px(px, size: tuple[int, int] | None) -> bool:
    ok = isinstance(px, list) and len(px) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in px)
    return ok and (size is None or (0 <= px[0] < size[0] and 0 <= px[1] < size[1]))


def clicks_frames(clicks: dict) -> list[str]:
    """The frames a clicks file names, as "<split>/<file>" where it gives a split and as "<file>" otherwise."""
    refs: list[dict] = []
    for s in clicks.get("spots") or []:
        refs.append(s)
        if isinstance(s, dict) and isinstance(s.get("check"), dict):
            refs.append(s["check"])
    for p in clicks.get("parts") or []:
        refs += (p.get("clicks") or []) if isinstance(p, dict) else []
    refs += clicks.get("hidden") or []
    out = []
    for r in refs:
        if isinstance(r, dict) and isinstance(r.get("frame"), str) and r["frame"]:
            out.append(f"{r['split']}/{r['frame']}" if r.get("split") in SPLITS else r["frame"])
    return list(dict.fromkeys(out))


def check_clicks(clicks: dict, task: dict, frame_size: tuple[int, int] | None = None) -> list[str]:
    """Check a clicks file against the task and the frame size. Returns the problems of single entries, which
    the page skips and reports. Raises ValueError when the whole file cannot be used: wrong format, another
    task, or another frame size (its pixels would mean other points)."""
    if not isinstance(clicks, dict) or clicks.get("format") != CLICKS_FORMAT or clicks.get("version") != 1:
        raise ValueError(f'not a clicks file: expected "format": "{CLICKS_FORMAT}", "version": 1')
    if clicks.get("task") not in (None, task["id"]):
        raise ValueError(f"the clicks are for task {clicks['task']!r}, the page is for task {task['id']!r}")
    size = clicks.get("frame_size")
    if frame_size is not None and size is not None and list(size) != list(frame_size):
        raise ValueError(f"the clicks are for {size[0]} x {size[1]} frames, the frames are {frame_size[0]} x {frame_size[1]}")
    problems: list[str] = []
    seen: set[int] = set()
    steps = task["steps"]
    for k, s in enumerate(clicks.get("spots") or []):
        step = s.get("step") if isinstance(s, dict) else None
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(steps):
            problems.append(f"spots[{k}]: step {step!r} is not a step of the task (0 to {len(steps) - 1})")
            continue
        if step in seen:
            problems.append(f"spots[{k}]: a second spot for step {step}")
        seen.add(step)
        if s.get("part") != steps[step]["part"]:
            problems.append(f"spots[{k}]: part {s.get('part')!r}, but step {step} of the task is on {steps[step]['part']!r}")
        if not isinstance(s.get("frame"), str) or not _is_px(s.get("px"), frame_size):
            problems.append(f"spots[{k}]: no frame, or px {s.get('px')!r} is not a pixel of the frame")
        c = s.get("check")
        if c is not None and (not isinstance(c, dict) or not isinstance(c.get("frame"), str) or not _is_px(c.get("px"), frame_size)):
            problems.append(f"spots[{k}].check: no frame, or px is not a pixel of the frame")
    for k, p in enumerate(clicks.get("parts") or []):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
            problems.append(f"parts[{k}]: no name")
            continue
        for j, c in enumerate(p.get("clicks") or []):
            if (not isinstance(c, dict) or not isinstance(c.get("frame"), str) or not _is_px(c.get("px"), frame_size)
                    or c.get("label") not in (0, 1)):
                problems.append(f"parts[{k}] ({p['name']}).clicks[{j}]: needs a frame, a pixel of the frame and label 0 or 1")
    for k, h in enumerate(clicks.get("hidden") or []):
        if not isinstance(h, dict) or not isinstance(h.get("frame"), str) or not isinstance(h.get("parts"), list):
            problems.append(f"hidden[{k}]: expected {{\"frame\": str, \"parts\": [str]}}")
    return problems


def _data_uri(img: Image.Image, quality: int) -> str:
    buf = io.BytesIO()
    if quality > 0:
        img.save(buf, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 2)
        mime = "image/jpeg"
    else:
        img.save(buf, "PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def embed_frame(frame: Frame, jpeg_quality: int = 85) -> tuple[dict, dict]:
    """(configuration entry, {"image", "thumb"} data URIs) of a frame. The image keeps its native size.

    Raises ValueError when the image is not the size its camera says: its pixels would not be the camera's."""
    with Image.open(frame.path) as im:
        img = im.convert("RGB")
    w, h = img.size
    if frame.camera_size is not None and frame.camera_size != (w, h):
        raise ValueError(f"{frame.key} is {w} x {h}, but its camera in cameras.json is "
                         f"{frame.camera_size[0]} x {frame.camera_size[1]}: clicks on it would not be camera pixels")
    thumb = img.resize((max(1, round(w * THUMB_HEIGHT / h)), THUMB_HEIGHT), Image.BILINEAR)
    meta = {"name": frame.name, "split": frame.split, "width": w, "height": h, "ambiguous": frame.ambiguous}
    if frame.pose is not None:
        p = [round(x, 7) for x in frame.pose]
        meta["cam"] = {"f": p[:4], "r": p[4:13], "c": p[13:16]}
    return meta, {"image": _data_uri(img, jpeg_quality), "thumb": _data_uri(thumb, 70)}


def _det3(m) -> float:
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def look_centre(frames: Sequence[Frame]) -> list[float] | None:
    """The point nearest to the optical axes of the frames' cameras: where they look, which is the machine. The
    page puts a spot there along the line of sight of its click, to say how far round another photo is before
    the second click gives the point itself. None with fewer than two cameras or with parallel axes."""
    a = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    n = 0
    for f in frames:
        if f.pose is None:
            continue
        d, c = f.pose[10:13], f.pose[13:16]       # the optical axis is the third row of world-to-camera
        for i in range(3):
            for j in range(3):
                p = (1.0 if i == j else 0.0) - d[i] * d[j]
                a[i][j] += p
                b[i] += p * c[j]
        n += 1
    det = _det3(a)
    if n < 2 or abs(det) < 1e-9 * n ** 3:
        return None
    return [round(_det3([[b[i] if j == k else a[i][j] for j in range(3)] for i in range(3)]) / det, 7) for k in range(3)]


def check_tolerance_px(size: tuple[int, int]) -> float:
    """How far, in pixels, a spot may fall from its second click in the reader's check, for frames of this size."""
    return max(CHECK_TOL_MIN_PX, CHECK_TOL_FRAC * max(size))


def _json_for_script(obj) -> str:
    """JSON that is safe inside a <script> element: no "<", ">" or "&", ASCII only."""
    text = json.dumps(obj, ensure_ascii=True, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def storage_key(instance: str, task_id: str) -> str:
    """The localStorage key of the page's autosave: one per instance and task."""
    return f"cw-clicks:{instance}:{task_id}"


def build_page(task: dict, frames: Sequence[Frame], *, instance: str, model: str = "", clicks: dict | None = None,
               jpeg_quality: int = 85, notes: Sequence[str] = ()) -> str:
    """The click page as one HTML string.

    `frames` are embedded in the order given. `clicks` (a clicks file) is put into the configuration unchanged;
    the page starts from it. `notes` are shown on the page, so they are written for the person who labels (for
    example which test photos the page leaves out); what only the builder can act on stays in the terminal.
    Raises ValueError for an unusable task or clicks file, for frames of different sizes, and for an image
    whose size differs from its camera's."""
    check_task(task)
    if not frames:
        raise ValueError("no frames to put on the page")
    metas, images = [], []
    for f in frames:
        meta, uris = embed_frame(f, jpeg_quality)
        metas.append(meta)
        images.append(uris)
    sizes = sorted({(m["width"], m["height"]) for m in metas})
    if len(sizes) > 1:
        raise ValueError("the frames have different sizes (" + ", ".join(f"{w} x {h}" for w, h in sizes) +
                         "), but a clicks file has one frame_size: build one page per size")
    size = sizes[0]
    if clicks is not None:
        check_clicks(clicks, task, size)
    config = {"format": PAGE_FORMAT, "version": 1, "instance": instance, "model": model, "task": task,
              "frame_size": [size[0], size[1]], "frames": metas, "clicks": clicks,
              "storage_key": storage_key(instance, task["id"]), "min_part_frames": MIN_PART_FRAMES,
              "notes": list(notes), "center": look_centre(frames), "min_check_deg": CHECK_MIN_DEG,
              "check_tol_px": check_tolerance_px(size)}
    title = (f"{model} ({instance})" if model else instance) + f" - clicks for {task.get('title') or task['id']}"
    return (PAGE.replace("__CW_TITLE__", html.escape(title))
            .replace("__CW_CONFIG__", _json_for_script(config))
            .replace("__CW_IMAGES__", _json_for_script(images)))


def read_page(page: str) -> tuple[dict, list[dict]]:
    """The configuration and the embedded images ([{"image", "thumb"}], in frame order) of a built page."""
    out = []
    for block in ("cw-config", "cw-images"):
        m = re.search(rf'<script type="application/json" id="{block}">(.*?)</script>', page, re.S)
        if m is None:
            raise ValueError(f"no {block} block: not a click page")
        out.append(json.loads(m.group(1)))
    return out[0], out[1]


def _instance_info(instance_dir: Path) -> dict:
    path = instance_dir / "object.json"
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return {}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the offline click page for one instance.")
    ap.add_argument("instance", help="instance folder (train/, heldout/)")
    ap.add_argument("--task", required=True, help="task file (cw-task)")
    ap.add_argument("--out", required=True, help="the HTML file to write")
    ap.add_argument("--frames", default="", help="frames to add: file names or stems, comma-separated; split/name picks a split")
    ap.add_argument("--splits", default=",".join(SPLITS), help="splits to take frames from (default train,heldout)")
    ap.add_argument("--train-frames", type=int, default=12, help="training frames, spread evenly over the capture")
    ap.add_argument("--max-frames", type=int, default=40, help="cap on the number of frames on the page")
    ap.add_argument("--clicks", default=None, help="clicks file to start from (its frames are added to the page)")
    ap.add_argument("--model", default=None, help="product model; two units of one model share it")
    ap.add_argument("--instance", dest="instance_name", default=None, help="instance name written into the clicks file")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="1-95; 0 embeds lossless PNG")
    a = ap.parse_args(argv)
    try:
        if not 0 <= a.jpeg_quality <= 95:
            raise ValueError("--jpeg-quality must be 0 (lossless PNG) or 1 to 95")
        instance_dir = Path(a.instance)
        if not instance_dir.is_dir():
            raise ValueError(f"{instance_dir} is not a folder")
        task = load_task(a.task)
        clicks = json.loads(Path(a.clicks).read_text(encoding="utf-8")) if a.clicks else None
        info = _instance_info(instance_dir)
        from_clicks = clicks if isinstance(clicks, dict) else {}
        name = a.instance_name or from_clicks.get("instance") or info.get("instance") or instance_dir.resolve().name
        model = a.model if a.model is not None else (from_clicks.get("model") or info.get("model") or "")
        frames, notes = list_frames(instance_dir, [s.strip() for s in a.splits.split(",") if s.strip()])
        named = [n for n in a.frames.split(",") if n.strip()]
        warnings: list[str] = []
        page_notes: list[str] = []     # the same news for the person who labels: plain words, no options
        folder = instance_dir.resolve().name
        if name != folder:
            warnings.append(f"the clicks file will name the instance {name!r}, but the folder is {folder!r}: "
                            "scripts/real/annotate_instance.py refuses clicks whose \"instance\" is not the name of "
                            f"the instance folder (build the page with --instance {folder} unless the folder is renamed)")
            page_notes.append(f'This page calls the machine "{name}", but its photos come from "{folder}", so the clicks '
                              "file would be refused. Ask whoever made this page to make it again before you start.")
        if clicks is not None:
            check_clicks(clicks, task)                       # fails early on a file of another format or task
            for ref in clicks_frames(clicks):
                try:
                    find_frame(frames, ref)
                    named.append(ref)
                except ValueError:
                    warnings.append(f"--clicks names frame {ref}, which is not in the instance: its clicks are kept "
                                    "and exported unchanged, but cannot be seen on the page")
        chosen, cap = select_frames(frames, train_frames=a.train_frames, max_frames=a.max_frames, named=named)
        warnings += cap
        left_out = [Path(f.name).stem for f in frames if f.split == "heldout" and f not in chosen]
        if left_out:
            shown = ", ".join(left_out[:12]) + (", ..." if len(left_out) > 12 else "")
            page_notes.append((f"{len(left_out)} test photos are" if len(left_out) > 1 else "1 test photo is") +
                              f" not on this page ({shown}): parts taken out or covered in "
                              f"{'them' if len(left_out) > 1 else 'it'} cannot be marked here.")
        page = build_page(task, chosen, instance=name, model=model, clicks=clicks, jpeg_quality=a.jpeg_quality,
                          notes=page_notes)
        config, _ = read_page(page)
        if clicks is not None:
            warnings += [f"--clicks: {p} (the page skips this entry)"
                         for p in check_clicks(clicks, task, tuple(config["frame_size"]))]
    except (ValueError, OSError) as e:
        print(f"click_page: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    for n in notes:
        print(f"note: {n}")
    for w in warnings:
        print(f"warning: {w}")
    by_split = {s: sum(f.split == s for f in chosen) for s in SPLITS}
    print(f"{out}: {len(chosen)} frames ({by_split['train']} train, {by_split['heldout']} held-out) of "
          f"{config['frame_size'][0]} x {config['frame_size'][1]}, {len(page) / 1e6:.1f} MB, "
          f"instance {name!r}, model {model!r}, task {task['id']!r}, {len(task['steps'])} steps")
    return 0


PAGE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__CW_TITLE__</title>
<style>
:root { --bg: #f3f4f6; --panel: #ffffff; --line: #d3d8e0; --ink: #1b2230; --muted: #5a6474; --accent: #1f5fd0;
  --ok: #1a7f37; --half: #9a6700; --bad: #c62828; --sel: #e4edff; }
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { font: 13px/1.4 system-ui, "Segoe UI", Roboto, Arial, sans-serif; color: var(--ink); background: var(--bg);
  display: flex; flex-direction: column; overflow: hidden; }
button, input, textarea { font: inherit; color: inherit; }
button { border: 1px solid var(--line); background: #fff; border-radius: 4px; padding: 3px 9px; cursor: pointer; }
button:hover { border-color: var(--accent); }
button:disabled { color: #9aa3b0; cursor: default; border-color: var(--line); }
button.on { background: var(--accent); border-color: var(--accent); color: #fff; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
h1 { font-size: 15px; margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
h2 { font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 12px 0 4px; }
header { background: var(--panel); border-bottom: 1px solid var(--line); padding: 6px 10px; }
header .row { display: flex; align-items: center; gap: 10px; }
header .actions { margin-left: auto; display: flex; align-items: center; gap: 6px; flex: none; }
#cw-save { color: var(--muted); font-size: 12px; max-width: 420px; text-align: right; }
#cw-save.bad { color: var(--bad); font-weight: 600; }
#cw-save b { color: var(--half); }
#cw-rule summary, #cw-guide summary { cursor: pointer; }
#cw-rule { margin-bottom: 8px; padding: 4px 8px; background: #fffbea; border: 1px solid #ecd9a0; border-radius: 4px; }
#cw-rule-text p { margin: 3px 0; }
#cw-rule-text ul { list-style: disc; margin: 3px 0; padding-left: 18px; }
#cw-guide { margin-bottom: 8px; padding: 4px 8px; background: #f7f9fc; border: 1px solid var(--line); border-radius: 4px; }
#cw-guide summary { font-weight: 600; }
#cw-guide ol { list-style: decimal; margin: 4px 0 2px; padding-left: 20px; }
#cw-guide li { margin: 3px 0; }
#cw-nextstep { margin: 6px 0 0; padding: 4px 7px; background: var(--sel); border-radius: 4px; }
#cw-nextstep:empty { display: none; }
#cw-notice { margin-top: 4px; padding: 4px 8px; background: #fff6d6; border: 1px solid #e3c96a; border-radius: 4px;
  max-height: 6em; overflow: auto; }
#cw-notice.error { background: #fde3e1; border-color: #e5958f; }
#cw-notice button { float: right; margin-left: 8px; }
#cw-notice ul { margin: 0; padding-left: 18px; }
main { flex: 1; min-height: 0; display: grid; grid-template-columns: 350px minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr) auto; }
body.portrait main { grid-template-columns: 350px minmax(0, 1fr) 128px; grid-template-rows: minmax(0, 1fr); }
#cw-panel { overflow: auto; background: var(--panel); border-right: 1px solid var(--line); padding: 8px 10px 16px; }
#cw-modes { display: flex; gap: 4px; }
#cw-modes button { flex: 1; }
#cw-progress { margin-top: 6px; color: var(--muted); }
ul, ol { list-style: none; margin: 0; padding: 0; }
.item { border: 1px solid var(--line); border-left: 4px solid #b6bdc9; border-radius: 4px; padding: 3px 6px; margin-bottom: 3px;
  cursor: pointer; background: #fff; }
.item.half { border-left-color: var(--half); }
.item.done { border-left-color: var(--ok); }
.item.sel { background: var(--sel); border-color: var(--accent); border-left-width: 4px; }
.item .line { display: flex; align-items: baseline; gap: 6px; }
.item .num { font-weight: 700; min-width: 1.2em; }
.item .txt { flex: 1; }
.tag { font: 11px ui-monospace, Consolas, monospace; color: var(--muted); }
.sub { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 2px 10px; }
.sub .miss { color: var(--half); }
.sub .ok { color: var(--ok); }
.sub .warn { color: var(--bad); flex-basis: 100%; }
.sub button { border: 0; padding: 0; background: none; color: var(--ok); text-decoration: underline; }
.swatch { width: 11px; height: 11px; border-radius: 50%; border: 1px solid #0006; flex: none; align-self: center; }
.note { width: 100%; margin-top: 3px; border: 1px solid var(--line); border-radius: 3px; padding: 1px 4px; }
.hint { color: var(--muted); font-size: 12px; margin: 4px 0 0; }
#cw-addpart { display: flex; gap: 4px; margin-top: 4px; }
#cw-addpart input { min-width: 0; flex: 1; border: 1px solid var(--line); border-radius: 3px; padding: 2px 4px; }
#cw-hidden label { display: block; padding: 1px 0; }
#cw-hidden-box.focus { outline: 2px solid var(--accent); outline-offset: 4px; border-radius: 2px; }
#cw-conflicts li { color: var(--bad); margin-bottom: 2px; }
#cw-list li { display: flex; align-items: center; gap: 6px; padding: 1px 0; border-bottom: 1px solid #eef0f3; cursor: pointer; }
#cw-list li .what { flex: 1; }
#cw-list li .where { font: 11px ui-monospace, Consolas, monospace; color: var(--muted); }
#cw-list .del { padding: 0 6px; color: var(--bad); }
#cw-notes { width: 100%; height: 56px; border: 1px solid var(--line); border-radius: 3px; resize: vertical; }
.keys { color: var(--muted); font-size: 12px; }
.keys li { margin: 2px 0; }
kbd { font: 11px ui-monospace, Consolas, monospace; border: 1px solid var(--line); border-radius: 3px; padding: 0 3px; background: #f7f8fa; }
#cw-viewer { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
#cw-tools { display: flex; align-items: center; gap: 5px; padding: 5px 8px; background: var(--panel);
  border-bottom: 1px solid var(--line); flex-wrap: wrap; }
#cw-tools .gap { width: 10px; }
#cw-frame { font-weight: 600; }
.split { font-size: 11px; border-radius: 3px; padding: 0 5px; color: #fff; background: #51606f; white-space: nowrap; }
.split.heldout { background: #8a3fc4; }
#cw-warning { position: absolute; left: 0; right: 0; bottom: 0; z-index: 2; background: #fde3e1; border-top: 1px solid #e5958f;
  color: #7a1712; padding: 4px 8px; font-weight: 600; }
#cw-warning button { float: right; }
#cw-view { position: relative; flex: 1; min-height: 0; background: #20242b; overflow: hidden; user-select: none; }
#cw-view canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; border: 0; padding: 0; margin: 0; }
#cw-overlay { cursor: crosshair; touch-action: none; }
#cw-status { display: flex; gap: 14px; padding: 3px 8px; background: var(--panel); border-top: 1px solid var(--line);
  height: calc(2.8em + 7px); overflow: hidden; }
#cw-cursor { font: 12px ui-monospace, Consolas, monospace; min-width: 150px; flex: none; }
#cw-msg { min-width: 0; overflow: hidden; }
#cw-zoom { display: inline-block; min-width: 3.4em; }
#cw-todo li { color: var(--half); margin-bottom: 2px; }
#cw-msg.bad { color: var(--bad); font-weight: 600; }
#cw-thumbs { grid-column: 1 / -1; display: flex; gap: 4px; overflow-x: auto; padding: 5px 8px; background: var(--panel);
  border-top: 1px solid var(--line); }
body.portrait #cw-thumbs { grid-column: auto; flex-direction: row; flex-wrap: wrap; align-content: flex-start; overflow-x: hidden;
  overflow-y: auto; border-top: 0; border-left: 1px solid var(--line); padding: 5px; }
.thumb { flex: none; padding: 2px; border: 2px solid transparent; background: #fff; border-radius: 4px; text-align: center;
  font-size: 11px; line-height: 1.25; width: 106px; }
body.portrait .thumb { width: 52px; font-size: 10px; }
body.portrait .thumb .split { font-size: 9px; padding: 0 3px; }
.thumb img { display: block; margin: 0 auto 2px; max-width: 100%; height: 60px; object-fit: contain; }
body.portrait .thumb img { height: 84px; }
.thumb.sel { border-color: var(--accent); background: var(--sel); }
.thumb .n { color: var(--muted); display: block; }
.thumb .n.has { color: var(--ok); font-weight: 600; }
.thumb .nm { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.thumb .ang { display: block; font-weight: 700; min-height: 1.25em; }
/* Under a wide photo the thumbnails are a row under the photo: lines that wrap, or appear, would change its height
   and so the size of the photo. Each line keeps one line's height; the full text is in its tooltip. */
body:not(.portrait) .thumb .n, body:not(.portrait) .thumb .ang { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ang.good { color: var(--ok); }
.ang.near, .ang.wide, .ang.far { color: var(--half); }
.ang.bad { color: var(--bad); }
.shade { position: fixed; inset: 0; background: #0008; display: flex; align-items: center; justify-content: center; z-index: 10; }
.shade[hidden] { display: none; }
.box { background: #fff; border-radius: 6px; padding: 16px 18px; max-width: 620px; width: calc(100% - 40px);
  box-shadow: 0 8px 30px #0006; }
.box h3 { margin: 0 0 8px; font-size: 15px; }
.box p { margin: 4px 0; }
.box .buttons { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
#cw-json .box { max-width: 760px; }
#cw-json textarea { width: 100%; height: 50vh; font: 12px ui-monospace, Consolas, monospace; }
#cw-json-help.bad { color: var(--bad); font-weight: 600; }
.fatal { padding: 20px; color: var(--bad); font-weight: 600; }
</style>
</head>
<body>
<header>
  <div class="row">
    <h1 id="cw-title"></h1>
    <div class="actions">
      <span id="cw-save" role="status"></span>
      <button id="cw-download" class="primary" title="Save your clicks as a file. Keep it: the copy in this browser is only a backup.">Download my clicks</button>
      <button id="cw-copy" title="Copy your clicks to the clipboard as text (JSON)">Copy as text</button>
      <button id="cw-load" title="Carry on from a clicks file you downloaded earlier">Open a clicks file</button>
      <button id="cw-show-json" title="See your clicks as text (JSON), or paste the text of a clicks file">Show as text</button>
      <input type="file" id="cw-file" accept=".json,application/json" hidden>
    </div>
  </div>
  <div id="cw-notice" hidden></div>
</header>
<main>
  <aside id="cw-panel">
    <details id="cw-guide" open><summary>How to label this machine</summary>
      <ol>
        <li><b>Spots.</b> Pick a step in list 1. In a scan photo (grey tag) where its part faces you, click where a
          hand would touch first (see "Where to click" below).</li>
        <li><b>Second angle.</b> Click the very same point again in another photo that shows the same side of the
          part. The number under each thumbnail says how many degrees round that photo is: green ones (20 to 45&deg;)
          are best; for a round part such as a handle or a knob, take one 20 to 35&deg; round. The dashed line in the
          photo shows where the point can be. This page checks only that the click is on the dashed line and far
          enough round: annotate_instance.py also checks the depth (the two clicks must meet within 1.5 cm), which a
          spot on a part that runs along the dashed line can still fail. Run it on a copy before calling a spot done.</li>
        <li><b>Parts.</b> Press <kbd>P</kbd> and pick a part in list 2. Click on it in at least 3 photos taken from
          different sides. <kbd>Shift</kbd>+click or right-click just outside it, on whatever is next to it, to show
          where it ends. Then add every other button and knob of this machine with the two boxes under list 2 (its
          name and its kind), and click on them too.</li>
        <li><b>Taken out or covered.</b> On each test photo (purple tag), press <kbd>H</kbd> and tick the parts that
          have been taken out, or that something such as a hand covers. A part that only faces away from the camera
          is not ticked.</li>
        <li><b>Save.</b> Press "Download my clicks" when you finish or take a break. This browser keeps your work
          too, but the file is what counts.</li>
      </ol>
    </details>
    <details id="cw-rule" open><summary><b>Where to click</b> (the rule for every step)</summary>
      <div id="cw-rule-text"></div></details>
    <div id="cw-modes">
      <button id="cw-mode-spot" title="Click where a hand would touch first for the selected step; a click in another photo is its second angle (key S)">Spots (S)</button>
      <button id="cw-mode-part" title="Click on the selected part; Shift+click or right-click marks a point that is not the part (key P)">Parts (P)</button>
      <button id="cw-mode-hidden" title="On test photos: tick the parts that are taken out or covered (key H)">Hidden (H)</button>
    </div>
    <div id="cw-progress"></div>
    <p id="cw-nextstep"></p>
    <h2>1. Steps: the spot, then the same point from another angle</h2>
    <ol id="cw-steps"></ol>
    <h2>2. Parts: where each part is, and where it is not</h2>
    <ul id="cw-parts"></ul>
    <div id="cw-addpart">
      <input id="cw-newpart" type="text" placeholder="part, e.g. hot water knob" aria-label="Name of a part to add">
      <input id="cw-newconcept" type="text" placeholder="kind, e.g. knob" aria-label="What kind of part it is: the same word as the parts it could be mistaken for (button, knob, ...)" style="max-width: 110px">
      <button id="cw-addpart-go">Add</button>
    </div>
    <p class="hint" id="cw-parthint"></p>
    <div id="cw-hidden-box">
      <h2>3. Hidden in this photo: taken out or covered</h2>
      <div id="cw-hidden"></div>
    </div>
    <div id="cw-conflict-box" hidden>
      <h2>Please check</h2>
      <ul id="cw-conflicts"></ul>
    </div>
    <div id="cw-todo-box" hidden>
      <h2>Still to do before the file can be used</h2>
      <ul id="cw-todo"></ul>
    </div>
    <h2>Your clicks <label style="text-transform: none; letter-spacing: 0"><input type="checkbox" id="cw-list-here" checked> in this photo only</label></h2>
    <ul id="cw-list"></ul>
    <h2>Notes about this machine</h2>
    <textarea id="cw-notes" placeholder="Anything worth knowing, for example: this machine has no steam knob, so step 7 has no spot."></textarea>
    <h2>Keyboard shortcuts</h2>
    <ul class="keys">
      <li><kbd>&larr;</kbd> <kbd>&rarr;</kbd> previous or next photo</li>
      <li><kbd>1</kbd>-<kbd>9</kbd> pick a step (in Parts mode: a part)</li>
      <li><kbd>S</kbd> <kbd>P</kbd> <kbd>H</kbd> switch to Spots, Parts or Hidden</li>
      <li><kbd>Shift</kbd>+click or right-click: not the part (in Parts mode)</li>
      <li><kbd>Z</kbd> or <kbd>Delete</kbd> undo the last change</li>
      <li><kbd>Esc</kbd> cancel, or unselect the step or part</li>
      <li>Mouse wheel or <kbd>+</kbd> <kbd>-</kbd> zoom &middot; <kbd>F</kbd> fit the photo &middot; drag to move it</li>
    </ul>
  </aside>
  <section id="cw-viewer">
    <div id="cw-tools">
      <button id="cw-prev" title="Previous photo (left arrow)">&larr; Prev</button>
      <button id="cw-next" title="Next photo (right arrow)">Next &rarr;</button>
      <span id="cw-frame"></span> <span id="cw-split" class="split"></span>
      <span class="gap"></span>
      <button id="cw-zoom-out" title="Zoom out (-)">&minus;</button>
      <button id="cw-zoom-in" title="Zoom in (+)">+</button>
      <button id="cw-fit" title="Fit the whole photo in the window (F)">Fit</button>
      <button id="cw-100" title="Zoom to 100%">100%</button>
      <span id="cw-zoom"></span>
      <label><input type="checkbox" id="cw-keep"> keep the zoom when changing photo</label>
      <span class="gap"></span>
      <button id="cw-undo" title="Undo the last change (Z or Delete)">Undo</button>
    </div>
    <div id="cw-view"><canvas id="cw-image"></canvas><canvas id="cw-overlay"></canvas><div id="cw-warning" role="alert" hidden></div></div>
    <div id="cw-status"><span id="cw-cursor"></span><span id="cw-msg" role="status"></span></div>
  </section>
  <nav id="cw-thumbs" aria-label="Photos"></nav>
</main>
<div id="cw-dialog" class="shade" hidden><div class="box" role="dialog" aria-modal="true">
  <h3 id="cw-dialog-title"></h3><div id="cw-dialog-body"></div><div class="buttons" id="cw-dialog-buttons"></div></div></div>
<div id="cw-json" class="shade" hidden><div class="box" role="dialog" aria-modal="true">
  <h3 id="cw-json-title">Your clicks as text (JSON)</h3>
  <p id="cw-json-help">Copy the text from here, or paste the text of a clicks file and press "Load this text".</p>
  <textarea id="cw-json-text" spellcheck="false"></textarea>
  <div class="buttons"><button id="cw-json-load" class="primary">Load this text</button>
    <button id="cw-json-refresh">Show this page's clicks again</button>
    <button id="cw-json-backup" title="The saved clicks this browser kept when you last chose &quot;Start from ...&quot; on opening the page">Show the backup</button>
    <button id="cw-json-close">Close</button></div></div></div>
<script type="application/json" id="cw-config">__CW_CONFIG__</script>
<script type="application/json" id="cw-images">__CW_IMAGES__</script>
<script>
(() => {
'use strict';
const $ = (id) => document.getElementById(id);
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const k of Object.keys(props || {})) {
    const v = props[k];
    if (v === undefined || v === null) continue;
    if (k === 'class') n.className = v || '';
    else if (k === 'text') n.textContent = v;
    else if (k === 'dataset') Object.assign(n.dataset, v);
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k in n) n[k] = v;
    else if (v !== false) n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(c);
  return n;
}

let CONFIG, IMAGES;
try {
  CONFIG = JSON.parse($('cw-config').textContent);
  IMAGES = JSON.parse($('cw-images').textContent);
} catch (e) {
  document.body.replaceChildren(el('p', {class: 'fatal', text: 'The data of this page is damaged: ' + e.message}));
  return;
}
const FRAMES = CONFIG.frames, TASK = CONFIG.task, STEPS = TASK.steps || [];
const W = CONFIG.frame_size[0], H = CONFIG.frame_size[1];
const KEY = CONFIG.storage_key, BACKUP_KEY = CONFIG.storage_key + ':backup';
const MIN_FRAMES = CONFIG.min_part_frames || 3;
const HAS_HELDOUT = FRAMES.some((f) => f.split === 'heldout');
const SPLIT_LABEL = {train: 'scan', heldout: 'test'};
const SPLIT_TIP = {train: 'Scan photo: one of the photos the 3D scan was built from. Put spots and part clicks here.',
  heldout: 'Test photo: kept out of the 3D scan, to test the method on. Here you only tick the parts that have been taken out or that something covers.'};
const photoName = (name) => String(name).replace(/\.[^.]+$/, '');
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// ---- the cameras: how far round one photo is from another, and where a spot can appear in another photo ------
// A photo's camera: f = [fx, fy, cx, cy], r = the world-to-camera rotation row by row, c = the camera centre.
const CENTRE = CONFIG.center || null, MIN_DEG = CONFIG.min_check_deg || 15, TOL_PX = CONFIG.check_tol_px || 12;
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const along = (o, d, t) => [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
const camOf = (i) => (i >= 0 && FRAMES[i].cam) || null;
// The line of sight through pixel px of photo i: from the camera centre o, unit direction d; null without a camera.
function sight(i, px) {
  const c = camOf(i);
  if (!c) return null;
  const x = (px[0] + 0.5 - c.f[2]) / c.f[0], y = (px[1] + 0.5 - c.f[3]) / c.f[1], r = c.r;
  const d = [r[0] * x + r[3] * y + r[6], r[1] * x + r[4] * y + r[7], r[2] * x + r[5] * y + r[8]], n = Math.sqrt(dot3(d, d));
  return {o: c.c, d: [d[0] / n, d[1] / n, d[2] / n]};
}
// A world point (or, with dir, a direction) in photo j, as homogeneous pixel coordinates [u w, v w, w].
function toPhoto(j, X, dir) {
  const c = camOf(j), r = c.r, v = dir ? X : sub3(X, c.c);
  const x = r[0] * v[0] + r[1] * v[1] + r[2] * v[2], y = r[3] * v[0] + r[4] * v[1] + r[5] * v[2], z = r[6] * v[0] + r[7] * v[1] + r[8] * v[2];
  return [c.f[0] * x + c.f[2] * z, c.f[1] * y + c.f[3] * z, z];
}
// The line of photo j on which the point clicked at px in photo i must appear (whatever its depth), as [a, b, c]
// with a u + b v + c = 0 in pixel coordinates; null without cameras.
function lineIn(j, i, px) {
  const s = sight(i, px);
  if (!s || !camOf(j) || i === j) return null;
  const e = toPhoto(j, s.o), w = toPhoto(j, s.d, true);
  const l = [e[1] * w[2] - e[2] * w[1], e[2] * w[0] - e[0] * w[2], e[0] * w[1] - e[1] * w[0]], n = Math.hypot(l[0], l[1]);
  return n > 1e-12 ? [l[0] / n, l[1] / n, l[2] / n] : null;
}
// Roughly where a spot is: on its line of sight, at the point nearest the place the cameras look at.
function spotGuess(sp) {
  const s = sight(frameIndex(sp), sp.px);
  return s && CENTRE ? along(s.o, s.d, Math.max(0, dot3(sub3(CENTRE, s.o), s.d))) : null;
}
// The angle at point X between the cameras of photos i and j, in degrees: what the reader checks.
function angleAt(X, i, j) {
  const a = camOf(i), b = camOf(j);
  if (!X || !a || !b) return null;
  const u = sub3(a.c, X), w = sub3(b.c, X);
  return Math.acos(Math.max(-1, Math.min(1, dot3(u, w) / Math.max(1e-12, Math.sqrt(dot3(u, u) * dot3(w, w)))))) * 180 / Math.PI;
}
// Where two lines of sight pass closest to each other: the point halfway between them, or null when they do not meet
// in front of both cameras.
function meet(a, b) {
  const w = sub3(a.o, b.o), p = dot3(a.d, b.d), q = dot3(a.d, w), s = dot3(b.d, w), den = 1 - p * p;
  if (den < 1e-9) return null;
  const ta = (p * s - q) / den, tb = (s - p * q) / den;
  if (ta <= 0 || tb <= 0) return null;
  const A = along(a.o, a.d, ta), B = along(b.o, b.d, tb);
  return along(A, sub3(B, A), 0.5);
}
// Why the reader's check of a spot cannot pass, from the cameras alone ('' when nothing says so): the second click
// is farther from the line on which the spot appears than the check allows, or the two photos are too close.
// The check's own measures are at least these, so a spot named here fails it; one not named may still fail it
// (a click off along the line, or a depth that does not hold), which only the reader can tell.
function checkTrouble(sp) {
  if (!sp || !sp.check) return '';
  const i = frameIndex(sp), j = frameIndex(sp.check);
  if (i < 0 || j < 0 || i === j) return '';
  const l = lineIn(j, i, sp.px);
  if (!l) return '';
  const off = Math.abs(l[0] * (sp.check.px[0] + 0.5) + l[1] * (sp.check.px[1] + 0.5) + l[2]);
  if (off > TOL_PX) return 'the second-angle click is ' + (off < 20 ? off.toFixed(1) : Math.round(off)) + ' px from the dashed line, where the spot has to be (at most ' +
    Math.round(TOL_PX) + ' px): it is not the same point';
  const deg = angleAt(meet(sight(i, sp.px), sight(j, sp.check.px)) || spotGuess(sp), i, j);
  if (deg !== null && deg < MIN_DEG) return 'the two photos are only about ' + Math.round(deg) + '\u00b0 apart (at least ' + MIN_DEG + '\u00b0)';
  return '';
}
// How far round a photo is from the spot's photo, as a word: too close for the reader's check, just far enough,
// good, wide (a flat face still passes; on a round part the two clicks land on different points of the curve and
// the reader's 3D test fails beyond about 60 degrees: the redo3 portafilter at 59 degrees was 2 cm apart), or so
// far round that the face of the part the spot is on may be out of sight (the second clicks that failed for being
// hidden were 100 to 115 degrees round).
const WIDE_DEG = 45, FAR_DEG = 75;
function angleKind(deg) {
  return deg === null ? '' : deg < MIN_DEG ? 'bad' : deg < MIN_DEG + 5 ? 'near' : deg > FAR_DEG ? 'far' : deg > WIDE_DEG ? 'wide' : 'good';
}
const DEPTH_NOTE = 'This page checks only that the second click is on the dashed line and far enough round; ' +
  'annotate_instance.py also checks the depth, which a spot on a part that runs along the dashed line can fail: run it on a copy before calling the spot done.';
// the same in the status bar, which has room for two lines
const DEPTH_SHORT = 'Only annotate_instance.py checks the depth: run it on a copy before calling the spot done.';
const COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#b23ae0', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
  '#469990', '#dcbeff', '#b5803a', '#ff5a5a', '#aaffc3', '#b0b000', '#7f8cff'];

// ---- frames and references -------------------------------------------------------------------------------
const byKey = {};
FRAMES.forEach((f, i) => { byKey[f.split + '/' + f.name] = i; });
// The page frame a clicks entry is on, or -1. Without a split: train first, then heldout, as readers of the file do.
function frameIndex(ref) {
  if (ref.split) { const i = byKey[ref.split + '/' + ref.frame]; return i === undefined ? -1 : i; }
  const t = byKey['train/' + ref.frame];
  if (t !== undefined) return t;
  const h = byKey['heldout/' + ref.frame];
  return h !== undefined && !FRAMES[h].ambiguous ? h : -1;
}
function refFor(i) { const f = FRAMES[i], r = {frame: f.name}; if (f.ambiguous) r.split = f.split; return r; }
function refKey(ref) { const i = frameIndex(ref); return i >= 0 ? '#' + i : (ref.split || '') + '/' + ref.frame; }
const okPx = (px) => Array.isArray(px) && px.length === 2 && Number.isInteger(px[0]) && Number.isInteger(px[1]) &&
  px[0] >= 0 && px[0] < W && px[1] >= 0 && px[1] < H;
const pxText = (px) => '(' + px[0] + ', ' + px[1] + ')';

// ---- state: the clicks, in the shape of the clicks file ------------------------------------------------------
const emptyState = () => ({spots: [], parts: [], hidden: [], notes: ''});
let S = emptyState();
let cur = 0, mode = 'spot', selStep = STEPS.length ? 0 : null, selPart = null;
const undoStack = [];
let dirty = false, changes = 0, savedAt = null, storageOk = true, storageError = '', pendingBackup = null;
let dialogOpen = false, holdSave = false, listHere = true, keepZoom = false;

// The problems are written for the person who loads the file: what was skipped or changed, in the page's words.
function readRef(e, what, problems) {
  if (!e || typeof e !== 'object' || typeof e.frame !== 'string' || !e.frame) { problems.push(what + ' names no photo, so it was skipped'); return null; }
  if (!okPx(e.px)) {
    const p = e.px, two = Array.isArray(p) && p.length === 2 && Number.isInteger(p[0]) && Number.isInteger(p[1]);
    problems.push(what + ' in photo ' + photoName(e.frame) + ' was skipped: ' + (two ? pxText(p) + ' is outside the ' + W + ' x ' + H + ' photo'
      : JSON.stringify(p) + ' is not a pixel of the photo'));
    return null;
  }
  const r = {frame: e.frame};
  if (e.split === 'train' || e.split === 'heldout') r.split = e.split;
  r.px = [e.px[0], e.px[1]];
  return r;
}
// A clicks file as page state. Throws when the whole file cannot be used; single bad entries are skipped and listed.
function readClicks(obj) {
  if (!obj || typeof obj !== 'object' || obj.format !== 'cw-clicks' || obj.version !== 1) {
    throw new Error('it is not a clicks file');
  }
  if (obj.task !== undefined && obj.task !== null && obj.task !== TASK.id) {
    throw new Error('its clicks are for another task ("' + obj.task + '"), and this page is for "' + TASK.id + '"');
  }
  const fs = obj.frame_size;
  if (fs !== undefined && fs !== null && !(Array.isArray(fs) && fs[0] === W && fs[1] === H)) {
    throw new Error('its clicks were made on ' + (Array.isArray(fs) && fs.length === 2 ? fs[0] + ' x ' + fs[1] : JSON.stringify(fs)) +
      ' photos, but this page\'s photos are ' + W + ' x ' + H + ', so they would land in the wrong places');
  }
  const st = emptyState(), problems = [];
  for (const e of (Array.isArray(obj.spots) ? obj.spots : [])) {
    if (!e || !Number.isInteger(e.step) || e.step < 0 || e.step >= STEPS.length) {
      const s = e && e.step;
      problems.push(Number.isInteger(s) ? 'a spot for step ' + (s + 1) + ', which this task does not have, was skipped' : 'a spot with no step was skipped');
      continue;
    }
    const what = 'the spot of step ' + (e.step + 1);
    if (st.spots.some((s) => s.step === e.step)) { problems.push('a second spot for step ' + (e.step + 1) + ' was skipped'); continue; }
    const ref = readRef(e, what, problems);
    if (!ref) continue;
    if (e.part !== STEPS[e.step].part) problems.push(what + ' named the part "' + e.part + '"; it is now on the ' + labelOf(STEPS[e.step].part) + ', as the task says');
    const sp = Object.assign({step: e.step, part: STEPS[e.step].part}, ref);
    sp.check = e.check === null || e.check === undefined ? null : readRef(e.check, 'the second-angle click of step ' + (e.step + 1), problems);
    if (typeof e.note === 'string' && e.note) sp.note = e.note;
    st.spots.push(sp);
  }
  st.spots.sort((a, b) => a.step - b.step);
  for (const p of (Array.isArray(obj.parts) ? obj.parts : [])) {
    if (!p || typeof p.name !== 'string' || !p.name) { problems.push('a part without a name was skipped, with its clicks'); continue; }
    let part = st.parts.find((q) => q.name === p.name);
    if (!part) {
      part = {name: p.name};
      if (typeof p.concept === 'string' && p.concept) part.concept = p.concept;
      part.clicks = [];
      st.parts.push(part);
    }
    for (const c of (Array.isArray(p.clicks) ? p.clicks : [])) {
      const what = 'a click on the ' + labelOf(p.name);
      const ref = readRef(c, what, problems);
      if (!ref) continue;
      if (c.label !== 0 && c.label !== 1) { problems.push(what + ' in photo ' + photoName(c.frame) + ' was skipped: it does not say whether it is on the part or not'); continue; }
      ref.label = c.label;
      part.clicks.push(ref);
    }
  }
  for (const h of (Array.isArray(obj.hidden) ? obj.hidden : [])) {
    if (!h || typeof h.frame !== 'string' || !h.frame || !Array.isArray(h.parts)) { problems.push('a hidden mark without a photo or parts was skipped'); continue; }
    const r = {frame: h.frame};
    if (h.split === 'train' || h.split === 'heldout') r.split = h.split;
    r.parts = h.parts.filter((x) => typeof x === 'string' && x);
    // One entry per frame, as the page itself writes it: the reader refuses a frame that is listed twice.
    const old = st.hidden.find((x) => x.frame === r.frame && (x.split || '') === (r.split || ''));
    if (old) {
      for (const x of r.parts) if (!old.parts.includes(x)) old.parts.push(x);
      problems.push('photo ' + photoName(h.frame) + ' was listed twice under hidden; its parts were put together');
    } else st.hidden.push(r);
  }
  if (typeof obj.notes === 'string') st.notes = obj.notes;
  let off = 0;
  for (const r of allRefs(st)) if (frameIndex(r) < 0) off += 1;
  return {state: st, problems, off};
}
function allRefs(st) {
  const out = [];
  for (const sp of st.spots) { out.push(sp); if (sp.check) out.push(sp.check); }
  for (const p of st.parts) out.push(...p.clicks);
  out.push(...st.hidden);
  return out;
}
// The clicks file of the current state: exactly what Download, Copy and the autosave write.
function exportClicks(st) {
  st = st || S;
  const out = {format: 'cw-clicks', version: 1, instance: CONFIG.instance, model: CONFIG.model, task: TASK.id, frame_size: [W, H]};
  const s = JSON.parse(JSON.stringify(st));
  out.spots = s.spots;
  out.parts = s.parts.filter((p) => p.clicks.length);
  out.hidden = s.hidden.filter((h) => h.parts.length);
  if (s.notes) out.notes = s.notes;
  return out;
}
const exportText = () => JSON.stringify(exportClicks(), null, 1) + '\n';
const canon = (st) => JSON.stringify(exportClicks(st));
function counts(st) {
  st = st || S;
  return {spots: st.spots.length, checks: st.spots.filter((s) => s.check).length,
    clicks: st.parts.reduce((n, p) => n + p.clicks.length, 0), hidden: st.hidden.filter((h) => h.parts.length).length};
}
const many = (n, one, more) => (n === 0 ? 'no ' + more : n + ' ' + (n === 1 ? one : more));
const countText = (c) => many(c.spots, 'spot', 'spots') + ', ' + many(c.checks, 'second-angle click', 'second-angle clicks') + ', ' +
  many(c.clicks, 'part click', 'part clicks') + ', ' + many(c.hidden, 'photo with hidden parts', 'photos with hidden parts');
const isEmpty = (st) => { const c = counts(st); return !c.spots && !c.clicks && !c.hidden && !(st || S).notes; };

function partDefs() {
  const out = [], seen = new Set();
  const add = (name, concept, label) => {
    if (!name || seen.has(name)) return;
    seen.add(name);
    out.push({name, concept: concept || '', label: label || name.replace(/_/g, ' ')});
  };
  for (const p of TASK.parts || []) add(p.name, p.concept, p.label);
  for (const s of STEPS) add(s.part);
  for (const p of S.parts) add(p.name, p.concept);
  return out;
}
const colorOf = (name) => { const i = partDefs().findIndex((p) => p.name === name); return COLORS[(i < 0 ? 0 : i) % COLORS.length]; };
// The name a person reads: the task's label of a part, else its name with spaces.
const labelOf = (name) => { const d = partDefs().find((p) => p.name === name); return d ? d.label : String(name).replace(/_/g, ' '); };
const spotOf = (step) => S.spots.find((s) => s.step === step);

function conflicts() {
  const out = [];
  for (const h of S.hidden) {
    const hk = refKey(h), photo = photoName(h.frame);
    for (const part of h.parts) {
      const lab = labelOf(part);
      for (const sp of S.spots) {
        if (sp.part !== part) continue;
        if (refKey(sp) === hk) out.push('Step ' + (sp.step + 1) + ': its spot is in photo ' + photo + ', where the ' + lab + ' is ticked as hidden. ' +
          'Untick it in list 3 on that photo if it can be seen there, or delete the spot under "Your clicks".');
        if (sp.check && refKey(sp.check) === hk) out.push('Step ' + (sp.step + 1) + ': its second-angle click is in photo ' + photo + ', where the ' + lab +
          ' is ticked as hidden. Untick it in list 3 on that photo if it can be seen there, or click the second angle in another photo.');
      }
      for (const p of S.parts) {
        if (p.name !== part) continue;
        const n = p.clicks.filter((c) => c.label === 1 && refKey(c) === hk).length;
        if (n) out.push(cap(many(n, 'click', 'clicks')) + ' on the ' + lab + ' in photo ' + photo + ', where it is ticked as hidden. ' +
          'Untick it in list 3 on that photo if it can be seen there, or delete ' + (n === 1 ? 'the click' : 'the clicks') + ' under "Your clicks".');
      }
    }
  }
  return out;
}

// What the reader of the clicks file (scripts/real/annotate_instance.py) refuses and this page can put right.
// It is a to-do list, not an error: most of it is simply work that is not done yet.
function refusals() {
  const out = [], inTask = new Set((TASK.parts || []).map((p) => p.name));
  const clicked = (name) => S.parts.some((q) => q.name === name && q.clicks.length > 0);
  for (const sp of S.spots) {
    if (sp.check && refKey(sp.check) === refKey(sp)) out.push('Step ' + (sp.step + 1) + ': the second-angle click is in the same photo as the spot. Click the same point in a different photo.');
  }
  for (const name of new Set(S.spots.map((s) => s.part))) {
    if (!clicked(name)) out.push('The ' + labelOf(name) + ' has a spot but no clicks on the part yet: press P, pick it in list 2 and click on it.');
  }
  for (const p of S.parts) {
    if (!p.clicks.length) continue;
    const lab = labelOf(p.name);
    if (!inTask.has(p.name) && !p.concept) out.push('The ' + lab + ' is not one of the task\'s parts, so it needs a kind (button, knob, ...): type its name and kind in the boxes under list 2 and press Add.');
    if (!p.clicks.some((c) => c.label === 1)) out.push('Every click on the ' + lab + ' says "not the part". Click on the part itself at least once.');
    const seen = {};
    for (const c of p.clicks) {
      const k = c.frame + '|' + (c.split || '') + '|' + c.px;
      if (k in seen && seen[k] !== c.label) {
        out.push('Pixel ' + pxText(c.px) + ' of photo ' + photoName(c.frame) + ' is marked both as the ' + lab + ' and as not the ' + lab +
          '. Go to photo ' + photoName(c.frame) + ' and delete one of the two under "Your clicks".');
        break;
      }
      seen[k] = c.label;
    }
  }
  for (const h of S.hidden) {
    const i = frameIndex(h);
    if (h.parts.length && i >= 0 && FRAMES[i].split !== 'heldout') {
      const labs = h.parts.map((n) => 'the ' + labelOf(n));
      out.push('Photo ' + photoName(h.frame) + ' is a scan photo, but ' + (labs.length > 1 ? labs.slice(0, -1).join(', ') + ' and ' + labs[labs.length - 1] + ' are' : labs[0] + ' is') +
        ' marked hidden in it. Hidden parts belong on test photos only: go to photo ' + photoName(h.frame) + ' and delete the mark under "Your clicks".');
    }
    for (const name of h.parts) if (!clicked(name)) out.push('The ' + labelOf(name) + ' is marked hidden in photo ' + photoName(h.frame) + ', but it has no clicks yet. Only a part you have clicked on can be marked hidden.');
  }
  return out;
}

// ---- changing the state: every change goes through commit, so it can be undone and is saved at once ----------
function commit(label, fn) {
  const before = JSON.stringify(S);
  fn();
  if (JSON.stringify(S) === before) return false;
  undoStack.push({label, state: before});
  if (undoStack.length > 500) undoStack.shift();
  touched();
  render();
  return true;
}
// changes counts the changes since the last download; -1 when that is not known (restored or pasted work).
function touched() { dirty = true; if (changes >= 0) changes += 1; autosave(); }
function undo() {
  const u = undoStack.pop();
  if (!u) { say('Nothing to undo.'); return; }
  S = JSON.parse(u.state);
  touched();
  render();
  say('Undone: ' + u.label + '.');
}
// What to do about a second-angle click that cannot pass the reader's check (see checkTrouble).
function troubleFix(sp, trouble) {
  if (trouble.startsWith('the two photos')) return 'Click the second angle in a photo further round: the number under each thumbnail turns green when it is far enough.';
  const si = frameIndex(sp), ci = frameIndex(sp.check), deg = angleAt(spotGuess(sp), si, ci);
  if (angleKind(deg) === 'far') return 'Photo ' + photoName(sp.check.frame) + ' is about ' + Math.round(deg) + '\u00b0 round, so the spot may be out of sight there: ' +
    'click the second angle in a photo with a green number, on the dashed line.';
  return ci === cur ? 'Click the same point again, on the dashed line.'
    : 'Click the second angle again in photo ' + photoName(sp.check.frame) + ', on the dashed line there.';
}
function setSpot(step, i, px) {
  const here = refFor(i), n = step + 1, photo = photoName(FRAMES[i].name);
  let msg = '', second = false;
  commit('the step ' + n + ' click at ' + pxText(px) + ' in photo ' + photo, () => {
    const sp = spotOf(step);
    if (!sp) {
      S.spots.push(Object.assign({step, part: STEPS[step].part}, here, {px, check: null}));
      S.spots.sort((a, b) => a.step - b.step);
      msg = 'Step ' + n + ': spot placed at ' + pxText(px) + '. Now click the same point in another photo, taken from a clearly different angle.';
    } else if (frameIndex(sp) === i) {
      sp.px = px;
      msg = 'Step ' + n + ': spot moved to ' + pxText(px) + '.';
    } else {
      const was = sp.check;
      second = true;
      sp.check = Object.assign({}, here, {px});
      msg = 'Step ' + n + ': second-angle click ' + (!was ? 'placed at ' + pxText(px) : frameIndex(was) === i ? 'moved to ' + pxText(px)
        : 'moved here, to ' + pxText(px) + ', from photo ' + photoName(was.frame)) + '. The spot itself is in photo ' + photoName(sp.frame) + '.';
    }
  });
  const sp = spotOf(step), trouble = checkTrouble(sp);
  if (trouble) say(msg + ' But ' + trouble + '. ' + troubleFix(sp, trouble), true);
  else say(msg + (second ? ' ' + DEPTH_SHORT : ''));
}
function deleteSpot(step) {
  let msg = '';
  commit('deleting the spot of step ' + (step + 1), () => {
    const k = S.spots.findIndex((s) => s.step === step);
    if (k < 0) return;
    const sp = S.spots[k];
    if (sp.check) {
      const c = sp.check, moved = {step: sp.step, part: sp.part, frame: c.frame};
      if (c.split) moved.split = c.split;
      moved.px = c.px; moved.check = null;
      if (sp.note) moved.note = sp.note;
      S.spots[k] = moved;
      msg = 'Step ' + (step + 1) + ': spot deleted. Its second-angle click in photo ' + photoName(c.frame) + ' is now the spot.';
    } else {
      S.spots.splice(k, 1);
      msg = 'Step ' + (step + 1) + ': spot deleted.';
    }
  });
  say(msg);
}
function deleteCheck(step) {
  commit('deleting the second-angle click of step ' + (step + 1), () => { const sp = spotOf(step); if (sp) sp.check = null; });
  say('Step ' + (step + 1) + ': second-angle click deleted.');
}
function setNote(step, text) {
  commit('the note of step ' + (step + 1), () => {
    const sp = spotOf(step);
    if (!sp) return;
    if (text.trim()) sp.note = text.trim(); else delete sp.note;
  });
}
function partEntry(name) {
  let p = S.parts.find((q) => q.name === name);
  if (!p) {
    const def = partDefs().find((d) => d.name === name);
    p = {name};
    if (def && def.concept) p.concept = def.concept;
    p.clicks = [];
    S.parts.push(p);
  }
  return p;
}
// One pixel of a frame holds one click per part: a second click there changes the label instead of adding a
// click, because the reader refuses a pixel that is both on and not on a part.
function addPartClick(name, i, px, label) {
  const here = refFor(i), lab = labelOf(name), what = label ? 'the part' : 'NOT the part';
  const p0 = S.parts.find((q) => q.name === name);
  const old0 = p0 && p0.clicks.find((c) => frameIndex(c) === i && c.px[0] === px[0] && c.px[1] === px[1]);
  const msg = !old0 ? cap(lab) + ': ' + pxText(px) + ' marked as ' + what + '.'
    : old0.label === label ? cap(lab) + ': ' + pxText(px) + ' is already marked as ' + what + '.'
    : cap(lab) + ': the click at ' + pxText(px) + ' is now marked as ' + what + '.';
  commit('marking ' + pxText(px) + ' in photo ' + photoName(FRAMES[i].name) + (label ? ' as the ' : ' as not the ') + lab, () => {
    const p = S.parts.find((q) => q.name === name);
    const old = p && p.clicks.find((c) => frameIndex(c) === i && c.px[0] === px[0] && c.px[1] === px[1]);
    if (!old) partEntry(name).clicks.push(Object.assign({}, here, {px, label}));
    else old.label = label;
  });
  say(msg);
}
function deletePartClick(name, j) {
  const p0 = S.parts.find((q) => q.name === name), c0 = p0 && p0.clicks[j], lab = labelOf(name);
  commit('deleting ' + (c0 && !c0.label ? 'a "not the ' + lab + '" click' : 'a ' + lab + ' click'), () => {
    const p = S.parts.find((q) => q.name === name); if (p) p.clicks.splice(j, 1);
  });
  say(cap(lab) + ': click deleted.');
}
function setHidden(ref, name, on) {
  const order = partDefs().map((p) => p.name);
  commit((on ? 'ticking the ' : 'unticking the ') + labelOf(name) + ' as hidden in photo ' + photoName(ref.frame), () => {
    const key = refKey(ref);
    let h = S.hidden.find((x) => refKey(x) === key);
    if (!h) { h = Object.assign({}, ref, {parts: []}); S.hidden.push(h); }
    h.parts = h.parts.filter((x) => x !== name);
    if (on) h.parts.push(name);
    h.parts.sort((a, b) => order.indexOf(a) - order.indexOf(b));
    if (!h.parts.length) S.hidden.splice(S.hidden.indexOf(h), 1);
  });
  say('The ' + labelOf(name) + (on ? ' is marked as hidden (taken out or covered) in photo ' : ' is no longer marked as hidden in photo ') + photoName(ref.frame) + '.');
}
function addPart() {
  // The kind is compared letter for letter with the kinds of the other parts, so it is kept in one plain form.
  const name = $('cw-newpart').value.trim().replace(/\s+/g, '_'), concept = $('cw-newconcept').value.trim().toLowerCase().replace(/\s+/g, ' ');
  if (!name) { say('Type the name of the part first.', true); return; }
  const inTask = (TASK.parts || []).some((p) => p.name === name), have = S.parts.find((p) => p.name === name);
  if (have && !inTask && !have.concept && concept) {   // an extra part that came without a concept, from a file
    commit('the kind of the ' + labelOf(name), () => { have.concept = concept; });
    $('cw-newpart').value = ''; $('cw-newconcept').value = '';
    say('The ' + labelOf(name) + ' is now of kind "' + concept + '".');
    return;
  }
  if (partDefs().some((p) => p.name === name)) { say('There is already a part called "' + labelOf(name) + '".', true); return; }
  if (!concept) {
    say('Also type its kind in the second box: the same word as the parts it could be mistaken for (knob, button, ...).', true);
    $('cw-newconcept').focus();
    return;
  }
  commit('adding the ' + labelOf(name), () => {
    const p = {name};
    if (concept) p.concept = concept;
    p.clicks = [];
    S.parts.push(p);
  });
  $('cw-newpart').value = ''; $('cw-newconcept').value = '';
  selPart = name; setMode('part');
  say('Added the ' + labelOf(name) + '. Click on it in at least ' + MIN_FRAMES + ' photos; it goes into the file once it has a click.');
}

// ---- not losing work --------------------------------------------------------------------------------------
function storageProbe() {
  try { localStorage.setItem(KEY + ':probe', '1'); localStorage.removeItem(KEY + ':probe'); return true; }
  catch (e) { storageError = String(e && e.message || e); return false; }
}
function autosave() {
  if (!storageOk || holdSave) { renderSave(); return; }
  try {
    if (pendingBackup !== null) { localStorage.setItem(BACKUP_KEY, pendingBackup); pendingBackup = null; }
    localStorage.setItem(KEY, JSON.stringify({format: 'cw-clicks-autosave', saved_at: new Date().toISOString(),
      exported: !dirty, clicks: exportClicks()}));
    savedAt = new Date();
  } catch (e) { storageOk = false; storageError = String(e && e.message || e); }
  renderSave();
}
function readSaved() {
  let raw = null;
  try { raw = localStorage.getItem(KEY); } catch (e) { return null; }
  if (!raw) return null;
  try {
    const obj = JSON.parse(raw);
    return {raw, obj, read: readClicks(obj.clicks), error: ''};
  } catch (e) { return {raw, obj: null, read: null, error: String(e && e.message || e)}; }
}
function renderSave() {
  const n = $('cw-save');
  checkSoon();   // the save line can wrap and change the height of the header
  n.className = '';
  if (!storageOk) {
    n.className = 'bad';
    n.textContent = 'This browser cannot keep your work by itself (' + storageError + '). Press "Download my clicks" often.';
    return;
  }
  const today = savedAt && savedAt.toDateString() === new Date().toDateString();
  n.replaceChildren((!savedAt ? 'Your work is saved in this browser as you go.' : today ? 'Saved in this browser at ' + savedAt.toLocaleTimeString() + '.'
    : 'Saved in this browser on ' + savedAt.toLocaleString() + '.') + ' ');
  if (dirty) n.append(el('b', {text: changes > 0 ? changes + (changes === 1 ? ' change' : ' changes') + ' not downloaded yet.' : 'Changes not downloaded yet.'}));
  else if (!isEmpty()) n.append('Nothing new to download.');
}
// Text is committed when its field loses the focus. This commits what is typed in the field that still has it,
// so that leaving the page or exporting right after typing does not drop it.
function flushText() {
  const a = document.activeElement;
  if (!a || dialogOpen) return;
  if (a === $('cw-notes')) { if (a.value.trim() !== S.notes) commit('the notes about this machine', () => { S.notes = a.value.trim(); }); }
  else if (a.dataset && a.dataset.note !== undefined) setNote(Number(a.dataset.note), a.value);
}
function download() {
  flushText();
  const blob = new Blob([exportText()], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const name = 'clicks_' + (String(CONFIG.instance).replace(/[^A-Za-z0-9._-]+/g, '_') || 'instance') + '.json';
  const a = el('a', {href: url, download: name});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  dirty = false; changes = 0; autosave();
  const left = refusals().length;
  say('Downloaded ' + name + ' (' + countText(counts()) + '). Keep this file: the copy in this browser is only a backup.' +
    (left ? ' ' + cap(many(left, 'item', 'items')) + ' still to do, under "Still to do".' : ''));
}
// The text box shows the clicks on the page, or (from "Show the backup") the backup; jsonSource names what it shows.
let jsonSource = 'the pasted text';
const JSON_HELP = 'Copy the text from here, or paste the text of a clicks file and press "Load this text".';
function openJson(text) {
  $('cw-json-text').value = text === undefined ? exportText() : text;
  $('cw-json-title').textContent = 'Your clicks as text (JSON)';
  $('cw-json-help').textContent = JSON_HELP; $('cw-json-help').className = '';
  jsonSource = 'the pasted text';
  $('cw-json').hidden = false; dialogOpen = true;
  $('cw-json-text').focus(); $('cw-json-text').select();
}
function closeJson() { $('cw-json').hidden = true; dialogOpen = !$('cw-dialog').hidden; }
function copyJson() {
  flushText();
  const text = exportText();
  const fallback = () => {
    openJson(text);
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    say(ok ? 'Copied your clicks to the clipboard.' : 'The page could not reach the clipboard. The text is selected: press Ctrl+C to copy it.', !ok);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => say('Copied your clicks to the clipboard (' + countText(counts()) + ').'), fallback);
  } else fallback();
}
function ask(title, lines, buttons) {
  return new Promise((resolve) => {
    $('cw-dialog-title').textContent = title;
    $('cw-dialog-body').replaceChildren(...lines.map((t) => el('p', {text: t})));
    const done = (b) => { if (b.keep) { b.keep(); return; } $('cw-dialog').hidden = true; dialogOpen = !$('cw-json').hidden; resolve(b.value); };
    $('cw-dialog-buttons').replaceChildren(...buttons.map((b) => el('button', {text: b.label, class: b.primary ? 'primary' : '',
      dataset: {value: String(b.value)}, onclick: () => done(b)})));
    $('cw-dialog').hidden = false; dialogOpen = true;
    $('cw-dialog').cancel = () => { const c = buttons.find((b) => b.cancel); if (c) done(c); };
    const first = $('cw-dialog-buttons').querySelector('button.primary') || $('cw-dialog-buttons').querySelector('button');
    if (first) first.focus();
  });
}
function notice(lines, isError, title) {
  const n = $('cw-notice');
  if (!lines || !lines.length) { n.hidden = true; checkSoon(); return; }
  n.className = isError ? 'error' : '';
  n.replaceChildren(el('button', {text: 'Close', onclick: () => { n.hidden = true; checkSoon(); }}), title ? el('b', {text: title}) : null,
    el('ul', null, lines.map((t) => el('li', {text: t}))));
  n.hidden = false;
  checkSoon();
}
// Entries on photos that this page does not show, as one line for the person who loads them.
function offText(n, whose) {
  return n === 1 ? '1 entry' + whose + ' is on a photo that this page does not show. It is kept and saved unchanged; if that photo is not one of this machine\'s, the file cannot be used.'
    : n + ' entries' + whose + ' are on photos that this page does not show. They are kept and saved unchanged; if those photos are not this machine\'s, the file cannot be used.';
}
// fromFile: the text is a file on disk, so clicks loaded from it unchanged are not work that could be lost.
async function loadText(text, source, fromFile) {
  let obj, res;
  try { obj = JSON.parse(text); } catch (e) {
    notice(['Could not load ' + source + ': it is not a clicks file' + (fromFile ? '' : ', or only part of one was pasted') + '.'], true, 'Not loaded.');
    return false;
  }
  try { res = readClicks(obj); } catch (e) { notice(['Could not load ' + source + ': ' + e.message + '.'], true, 'Not loaded.'); return false; }
  if (!res.problems.length && canon(res.state) === canon(S)) {
    if (fromFile && dirty) { dirty = false; changes = 0; autosave(); }
    say('The clicks in ' + source + ' are the same as the clicks on the page: nothing to load.');
    return true;
  }
  if (obj.instance !== undefined && obj.instance !== CONFIG.instance) {
    const go = await ask('These clicks are for another machine', ['They are for "' + obj.instance + '", but this page is for "' + CONFIG.instance + '".',
      'Only load them if both names mean the same machine, filmed in the same video.'],
      [{label: 'Cancel', value: false, primary: true, cancel: true}, {label: 'Load it anyway', value: true}]);
    if (!go) return false;
  }
  if (!isEmpty() && canon(res.state) !== canon(S)) {
    const go = await ask('Replace the clicks on the page?', ['On the page now: ' + countText(counts()) + '.', 'In ' + source + ': ' + countText(counts(res.state)) + '.',
      'You can undo this afterwards (Z).'],
      [{label: 'Replace', value: true, primary: true}, {label: 'Cancel', value: false, cancel: true}]);
    if (!go) return false;
  }
  if (commit('loading ' + source, () => { S = res.state; })) {
    if (fromFile && !res.problems.length) { dirty = false; changes = 0; } else { dirty = true; changes = -1; }
    autosave();
  }
  const lines = res.problems.map((p) => cap(p) + '.');
  if (res.off) lines.push(offText(res.off, ''));
  notice(lines, res.problems.length > 0, 'Loaded ' + source + '.');
  $('cw-notes').value = S.notes;
  render();
  say('Loaded ' + source + ': ' + countText(counts()) + '.');
  return true;
}

// ---- the view: one transform maps frame pixels to the canvas; clicks invert exactly that transform -------------
const imageCv = $('cw-image'), overlay = $('cw-overlay'), viewEl = $('cw-view');
const ictx = imageCv.getContext('2d'), octx = overlay.getContext('2d');
const view = {s: 1, ox: 0, oy: 0, fitted: true};   // canvas CSS px = ox + s * frame px
let cw = 1, ch = 1, kx = 1, ky = 1, smooth = true; // kx, ky: backing-store pixels per CSS pixel
let hover = null, press = null, checkId = 0;
const images = [];

function getImage(i) {
  if (images[i]) return images[i];
  const rec = {el: new Image(), ok: false, error: ''};
  images[i] = rec;
  rec.el.onload = () => {
    if (rec.el.naturalWidth === FRAMES[i].width && rec.el.naturalHeight === FRAMES[i].height) rec.ok = true;
    else rec.error = 'did not load at its proper size (' + rec.el.naturalWidth + ' x ' + rec.el.naturalHeight + ' instead of ' + FRAMES[i].width + ' x ' + FRAMES[i].height + ')';
    if (i === cur) { draw(); if (rec.error) say('Photo ' + photoName(FRAMES[i].name) + ' ' + rec.error + ', so clicks on it are blocked.', true); }
  };
  rec.el.onerror = () => { rec.error = 'could not be decoded'; if (i === cur) say('Photo ' + photoName(FRAMES[i].name) + ' could not be shown (the browser cannot decode it).', true); };
  rec.el.src = IMAGES[i].image;
  return rec;
}
// The backing stores follow the box of the canvas, which is what is drawn on and clicked on. True when the box
// or the backing stores were not what the frame was last laid out for.
function sizeCanvases() {
  const r = overlay.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (r.width < 1 || r.height < 1) return false;
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  let changed = false;
  for (const c of [imageCv, overlay]) if (c.width !== w || c.height !== h) { c.width = w; c.height = h; changed = true; }
  if (cw !== r.width || ch !== r.height) changed = true;
  cw = r.width; ch = r.height; kx = w / cw; ky = h / ch;
  return changed;
}
const fitScale = () => Math.max(0.01, Math.min((cw - 16) / W, (ch - 16) / H));
function snap() {   // keep the frame's corner on a whole backing-store pixel, so that pixel blocks are drawn where they are computed
  view.ox = Math.round(view.ox * kx) / kx; view.oy = Math.round(view.oy * ky) / ky;
}
function fit() {
  view.s = fitScale(); view.ox = (cw - W * view.s) / 2; view.oy = (ch - H * view.s) / 2; view.fitted = true; snap();
}
function clampView() {
  const m = 40;
  view.ox = Math.min(cw - m, Math.max(m - W * view.s, view.ox));
  view.oy = Math.min(ch - m, Math.max(m - H * view.s, view.oy));
  snap();
}
function zoomAt(x, y, factor) {
  const s = Math.min(48, Math.max(fitScale() / 2, view.s * factor));
  view.ox = x - (x - view.ox) * s / view.s; view.oy = y - (y - view.oy) * s / view.s; view.s = s; view.fitted = false;
  clampView(); draw();
}
function zoomCenter(factor) { if (hover) zoomAt(hover.x, hover.y, factor); else zoomAt(cw / 2, ch / 2, factor); }
// Canvas position of a pointer event, in the units the frame was last drawn in, and the frame pixel under it:
// u = floor(x), v = floor(y), or null outside the frame. The picture on the screen is the backing store stretched
// over the canvas box. When the box is not the size the frame was drawn for (the layout changed since and nothing
// was drawn yet), the position is scaled back, so that the pixel is the one that is shown under the pointer.
function canvasPos(e) {
  const r = overlay.getBoundingClientRect();
  const fx = r.width >= 1 && r.width !== cw ? cw / r.width : 1, fy = r.height >= 1 && r.height !== ch ? ch / r.height : 1;
  return {x: (e.clientX - r.left) * fx, y: (e.clientY - r.top) * fy};
}
function toPixel(p) {
  const u = Math.floor((p.x - view.ox) / view.s), v = Math.floor((p.y - view.oy) / view.s);
  return u >= 0 && u < W && v >= 0 && v < H ? [u, v] : null;
}
// Lay the frame out again when the canvas box is not the size it was last laid out for. True when it was not.
function layoutView() {
  if (!sizeCanvases()) return false;
  if (view.fitted) fit(); else clampView();
  return true;
}
function heal() { if (layoutView()) draw(); }
// Whatever changes the layout after a draw (a message, a notice, the save line, the zoom label that re-wraps the
// toolbar) can resize the canvas box without the ResizeObserver saying so: when the size goes there and back
// between two renderings the observer sees no change, but a draw in between has sized the backing stores for the
// size in between, and the picture stays squeezed. So every draw and every such change is followed by one look
// at the box before the next paint, and pointer events look as well.
function checkSoon() {
  if (checkId) return;
  checkId = requestAnimationFrame(() => { checkId = 0; heal(); });
}
function draw() {
  layoutView();
  for (let k = 0; k < 3; k++) {   // writing the zoom label can change the box: lay out again until it holds still
    const text = Math.round(view.s * 100) + '%';
    if ($('cw-zoom').textContent !== text) $('cw-zoom').textContent = text;
    if (!layoutView()) break;
  }
  drawImage(); drawOverlay();
  checkSoon();
}
function drawImage() {
  const c = ictx;
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.fillStyle = '#20242b'; c.fillRect(0, 0, imageCv.width, imageCv.height);
  const rec = getImage(cur);
  if (!rec.ok) return;
  smooth = view.s * kx < 3;
  c.imageSmoothingEnabled = smooth; c.imageSmoothingQuality = 'high';
  c.setTransform(view.s * kx, 0, 0, view.s * ky, view.ox * kx, view.oy * ky);
  c.drawImage(rec.el, 0, 0);
}
const centre = (px) => ({x: view.ox + (px[0] + 0.5) * view.s, y: view.oy + (px[1] + 0.5) * view.s});
function pixelBox(c, px, color) {
  if (view.s < 5) return;
  c.strokeStyle = color; c.lineWidth = 1;
  c.strokeRect(view.ox + px[0] * view.s, view.oy + px[1] * view.s, view.s, view.s);
}
function tag(c, x, y, text, color) {
  c.font = 'bold 12px system-ui, sans-serif';
  const w = c.measureText(text).width + 8;
  x = Math.max(2, Math.min(cw - w - 2, x)); y = Math.max(10, Math.min(ch - 10, y));
  c.fillStyle = '#000c'; c.fillRect(x, y - 8, w, 16);
  c.fillStyle = color; c.textBaseline = 'middle'; c.fillText(text, x + 4, y + 1);
}
function drawSpot(c, px, text, second, strong) {
  const p = centre(px), r = strong ? 11 : 9;
  c.globalAlpha = strong ? 1 : 0.75;
  c.setLineDash(second ? [5, 3] : []);
  c.lineWidth = 4; c.strokeStyle = '#000'; c.beginPath(); c.arc(p.x, p.y, r, 0, 6.2832); c.stroke();
  c.lineWidth = 2; c.strokeStyle = second ? '#7df9ff' : '#ffe14d'; c.beginPath(); c.arc(p.x, p.y, r, 0, 6.2832); c.stroke();
  c.setLineDash([]);
  c.fillStyle = '#000'; c.fillRect(p.x - 1.5, p.y - 1.5, 3, 3);
  c.fillStyle = second ? '#7df9ff' : '#ffe14d'; c.fillRect(p.x - 0.75, p.y - 0.75, 1.5, 1.5);
  pixelBox(c, px, second ? '#7df9ff' : '#ffe14d');
  tag(c, p.x + r + 3, p.y - r, text, second ? '#7df9ff' : '#ffe14d');
  c.globalAlpha = 1;
}
function drawPartClick(c, px, color, label, strong) {
  const p = centre(px), r = strong ? 6 : 4.5;
  c.globalAlpha = strong ? 1 : 0.8;
  c.beginPath(); c.arc(p.x, p.y, r, 0, 6.2832);
  if (label) {
    c.fillStyle = color; c.fill(); c.lineWidth = 3; c.strokeStyle = '#000'; c.stroke(); c.lineWidth = 1.5; c.strokeStyle = '#fff'; c.stroke();
  } else {
    c.lineWidth = 5; c.strokeStyle = '#000'; c.stroke(); c.lineWidth = 2.5; c.strokeStyle = color; c.stroke();
    c.beginPath(); c.moveTo(p.x - r * 0.7, p.y + r * 0.7); c.lineTo(p.x + r * 0.7, p.y - r * 0.7); c.lineWidth = 1.5; c.stroke();
  }
  pixelBox(c, px, color);
  c.globalAlpha = 1;
}
// In Spots mode, the line of this photo on which the selected step's spot appears, whatever its depth: the
// second-angle click belongs on it. It is drawn for depths from a fifth to five times the distance from the spot's
// camera to the place the cameras look at, which holds the machine with room to spare.
function drawSpotLine(c, y) {
  if (mode !== 'spot' || selStep === null) return;
  const sp = spotOf(selStep), si = sp ? frameIndex(sp) : -1;
  if (si < 0 || si === cur || !camOf(cur)) return;
  const s = sight(si, sp.px);
  if (!s) return;
  const d0 = CENTRE ? Math.max(1e-6, Math.sqrt(dot3(sub3(CENTRE, s.o), sub3(CENTRE, s.o)))) : 1, lo = CENTRE ? 0.2 : 0.02, hi = CENTRE ? 5 : 50;
  const pts = [], far = 20 * Math.max(W, H);
  for (let k = 0; k <= 96; k++) {
    const p = toPhoto(cur, along(s.o, s.d, d0 * lo * Math.pow(hi / lo, k / 96)));
    if (p[2] <= 1e-9) continue;
    const u = p[0] / p[2], v = p[1] / p[2];
    if (Math.abs(u) < far && Math.abs(v) < far) pts.push([view.ox + u * view.s, view.oy + v * view.s]);
  }
  if (pts.length < 2) return;
  c.save();
  c.beginPath(); c.rect(view.ox, view.oy, W * view.s, H * view.s); c.clip();   // on the photo only
  c.setLineDash([7, 5]);
  for (const [color, width] of [['#000a', 4], ['#7df9ff', 2]]) {
    c.strokeStyle = color; c.lineWidth = width; c.beginPath();
    pts.forEach((p, k) => (k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
    c.stroke();
  }
  c.restore();
  tag(c, 10, y, 'step ' + (selStep + 1) + ': the spot is on the dashed line', '#7df9ff');
}
function drawOverlay() {
  const c = octx;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, overlay.width, overlay.height); c.setTransform(kx, 0, 0, ky, 0, 0);
  c.strokeStyle = '#ffffff55'; c.lineWidth = 1; c.strokeRect(view.ox - 0.5, view.oy - 0.5, W * view.s + 1, H * view.s + 1);
  const rec = images[cur];
  if (rec && rec.error) { tag(c, 12, 20, 'This photo ' + rec.error + '. Clicks on it are blocked.', '#ff8a80'); return; }
  drawSpotLine(c, hiddenHere().length ? 36 : 16);
  for (const p of S.parts) {
    const color = colorOf(p.name), strong = mode === 'part' && selPart === p.name;
    for (const k of p.clicks) if (frameIndex(k) === cur) drawPartClick(c, k.px, color, k.label, strong);
  }
  for (const sp of S.spots) {
    const strong = mode === 'spot' && selStep === sp.step;
    if (frameIndex(sp) === cur) drawSpot(c, sp.px, String(sp.step + 1), false, strong);
    if (sp.check && frameIndex(sp.check) === cur) drawSpot(c, sp.check.px, (sp.step + 1) + 'b', true, strong);
  }
  const hid = hiddenHere();
  if (hid.length) tag(c, 10, 16, 'hidden here: ' + hid.map(labelOf).join(', '), '#ffb3ae');
  if (hover) {
    const px = toPixel(hover);
    c.lineWidth = 1;
    for (const [color, off] of [['#000a', 0.5], ['#fffc', -0.5]]) {
      c.strokeStyle = color; c.beginPath();
      c.moveTo(0, hover.y + off); c.lineTo(hover.x - 7, hover.y + off); c.moveTo(hover.x + 7, hover.y + off); c.lineTo(cw, hover.y + off);
      c.moveTo(hover.x + off, 0); c.lineTo(hover.x + off, hover.y - 7); c.moveTo(hover.x + off, hover.y + 7); c.lineTo(hover.x + off, ch);
      c.stroke();
    }
    if (px) pixelBox(c, px, '#ffffff');
    $('cw-cursor').textContent = px ? 'pixel ' + px[0] + ', ' + px[1] : 'outside the photo';
  } else $('cw-cursor').textContent = '';
}

// ---- clicks on the frame ------------------------------------------------------------------------------------
function hiddenHere() {
  const h = S.hidden.find((x) => frameIndex(x) === cur);
  return h ? h.parts : [];
}
function canvasClick(px, negative, rightButton) {
  if (!px) { say('That is outside the photo.', true); return; }
  const rec = getImage(cur);
  if (!rec.ok) { say(rec.error ? 'This photo ' + rec.error + ', so clicks on it are blocked.' : 'This photo is still loading. Click again in a moment.', true); return; }
  if (mode === 'spot') {
    if (rightButton) { say('Right-click is only for Parts mode, where it marks "not the part".', true); return; }
    if (selStep === null) { say('Pick a step in list 1 first.', true); return; }
    setSpot(selStep, cur, px);
  } else if (mode === 'part') {
    if (selPart === null) { say('Pick a part in list 2 first.', true); return; }
    addPartClick(selPart, cur, px, negative ? 0 : 1);
  } else say('In Hidden mode you tick boxes in list 3 on the left; clicks on the photo do nothing.', true);
}
overlay.addEventListener('pointerdown', (e) => {
  if (dialogOpen) return;
  // The pixel is fixed first, from what is on the screen at this moment; only then may anything be laid out again
  // (a field that loses the focus commits its text and redraws).
  const px = toPixel(canvasPos(e));
  if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  if (e.button > 2) return;
  e.preventDefault();
  try { overlay.setPointerCapture(e.pointerId); } catch (err) { /* a synthetic pointer cannot be captured */ }
  heal();
  const p = canvasPos(e);
  press = {id: e.pointerId, button: e.button, shift: e.shiftKey, x: p.x, y: p.y, ox: view.ox, oy: view.oy, moved: e.button === 1, px};
});
overlay.addEventListener('pointermove', (e) => {
  heal();
  hover = canvasPos(e);
  if (press && press.id === e.pointerId && press.button !== 2) {
    const dx = hover.x - press.x, dy = hover.y - press.y;
    if (!press.moved && Math.hypot(dx, dy) > 4) press.moved = true;
    if (press.moved) { view.ox = press.ox + dx; view.oy = press.oy + dy; view.fitted = false; clampView(); drawImage(); }
  }
  drawOverlay();
});
overlay.addEventListener('pointerup', (e) => {
  if (!press || press.id !== e.pointerId) return;
  const p = press;
  press = null;
  // The click is where the button went down, which is where the crosshair stood when the person decided.
  if (!p.moved && !dialogOpen) canvasClick(p.px, p.shift || p.button === 2, p.button === 2);
});
overlay.addEventListener('pointercancel', () => { press = null; });
overlay.addEventListener('pointerleave', () => { hover = null; drawOverlay(); });
overlay.addEventListener('mousedown', (e) => e.preventDefault());
overlay.addEventListener('contextmenu', (e) => e.preventDefault());
overlay.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (dialogOpen) return;
  heal();
  const p = canvasPos(e);
  let d = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 300 : 1);
  d = Math.max(-300, Math.min(300, d));
  zoomAt(p.x, p.y, Math.exp(-d / 400));
}, {passive: false});

// ---- the panel ------------------------------------------------------------------------------------------------
let msgTimer = 0;
function say(text, bad) {
  const n = $('cw-msg');
  n.textContent = text; n.title = text; n.className = bad ? 'bad' : '';
  clearTimeout(msgTimer);
  checkSoon();
}
// An error line stays until the person does something else: then it no longer applies.
function clearError() { if ($('cw-msg').className === 'bad') say(''); }
// Clicks on a part in a frame where it is marked hidden: shown over the frame until they are resolved or closed.
// One item is shown in full; more are counted, and listed under "Please check" in the panel.
let warnClosed = '';
function renderWarning(bad) {
  const n = $('cw-warning'), key = bad.join('|');
  if (!bad.length) warnClosed = '';
  n.hidden = !bad.length || key === warnClosed;
  if (n.hidden) return;
  const close = el('button', {text: 'Close', onclick: () => { warnClosed = key; n.hidden = true; checkSoon(); }});
  if (bad.length === 1) { n.replaceChildren(close, 'Please check: ' + bad[0]); return; }
  n.replaceChildren(close, el('button', {text: 'Show me', onclick: () => $('cw-conflict-box').scrollIntoView({block: 'nearest'})}),
    'Please check: ' + bad.length + ' clicks or spots are on parts that are ticked as hidden in their photo. They are listed under "Please check" on the left.');
}
function setMode(m) {
  clearError();
  if (m === 'hidden' && !HAS_HELDOUT) { say('This page has no test photos, so there is nothing to mark as hidden.', true); return; }
  mode = m;
  if (m === 'part' && selPart === null) { const d = partDefs(); selPart = d.length ? d[0].name : null; }
  if (m === 'spot' && selStep === null && STEPS.length) selStep = 0;
  render();
  if (m === 'hidden') $('cw-hidden-box').scrollIntoView({block: 'nearest'});
}
function selectStep(k) { if (k < 0 || k >= STEPS.length) return; clearError(); selStep = k; mode = 'spot'; render(); }
function selectPart(name) { clearError(); selPart = name; mode = 'part'; render(); }
function go(i) {
  i = Math.max(0, Math.min(FRAMES.length - 1, i));
  if (i === cur) return;
  clearError();
  cur = i;
  if (!keepZoom) view.fitted = true;
  if (view.fitted) fit();
  render();
  const t = $('cw-thumbs').children[cur];
  if (t) t.scrollIntoView({block: 'nearest', inline: 'nearest'});
  getImage(Math.min(FRAMES.length - 1, cur + 1)); getImage(Math.max(0, cur - 1));
}
function refChip(label, ref) {
  if (!ref) return el('span', {class: 'miss', text: label + ': not yet'});
  const i = frameIndex(ref);
  const text = label + ': photo ' + photoName(ref.frame) + ' ' + pxText(ref.px);
  if (i < 0) return el('span', {class: 'ok', text: text + ' (that photo is not on this page)'});
  return el('button', {text, title: 'Go to this photo', onclick: () => go(i)});
}
function renderSteps() {
  $('cw-steps').replaceChildren(...STEPS.map((st, k) => {
    const sp = spotOf(k), sel = mode === 'spot' && selStep === k, trouble = checkTrouble(sp);
    return el('li', {class: 'item ' + (!sp ? 'todo' : sp.check && !trouble ? 'done' : 'half') + (sel ? ' sel' : ''), dataset: {step: String(k)},
      onclick: () => selectStep(k)},
      el('div', {class: 'line'}, el('span', {class: 'num', text: String(k + 1)}), el('span', {class: 'txt', text: st.text}), el('span', {class: 'tag', text: labelOf(st.part)})),
      el('div', {class: 'sub'}, refChip('spot', sp), refChip('second angle', sp && sp.check),
        trouble ? el('span', {class: 'warn', text: 'Will not pass the check: ' + trouble + '.'}) : null),
      sel && sp ? el('input', {class: 'note', type: 'text', placeholder: 'note about this spot (optional)', value: sp.note || '',
        dataset: {note: String(k)}, onclick: (e) => e.stopPropagation(), onchange: (e) => setNote(k, e.target.value)}) : null);
  }));
}
function renderParts() {
  const defs = partDefs();
  $('cw-parts').replaceChildren(...defs.map((d, k) => {
    const e = S.parts.find((q) => q.name === d.name), cl = e ? e.clicks : [];
    const pos = cl.filter((c) => c.label === 1), nf = new Set(pos.map(refKey)).size;
    const state = !pos.length ? 'todo' : nf >= MIN_FRAMES ? 'done' : 'half';
    return el('li', {class: 'item ' + state + (mode === 'part' && selPart === d.name ? ' sel' : ''), dataset: {part: d.name}, onclick: () => selectPart(d.name)},
      el('div', {class: 'line'}, el('span', {class: 'num', text: k < 9 ? String(k + 1) : k === 9 ? '0' : ''}),
        el('span', {class: 'swatch', style: 'background:' + colorOf(d.name)}), el('span', {class: 'txt', text: d.label}),
        d.concept ? el('span', {class: 'tag', text: 'kind: ' + d.concept}) : null),
      el('div', {class: 'sub'}, el('span', {class: nf >= MIN_FRAMES ? 'ok' : pos.length ? 'miss' : '',
        text: pos.length + ' on the part (in ' + nf + (nf === 1 ? ' photo' : ' photos') + (nf < MIN_FRAMES ? ', needs ' + MIN_FRAMES : ', enough') + '), ' +
          (cl.length - pos.length) + ' not the part'})));
  }));
  $('cw-parthint').textContent = 'Click on each part in at least ' + MIN_FRAMES + ' photos taken from different sides. A plain click says "this is the part". ' +
    'Shift+click or right-click says "not the part": use it just outside the part (on a neighbouring part, or the body behind it) to show where it ends. ' +
    'An added part needs a kind: the same word as the parts it could be mistaken for, so that both are compared.';
}
function renderHidden() {
  const f = FRAMES[cur], box = $('cw-hidden');
  $('cw-hidden-box').className = mode === 'hidden' ? 'focus' : '';
  if (f.split !== 'heldout') {
    box.replaceChildren(el('p', {class: 'hint', text: HAS_HELDOUT ? 'Nothing to tick here: this is a scan photo. Parts that are taken out or covered are marked on test photos (purple tag) only.'
      : 'This page has no test photos.'}));
    return;
  }
  const hid = hiddenHere();
  box.replaceChildren(el('p', {class: 'hint', text: 'Tick each part that has been taken out, or that something such as a hand or a cloth covers, in this photo. ' +
    'Leave a part unticked if it only faces away from the camera or is behind another part of the machine.'}), ...partDefs().map((d) => el('label', null,
    el('input', {type: 'checkbox', checked: hid.includes(d.name), dataset: {hide: d.name},
      onchange: (e) => setHidden(refFor(cur), d.name, e.target.checked)}), ' ' + d.label + ': taken out or covered')));
}
function renderList() {
  const rows = [];
  for (const sp of S.spots) {
    rows.push({text: 'Step ' + (sp.step + 1) + ': spot', ref: sp, px: sp.px, kind: 'spot', pick: () => selectStep(sp.step), del: () => deleteSpot(sp.step)});
    if (sp.check) rows.push({text: 'Step ' + (sp.step + 1) + ': second angle', ref: sp.check, px: sp.check.px, kind: 'check', pick: () => selectStep(sp.step), del: () => deleteCheck(sp.step)});
  }
  for (const p of S.parts) {
    p.clicks.forEach((c, j) => rows.push({text: labelOf(p.name) + (c.label ? ': the part' : ': NOT the part'), ref: c, px: c.px, kind: 'part', color: colorOf(p.name),
      pick: () => selectPart(p.name), del: () => deletePartClick(p.name, j)}));
  }
  for (const h of S.hidden) for (const part of h.parts) rows.push({text: labelOf(part) + ': hidden', ref: h, kind: 'hidden', pick: () => setMode('hidden'), del: () => setHidden(h, part, false)});
  const shown = rows.filter((r) => !listHere || frameIndex(r.ref) === cur);
  $('cw-list').replaceChildren(...shown.map((r) => el('li', {dataset: {kind: r.kind}, onclick: () => { const i = frameIndex(r.ref); r.pick(); if (i >= 0) go(i); }},
    r.color ? el('span', {class: 'swatch', style: 'background:' + r.color}) : null,
    el('span', {class: 'what', text: r.text}),
    el('span', {class: 'where', text: (listHere ? '' : photoName(r.ref.frame) + ' ') + (r.px ? pxText(r.px) : '')}),
    el('button', {class: 'del', text: '\u00d7', title: 'Delete', 'aria-label': 'Delete ' + r.text, onclick: (e) => { e.stopPropagation(); r.del(); }}))));
  if (!shown.length) $('cw-list').append(el('li', {class: 'hint', text: listHere ? 'No clicks in this photo yet.' : 'No clicks yet.'}));
}
function renderThumbs() {
  const n = FRAMES.map(() => 0), hid = FRAMES.map(() => 0);
  for (const sp of S.spots) { const i = frameIndex(sp); if (i >= 0) n[i] += 1; if (sp.check) { const j = frameIndex(sp.check); if (j >= 0) n[j] += 1; } }
  for (const p of S.parts) for (const c of p.clicks) { const i = frameIndex(c); if (i >= 0) n[i] += 1; }
  for (const h of S.hidden) { const i = frameIndex(h); if (i >= 0) hid[i] += h.parts.length; }
  // In Spots mode, with a step whose spot is on this page: how far round each photo is from the spot's photo.
  const sp = mode === 'spot' && selStep !== null ? spotOf(selStep) : null, si = sp ? frameIndex(sp) : -1, X = si >= 0 ? spotGuess(sp) : null;
  Array.from($('cw-thumbs').children).forEach((t, i) => {
    t.classList.toggle('sel', i === cur);
    const c = t.querySelector('.n');
    c.textContent = n[i] + ' click' + (n[i] === 1 ? '' : 's') + (hid[i] ? ', ' + hid[i] + ' hidden' : '');
    c.title = n[i] + ' click' + (n[i] === 1 ? '' : 's') + ' in this photo' + (hid[i] ? ', and ' + hid[i] + (hid[i] === 1 ? ' part' : ' parts') + ' marked as hidden' : '');
    c.classList.toggle('has', n[i] > 0 || hid[i] > 0);
    const a = t.querySelector('.ang'), deg = X && i !== si ? angleAt(X, si, i) : null;
    if (i === si && X) { a.textContent = 'spot'; a.className = 'ang'; a.title = 'The spot of step ' + (selStep + 1) + ' is in this photo.'; }
    else if (deg === null) { a.textContent = ''; a.className = 'ang'; a.title = ''; }
    else {
      const kind = angleKind(deg);
      a.textContent = Math.round(deg) + '\u00b0'; a.className = 'ang ' + kind;
      a.title = 'About ' + Math.round(deg) + '\u00b0 round from the spot\'s photo, seen from the spot: ' + (kind === 'bad' ? 'too close for the second angle (at least ' + MIN_DEG + '\u00b0).'
        : kind === 'near' ? 'just far enough for the second angle.' : kind === 'far' ? 'far round: the spot may be out of sight here.'
        : kind === 'wide' ? 'wide: fine for a flat face, but on a round part (a handle, a knob) the depth check fails this far round; take one 20 to 35\u00b0 round.'
        : 'good for the second angle.');
    }
  });
}
// One line on what to do now, from the mode, the selection and the photo on screen.
function nextStep() {
  const onTest = FRAMES[cur].split === 'heldout';
  if (mode === 'hidden') {
    return onTest ? 'In list 3, tick each part that has been taken out, or that something covers, in this photo. If none is, go on to the next photo.'
      : 'Go to a test photo (purple tag) to mark the parts that are taken out or covered there.';
  }
  const testNote = onTest ? ' (This is a test photo: spots and part clicks go on scan photos, grey tag, unless none shows the part well.)' : '';
  if (mode === 'part') {
    if (selPart === null) return 'Pick a part in list 2 (or press its number).';
    const lab = labelOf(selPart);
    return 'Click on the ' + lab + '. Shift+click or right-click just outside it to mark "not the ' + lab + '".' + testNote;
  }
  if (selStep === null) return 'Pick a step in list 1 (or press its number).';
  const sp = spotOf(selStep), n = selStep + 1;
  if (!sp) return 'Step ' + n + ', ' + STEPS[selStep].text + ': click the point on the ' + labelOf(STEPS[selStep].part) + ' that a hand would touch first.' + testNote;
  const si = frameIndex(sp), trouble = checkTrouble(sp);
  if (trouble) return 'Step ' + n + ': the second-angle click will not pass the check: ' + trouble + '. ' + troubleFix(sp, trouble);
  if (si === cur) {
    if (!sp.check) return 'Step ' + n + ': the spot is in this photo (a click here moves it). Now click the same point in another photo: ' +
      'the number under each thumbnail says how far round it is; green ones are far enough.';
    return 'Step ' + n + ' has both clicks. A click in this photo moves the spot; a click in another photo moves the second-angle click. ' + DEPTH_NOTE;
  }
  const where = si < 0 ? 'Step ' + n + ': the spot is in photo ' + photoName(sp.frame) + ', which is not on this page. '
    : 'Step ' + n + ': the spot is in photo ' + photoName(sp.frame) + ' ("spot" in list 1 takes you there). ';
  const X = si >= 0 ? spotGuess(sp) : null, deg = X ? angleAt(X, si, cur) : null;
  const here = deg === null ? '' : ' This photo is about ' + Math.round(deg) + '\u00b0 round from it' +
    (deg < MIN_DEG ? ': too close, pick a photo further round.' : angleKind(deg) === 'far' ? ': far round, so the spot may be out of sight here.'
      : angleKind(deg) === 'wide' ? ': wide; on a round part (a handle, a knob) take a photo 20 to 35\u00b0 round instead.' : '.');
  const what = sp.check ? 'A click in this photo moves the second-angle click here' : 'Click the same point in this photo';
  return where + what + (lineIn(cur, si, sp.px) ? ', on the dashed line.' : '.') + here + testNote + (sp.check ? ' ' + DEPTH_NOTE : '');
}
function render() {
  for (const m of ['spot', 'part', 'hidden']) $('cw-mode-' + m).classList.toggle('on', mode === m);
  $('cw-mode-hidden').disabled = !HAS_HELDOUT;
  const c = counts(), defs = partDefs();
  const full = defs.filter((d) => { const e = S.parts.find((q) => q.name === d.name); return e && new Set(e.clicks.filter((k) => k.label === 1).map(refKey)).size >= MIN_FRAMES; }).length;
  $('cw-progress').textContent = 'Done so far: ' + c.spots + ' of ' + STEPS.length + ' spots, ' + c.checks + ' of ' + STEPS.length +
    ' with a second-angle click, ' + full + ' of ' + defs.length + ' parts clicked in at least ' + MIN_FRAMES + ' photos.';
  $('cw-nextstep').textContent = nextStep();
  renderSteps(); renderParts(); renderHidden(); renderList(); renderThumbs();
  const bad = conflicts();
  $('cw-conflict-box').hidden = !bad.length;
  $('cw-conflicts').replaceChildren(...bad.map((t) => el('li', {text: t})));
  renderWarning(bad);
  const todo = refusals();
  $('cw-todo-box').hidden = !todo.length;
  $('cw-todo').replaceChildren(...todo.map((t) => el('li', {text: t})));
  const f = FRAMES[cur];
  $('cw-frame').textContent = 'Photo ' + (cur + 1) + ' of ' + FRAMES.length + ': ' + photoName(f.name);
  $('cw-split').textContent = SPLIT_LABEL[f.split] || f.split; $('cw-split').className = 'split ' + f.split;
  $('cw-split').title = SPLIT_TIP[f.split] || '';
  $('cw-undo').disabled = !undoStack.length;
  renderSave();
  draw();
}

// ---- keys and buttons -----------------------------------------------------------------------------------------
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!$('cw-json').hidden) { closeJson(); return; }
    if (!$('cw-dialog').hidden) { if ($('cw-dialog').cancel) $('cw-dialog').cancel(); return; }
    const a = document.activeElement;
    if (a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA')) { a.blur(); return; }
    if (press) { view.ox = press.ox; view.oy = press.oy; press = null; draw(); say('Cancelled.'); return; }
    selStep = null; selPart = null; render();
    say('Nothing selected: clicks on the photo do nothing until you pick a step or a part.');
    return;
  }
  if (dialogOpen) return;
  const a = document.activeElement;
  if (a && (a.tagName === 'TEXTAREA' || (a.tagName === 'INPUT' && a.type !== 'checkbox' && a.type !== 'file'))) return;
  const z = e.key === 'z' || e.key === 'Z';
  if (e.altKey || e.metaKey || (e.ctrlKey && !z)) return;
  let used = true;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') go(cur - 1);
  else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') go(cur + 1);
  else if (z || e.key === 'Delete') undo();
  else if (e.key >= '0' && e.key <= '9' && e.key.length === 1) {
    const k = e.key === '0' ? 9 : Number(e.key) - 1;
    if (mode === 'part') { const d = partDefs(); if (k < d.length) selectPart(d[k].name); }
    else selectStep(k);
  }
  else if (e.key === 's' || e.key === 'S') setMode('spot');
  else if (e.key === 'p' || e.key === 'P') setMode('part');
  else if (e.key === 'h' || e.key === 'H') setMode('hidden');
  else if (e.key === '+' || e.key === '=') zoomCenter(1.5);
  else if (e.key === '-' || e.key === '_') zoomCenter(1 / 1.5);
  else if (e.key === 'f' || e.key === 'F') { fit(); draw(); }
  else used = false;
  if (used) e.preventDefault();
});
$('cw-mode-spot').onclick = () => setMode('spot');
$('cw-mode-part').onclick = () => setMode('part');
$('cw-mode-hidden').onclick = () => setMode('hidden');
$('cw-prev').onclick = () => go(cur - 1);
$('cw-next').onclick = () => go(cur + 1);
$('cw-zoom-in').onclick = () => zoomAt(cw / 2, ch / 2, 1.5);
$('cw-zoom-out').onclick = () => zoomAt(cw / 2, ch / 2, 1 / 1.5);
$('cw-fit').onclick = () => { fit(); draw(); };
$('cw-100').onclick = () => zoomAt(cw / 2, ch / 2, 1 / view.s);
$('cw-keep').onchange = (e) => { keepZoom = e.target.checked; };
$('cw-undo').onclick = undo;
$('cw-addpart-go').onclick = addPart;
$('cw-newpart').addEventListener('keydown', (e) => { if (e.key === 'Enter') addPart(); });
$('cw-newconcept').addEventListener('keydown', (e) => { if (e.key === 'Enter') addPart(); });
$('cw-list-here').onchange = (e) => { listHere = e.target.checked; renderList(); };
$('cw-notes').onchange = (e) => { commit('the notes about this machine', () => { S.notes = e.target.value.trim(); }); };
$('cw-download').onclick = download;
$('cw-copy').onclick = copyJson;
$('cw-load').onclick = () => { $('cw-file').value = ''; $('cw-file').click(); };
$('cw-file').onchange = (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => loadText(String(r.result), f.name, true);
  r.onerror = () => notice(['Could not read ' + f.name + '.'], true, 'Not loaded.');
  r.readAsText(f);
};
$('cw-show-json').onclick = () => { flushText(); openJson(); };
$('cw-json-close').onclick = closeJson;
$('cw-json-refresh').onclick = () => openJson();
// The backup, or the saved work set aside on opening the page, which becomes the backup only at the first change.
$('cw-json-backup').onclick = () => {
  const pending = pendingBackup !== null;
  let raw = pendingBackup;
  if (!pending) { try { raw = localStorage.getItem(BACKUP_KEY); } catch (e) { raw = null; } }
  if (!raw) { $('cw-json-help').textContent = 'There is no backup in this browser yet.'; $('cw-json-help').className = 'bad'; return; }
  let text = raw;
  try { const b = JSON.parse(raw); if (b && b.clicks) text = JSON.stringify(b.clicks, null, 1) + '\n'; } catch (e) { text = raw; }
  $('cw-json-text').value = text;
  jsonSource = pending ? 'the saved work you set aside' : 'the backup';
  $('cw-json-title').textContent = pending ? 'The saved work you set aside (JSON)' : 'The backup in this browser (JSON)';
  $('cw-json-help').className = '';
  $('cw-json-help').textContent = pending
    ? 'These are the saved clicks you did not restore. They stay in this browser and become its backup at your first change. "Load this text" puts them on the page (Z undoes that).'
    : 'This is the backup, not the clicks on the page. "Load this text" puts it on the page (Z undoes that); "Show this page\'s clicks again" goes back.';
};
$('cw-json-text').addEventListener('input', () => { jsonSource = 'the pasted text'; });
$('cw-json-load').onclick = () => { const t = $('cw-json-text').value, source = jsonSource; closeJson(); loadText(t, source); };
window.addEventListener('beforeunload', (e) => { flushText(); if (dirty) { e.preventDefault(); e.returnValue = ''; } });
window.addEventListener('pagehide', flushText);
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') flushText(); });
window.addEventListener('storage', (e) => {
  if (e.key === KEY && e.newValue) {
    notice(['This machine is open in another tab or window too (this page or another page for the same machine). ' +
      'Work in only one of them: each one overwrites what the other saved.'], true, 'Open twice.');
  }
});
window.addEventListener('resize', () => draw());
if (window.ResizeObserver) new ResizeObserver(() => draw()).observe(viewEl);

// ---- start -------------------------------------------------------------------------------------------------
// The rule as the task file writes it: a paragraph per line, and lines that start with "- " as a list.
function showRule(text) {
  const kids = [];
  let list = null;
  for (const line of String(text).split('\n')) {
    const t = line.trim();
    if (!t) { list = null; continue; }
    if (t.startsWith('- ')) {
      if (!list) { list = el('ul'); kids.push(list); }
      list.append(el('li', {text: t.slice(2)}));
    } else { list = null; kids.push(el('p', {text: t})); }
  }
  $('cw-rule-text').replaceChildren(...kids);
}
// The rule and the guide stay closed, in this browser, once the person closes them.
function rememberOpen(id) {
  const box = $(id), key = 'cw-click-page:' + id + ':closed';
  try { if (localStorage.getItem(key) === '1') box.open = false; } catch (e) { /* no storage: it stays open */ }
  box.addEventListener('toggle', () => {
    try { if (box.open) localStorage.removeItem(key); else localStorage.setItem(key, '1'); } catch (e) { /* no storage */ }
    checkSoon();
  });
}
async function start() {
  document.body.classList.toggle('portrait', H > W);
  $('cw-title').textContent = (CONFIG.model || CONFIG.instance) + ' \u2014 ' + (TASK.title || TASK.id);
  $('cw-title').title = (CONFIG.model ? CONFIG.model + ' (' + CONFIG.instance + ')' : CONFIG.instance) + ' \u2014 ' + (TASK.title || TASK.id);
  showRule(TASK.rule || 'This task file has no rule. Write down what counts as the right spot of a step before clicking.');
  rememberOpen('cw-rule'); rememberOpen('cw-guide');
  $('cw-thumbs').replaceChildren(...FRAMES.map((f, i) => el('button', {class: 'thumb', title: photoName(f.name) + ': ' + (SPLIT_TIP[f.split] || f.split), dataset: {frame: f.name, split: f.split},
    onclick: () => go(i)}, el('img', {src: IMAGES[i].thumb, alt: '', draggable: false}), el('span', {class: 'nm', text: photoName(f.name)}),
    el('span', {class: 'split ' + f.split, text: SPLIT_LABEL[f.split] || f.split}), el('span', {class: 'n', text: ''}), el('span', {class: 'ang', text: ''}))));
  const lines = (CONFIG.notes || []).slice();
  let seeded = false;
  if (CONFIG.clicks) {
    try {
      const res = readClicks(CONFIG.clicks);
      S = res.state;
      seeded = !isEmpty();
      lines.push(...res.problems.map((p) => 'In the clicks the page came with, ' + p + '.'));
      if (res.off) lines.push(offText(res.off, ' of the clicks the page came with'));
    } catch (e) { lines.push('The clicks the page came with were not used: ' + e.message + '.'); }
  }
  const c0 = counts(), seedLine = 'This page came with clicks made earlier (' + countText(c0) + '). Check each one: to move a spot, click again in its own photo; ' +
    'to fix a part click, delete it under "Your clicks" and click again.' + (c0.spots && !c0.checks ? ' None of the spots has a second-angle click yet.' : '');
  notice(seeded ? lines.concat([seedLine]) : lines, false, lines.length || seeded ? 'About this page.' : '');
  $('cw-notes').value = S.notes;
  storageOk = storageProbe();
  const d = partDefs();
  selPart = d.length ? d[0].name : null;
  getImage(0);
  render();
  document.body.dataset.ready = '1';   // set before the dialog below: the page is usable, the dialog is part of it
  const saved = storageOk ? readSaved() : null;
  if (saved && saved.error) {
    // Saved by a page with another task or frame size: it cannot be shown here, but it must not be overwritten either.
    holdSave = true;
    await ask('Saved work that this page cannot use', ['This browser has clicks saved for this machine and task, but they do not fit this page: ' + saved.error + '.',
      'They move to a backup in this browser at your first change. Download them now if they matter.'],
      [{label: 'Download the saved clicks', keep: () => saveText(saved.raw, 'clicks_saved_raw.json'), primary: true}, {label: 'Continue', value: 'go'}]);
    holdSave = false;
    pendingBackup = saved.raw;
  } else if (saved && canon(saved.read.state) !== canon(S)) {
    holdSave = true;
    const when = saved.obj.saved_at ? 'on ' + new Date(saved.obj.saved_at).toLocaleString() : 'in an earlier session';
    const base = CONFIG.clicks ? 'the clicks the page came with' : 'an empty page';
    const choice = await ask('Saved work found', ['This browser has clicks you made for this machine, saved ' + when + ': ' + countText(counts(saved.read.state)) + '.',
      'Restore them to carry on where you stopped. If you start from ' + base + ' instead, the saved clicks become this browser\'s only backup ' +
      '(see "Show as text", then "Show the backup"), but downloading them first is safer.'],
      [{label: 'Restore the saved clicks', value: 'restore', primary: true},
       {label: 'Download the saved clicks', keep: () => saveText(JSON.stringify(saved.obj.clicks, null, 1) + '\n', 'clicks_saved.json')},
       {label: 'Start from ' + base, value: 'fresh'}]);
    holdSave = false;
    if (choice === 'restore') {
      S = saved.read.state; dirty = !saved.obj.exported; changes = dirty ? -1 : 0;
      savedAt = saved.obj.saved_at ? new Date(saved.obj.saved_at) : null;
      $('cw-notes').value = S.notes;
      if (saved.read.problems.length) notice(saved.read.problems.map((p) => cap(p) + '.'), true, 'Restored, but not everything.');
      else notice(lines, false, lines.length ? 'About this page.' : '');   // the line on the clicks the page came with no longer applies
      say('Restored the saved clicks: ' + countText(counts()) + '.');
    } else {
      pendingBackup = saved.raw;
      say('Started from ' + base + '. Your saved clicks become the backup at your first change.');
    }
    render();
  }
}
function saveText(text, name) {
  const url = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
  const a = el('a', {href: url, download: name});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
// For scripts/real/click_page_check.mjs and for debugging; the page itself does not use it.
window.cwClickPage = {
  clicks: () => exportClicks(),
  view: () => ({scale: view.s, ox: view.ox, oy: view.oy, kx, ky, smooth, width: cw, height: ch, frame: cur, mode, step: selStep, part: selPart, dirty,
    imageOk: !!(images[cur] && images[cur].ok)}),
  refusals: () => refusals(),
  angleKind: (deg) => angleKind(deg),
  storageKey: KEY,
};
start();
})();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    sys.exit(main())
