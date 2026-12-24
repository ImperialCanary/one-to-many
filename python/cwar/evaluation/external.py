"""Pin positions made outside the pipeline, read from files for the pair evaluation.

A person, or an AI model that was shown the photo, says where the pin of each step goes. ``cwar eval-pairs
--placements FILE`` scores those pins exactly as the placements of its own methods (``run.CategoryEval.run``:
the pixel lifted with the frame's depth, the part it lands on, the distance to the right spot, the taxonomy),
so that they stand beside full, hybrid and dense in the records, the summary and the profiles.

The file (format "cw-placements", version 1):

    {"format": "cw-placements", "version": 1, "method": "ai_text", "note": "free text",
     "placements": [{"target": "hamilton-beach", "frame": "03629", "step": 2, "uv": [612.4, 705.1],
                     "confidence": 0.9, "visible": true, "reference": "delonghi"}]}

* "method": the name the records appear under. Letters, digits, "_", "-" and "." (it names a profile file);
  not the name of a built-in method, and no two files of one run may share it (case is ignored in both).
* "note": optional free text, copied into the report.
* a placement: "target" is the folder name of the target instance, "frame" the name of a frame of the
  evaluated split, with or without its extension, "step" the step number counted from 1, as in the guidance
  (an anchor's ``content.step``), "uv" the pixel in the photo as the instance stores it, or null when the
  method placed nothing. Optional: "confidence" in [0, 1] (without it the record carries none and the
  confidence measures leave it out), "visible" (false: the method said the spot cannot be seen; the pin is
  scored all the same), "reference" (the placement belongs to the pair reference -> target only; without it
  the placement is used under every reference of that target) and "note" (free text, not read).

Coverage. A method is evaluated on a pair only in the frames for which the file holds at least one placement
for that pair. In such a frame a step without a placement is a "missing" record; a frame that is not covered
gives no record for the method. So a file may hold a handful of photos, and the report says how many.

``read_placements`` checks the files on their own, ``bind`` against the pairs, frames and steps of a run.
Every refusal is a ValueError (FileNotFoundError for a missing file) of one line that names the file and
the placement.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PLACEMENTS_FORMAT = "cw-placements"
PLACEMENT_KEYS = ("target", "frame", "step", "uv", "confidence", "visible", "reference", "note")
RESERVED = ("none", "pooled")  # "none" is how the command line says "no built-in method"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


@dataclass
class ExternalMethod:
    """The placements of one file. ``placements`` are the checked entries, each with the keys "target", "frame",
    "step", "uv", "confidence", "visible" and "reference" (None for what the file left out).

    ``bind`` fills the rest: ``tables`` is {(reference, target): {frame name: {step: entry}}}, a frame being in
    it exactly when the file covers it for that pair, and ``left_out`` counts the placements no record can
    come from, by reason."""
    name: str
    path: str
    note: str
    placements: list[dict]
    tables: dict = field(default_factory=dict)
    left_out: dict = field(default_factory=dict)

    def for_pair(self, reference: str, target: str) -> dict:
        """{frame name: {step: entry}} of the frames the file covers for the pair (empty when it covers none)."""
        return self.tables.get((reference, target), {})


def _number(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating)) and bool(np.isfinite(v))


def validate_placements(d, where: str = "the placements file") -> list[dict]:
    """Check a "cw-placements" document against its format and return its placements, each with every key
    (None for what was left out) and plain Python values. ValueError says what is wrong, in one line that
    starts with ``where`` and names the placement by its place in the list, counted from 1."""
    if not isinstance(d, dict) or d.get("format") != PLACEMENTS_FORMAT:
        raise ValueError(f"{where} is not a {PLACEMENTS_FORMAT} file (its \"format\" is {d.get('format')!r})"
                         if isinstance(d, dict) else f"{where} is not a {PLACEMENTS_FORMAT} file: not an object")
    if d.get("version") != 1 or isinstance(d.get("version"), bool):
        raise ValueError(f"{where}: version {d.get('version')!r} of {PLACEMENTS_FORMAT} is not supported (only 1)")
    name = d.get("method")
    if not isinstance(name, str) or not _NAME.match(name) or name.lower() in RESERVED:
        raise ValueError(f"{where}: \"method\" must be a name of letters, digits, '_', '-' and '.' other than "
                         f"{' and '.join(RESERVED)}, not {name!r}")
    if d.get("note") is not None and not isinstance(d["note"], str):
        raise ValueError(f"{where}: \"note\" must be text, not {d['note']!r}")
    rows = d.get("placements")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{where}: \"placements\" must be a list with at least one placement")
    out = []
    for i, row in enumerate(rows, 1):
        at = f"{where}: placement {i}"
        if not isinstance(row, dict):
            raise ValueError(f"{at} must be an object, not {row!r}")
        unknown = [k for k in row if k not in PLACEMENT_KEYS]
        if unknown:
            raise ValueError(f"{at} has the unknown key {unknown[0]!r}; the keys are {', '.join(PLACEMENT_KEYS)}")
        for key in ("target", "frame"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{at} needs \"{key}\": the name of {'the target instance' if key == 'target' else 'a frame'}, "
                                 f"not {row.get(key)!r}")
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError(f"{at} needs \"step\": the step number counted from 1, not {step!r}")
        if "uv" not in row:
            raise ValueError(f"{at} needs \"uv\": the pixel [u, v], or null when nothing was placed")
        uv = row["uv"]
        if uv is not None and not (isinstance(uv, (list, tuple)) and len(uv) == 2 and all(_number(x) for x in uv)):
            raise ValueError(f"{at}: \"uv\" must be two numbers [u, v] or null, not {uv!r}")
        conf = row.get("confidence")
        if conf is not None and not (_number(conf) and 0.0 <= conf <= 1.0):
            raise ValueError(f"{at}: \"confidence\" must be a number in [0, 1] or left out, not {conf!r}")
        visible = row.get("visible")
        if visible is not None and not isinstance(visible, bool):
            raise ValueError(f"{at}: \"visible\" must be true or false or left out, not {visible!r}")
        ref = row.get("reference")
        if ref is not None and (not isinstance(ref, str) or not ref):
            raise ValueError(f"{at}: \"reference\" must be the name of a reference instance or left out, not {ref!r}")
        out.append({"target": row["target"], "frame": row["frame"], "step": int(step),
                    "uv": None if uv is None else [float(uv[0]), float(uv[1])],
                    "confidence": None if conf is None else float(conf), "visible": visible, "reference": ref})
    return out


def load_placements(path: str | Path) -> ExternalMethod:
    """Read and check one placements file (``validate_placements``)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"the placements file {path.as_posix()} does not exist")
    try:
        # "utf-8-sig": a file saved on Windows (Notepad, PowerShell 5) starts with a byte-order mark
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as e:  # a JSONDecodeError, or bytes that are not UTF-8
        raise ValueError(f"{path.as_posix()} is not a JSON file: {e}") from e
    rows = validate_placements(d, path.as_posix())
    return ExternalMethod(d["method"], path.as_posix(), d.get("note") or "", rows)


def read_placements(files, builtin=()) -> list[ExternalMethod]:
    """Read the placements files of a run. A method named like one of ``builtin`` (the methods of the
    evaluation itself) or like another file's method is refused: its records could not be told apart.
    Two names that differ only in their case are one name: the method names a profile file, and on a file
    system that ignores case (Windows) "Full.json" is "full.json", so one profile would replace the other."""
    out: list[ExternalMethod] = []
    own = {b.lower(): b for b in builtin}
    for f in files:
        m = load_placements(f)
        if m.name in builtin:
            raise ValueError(f"{m.path}: its method is called {m.name!r}, the name of a built-in method; give it "
                             f"another name")
        if m.name.lower() in own:
            raise ValueError(f"{m.path}: its method is called {m.name!r}, which differs from the built-in method "
                             f"{own[m.name.lower()]!r} only in its case; give it another name")
        twin = next((o for o in out if o.name.lower() == m.name.lower()), None)
        if twin is not None and twin.name != m.name:
            raise ValueError(f"{m.path} and {twin.path} are for the methods {m.name!r} and {twin.name!r}, which "
                             f"differ only in their case: every file needs its own method name")
        if twin is not None:
            raise ValueError(f"{m.path} and {twin.path} are both for the method {m.name!r}: every file needs its "
                             f"own method name")
        out.append(m)
    return out


def bind(method: ExternalMethod, pairs: dict, frames: dict, split: str = "live") -> ExternalMethod:
    """Check a file's placements against a run and sort them by pair and frame (``ExternalMethod.tables``).

    ``pairs``: {(reference, target): {"steps": the step numbers of the reference's guidance, "skipped": those
    of them without a usable right spot on the target}}, the pairs the run evaluates. ``frames``: {target:
    {"all": {frame name: (width, height) of its photo}, "evaluated": the names the run evaluates}}, "all"
    being every frame of the split ``split``.

    Refused, each in one line: a target that is no target of the run; a frame the split does not have; a
    reference that is not paired with the target; a step no guidance of the placement's pairs has; a pixel
    outside the photo (the usual cause is a pixel of the full-size photo, not of the stored one); two
    placements for one pair, frame and step (one with and one without a reference included).

    Not refused, but counted in ``left_out``: a placement for a frame the run does not evaluate (the split
    has it, a limit on the frames cut it), and one for a step that has no usable right spot on the target,
    which no method is judged on."""
    targets = sorted({t for _, t in pairs})
    tables: dict = {}
    seen: dict = {}
    left = {"frame_not_evaluated": 0, "step_without_spot": 0}
    for i, e in enumerate(method.placements, 1):
        t, step, ref = e["target"], e["step"], e["reference"]
        at = f"{method.path}: placement {i} ({t} {e['frame']} step {step})"
        if t not in frames or t not in targets:
            raise ValueError(f"{at} names a target this run does not evaluate; its targets are {', '.join(targets)}")
        known = frames[t]["all"]
        name = e["frame"] if e["frame"] in known else Path(e["frame"]).stem
        if name not in known:
            raise ValueError(f"{at} names a frame {t}/{split}/ does not have (its frames are named like "
                             f"{next(iter(known), '<none>')!r})")
        mine = [k for k in pairs if k[1] == t and ref in (None, k[0])]
        if not mine:
            raise ValueError(f"{at} is for the reference {ref!r}, which this run does not pair with {t}; its "
                             f"references are {', '.join(sorted(r for r, x in pairs if x == t))}")
        if not any(step in pairs[k]["steps"] for k in mine):
            steps = sorted({s for k in mine for s in pairs[k]["steps"]})
            raise ValueError(f"{at}: the guidance has no step {step}; its steps are "
                             f"{', '.join(map(str, steps)) or '<none>'}")
        if e["uv"] is not None:
            w, h = known[name]
            if not (0.0 <= e["uv"][0] <= w and 0.0 <= e["uv"][1] <= h):
                raise ValueError(f"{at}: the pixel ({e['uv'][0]:g}, {e['uv'][1]:g}) is outside the {w} x {h} photo; "
                                 f"give pixels of the photo as the instance stores it")
        for k in mine:
            if (k, name, step) in seen:
                raise ValueError(f"{at} is the second placement for that frame and step in the pair {k[0]} -> {k[1]} "
                                 f"(the first is placement {seen[(k, name, step)]}); there can be one")
            seen[(k, name, step)] = i
        if name not in frames[t]["evaluated"]:
            left["frame_not_evaluated"] += 1
            continue
        if all(step in pairs[k]["skipped"] or step not in pairs[k]["steps"] for k in mine):
            left["step_without_spot"] += 1
        for k in mine:
            tables.setdefault(k, {}).setdefault(name, {})[step] = e
    method.tables, method.left_out = tables, left
    return method
