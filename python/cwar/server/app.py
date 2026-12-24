"""FastAPI server for the authoring tool, the WebXR runtime, the experimenter console and questionnaires.

Data root layout::

    instances/<category>/<instance>/{splat.cwsplat, partmap.json}   runtime assets (cwar export)
    guidance/<id>.json                                              guidance packages
    studies/<study>/{study.json, plans/<participant>.json, ...}     session plans (cwar plan)
    profiles/<name>.json                                            error profiles
    calibration/transfer.json                                       confidence calibration of the live transfer
    sessions/<session>/{meta.json, events.jsonl}                    logs written here

Real-time: ``/ws/<session>?role=runtime|console|questionnaire``. Every message is relayed to the other
connections of the session; messages of type ``event``/``events`` are also appended to the log.
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..study.instruments import all_instruments, score
from ..util import NumpyJSONEncoder, dump_json, ensure_dir, load_json, log

SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _safe(*parts: str) -> None:
    for p in parts:
        if not SAFE.match(p) or p in (".", ".."):
            raise HTTPException(400, f"invalid name {p!r}")


class SessionStore:
    def __init__(self, root: Path) -> None:
        self.root = ensure_dir(root)
        self._lock = threading.Lock()

    def path(self, sid: str) -> Path:
        _safe(sid)
        return self.root / sid

    def create(self, meta: dict) -> str:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sid = f"{meta.get('study', 'free')}-{meta.get('participant', 'anon')}-{stamp}"
        sid = re.sub(r"[^A-Za-z0-9_.\-]", "_", sid)
        d = ensure_dir(self.root / sid)
        dump_json({"session": sid, "created": stamp, **meta}, d / "meta.json")
        (d / "events.jsonl").touch()
        return sid

    def append(self, sid: str, events: list[dict]) -> int:
        d = self.path(sid)
        if not d.exists():
            raise HTTPException(404, f"no session {sid}")
        now = int(time.time() * 1000)
        with self._lock, open(d / "events.jsonl", "a", encoding="utf-8") as f:
            for e in events:
                e = dict(e)
                e.setdefault("t", now)
                e["ts_server"] = now
                e["session"] = sid
                f.write(json.dumps(e, cls=NumpyJSONEncoder) + "\n")
        return len(events)

    def tail(self, sid: str, n: int = 50) -> list[dict]:
        p = self.path(sid) / "events.jsonl"
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()
        return [json.loads(x) for x in lines[-n:] if x.strip()]

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if (d / "meta.json").exists():
                m = load_json(d / "meta.json")
                ev = d / "events.jsonl"
                m["n_events"] = sum(1 for _ in open(ev, encoding="utf-8")) if ev.exists() else 0
                out.append(m)
        return out


class Hub:
    def __init__(self, store: SessionStore) -> None:
        self.store = store
        self.rooms: dict[str, list[tuple[WebSocket, str]]] = {}

    async def join(self, sid: str, ws: WebSocket, role: str) -> None:
        self.rooms.setdefault(sid, []).append((ws, role))
        await self.broadcast(sid, {"type": "presence", "roles": [r for _, r in self.rooms[sid]]}, None)

    async def leave(self, sid: str, ws: WebSocket) -> None:
        self.rooms[sid] = [(w, r) for w, r in self.rooms.get(sid, []) if w is not ws]
        await self.broadcast(sid, {"type": "presence", "roles": [r for _, r in self.rooms[sid]]}, None)

    async def broadcast(self, sid: str, msg: dict, sender: WebSocket | None) -> None:
        dead = []
        for w, _ in self.rooms.get(sid, []):
            if w is sender:
                continue
            try:
                await w.send_text(json.dumps(msg, cls=NumpyJSONEncoder))
            except Exception:  # noqa: BLE001
                dead.append(w)
        if dead:
            self.rooms[sid] = [(w, r) for w, r in self.rooms[sid] if w not in dead]


TRANSFER_METHODS = ("parts", "hybrid", "dense")
PAIR_KINDS = ("same_machine", "same_model", "different_model")
# The method of a transfer for which nobody chose one, by kind of pair (the study owner's decision of 2026-12-23).
# On the two real machines the part matcher is right on 18 of the 162 visible anchors of the other machine and
# hybrid on 51; on the same machine the part matcher is right on 141 and hybrid on 126 (data/real/eval/pairs-yaw/
# summary.md). No pair of two captures of one model was measured: "same_model" keeps the part matcher.
DEFAULT_METHOD = {"same_machine": "parts", "same_model": "parts", "different_model": "hybrid"}
# "method_source" of a transfer response: who chose the method
SOURCE_REQUEST, SOURCE_ENVIRONMENT, SOURCE_PAIR_KIND = "request", "environment", "pair_kind"
CALIBRATION_FORMAT = "cw-transfer-calibration"
STAMP_KEYS = ("parts", "gaussians", "assignment")
# "canonical_reason" of a transfer response: why the canonical alignment is on or off (a fixed vocabulary)
REASON_BOTH = "both frames canonical"  # followed by ", reference frame|target frame|both frames ambiguous" when so
REASON_ON, REASON_OFF = "forced on", "forced off"
REASON_NOT_RIGID = "object_to_world is not rigid"
REASON_NO_DEPTH = "no depth map"
REASON_NO_TARGET = "no target given"
REASON_REF, REASON_TARGET = "reference frame not canonical", "target frame not canonical"
REASON_DENSE = "not used by method dense"
REASON_SAME = "same machine"  # reference and target are one capture: one frame by construction, canonical or not
# the pair evaluation's names for the server's methods, as a calibration file uses them ("show_method")
EVALUATION_METHOD = {"parts": "full", "hybrid": "hybrid", "dense": "dense"}


def is_rigid(T, tol: float = 1e-3) -> bool:
    """Whether a 4x4 matrix is a rigid pose: finite, last row (0, 0, 0, 1), a rotation that is orthonormal
    within ``tol`` and has a positive determinant. A scale, a shear or a mirror is not rigid.

    The transfer re-expresses the camera in the target's object frame through object_to_world, and that keeps
    metres and right angles only for a rigid pose.
    """
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or np.abs(T[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > tol:
        return False
    R = T[:3, :3]
    return bool(np.abs(R.T @ R - np.eye(3)).max() <= tol and np.linalg.det(R) > 0)


def parse_canonical(text: str | None) -> bool | None:
    """The ``canonical`` option as text: "auto" (or nothing) -> None, "true"/"1"/"on" -> True,
    "false"/"0"/"off" -> False. Anything else raises ValueError."""
    t = "auto" if text is None else str(text).strip().lower()
    if t in ("", "auto"):
        return None
    if t in ("true", "1", "on"):
        return True
    if t in ("false", "0", "off"):
        return False
    raise ValueError(f"canonical must be auto, true/1/on or false/0/off, not {text!r}")


def transfer_method(method: str | None = None, kind: str = "different_model") -> tuple[str, str]:
    """The method of a transfer and who chose it: (method, source).

    The argument wins (source "request"), then the environment variable CWAR_TRANSFER_METHOD ("environment").
    When neither names one, the method follows the kind of the pair (``pair_kind``; source "pair_kind"):
    ``DEFAULT_METHOD``, hybrid on a different model and the part matcher on the same machine or the same
    model. Without ``kind`` the pair is taken for the one nothing is known about, as ``pair_kind`` does.
    This changed on purpose on 2026-12-23: before, the default was "parts" for every pair.
    An unknown name, asked for or in the environment, raises ValueError.
    """
    for chosen, source in ((method, SOURCE_REQUEST), (os.environ.get("CWAR_TRANSFER_METHOD"), SOURCE_ENVIRONMENT)):
        if chosen:
            m = str(chosen).strip().lower()
            if m not in TRANSFER_METHODS:
                raise ValueError(f"unknown transfer method {m!r}; use one of {', '.join(TRANSFER_METHODS)}")
            return m, source
    return DEFAULT_METHOD[kind], SOURCE_PAIR_KIND


def confirm_threshold() -> float:
    """The default of StudyConfig.confirm_threshold: live steps ask for confirmation by the rule of study plans."""
    from ..study.design import StudyConfig

    return float(next(f.default for f in dataclasses.fields(StudyConfig) if f.name == "confirm_threshold"))


def same_stamp(a, b) -> bool:
    """Whether two part-map stamps (``cwar.lifting.merge.partmap_stamp``) name the same part map."""
    return isinstance(a, dict) and isinstance(b, dict) and all(a.get(k) == b.get(k) for k in STAMP_KEYS)


def frame_is_canonical(web: dict) -> tuple[bool, bool]:
    """(canonical, ambiguous) for the frame of an exported instance.

    ``export_web`` records it as web["frame"]. An export from before that is asked through its capture
    folder (``pipeline.instance_frame``) when the folder is still there, and is otherwise not known to be
    canonical.
    """
    fr = web.get("frame")
    if not (isinstance(fr, dict) and "canonical" in fr):
        from ..pipeline import instance_frame

        src = web.get("source")
        fr = instance_frame(src) if src and Path(src).is_dir() else {"canonical": False}
    return bool(fr.get("canonical")), bool(fr.get("ambiguous", False))


def canonical_decision(canonical: bool | None, frame: str, has_depth: bool, ref_web: dict,
                       tgt_web: dict | None, kind: str | None = None) -> tuple[bool, str]:
    """Whether the matcher may take reference and live coordinates as one frame (MatchConfig.canonical_frames),
    and why: (on, reason), the reason from the REASON_* vocabulary.

    canonical None decides from the data: on when the matching runs in the target's object frame, with depth,
    and either the pair is one capture (``kind`` "same_machine", from ``pair_kind``: a machine against itself
    shares its own frame, normalised or not) or the reference export and the target export both say their
    frame is canonical. The pair evaluation decides the same way (``evaluation.run.CategoryEval.target``,
    ``evaluation.pairs.list_pairs``). Without a target nothing is known about the frame the camera is in, so it
    is off. A frame whose front the capture preparation could not fix for certain ("ambiguous") still counts,
    and the reason says so. True forces it on, which needs the object frame and a depth map (ValueError
    otherwise: nothing 3D could be aligned); False forces it off.
    """
    if canonical is not None:
        if not canonical:
            return False, REASON_OFF
        if frame != "object":
            raise ValueError("canonical=True needs the target's object frame, but object_to_world is not rigid "
                             "(it has a scale, a shear or a mirror)")
        if not has_depth:
            raise ValueError("canonical=True needs a depth map: without one the live regions are 2D and no 3D "
                             "alignment is made")
        return True, REASON_ON
    if frame != "object":
        return False, REASON_NOT_RIGID
    if not has_depth:
        return False, REASON_NO_DEPTH
    if tgt_web is None:
        return False, REASON_NO_TARGET
    if kind == "same_machine":
        return True, REASON_SAME
    ref_ok, ref_amb = frame_is_canonical(ref_web)
    if not ref_ok:
        return False, REASON_REF
    tgt_ok, tgt_amb = frame_is_canonical(tgt_web)
    if not tgt_ok:
        return False, REASON_TARGET
    which = "both frames" if ref_amb and tgt_amb else "reference frame" if ref_amb else "target frame" if tgt_amb else ""
    return True, f"{REASON_BOTH}, {which} ambiguous" if which else REASON_BOTH


def same_capture(ref: str, ref_web: dict, target: str, tgt_web: dict) -> bool:
    """Whether two exports are one capture: the reference and the target then share one frame by construction.

    A capture is its folder ("source" of an export: what ``cwar export`` was run on) together with the splat
    that was in it. One export is one capture. Two exports are one capture when both name the same folder and
    do not contradict each other about what was in it: the same "frame" record and the same "bounds" (the box
    of the splat, which ``export_web`` writes into every export) wherever both carry them. A folder that was
    rebuilt or prepared again between the two exports holds another capture in another frame, and is not taken
    for the same one. Nothing else counts: not the export key's last part, not "instance" or "category" from
    object.json, not the model. This matters because one capture switches the canonical alignment on
    (``canonical_decision``), which is wrong for two captures that only share a name.
    """
    if ref == target:
        return True
    src_r, src_t = ref_web.get("source"), tgt_web.get("source")
    if not (src_r and src_t and isinstance(src_r, str) and isinstance(src_t, str)) or Path(src_r) != Path(src_t):
        return False
    fr_r, fr_t = ref_web.get("frame"), tgt_web.get("frame")
    if fr_r is not None and fr_t is not None and fr_r != fr_t:
        return False
    b_r, b_t = ref_web.get("bounds"), tgt_web.get("bounds")
    if b_r is not None and b_t is not None:
        try:
            box = [np.asarray([b[k] for k in ("min", "max")], float) for b in (b_r, b_t)]
            return bool(box[0].shape == box[1].shape and np.allclose(box[0], box[1], rtol=0.0, atol=1e-6))
        except (KeyError, TypeError, ValueError):
            return False
    return True


def pair_kind(ref: str, ref_web: dict, target: str | None, tgt_web: dict | None) -> str:
    """Which calibration applies to a reference/target pair, and which method when nobody chose one
    (``transfer_method``): "same_machine" (one capture: ``same_capture``), "same_model" (two captures whose
    product model is equal and not empty), else "different_model". Without a target nothing is known, and
    the cautious kind is taken."""
    if target is None or tgt_web is None:
        return "different_model"
    if same_capture(ref, ref_web, target, tgt_web):
        return "same_machine"
    model_r, model_t = ref_web.get("model"), tgt_web.get("model")
    return "same_model" if model_r and model_t and model_r == model_t else "different_model"


def _number(v, name: str, lo: float, hi: float, lo_open: bool = False) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):  # a writer's nan means "no value", like null
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a number or null, not {v!r}")
    if not (lo < v if lo_open else lo <= v) or v > hi:
        raise ValueError(f"{name} = {v} is outside {'(' if lo_open else '['}{lo}, {hi}]")
    return float(v)


def parse_calibration(raw) -> dict:
    """A checked copy of a transfer calibration file (format "cw-transfer-calibration", version 1), holding
    temperature, null_frac, the per-pair-kind tables fallback_hit_rate, dense_max_confidence and
    show_threshold, insufficient and matcher. Raises ValueError for anything that is not such a file, so that
    a half-written or hand-edited file is refused as a whole and never applied in part.

    Accepted values: temperature in (0, 100], null_frac in [0, 100], hit rates and confidence ceilings in
    [0, 1], a show threshold as an object with "threshold" in [0, 1]; null (or nan) anywhere means "no value"
    (a show threshold whose "threshold" is null or nan is no threshold: the entry becomes null).

    Three keys beyond the fixed ones are read when the pair evaluation wrote them. A dense ceiling is fitted
    for one method and is not the ceiling of the other (hybrid is counted on the anchors the matcher left
    unmatched, dense on all of them): "dense_method" names the method "dense_max_confidence" was fitted for,
    and "dense_max_confidence_by_method" holds one per-pair-kind table per method. The show threshold is
    measured on the confidences of one method: "show_method" names it, in the evaluation's words ("full" is
    the server's method "parts").
    """
    if not isinstance(raw, dict) or raw.get("format") != CALIBRATION_FORMAT:
        raise ValueError(f"not a {CALIBRATION_FORMAT} file")
    if raw.get("version", 1) != 1:
        raise ValueError(f"version {raw.get('version')!r} of {CALIBRATION_FORMAT} is not supported (only 1)")
    out = {"matcher": raw.get("matcher"),
           "temperature": _number(raw.get("temperature"), "temperature", 0.0, 100.0, lo_open=True),
           "null_frac": _number(raw.get("null_frac"), "null_frac", 0.0, 100.0)}
    for q in ("fallback_hit_rate", "dense_max_confidence"):
        table = raw.get(q) or {}
        if not isinstance(table, dict):
            raise ValueError(f"{q} must be an object keyed by pair kind")
        out[q] = {k: _number(v, f"{q}.{k}", 0.0, 1.0) for k, v in table.items()}
    show = raw.get("show_threshold") or {}
    if not isinstance(show, dict):
        raise ValueError("show_threshold must be an object keyed by pair kind")
    out["show_threshold"] = {}
    for k, v in show.items():
        if v is not None and not isinstance(v, dict):
            raise ValueError(f"show_threshold.{k} must be an object or null")
        if v is not None:
            if "threshold" not in v:
                raise ValueError(f"show_threshold.{k} has no threshold")
            v = {**v, "threshold": _number(v["threshold"], f"show_threshold.{k}.threshold", 0.0, 1.0)}
            if v["threshold"] is None:
                v = None
        out["show_threshold"][k] = v
    fitted = raw.get("dense_method")
    if fitted is not None and not isinstance(fitted, str):
        raise ValueError(f"dense_method must be a method name or null, not {fitted!r}")
    by_method = raw.get("dense_max_confidence_by_method") or {}
    if not isinstance(by_method, dict) or not all(isinstance(t, dict) for t in by_method.values()):
        raise ValueError("dense_max_confidence_by_method must be an object of per-pair-kind tables keyed by method")
    shown = raw.get("show_method")
    if shown is not None and not isinstance(shown, str):
        raise ValueError(f"show_method must be a method name or null, not {shown!r}")
    out["dense_method"], out["show_method"] = fitted, shown
    out["dense_max_confidence_by_method"] = {
        str(m): {k: _number(v, f"dense_max_confidence_by_method.{m}.{k}", 0.0, 1.0) for k, v in t.items()}
        for m, t in by_method.items()}
    ins = raw.get("insufficient") or []
    if not isinstance(ins, list) or not all(isinstance(x, str) for x in ins):
        raise ValueError("insufficient must be a list of names")
    out["insufficient"] = list(ins)
    return out


def calibration_lookup(table: dict | None, kind: str):
    """The value of a per-pair-kind table for one pair, and where it came from: the pair's kind if present and
    not null, else "pooled" if present and not null, else (None, "default"): the code default stays."""
    table = table or {}
    for k in (kind, "pooled"):
        if table.get(k) is not None:
            return table[k], k
    return None, "default"


def calibrated_configs(values: dict | None, kind: str, match_cfg=None, dense_cfg=None,
                       method: str | None = None) -> tuple:
    """(MatchConfig, DenseConfig, report) for one reference/target pair kind.

    ``values`` is a parsed calibration file or None; ``match_cfg`` and ``dense_cfg`` are the configurations
    to start from (None = the code defaults) and are not changed. The report lists the four numbers as
    configured, whichever of them the method goes on to use, where each came from ("file", a pair kind,
    "pooled" or "default"), the show threshold of the pair kind, and the file's "insufficient" entries that
    concern this pair: those of a quantity without a pair kind, of the pair's own kind, and of the kind a
    value was taken from.

    The dense ceiling is never another method's number. For ``method`` "hybrid" or "dense" it is looked up
    in the tables the file holds for that method, each by the pair's kind, then "pooled": first
    "dense_max_confidence_by_method"[method], then "dense_max_confidence" when the file says it was fitted for
    this method ("dense_method") or does not say for which (a file with the one table of the contract). When
    neither has a value the code default stays, with source "default": a ceiling counted on the other
    method's placements is not borrowed (hybrid's is counted on the anchors the matcher left unmatched,
    dense's on all of them). This changed on purpose; before, the file's main table stood in. A method that
    places nothing densely ("parts", or None) reports the file's main table, as before. The report's
    "dense_method" names the method the reported ceiling was fitted for (null when the file does not say or
    the code default is in use).

    The show threshold is measured on one method's confidences: the file's "show_method", reported as
    "show_method" (the evaluation's name: "full" is "parts"). When ``method`` is another one, "show_threshold"
    is null with source "other method" and the file's "insufficient" entries on it are left out. For that
    method, or when the file names none (a file from before the key existed) or ``method`` is None, the entry
    of the pair's kind, else the pooled one, is reported as the file has it -- an entry
    {"threshold": 1.0, "unreached": true} included, which means: show nothing.
    """
    from ..transfer.dense import DenseConfig
    from ..transfer.matching import MatchConfig

    values = values or {}
    mcfg = dataclasses.replace(match_cfg) if match_cfg is not None else MatchConfig()
    dcfg = dataclasses.replace(dense_cfg) if dense_cfg is not None else DenseConfig()
    source = {}
    for q in ("temperature", "null_frac"):
        source[q] = "default" if values.get(q) is None else "file"
        if values.get(q) is not None:
            setattr(mcfg, q, values[q])
    hit, source["fallback_hit_rate"] = calibration_lookup(values.get("fallback_hit_rate"), kind)
    if hit is not None:
        mcfg.fallback_hit_rate = hit
    fitted = values.get("dense_method")
    places_densely = method in ("hybrid", "dense")
    # (table, the method it was fitted for, the name its "insufficient" entries start with), in lookup order
    tables = []
    if places_densely and method in (values.get("dense_max_confidence_by_method") or {}):
        tables.append((values["dense_max_confidence_by_method"][method], method, f"dense_max_confidence_by_method.{method}"))
    if not places_densely or fitted is None or fitted == method:
        tables.append((values.get("dense_max_confidence"), fitted, "dense_max_confidence"))
    top, source["dense_max_confidence"], ceiling_of, flags = None, "default", None, None
    for table, whose, name in tables:
        top, source["dense_max_confidence"] = calibration_lookup(table, kind)
        flags = name
        if top is not None:
            ceiling_of = whose
            break
    if top is not None:
        dcfg.max_confidence = top
    shown = values.get("show_method")
    if shown is not None and method is not None and EVALUATION_METHOD.get(method, method) != shown:
        show, source["show_threshold"] = None, "other method"
    else:
        show, source["show_threshold"] = calibration_lookup(values.get("show_threshold"), kind)
    concerns = set()
    for q, where in source.items():
        if q == "show_threshold" and where == "other method":
            continue  # the file's counts for the threshold are those of another method's placements
        # the entries on a dense ceiling count the placements of the method its table was fitted for
        name = q if q != "dense_max_confidence" else flags
        if name is not None:
            concerns |= {name, f"{name}.{kind}", f"{name}.{where}"}
    report = {"pair_kind": kind, "matcher": values.get("matcher"), "temperature": float(mcfg.temperature),
              "null_frac": float(mcfg.null_frac), "fallback_hit_rate": float(mcfg.fallback_hit_rate),
              "dense_max_confidence": float(dcfg.max_confidence), "dense_method": ceiling_of,
              "show_threshold": show, "show_method": shown, "source": source,
              "insufficient": [x for x in values.get("insufficient", []) if x in concerns]}
    return mcfg, dcfg, report


def check_anchors(guidance, n_parts: int | None = None) -> list[dict]:
    """The anchors of a guidance package, checked for what a transfer reads: a list of objects with an "id".
    With ``n_parts`` (methods that place by part) each also needs a "part_id" the reference has and an
    "offset". Raises ValueError, which the endpoint answers with a 400 instead of failing half way."""
    anchors = guidance.get("anchors") if isinstance(guidance, dict) else None
    if not isinstance(anchors, list) or not all(isinstance(a, dict) and "id" in a for a in anchors):
        raise ValueError("the guidance package needs a list \"anchors\" of objects that each have an id")
    for a in anchors if n_parts is not None else []:
        pid = a.get("part_id")
        if isinstance(pid, bool) or not isinstance(pid, (int, np.integer)):
            raise ValueError(f"anchor {a['id']} needs an integer part_id, not {pid!r}")
        if not 0 <= int(pid) < n_parts:
            raise ValueError(f"anchor {a['id']} is on part {pid}, but the part map of the reference has {n_parts} parts")
        if a.get("offset") is None:
            raise ValueError(f"anchor {a['id']} has no offset")
    return anchors


def _plain(o):
    """What FastAPI can encode: numpy scalars and arrays as Python numbers and lists, paths as text, and a
    number that is not finite as null (JSON has no nan)."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return o.as_posix()
    return o


def _signature(paths) -> tuple:
    """Modification time and size of the files something was built from: it is stale when this changes."""
    out = []
    for p in paths:
        try:
            st = Path(p).stat()
            out.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((str(p), None, None))
    return tuple(out)


class _FramePoints:
    """Points of one transfer in both frames. The matching runs either in the target's object frame (a rigid
    object_to_world: the placements are object coordinates) or in the world frame of the camera that was sent
    (otherwise: they are world coordinates)."""

    def __init__(self, object_to_world: np.ndarray, object_frame: bool) -> None:
        self.object_frame = object_frame
        self.o2w = np.asarray(object_to_world, float)
        self.w2o = None if object_frame else np.linalg.inv(self.o2w)

    @staticmethod
    def _apply(T: np.ndarray, x) -> list:
        return (T[:3, :3] @ np.asarray(x, float) + T[:3, 3]).tolist()

    def world(self, x) -> list | None:
        """A placed point in the frame of the camera that was sent."""
        if x is None:
            return None
        return self._apply(self.o2w, x) if self.object_frame else [float(v) for v in x]

    def object(self, x) -> list | None:
        """A placed point in the target's object frame."""
        if x is None:
            return None
        return [float(v) for v in x] if self.object_frame else self._apply(self.w2o, x)

    def object_points(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, float).reshape(-1, 3)
        return P if self.object_frame or not len(P) else P @ self.w2o[:3, :3].T + self.w2o[:3, 3]


@dataclasses.dataclass
class _Reference:
    """A reference as the transfer uses it, with the files it was read from."""

    pm: object  # PartMap
    regions: object  # RegionSet
    web: dict  # the export (partmap.json)
    source: Path  # the capture folder: lifted/, splat.ply, train/
    stamp: dict  # partmap_stamp of pm
    files: list
    signature: tuple


class TransferService:
    """Runs the live transfer pipeline on a headset (or simulated) frame.

    Models load on first use; tests can inject ``extractor`` and ``segmenter`` instead. When the
    target instance is given, every placement is also scored against its annotated parts with the
    same taxonomy as the system evaluation, so live steps are logged like injected ones.

    ``match_config`` and ``dense_config`` are the configurations every run starts from (None = the code
    defaults); the calibration file ``<data>/calibration/transfer.json`` and the canonical decision are
    applied on top of a copy. References, targets and the calibration are cached and read again when the
    files they came from change.
    """

    def __init__(self, data: Path, extractor=None, segmenter=None, match_config=None, dense_config=None) -> None:
        self.data = Path(data)
        self.extractor = extractor
        self.segmenter = segmenter
        self.match_config = match_config
        self.dense_config = dense_config
        self._refs: dict = {}
        self._targets: dict = {}
        self._spots: dict = {}
        self._calib: tuple | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cached inputs
    def _export(self, key: str) -> Path:
        _safe(*str(key).split("/"))
        path = self.data / "instances" / key / "partmap.json"
        if not path.exists():
            raise HTTPException(404, f"no instance {key}")
        return path

    @staticmethod
    def _read_export(path: Path, key: str, load=load_json):
        """An export read with ``load``. One that cannot be read (half written, cut short, not an export) is
        a fault of the data root, not of the request: HTTP 500 that names the file. json's errors are
        ValueErrors, which the endpoint would otherwise answer with a 400."""
        try:
            out = load(path)
            if load is load_json and not (isinstance(out, dict) and isinstance(out.get("parts"), list)):
                raise ValueError("not an exported part map")
            return out
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
            raise HTTPException(500, f"the export of instance {key} cannot be read ({path.as_posix()}): "
                                     f"{type(e).__name__}: {e}. Export the instance again (cwar export).") from e

    def _reference(self, ref: str) -> _Reference:
        """The reference's part map and regions, rebuilt when the export, the lifted map, the splat or the
        list of training views changed (the pooled spot descriptors kept for it are dropped with it).

        A re-lifted or merged part map has other part ids and boxes. An export that names another part map
        than the one in <source>/lifted is refused (HTTP 409): its part ids would be read against the wrong
        table without any error, because every id range starts at 0.
        """
        entry = self._refs.get(ref)
        if entry is not None and _signature(entry.files) == entry.signature:
            return entry
        from ..io.ply import load_gaussians_ply
        from ..lifting.merge import partmap_stamp
        from ..lifting.parts import PartMap
        from ..transfer.regions import reference_regions

        self._refs.pop(ref, None)
        self._spots = {k: v for k, v in self._spots.items() if k[0] != ref}
        export = self._export(ref)
        web = self._read_export(export, ref)
        src = Path(web.get("source") or "")
        if not (src / "lifted" / "partmap.json").exists():
            raise HTTPException(400, f"reference {ref} has no lifted part map with descriptors (source={src})")
        # train/cameras.json stands for the training views, which the pooled spot descriptors are made from
        files = [export, src / "lifted" / "partmap.json", src / "lifted" / "partmap.npz", src / "splat.ply",
                 src / "train" / "cameras.json"]
        signature = _signature(files)  # taken before reading: a file written meanwhile is read again next time
        pm = PartMap.load(src / "lifted")
        stamp = partmap_stamp(pm)
        if web.get("partmap_stamp") is not None and not same_stamp(web["partmap_stamp"], stamp):
            raise HTTPException(409, f"the export of reference {ref} was made from another part map than the one in "
                                     f"{(src / 'lifted').as_posix()} (export: {web['partmap_stamp']}, lifted: {stamp}). "
                                     f"Export the instance again (cwar export).")
        g = load_gaussians_ply(src / "splat.ply")
        entry = _Reference(pm, reference_regions(pm, g.means), web, src, stamp, files, signature)
        self._refs[ref] = entry
        return entry

    def reference(self, ref: str):
        """(part map, reference regions) of an exported reference instance."""
        entry = self._reference(ref)
        return entry.pm, entry.regions

    def target(self, tgt: str):
        """The exported target as a TargetMap, read again when its partmap.json changed."""
        return self._target(tgt)[0]

    def target_scoring(self, tgt: str):
        """(TargetMap, truth): the exported target, and the truth its placements are scored against.

        truth is the capture's own labels (``cwar.evaluation.run.target_truth``: every opaque labelled Gaussian,
        and the unlabelled surface as a tree), the truth the evaluation scores against, when the export's
        "source" folder is still there with the labels the export was made from; None otherwise, and the
        export's points (at most 400 per part) stand in. Both are read again when the export, the splat, the
        labels or object.json change."""
        return self._target(tgt)

    def _target(self, tgt: str):
        hit = self._targets.get(tgt)
        if hit is not None and _signature(hit[0]) == hit[1]:
            return hit[2], hit[3]
        from ..pipeline import GT_PART_FILE
        from ..study.injection import TargetMap

        path = self._export(tgt)
        first = _signature([path])  # taken before reading: a file written meanwhile is read again next time
        tm = self._read_export(path, tgt, TargetMap.load)
        src = Path(tm.web["source"]) if tm.web.get("source") else None
        capture = [] if src is None else [src / "splat.ply", src / GT_PART_FILE, src / "object.json"]
        signature = first + _signature(capture)
        truth = self._capture_truth(tgt, tm, src)
        self._targets[tgt] = ([path, *capture], signature, tm, truth)
        return tm, truth

    @staticmethod
    def _capture_truth(tgt: str, tm, src: Path | None):
        """The capture's full ground truth for a target export, or None when it cannot stand for the export:
        the folder or its labels are gone, the export is not a ground-truth export (``role`` "reference": its part
        ids are a lifted map's, not the labels'), or the labels now name other parts than the export does (the
        capture was annotated again after the export). The response's "truth_points" then says "export sample";
        only labels that cannot be read and labels that name other parts are also logged."""
        if src is None or tm.web.get("role") != "target" or not (src / "splat.ply").exists():
            return None
        from ..evaluation.run import target_truth

        try:
            truth = target_truth(src)[0]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            log.warning("target %s: the labels of its capture %s cannot be read (%s: %s); placements are scored "
                        "against the export's points", tgt, src.as_posix(), type(e).__name__, e)
            return None
        if list(truth.names) != list(tm.names):
            log.warning("target %s: the labels of its capture %s name other parts than its export (%s against %s); "
                        "placements are scored against the export's points. Export the target again (cwar export).",
                        tgt, src.as_posix(), truth.names, tm.names)
            return None
        return truth

    def calibration(self) -> dict:
        """The calibration file of the data root: {"file", "values", "error"}.

        ``<data>/calibration/transfer.json`` is a copy of the calibration.json that the pair evaluation
        writes. It is read again when its modification time or size changes. A file that cannot be read or
        is not a calibration is never applied: values is None and error says why (logged once per file state).
        """
        path = self.data / "calibration" / "transfer.json"
        signature = _signature([path])
        if self._calib is None or self._calib[0] != signature:
            state = {"file": None, "values": None, "error": None}
            if path.exists():
                state["file"] = path.as_posix()
                try:
                    state["values"] = parse_calibration(load_json(path))
                    log.info("transfer calibration read from %s", path)
                except Exception as e:  # noqa: BLE001  a bad calibration file must not take the transfer down
                    state["error"] = f"{type(e).__name__}: {e}"
                    log.warning("calibration file %s is not usable (%s); the code defaults are used", path,
                                state["error"])
            self._calib = (signature, state)
        return self._calib[1]

    def spot_descriptors(self, ref: str, guidance: dict):
        """Pooled descriptors of the guidance anchors' spots on the reference (``transfer.dense``), kept per
        (reference, guidance id, anchors). The first call for a package reads the reference's training views
        and, for a real capture, renders their depth from the splat; after that it is a file next to lifted/."""
        from ..transfer.dense import anchors_key, cached_spot_descriptors

        entry = self._reference(ref)
        gid = str(guidance.get("id") or "guidance")
        # the extractor is part of the key: descriptors of another extractor are not comparable
        ext = self._extractor()
        key = (ref, gid, anchors_key(guidance["anchors"]), json.dumps(ext.info(), sort_keys=True, default=str))
        if key not in self._spots:
            if not (entry.source / "train" / "cameras.json").exists():
                raise HTTPException(400, f"reference {ref} has no training views to pool spot descriptors from "
                                         f"(source={entry.source.as_posix()}); use method parts")
            log.info("spot descriptors of guidance %s on reference %s: loading, or pooling over the training views "
                     "of %s (the first time this takes a while)", gid, ref, entry.source)
            t0 = time.perf_counter()
            self._spots[key] = cached_spot_descriptors(entry.source, guidance["anchors"], ext, key=gid)
            log.info("spot descriptors of guidance %s on reference %s ready in %.1f s", gid, ref,
                     time.perf_counter() - t0)
        return self._spots[key]

    @staticmethod
    def part_overlap(seg_obj: np.ndarray, tm, tpid: int, r: float = 0.02) -> dict:
        """3D placement quality of a matched segment (object-frame points) against the target part.

        purity  = share of segment points whose nearest annotated surface sample (within r) is on the target part
        coverage = share of the target part's samples with a segment point within r
        iou     = purity * coverage / (purity + coverage - purity * coverage)
        Coverage counts occluded samples too, so the IoU is a conservative proxy for the 2D mask IoU of the
        system evaluation (which compares against the visible ground-truth mask).
        """
        from scipy.spatial import cKDTree

        if len(seg_obj) == 0 or tpid is None or not len(tm.points[tpid]):
            return {"placement_purity": None, "placement_coverage": None, "placement_iou": None}
        if not hasattr(tm, "_all_tree"):
            pts = [P for P in tm.points if len(P)]
            tm._all_labels = np.concatenate([np.full(len(P), i) for i, P in enumerate(tm.points) if len(P)])
            tm._all_tree = cKDTree(np.concatenate(pts))
        d, i = tm._all_tree.query(seg_obj, k=1, distance_upper_bound=r)
        ok = np.isfinite(d)
        purity = float((tm._all_labels[i[ok]] == tpid).sum() / len(seg_obj))
        d2, _ = cKDTree(seg_obj).query(tm.points[tpid], k=1, distance_upper_bound=r)
        coverage = float(np.isfinite(d2).mean())
        den = purity + coverage - purity * coverage
        return {"placement_purity": purity, "placement_coverage": coverage,
                "placement_iou": float(purity * coverage / den) if den > 0 else 0.0}

    def _extractor(self):
        if self.extractor is None:
            from ..cli import default_features
            from ..perception.features import build_extractor

            self.extractor = build_extractor(default_features())
        return self.extractor

    def _segmenter(self):
        if self.segmenter is None:
            from ..perception.sam_amg import FastSamAMG

            self.segmenter = FastSamAMG()
        return self.segmenter

    def _models(self):
        return self._extractor(), self._segmenter()

    # ------------------------------------------------------------------ one placement of the response
    @staticmethod
    def placement_record(p, anchor: dict, points: _FramePoints | None = None, tm=None, task: str | None = None,
                         segment: np.ndarray | None = None, tol=None, threshold: float | None = None,
                         truth=None) -> dict:
        """One entry of the response's "placements".

        p is the Placement in the frame the matching ran in; ``points`` turns its positions into "xyz" (the
        frame of the camera that was sent) and "xyz_object" (the target's object frame); None means the two
        are the same frame. "candidates" are in display order (``Placement.display_candidates``): when the
        placement has a position, entry 0 is the placement itself, flagged "placed", so a display can pin its
        marker on entry 0. "confirm_required" is ``Placement.needs_confirmation`` at ``threshold`` (default:
        the default of StudyConfig.confirm_threshold).

        With a target ``tm`` the placement is scored against the right spot of its step (``task`` is the
        guidance package's task; see ``TargetMap.anchor_truth``) with the taxonomy of the evaluation, every
        candidate gets the target part it lies on, and "true_rank" is the rank, in the display order, of the
        first candidate on the target part: 1 exactly when the displayed placement is on it, and null when
        no candidate is on it or nothing was placed in 3D (error class "missing"). All scoring
        keys are present for every placement and null where they do not apply. ``segment`` holds the
        object-frame points of the matched live segment, for the overlap measures.

        ``truth`` is the capture's full ground truth (``TransferService.target_scoring``). With it the part a
        placement or candidate lies on, the error class and the overlap measures are those of the evaluation
        (``cwar.evaluation.run.landed_3d``): every labelled Gaussian counts, and a placement whose nearest
        surface carries no label lands on ``UNLABELLED`` (-1, the web app's "no part") and is "gross", as in
        the evaluation. Without it the export's points stand in (at most 400 per part, so a placement on a
        large part can be taken for one on a small part beside it, or for one off the object); "truth_points"
        says which: "capture" or "export sample". Changed on purpose: the service used the export's points
        always, and named another part or class than the evaluation for 18% of the evaluated placements on the
        two real machines.
        """
        from ..errors.taxonomy import Classification, ErrorClass, Tolerances, classify
        from ..evaluation.run import UNLABELLED, landed_3d

        tol = tol or Tolerances()
        points = points or _FramePoints(np.eye(4), True)
        d = p.to_dict()
        d["xyz"], d["xyz_object"] = points.world(p.xyz), points.object(p.xyz)
        d["confirm_required"] = p.needs_confirmation(confirm_threshold() if threshold is None else threshold)
        cands = p.display_candidates()
        for c in cands:
            c["xyz"], c["xyz_object"] = points.world(c.get("xyz")), points.object(c.get("xyz"))
        d["candidates"] = cands
        if tm is None:
            return d

        def land(x) -> int | None:
            if x is None:
                return None
            x = np.asarray(x, float)
            return tm.landed(x, tol.lookup_m) if truth is None else landed_3d(truth, x, tol.lookup_m)

        landed = land(d["xyz_object"])
        for c in cands:
            # the placement's own entry lies where the placement lies, so that the two can never disagree
            c["part"] = landed if c.get("placed") and d["xyz_object"] is not None else land(c["xyz_object"])
        tpid, right, source = tm.anchor_truth(anchor, task)
        d.update({"target_part": tpid, "truth_source": source, "landed_part": None, "error_class": None,
                  "semantic_kind": None, "geometric_kind": None, "distance_m": None,
                  "true_position": None if right is None else right.tolist(), "placement_iou": None,
                  "placement_purity": None, "placement_coverage": None, "true_rank": None,
                  "truth_points": "export sample" if truth is None else "capture"})
        if tpid is None:
            return d
        if d["xyz_object"] is None:
            # Nothing was placed in 3D, so no display is made and no candidate is offered: there is no rank.
            # (The matcher's list of an unplaced anchor can still hold regions with positions.)
            d["error_class"] = "missing"
            return d
        d["true_rank"] = next((i + 1 for i, c in enumerate(cands) if c["part"] == tpid), None)
        dist = float(np.linalg.norm(np.asarray(d["xyz_object"]) - right))
        if landed == UNLABELLED:
            # on the machine, on a surface nobody labelled: neither the step's part nor a look-alike (as
            # CategoryEval._classify judges it)
            c = Classification(ErrorClass.GROSS, None, dist)
        else:
            c = classify(tpid, landed, dist, tol.correct_m, tm.truth if truth is None else truth, tol.near_mult)
        d.update({"landed_part": landed, "error_class": c.error_class.value, "semantic_kind": c.semantic_kind,
                  "geometric_kind": c.geometric_kind, "distance_m": c.distance,
                  "placement_iou": 1.0 if landed == tpid else 0.0})
        if segment is not None and len(segment):
            if len(segment) > 2000:
                segment = segment[np.random.default_rng(0).choice(len(segment), 2000, replace=False)]
            ov = TransferService.part_overlap(segment, tm if truth is None else truth, tpid)
            if ov["placement_iou"] is not None:
                d.update(ov)
        return d

    # ------------------------------------------------------------------ the transfer
    def run(self, ref: str, guidance: dict, image: np.ndarray, camera, depth: np.ndarray | None,
            target: str | None = None, object_to_world: np.ndarray | None = None, *, method: str | None = None,
            canonical: bool | None = None) -> dict:
        """Place the anchors of a guidance package on one frame of a target: the response of POST /api/transfer.

        object_to_world maps the target's object frame to the world frame of ``camera``. When it is rigid
        (``is_rigid``), or not given (the camera is then taken to be in the object frame already), the camera
        is re-expressed in the object frame and segmentation, matching and placement all run there: up is +Y,
        and with canonical frames the reference and the live frame are one frame. Each placement carries
        "xyz_object" (its own position) and "xyz" (object_to_world applied to it: the frame of the camera that
        was sent). With an object_to_world that is not rigid (a scale or a shear) the matching runs in the
        camera's world frame as it always did, without the canonical alignment ("frame": "world"). This changed
        on purpose: the first version always matched in the camera's frame and never used the canonical frame.
        A matrix whose last row is not (0, 0, 0, 1) is refused (ValueError): it is almost always a pose sent
        row-major, and was taken for a non-rigid one, scored against a meaningless frame.

        The placements are scored against the target's capture labels when its folder is there, else against
        the export's points (``target_scoring``; the response's "truth_points" says which).

        method     "parts" (segments matched to the reference parts), "hybrid" (parts, then dense spot matching
                   for every anchor that got no segment, with the geometric prediction as search prior) or
                   "dense" (spot matching alone; no segmentation, and the matcher's fields of the response are
                   null). None: the environment variable CWAR_TRANSFER_METHOD, else by the kind of the pair
                   (``transfer_method``): "hybrid" on a different model, which a request without a target
                   counts as, and "parts" on the same machine or the same model.
        canonical  None decides from the exports (``canonical_decision``); True and False force it. Ignored by
                   method "dense", which aligns nothing.

        The response says how the method was chosen, so that a log can tell a default from a request:
        "method" is the method that ran, "method_requested" the name the caller gave (null when none),
        "method_source" who chose it ("request", "environment" or "pair_kind") and "method_fallback" is null,
        or one line when hybrid was the default of the pair's kind and could not run, so that the part matcher
        ran instead: the reference's spot descriptors could not be built (no training views, for example), or
        the image has another size than the camera in a request without depth, which only the part matcher
        takes. A step is not failed for a method nobody asked for. Hybrid that was asked for, by the request or
        by the environment variable, is refused as before.

        Raises ValueError for a request that cannot be run (unknown method, sizes that disagree, canonical
        forced on where it cannot apply, an anchor whose part the reference does not have), HTTPException
        409 when the export or the guidance package was made on another part map than the one in lifted/, and
        HTTPException 400 when the reference was lifted with another feature extractor than the one the
        service runs (methods parts and hybrid: one line that says so, before the frame is segmented; method
        dense pools its own spot descriptors with the extractor in use and is not affected).
        """
        from ..errors.taxonomy import Tolerances
        from ..io.cameras import Camera
        from ..transfer.dense import place_dense, place_hybrid
        from ..transfer.matching import FeatureMismatch, as_3d_frame, check_features, match
        from ..transfer.placement import place_anchors
        from ..transfer.regions import live_regions

        # an unknown name is refused before anything is read; a name of blanks is one, as it always was
        method, source = transfer_method(method)
        requested = method if source == SOURCE_REQUEST else None
        if source == SOURCE_PAIR_KIND:
            method = None  # nobody chose: settled below, once the kind of the pair is known
        image = np.asarray(image)
        size = (camera.height, camera.width)
        if depth is not None and np.asarray(depth).shape != size:
            raise ValueError(f"the depth map is {np.asarray(depth).shape}, the camera is {size} (height, width)")
        sizes = f"the image is {image.shape[:2]}, the camera is {size} (height, width)"
        # only the part matcher takes an image of another size than the camera, and only without depth
        if image.shape[:2] != size and (depth is not None or method in ("hybrid", "dense")):
            raise ValueError(sizes)
        o2w = np.eye(4) if object_to_world is None else np.asarray(object_to_world, float)
        if o2w.shape != (4, 4) or not np.isfinite(o2w).all():
            raise ValueError("object_to_world must be a finite 4x4 matrix")
        if np.abs(o2w[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-6:
            # a pose sent row-major has its shift in the last row; taken as it is, its frame would be meaningless
            raise ValueError(f"object_to_world: the last row must be 0 0 0 1 (send the 16 numbers column-major); "
                             f"got {' '.join(f'{v:.9g}' for v in o2w[3])}")
        frame = "object" if is_rigid(o2w) else "world"
        try:
            points = _FramePoints(o2w, frame == "object")
        except np.linalg.LinAlgError as e:
            raise ValueError("object_to_world is singular: no object frame can be derived from it") from e
        # In the object frame the camera sees the same pixels, and every 3D point it yields is an object coordinate.
        cam = camera if frame == "world" else Camera(camera.width, camera.height, camera.fx, camera.fy, camera.cx,
                                                     camera.cy, camera.w2c @ o2w, camera.name)
        anchors = check_anchors(guidance)
        with self._lock:
            entry = self._reference(ref)
            if guidance.get("partmap") is not None and not same_stamp(guidance["partmap"], entry.stamp):
                raise HTTPException(409, f"guidance {guidance.get('id')} was authored on another part map than the one "
                                         f"reference {ref} has now (package: {guidance['partmap']}, lifted: {entry.stamp}). "
                                         f"Author the steps again, or remap them with cwar.lifting.merge.remap_guidance.")
            tm, truth = self.target_scoring(target) if target else (None, None)
            kind = pair_kind(ref, entry.web, target, None if tm is None else tm.web)
            fallback = None  # why hybrid, as the default of the pair's kind, could not run
            if method is None:
                method = DEFAULT_METHOD[kind]
                if method == "hybrid" and image.shape[:2] != size:
                    method, fallback = "parts", sizes
            if method == "dense":
                on, reason = False, REASON_DENSE
            else:
                check_anchors(guidance, len(entry.regions))
                try:  # before the frame is segmented: the part descriptors must be what the extractor gives
                    check_features(entry.pm.descriptors.shape[1], self._extractor(), f"reference {ref} "
                                   f"({(entry.source / 'lifted').as_posix()})", entry.pm.feature, can_choose=False)
                except FeatureMismatch as e:
                    raise HTTPException(400, f"{e}, or use method dense, which needs no part descriptors") from e
                on, reason = canonical_decision(canonical, frame, depth is not None, entry.web,
                                                None if tm is None else tm.web, kind)
            spots = None
            if method != "parts":
                try:
                    spots = self.spot_descriptors(ref, guidance)
                except Exception as e:  # noqa: BLE001  a method nobody asked for must not fail the step
                    if not (method == "hybrid" and source == SOURCE_PAIR_KIND):
                        raise
                    method, fallback = "parts", e.detail if isinstance(e, HTTPException) else f"{type(e).__name__}: {e}"
            if fallback is not None:
                why = " ".join(str(fallback).split())  # one line, whatever the error says (a CUDA error has three)
                fallback = f"hybrid, the default for a {kind} pair, could not run ({why}); parts ran instead"
                log.warning("transfer on reference %s: %s", ref, fallback)
            cal = self.calibration()  # after the method is settled: the calibration is looked up for the method that runs
            mcfg, dcfg, report = calibrated_configs(cal["values"], kind, self.match_config, self.dense_config, method)
            mcfg.canonical_frames = on
            dense = self._extractor().dense(image)
            roi = None if depth is None else np.isfinite(depth) & (depth > 0)
            live = res = None
            if method == "dense":
                pls = place_dense(anchors, spots, dense, cam, depth, roi=roi, cfg=dcfg)
            else:
                labels = self._segmenter()(image)
                live = live_regions(labels, dense, cam, depth, use_3d=depth is not None)
                if depth is not None:
                    live = as_3d_frame(live)  # a frame without segments is still a 3D frame: the canonical model applies
                res = match(entry.regions, live, mcfg)
                pls = place_anchors(anchors, entry.regions, live, res, cam, depth)
                if method == "hybrid":
                    pls = place_hybrid(anchors, pls, spots, dense, cam, depth, roi=roi, cfg=dcfg)
        tol, threshold = Tolerances(), confirm_threshold()
        by_id = {a["id"]: a for a in anchors}
        out = []
        for p in pls:
            segment = None
            if tm is not None and live is not None and p.region >= 0 and live.points3d is not None:
                segment = points.object_points(live.points3d[p.region])
            out.append(self.placement_record(p, by_id[p.anchor_id], points, tm, guidance.get("task"), segment, tol,
                                             threshold, truth))
        matched = res is not None
        calibration = {"file": cal["file"], **report}
        if cal["error"]:
            calibration["error"] = cal["error"]
        return _plain({
            "placements": out, "n_segments": len(live) if live is not None else None,
            "n_inliers": res.n_inliers if matched else None,
            "model": res.model.to_dict() if matched and res.model is not None else None,
            "model_source": res.model_source if matched else None, "support": res.support if matched else None,
            "chance_support": res.chance_support if matched else None,
            "fallback_hit_rate": mcfg.fallback_hit_rate if matched else None,
            "method": method, "method_requested": requested, "method_source": source, "method_fallback": fallback,
            "frame": frame, "canonical": on, "canonical_reason": reason,
            "confirm_threshold": threshold, "calibration": calibration,
            "truth_points": None if tm is None else "export sample" if truth is None else "capture"})


def create_app(data: Path, web_dist: Path | None = None) -> FastAPI:
    data = ensure_dir(Path(data))
    app = FastAPI(title="Confidently Wrong - apparatus API", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    store = SessionStore(data / "sessions")
    hub = Hub(store)
    transfer = TransferService(data)
    app.state.store, app.state.hub, app.state.data, app.state.transfer = store, hub, data, transfer

    # ------------------------------------------------------------------ meta
    @app.get("/api/health")
    def health():
        return {"ok": True, "data": str(data.as_posix()), "time": int(time.time() * 1000)}

    # ------------------------------------------------------------------ instances
    @app.get("/api/instances")
    def instances():
        out = []
        root = data / "instances"
        if root.exists():
            for pm in sorted(root.glob("*/*/partmap.json")):
                js = load_json(pm)
                out.append({"id": f"{pm.parent.parent.name}/{pm.parent.name}", "category": pm.parent.parent.name,
                            "instance": pm.parent.name, "n_parts": len(js.get("parts", [])),
                            "has_splat": (pm.parent / "splat.cwsplat").exists(), "role": js.get("role", "")})
        return out

    def _inst(cat: str, inst: str) -> Path:
        _safe(cat, inst)
        d = data / "instances" / cat / inst
        if not (d / "partmap.json").exists():
            raise HTTPException(404, f"no instance {cat}/{inst}")
        return d

    @app.get("/api/instances/{cat}/{inst}/partmap")
    def partmap(cat: str, inst: str):
        return FileResponse(_inst(cat, inst) / "partmap.json", media_type="application/json")

    @app.get("/api/instances/{cat}/{inst}/splat")
    def splat(cat: str, inst: str):
        p = _inst(cat, inst) / "splat.cwsplat"
        if not p.exists():
            raise HTTPException(404, "no splat")
        return FileResponse(p, media_type="application/octet-stream")

    @app.patch("/api/instances/{cat}/{inst}/parts/{pid}")
    def edit_part(cat: str, inst: str, pid: int, body: dict = Body(...)):
        d = _inst(cat, inst)
        js = load_json(d / "partmap.json")
        part = next((p for p in js["parts"] if p["id"] == pid), None)
        if part is None:
            raise HTTPException(404, f"no part {pid}")
        changed = {k: body[k] for k in ("name", "label", "concept") if k in body}
        part.update(changed)
        dump_json(js, d / "partmap.json", indent=None)
        with open(d / "edits.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time() * 1000), "op": "edit", "part": pid, **changed}) + "\n")
        return part

    @app.post("/api/instances/{cat}/{inst}/merge")
    def merge_parts(cat: str, inst: str, body: dict = Body(...)):
        """Merge parts into `keep` (authoring fix for over-segmentation). Recorded as aliases."""
        d = _inst(cat, inst)
        js = load_json(d / "partmap.json")
        keep, merge = int(body["keep"]), [int(x) for x in body["merge"] if int(x) != int(body["keep"])]
        aliases = js.setdefault("aliases", {})
        for m in merge:
            aliases[str(m)] = keep
            for k, v in list(aliases.items()):
                if v == m:
                    aliases[k] = keep
            js["points"][str(keep)] = js["points"].get(str(keep), []) + js["points"].get(str(m), [])
        ids = {keep, *merge}
        js["edges"] = [e for e in js["edges"] if not ({e[0], e[1]} <= ids)]
        dump_json(js, d / "partmap.json", indent=None)
        with open(d / "edits.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time() * 1000), "op": "merge", "keep": keep, "merge": merge}) + "\n")
        return {"aliases": aliases}

    @app.put("/api/instances/{cat}/{inst}/landmarks")
    def put_landmarks(cat: str, inst: str, body: list = Body(...)):
        d = _inst(cat, inst)
        js = load_json(d / "partmap.json")
        for lm in body:
            if not {"id", "position"} <= set(lm) or len(lm["position"]) != 3:
                raise HTTPException(400, f"bad landmark {lm}")
        js["landmarks"] = body
        dump_json(js, d / "partmap.json", indent=None)
        return {"ok": True, "n": len(body)}

    def _source(cat: str, inst: str) -> Path:
        js = load_json(_inst(cat, inst) / "partmap.json")
        return Path(js.get("source", ""))

    @app.get("/api/instances/{cat}/{inst}/frames")
    def frames(cat: str, inst: str):
        src = _source(cat, inst)
        cams = src / "train" / "cameras.json"
        if not cams.exists():
            return []
        return [{k: c[k] for k in ("name", "width", "height", "fx", "fy", "cx", "cy", "w2c")} for c in load_json(cams)["cameras"]]

    @app.get("/api/instances/{cat}/{inst}/frames/{name}")
    def frame(cat: str, inst: str, name: str):
        _safe(name)
        rgb = _source(cat, inst) / "train" / "rgb"
        for cand in (rgb / name, rgb / f"{name}.png", rgb / f"{name}.jpg"):
            if cand.exists():
                return FileResponse(cand)
        raise HTTPException(404, f"no frame {name}")

    # ------------------------------------------------------------------ guidance
    @app.get("/api/guidance")
    def guidance_list():
        root = data / "guidance"
        return [{"id": p.stem, "title": load_json(p).get("title", ""), "reference": load_json(p).get("reference_instance")}
                for p in sorted(root.glob("*.json"))] if root.exists() else []

    @app.get("/api/guidance/{gid}")
    def guidance_get(gid: str):
        _safe(gid)
        p = data / "guidance" / f"{gid}.json"
        if not p.exists():
            raise HTTPException(404, f"no guidance {gid}")
        return load_json(p)

    @app.put("/api/guidance/{gid}")
    def guidance_put(gid: str, body: dict = Body(...)):
        _safe(gid)
        if body.get("format") != "cw-guidance":
            raise HTTPException(400, "body must be a cw-guidance package")
        for a in body.get("anchors", []):
            if not {"id", "part_id", "offset"} <= set(a):
                raise HTTPException(400, f"anchor missing fields: {a}")
        body["id"] = gid
        body["modified"] = int(time.time() * 1000)
        dump_json(body, data / "guidance" / f"{gid}.json")
        return {"ok": True, "id": gid, "n_anchors": len(body.get("anchors", []))}

    @app.delete("/api/guidance/{gid}")
    def guidance_delete(gid: str):
        _safe(gid)
        p = data / "guidance" / f"{gid}.json"
        if not p.exists():
            raise HTTPException(404, f"no guidance {gid}")
        p.unlink()
        return {"ok": True, "deleted": gid}

    # ------------------------------------------------------------------ studies
    @app.get("/api/studies")
    def studies():
        root = data / "studies"
        out = []
        if root.exists():
            for d in sorted(p for p in root.iterdir() if (p / "study.json").exists()):
                out.append({"id": d.name, "title": load_json(d / "study.json").get("title", ""),
                            "plans": sorted(p.stem for p in (d / "plans").glob("*.json"))})
        return out

    @app.get("/api/studies/{sid}")
    def study(sid: str):
        _safe(sid)
        d = data / "studies" / sid
        if not (d / "study.json").exists():
            raise HTTPException(404, f"no study {sid}")
        rep = load_json(d / "design_report.json") if (d / "design_report.json").exists() else {}
        return {"config": load_json(d / "study.json"), "design": rep}

    @app.get("/api/studies/{sid}/plans/{pid}")
    def plan(sid: str, pid: str):
        _safe(sid, pid)
        p = data / "studies" / sid / "plans" / f"{pid}.json"
        if not p.exists():
            raise HTTPException(404, f"no plan {sid}/{pid}")
        return load_json(p)

    @app.post("/api/studies/{sid}/plans")
    def make_plans_api(sid: str, body: dict = Body(default={})):
        from ..study.design import STUDY1, STUDY2, StudyConfig
        from ..study.plan import load_task, make_plans

        _safe(sid)
        base = {"study1": STUDY1, "study2": STUDY2}.get(sid)
        cfg_path = data / "studies" / sid / "study.json"
        if "config" in body:  # a new study (or a full replacement) defined by the request
            cfg = StudyConfig(**{**body["config"], "id": sid})
        elif cfg_path.exists():
            cfg = StudyConfig(**load_json(cfg_path))
        elif base:
            cfg = StudyConfig(**base.to_dict())
        else:
            raise HTTPException(404, f"unknown study {sid}; send a 'config' to create it")
        for k in ("tasks", "n_participants", "profile", "seed", "steps_per_block", "errors_per_block", "conditions", "technique"):
            if k in body:
                setattr(cfg, k, body[k])
        if not cfg.tasks:
            raise HTTPException(400, "no tasks configured")
        try:
            tasks = [load_task(t, data) for t in cfg.tasks]
        except FileNotFoundError as e:
            raise HTTPException(400, str(e)) from e
        prof = load_json(Path(cfg.profile)) if cfg.profile and Path(cfg.profile).exists() else None
        return make_plans(cfg, tasks, data / "studies" / sid, prof)

    @app.get("/api/profiles")
    def profiles():
        root = data / "profiles"
        return sorted(p.stem for p in root.glob("*.json")) if root.exists() else []

    @app.get("/api/profiles/{name}")
    def profile(name: str):
        _safe(name)
        p = data / "profiles" / f"{name}.json"
        if not p.exists():
            raise HTTPException(404, f"no profile {name}")
        return load_json(p)

    @app.get("/api/instruments")
    def instruments():
        return all_instruments()

    # ------------------------------------------------------------------ sessions
    @app.post("/api/sessions")
    def create_session(body: dict = Body(...)):
        meta = {k: body.get(k) for k in ("study", "participant", "mode", "device", "notes")}
        plan_data = None
        if body.get("study") and body.get("participant"):
            p = data / "studies" / str(body["study"]) / "plans" / f"{body['participant']}.json"
            if p.exists():
                plan_data = load_json(p)
        sid = store.create(meta)
        return {"session": sid, "plan": plan_data}

    @app.get("/api/sessions")
    def sessions():
        return store.list()

    @app.get("/api/sessions/{sid}")
    def session(sid: str, tail: int = 50):
        d = store.path(sid)
        if not (d / "meta.json").exists():
            raise HTTPException(404, f"no session {sid}")
        return {"meta": load_json(d / "meta.json"), "events": store.tail(sid, tail)}

    @app.post("/api/sessions/{sid}/events")
    async def post_events(sid: str, body: dict = Body(...)):
        events = body.get("events", [])
        n = store.append(sid, events)
        await hub.broadcast(sid, {"type": "events", "events": events}, None)
        return {"ok": True, "n": n}

    @app.post("/api/sessions/{sid}/questionnaire")
    async def questionnaire(sid: str, body: dict = Body(...)):
        ev = {"type": "questionnaire", "src": "questionnaire", "instrument": body["instrument"], "block": body.get("block"),
              "responses": body.get("responses", {}), "t": int(time.time() * 1000)}
        ev["scores"] = score(ev["instrument"], ev["responses"])
        store.append(sid, [ev])
        await hub.broadcast(sid, {"type": "events", "events": [ev]}, None)
        return {"ok": True, "scores": ev["scores"]}

    @app.post("/api/sessions/{sid}/exclude")
    def exclude(sid: str, body: dict = Body(default={})):
        d = store.path(sid)
        meta = load_json(d / "meta.json")
        meta["exclude"] = bool(body.get("exclude", True))
        meta["exclude_reason"] = body.get("reason", "")
        dump_json(meta, d / "meta.json")
        return meta

    @app.websocket("/ws/{sid}")
    async def ws_endpoint(ws: WebSocket, sid: str, role: str = "runtime"):
        await ws.accept()
        if not (store.path(sid) / "meta.json").exists():
            await ws.close(code=4404)
            return
        await hub.join(sid, ws, role)
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                typ = msg.get("type")
                if typ == "event":
                    store.append(sid, [msg["event"]])
                elif typ == "events":
                    store.append(sid, msg.get("events", []))
                await hub.broadcast(sid, {**msg, "from": role}, ws)
        except WebSocketDisconnect:
            pass
        except Exception as e:  # noqa: BLE001
            log.warning("websocket %s: %s", sid, e)
        finally:
            await hub.leave(sid, ws)

    # ------------------------------------------------------------------ live transfer
    @app.post("/api/transfer")
    async def run_transfer(image: UploadFile = File(...), camera: str = Form(...), reference: str = Form(...),
                           guidance: str = Form(...), depth: UploadFile | None = File(None), target: str | None = Form(None),
                           object_to_world: str | None = Form(None), method: str | None = Form(None),
                           canonical: str | None = Form(None)):
        """Form fields: image (file), camera (JSON), reference and guidance (ids), depth (file: float32 metres,
        row-major, the camera's size), target (id), object_to_world (JSON: 16 numbers, column-major), method
        ("parts" | "hybrid" | "dense"; default: CWAR_TRANSFER_METHOD, else by the kind of the pair: "hybrid" on
        a different model, "parts" on the same machine or model) and canonical ("auto"
        (default) | "true" / "1" / "on" | "false" / "0" / "off"). A request that cannot be run is a 400."""
        from io import BytesIO

        from PIL import Image

        from ..io.cameras import Camera

        try:
            canon = parse_canonical(canonical)
            img = np.asarray(Image.open(BytesIO(await image.read())).convert("RGB"))
            cam = Camera.from_dict(json.loads(camera))
            dep = None
            if depth is not None:
                raw = await depth.read()
                if len(raw) != 4 * cam.width * cam.height:
                    raise HTTPException(400, f"the depth file has {len(raw)} bytes; the camera ({cam.width} x "
                                             f"{cam.height}) needs {4 * cam.width * cam.height} (float32, row-major, "
                                             f"metres)")
                dep = np.frombuffer(raw, dtype=np.float32).reshape(cam.height, cam.width).copy()
                dep[~np.isfinite(dep) | (dep <= 0)] = np.nan
            o2w = np.asarray(json.loads(object_to_world), float).reshape(4, 4, order="F") if object_to_world else None
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise HTTPException(400, f"bad transfer request: {e}") from e
        _safe(guidance)
        gpath = data / "guidance" / f"{guidance}.json"
        if not gpath.exists():
            raise HTTPException(404, f"no guidance {guidance}")
        call = functools.partial(transfer.run, reference, load_json(gpath), img, cam, dep, target or None, o2w,
                                 method=method or None, canonical=canon)
        try:
            return await asyncio.get_running_loop().run_in_executor(None, call)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    # ------------------------------------------------------------------ static web app
    if web_dist is not None and Path(web_dist).exists():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")
    else:
        @app.get("/")
        def index():
            return JSONResponse({"message": "API running. Build the web app (cd web && npm run build) to serve the UI here."})

    return app
