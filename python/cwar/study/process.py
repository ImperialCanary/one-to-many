"""Telemetry -> analysis tables (one row per step; one row per block of questionnaire scores).

Event log
---------
``data/sessions/<session>/events.jsonl``, one JSON object per line, appended by the server from the
runtime, the experimenter console and the questionnaire page. Common fields: ``t`` (ms since epoch,
clock of the sending device), ``src`` ("runtime" | "console" | "questionnaire" | "sim"), ``type``.

    session_start   participant, study, plan, device, mode
    registration    transform (4x4 object->world), rms (m), n_landmarks
    block_start     block, condition, technique, task
    step_start      block, step, step_id, target_part, displayed_part, kind, error_class, confidence,
                    confirm_required; scored (baked plans, scripts/real/build_plan.py); a live step adds live,
                    source, scored_by, truth_source and the transfer's own fields (docs/studies.md)
    aoi             aoi: "label" | "reference" | "panel" | "part:<id>" | "none"  (head-gaze target changed)
    touch           part (id under the index fingertip, -1 = none), hand
    report          source: "participant" (in-headset button) | "experimenter" (verbal report coded)
    code            code: "wrong_part_action" | "noticed_error" | "recovered" | "note", text
    confirm_shown   block, step, rank (1 = first candidate)
    confirm_response response: "yes" | "no", rank
    step_end        block, step, by: "participant" | "experimenter"
    block_end       block
    questionnaire   instrument, block (or null), responses {item: value}
    pose            head [x,y,z,qx,qy,qz,qw], left/right fingertip [x,y,z] (sampled, not used here)

Measures (per step)
-------------------
step_time          step_end - step_start (s)
wrong_part_action  experimenter coded an action on the wrong part (primary measure)
wrong_touch        automatic: fingertip dwelled on a part other than the target
detected           participant reported a problem or the experimenter coded a noticed error
detection_latency  first detection - step_start (s)
recovery_time      error steps with a wrong action or a detection: step_end - first of the two (s)
false_alarm        detection on a correct step
aoi_switches       transitions between distinct gaze targets, ignoring blips < 150 ms
dwell_*            seconds of head gaze on label / target part / displayed (wrong) part / reference view / other parts
confirm_*          prompts shown, accepted ("yes" to the first candidate), overridden ("no")

Steps that are not scored
-------------------------
A step is unscored when nobody knew where its anchor truly was, so its error class means nothing: a baked
plan's step with ``scored`` false or kind "unscored", or a live step shown with ``scored_by`` null (logged
as error class "correct"). A live step is aborted when the pipeline never ran on it: ``source`` "no-frame"
or "error" (logged as "missing"; the participant was told that nothing could be placed). Their rows have
error_class "unscored" or "aborted", and is_error, detected, detection_latency, recovery_time, false_alarm and
placement_iou empty, so that the analysis counts them neither as correct nor as error steps; they are not in
the block's n_errors. A live step on which the pipeline ran and placed nothing (``source`` "none") stays a
"missing" error. Logs written before these fields existed are read as before.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


from ..util import ensure_dir, load_json
from .instruments import score

STEP_FIELDS = [
    "session", "participant", "study", "block", "condition", "technique", "task", "step", "step_id", "kind",
    "error_class", "is_error", "semantic_kind", "target_part", "displayed_part", "confidence", "confirm_required",
    "offset_m", "placement_iou", "step_time", "wrong_part_action", "wrong_touch", "detected", "detection_latency",
    "recovery_time", "false_alarm", "aoi_switches", "dwell_label", "dwell_target", "dwell_displayed",
    "dwell_reference", "dwell_other", "confirm_shown", "confirm_accepted", "confirm_overridden",
]
BLOCK_FIELDS = ["session", "participant", "study", "block", "condition", "technique", "task", "n_errors",
                "n_errors_acted", "tlx_raw", "tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance",
                "tlx_effort", "tlx_frustration", "trust", "distrust_raw", "familiarity"]


def load_events(path: str | Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            ev["_i"] = i
            out.append(ev)
    out.sort(key=lambda e: (e.get("t", 0), e["_i"]))
    return out


def _aoi_stats(aois: list[tuple[float, str]], t0: float, t1: float, target: int, displayed: int,
               min_dwell_ms: float = 150.0) -> dict:
    """Switch count and dwell per gaze-target category inside [t0, t1]."""
    seq = []
    cur = None
    for t, a in aois:
        if t <= t0:
            cur = a
            continue
        if t >= t1:
            break
        seq.append((t, a))
    timeline = [(t0, cur or "none")] + seq + [(t1, None)]
    dwell = {"label": 0.0, "target": 0.0, "displayed": 0.0, "reference": 0.0, "other": 0.0}
    visits = []
    for (ta, a), (tb, _) in zip(timeline, timeline[1:]):
        d = (tb - ta) / 1000.0
        cat = _aoi_category(a, target, displayed)
        if cat in dwell:
            dwell[cat] += d
        if cat != "none" and (tb - ta) >= min_dwell_ms:
            if not visits or visits[-1] != cat:
                visits.append(cat)
    return {"aoi_switches": max(0, len(visits) - 1), **{f"dwell_{k}": v for k, v in dwell.items()}}


def _aoi_category(a: str | None, target: int, displayed: int) -> str:
    if not a or a == "none" or a == "panel":
        return "none"
    if a in ("label", "reference"):
        return a
    if a.startswith("part:"):
        pid = int(a.split(":")[1])
        if pid == target:
            return "target"
        if pid == displayed:
            return "displayed"
        return "other"
    return "none"


def process_session(events: list[dict], session: str = "") -> tuple[list[dict], list[dict], dict]:
    meta = next((e for e in events if e["type"] == "session_start"), {})
    participant, study = meta.get("participant", ""), meta.get("study", "")
    aois = [(e["t"], e["aoi"]) for e in events if e["type"] == "aoi"]
    blocks: dict[int, dict] = {}
    trials, open_step = [], None
    window: list[dict] = []
    for e in events:
        typ = e["type"]
        if typ == "block_start":
            blocks[e["block"]] = {"condition": e.get("condition"), "technique": e.get("technique"), "task": e.get("task"),
                                  "n_errors": 0, "n_errors_acted": 0}
        elif typ == "step_start":
            open_step, window = e, []
        elif typ == "step_end" and open_step is not None and e.get("step") == open_step.get("step") \
                and e.get("block") == open_step.get("block"):
            trials.append(_step_row(open_step, e, window, aois, blocks.get(open_step["block"], {}), session, participant, study))
            b = blocks.get(open_step["block"])
            if b is not None and trials[-1]["is_error"] == 1:  # None: an unscored or aborted step (step_status)
                b["n_errors"] += 1
                b["n_errors_acted"] += int(trials[-1]["wrong_part_action"])
            open_step = None
        elif open_step is not None:
            window.append(e)
    rows = []
    for e in events:
        if e["type"] != "questionnaire" or e.get("block") is None:
            continue
        b = e["block"]
        info = blocks.get(b, {})
        row = next((r for r in rows if r["block"] == b), None)
        if row is None:
            row = {k: "" for k in BLOCK_FIELDS}
            row.update({"session": session, "participant": participant, "study": study, "block": b,
                        "condition": info.get("condition"), "technique": info.get("technique"), "task": info.get("task"),
                        "n_errors": info.get("n_errors", 0), "n_errors_acted": info.get("n_errors_acted", 0)})
            rows.append(row)
        for k, v in score(e["instrument"], e.get("responses", {})).items():
            if k in row:
                row[k] = v
    times = [e["t"] for e in events if "t" in e]
    reg = next((e for e in reversed(events) if e["type"] == "registration"), {})
    sess = {"session": session, "participant": participant, "study": study, "device": meta.get("device"),
            "mode": meta.get("mode"), "n_steps": len(trials), "duration_min": (max(times) - min(times)) / 60000 if times else 0,
            "registration_rms_m": reg.get("rms")}
    return trials, rows, sess


def step_status(st: dict) -> str | None:
    """'aborted' or 'unscored' for a step_start that must count neither as correct nor as an error, else None."""
    live = bool(st.get("live"))
    if live and st.get("source") in ("no-frame", "error"):
        return "aborted"
    if st.get("scored") is False or st.get("kind") == "unscored":
        return "unscored"
    # shown, but the server had no truth: the runtime logs the display's 'correct' with scored_by null. A step on
    # which nothing was placed is logged 'missing' and stays an error; older logs have no scored_by at all.
    if live and "scored_by" in st and st["scored_by"] is None and st.get("error_class", "correct") == "correct":
        return "unscored"
    return None


def _step_row(st: dict, end: dict, window: list[dict], aois, block: dict, session, participant, study) -> dict:
    t0, t1 = st["t"], end["t"]
    target, displayed = st.get("target_part"), st.get("displayed_part")
    status = step_status(st)
    scored = status is None
    cls = status or st.get("error_class", "correct")
    is_error = scored and cls != "correct"
    codes = [e for e in window if e["type"] == "code"]
    reports = [e for e in window if e["type"] == "report"]
    touches = [e for e in window if e["type"] == "touch" and e.get("part", -1) not in (-1, None)]
    t_wrong_code = min((e["t"] for e in codes if e.get("code") == "wrong_part_action"), default=None)
    t_wrong_touch = min((e["t"] for e in touches if e["part"] != target), default=None)
    t_detect = min([e["t"] for e in reports] + [e["t"] for e in codes if e.get("code") == "noticed_error"], default=None)
    t_first = min([t for t in (t_wrong_code, t_detect) if t is not None], default=None)
    conf_shown = [e for e in window if e["type"] == "confirm_shown"]
    conf_resp = [e for e in window if e["type"] == "confirm_response"]
    row = {
        "session": session, "participant": participant, "study": study, "block": st["block"],
        "condition": block.get("condition"), "technique": block.get("technique"), "task": block.get("task"),
        "step": st["step"], "step_id": st.get("step_id"), "kind": st.get("kind"), "error_class": cls,
        "is_error": int(is_error) if scored else None, "semantic_kind": st.get("semantic_kind") or "", "target_part": target,
        "displayed_part": displayed, "confidence": st.get("confidence"), "confirm_required": int(bool(st.get("confirm_required"))),
        "offset_m": st.get("offset_m"),
        "placement_iou": st.get("placement_iou", 1.0 if displayed == target else 0.0) if scored else None,
        "step_time": (t1 - t0) / 1000.0, "wrong_part_action": int(t_wrong_code is not None),
        "wrong_touch": int(t_wrong_touch is not None),
        "detected": int(t_detect is not None and is_error) if scored else None,
        "detection_latency": (t_detect - t0) / 1000.0 if (t_detect is not None and is_error) else "",
        "recovery_time": (t1 - t_first) / 1000.0 if (is_error and t_first is not None) else "",
        "false_alarm": int(t_detect is not None and not is_error) if scored else None,
        "confirm_shown": len(conf_shown), "confirm_accepted": int(any(e.get("response") == "yes" and e.get("rank", 1) == 1 for e in conf_resp)),
        "confirm_overridden": int(any(e.get("response") == "no" for e in conf_resp)),
    }
    row.update(_aoi_stats(aois, t0, t1, target, displayed))
    return row


def _write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def process_sessions(sessions_dir: str | Path, out_dir: str | Path, study: str | None = None) -> dict:
    """Process every session folder (optionally only one study) into trials.csv, blocks.csv, sessions.csv."""
    out = ensure_dir(out_dir)
    trials, blocks, sess = [], [], []
    for d in sorted(Path(sessions_dir).iterdir()):
        ev = d / "events.jsonl"
        if not ev.exists():
            continue
        events = load_events(ev)
        meta = next((e for e in events if e["type"] == "session_start"), {})
        if study and meta.get("study") != study:
            continue
        if (d / "meta.json").exists() and load_json(d / "meta.json").get("exclude"):
            continue
        t, b, s = process_session(events, d.name)
        trials += t
        blocks += b
        sess.append(s)
    _write(out / "trials.csv", trials, STEP_FIELDS)
    _write(out / "blocks.csv", blocks, BLOCK_FIELDS)
    _write(out / "sessions.csv", sess, list(sess[0].keys()) if sess else ["session"])
    return {"n_sessions": len(sess), "n_trials": len(trials), "n_blocks": len(blocks)}


