"""Simulated participants: run session plans through a behavioural model and log the same events the
runtime would. Used to test the processing and analysis code end to end, and to pilot the analysis
before data exists. Every number in ``BehaviorModel`` is an *assumption* chosen to resemble the
hypotheses (H1, H2), not an empirical estimate.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..util import dump_json, ensure_dir
from .instruments import JIAN_REVERSED, TLX_ITEMS


@dataclass
class BehaviorModel:
    base_time_s: float = 14.0
    time_sd_log: float = 0.3
    p_detect: dict = field(default_factory=lambda: {"correct": 0.03, "geo_small": 0.08, "geo_large": 0.55, "geometric": 0.3,
                                                    "semantic": 0.2, "gross": 0.8})
    p_wrong_action: dict = field(default_factory=lambda: {"correct": 0.02, "geo_small": 0.05, "geo_large": 0.25,
                                                          "geometric": 0.15, "semantic": 0.7, "gross": 0.12})
    detect_boost: dict = field(default_factory=lambda: {"plain": 0.0, "confidence": 0.04, "candidates": 0.28, "reference": 0.3,
                                                        "confirm": 0.35})
    time_cost_s: dict = field(default_factory=lambda: {"plain": 0.0, "confidence": 0.3, "candidates": 1.4, "reference": 2.2,
                                                       "confirm": 2.8})
    recovery_mean_s: float = 9.0
    trust_base: float = 5.4
    trust_drop_acted: float = 0.45
    trust_drop_detected: float = 0.15
    tlx_base: float = 30.0
    tlx_per_error: float = 4.0
    sd_speed: float = 0.2
    sd_vigilance: float = 0.6
    sd_trust: float = 0.5


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def simulate_session(plan: dict, out_dir: str | Path, model: BehaviorModel | None = None, seed: int = 0,
                     start_ms: int = 1_800_000_000_000) -> Path:
    m = model or BehaviorModel()
    rng = np.random.default_rng([seed, plan["index"]])
    speed = rng.normal(0, m.sd_speed)
    vigil = rng.normal(0, m.sd_vigilance)
    trust_bias = rng.normal(0, m.sd_trust)
    sid = f"sim-{plan['study']}-{plan['participant']}"
    folder = ensure_dir(Path(out_dir) / sid)
    t = float(start_ms)
    ev: list[dict] = []

    def emit(typ, src="sim", **kw):
        ev.append({"t": int(t), "src": src, "type": typ, "session": sid, **kw})

    emit("session_start", participant=plan["participant"], study=plan["study"], plan=plan["participant"], device="simulated",
         mode="sim")
    emit("registration", transform=np.eye(4).tolist(), rms=0.006, n_landmarks=4)
    emit("questionnaire", src="questionnaire", instrument="demographics", block=None,
         responses={"age": int(rng.integers(19, 40)), "xr_experience": int(rng.integers(1, 6))})
    for blk in plan["blocks"]:
        t += 30_000
        tech = blk["technique"]
        emit("block_start", block=blk["index"], condition=blk["condition"], technique=tech, task=blk["task"])
        acted = detected_n = errors = 0
        for st in blk["steps"]:
            d = st["display"]
            kind = d["kind"]
            t += 2_000
            emit("step_start", src="runtime", block=blk["index"], step=st["index"], step_id=st["step_id"],
                 target_part=d["target_part"], displayed_part=d["displayed_part"], kind=kind, error_class=d["error_class"],
                 semantic_kind=d.get("semantic_kind"), confidence=d["confidence"], confirm_required=st["confirm_required"],
                 offset_m=d["offset_m"])
            t0 = t
            dur = m.base_time_s * math.exp(speed + rng.normal(0, m.time_sd_log)) + m.time_cost_s.get(tech, 0.0) * (
                1.0 if tech != "confirm" else float(st["confirm_required"]))
            is_err = d["error_class"] != "correct"
            boost = m.detect_boost.get(tech, 0.0) if (tech != "confirm" or st["confirm_required"]) else 0.0
            if tech == "confidence":
                boost *= (1.0 - d["confidence"])  # styling only helps when the shown confidence is low
            p_det = _sigmoid(_logit(m.p_detect.get(kind, 0.1)) + vigil) + (boost if is_err else 0.0)
            detected = rng.random() < min(p_det, 0.98)
            p_wrong = m.p_wrong_action.get(kind, 0.05) * (0.35 if detected else 1.0)
            wrong = rng.random() < p_wrong
            # gaze: alternate between label and parts; reference view adds switches
            n_sw = int(rng.poisson(3 + (3 if tech == "reference" else 0) + (2 if tech == "candidates" else 0)))
            ts = sorted(rng.uniform(t0, t0 + dur * 1000, n_sw + 1))
            targets = ["label", f"part:{d['target_part']}"]
            if d["displayed_part"] != d["target_part"]:
                targets.append(f"part:{d['displayed_part']}")
            if tech == "reference":
                targets.append("reference")
            for k, tt in enumerate(ts):
                t = tt
                emit("aoi", src="runtime", aoi=targets[k % len(targets)] if k else "label")
            if tech == "confirm" and st["confirm_required"]:
                t = t0 + 1500
                emit("confirm_shown", src="runtime", block=blk["index"], step=st["index"], rank=1)
                t += 1200
                emit("confirm_response", src="runtime", response="no" if (is_err and detected) else "yes", rank=1)
            t_act = t0 + rng.uniform(0.3, 0.7) * dur * 1000
            t_det = t0 + rng.uniform(0.2, 0.9) * dur * 1000
            if wrong:
                t = t_act
                emit("touch", src="runtime", part=d["displayed_part"] if is_err else -1, hand="right")
                emit("code", src="console", code="wrong_part_action")
            if detected:
                t = t_det
                emit("report", src="runtime" if rng.random() < 0.6 else "console",
                     source="participant" if rng.random() < 0.6 else "experimenter")
            extra = (rng.exponential(m.recovery_mean_s) * 1000) if (is_err and (wrong or detected)) else 0.0
            t = max(t, t0 + dur * 1000) + extra
            if is_err and (wrong or detected):
                emit("code", src="console", code="recovered")
            emit("step_end", src="runtime", block=blk["index"], step=st["index"], by="participant")
            errors += int(is_err)
            acted += int(is_err and wrong)
            detected_n += int(is_err and detected)
        emit("block_end", src="runtime", block=blk["index"])
        t += 20_000
        trust = m.trust_base + trust_bias - m.trust_drop_acted * acted - m.trust_drop_detected * detected_n
        resp = {}
        for i in range(1, 13):
            base = (8 - trust) if i in JIAN_REVERSED else trust
            resp[f"j{i}"] = int(np.clip(round(base + rng.normal(0, 0.7)), 1, 7))
        emit("questionnaire", src="questionnaire", instrument="trust_jian", block=blk["index"], responses=resp)
        tlx = m.tlx_base + m.tlx_per_error * (acted + 0.5 * errors) + 4 * m.time_cost_s.get(tech, 0)
        emit("questionnaire", src="questionnaire", instrument="nasa_tlx", block=blk["index"],
             responses={k: int(np.clip(5 * round((tlx + rng.normal(0, 8)) / 5), 0, 100)) for k, *_ in TLX_ITEMS})
    with open(folder / "events.jsonl", "w", encoding="utf-8") as f:
        for e in ev:
            f.write(json.dumps(e) + "\n")
    dump_json({"session": sid, "participant": plan["participant"], "study": plan["study"], "simulated": True}, folder / "meta.json")
    return folder


def simulate_study(plans_dir: str | Path, sessions_dir: str | Path, model: BehaviorModel | None = None, seed: int = 0) -> int:
    n = 0
    for p in sorted(Path(plans_dir).glob("*.json")):
        with open(p, encoding="utf-8") as f:
            plan = json.load(f)
        simulate_session(plan, sessions_dir, model, seed)
        n += 1
    return n
