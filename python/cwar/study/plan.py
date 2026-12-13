"""Session plans: everything the runtime shows a participant, decided and logged in advance.

A plan lists blocks (condition or technique, task, target instance) and, per step, the instruction,
the true target part, the injected manipulation, the displayed anchor and confidence, the top-k
candidates and whether the confirm-before-proceed prompt fires. Plans are deterministic given the
study seed and participant index, and come with a counterbalancing report.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors.profile import ErrorProfile, default_profile
from ..util import dump_json, ensure_dir, load_json
from .design import StudyConfig
from .injection import KIND_CLASS, TargetMap, feasible_kinds, inject


@dataclass
class Task:
    id: str
    guidance: dict  # cw-guidance package
    target: TargetMap  # physical target instance (ground-truth part map)
    target_instance: str  # "<category>/<instance>"

    @property
    def steps(self) -> list[dict]:
        anchors = {a["id"]: a for a in self.guidance["anchors"]}
        out = []
        for st in self.guidance["steps"]:
            a = anchors[st["anchor"]]
            name = a.get("part_name") or st.get("target_part")
            pid = self.target.part_id(name)
            if pid is None:
                continue  # the target lacks this part (instance variation); the step is dropped
            out.append({"step_id": st["id"], "anchor_id": a["id"], "text": st["text"], "part_name": name,
                        "target_part": pid, "offset": a["offset"], "content": a.get("content", {})})
        return out


def load_task(task_id: str, data_root: str | Path) -> Task:
    """task id = "<guidance id>@<category>/<target instance>"."""
    data_root = Path(data_root)
    gid, inst = task_id.split("@")
    guidance = load_json(data_root / "guidance" / f"{gid}.json")
    target = TargetMap.load(data_root / "instances" / inst / "partmap.json")
    return Task(task_id, guidance, target, inst)


def choose_positions(n_steps: int, n_err: int, first: int, gap: int, rng) -> list[int]:
    """Random step indices for manipulations: not before `first`, at least `gap` correct steps apart."""
    for _ in range(2000):
        pos = sorted(rng.choice(np.arange(first, n_steps), size=n_err, replace=False).tolist()) if n_err else []
        if all(b - a > gap for a, b in zip(pos, pos[1:])):
            return pos
    raise ValueError(f"cannot place {n_err} manipulations in {n_steps} steps with gap {gap}")


def choose_from(eligible: list[int], n_err: int, gap: int, rng) -> list[int]:
    """Random positions among eligible steps, at least `gap` correct steps apart (best effort)."""
    elig = sorted(set(int(i) for i in eligible))
    n_err = min(n_err, len(elig))
    if n_err == 0:
        return []
    for _ in range(2000):
        pos = sorted(rng.choice(elig, size=n_err, replace=False).tolist())
        if all(b - a > gap for a, b in zip(pos, pos[1:])):
            return pos
    out: list[int] = []
    for i in rng.permutation(elig).tolist():
        if all(abs(i - j) > gap for j in out):
            out.append(i)
        if len(out) == n_err:
            break
    return sorted(out)


def mix_counts(mix: dict[str, float], n: int, min_correct_frac: float) -> dict[str, int]:
    """Largest-remainder rounding of an error mix to n steps, keeping a majority of correct steps."""
    classes = ["correct", "geometric", "semantic", "gross"]
    raw = np.array([mix.get(c, 0.0) for c in classes], float)
    raw = raw / raw.sum() * n
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
        cnt[i] += 1
    min_correct = int(np.ceil(min_correct_frac * n))
    while cnt[0] < min_correct:  # take from the largest error class
        j = 1 + int(np.argmax(cnt[1:]))
        cnt[j] -= 1
        cnt[0] += 1
    return dict(zip(classes, cnt.tolist()))


def block_kinds(cfg: StudyConfig, condition: str, steps: list[dict], prof: ErrorProfile, tm: TargetMap, rng) -> list[str]:
    n = len(steps)
    kinds = ["correct"] * n
    if cfg.factor == "anchoring":
        if condition == "correct":
            return kinds
        elig = [i for i in range(cfg.first_error_after, n) if condition in feasible_kinds(steps[i]["target_part"], tm)]
        for p in choose_from(elig, cfg.errors_per_block, cfg.min_gap, rng):
            kinds[p] = condition
        return kinds
    counts = mix_counts(prof.class_mix(), n, cfg.min_correct_frac)
    errs = [c for c in ("semantic", "gross", "geometric") for _ in range(counts[c])]
    taken: list[int] = []
    for e in errs:  # place the most constrained classes first
        elig = [i for i in range(cfg.first_error_after, n) if i not in taken and e in feasible_kinds(steps[i]["target_part"], tm)
                and all(abs(i - j) > cfg.min_gap for j in taken)]
        if not elig:
            elig = [i for i in range(cfg.first_error_after, n) if i not in taken and e in feasible_kinds(steps[i]["target_part"], tm)]
        if elig:
            i = int(rng.choice(elig))
            taken.append(i)
            kinds[i] = e
    return kinds


def make_plan(cfg: StudyConfig, p_index: int, tasks: list[Task], profile: dict | None = None,
              participant_id: str | None = None) -> dict:
    seqs = cfg.sequences()
    order = seqs[p_index % len(seqs)]
    rng = np.random.default_rng([cfg.seed, p_index])
    blocks = []
    for b, cond_idx in enumerate(order):
        condition = cfg.conditions[cond_idx]
        task = tasks[(b + p_index) % len(tasks)]
        prof = ErrorProfile(profile or default_profile(), category=task.guidance.get("category"))
        steps = task.steps[: cfg.steps_per_block]
        technique = condition if cfg.factor == "technique" else cfg.technique
        if condition == "live":
            # the live pipeline places every anchor at run time (POST /api/transfer); nothing is injected
            blocks.append({"index": b, "condition": condition, "technique": technique, "task": task.id, "source": "live",
                           "target_instance": task.target_instance, "reference_instance": task.guidance.get("reference_instance"),
                           "guidance": task.guidance["id"],
                           "steps": [{"index": i, **{key: st[key] for key in ("step_id", "anchor_id", "text", "part_name", "target_part")},
                                      "display": None, "live": True, "confirm_required": False} for i, st in enumerate(steps)],
                           "questionnaires": cfg.questionnaires.get("after_block", [])})
            continue
        kinds = block_kinds(cfg, condition, steps, prof, task.target, rng)
        # stratified confidences per class within the block
        by_class: dict[str, list[int]] = {}
        for i, k in enumerate(kinds):
            by_class.setdefault(KIND_CLASS[k], []).append(i)
        conf = np.zeros(len(kinds))
        for c, idx in by_class.items():
            conf[idx] = prof.sample_confidence(c, len(idx), rng)
        plan_steps = []
        for i, (st, k) in enumerate(zip(steps, kinds)):
            disp = inject(k, st["target_part"], st["offset"], task.target, prof, rng, float(conf[i]), topk=cfg.topk,
                          levels=cfg.geometric_levels)
            plan_steps.append({"index": i, **{key: st[key] for key in ("step_id", "anchor_id", "text", "part_name", "target_part")},
                               "display": disp,
                               "confirm_required": bool(technique == "confirm" and disp["confidence"] < cfg.confirm_threshold)})
        blocks.append({"index": b, "condition": condition, "technique": technique, "task": task.id,
                       "target_instance": task.target_instance, "reference_instance": task.guidance.get("reference_instance"),
                       "guidance": task.guidance["id"], "steps": plan_steps,
                       "questionnaires": cfg.questionnaires.get("after_block", [])})
    return {"format": "cw-session-plan", "version": 1, "study": cfg.id, "factor": cfg.factor,
            "participant": participant_id or f"P{p_index + 1:02d}", "index": p_index, "sequence": order,
            "seed": cfg.seed, "profile": (profile or default_profile()).get("method"),
            "questionnaires": {k: v for k, v in cfg.questionnaires.items() if k != "after_block"}, "blocks": blocks}


def make_plans(cfg: StudyConfig, tasks: list[Task], out_dir: str | Path, profile: dict | None = None) -> dict:
    out = ensure_dir(Path(out_dir) / "plans")
    plans = [make_plan(cfg, i, tasks, profile) for i in range(cfg.n_participants)]
    for pl in plans:
        dump_json(pl, out / f"{pl['participant']}.json")
    dump_json(cfg.to_dict(), Path(out_dir) / "study.json")
    rows = []
    for pl in plans:
        for blk in pl["blocks"]:
            kinds = Counter(s["display"]["kind"] if s["display"] else "live" for s in blk["steps"])
            rows.append({"participant": pl["participant"], "block": blk["index"], "condition": blk["condition"],
                         "technique": blk["technique"], "task": blk["task"], "n_steps": len(blk["steps"]),
                         **{f"n_{k}": kinds.get(k, 0) for k in ("correct", "geo_small", "geo_large", "geometric", "semantic", "gross", "live")},
                         "n_confirm": sum(s["confirm_required"] for s in blk["steps"])})
    with open(Path(out_dir) / "counterbalancing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    pairing = Counter((r["condition"], r["task"]) for r in rows)
    position = Counter((r["condition"], r["block"]) for r in rows)
    report = {"warnings": cfg.balance_warnings(), "n_plans": len(plans),
              "condition_by_position": {f"{c}@{b}": n for (c, b), n in sorted(position.items())},
              "condition_by_task": {f"{c}|{t}": n for (c, t), n in sorted(pairing.items())}}
    dump_json(report, Path(out_dir) / "design_report.json")
    return report
