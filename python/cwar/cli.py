"""Command-line interface: ``python -m cwar <command>`` (or ``cwar <command>`` once installed).

    synth         generate procedural capture data (reference + target instances)
    capture       phone video -> sharp frames, COLMAP model, coverage report  (Section 5.1)
    lift        lift masks/features onto a splat -> part map              (Section 5.1)
    consistency   view-consistency check of a lifted part map              (Section 5.1)
    author        guidance package for a synthetic reference                (Section 5.2)
    export        runtime assets (cwsplat + part map) for the WebXR app     (Sections 5.2, 5.4)
    eval          system evaluation + error profiles                        (Section 7, C1)
    profile       write the literature-default error profile
    plan          counterbalanced session plans with injected errors        (Sections 5.5, 6)
    simulate      simulated participants for a set of plans
    process       telemetry -> trials.csv / blocks.csv                       (Section 6)
    analyze       statistics, figures and reports                           (Section 6, month 11)
    models        download DINOv2-small and SAM ViT-B weights into ./models
    serve         API + WebXR runtime + experimenter console
    demo          everything above on synthetic data
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from .util import REPO_ROOT, dump_json, ensure_dir, load_json, log, models_dir, setup_logging

CATEGORIES = ["bicycle", "espresso", "cabinet"]


def _res(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def cmd_synth(a) -> None:
    from .synth.dataset import generate_category

    for cat in a.categories.split(","):
        generate_category(cat, a.out, n_targets=a.targets, seed=a.seed, n_train=a.train, n_test=a.test, n_live=a.live,
                          res=_res(a.res), detail=a.detail, device=a.device)


def cmd_capture(a) -> None:
    from .capture.process import process_joint, process_video

    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())
    if a.joint:
        reports = [process_joint(a.joint, a.inputs, a.out, window_s=a.window, run="sfm" in stages)]
    else:
        reports = [process_video(v, a.out, window_s=a.window, stages=stages, focal=a.focal) for v in a.inputs]
    for rep in reports:
        if "alignments" in rep:
            for r in rep["alignments"]:
                print(f"{rep['name']}: {r['clip']} -> {r['reference']}: "
                      + (f"{r['inliers']}/{r['links']} links agree, {r.get('inliers_on_object', '?')} on the object"
                         if r.get("aligned") else f"not placed ({r.get('reason')})"))
            continue
        s = rep.get("sfm") or {}
        main = (s.get("models") or [{}])[0]
        print(f"{rep.get('name', '?')}: {main.get('registered', 0)}/{s.get('images', 0)} frames registered, "
              f"{main.get('mean_reproj_px', '-')} px, {len(s.get('models') or [])} model(s)")


def default_features() -> str:
    return "dinov2" if (models_dir() / "dinov2-small" / "model.safetensors").exists() else "handcrafted"


def cmd_lift(a) -> None:
    from .lifting.lift import LiftConfig
    from .pipeline import lift_instance

    pm = lift_instance(a.instance, masks=a.masks, features=a.features or default_features(), device=a.device,
                       cfg=LiftConfig(association=a.assoc), out_dir=a.out)
    print(json.dumps({"parts": pm.n_parts, **pm.meta.get("lifting", {}), "gt_eval": {k: v for k, v in pm.meta.get("gt_eval", {}).items()
                                                                                      if k != "per_part_best_iou"}}, indent=2))


def cmd_consistency(a) -> None:
    from .lifting.consistency import check_instance

    rep = check_instance(a.instance, masks=a.masks, features=None if a.no_features else (a.features or default_features()),
                         split=a.split, device=a.device)
    print(json.dumps({k: v for k, v in rep.items() if k != "parts"}, indent=2))


def cmd_author(a) -> None:
    from .pipeline import author_guidance

    pkg = author_guidance(a.instance, out=a.out)
    print(f"guidance {pkg['id']}: {len(pkg['anchors'])} anchors -> {a.out or Path(a.instance) / 'guidance.json'}")


def cmd_export(a) -> None:
    from .pipeline import export_web

    web = export_web(a.instance, a.out, use_gt_parts=a.gt)
    print(f"exported {len(web['parts'])} parts -> {a.out}")


def cmd_eval(a) -> None:
    from .errors.taxonomy import Tolerances
    from .evaluation.run import ALL_METHODS, EvalConfig, evaluate

    cfg = EvalConfig(methods=tuple(a.methods.split(",")) if a.methods else ALL_METHODS, masks=a.masks,
                     features=a.features or default_features(), use_depth=not a.no_depth, max_frames=a.frames,
                     calibrate=not a.no_calibrate, device=a.device, tolerances=Tolerances(correct_m=a.tolerance))
    s = evaluate(a.root, a.categories.split(","), a.out, cfg)
    print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))
    _ = s


def cmd_profile(a) -> None:
    from .errors.profile import default_profile

    dump_json(default_profile(), a.out)
    print(f"wrote {a.out}")


def _study_config(name_or_path: str):
    from .study.design import STUDY1, STUDY2, StudyConfig

    if name_or_path == "study1":
        return StudyConfig(**STUDY1.to_dict())
    if name_or_path == "study2":
        return StudyConfig(**STUDY2.to_dict())
    return StudyConfig.load(name_or_path)


def cmd_plan(a) -> None:
    from .study.plan import load_task, make_plans

    cfg = _study_config(a.study)
    if a.tasks:
        cfg.tasks = a.tasks.split(",")
    if a.participants:
        cfg.n_participants = a.participants
    if a.profile:
        cfg.profile = a.profile
    data = Path(a.data)
    tasks = [load_task(t, data) for t in cfg.tasks]
    profile = load_json(cfg.profile) if cfg.profile else None
    rep = make_plans(cfg, tasks, data / "studies" / cfg.id, profile)
    for w in rep["warnings"]:
        print("WARNING:", w)
    print(f"{rep['n_plans']} plans -> {data / 'studies' / cfg.id / 'plans'}")


def cmd_simulate(a) -> None:
    from .study.simulate import simulate_study

    n = simulate_study(a.plans, a.sessions, seed=a.seed)
    print(f"simulated {n} sessions -> {a.sessions}")


def cmd_process(a) -> None:
    from .study.process import process_sessions

    print(json.dumps(process_sessions(a.sessions, a.out, a.study), indent=2))


def cmd_analyze(a) -> None:
    from .study.analysis import analyze

    analyze(a.results, a.study, a.eval_records)
    print((Path(a.results) / f"{a.study}_report.md").read_text(encoding="utf-8"))


def cmd_models(a) -> None:
    """Download model weights as plain files into models_dir() (no symlinked HF cache, which Windows may block)."""
    from huggingface_hub import snapshot_download

    for repo in a.repos.split(","):
        dest = models_dir() / repo.split("/")[-1]
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"], local_dir=str(dest))
        print(f"{repo} -> {dest}")


def cmd_serve(a) -> None:
    import uvicorn

    from .server.app import create_app

    app = create_app(Path(a.data), web_dist=Path(a.web) if a.web else None)
    kw = {}
    if a.ssl_certfile:
        kw = {"ssl_certfile": a.ssl_certfile, "ssl_keyfile": a.ssl_keyfile}
    print(f"serving {a.data} on {'https' if kw else 'http'}://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", **kw)


def cmd_demo(a) -> None:
    """Run the whole proposal on procedural objects: data -> parts -> guidance -> transfer evaluation ->
    error profile -> calibrated study plans -> simulated sessions -> processed tables -> analysis."""
    from .errors.profile import default_profile
    from .evaluation.run import EvalConfig, evaluate
    from .lifting.consistency import check_instance
    from .pipeline import author_guidance, export_web, lift_instance
    from .study.analysis import analyze
    from .study.design import STUDY1, STUDY2, StudyConfig
    from .study.plan import load_task, make_plans
    from .study.process import process_sessions
    from .study.simulate import simulate_study
    from .synth.categories import TASKS
    from .synth.dataset import generate_category

    t0 = time.time()
    data = ensure_dir(a.data)
    synth = data / "synth"
    cats = a.categories.split(",")
    feats = a.features or default_features()
    fast = a.fast
    for cat in cats:
        if not (synth / cat / "ref" / "object.json").exists() or a.regenerate:
            generate_category(cat, synth, n_targets=2, seed=a.seed, n_train=24 if fast else 48, n_test=4 if fast else 8,
                              n_live=6 if fast else 30, res=(320, 240) if fast else (640, 480), detail=0.6 if fast else 1.0,
                              device=a.device)
        log.info("[%.0fs] %s: data ready", time.time() - t0, cat)
        ref = synth / cat / "ref"
        lift_instance(ref, masks=a.masks, features=feats, device=a.device)
        check_instance(ref, masks=a.masks, features=None if fast else feats, device=a.device)
        pkg = author_guidance(ref)
        dump_json(pkg, data / "guidance" / f"{pkg['id']}.json")
        export_web(ref, data / "instances" / cat / "ref")
        for t in sorted(p for p in (synth / cat).glob("t*")):
            export_web(t, data / "instances" / cat / t.name, use_gt_parts=True)
        log.info("[%.0fs] %s: lifted, authored, exported", time.time() - t0, cat)
    res_dir = ensure_dir(data / "results")
    evaluate(synth, cats, res_dir / "eval", EvalConfig(masks=a.masks, features=feats, max_frames=6 if fast else None,
                                                     device=a.device))
    dump_json(default_profile(), data / "profiles" / "default.json")
    shutil.copy(res_dir / "eval" / "profile_full.json", data / "profiles" / "pipeline.json")
    log.info("[%.0fs] evaluation and profiles done", time.time() - t0)
    tasks = [f"{TASKS[c]['id']}@{c}/t{k}" for k in (1, 2) for c in cats]
    for base, n in ((STUDY1, 20 if not fast else 10), (STUDY2, 20 if not fast else 10)):
        cfg = StudyConfig(**base.to_dict())
        cfg.tasks = tasks
        cfg.n_participants = n
        cfg.profile = str((data / "profiles" / "pipeline.json").as_posix())
        rep = make_plans(cfg, [load_task(t, data) for t in tasks], data / "studies" / cfg.id, load_json(cfg.profile))
        sess = data / "sessions_sim"
        simulate_study(data / "studies" / cfg.id / "plans", sess, seed=a.seed)
        process_sessions(sess, res_dir / cfg.id, cfg.id)
        analyze(res_dir / cfg.id, cfg.id, res_dir / "eval" / "records.jsonl")
        for w in rep["warnings"]:
            log.info("%s: %s", cfg.id, w)
    log.info("[%.0fs] demo complete: %s", time.time() - t0, data)
    print((res_dir / "eval" / "summary.md").read_text(encoding="utf-8"))
    print(f"Results in {res_dir}. Start the apparatus with:  python -m cwar serve --data {data}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cwar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate procedural capture data")
    s.add_argument("--categories", default=",".join(CATEGORIES))
    s.add_argument("--out", default="data/synth")
    s.add_argument("--targets", type=int, default=2)
    s.add_argument("--train", type=int, default=48)
    s.add_argument("--test", type=int, default=8)
    s.add_argument("--live", type=int, default=30)
    s.add_argument("--res", default="640x480")
    s.add_argument("--detail", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("capture", help="phone video -> sharp frames, COLMAP model and coverage report")
    s.add_argument("inputs", nargs="+", help="videos; with --joint, folders written by earlier capture runs")
    s.add_argument("--out", default="captures")
    s.add_argument("--window", type=float, default=0.5, help="keep the sharpest frame in every window of this many seconds")
    s.add_argument("--stages", default="meta,frames,sfm,report",
                   help="subset of meta,frames,sfm,analyse,report; 'analyse' re-reads the saved COLMAP model instead of re-running it")
    s.add_argument("--joint", metavar="NAME", default=None,
                   help="place the given capture folders in the frame of the one that goes around the object, under NAME")
    s.add_argument("--focal", type=float, default=None,
                   help="fix the focal length in pixels, e.g. from a scan filmed with the same phone and zoom (step videos barely constrain it)")
    s.set_defaults(fn=cmd_capture)

    s = sub.add_parser("lift", help="lift masks/features onto a splat")
    s.add_argument("instance")
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None, help="dinov2 | handcrafted (default: dinov2 if weights are present)")
    s.add_argument("--assoc", default="greedy", choices=["greedy", "masks"])
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_lift)

    s = sub.add_parser("consistency", help="view-consistency check of a lifted part map")
    s.add_argument("instance")
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None)
    s.add_argument("--no-features", action="store_true")
    s.add_argument("--split", default="test")
    s.set_defaults(fn=cmd_consistency)

    s = sub.add_parser("author", help="guidance package for a synthetic reference")
    s.add_argument("instance")
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_author)

    s = sub.add_parser("export", help="runtime assets for an instance")
    s.add_argument("instance")
    s.add_argument("--out", required=True)
    s.add_argument("--gt", action="store_true", help="use the annotated ground-truth parts (target instances)")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("eval", help="system evaluation and error profiles")
    s.add_argument("--root", default="data/synth")
    s.add_argument("--categories", default=",".join(CATEGORIES))
    s.add_argument("--out", default="data/results/eval")
    s.add_argument("--methods", default=None)
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None)
    s.add_argument("--frames", type=int, default=None)
    s.add_argument("--tolerance", type=float, default=0.03, help="correct-placement tolerance in metres")
    s.add_argument("--no-depth", action="store_true")
    s.add_argument("--no-calibrate", action="store_true")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("profile", help="write the literature-default error profile")
    s.add_argument("--out", default="data/profiles/default.json")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("plan", help="counterbalanced session plans")
    s.add_argument("--study", default="study1", help="study1 | study2 | path to a study config JSON")
    s.add_argument("--data", default="data")
    s.add_argument("--tasks", default=None, help="comma-separated <guidance id>@<category>/<target instance>")
    s.add_argument("--participants", type=int, default=None)
    s.add_argument("--profile", default=None)
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("simulate", help="simulated participants")
    s.add_argument("--plans", required=True)
    s.add_argument("--sessions", default="data/sessions_sim")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("process", help="telemetry -> analysis tables")
    s.add_argument("--sessions", default="data/sessions")
    s.add_argument("--study", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_process)

    s = sub.add_parser("analyze", help="statistics, figures, report")
    s.add_argument("--results", required=True)
    s.add_argument("--study", required=True, choices=["study1", "study2"])
    s.add_argument("--eval-records", default=None)
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("models", help="download DINOv2 and SAM weights into ./models")
    s.add_argument("--repos", default="facebook/dinov2-small,facebook/sam-vit-base")
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("serve", help="API + WebXR runtime + experimenter console")
    s.add_argument("--data", default="data")
    s.add_argument("--web", default=str(REPO_ROOT / "web" / "dist"))
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--ssl-certfile", default=None)
    s.add_argument("--ssl-keyfile", default=None)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("demo", help="run the whole pipeline on synthetic data")
    s.add_argument("--data", default="data")
    s.add_argument("--categories", default=",".join(CATEGORIES))
    s.add_argument("--masks", default="gt-noisy", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None)
    s.add_argument("--fast", action="store_true", help="small resolution, few views (minutes)")
    s.add_argument("--regenerate", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    setup_logging("DEBUG" if a.verbose else "INFO")
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
