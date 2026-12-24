"""Command-line interface: ``python -m cwar <command>`` (or ``cwar <command>`` once installed).

    synth         generate procedural capture data (reference + target instances)
    capture       phone video -> sharp frames, COLMAP model, coverage report  (Section 5.1)
    lift        lift masks/features onto a splat -> part map              (Section 5.1)
    merge-parts   merge the over-split parts of a lifted part map          (Section 5.1)
    consistency   view-consistency check of a lifted part map              (Section 5.1)
    author        guidance package for a reference, from the marked spots   (Section 5.2)
    export        runtime assets (cwsplat + part map) for the WebXR app     (Sections 5.2, 5.4)
    eval          system evaluation + error profiles                        (Section 7, C1)
    eval-pairs    every ordered pair of machines, calibrated without the target machine; calibration file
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
    from .capture.process import RebuiltWorkFolder, process_joint, process_video, refuse_rebuilt

    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())
    try:
        if a.joint:
            reports = [process_joint(a.joint, a.inputs, a.out, window_s=a.window, run="sfm" in stages)]
        else:
            for v in a.inputs:  # every input before the first is processed: a refusal then writes nothing at all
                refuse_rebuilt(Path(a.out) / Path(v).stem, stages)
            reports = [process_video(v, a.out, window_s=a.window, stages=stages, focal=a.focal) for v in a.inputs]
    except RebuiltWorkFolder as e:
        raise SystemExit(f"capture: {e}")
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


def _folder_name(name: str) -> str:
    """A part-map folder as typed, without the trailing slash a shell completes it with: "lifted/" names the
    same folder as "lifted", but the guidance file of a part map is found by the folder's name."""
    return name.rstrip("/\\") or name


def _guidance_on(pkg: dict, pm, where) -> None:
    """Refuse a guidance package that was not authored on the part map ``pm`` (the checks of
    ``merge.remap_guidance``, made before anything is written): its stamp, when it has one, and every
    anchor's offset giving its stored position in the box of its part."""
    import numpy as np

    from .lifting.merge import offset_to_point, partmap_stamp

    stamp = pkg.get("partmap")
    if stamp is not None and stamp != partmap_stamp(pm):
        raise SystemExit(f"the guidance package {pkg.get('id')!r} was not authored on {where} (it is stamped for "
                         f"another part map, or was remapped already). Nothing was merged.")
    for an in pkg.get("anchors", []):
        old = int(an["part_id"])
        if not 0 <= old < pm.n_parts:
            raise SystemExit(f"anchor {an.get('id')} of the guidance package refers to part {old}, which {where} "
                             f"does not have. Nothing was merged.")
        if an.get("position") is None:
            continue
        part = pm.parts[old]
        at = offset_to_point(np.asarray(part.box_center), np.asarray(part.box_half), an["offset"])
        off = float(np.linalg.norm(at - np.asarray(an["position"], float)))
        if off > 2e-4 + 2e-5 * float(np.linalg.norm(part.box_half)):
            raise SystemExit(f"anchor {an.get('id')} of the guidance package does not sit at its stored position in "
                             f"part {old} of {where} ({1000 * off:.1f} mm off): the package was not authored on that "
                             f"part map, or was remapped already. Nothing was merged.")


def cmd_merge_parts(a) -> None:
    """Merge the pieces a part was lifted into (``lifting.merge``), and with --guidance take a package authored
    on the source map over to the merged one. Options left out keep the ``MergeConfig`` defaults."""
    import numpy as np

    from .lifting.merge import MergeConfig, add_evidence, merge_instance, remap_guidance
    from .lifting.parts import PartMap
    from .pipeline import guidance_file

    instance = Path(a.instance)
    a.source = _folder_name(a.source)
    pkg = None
    if a.guidance:
        # read and checked before the merge writes anything: a mistyped path or a package of another map found
        # afterwards would leave the merged map in place and the package on the old one
        if not Path(a.guidance).is_file():
            raise SystemExit(f"--guidance {a.guidance}: no such file. Nothing was merged.")
        pkg = load_json(a.guidance)
        _guidance_on(pkg, PartMap.load(instance / a.source), instance / a.source)
    if a.add_evidence:  # a part map lifted before the lift recorded which pieces the masks keep together
        add_evidence(instance, masks=a.masks, lifted=a.source, device=a.device)
    given = {k: getattr(a, k) for k in ("min_comembership", "min_pair_agreement", "min_view_share", "min_coobserved",
                                        "contact_gap", "max_group_size", "target_parts", "names")
             if getattr(a, k) is not None}
    if a.no_contact:
        given["require_contact"] = False
    # in place: the merged map becomes <instance>/lifted, the folder everything else reads. merge_instance first
    # copies a source that is lifted/ itself to lifted_raw, and refuses when that copy exists already.
    if (a.in_place and not a.overwrite and (instance / a.source).resolve() != (instance / "lifted").resolve()
            and (instance / "lifted" / "partmap.json").exists() and not (instance / "lifted_raw").exists()):
        # part maps carry hand names, and this one has no copy anywhere
        raise SystemExit(f"{instance / 'lifted'} holds a part map that was never copied to lifted_raw; merging "
                         f"{a.source} over it would lose it. Pass --overwrite if that is intended.")
    rep = merge_instance(instance, MergeConfig(**given), lifted=a.source, out="lifted" if a.in_place else a.out,
                         overwrite=a.overwrite or a.in_place)
    print(json.dumps({k: rep[k] for k in ("parts_before", "parts_after", "group_sizes", "named", "blocked_by_named_size",
                                          "out", "raw_copy")}, indent=2))
    if pkg is not None:
        src = Path(a.guidance)
        moved = remap_guidance(pkg, np.array(rep["mapping"]), PartMap.load(rep["out"]),
                               PartMap.load(rep["raw_copy"] or rep["source"]))
        dst = Path(a.guidance_out) if a.guidance_out else guidance_file(instance, Path(rep["out"]).name)
        if dst.resolve() == src.resolve():
            # the package of the source map is kept, as the source map itself is: next to it, under the map's name
            keep = guidance_file(instance, Path(rep["raw_copy"] or rep["source"]).name)
            if keep.resolve() == src.resolve():
                keep = src.with_name(src.stem + ".before_merge.json")
            dump_json(pkg, keep)
            print(f"guidance of the source part map kept as {keep}")
        dump_json(moved, dst)
        print(f"guidance {moved.get('id')}: {len(moved['anchors'])} anchors remapped -> {dst}")


def cmd_author(a) -> None:
    from .lifting.parts import PartMap
    from .pipeline import author_guidance, guidance_file

    instance = Path(a.instance)
    a.lifted = _folder_name(a.lifted)
    out = Path(a.out) if a.out else guidance_file(instance, a.lifted)
    pkg = author_guidance(instance, pm=PartMap.load(instance / a.lifted), out=out, guidance_id=a.id)
    print(f"guidance {pkg['id']}: {len(pkg['anchors'])} anchors -> {out}")


def cmd_export(a) -> None:
    from .pipeline import export_web

    web = export_web(a.instance, a.out, use_gt_parts=a.gt)
    print(f"exported {len(web['parts'])} parts -> {a.out}")


def _part_list(text) -> tuple:
    """The part names of --anywhere-on, in the order given."""
    return tuple(n.strip() for n in (text or "").split(",") if n.strip())


def _check_out_folder(command: str, out) -> None:
    """Refuse an --out that names a file before anything runs: the results are written only at the end, and a
    long run would otherwise end in a traceback with every result lost."""
    if Path(out).exists() and not Path(out).is_dir():
        raise SystemExit(f"{command}: --out {out} is a file, not a folder")


def cmd_eval(a) -> None:
    from .errors.taxonomy import Tolerances
    from .evaluation.run import ALL_METHODS, EvalConfig, evaluate
    from .transfer.matching import FeatureMismatch

    # the same checks as eval-pairs: a wrong use is one line, before any frame is read
    methods = tuple(m.strip() for m in a.methods.split(",") if m.strip()) if a.methods else ALL_METHODS
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown or not methods:
        raise SystemExit(f"eval: unknown methods {unknown or [a.methods]}; the methods are {', '.join(ALL_METHODS)}")
    if a.frames is not None and a.frames < 1:
        raise SystemExit("eval: --frames must be at least 1 (leave it out to evaluate every frame)")
    _check_out_folder("eval", a.out)
    cfg = EvalConfig(methods=methods, masks=a.masks,
                     features=a.features or default_features(), use_depth=not a.no_depth, max_frames=a.frames,
                     calibrate=not a.no_calibrate, device=a.device, tolerances=Tolerances(correct_m=a.tolerance, anywhere_parts=_part_list(a.anywhere_on)),
                     fallback_confidence=a.fallback_confidence, canonical={"auto": None, "on": True, "off": False}[a.canonical],
                     n_boot=a.boot, spot_cache=a.spot_cache)
    try:
        evaluate(a.root, a.categories.split(","), a.out, cfg, lifted=_folder_name(a.lifted))
    except FeatureMismatch as e:  # a reference lifted with other features: one line, raised before any frame is read
        raise SystemExit(f"eval: {e}")
    print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))


def cmd_eval_pairs(a) -> None:
    """Evaluate every ordered pair of the instance folders under --root (``evaluation.pairs``) and print the
    report. calibration.json in --out is what a server reads as <data root>/calibration/transfer.json, and
    profiles/<kind>/<method>.json what ``plan --profile`` reads. --placements files (``evaluation.external``)
    are scored as further methods; with --methods none they are all that is scored."""
    from .evaluation.pairs import PairConfig, prepare_pairs, write_pairs
    from .errors.taxonomy import Tolerances
    from .evaluation.run import ALL_METHODS

    methods = tuple(m.strip() for m in a.methods.split(",") if m.strip()) if a.methods else ALL_METHODS
    if methods == ("none",):  # only the --placements files are scored: no model, no masks, no GPU
        methods = ()
    cfg = PairConfig(methods=methods, masks=a.masks,
                     features=a.features or default_features(), use_depth=not a.no_depth, max_frames=a.frames,
                     split=a.split, lifted=_folder_name(a.lifted), calibration=a.calibration, min_n=a.min_n,
                     target_precision=a.target_precision, show_method=a.show_method, min_shown=a.min_shown, n_boot=a.boot,
                     canonical={"auto": None, "on": True, "off": False}[a.canonical], spot_cache=a.spot_cache,
                     device=a.device, placements=tuple(a.placements or ()),
                     tolerances=Tolerances(anywhere_parts=_part_list(a.anywhere_on)))
    names = [n.strip() for n in a.instances.split(",") if n.strip()] if a.instances else None
    _check_out_folder("eval-pairs", a.out)
    try:
        # the settings, the root, the instances, their pairs and every target's ground truth are checked before
        # any frame is looked at: a wrong use is one line, not a traceback. What fails later is not a wrong use
        # and keeps its traceback.
        pairs = prepare_pairs(a.root, cfg, names)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"eval-pairs: {e}")
    anywhere = cfg.tolerances.anywhere_parts
    if anywhere:  # a misspelt part would change nothing and say nothing
        import json as _json
        known = set()
        for g in Path(a.root).glob("*/guidance.json"):
            known |= {an.get("part_name") for an in _json.loads(g.read_text(encoding="utf-8")).get("anchors", [])}
        unknown = [n for n in anywhere if n not in known]
        if unknown:
            raise SystemExit(f"eval-pairs: --anywhere-on names {', '.join(unknown)}, which no step of the instances "
                             f"under {a.root} is on; the steps are on {', '.join(sorted(k for k in known if k))}")
    write_pairs(a.out, pairs.evaluate())
    print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))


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


def build_parser() -> argparse.ArgumentParser:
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

    s = sub.add_parser("merge-parts", help="merge the over-split parts of a lifted part map",
                       description="Merge the pieces a part was lifted into, using which pieces the training masks "
                                   "keep together. Name the parts first: names are never mixed. The merged map goes to "
                                   "a sibling folder for looking at; the server, the export and the authoring read "
                                   "<instance>/lifted, so to use a merge write it --in-place (the lifted map is kept as "
                                   "lifted_raw; a second merge then starts --from lifted_raw), then export again and "
                                   "author again or pass --guidance. Thresholds left out keep their defaults.")
    s.add_argument("instance")
    s.add_argument("--from", dest="source", default="lifted", help="the part-map folder to merge (default: lifted)")
    s.add_argument("--out", default="lifted_merged", help="folder for the merged map, inside the instance unless absolute")
    s.add_argument("--in-place", action="store_true",
                   help="write the merged map to <instance>/lifted; a source that is lifted itself is first copied to lifted_raw")
    s.add_argument("--overwrite", action="store_true", help="replace a part map that is already in --out")
    s.add_argument("--add-evidence", action="store_true",
                   help="first compute the merge evidence from the training masks (part maps lifted before it was recorded)")
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"], help="mask source for --add-evidence")
    s.add_argument("--min-comembership", type=float, default=None)
    s.add_argument("--min-pair-agreement", type=float, default=None)
    s.add_argument("--min-view-share", type=float, default=None)
    s.add_argument("--min-coobserved", type=int, default=None)
    s.add_argument("--contact-gap", type=float, default=None)
    s.add_argument("--no-contact", action="store_true", help="also merge parts that neither touch nor are close")
    s.add_argument("--max-group-size", type=int, default=None)
    s.add_argument("--target-parts", type=int, default=None, help="stop once this few parts are left")
    s.add_argument("--names", default=None, choices=["absorb", "freeze"])
    s.add_argument("--guidance", default=None, help="a guidance package authored on the source map, to remap onto the merged one")
    s.add_argument("--guidance-out", default=None,
                   help="where the remapped package goes (default: the instance's guidance file for the merged folder; "
                        "when that is the package given, the original is kept beside it under the source map's name)")
    s.set_defaults(fn=cmd_merge_parts)

    s = sub.add_parser("consistency", help="view-consistency check of a lifted part map")
    s.add_argument("instance")
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None)
    s.add_argument("--no-features", action="store_true")
    s.add_argument("--split", default="test")
    s.set_defaults(fn=cmd_consistency)

    s = sub.add_parser("author", help="guidance package for a reference, from the right spots of its task")
    s.add_argument("instance")
    s.add_argument("--out", default=None, help="default: the instance's guidance file for the part-map folder")
    s.add_argument("--id", default=None, help="id of the package (default: the task's id); for several references of one task")
    s.add_argument("--lifted", default="lifted", help="the part-map folder inside the instance to author on")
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
    s.add_argument("--anywhere-on", default="", metavar="PART[,PART]",
                   help="part names on which a placement is correct anywhere on the part, without the distance "
                        "test (for example water_tank,portafilter,drip_tray)")
    s.add_argument("--no-calibrate", action="store_true")
    s.add_argument("--fallback-confidence", default="hit_rate", choices=["hit_rate", "not_visible"],
                   help="confidence of a geometry fallback: its measured hit rate, or P(not visible) as in the first profiles")
    s.add_argument("--canonical", default="auto", choices=["auto", "on", "off"],
                   help="whether reference and target share a canonical object frame: per pair from the instances (auto), "
                        "always, or never")
    s.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for the intervals of the summary (0 = none)")
    s.add_argument("--spot-cache", default=None,
                   help="folder for the pooled spot descriptors of the dense methods (default: inside each reference)")
    s.add_argument("--lifted", default="lifted", help="the part-map folder of the references (its guidance file is used)")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("eval-pairs", help="evaluate every ordered pair of machines and write a calibration file",
                       description="Every instance folder under --root that has a lifted part map, a guidance package and "
                                   "training views is a reference; every one with ground-truth labels, marked right spots "
                                   "and evaluation frames (labels and depth) is a target. Every ordered pair with the same "
                                   "task is evaluated, a machine against its own held-out frames included. Writes "
                                   "records.jsonl, records_show.jsonl (the records the show threshold is computed "
                                   "from), summary.json, summary.md, calibration.json (fitted on all pairs) and one "
                                   "error profile per method and kind of pair (profiles/<kind>/<method>.json) "
                                   "into --out. --placements adds pin positions made outside the pipeline as "
                                   "further methods.")
    s.add_argument("--root", required=True, help="the folder whose subfolders are the instances")
    s.add_argument("--instances", default=None, help="comma-separated folder names inside --root (default: all of them)")
    s.add_argument("--out", default="data/results/pairs")
    s.add_argument("--methods", default=None,
                   help="comma-separated (default: all methods of eval); none = score the --placements files only, "
                        "which takes no model, no masks and no GPU")
    s.add_argument("--placements", action="append", default=None, metavar="FILE",
                   help="a cw-placements file of pin positions made outside the pipeline (by a person, by an AI model), "
                        "scored as one more method under the name the file gives; may be given several times")
    s.add_argument("--masks", default="sam", choices=["sam", "gt", "gt-noisy"])
    s.add_argument("--features", default=None, help="dinov2 | handcrafted (default: dinov2 if weights are present)")
    s.add_argument("--frames", type=int, default=None, help="evaluate only the first N frames of every target")
    s.add_argument("--split", default="live", help="the evaluation split of the targets")
    s.add_argument("--lifted", default="lifted", help="the part-map folder of the references (its guidance file is used)")
    s.add_argument("--calibration", default="leave-machine-out", choices=["leave-machine-out", "within-target", "none"],
                   help="where the confidences of a pair are fitted: on the pairs without its target machine, on every "
                        "second frame of the pair itself (optimistic for a new machine), or not at all")
    s.add_argument("--min-n", type=int, default=100,
                   help="labelled placements a fitted quantity needs; one fitted on fewer is listed as insufficient")
    s.add_argument("--target-precision", type=float, default=0.5, help="the precision the show threshold has to reach")
    s.add_argument("--show-method", default=None,
                   help="the method whose records give the show threshold (default: hybrid when it runs, else full)")
    s.add_argument("--min-shown", type=int, default=10,
                   help="a show threshold must show at least this many placements to be chosen")
    s.add_argument("--canonical", default="auto", choices=["auto", "on", "off"],
                   help="whether reference and target share a canonical frame: auto = per pair (both frames normalised, "
                        "or one machine against itself), on / off = for every pair")
    s.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for the intervals (0 = none)")
    s.add_argument("--no-depth", action="store_true")
    s.add_argument("--anywhere-on", default="", metavar="PART[,PART]",
                   help="part names on which a placement is correct anywhere on the part, without the distance "
                        "test (for example water_tank,portafilter,drip_tray)")
    s.add_argument("--spot-cache", default=None,
                   help="folder for the pooled spot descriptors of the dense methods (default: inside each reference)")
    s.set_defaults(fn=cmd_eval_pairs)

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
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    setup_logging("DEBUG" if a.verbose else "INFO")
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
