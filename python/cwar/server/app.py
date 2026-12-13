"""FastAPI server for the authoring tool, the WebXR runtime, the experimenter console and questionnaires.

Data root layout::

    instances/<category>/<instance>/{splat.cwsplat, partmap.json}   runtime assets (cwar export)
    guidance/<id>.json                                              guidance packages
    studies/<study>/{study.json, plans/<participant>.json, ...}     session plans (cwar plan)
    profiles/<name>.json                                            error profiles
    sessions/<session>/{meta.json, events.jsonl}                    logs written here

Real-time: ``/ws/<session>?role=runtime|console|questionnaire``. Every message is relayed to the other
connections of the session; messages of type ``event``/``events`` are also appended to the log.
"""
from __future__ import annotations

import asyncio
import json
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


class TransferService:
    """Runs the live transfer pipeline on a headset (or simulated) frame.

    Models load on first use; tests can inject ``extractor`` and ``segmenter`` instead. When the
    target instance is given, every placement is also scored against its annotated parts with the
    same taxonomy as the system evaluation, so live steps are logged like injected ones.
    """

    def __init__(self, data: Path, extractor=None, segmenter=None) -> None:
        self.data = data
        self.extractor = extractor
        self.segmenter = segmenter
        self._refs: dict = {}
        self._targets: dict = {}
        self._lock = threading.Lock()

    def reference(self, ref: str):
        if ref not in self._refs:
            from ..io.ply import load_gaussians_ply
            from ..lifting.parts import PartMap
            from ..transfer.regions import reference_regions

            web = load_json(self.data / "instances" / ref / "partmap.json")
            src = Path(web.get("source", ""))
            if not (src / "lifted" / "partmap.json").exists():
                raise HTTPException(400, f"reference {ref} has no lifted part map with descriptors (source={src})")
            pm = PartMap.load(src / "lifted")
            g = load_gaussians_ply(src / "splat.ply")
            self._refs[ref] = (pm, reference_regions(pm, g.means))
        return self._refs[ref]

    def target(self, tgt: str):
        if tgt not in self._targets:
            from ..study.injection import TargetMap

            self._targets[tgt] = TargetMap.load(self.data / "instances" / tgt / "partmap.json")
        return self._targets[tgt]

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

    def _models(self):
        if self.extractor is None:
            from ..cli import default_features
            from ..perception.features import build_extractor

            self.extractor = build_extractor(default_features())
        if self.segmenter is None:
            from ..perception.sam_amg import FastSamAMG

            self.segmenter = FastSamAMG()
        return self.extractor, self.segmenter

    def run(self, ref: str, guidance: dict, image: np.ndarray, camera, depth: np.ndarray | None,
            target: str | None = None, object_to_world: np.ndarray | None = None) -> dict:
        from ..errors.taxonomy import Tolerances, classify
        from ..transfer.matching import MatchConfig, match
        from ..transfer.placement import place_anchors
        from ..transfer.regions import live_regions

        with self._lock:
            ext, seg = self._models()
            pm, refs = self.reference(ref)
            dense = ext.dense(image)
            labels = seg(image)
            live = live_regions(labels, dense, camera, depth, use_3d=depth is not None)
            res = match(refs, live, MatchConfig())
            pls = place_anchors(guidance["anchors"], refs, live, res, camera, depth)
        w2o = np.linalg.inv(np.asarray(object_to_world, float)) if object_to_world is not None else np.eye(4)
        to_obj = lambda x: None if x is None else (w2o[:3, :3] @ np.asarray(x, float) + w2o[:3, 3]).tolist()  # noqa: E731
        tm = self.target(target) if target else None
        tol = Tolerances()
        anchors = {a["id"]: a for a in guidance["anchors"]}
        out = []
        for p in pls:
            d = p.to_dict()
            d["xyz_object"] = to_obj(p.xyz)
            for c in d["candidates"]:
                c["xyz_object"] = to_obj(c.get("xyz"))
            if tm is not None:
                a = anchors[p.anchor_id]
                tpid = tm.part_id(a.get("part_name", ""))
                d["target_part"] = tpid
                if tpid is not None and d["xyz_object"] is not None:
                    truth = tm.anchor_point(tpid, a["offset"])
                    q = np.asarray(d["xyz_object"])
                    landed = tm.landed(q, tol.lookup_m)
                    c = classify(tpid, landed, float(np.linalg.norm(q - truth)), tol.correct_m, tm.truth)
                    d.update({"landed_part": landed, "error_class": c.error_class.value, "semantic_kind": c.semantic_kind,
                              "geometric_kind": c.geometric_kind, "distance_m": c.distance, "true_position": truth.tolist(),
                              "placement_iou": 1.0 if landed == tpid else 0.0})
                    if p.region >= 0 and live.points3d is not None:
                        seg = np.asarray(live.points3d[p.region], float)
                        seg_obj = seg @ w2o[:3, :3].T + w2o[:3, 3] if len(seg) else seg
                        if len(seg_obj) > 2000:
                            seg_obj = seg_obj[np.random.default_rng(0).choice(len(seg_obj), 2000, replace=False)]
                        ov = self.part_overlap(seg_obj, tm, tpid)
                        if ov["placement_iou"] is not None:
                            d.update(ov)
                    ranks = []
                    for cand in d["candidates"]:
                        cand["part"] = tm.landed(np.asarray(cand["xyz_object"]), tol.lookup_m) if cand.get("xyz_object") else None
                        ranks.append(cand["part"])
                    d["true_rank"] = next((i + 1 for i, pp in enumerate(ranks) if pp == tpid), None)
                elif tpid is not None:
                    d.update({"landed_part": None, "error_class": "missing", "distance_m": None})
            out.append(d)
        return {"placements": out, "n_segments": int(len(live)), "n_inliers": res.n_inliers,
                "model": None if res.model is None else res.model.to_dict()}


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
                           object_to_world: str | None = Form(None)):
        from io import BytesIO

        from PIL import Image

        from ..io.cameras import Camera

        img = np.asarray(Image.open(BytesIO(await image.read())).convert("RGB"))
        cam = Camera.from_dict(json.loads(camera))
        dep = None
        if depth is not None:
            raw = await depth.read()
            dep = np.frombuffer(raw, dtype=np.float32).reshape(cam.height, cam.width).copy()
            dep[~np.isfinite(dep) | (dep <= 0)] = np.nan
        _safe(guidance)
        gpath = data / "guidance" / f"{guidance}.json"
        if not gpath.exists():
            raise HTTPException(404, f"no guidance {guidance}")
        o2w = np.asarray(json.loads(object_to_world), float).reshape(4, 4, order="F") if object_to_world else None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, transfer.run, reference, load_json(gpath), img, cam, dep, target, o2w)

    # ------------------------------------------------------------------ static web app
    if web_dist is not None and Path(web_dist).exists():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")
    else:
        @app.get("/")
        def index():
            return JSONResponse({"message": "API running. Build the web app (cd web && npm run build) to serve the UI here."})

    return app
