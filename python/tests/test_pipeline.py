"""Synthetic categories, lifting, matching, placement, taxonomy and profiles."""
import json

import numpy as np
import pytest
import torch

from cwar.errors.profile import ErrorProfile, build_profile, default_profile, summarize
from cwar.errors.taxonomy import ErrorClass, TargetTruth, classify, landed_part_2d
from cwar.io.cameras import Camera
from cwar.lifting.parts import PartMap
from cwar.synth.categories import CATEGORIES, TASKS, make_object
from cwar.transfer.matching import MatchConfig, calibrate, match, rescore
from cwar.transfer.regions import RegionSet


@pytest.mark.parametrize("category", list(CATEGORIES))
def test_categories_have_repeated_parts_and_tasks(category):
    obj = make_object(category, reference=True, detail=0.3)
    names = [p.name for p in obj.parts]
    assert len(names) == len(set(names))
    concepts = [p.concept for p in obj.parts]
    assert max(concepts.count(c) for c in set(concepts)) >= 2, "each category needs a repeated concept"
    g = obj.to_gaussians(0)
    assert set(np.unique(g.extra["gt_part"])) <= set(range(len(obj.parts)))
    for step in TASKS[category]["steps"]:
        assert step["part"] in names


def test_instances_vary():
    a = make_object("bicycle", seed=1, detail=0.3)
    b = make_object("bicycle", seed=2, detail=0.3)
    assert a.params["wheelbase"] != b.params["wheelbase"]
    assert a.params["frame_color"] != b.params["frame_color"]


def test_lifting_recovers_parts(tiny_data):
    pm: PartMap = tiny_data["partmap"]
    rep = pm.meta["gt_eval"]
    assert rep["mean_best_iou"] > 0.55, rep
    assert rep["n_named"] >= 8
    # the part graph is plausible: each door touches at least one of its hinges
    by = {p.name: p.id for p in pm.parts if p.name}
    for side in ("left", "right"):
        door = by.get(f"door_{side}")
        hinges = [by.get(f"hinge_{side}_upper"), by.get(f"hinge_{side}_lower")]
        if door is not None and any(h is not None for h in hinges):
            assert any(h is not None and pm.adjacent(door, h) for h in hinges)


def test_partmap_roundtrip(tiny_data, tmp_path):
    pm: PartMap = tiny_data["partmap"]
    pm.save(tmp_path / "pm")
    back = PartMap.load(tmp_path / "pm")
    assert back.n_parts == pm.n_parts
    assert np.array_equal(back.gaussian_part, pm.gaussian_part)
    assert np.allclose(back.descriptors, pm.descriptors)
    assert [p.name for p in back.parts] == [p.name for p in pm.parts]
    web = back.to_web()
    assert len(web["parts"]) == pm.n_parts


def test_guidance_and_export(tiny_data):
    pkg = tiny_data["guidance"]
    assert pkg["format"] == "cw-guidance" and len(pkg["anchors"]) >= 6
    for a in pkg["anchors"]:
        assert np.all(np.abs(a["offset"]) <= 1.6)
    web = json.loads((tiny_data["data"] / "instances" / "cabinet" / "t1" / "partmap.json").read_text())
    assert web["role"] == "target" and "points" in web and web["landmarks"]


# ----------------------------------------------------------------------------- matching
def _toy_scene(rng, n_extra=6):
    """Reference: a 'crank' pair and 'pedal' pair (left/right look identical) plus distinct parts."""
    D = 16
    concept = {c: v / np.linalg.norm(v) for c, v in zip(["crank", "pedal"] + [f"x{i}" for i in range(n_extra)],
                                                          rng.normal(size=(2 + n_extra, D)))}
    names = ["crank_left", "crank_right", "pedal_left", "pedal_right"] + [f"x{i}" for i in range(n_extra)]
    cents = np.array([[0, 0, -0.06], [0, 0, 0.06], [0.17, 0.0, -0.12], [-0.17, 0.0, 0.12]]
                     + [list(rng.uniform(-0.5, 0.5, 3)) for _ in range(n_extra)])
    desc = np.stack([concept[n.split("_")[0]] for n in names])
    adj = np.zeros((len(names), len(names)), bool)
    adj[0, 2] = adj[2, 0] = adj[1, 3] = adj[3, 1] = True
    ref = RegionSet(ids=np.arange(len(names)), descriptors=desc.astype(np.float32), centroids=cents, sizes=np.full(len(names), 0.1),
                    adjacency=adj, space="3d", names=names, half_extents=np.full((len(names), 3), 0.03), box_centers=cents)
    return ref, names


def _live_from(ref, cam, R, s, t, rng, swap_appearance=False):
    X = (s * ref.centroids @ R.T) + t
    uv, _ = cam.project(X)
    desc = ref.descriptors + rng.normal(0, 0.02, ref.descriptors.shape)
    if swap_appearance:  # repeated parts: make the two pedal instances look exactly alike
        desc[3] = desc[2]
    desc = desc / np.linalg.norm(desc, axis=1, keepdims=True)
    adj = ref.adjacency.copy()
    order = rng.permutation(len(uv))
    return RegionSet(ids=np.arange(len(uv))[order] + 1, descriptors=desc[order].astype(np.float32), centroids=uv[order],
                     sizes=np.full(len(uv), 12.0), adjacency=adj[np.ix_(order, order)], space="2d"), order


def test_geometry_resolves_repeated_parts(rng):
    ref, names = _toy_scene(rng)
    cam = Camera.look_at([1.2, 0.6, 1.0], [0, 0, 0], width=640, height=480, fov_y_deg=50)
    a = np.radians(10)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    live, order = _live_from(ref, cam, R, 1.1, np.array([0.02, 0.0, 0.0]), rng, swap_appearance=True)
    truth = {r: int(np.nonzero(order == r)[0][0]) for r in range(len(names))}
    full = match(ref, live, MatchConfig())
    app = match(ref, live, MatchConfig.appearance_only())
    full_ok = sum(full.assigned[r] == truth[r] for r in (0, 1, 2, 3))
    assert full.model is not None and full.n_inliers >= 4
    assert full_ok == 4, (full.assigned, truth)
    # identical-looking instances: appearance alone sends both reference pedals to the same live pedal,
    # so one of them is necessarily on the wrong instance (SOCO's repeated-part confusion)
    assert app.assigned[2] == app.assigned[3]
    assert sum(app.assigned[r] == truth[r] for r in (2, 3)) == 1
    # confidence is a probability and the top candidate list includes the 'not visible' option
    assert 0.0 <= full.confidence.min() and full.confidence.max() <= 1.0
    assert any(c.live == -1 for c in full.candidates[2])


def test_calibration_returns_a_temperature(rng):
    ref, names = _toy_scene(rng)
    cam = Camera.look_at([1.2, 0.6, 1.0], [0, 0, 0], width=640, height=480)
    results = []
    for k in range(4):
        live, order = _live_from(ref, cam, np.eye(3), 1.0, np.zeros(3), np.random.default_rng(k))
        res = match(ref, live, MatchConfig())
        results.append((res, {r: int(np.nonzero(order == r)[0][0]) for r in range(len(names))}))
    t, nf, nll = calibrate(results)
    assert t > 0 and 0 < nf < 1 and np.isfinite(nll)


# ----------------------------------------------------------------------------- taxonomy & profiles
def _truth():
    names = ["pedal_left", "pedal_right", "crank_left", "saddle"]
    A = np.zeros((4, 4), bool)
    A[0, 2] = A[2, 0] = True
    return TargetTruth(names, ["pedal", "pedal", "crank arm", "saddle"], A)


def test_taxonomy_classes():
    T = _truth()
    assert classify(0, 0, 0.01, 0.03, T).error_class == ErrorClass.CORRECT
    assert classify(0, 0, 0.08, 0.03, T).error_class == ErrorClass.GEOMETRIC
    assert classify(0, None, 0.5, 0.03, T).error_class == ErrorClass.GEOMETRIC  # floating off the object
    c = classify(0, 1, 0.3, 0.03, T)
    assert c.error_class == ErrorClass.SEMANTIC and c.semantic_kind == "repeated"
    c = classify(0, 2, 0.1, 0.03, T)
    assert c.error_class == ErrorClass.SEMANTIC and c.semantic_kind == "neighbor"
    assert classify(0, 3, 0.4, 0.03, T).error_class == ErrorClass.GROSS
    assert classify(0, None, float("nan"), 0.03, T, placed=False).error_class == ErrorClass.MISSING


def test_landed_part_2d_searches_nearby():
    lab = np.zeros((10, 10), int)
    lab[5, 6] = 3
    assert landed_part_2d(lab, (5.5, 5.5), radius=2) == 2
    assert landed_part_2d(lab, (0.5, 0.5), radius=1) is None


def test_profile_summary_and_sampling(rng):
    recs = []
    for i in range(200):
        cls = rng.choice(["correct", "geometric", "semantic", "gross"], p=[0.6, 0.15, 0.2, 0.05])
        recs.append({"method": "full", "category": "bicycle", "error_class": str(cls), "confidence": float(rng.uniform(0.3, 1)),
                     "distance_m": float(rng.uniform(0.04, 0.12)) if cls == "geometric" else 0.01, "gt_visible": True,
                     "semantic_kind": "repeated" if cls == "semantic" else None, "true_rank": 2 if cls == "semantic" else None,
                     "placement_iou": 0.5})
    prof = build_profile(recs, "full")
    s = prof["pooled"]
    assert abs(sum(s["class_freq"].values()) - 1) < 1e-9
    assert s["geometric_offset_m"]["0.5"] > 0.04
    ep = ErrorProfile(prof, "bicycle")
    c = ep.sample_confidence("semantic", 10, rng)
    assert len(c) == 10 and np.all((c > 0) & (c < 1))
    assert ep.offset_magnitude("large") >= ep.offset_magnitude("small")
    d = ErrorProfile(default_profile())
    assert abs(sum(d.class_mix().values()) - 1) < 1e-9
    assert summarize([])["n"] == 0


def test_handcrafted_features_shape():
    from cwar.perception.features import HandcraftedFeatures

    f = HandcraftedFeatures(device="cpu")
    img = (np.random.default_rng(0).uniform(0, 255, (40, 60, 3))).astype(np.uint8)
    grid = f.extract(img)
    assert grid.shape[-1] == f.dim
    dense = f.dense(img)
    assert dense.shape == (40, 60, f.dim)
    assert torch.allclose(dense.norm(dim=-1), torch.ones(40, 60), atol=1e-4)


def test_oracle_masks_corrupt_as_configured():
    from cwar.perception.masks import OracleMaskGenerator, segment_adjacency

    gt = np.zeros((40, 40), int)
    gt[:, :20] = 1
    gt[:, 20:] = 2
    assert OracleMaskGenerator()(gt).max() == 2
    merged = OracleMaskGenerator(p_merge=1.0)(gt)
    assert merged.max() == 1
    A = segment_adjacency(gt)
    assert A[0, 1] > 0


def test_profile_offsets_use_on_part_geometric_errors_only():
    recs = [{"method": "full", "category": "c", "error_class": "geometric", "geometric_kind": "on_part", "distance_m": 0.05,
             "confidence": 0.5, "gt_visible": True} for _ in range(10)]
    recs += [{"method": "full", "category": "c", "error_class": "geometric", "geometric_kind": "off_object", "distance_m": 0.7,
              "confidence": 0.5, "gt_visible": True} for _ in range(10)]
    s = build_profile(recs, "full")["pooled"]
    assert s["geometric_offset_m"]["0.9"] == pytest.approx(0.05)
    assert s["off_object_offset_m"]["0.5"] == pytest.approx(0.7)
    assert s["geometric_kinds"] == {"on_part": 0.5, "off_object": 0.5}
    T = _truth()
    assert classify(0, None, 0.5, 0.03, T).geometric_kind == "off_object"
    assert classify(0, 0, 0.08, 0.03, T).geometric_kind == "on_part"


def test_calibration_fits_temperature_and_visibility_threshold(rng):
    """Temperature: likelihood of the correct candidate on visible parts. Null: the visibility threshold."""
    ref, names = _toy_scene(rng)
    cam = Camera.look_at([1.2, 0.6, 1.0], [0, 0, 0], width=640, height=480)
    results = []
    for k in range(3):
        live, order = _live_from(ref, cam, np.eye(3), 1.0, np.zeros(3), np.random.default_rng(k))
        res = match(ref, live, MatchConfig())
        truth = {r: int(np.nonzero(order == r)[0][0]) for r in range(len(names))}
        truth[len(names) - 1] = -1  # pretend one part is not visible
        results.append((res, truth))
    t = 0.08
    nll, n = 0.0, 0
    for res, truth in results:
        rr = rescore(res, t, 0.0)  # null far below every candidate: softmax over candidates only
        for r, correct in truth.items():
            if correct < 0:
                continue
            cands = [c for c in rr.candidates[r] if c.live >= 0]
            z = np.array([c.score for c in cands]) / (t * rr.config.max_score(rr.model is not None))
            p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
            pc = {c.live: pi for c, pi in zip(cands, p)}.get(correct, 0.0)
            nll -= np.log(max(pc, 1e-4))
            n += 1
    got_t, got_nf, got = calibrate(results, temps=[t])
    assert got_t == t and got == pytest.approx(nll / n, rel=1e-9)
    assert 0.0 < got_nf < 1.0


def test_consistency_flags_view_dependent_parts():
    """A part whose colour swings with the viewing direction (ComplicitSplat-style) is flagged."""
    from cwar.gs.raster import Rasterizer
    from cwar.lifting.consistency import view_consistency
    from cwar.lifting.lift import LiftConfig, Lifter, View
    from cwar.synth.dataset import capture_views

    obj = make_object("espresso", reference=True, detail=0.35)
    shiny = next(i for i, p in enumerate(obj.parts) if p.name == "pressure_gauge")
    obj.parts[shiny].view_dep = 1.2
    g = obj.to_gaussians(0)
    lo, hi = g.bounds()
    ras = Rasterizer(g, device="cpu")
    cams = capture_views(lo, hi, 10, np.random.default_rng(0), 96, 72)
    views = [View(c, ras.render_labels(c, g.extra["gt_part"], len(obj.parts), min_alpha=0.5) + 1) for c in cams]
    pm = Lifter(g, LiftConfig(min_part_gaussians=5, min_view_pixels=2), device="cpu").run(views[:7]).partmap
    rep = view_consistency(g, pm, views[7:], extractor=None, device="cpu")
    flagged_parts = {f["part"] for f in rep["flagged"]}
    owner = np.bincount(pm.gaussian_part[(g.extra["gt_part"] == shiny) & (pm.gaussian_part >= 0)]).argmax()
    assert owner in flagged_parts
    assert len(flagged_parts) <= 2
    assert rep["pixel_accuracy"] is not None and rep["gaussian_consistency"] is not None
