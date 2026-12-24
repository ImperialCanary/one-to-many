"""The surface samples a web export carries per part (``partmap.json`` "points").

The runtime lifts a placed pixel onto these samples along the camera ray (every headset frame, which has no
depth) and scores the placement on them. A large part with too few samples lets the ray pass between them.
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from cwar.gs.model import GaussianCloud
from cwar.io.ply import save_gaussians_ply
from cwar.pipeline import POINTS_MIN, POINTS_VOXEL_M, export_web, surface_samples
from cwar.util import dump_json


def _plate(rng, size: float, step: float, z: float) -> np.ndarray:
    """A flat square of Gaussians ``step`` apart, jittered a little, in the plane z."""
    g = np.arange(-size / 2, size / 2 + 1e-9, step)
    x, y = np.meshgrid(g, g)
    p = np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]
    return p + rng.normal(0, step / 10, p.shape) * [1, 1, 0]


def test_samples_are_spread_by_area_on_a_large_part(rng):
    means = _plate(rng, 0.3, 0.001, 0.0)  # 90 000 Gaussians, like a machine's body
    sel = surface_samples(means, np.arange(len(means)), np.random.default_rng(0))
    assert len(set(sel.tolist())) == len(sel)
    assert 0.8 * (0.3 / POINTS_VOXEL_M) ** 2 < len(sel) < 1.2 * (0.3 / POINTS_VOXEL_M + 1) ** 2
    # every point of the surface has a sample within a voxel's diagonal, most within the lift's 4 mm cylinder
    probe = _plate(rng, 0.29, 0.0025, 0.0)
    d, _ = cKDTree(means[sel]).query(probe)
    assert d.max() < POINTS_VOXEL_M * np.sqrt(2) + 1e-4
    assert np.quantile(d, 0.95) < 0.004
    # the old export: 400 random Gaussians, which leave the ray holes of a centimetre on such a part
    old = np.random.default_rng(0).choice(len(means), 400, replace=False)
    assert np.quantile(cKDTree(means[old]).query(probe)[0], 0.95) > 0.01


def test_small_parts_keep_their_gaussians_and_the_choice_is_reproducible(rng):
    button = rng.normal(0, 0.003, (150, 3))  # a button: fewer Gaussians than the floor, all of them kept
    idx = np.arange(1000, 1150)
    means = np.zeros((1150, 3))
    means[idx] = button
    assert sorted(surface_samples(means, idx, np.random.default_rng(0)).tolist()) == idx.tolist()
    # a dense small part spans a few voxels only: it keeps the floor of POINTS_MIN Gaussians, as exports did
    knob = rng.normal(0, 0.002, (5000, 3))
    sel = surface_samples(knob, np.arange(5000), np.random.default_rng(0))
    assert len(sel) == POINTS_MIN
    again = surface_samples(knob, np.arange(5000), np.random.default_rng(0))
    assert np.array_equal(sel, again)
    assert len(surface_samples(knob, np.arange(0), np.random.default_rng(0))) == 0


def test_a_thin_part_keeps_one_sample_per_voxel_and_tops_up_to_the_floor(rng):
    # a steam wand: a 30 cm rod 3 mm across, 3000 Gaussians in fewer than POINTS_MIN voxels, most at its tip
    t = np.r_[rng.uniform(0, 0.05, 2700), rng.uniform(0.05, 0.3, 300)]
    wand = np.c_[t, rng.normal(0, 0.0015, (3000, 2))]
    idx = np.arange(3000)
    _, first = np.unique(np.floor(wand / POINTS_VOXEL_M).astype(np.int64), axis=0, return_index=True)
    assert len(first) < POINTS_MIN
    sel = surface_samples(wand, idx, np.random.default_rng(0))
    assert len(sel) == POINTS_MIN and len(set(sel.tolist())) == POINTS_MIN
    # every occupied voxel keeps a sample, so no Gaussian of the wand lies further than a voxel diagonal from one
    voxels = {tuple(v) for v in np.floor(wand[sel] / POINTS_VOXEL_M).astype(np.int64)}
    assert voxels == {tuple(v) for v in np.floor(wand / POINTS_VOXEL_M).astype(np.int64)}
    d, _ = cKDTree(wand[sel]).query(wand)
    assert d.max() < POINTS_VOXEL_M * np.sqrt(3)
    # the old fallback (POINTS_MIN random Gaussians in place of the voxel samples) leaves centimetre gaps
    old = np.random.default_rng(0).choice(idx, POINTS_MIN, replace=False)
    assert cKDTree(wand[old]).query(wand)[0].max() > 0.01


def test_a_part_beyond_the_cap_gets_a_coarser_voxel_not_holes(rng):
    means = _plate(rng, 0.3, 0.001, 0.0)
    sel = surface_samples(means, np.arange(len(means)), np.random.default_rng(0), cap=1000)
    assert 500 < len(sel) <= 1000
    d, _ = cKDTree(means[sel]).query(_plate(rng, 0.29, 0.0025, 0.0))
    assert d.max() < 0.3 / np.sqrt(500) * np.sqrt(2)  # still spread over the whole part


def test_export_writes_the_samples_of_each_part(tmp_path, rng):
    body = _plate(rng, 0.2, 0.001, 0.0)
    button = _plate(rng, 0.01, 0.001, 0.02)
    haze = rng.uniform(-0.1, 0.1, (500, 3))  # transparent Gaussians of the body: never a surface sample
    means = np.r_[body, button, haze]
    part = np.r_[np.zeros(len(body)), np.ones(len(button)), np.zeros(len(haze))].astype(np.int32)
    logit = np.r_[np.full(len(body) + len(button), 4.0), np.full(len(haze), -4.0)]
    n = len(means)
    g = GaussianCloud(means=means, log_scales=np.full((n, 3), np.log(0.001)), quats=np.tile([1.0, 0, 0, 0], (n, 1)),
                      opacity_logits=logit, sh=np.zeros((n, 1, 3)), extra={"gt_part": part})
    inst = tmp_path / "inst"
    save_gaussians_ply(inst / "splat.ply", g)
    dump_json({"category": "plate", "instance": "p1", "parts": [{"id": 0, "name": "body", "concept": "body"},
                                                                {"id": 1, "name": "button", "concept": "button"}]},
              inst / "object.json")
    web = export_web(inst, tmp_path / "out", use_gt_parts=True)
    assert web == json.loads((tmp_path / "out" / "partmap.json").read_text())
    assert web["points_voxel_m"] == POINTS_VOXEL_M
    pb, pk = np.array(web["points"]["0"]), np.array(web["points"]["1"])
    assert len(pk) == len(button) <= POINTS_MIN
    assert 0.8 * (0.2 / POINTS_VOXEL_M) ** 2 < len(pb) < 1.2 * (0.2 / POINTS_VOXEL_M + 1) ** 2
    # every sample is an opaque Gaussian of its own part (rounded to 0.1 mm as the export writes them)
    d, i = cKDTree(means).query(pb)
    assert d.max() < 1e-4 and np.all(part[i] == 0) and np.all(logit[i] > 0)
