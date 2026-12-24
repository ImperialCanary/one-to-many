"""Core transfer after the first real captures (docs/real-capture-improvements.md, causes 3 and 5):
the upright alignment, the canonical-frame hypothesis, one-to-one inlier counting and the chance test, the
confidence of a geometry fallback, and the evaluation numbers that grade it."""
import json
from dataclasses import replace

import numpy as np
import pytest

from cwar.errors.profile import summarize
from cwar.evaluation.metrics import auroc
from cwar.geometry import kabsch
from cwar.transfer import geometry
from cwar.transfer.geometry import (MIN_SAMPLES, Model, RansacResult, chance_fit, fit, fit_upright, identity_model,
                                    model_kind, ransac, ransac_fit, yaw_rotation)
from cwar.transfer.matching import MatchConfig, MatchResult, _robust_scale, as_3d_frame, match, rescore
from cwar.transfer.placement import Placement, place_anchors
from cwar.transfer.regions import RegionSet

UP = np.array([0.0, 1.0, 0.0])


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _ref_set(cents: np.ndarray, desc: np.ndarray, half: float = 0.02) -> RegionSet:
    n = len(cents)
    return RegionSet(ids=np.arange(n), descriptors=desc.astype(np.float32), centroids=cents, sizes=np.full(n, 2 * half),
                     adjacency=np.zeros((n, n), bool), space="3d", names=[f"p{i}" for i in range(n)],
                     half_extents=np.full((n, 3), half), box_centers=cents.copy())


def _live_set(cents: np.ndarray, desc: np.ndarray) -> RegionSet:
    n = len(cents)
    cents = np.asarray(cents, float).reshape(n, 3)
    return RegionSet(ids=np.arange(n) + 1, descriptors=desc.astype(np.float32), centroids=cents,
                     sizes=np.full(n, 0.04), adjacency=np.zeros((n, n), bool), space="3d",
                     points=[c + np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]) for c in cents])


def _distinct_scene(rng, n: int = 8, D: int = 24):
    """Reference parts with unmistakable descriptors, spread over a machine-sized box (Y up, metres)."""
    desc = _unit_rows(rng.normal(size=(n, D)))
    cents = rng.uniform([-0.15, 0.0, -0.12], [0.15, 0.35, 0.12], (n, 3))
    return _ref_set(cents, desc), desc, cents


def _anchors(ref: RegionSet, parts, offset=(0.5, 0.0, -0.5)) -> list[dict]:
    return [{"id": f"a{r}", "part_id": int(ref.ids[r]), "offset": list(offset)} for r in parts]


# ----------------------------------------------------------------------------- A1: the upright model
def test_upright_fit_recovers_yaw_and_shift(rng):
    src = rng.uniform(-0.3, 0.3, (12, 3))
    R, t = yaw_rotation(np.radians(37.0)), np.array([0.2, -0.05, 0.4])
    m = fit_upright(src, src @ R.T + t, rng.uniform(0.2, 1.0, 12))
    assert m.kind == "upright3d"
    assert np.allclose(m.M, R, atol=1e-12) and np.allclose(m.t, t, atol=1e-12)
    assert m.yaw_deg() == pytest.approx(37.0) and m.tilt_deg() == pytest.approx(0.0, abs=1e-6)
    # a minimal sample is two points; `fit` dispatches on the kind
    m2 = fit("upright3d", src[:2], src[:2] @ R.T + t)
    assert MIN_SAMPLES["upright3d"] == 2 and np.allclose(m2.M, R, atol=1e-9) and np.allclose(m2.t, t, atol=1e-9)
    # the sign convention: a positive yaw about +Y takes +Z towards +X
    assert np.allclose(yaw_rotation(np.radians(90.0)) @ [0, 0, 1], [1, 0, 0], atol=1e-12)


def test_upright_fit_is_the_weighted_least_squares_yaw(rng):
    """Against a scan over the yaw: the closed form minimises the weighted squared residual, and a
    correspondence of weight zero has no say."""
    src = rng.uniform(-0.3, 0.3, (15, 3))
    dst = src @ yaw_rotation(np.radians(25.0)).T + [0.1, 0.0, -0.2] + rng.normal(0, 0.02, src.shape)
    w = rng.uniform(0.05, 1.0, 15)

    def cost(theta: float) -> float:
        wn = w / w.sum()
        R = yaw_rotation(theta)
        t = wn @ dst - R @ (wn @ src)
        return float(wn @ np.sum((src @ R.T + t - dst) ** 2, axis=1))

    m = fit_upright(src, dst, w)
    thetas = np.radians(np.linspace(15.0, 35.0, 4001))
    costs = [cost(t) for t in thetas]
    assert np.radians(m.yaw_deg()) == pytest.approx(thetas[int(np.argmin(costs))], abs=1e-4)
    assert cost(np.radians(m.yaw_deg())) <= min(costs) + 1e-12
    assert abs(fit_upright(src, dst).yaw_deg() - m.yaw_deg()) > 0.05  # uniform weights give another yaw here
    far = np.array([[0.3, 0.1, 0.3]]), np.array([[-2.0, 1.0, 3.0]])
    src2, dst2 = np.vstack([src, far[0]]), np.vstack([dst, far[1]])
    m0 = fit_upright(src2, dst2, np.append(w, 0.0))
    assert np.allclose(m0.M, m.M, atol=1e-12) and np.allclose(m0.t, m.t, atol=1e-12)
    assert abs(fit_upright(src2, dst2, np.append(w, 1.0)).yaw_deg() - m.yaw_deg()) > 1.0


def test_upright_fit_stays_a_pure_yaw_on_tilted_scaled_data(rng):
    src = rng.uniform(-0.3, 0.3, (40, 3))
    A = 1.15 * _rot_x(25.0) @ yaw_rotation(np.radians(-30.0))
    dst = src @ A.T + np.array([0.1, 0.2, -0.3]) + rng.normal(0, 0.003, src.shape)
    m = fit_upright(src, dst)
    assert np.allclose(m.M.T @ m.M, np.eye(3), atol=1e-12) and np.linalg.det(m.M) == pytest.approx(1.0)
    assert np.allclose(m.M @ UP, UP, atol=1e-12)
    assert m.scale() == pytest.approx(1.0) and m.tilt_deg() == pytest.approx(0.0, abs=1e-6)
    assert abs(m.yaw_deg() + 30.0) < 8.0  # the tilt and scale leak into the estimate, not into the model
    # the data really has what the model refuses: the free similarity finds the tilt and the scale
    free = fit("similarity3d", src, dst)
    assert free.tilt_deg() == pytest.approx(25.0, abs=1.0) and free.scale() == pytest.approx(1.15, abs=0.01)


def test_upright_fit_honours_another_up_axis(rng):
    up = (0.0, 0.0, 1.0)
    src = rng.uniform(-0.3, 0.3, (10, 3))
    R = yaw_rotation(np.radians(-50.0), up)
    m = fit_upright(src, src @ R.T + 0.1, up=up)
    assert np.allclose(m.M, R, atol=1e-12) and np.allclose(m.M @ up, up)
    assert m.yaw_deg(up) == pytest.approx(-50.0) and m.tilt_deg(up) == pytest.approx(0.0, abs=1e-6)
    assert m.tilt_deg() == pytest.approx(50.0)  # seen from +Y, the same rotation is a tilt


def test_model_angles():
    m = Model("similarity3d", 1.15 * _rot_x(56.0), np.zeros(3))
    assert m.tilt_deg() == pytest.approx(56.0) and m.scale() == pytest.approx(1.15)
    assert identity_model().yaw_deg() == 0.0 and identity_model().tilt_deg() == 0.0
    cam = Model("affine_camera", np.ones((2, 3)), np.zeros(2))
    assert np.isnan(cam.yaw_deg()) and np.isnan(cam.tilt_deg())


def test_vertical_sample_is_degenerate():
    """Two points on one vertical line say nothing about the yaw: no model, rather than an arbitrary one."""
    src = np.array([[0.1, 0.0, 0.2], [0.1, 0.3, 0.2]])
    assert fit_upright(src, src + [0.05, 0.0, 0.0]) is None
    assert fit("upright3d", src, src) is None
    nearly = src + [[0.0, 0, 0], [0.001, 0, 0]]  # 1 mm of horizontal offset over 30 cm of height
    assert fit_upright(nearly, nearly) is None
    # the target can be the degenerate side too
    spread = np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 0.0]])
    assert fit_upright(spread, src) is None
    assert fit_upright(spread, nearly) is None  # ... also 1 mm off the vertical, where a yaw could be computed
    assert fit_upright(spread, spread + 0.1) is not None
    # RANSAC over correspondences that all lie on one vertical line finds nothing ...
    col = np.stack([np.full(6, 0.1), np.linspace(0, 0.5, 6), np.full(6, 0.2)], 1)
    args = ("upright3d", col, col, np.ones(6), np.arange(6), 0.02)
    res = ransac_fit(*args, n_iter=50, live_groups=np.arange(6))
    assert res.model is None and res.source == "none" and res.n_inliers == 0
    # ... unless it is handed a hypothesis, which is scored as given
    res = ransac_fit(*args, n_iter=50, live_groups=np.arange(6), hypotheses=[identity_model()])
    assert res.source == "hypothesis" and res.hypothesis == 0 and res.n_inliers == 6 and not res.refined


def test_model_kind_picks_the_3d_alignment():
    assert model_kind("3d", "3d") == "upright3d"
    assert model_kind("3d", "3d", "upright") == "upright3d"
    assert model_kind("3d", "3d", "similarity") == "similarity3d"
    assert model_kind("3d", "2d") == "affine_camera" and model_kind("2d", "2d", "similarity") == "affine2d"
    with pytest.raises(ValueError):
        model_kind("3d", "3d", "affine")
    with pytest.raises(ValueError):
        model_kind("2d", "3d")


def test_similarity_plausibility_limits(rng):
    """The legacy similarity runs unconstrained by default and can be given tilt and scale limits."""
    src = rng.uniform(-0.3, 0.3, (10, 3))
    A = 1.15 * _rot_x(56.0)  # the alignment the first real run accepted
    dst = src @ A.T
    args = ("similarity3d", src, dst, np.ones(10), np.arange(10), 0.02)
    free = ransac_fit(*args, n_iter=50, live_groups=np.arange(10))
    assert free.model.tilt_deg() == pytest.approx(56.0, abs=1e-6) and free.n_inliers == 10
    assert ransac_fit(*args, n_iter=50, live_groups=np.arange(10), max_tilt_deg=20.0).model is None
    assert ransac_fit(*args, n_iter=50, live_groups=np.arange(10), scale_bounds=(0.9, 1.1)).model is None
    ok = ransac_fit(*args, n_iter=50, live_groups=np.arange(10), max_tilt_deg=60.0, scale_bounds=(0.8, 1.2))
    assert ok.n_inliers == 10
    # with a reference model the tilt is the one relative to it: an object known to lie at 56 degrees is not tilted
    lying = Model("pose", _rot_x(56.0), np.zeros(3))
    rel = ransac_fit(*args, n_iter=50, live_groups=np.arange(10), max_tilt_deg=20.0, yaw_reference=lying)
    assert rel.n_inliers == 10 and rel.model.tilt_deg() == pytest.approx(56.0, abs=1e-6)
    off = Model("pose", _rot_x(10.0), np.zeros(3))
    assert ransac_fit(*args, n_iter=50, live_groups=np.arange(10), max_tilt_deg=20.0, yaw_reference=off).model is None
    # the positional call of the first version still returns (model, inlier mask)
    model, inl = ransac("similarity3d", src, dst, np.ones(10), np.arange(10), 0.02, 50, np.random.default_rng(0),
                        np.arange(10))
    assert np.allclose(model.M, A, atol=1e-9) and inl.dtype == bool and inl.all()


def test_ransac_reports_one_to_one_inliers_and_the_winner(rng):
    src = rng.uniform(-0.3, 0.3, (8, 3))
    R, t = yaw_rotation(np.radians(20.0)), np.array([0.05, 0.0, -0.02])
    dst = src @ R.T + t
    # every reference region also has a second, wrong candidate: live region 0
    S, D = np.concatenate([src, src]), np.concatenate([dst, np.repeat(dst[:1], 8, 0)])
    groups, live = np.tile(np.arange(8), 2), np.concatenate([np.arange(8), np.zeros(8, int)])
    res = ransac_fit("upright3d", S, D, np.ones(16), groups, 0.02, 100, np.random.default_rng(0), live)
    assert res.source == "sample" and res.hypothesis is None
    assert res.model.yaw_deg() == pytest.approx(20.0, abs=1e-6)
    assert sorted(res.one_to_one.tolist()) == list(range(8)) and res.n_inliers == 8
    assert len(set(groups[res.one_to_one])) == len(set(live[res.one_to_one])) == 8
    assert res.score == pytest.approx(8.0)
    # the identity competes on the same score and loses to the true model here; no iterations = hypotheses only
    both = ransac_fit("upright3d", S, D, np.ones(16), groups, 0.02, 100, np.random.default_rng(0), live,
                      hypotheses=[identity_model()])
    assert both.source == "sample" and both.score == pytest.approx(res.score)
    only = ransac_fit("upright3d", S, D, np.ones(16), groups, 0.02, 0, None, live,
                      hypotheses=[identity_model(), Model("truth", R, t)])
    assert only.source == "hypothesis" and only.hypothesis == 1 and only.n_inliers == 8


def test_refit_that_lowers_the_score_is_not_accepted(rng):
    """A hypothesis from outside the model class fits better than its least-squares refit inside the class."""
    src = rng.uniform(-0.3, 0.3, (12, 3))
    truth = Model("similarity3d", 1.12 * _rot_x(10.0), np.array([0.01, 0.0, 0.0]))
    dst = truth(src)
    w, groups, thresh = np.ones(12), np.arange(12), 0.05
    kept = ransac_fit("upright3d", src, dst, w, groups, thresh, 0, None, groups, hypotheses=[truth])
    assert kept.model is truth and not kept.refined and kept.source == "hypothesis"
    assert kept.score == pytest.approx(12.0) and kept.n_inliers == 12
    # the refit it declined: the upright model through the same inliers scores lower
    refit = fit("upright3d", src[kept.one_to_one], dst[kept.one_to_one], w[kept.one_to_one])
    declined = ransac_fit("upright3d", src, dst, w, groups, thresh, 0, None, groups, hypotheses=[refit])
    assert declined.score < kept.score - 0.5
    # a refit that helps is taken: start from a slightly wrong yaw on upright data
    R = yaw_rotation(np.radians(15.0))
    start = Model("guess", yaw_rotation(np.radians(13.0)), np.zeros(3))
    better = ransac_fit("upright3d", src, src @ R.T, w, groups, thresh, 0, None, groups, hypotheses=[start])
    assert better.refined and better.source == "hypothesis" and better.model.yaw_deg() == pytest.approx(15.0, abs=1e-6)
    assert better.score == pytest.approx(12.0)


def _shared_region_problem(rng):
    """Eight reference regions on six live regions: regions 6 and 7 are further pieces of what live region 0
    shows, inliers a little off. The truth is an upright model; the starting guess is 2 cm off."""
    truth = Model("truth", yaw_rotation(np.radians(20.0)), np.array([0.05, 0.02, -0.03]))
    src = rng.uniform(-0.3, 0.3, (6, 3))
    src = np.vstack([src, src[0] + [0.012, 0.0, 0.0], src[0] + [0.0, 0.0, -0.015]])
    live = np.array([0, 1, 2, 3, 4, 5, 0, 0])
    dst = truth(src[:6])[live]
    w = np.append(1.0, rng.uniform(0.3, 0.9, 7))
    start = Model("guess", truth.M, truth.t + [0.02, 0.0, 0.0])
    return truth, src, dst, w, np.arange(8), live, start


def test_refit_support_and_weights(rng):
    """The kinds of the first version are refitted as it did, on the best-weighted inlier of every reference
    region; the upright model on its one-to-one inliers. Either refit is weighted."""
    truth, src, dst, w, groups, live, start = _shared_region_problem(rng)

    def run(kind, **kw):
        return ransac_fit(kind, src, dst, w, groups, 0.05, 0, None, live, hypotheses=[start], **kw)

    legacy = run("similarity3d")
    assert legacy.refined and legacy.source == "hypothesis" and sorted(legacy.one_to_one.tolist()) == list(range(6))
    per_region = fit("similarity3d", src, dst, w)  # all eight inliers, three of them on live region 0
    assert np.allclose(legacy.model.M, per_region.M, atol=1e-12) and np.allclose(legacy.model.t, per_region.t, atol=1e-12)
    assert not np.allclose(legacy.model.M, truth.M, atol=1e-4)  # the two extra pieces pull on it
    unweighted = fit("similarity3d", src, dst)
    assert not np.allclose(legacy.model.M, unweighted.M, atol=1e-5)
    strict = run("similarity3d", refit_on="one_to_one")
    assert np.allclose(strict.model.M, truth.M, atol=1e-9) and np.allclose(strict.model.t, truth.t, atol=1e-9)
    assert strict.refined and strict.score == pytest.approx(w[:6].sum()) and strict.score > legacy.score

    upright = run("upright3d")  # one-to-one by default: the six exact correspondences give the truth back
    assert upright.refined and np.allclose(upright.model.M, truth.M, atol=1e-9) and np.allclose(upright.model.t, truth.t)
    loose = run("upright3d", refit_on="per_reference")
    expected = fit_upright(src, dst, w)
    assert np.allclose(loose.model.M, expected.M, atol=1e-12) and np.allclose(loose.model.t, expected.t, atol=1e-12)
    assert not np.allclose(loose.model.t, fit_upright(src, dst).t, atol=1e-5)  # the refit is weighted
    with pytest.raises(ValueError):
        run("upright3d", refit_on="all")


def test_sample_must_beat_a_hypothesis_by_the_margin(rng):
    src = rng.uniform(-0.3, 0.3, (10, 3))
    shift = np.array([0.012, 0.0, 0.0])

    def run(**kw):
        return ransac_fit("upright3d", src, src + shift, np.ones(10), np.arange(10), 0.04, 200, np.random.default_rng(0),
                          np.arange(10), **kw)

    plain = run(hypotheses=[identity_model()])
    assert plain.source == "sample" and plain.score == pytest.approx(10.0)  # 10 against 10 * (1 - 0.3 ** 2) = 9.1
    held = run(hypotheses=[identity_model()], hypothesis_margin=1.5)
    # the hypothesis stays, and its refit on its own inliers finds the shift
    assert held.source == "hypothesis" and held.hypothesis == 0 and held.refined
    assert np.allclose(held.model.t, shift, atol=1e-9) and held.score == pytest.approx(10.0)
    assert run(hypothesis_margin=1.5).source == "sample"  # no hypothesis: nothing to beat


def test_chance_fit_deals_the_live_positions_out_again(rng, monkeypatch):
    src = rng.uniform(-0.3, 0.3, (9, 3))
    pos = rng.uniform(-0.3, 0.3, (5, 3))
    live = np.array([4, 4, 9, 9, 9, 2, 7, 7, 3])  # five live regions, some with several candidates
    index = {g: i for i, g in enumerate(sorted(set(live.tolist())))}
    dst = pos[[index[g] for g in live]]
    seen = {}

    def fake(kind, s, d, w, g, thresh, n_iter, r, live_groups, **options):
        seen.update(dst=d, options=options, kind=kind, n_iter=n_iter)
        return RansacResult(None, np.zeros(len(s), bool), np.zeros(0, int), 0.0)

    monkeypatch.setattr(geometry, "ransac_fit", fake)
    chance_fit("upright3d", src, dst, np.ones(9), np.arange(9), 0.02, 50, np.random.default_rng(3), live,
               hypotheses=[identity_model()], max_yaw_deg=45.0)
    assert seen["kind"] == "upright3d" and seen["n_iter"] == 50
    assert seen["options"] == {"max_yaw_deg": 45.0}  # the limits are kept, the hypotheses are not
    moved = {g: seen["dst"][live == g] for g in index}
    for g, rows in moved.items():
        assert np.allclose(rows, rows[0])  # a live region is still one place ...
        assert not np.allclose(rows[0], pos[index[g]])  # ... but never its own
    # ... and the places are the same ones: the live layout is kept
    assert sorted(map(tuple, np.round([rows[0] for rows in moved.values()], 9))) == sorted(map(tuple, np.round(pos, 9)))
    monkeypatch.undo()
    # nothing to shuffle: no chance model
    one = chance_fit("upright3d", src, np.repeat(pos[:1], 9, 0), np.ones(9), np.arange(9), 0.02, 50, None, np.zeros(9, int))
    assert one.model is None and one.score == 0.0
    assert chance_fit("upright3d", src, dst, np.ones(9), np.arange(9), 0.02, 50, None, None).score == 0.0
    # a real alignment stands far above what its shuffled problem supports
    truth = Model("truth", yaw_rotation(np.radians(40.0)), np.array([0.2, 0.0, 0.1]))
    args = ("upright3d", src, truth(src), np.ones(9), np.arange(9), 0.02, 200, np.random.default_rng(0), np.arange(9))
    assert ransac_fit(*args).score == pytest.approx(9.0)
    assert 0.0 < chance_fit(*args[:7], np.random.default_rng(0), args[8]).score <= 4.0


# ----------------------------------------------------------------------------- A2: matching
BOX = ([-0.15, 0.0, -0.12], [0.15, 0.35, 0.12])  # a machine-sized volume (Y up, metres)


def _oversplit_scene(seed: int, n_ref: int = 200, n_live: int = 22, D: int = 32, noise: float = 0.01,
                     pose: Model | None = None, truth: bool = False):
    """Cause 3 in miniature: a scan lifted into about 200 pieces against a frame with 22 segments, in the
    same canonical frame (the identity is exact up to ``noise``) or at ``pose``. Every reference piece looks
    like some live segment, so the tentative correspondences are mostly wrong; 60% of the pieces that are a
    segment look like it. With ``truth``, also the pieces that are segments and where those segments are."""
    rng = np.random.default_rng(seed)
    cents = rng.uniform(*BOX, (n_ref, 3))
    owners = rng.choice(n_ref, n_live, replace=False)
    live_c = cents[owners] + rng.normal(0, noise, (n_live, 3))
    concept = _unit_rows(rng.normal(size=(n_live, D)))
    looks = rng.integers(0, n_live, n_ref)
    for j, r in enumerate(owners):
        if rng.uniform() < 0.6:
            looks[r] = j
    desc = _unit_rows(concept[looks] + rng.normal(0, 0.12, (n_ref, D)))
    live_c = live_c if pose is None else pose(live_c)
    out = _ref_set(cents, desc, half=0.015), _live_set(live_c, concept)
    return (*out, owners, live_c) if truth else out


def _unrelated_scene(seed: int, n_ref: int = 200, n_live: int = 22, D: int = 32):
    """The same over-split look, with no correspondence at all: the live segments sit anywhere in the volume."""
    rng = np.random.default_rng(seed)
    cents, live_c = rng.uniform(*BOX, (n_ref, 3)), rng.uniform(*BOX, (n_live, 3))
    concept = _unit_rows(rng.normal(size=(n_live, D)))
    desc = _unit_rows(concept[rng.integers(0, n_live, n_ref)] + rng.normal(0, 0.12, (n_ref, D)))
    return _ref_set(cents, desc, half=0.015), _live_set(live_c, concept)


def test_oversplit_reference_free_similarity_tilts_canonical_upright_does_not():
    implausible = 0
    for seed in range(5):
        ref, live = _oversplit_scene(seed)
        legacy = match(ref, live, MatchConfig(geometry_3d="similarity", chance_margin=0.0))  # as in the first version
        m = legacy.model
        assert m is not None and legacy.n_inliers >= 4 and legacy.model_source == "ransac"  # nothing rejects it
        implausible += m.tilt_deg() > 15.0 or abs(m.scale() - 1.0) > 0.1
        # ... but the chance test: a fit to shuffled positions does about as well
        tested = match(ref, live, MatchConfig(geometry_3d="similarity"))
        assert tested.model is None and tested.support <= 1.5 * tested.chance_support
        res = match(ref, live, MatchConfig(canonical_frames=True))
        m = res.model
        assert abs(m.yaw_deg()) < 8.0, (seed, m.yaw_deg())
        assert m.tilt_deg() == pytest.approx(0.0, abs=1e-6) and m.scale() == pytest.approx(1.0)
        assert np.median(np.linalg.norm(m(ref.centroids) - ref.centroids, axis=1)) < 0.02, seed
        assert res.n_inliers >= 10 and res.model_source in ("canonical", "ransac")
    assert implausible >= 3, implausible


def test_oversplit_reference_identity_hypothesis_wins_on_score():
    ref, live = _oversplit_scene(0)
    res = match(ref, live, MatchConfig(canonical_frames=True))
    assert res.model_source == "canonical"  # the identity, refined on its own inliers
    assert res.model.kind in ("canonical", "upright3d") and abs(res.model.yaw_deg()) < 5.0
    # the inliers are one-to-one: never more than there are live regions
    assert 4 <= res.n_inliers <= len(live)
    back = rescore(res, 0.1, 0.5)
    assert back.model is res.model and back.model_source == "canonical" and back.n_inliers == res.n_inliers
    assert res.support > 1.5 * res.chance_support > 0.0  # the canonical frame passed the chance test, so it was refined
    assert (back.support, back.chance_support) == (res.support, res.chance_support)
    assert back.p_not_visible.shape == (len(ref),) and not np.allclose(back.p_not_visible, res.p_not_visible)
    for r in (0, 7, 50):
        assert back.p_not_visible[r] == next(c.prob for c in back.candidates[r] if c.live < 0)


def test_chance_support_is_not_an_alignment():
    """Cause 3, the inlier test. 200 pieces against 22 segments that correspond to nothing: one-to-one
    inliers alone accept a model every time, and a fit to shuffled positions finds as many."""
    for seed in range(3):
        ref, live = _unrelated_scene(seed)
        for geo in ("upright", "similarity"):
            counted = match(ref, live, MatchConfig(geometry_3d=geo, chance_margin=0.0))
            assert counted.model is not None and counted.n_inliers >= 4 and counted.chance_support is None, (seed, geo)
            res = match(ref, live, MatchConfig(geometry_3d=geo))
            assert res.model is None and res.model_source == "none" and res.predicted is None, (seed, geo)
            assert res.n_inliers == counted.n_inliers and res.support == pytest.approx(counted.support)
            assert 0.0 < res.support <= 1.5 * res.chance_support
    # where the pieces do correspond, the alignment is found without the canonical frame, and passes
    pose = Model("pose", yaw_rotation(np.radians(30.0)), np.array([0.4, 0.0, 0.2]))
    for seed in range(2):
        ref, live = _oversplit_scene(seed, pose=pose)
        res = match(ref, live, MatchConfig())
        assert res.model_source == "ransac" and res.support > 2.0 * res.chance_support, seed
        assert abs(res.model.yaw_deg() - 30.0) < 5.0
        assert np.median(np.linalg.norm(res.model(ref.centroids) - pose(ref.centroids), axis=1)) < 0.02, seed


def test_canonical_frame_holds_against_chance_samples():
    """Two machines of one kind: the layouts differ by a few centimetres and the canonical frame is the best
    rigid answer. Some sample always outscores it by a little; that is not a reason to leave it."""
    worse_before = 0
    for seed in (0, 1, 2, 3):
        ref, live, owners, live_c = _oversplit_scene(seed, noise=0.03, truth=True)
        res = match(ref, live, MatchConfig(canonical_frames=True))
        assert res.model_source == "canonical", seed
        assert np.array_equal(res.model.M, np.eye(3)) and np.array_equal(res.model.t, np.zeros(3))  # and not refitted
        # the first rule of this workstream: any higher score wins, and four one-to-one inliers accept it
        old = match(ref, live, MatchConfig(canonical_frames=True, chance_margin=0.0, canonical_margin=1.0))
        err = np.median(np.linalg.norm(old.model(ref.centroids[owners]) - live_c, axis=1))
        worse_before += err > np.median(np.linalg.norm(ref.centroids[owners] - live_c, axis=1)) + 0.05
    assert worse_before >= 1


def test_canonical_frame_gives_way_to_clear_evidence(rng):
    ref, desc, cents = _distinct_scene(rng, n=10)
    shift = np.array([0.012, 0.0, 0.0])
    live = _live_set(cents + shift, desc)  # canonical up to 12 mm: the identity keeps most of its score
    res = match(ref, live, MatchConfig(canonical_frames=True))
    assert res.model_source == "canonical" and res.n_inliers == 10
    assert np.allclose(res.model.t, shift, atol=1e-9) and res.model.yaw_deg() == pytest.approx(0.0, abs=1e-6)  # refined
    hair = match(ref, live, MatchConfig(canonical_frames=True, canonical_margin=1.0))
    assert hair.model_source == "ransac" and np.allclose(hair.model.t, shift, atol=1e-9)
    # 20 cm off, the identity has no support left and the data decide
    far = np.array([0.2, 0.0, 0.0])
    moved = match(ref, _live_set(cents + far, desc), MatchConfig(canonical_frames=True))
    assert moved.model_source == "ransac" and np.allclose(moved.model.t, far, atol=1e-9)


def test_inlier_threshold_survives_a_dominant_live_region(rng):
    """More than half of the reference pieces look like one live region: the spread of their best regions
    is zero, and the threshold used to be zero with it. No alignment could have an inlier."""
    n, n_same = 20, 11
    cents = rng.uniform(*BOX, (n, 3))
    concept = _unit_rows(rng.normal(size=(n - n_same + 1, 24)))
    looks = np.concatenate([np.zeros(n_same, int), np.arange(1, n - n_same + 1)])  # pieces 0..10 look like region 0
    desc = _unit_rows(concept[looks] + rng.normal(0, 0.02, (n, 24)))
    owners = np.concatenate([[0], np.arange(n_same, n)])  # region 0 is piece 0; the other nine have one piece each
    ref, live = _ref_set(cents, desc), _live_set(cents[owners] + rng.normal(0, 0.002, (10, 3)), concept)
    best = np.argmax(ref.descriptors @ live.descriptors.T, axis=1)
    assert _robust_scale(live.centroids[best]) == pytest.approx(1e-6)  # what the threshold was scaled by
    res = match(ref, live, MatchConfig())
    assert res.model_source == "ransac" and res.n_inliers == 10
    assert res.scale > 0.05  # the object's size again, not a micrometre
    assert abs(res.model.yaw_deg()) < 2.0 and np.linalg.norm(res.model(cents) - cents, axis=1).max() < 0.01
    legacy = match(ref, live, MatchConfig(geometry_3d="similarity", chance_margin=0.0))
    assert legacy.model is not None and legacy.n_inliers == 10


def _two_cluster_scene(rng):
    """Twelve reference pieces in two clumps, each clump looking like one of two live regions."""
    A, B = np.array([-0.1, 0.1, 0.0]), np.array([0.1, 0.12, 0.03])
    concept = np.eye(8)[:2]
    cents = np.concatenate([A + rng.normal(0, 0.004, (6, 3)), B + rng.normal(0, 0.004, (6, 3))])
    desc = _unit_rows(np.repeat(concept, 6, 0) + rng.normal(0, 0.02, (12, 8)))
    return _ref_set(cents, desc, half=0.01), _live_set(np.stack([A, B]), concept)


def test_min_inliers_counts_one_to_one_inliers(rng):
    ref, live = _two_cluster_scene(rng)
    res = match(ref, live, MatchConfig())
    # every reference piece is an inlier of the two-point model, but they share two live regions
    cr, cl = np.arange(12), np.repeat([0, 1], 6)
    fit2 = ransac_fit("upright3d", ref.centroids, live.centroids[cl], np.ones(12), cr, 0.03, 100, None, cl)
    assert len(np.unique(cr[fit2.inliers])) == 12  # what the first version counted: it accepted this model
    assert fit2.n_inliers == 2
    assert res.model is None and res.n_inliers == 2 and res.model_source == "none" and res.predicted is None
    assert res.chance_support is None  # too few inliers: the chance test did not have to run
    accepted = match(ref, live, MatchConfig(min_inliers=2, chance_margin=0.0))
    assert accepted.model is not None and accepted.n_inliers == 2 and accepted.model_source == "ransac"
    # two inliers are what a two-point model has by construction: with the chance test they are not enough
    assert match(ref, live, MatchConfig(min_inliers=2)).model is None
    # without a model nothing is placed for the pieces that got no region, and nothing is claimed for them
    pls = place_anchors(_anchors(ref, range(12)), ref, live, res)
    assert sorted(p.source for p in pls) == ["match"] * 2 + ["none"] * 10
    for p in pls:
        if p.source == "none":
            assert p.confidence == 0.0 and p.xyz is None and p.model_source == "none"
            assert p.p_not_visible == res.p_not_visible[p.ref_part] > 0.0


def test_canonical_yaw_limit_and_non_canonical_recovery(rng):
    ref, desc, cents = _distinct_scene(rng, n=10)
    R, t = yaw_rotation(np.radians(90.0)), np.array([0.5, 0.0, -0.3])
    live = _live_set(cents @ R.T + t, desc)
    free = match(ref, live, MatchConfig())
    assert free.model_source == "ransac" and free.n_inliers == 10
    assert free.model.yaw_deg() == pytest.approx(90.0, abs=1e-6) and np.allclose(free.model.t, t, atol=1e-9)
    assert list(free.assigned) == list(range(10))
    # declared canonical, a quarter turn is not a plausible alignment: the frame is trusted instead
    canon = match(ref, live, MatchConfig(canonical_frames=True))
    assert canon.model_source == "canonical" and canon.model.yaw_deg() == 0.0 and np.allclose(canon.model.t, 0.0)
    wide = match(ref, live, MatchConfig(canonical_frames=True, canonical_max_yaw_deg=120.0))
    assert wide.model_source == "ransac" and wide.model.yaw_deg() == pytest.approx(90.0, abs=1e-6)


def test_canonical_model_can_be_an_object_pose(rng):
    """A live frame in upright world coordinates: the canonical hypothesis is the object's pose there."""
    ref, desc, cents = _distinct_scene(rng, n=10)
    pose = Model("pose", yaw_rotation(np.radians(100.0)), np.array([1.0, 0.0, 2.0]))
    live = _live_set(pose(cents), desc)
    cfg = MatchConfig(canonical_frames=True)
    res = match(ref, live, cfg, canonical=pose)
    assert res.model_source == "canonical" and res.n_inliers == 10
    assert np.allclose(res.model.M, pose.M, atol=1e-9) and np.allclose(res.model.t, pose.t, atol=1e-9)
    # a single region supports no fit: the pose is the model of last resort
    one = match(ref, _live_set(pose(cents)[:1], desc[:1]), cfg, canonical=pose)
    assert one.model is pose and one.model_source == "canonical"
    # the argument is ignored unless the frames are declared canonical
    assert match(ref, live, MatchConfig(), canonical=pose).model_source == "ransac"
    # the yaw limit is measured from the pose: 30 degrees further on is a plausible alignment, 60 is not
    near = Model("near", yaw_rotation(np.radians(130.0)), np.array([1.1, 0.0, 1.9]))
    res = match(ref, _live_set(near(cents), desc), cfg, canonical=pose)
    assert res.model_source == "ransac" and res.model.yaw_deg() == pytest.approx(130.0, abs=1e-6)
    far = Model("far", yaw_rotation(np.radians(160.0)), np.array([1.1, 0.0, 1.9]))
    res = match(ref, _live_set(far(cents), desc), cfg, canonical=pose)
    assert res.model is pose and res.model_source == "canonical"


def test_match_passes_the_up_axis_on(rng):
    up = (0.0, 0.0, 1.0)
    ref, desc, cents = _distinct_scene(rng, n=10)  # read as a Z-up frame
    R = yaw_rotation(np.radians(30.0), up)
    live = _live_set(cents @ R.T + [0.3, -0.2, 0.0], desc)
    res = match(ref, live, MatchConfig(up_axis=up))
    assert res.model_source == "ransac" and res.n_inliers == 10
    assert np.allclose(res.model.M, R, atol=1e-9) and res.model.yaw_deg(up) == pytest.approx(30.0)
    # about +Y that turn is a tilt, which the upright model does not have
    plain = match(ref, live, MatchConfig())
    assert plain.model is None or plain.n_inliers < 10


def test_match_passes_the_similarity_limits_on(rng):
    ref, desc, cents = _distinct_scene(rng, n=10)
    live = _live_set(cents @ (1.15 * _rot_x(56.0)).T, desc)  # the alignment the first real run accepted
    free = match(ref, live, MatchConfig(geometry_3d="similarity"))
    assert free.model_source == "ransac" and free.n_inliers == 10
    assert free.model.tilt_deg() == pytest.approx(56.0, abs=1e-4) and free.model.scale() == pytest.approx(1.15, abs=1e-6)
    assert match(ref, live, MatchConfig(geometry_3d="similarity", max_tilt_deg=20.0)).model is None
    assert match(ref, live, MatchConfig(geometry_3d="similarity", scale_bounds=(0.9, 1.1))).model is None
    ok = match(ref, live, MatchConfig(geometry_3d="similarity", max_tilt_deg=60.0, scale_bounds=(0.8, 1.2)))
    assert ok.model_source == "ransac" and ok.n_inliers == 10


def test_canonical_frames_do_not_accept_a_tipped_similarity(rng):
    """Canonical frames are upright. The yaw of a model lying on its side or standing on its head reads as
    zero, so with the free similarity the tilt is limited as well."""
    ref, desc, cents = _distinct_scene(rng, n=10)
    for tip in (90.0, 180.0):
        live = _live_set(cents @ _rot_x(tip).T, desc)
        assert abs(Model("tipped", _rot_x(tip), np.zeros(3)).yaw_deg()) < 1e-6
        res = match(ref, live, MatchConfig(geometry_3d="similarity", canonical_frames=True))
        assert res.model_source == "canonical" and np.array_equal(res.model.M, np.eye(3)), tip
        # an explicit tilt limit takes the place of the default one
        wide = match(ref, live, MatchConfig(geometry_3d="similarity", canonical_frames=True, max_tilt_deg=181.0))
        assert wide.model_source == "ransac" and wide.model.tilt_deg() == pytest.approx(tip, abs=1e-4), tip
    # a small tilt is within the limit, as a small yaw is
    live = _live_set(cents @ _rot_x(20.0).T, desc)
    res = match(ref, live, MatchConfig(geometry_3d="similarity", canonical_frames=True))
    assert res.model_source == "ransac" and res.model.tilt_deg() == pytest.approx(20.0, abs=1e-4)


def test_two_dimensional_paths_ignore_the_3d_options(rng):
    from cwar.io.cameras import Camera

    ref, desc, cents = _distinct_scene(rng, n=10)
    cam = Camera.look_at([0.6, 0.5, 0.9], [0, 0.15, 0], width=640, height=480, fov_y_deg=50)
    uv, _ = cam.project(cents)
    live = RegionSet(ids=np.arange(10) + 1, descriptors=desc.astype(np.float32), centroids=uv, sizes=np.full(10, 12.0),
                     adjacency=np.zeros((10, 10), bool), space="2d")
    a = match(ref, live, MatchConfig())
    b = match(ref, live, MatchConfig(geometry_3d="similarity", canonical_frames=True, max_tilt_deg=1.0, scale_bounds=(1, 1)))
    assert a.model.kind == b.model.kind == "affine_camera" and a.model_source == b.model_source == "ransac"
    assert np.allclose(a.model.M, b.model.M) and list(a.assigned) == list(b.assigned) == list(range(10))
    assert a.n_inliers == 10  # one-to-one: ten parts on ten regions
    assert a.chance_support is None and b.chance_support is None  # the chance test is for 3D -> 3D only


def test_match_result_keeps_its_positional_constructor():
    from cwar.transfer.matching import Candidate

    cands = [[Candidate(0, 1.0, 0.7), Candidate(-1, 0.4, 0.3)], [Candidate(-1, 0.4, 1.0)]]
    res = MatchResult(np.array([0, -1]), np.array([0.7, 1.0]), cands, None, 0, 1.0, np.zeros((2, 1)), None)
    assert res.model_source == "none" and np.allclose(res.p_not_visible, [0.3, 1.0])
    p = Placement("a", 0, -1, None, None, None, 0.0, "none")
    assert p.p_not_visible is None and p.model_source is None and "p_not_visible" in p.to_dict()


# ----------------------------------------------------------------------------- A3: placement confidence
def _scene_with_hidden_part(rng, n: int = 8, hidden: int = 7):
    ref, desc, cents = _distinct_scene(rng, n)
    keep = [i for i in range(n) if i != hidden]
    return ref, _live_set(cents[keep], desc[keep]), hidden


def test_fallback_confidence_is_the_hit_rate_not_p_not_visible(rng):
    ref, live, hidden = _scene_with_hidden_part(rng)
    anchors = _anchors(ref, [0, hidden])
    cfg = MatchConfig(canonical_frames=True, fallback_hit_rate=0.11)
    res = match(ref, live, cfg)
    assert res.model is not None and res.assigned[hidden] == -1 and res.assigned[0] == 0
    matched, fallback = place_anchors(anchors, ref, live, res)
    p_null = next(c.prob for c in res.candidates[hidden] if c.live < 0)
    assert fallback.source == "geometry" and fallback.region == -1
    assert fallback.confidence == cfg.fallback_hit_rate == 0.11
    assert fallback.p_not_visible == p_null == res.p_not_visible[hidden]
    assert p_null > 0.5 and fallback.model_source == res.model_source
    # a matched part keeps the matcher's probability for its segment, and carries P(not visible) alongside
    assert matched.source == "match" and matched.confidence == float(res.confidence[0])
    assert matched.p_not_visible == res.p_not_visible[0] < 0.5
    # the candidate list is the matcher's, unchanged: for the fallback its first entry is "not visible"
    assert fallback.candidates[0]["region"] == -1 and fallback.candidates[0]["prob"] == p_null
    assert MatchConfig().fallback_hit_rate == 0.07 and MatchConfig().fallback_confidence == "hit_rate"

    legacy_res = match(ref, live, MatchConfig(canonical_frames=True, fallback_confidence="not_visible"))
    m2, f2 = place_anchors(anchors, ref, live, legacy_res)
    # the old number, exactly
    assert f2.source == "geometry" and f2.confidence == p_null == float(legacy_res.confidence[hidden])
    assert f2.p_not_visible == p_null and f2.xyz == fallback.xyz
    assert m2.confidence == matched.confidence and m2.xyz == matched.xyz

    with pytest.raises(ValueError):
        place_anchors(anchors, ref, live, match(ref, live, MatchConfig(canonical_frames=True, fallback_confidence="other")))


def test_unplaced_anchor_confidence(rng):
    """No model and no segment: nothing is placed. Confidence 0 now; P(not visible) in the legacy mode."""
    ref, live, hidden = _scene_with_hidden_part(rng)
    anchors = _anchors(ref, [hidden])
    res = match(ref, live, MatchConfig.adjacency_only())
    (p,) = place_anchors(anchors, ref, live, res)
    assert res.model is None and p.source == "none" and p.xyz is None and p.uv is None
    assert p.confidence == 0.0 and p.p_not_visible == res.p_not_visible[hidden] > 0.5 and p.model_source == "none"
    (q,) = place_anchors(anchors, ref, live, match(ref, live, MatchConfig.adjacency_only(fallback_confidence="not_visible")))
    assert q.source == "none" and q.confidence == p.p_not_visible


def test_canonical_frame_is_the_model_of_last_resort(rng):
    ref, desc, cents = _distinct_scene(rng)
    anchors = _anchors(ref, range(len(ref)))
    expected = {a["id"]: cents[r] + np.asarray(a["offset"]) * ref.half_extents[r] for r, a in enumerate(anchors)}
    for n_live in (2, 1, 0):  # too few live regions for min_inliers=4, down to none at all
        live = _live_set(cents[:n_live], desc[:n_live])
        cfg = MatchConfig(canonical_frames=True)
        res = match(ref, live, cfg)
        assert res.model_source == "canonical" and res.n_inliers == n_live  # the identity is exact on what is there
        assert np.array_equal(res.model.M, np.eye(3)) and np.array_equal(res.model.t, np.zeros(3))
        assert np.allclose(res.predicted, cents)
        pls = place_anchors(anchors, ref, live, res)
        assert [p.source for p in pls] == ["match"] * n_live + ["geometry"] * (len(ref) - n_live)
        for p in pls[n_live:]:
            assert np.allclose(p.xyz, expected[p.anchor_id]) and p.region == -1
            assert p.confidence == cfg.fallback_hit_rate and p.model_source == "canonical"
            assert p.p_not_visible == res.p_not_visible[p.ref_part] > 0.5
        # the same frames without the canonical assumption: no model, nothing placed for the missing parts
        plain = match(ref, live, MatchConfig())
        assert plain.model is None and plain.model_source == "none"
        assert all(p.source == "none" for p in place_anchors(anchors, ref, live, plain)[n_live:])
    # no geometry at all (the no_geometry ablation) means no canonical model either
    off = match(ref, _live_set(cents[:0], desc[:0]), MatchConfig.adjacency_only(canonical_frames=True))
    assert off.model is None and off.model_source == "none"


def test_frame_without_segments_reaches_the_canonical_last_resort(rng):
    """Through ``live_regions``, which the hand-built empty set of the test above does not exercise."""
    import torch

    from cwar.io.cameras import Camera
    from cwar.transfer.regions import live_regions

    ref, desc, cents = _distinct_scene(rng)
    anchors = _anchors(ref, range(len(ref)))
    cam = Camera.look_at([0.6, 0.5, 0.9], [0, 0.15, 0], width=64, height=48, fov_y_deg=50)
    depth = np.full((48, 64), 1.0)
    empty = live_regions(np.zeros((48, 64), np.int32), torch.zeros(48, 64, desc.shape[1]), cam, depth, use_3d=True)
    assert len(empty) == 0
    live = as_3d_frame(empty)
    assert len(live) == 0 and live.space == "3d" and live.centroids.shape == (0, 3)
    res = match(ref, live, MatchConfig(canonical_frames=True))
    assert res.model_source == "canonical" and np.allclose(res.predicted, cents)
    pls = place_anchors(anchors, ref, live, res, cam, depth)
    assert all(p.source == "geometry" and p.xyz is not None and len(p.uv) == 2 for p in pls)
    assert all(p.confidence == MatchConfig().fallback_hit_rate and p.p_not_visible == 1.0 for p in pls)
    # without the canonical assumption there is still nothing to place
    assert all(p.source == "none" for p in place_anchors(anchors, ref, live, match(ref, live, MatchConfig()), cam, depth))
    # sets that have regions, or are 3D already, pass through untouched
    full = _live_set(cents[:3], desc[:3])
    flat = RegionSet(ids=np.arange(3) + 1, descriptors=desc[:3].astype(np.float32), centroids=np.zeros((3, 2)),
                     sizes=np.ones(3), adjacency=np.zeros((3, 3), bool), space="2d")
    assert as_3d_frame(full) is full and as_3d_frame(flat) is flat and as_3d_frame(live) is live


# ----------------------------------------------------------------------------- A4: evaluation
def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5  # all tied
    assert auroc([0.1, 0.5, 0.5, 0.9], [0, 0, 1, 1]) == pytest.approx(0.875)  # one tied pair counts one half
    assert auroc([0.3, 0.1, 0.2], [True, False, False]) == 1.0
    assert np.isnan(auroc([0.1, 0.9], [1, 1])) and np.isnan(auroc([0.1, 0.9], [0, 0])) and np.isnan(auroc([], []))
    assert auroc([0.2, np.nan, 0.8], [0, 1, 1]) == 1.0  # non-finite scores are left out
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=300), rng.uniform(size=300) < 0.4
    pairs = (s[y][:, None] > s[~y][None, :]).mean()
    assert auroc(s, y) == pytest.approx(pairs)


def test_profile_reports_placement_source_per_class():
    recs = [{"error_class": "geometric", "source": "geometry", "confidence": 0.07}] * 6
    recs += [{"error_class": "geometric", "source": "match", "confidence": 0.8}] * 2
    recs += [{"error_class": "correct", "source": "match", "confidence": 0.9}] * 3
    recs += [{"error_class": "gross", "source": "nn", "confidence": 0.5},
             {"error_class": "missing", "source": "none", "confidence": 0.0}]
    s = summarize(recs)
    assert s["source_by_class"]["geometric"] == {"match": 0.25, "geometry": 0.75, "dense": 0.0, "other": 0.0, "n": 8}
    # both gradings of the confidence, over the 12 placed: on the part (11 of 12) and correct (3 of 12)
    assert s["ece_on_part"] == pytest.approx((6 * 0.93 + 2 * 0.2 + 3 * 0.1 + 1 * 0.5) / 12)
    assert s["ece_correct"] == pytest.approx((6 * 0.07 + 2 * 0.8 + 3 * 0.1 + 1 * 0.5) / 12)
    assert s["source_by_class"]["correct"] == {"match": 1.0, "geometry": 0.0, "dense": 0.0, "other": 0.0, "n": 3}
    assert s["source_by_class"]["gross"]["other"] == 1.0 and s["source_by_class"]["semantic"]["n"] == 0
    assert s["source_share"] == {"match": 5 / 12, "geometry": 6 / 12, "dense": 0.0, "other": 1 / 12, "n": 12}
    assert s["n"] == 13 and s["n_placed"] == 12 and s["class_counts"]["geometric"] == 8  # existing keys are intact
    assert summarize([])["source_share"]["n"] == 0
    # records written before placements carried a source still summarise
    assert summarize([{"error_class": "correct", "confidence": 0.9}])["source_by_class"]["correct"]["other"] == 1.0


def test_summarize_methods_grades_confidence_against_correct():
    from cwar.evaluation.run import ALL_METHODS, MATCHERS, summarize_methods, summary_markdown

    assert ALL_METHODS[0] == "full" and {"no_canonical", "free_similarity", "no_geometry", "appearance"} <= set(MATCHERS)
    assert MATCHERS["full"]().canonical_frames and not MATCHERS["no_canonical"]().canonical_frames
    assert MATCHERS["no_canonical"]().geometry_3d == "upright"
    legacy = MATCHERS["free_similarity"]()
    assert legacy.geometry_3d == "similarity" and not legacy.canonical_frames
    assert "canonical" in ALL_METHODS and ALL_METHODS.index("canonical") > ALL_METHODS.index("appearance")

    def rec(method, cls, source, conf):
        return {"method": method, "category": "c", "gt_visible": True, "error_class": cls, "source": source,
                "confidence": conf, "distance_m": 0.01,
                "placement_iou": (0.8 if cls == "correct" else 0.3) if source == "match" else float("nan"),
                "pck05": cls == "correct", "pck10": cls == "correct"}

    recs = ([rec("full", "correct", "match", 0.9)] * 4 + [rec("full", "semantic", "match", 0.6)] * 2
            + [rec("full", "geometric", "geometry", 0.07)] * 3 + [rec("full", "correct", "geometry", 0.07)]
            + [rec("canonical", "geometric", "canonical", 0.5)] * 2)
    out = summarize_methods(recs)
    assert list(out) == ["full", "canonical"]
    s = out["full"]["all"]
    assert s["n"] == 10 and s["correct"] == 0.5 and s["fallback_share"] == pytest.approx(0.4)
    assert s["by_source"]["geometry"] == {"n": 4, "share": 0.4, "correct": 0.25, "mean_confidence": pytest.approx(0.07)}
    assert s["by_source"]["match"]["n"] == 6 and s["by_source"]["match"]["correct"] == pytest.approx(4 / 6)
    assert s["auroc_correct"] == pytest.approx(auroc([0.9] * 4 + [0.6] * 2 + [0.07] * 4, [1] * 4 + [0] * 5 + [1]))
    # |0.9 - 1.0| * 0.4 + |0.6 - 0| * 0.2 + |0.07 - 0.25| * 0.4
    assert s["ece_correct"] == pytest.approx(0.04 + 0.12 + 0.072)
    assert {"ece", "on_part", "pck10", "placement_iou", "iou_vs_correct_part", "median_distance_m"} <= set(s)
    assert np.isnan(out["canonical"]["all"]["auroc_correct"]) and out["canonical"]["all"]["fallback_share"] == 0.0
    # nothing is unplaced here, so grading the placed anchors only changes nothing
    assert s["n_placed"] == 10 and s["auroc_correct_placed"] == pytest.approx(s["auroc_correct"])
    assert s["ece_correct_placed"] == pytest.approx(s["ece_correct"])
    md = summary_markdown(out)
    head = md.splitlines()[0]
    assert "| ECE | AUROC (placed) | ECE correct (placed) | fallback share |" in head and "| placement IoU |" in head
    assert md.splitlines()[2].endswith(f"| {s['auroc_correct_placed']:.2f} | {s['ece_correct_placed']:.2f} | 0.40 |")


def test_unplaced_anchors_do_not_grade_the_confidence():
    """An anchor that was not placed has confidence 0 and is never correct. Counted in, a method that places
    almost nothing has the best AUROC and ECE of the table whatever its confidences are worth."""
    from cwar.evaluation.run import summarize_methods, summary_markdown

    def rec(cls, source, conf):
        return {"method": "no_geometry", "category": "c", "gt_visible": True, "error_class": cls, "source": source,
                "confidence": conf, "distance_m": 0.01, "placement_iou": float("nan"), "pck05": False, "pck10": False}

    # six placements whose confidence is upside down, and 34 anchors left unplaced
    recs = ([rec("correct", "match", 0.3)] * 3 + [rec("gross", "match", 0.9)] * 3 + [rec("missing", "none", 0.0)] * 34)
    s = summarize_methods(recs)["no_geometry"]["all"]
    assert s["n"] == 40 and s["n_placed"] == 6 and s["missing"] == pytest.approx(34 / 40)
    assert s["auroc_correct"] == pytest.approx(auroc([0.3] * 3 + [0.9] * 3 + [0.0] * 34, [1] * 3 + [0] * 37))
    assert s["auroc_correct"] > 0.9
    assert s["auroc_correct_placed"] == 0.0  # every wrong placement outranks every right one
    assert s["ece_correct"] == pytest.approx((3 * 0.7 + 3 * 0.9) / 40)
    assert s["ece_correct_placed"] == pytest.approx((3 * 0.7 + 3 * 0.9) / 6)
    assert summary_markdown({"no_geometry": {"all": s}}).splitlines()[2].endswith("| 0.00 | 0.80 | 0.00 |")
    # a method that placed nothing has nothing to grade
    none = summarize_methods([rec("missing", "none", 0.0)] * 5)["no_geometry"]["all"]
    assert none["n_placed"] == 0 and np.isnan(none["auroc_correct_placed"]) and np.isnan(none["ece_correct_placed"])


def test_smoothed_hit_rate_starts_at_the_prior():
    from cwar.evaluation.run import smoothed_hit_rate

    assert smoothed_hit_rate(0, 0, 0.07) == pytest.approx(0.07)  # nothing seen: the default, not one half
    assert 0.06 < smoothed_hit_rate(0, 1, 0.07) == pytest.approx(1 / (1 + 1 / 0.07))  # one miss lowers it a little
    assert 0.13 < smoothed_hit_rate(1, 1, 0.07) == pytest.approx(2 / (1 + 1 / 0.07))  # and not to one third
    rates = [smoothed_hit_rate(0, n, 0.07) for n in range(0, 40)]
    assert all(a > b for a, b in zip(rates, rates[1:]))  # no jump anywhere
    assert smoothed_hit_rate(70, 1000, 0.07) == pytest.approx(0.07, abs=1e-3)
    assert smoothed_hit_rate(500, 1000, 0.07) == pytest.approx(0.5, abs=0.01)  # the data win in the end
    assert smoothed_hit_rate(0, 0, 0.5) == 0.5 and smoothed_hit_rate(3, 8, 0.5) == pytest.approx(4 / 10)  # add-one
    assert 0.0 < smoothed_hit_rate(0, 5, 0.0) < 1e-5 and smoothed_hit_rate(5, 5, 1.0) == 1.0


@pytest.fixture(scope="module")
def tiny_eval(tiny_data, tmp_path_factory):
    """The system evaluation on the tiny cabinet (oracle masks, handcrafted features, one target)."""
    from cwar.evaluation.run import EvalConfig, evaluate

    out = tmp_path_factory.mktemp("eval")
    methods = ("full", "no_canonical", "free_similarity", "no_geometry", "canonical", "manual")
    summary = evaluate(tiny_data["synth"], ["cabinet"], out,
                       EvalConfig(methods=methods, masks="gt", features="handcrafted", device="cpu"))
    records = [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"out": out, "summary": summary, "records": records, "methods": methods}


def test_evaluation_records_and_calibrated_hit_rate(tiny_eval, tiny_data):
    recs, summary = tiny_eval["records"], tiny_eval["summary"]
    assert {r["method"] for r in recs} == set(tiny_eval["methods"])
    fitted = summary["calibration"]["cabinet"]
    assert set(fitted) == {"full", "no_canonical", "free_similarity", "no_geometry"}
    for name, f in fitted.items():
        assert f["temperature"] > 0 and 0 < f["null_frac"] < 1
        # calibrate() and run() score placements with the same code: the calibration split's records give the fit back
        fb = [r for r in recs
              if r["method"] == name and r["split"] == "calib" and r["gt_visible"] and r["source"] == "geometry"]
        hits = sum(r["error_class"] == "correct" for r in fb)
        assert (f["n_fallback"], f["n_fallback_correct"]) == (len(fb), hits)
        assert f["fallback_prior"] == 0.07
        assert f["fallback_hit_rate"] == pytest.approx((hits + 1) / (len(fb) + 1 / 0.07))
        assert all(r["confidence"] == pytest.approx(f["fallback_hit_rate"]) for r in fb)
    assert fitted["full"]["n_fallback"] > 0 and fitted["no_geometry"]["n_fallback"] == 0
    assert fitted["no_geometry"]["fallback_hit_rate"] == pytest.approx(0.07)  # no fallback seen: the default rate
    for r in recs:
        if r["method"] in ("canonical", "manual"):
            assert r["p_not_visible"] is None and r["model_source"] is None and r["n_inliers"] is None
            assert r["support"] is None and r["chance_support"] is None
            continue
        assert 0.0 <= r["p_not_visible"] <= 1.0 and isinstance(r["n_inliers"], int)
        assert r["support"] >= 0.0 and (r["chance_support"] is None or r["chance_support"] >= 0.0)
        if r["method"] in ("free_similarity", "no_geometry"):
            assert r["chance_support"] is None  # the first version's acceptance, and no fit at all
        if r["model_source"] == "ransac" and r["method"] != "free_similarity":
            assert r["support"] > 1.5 * r["chance_support"]
        assert r["model_source"] in ("ransac", "canonical", "none")
        if r["source"] == "none":
            assert r["confidence"] == 0.0 and not r["placed"]
        if r["method"] == "full":
            assert r["model_source"] != "none" and r["source"] != "none"  # the canonical frame always places something
        if r["method"] == "no_geometry":
            assert r["model_source"] == "none" and r["source"] != "geometry"
    # the canonical baseline is the authored position, copied
    pos = {a["id"]: a["position"] for a in tiny_data["guidance"]["anchors"]}
    can = [r for r in recs if r["method"] == "canonical"]
    assert can and all(r["source"] == "canonical" and r["confidence"] == 0.5 for r in can)
    assert all(np.allclose(r["xyz"], pos[r["anchor"]]) for r in can)


def test_evaluation_summary_and_profiles(tiny_eval):
    summary, out = tiny_eval["summary"], tiny_eval["out"]
    assert list(summary["test"]) == list(tiny_eval["methods"])
    assert summary["config"]["fallback_confidence"] == "hit_rate"
    for m, cats in summary["test"].items():
        s = cats["all"]
        assert {"auroc_correct", "ece_correct", "by_source", "fallback_share", "ece", "correct", "pck10", "n_placed",
                "auroc_correct_placed", "ece_correct_placed"} <= set(s)
        assert s["n_placed"] == s["n"] - s["by_source"].get("none", {"n": 0})["n"]
        assert sum(v["n"] for v in s["by_source"].values()) == s["n"]
        assert sum(v["share"] for v in s["by_source"].values()) == pytest.approx(1.0)
    assert summary["test"]["full"]["all"]["fallback_share"] > 0.0
    assert summary["test"]["canonical"]["all"]["by_source"]["canonical"]["share"] == 1.0
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "AUROC (placed)" in md and "ECE correct (placed)" in md and "fallback share" in md
    assert "| free_similarity | cabinet |" in md
    prof = json.loads((out / "profile_full.json").read_text(encoding="utf-8"))
    by = prof["pooled"]["source_by_class"]
    assert set(by) == {"correct", "geometric", "semantic", "gross"}
    assert all(v["match"] + v["geometry"] + v["dense"] + v["other"] == pytest.approx(1.0) for v in by.values() if v["n"])
    assert prof["pooled"]["source_share"]["geometry"] > 0.0
    assert 0.0 <= prof["pooled"]["ece_correct"] <= 1.0 and 0.0 <= prof["pooled"]["ece_on_part"] <= 1.0


def _cabinet_eval(tiny_data, **kw):
    from cwar.evaluation.run import CategoryEval, EvalConfig
    from cwar.perception.features import build_extractor

    cfg = EvalConfig(masks="gt", features="handcrafted", device="cpu", **kw)
    return CategoryEval(tiny_data["synth"], "cabinet", cfg, build_extractor("handcrafted", "cpu"))


def test_fallback_hit_rate_counts_visible_anchors_only(tiny_data):
    """A fallback for an anchor that cannot be seen in the frame cannot be judged right or wrong there."""
    ce = _cabinet_eval(tiny_data, methods=("full",))
    seen = ce.calibrate()["full"]
    assert seen["n_fallback"] > 0
    truths = ce.anchor_truths
    ce.anchor_truths = lambda agt, cam, depth: [t and replace(t, visible=False) for t in truths(agt, cam, depth)]
    hidden = ce.calibrate()["full"]  # the same placements are made, none of them on an anchor that counts
    assert hidden["n_fallback"] == 0 and hidden["n_fallback_correct"] == 0
    assert hidden["fallback_hit_rate"] == pytest.approx(hidden["fallback_prior"]) and hidden["fallback_prior"] == 0.07
    assert (hidden["temperature"], hidden["null_frac"]) == (seen["temperature"], seen["null_frac"])


def test_evaluation_frame_without_segments(tiny_data):
    """Nothing segmented in a frame: the full method still points at the canonical position, and says how
    little that is worth; without the canonical frame nothing is placed."""
    ce = _cabinet_eval(tiny_data, methods=("full", "no_canonical"), calibrate=False, max_frames=2)
    ce.calibrate()
    ce.mask_fn = lambda fr, img: np.zeros(img.shape[:2], np.int32)
    recs = ce.run()
    full = [r for r in recs if r["method"] == "full"]
    assert full and all(r["source"] == "geometry" and r["model_source"] == "canonical" and r["placed"] for r in full)
    assert all(r["confidence"] == 0.07 and r["p_not_visible"] == 1.0 and r["n_inliers"] == 0 for r in full)
    plain = [r for r in recs if r["method"] == "no_canonical"]
    assert len(plain) == len(full) and all(r["source"] == "none" and r["confidence"] == 0.0 for r in plain)


def test_evaluation_legacy_confidence_can_still_be_produced(tiny_eval, tiny_data, tmp_path):
    """fallback_confidence="not_visible" reaches every matcher: a fallback reports P(not visible) again."""
    from cwar.evaluation.run import EvalConfig, evaluate

    summary = evaluate(tiny_data["synth"], ["cabinet"], tmp_path,
                       EvalConfig(methods=("full",), masks="gt", features="handcrafted", device="cpu",
                                  fallback_confidence="not_visible"))
    assert summary["config"]["fallback_confidence"] == "not_visible"
    legacy = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    now = [r for r in tiny_eval["records"] if r["method"] == "full"]
    assert len(legacy) == len(now)
    fallbacks = 0
    for a, b in zip(legacy, now):
        key = ("frame", "anchor", "source", "error_class")
        assert [a[k] for k in key] == [b[k] for k in key]
        assert a["p_not_visible"] == pytest.approx(b["p_not_visible"])
        if a["source"] == "geometry":
            fallbacks += 1
            assert a["confidence"] == pytest.approx(a["p_not_visible"]) and b["confidence"] != pytest.approx(a["confidence"])
        else:
            assert a["confidence"] == pytest.approx(b["confidence"])
    assert fallbacks > 0


def test_kabsch_is_unchanged_by_the_upright_model(rng):
    """The free similarity still goes through kabsch: same answer as before for the legacy kind."""
    src = rng.uniform(-0.3, 0.3, (9, 3))
    A = 0.9 * _rot_x(20.0) @ yaw_rotation(np.radians(40.0))
    R, t, s = kabsch(src, src @ A.T + 0.2, with_scale=True)
    m = fit("similarity3d", src, src @ A.T + 0.2)
    assert np.allclose(m.M, s * R) and np.allclose(m.M, A, atol=1e-9) and np.allclose(m.t, t)
