"""Dense spot matching (cwar.transfer.dense), plan item 6 of docs/real-capture-improvements.md.

The fixture tests run on the procedural cabinet of ``tiny_data`` with the model-free 18-D handcrafted
descriptor. That cabinet is uniformly brown with four identical hinges and two identical handles, so
appearance alone cannot tell the look-alikes apart; the tests say which numbers that limits.
"""
import os
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cwar.io.cameras import Camera
from cwar.perception.features import FeatureExtractor, HandcraftedFeatures
from cwar.transfer.baselines import RefFrame, SingleFrameNN, choose_reference_frame
from cwar.transfer.dense import (DenseConfig, DensePlacement, SpotDescriptors, SpotPrior, cached_spot_descriptors,
                                 descriptors_at, find_peaks, frames_key, place_dense, place_hybrid, pool_spot_descriptors,
                                 priors_from_placements, reference_frames, spot_cache_path, spot_visibility)
from cwar.transfer.placement import Placement
from cwar.util import load_json

CANDIDATE_KEYS = {"region", "region_id", "prob", "uv", "xyz"}
RAW = DenseConfig(max_confidence=1.0)  # the confidence mapping itself, without the ceiling


# ----------------------------------------------------------------------------- helpers
def sim_field(H: int, W: int, blobs: list[tuple[float, float, float]], bg: float = 0.1, sigma: float = 3.0,
              D: int = 6) -> torch.Tensor:
    """(H,W,D) unit features whose cosine similarity to e0 is ``bg`` plus a Gaussian bump per (u, v, peak)."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    S = np.full((H, W), bg)
    for bu, bv, peak in blobs:
        S = np.maximum(S, bg + (peak - bg) * np.exp(-0.5 * ((u - bu) ** 2 + (v - bv) ** 2) / sigma ** 2))
    f = np.zeros((H, W, D), np.float32)
    f[..., 0] = S
    f[..., 1] = np.sqrt(1.0 - S ** 2)
    return torch.as_tensor(f)


def toy_spots(ids=("s",), D: int = 6, n_views=None) -> SpotDescriptors:
    e0 = np.zeros((1, D), np.float32)
    e0[0, 0] = 1.0
    n = np.ones(len(ids), np.int64) if n_views is None else np.asarray(n_views, np.int64)
    return SpotDescriptors(list(ids), np.repeat(e0, len(ids), 0) * (n[:, None] > 0), [np.repeat(e0, k, 0) for k in n], n,
                           {"name": "toy", "dim": D})


def anchor(i: str, part: int = 0) -> dict:
    return {"id": i, "part_id": part}


def errors_3d(placements: list[Placement], X: np.ndarray, cam: Camera, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3D error of every placement whose true spot the frame sees (inf if it has no 3D point), and their indices."""
    _, _, ok = spot_visibility(cam, depth, X)
    idx = np.nonzero(ok)[0]
    e = [np.inf if placements[i].xyz is None else float(np.linalg.norm(np.asarray(placements[i].xyz) - X[i])) for i in idx]
    return np.array(e), idx


@pytest.fixture(scope="module")
def env(tiny_data):
    ext = HandcraftedFeatures(device="cpu")
    anchors = tiny_data["guidance"]["anchors"]
    train = list(reference_frames(tiny_data["ref"], "train"))
    test = list(reference_frames(tiny_data["ref"], "test"))
    X = np.array([a["position"] for a in anchors], float)
    return SimpleNamespace(ext=ext, anchors=anchors, train=train, test=test, X=X,
                           spots=pool_spot_descriptors(anchors, train, ext), dense=[ext.dense(f[1]) for f in test])


# ----------------------------------------------------------------------------- unit tests on toy data
def test_find_peaks_reports_distinct_peaks_not_shoulders():
    S = sim_field(60, 80, [(20, 30, 0.9), (60, 25, 0.7)], sigma=4.0)[..., 0]
    peaks = find_peaks(S.clone(), radius=8, k=3)
    assert [(u, v) for u, v, _ in peaks[:2]] == [(20, 30), (60, 25)]
    assert peaks[0][2] == pytest.approx(0.9, abs=1e-5) and peaks[1][2] == pytest.approx(0.7, abs=1e-5)
    # the shoulder of the first bump, just outside the radius, is higher than the background but is not a peak
    assert all(val < 0.11 for _, _, val in peaks[2:])
    flat = torch.full((20, 30), 0.5)
    flat[5:9, 5:9] = 0.8  # a plateau is one peak, not sixteen
    assert [p[2] for p in find_peaks(flat, radius=6, k=2)] == pytest.approx([0.8, 0.5])
    assert find_peaks(torch.full((10, 10), float("-inf")), radius=3, k=2) == []


def _brute_peaks(score: torch.Tensor, radius: int, k: int) -> list[tuple[int, int, float]]:
    """find_peaks spelled out pixel by pixel: local maxima of the square window, then greedy disc suppression."""
    s = score.numpy().copy()
    s[np.isnan(s)] = -np.inf
    H, W = s.shape
    c = np.full_like(s, -np.inf)
    for v in range(H):
        for u in range(W):
            window = s[max(0, v - radius): v + radius + 1, max(0, u - radius): u + radius + 1]
            if np.isfinite(s[v, u]) and s[v, u] >= window.max():
                c[v, u] = s[v, u]
    vv, uu = np.mgrid[0:H, 0:W]
    out = []
    for _ in range(k):
        v, u = divmod(int(np.argmax(c)), W)
        if not np.isfinite(c[v, u]):
            break
        out.append((u, v, float(c[v, u])))
        c[(vv - v) ** 2 + (uu - u) ** 2 <= radius ** 2] = -np.inf
    return out


def test_find_peaks_equals_the_definition_for_every_window_size():
    """The window maximum is built by doubling; every radius, masks and nan must give the plain definition."""
    g = torch.Generator().manual_seed(0)
    for trial, radius in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 40]):  # 40: wider than the map
        s = torch.nn.functional.avg_pool2d(torch.randn(1, 1, 23, 31, generator=g), 5, 1, 2)[0, 0]
        if trial % 3 == 1:
            s[torch.rand(23, 31, generator=g) < 0.4] = float("-inf")
        if trial % 3 == 2:
            s[4:9, 10:20] = float("nan")
        peaks = find_peaks(s.clone(), radius, 4)
        assert peaks == _brute_peaks(s, radius, 4) and len(peaks) >= 1
        assert peaks[0][2] == float(s[torch.isfinite(s)].max())  # the first peak is the maximum of the map


def test_confidence_reflects_peak_height_and_margin():
    sp, a = toy_spots(), [anchor("s")]
    q = lambda s: (s - RAW.sim_lo) / (RAW.sim_hi - RAW.sim_lo)  # noqa: E731
    one = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.65)]), cfg=RAW)[0]
    twin = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.65), (60, 30, 0.65)]), cfg=RAW)[0]
    weak = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.40)]), cfg=RAW)[0]
    flat = place_dense(a, sp, sim_field(60, 80, [], bg=0.75), cfg=RAW)[0]
    assert one.uv == [20.5, 30.5] and one.source == "dense" and one.region == -1 and one.region_id is None
    assert one.confidence == pytest.approx(q(0.65), abs=1e-3)  # no rival: the whole share
    assert twin.confidence == pytest.approx(q(0.65) / 2, abs=1e-3)  # a tie: at most an even chance
    assert [c["prob"] for c in twin.candidates[:2]] == pytest.approx([q(0.65) / 2] * 2, abs=1e-3)
    assert weak.confidence == pytest.approx(q(0.40), abs=2e-3) and weak.confidence < 0.1  # a clear peak, unlike the spot
    assert flat.confidence == pytest.approx(q(0.75) / RAW.n_peaks, abs=1e-3)  # no information: one of n_peaks equal spots
    # the raw quantities are reported with the placement, and the ceiling applies to the confidence only
    assert isinstance(one, DensePlacement) and one.similarity == pytest.approx(0.65, abs=1e-5)
    assert one.peak_share == pytest.approx(1.0, abs=1e-3) and one.raw_confidence == pytest.approx(one.confidence)
    capped = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.65)]))[0]
    assert capped.confidence == DenseConfig().max_confidence < capped.raw_confidence == pytest.approx(one.confidence)
    assert capped.candidates[0]["prob"] == capped.confidence and capped.to_dict()["raw_confidence"] == capped.raw_confidence
    low = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.40)]))[0]
    assert low.confidence == pytest.approx(weak.confidence)  # below the ceiling nothing changes
    # how many candidates are shown does not change the confidence, and the first candidate always carries it
    three = sim_field(60, 80, [(20, 30, 0.65), (60, 30, 0.63), (40, 10, 0.62)])
    shown = [place_dense(a, sp, three, cfg=DenseConfig(max_confidence=1.0, n_candidates=n))[0] for n in (0, 1, 2, 3, 4)]
    assert [len(p.candidates) for p in shown] == [1, 1, 2, 3, 4]
    assert all(p.confidence == pytest.approx(shown[0].confidence, abs=1e-12) and p.candidates[0]["prob"] == p.confidence
               for p in shown)
    assert 0.3 * q(0.65) < shown[0].confidence < 0.5 * q(0.65)  # three rivals: less than an even chance


def test_prior_chooses_the_pixel_but_never_raises_the_confidence():
    """Plan cause 5 must not come back through the prior: where the prior decides, the confidence is still
    that of the appearance, so a geometric guess cannot be reported as a confident match."""
    sp, a = toy_spots(), [anchor("s")]
    near_b = {"s": SpotPrior(uv=[58.0, 32.0], sigma=8.0)}
    q = lambda s: (s - RAW.sim_lo) / (RAW.sim_hi - RAW.sim_lo)  # noqa: E731
    twins = sim_field(60, 80, [(20, 30, 0.65), (60, 30, 0.65)])
    free, led = place_dense(a, sp, twins, cfg=RAW)[0], place_dense(a, sp, twins, prior=near_b, cfg=RAW)[0]
    assert led.uv == [60.5, 30.5]  # the prior tells look-alikes apart
    assert led.confidence == pytest.approx(free.confidence) and led.confidence <= free.confidence  # still an even chance
    # a match that is better by more than prior_weight wins wherever the prior points
    clear = place_dense(a, sp, sim_field(60, 80, [(20, 30, 0.9), (60, 30, 0.6)]), prior=near_b, cfg=RAW)[0]
    assert clear.uv == [20.5, 30.5]
    # within prior_weight the prior decides against the better-looking spot; the confidence says so, and the
    # better-looking spot is listed with the higher probability
    rivals = sim_field(60, 80, [(20, 30, 0.7), (60, 30, 0.6)])
    close, alone = place_dense(a, sp, rivals, prior=near_b, cfg=RAW)[0], place_dense(a, sp, rivals, cfg=RAW)[0]
    assert close.uv == [60.5, 30.5] and alone.uv == [20.5, 30.5]
    assert close.confidence < 0.5 * q(0.6) and close.confidence < alone.confidence
    better = close.candidates[1]
    assert better["uv"] == [20.5, 30.5] and better["prob"] == pytest.approx(alone.confidence, abs=1e-3)
    assert sum(c["prob"] for c in close.candidates) <= 1.0
    # no information in the frame (the same similarity everywhere): the prior picks its own centre and the
    # confidence stays that of one spot among equals, whatever the level of the similarity
    for bg in (0.5, 0.75, 0.8):
        blank = sim_field(60, 80, [], bg=bg)
        f, p = place_dense(a, sp, blank, cfg=RAW)[0], place_dense(a, sp, blank, prior=near_b, cfg=RAW)[0]
        assert np.allclose(p.uv, [58.0, 32.0], atol=1.0) and p.confidence <= f.confidence <= q(bg) / RAW.n_peaks + 1e-6
    # similarity poor everywhere: placed at the prior, with confidence 0
    nothing = place_dense(a, sp, sim_field(60, 80, [], bg=0.15), prior=near_b, cfg=RAW)[0]
    assert np.allclose(nothing.uv, [58.0, 32.0], atol=1.0) and nothing.confidence == 0.0
    assert place_dense(a, sp, twins, prior={"s": {"uv": [58.0, 32.0], "sigma": 8.0}}, cfg=RAW)[0].uv == led.uv  # dict form
    # a strong prior puts the placement in the dip between two close peaks, within reach of both: it is not
    # "the only peak around" (which would give it the whole share), it is a worse match than either of them
    pair = sim_field(60, 80, [(36, 30, 0.65), (44, 30, 0.65)], sigma=4.0)
    between = place_dense(a, sp, pair, prior={"s": SpotPrior(uv=[40.5, 30.5], sigma=2.0)},
                          cfg=DenseConfig(max_confidence=1.0, prior_weight=0.6))[0]
    assert abs(between.uv[0] - 40.5) <= 1.5 and between.uv[1] == 30.5 and between.similarity > RAW.sim_lo + 0.1
    assert between.peak_share < 0.1 and between.confidence < 0.1 * place_dense(a, sp, pair, cfg=RAW)[0].confidence
    # counting the prior as evidence is an explicit choice (prior_trust), not the default
    trusted = place_dense(a, sp, twins, prior=near_b, cfg=DenseConfig(max_confidence=1.0, prior_trust=1.0))[0]
    assert trusted.uv == led.uv and trusted.confidence > free.confidence + 0.2


def test_shares_are_one_distribution():
    """Two picks beside the same peak cannot both stand for it: the shares must still sum to at most 1."""
    from cwar.transfer.dense import _shares

    peaks = [(40, 30, 0.80), (10, 10, 0.50)]
    plain = _shares(peaks, peaks, radius=5, t=0.05)
    assert plain.sum() == pytest.approx(1.0) and plain[0] == pytest.approx(1.0 / (1.0 + np.exp(-6.0)))
    picks = [(37, 30, 0.79), (43, 30, 0.79), (10, 10, 0.50), (70, 50, 0.60)]  # two beside the best peak, one far from all
    share = _shares(picks, peaks, radius=5, t=0.05)
    assert share.sum() <= 1.0 and (share <= plain[0]).all()
    x = np.exp((np.array([0.79, 0.79, 0.50, 0.60]) - 0.80) / 0.05)
    assert share == pytest.approx(x / (1.0 + np.exp(-6.0) + x[1] + x[3]))  # the second and the last pick are extra


def test_xyz_prior_uses_camera_and_depth():
    cam = Camera.look_at([0.0, 0.0, 2.0], [0.0, 0.0, 0.0], width=80, height=60)
    depth = np.full((60, 80), 2.0, np.float32)
    sp, a = toy_spots(), [anchor("s")]
    twins = sim_field(60, 80, [(20, 30, 0.66), (60, 30, 0.65)])  # the left one looks slightly better
    X_b = cam.unproject(np.array([[60.5, 30.5]]), np.array([2.0]))[0]
    prior = {"s": SpotPrior(xyz=(X_b + [0.02, 0.0, 0.0]).tolist(), sigma=0.05)}
    free = place_dense(a, sp, twins, cam, depth, cfg=RAW)[0]
    with_depth = place_dense(a, sp, twins, cam, depth, prior=prior, cfg=RAW)[0]
    assert free.uv == [20.5, 30.5] and with_depth.uv == [60.5, 30.5] and np.allclose(with_depth.xyz, X_b, atol=1e-6)
    assert with_depth.confidence < free.confidence
    assert place_dense(a, sp, twins, cam, None, prior=prior)[0].uv == [60.5, 30.5]  # no depth: sigma converted to pixels
    # in 3D a pixel in front of the predicted spot is far from it, although it is near in the image:
    # the prior then favours neither twin, and the better-looking one wins as it does without a prior
    step = depth.copy()
    step[:, 40:] = 1.0
    stepped = place_dense(a, sp, twins, cam, step, prior=prior, cfg=RAW)[0]
    assert stepped.uv == [20.5, 30.5] and stepped.confidence == pytest.approx(free.confidence)
    trust = DenseConfig(max_confidence=1.0, prior_trust=1.0)
    assert place_dense(a, sp, twins, cam, depth, prior=prior, cfg=trust)[0].confidence > free.confidence + 0.1
    assert place_dense(a, sp, twins, cam, step, prior=prior, cfg=trust)[0].confidence == pytest.approx(free.confidence)
    with pytest.raises(ValueError, match="camera"):
        place_dense(a, sp, twins, prior=prior)


def test_roi_dtype_and_shape_checks():
    sp, a = toy_spots(), [anchor("s", part=4)]
    f = sim_field(60, 80, [(20, 30, 0.9), (60, 30, 0.7)])
    roi = np.ones((60, 80), bool)
    roi[:, :40] = False
    p = place_dense(a, sp, f, roi=roi)[0]
    assert p.uv == [60.5, 30.5] and p.ref_part == 4 and p.xyz is None
    none = place_dense(a, sp, f, roi=np.zeros((60, 80), bool))[0]
    assert none.source == "none" and none.confidence == 0.0 and none.uv is None and none.candidates == []
    assert place_dense(a, sp, f.half())[0].uv == [20.5, 30.5]  # half-precision features are accepted
    assert place_dense(a, sp, f, cfg=DenseConfig(score="max"))[0].uv == [20.5, 30.5]
    assert place_dense(a, sp, f, cfg=DenseConfig(score="max", view_chunk=0))[0].uv == [20.5, 30.5]  # read as 1
    with pytest.raises(ValueError, match="dimension"):
        place_dense(a, sp, torch.zeros(60, 80, 9))
    with pytest.raises(ValueError, match="roi"):
        place_dense(a, sp, f, roi=np.ones((30, 40), bool))
    with pytest.raises(ValueError, match="score"):
        place_dense(a, sp, f, cfg=DenseConfig(score="median"))


def test_descriptors_at_equals_dense_upsampling(rng):
    ext = HandcraftedFeatures(device="cpu")
    img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    grid = ext.extract(img)
    for size in ((60, 80), (120, 160)):
        dense = ext.dense(img, size=size)
        u, v = rng.integers(0, size[1], 200), rng.integers(0, size[0], 200)
        u[:2], v[:2] = [0, size[1] - 1], [0, size[0] - 1]  # corners: border handling
        assert torch.allclose(descriptors_at(grid, size, u, v), dense[v, u], atol=1e-4)


def test_place_hybrid_keeps_matches_and_replaces_fallbacks():
    sp = toy_spots(("s1", "s2", "s3"), n_views=[1, 1, 0])
    anchors = [anchor("s1", 3), anchor("s2", 5), anchor("s3", 6)]
    f = sim_field(60, 80, [(20, 30, 0.65), (60, 30, 0.65)])
    other = [{"region": 2, "region_id": 9, "prob": 0.3, "uv": [5.0, 5.0], "xyz": None}]
    part = [Placement(anchor_id="s1", ref_part=1, region=2, region_id=9, uv=[5.0, 5.0], xyz=None, confidence=0.8,
                      source="match"),
            Placement(anchor_id="s2", ref_part=7, region=-1, region_id=None, uv=[57.0, 33.0], xyz=None, confidence=0.6,
                      source="geometry", candidates=other),
            Placement(anchor_id="s3", ref_part=8, region=-1, region_id=None, uv=[10.0, 10.0], xyz=None, confidence=0.6,
                      source="geometry")]
    assert set(priors_from_placements(part[1:])) == {"s2", "s3"}
    out = place_hybrid(anchors, part, sp, f, sigma_px=8.0)
    assert out[0] is part[0]  # the matcher assigned a segment: untouched
    assert out[1].source == "dense" and out[1].uv == [60.5, 30.5]  # the geometric prediction chose between the twins
    # the confidence is that of the appearance (a tie between twins), under the ceiling; the prediction adds nothing
    alone = place_dense(anchors[1:2], sp, f)[0]
    assert isinstance(out[1], DensePlacement) and out[1].confidence == pytest.approx(alone.confidence)
    assert out[1].confidence <= DenseConfig().max_confidence
    assert out[1].raw_confidence == pytest.approx(alone.raw_confidence)
    assert out[1].similarity == pytest.approx(0.65, abs=1e-5) and out[1].peak_share == pytest.approx(0.5, abs=1e-3)
    assert out[1].ref_part == 7 and out[1].region == -1 and out[1].region_id is None
    assert set(out[1].candidates[0]) == CANDIDATE_KEYS and out[1].candidates[0]["uv"] == out[1].uv
    # every field the dense match does not set is carried over from the part placement, whatever fields exist
    changed = {"region", "region_id", "uv", "xyz", "confidence", "source", "candidates"}
    assert all(getattr(out[1], fd.name) == getattr(part[1], fd.name) for fd in fields(Placement) if fd.name not in changed)
    assert out[2] is part[2]  # no spot descriptor: the fallback stays
    with pytest.raises(ValueError, match="order"):
        place_hybrid(anchors[::-1], part, sp, f)


class _Colour(FeatureExtractor):
    """The pixel's colour as its descriptor, on a full-resolution grid (sampled by ``descriptors_at``)."""

    name, dim = "colour", 3

    def extract(self, image: np.ndarray) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.as_tensor(np.asarray(image[..., :3], np.float32)), dim=-1)


class _ColourOwnDense(_Colour):
    """The same with its own ``dense``, which makes pooling read the full dense tensor."""

    def dense(self, image, size=None, grid=None):
        return self.extract(image)


class _ColourGridDense(_Colour):
    """Its own ``dense`` too, but one that says it is the upsampled grid (as ``TiledDinov2Features`` does for
    its joined descriptor): pooling samples the grid and never asks for the tensor."""

    dense_is_upsampled_grid = True

    def dense(self, image, size=None, grid=None):
        raise AssertionError("pooling must sample the grid of an extractor whose dense is the upsampled grid")


@pytest.mark.parametrize("ext_cls", [_Colour, _ColourOwnDense, _ColourGridDense])
def test_pooling_window_leaves_out_pixels_of_another_surface(ext_cls):
    """A spot at a silhouette: the 3x3 window reaches over the edge, and the pixels beyond it (farther away,
    or without depth) must not be averaged into the descriptor."""
    cam = Camera.look_at([0.0, 0.0, 2.0], [0.0, 0.0, 0.0], width=80, height=60, name="v0")
    image = np.zeros((60, 80, 3), np.uint8)
    image[:, :41] = (255, 0, 0)  # the spot's surface, up to and including the spot's own column
    image[:, 41:] = (0, 255, 0)  # what lies behind the edge
    spot = {"id": "s", "position": cam.unproject(np.array([[40.5, 30.5]]), np.array([2.0]))[0].tolist()}
    ext = ext_cls(device="cpu")
    for beyond in (5.0, np.nan):
        depth = np.full((60, 80), 2.0, np.float32)
        depth[:, 41:] = beyond
        sp = pool_spot_descriptors([spot], [(cam, image, depth)], ext, window=1)
        assert sp.n_views.tolist() == [1] and np.allclose(sp.views[0][0], [1.0, 0.0, 0.0], atol=1e-6)
    # where the neighbours are on the same surface they are averaged in (this is what the depth test prevents above)
    level = [(cam, image, np.full((60, 80), 2.0, np.float32))]
    mixed = pool_spot_descriptors([spot], level, ext, window=1).views[0][0]
    assert mixed == pytest.approx(np.array([6.0, 3.0, 0.0]) / np.hypot(6.0, 3.0), abs=1e-6)
    assert np.allclose(pool_spot_descriptors([spot], level, ext, window=0).views[0][0], [1.0, 0.0, 0.0], atol=1e-6)


def test_max_scoring_covers_every_view_chunk(rng):
    """Real references pool 17 to 27 views, more than one chunk: the view that matches may be in any of them."""
    D, n = 12, 40
    views = rng.normal(size=(n, D)).astype(np.float32)
    views /= np.linalg.norm(views, axis=1, keepdims=True)
    mean = views.mean(0) / np.linalg.norm(views.mean(0))
    sp = SpotDescriptors(["s"], mean[None], [views], np.array([n]), {"name": "toy", "dim": D})
    live = rng.normal(size=(20, 30, D)).astype(np.float32)
    live /= np.linalg.norm(live, axis=-1, keepdims=True)
    brute = (live.reshape(-1, D) @ views.T).max(1).reshape(20, 30)
    for hit in (3, 17, 39):  # a live pixel that is exactly one reference view, in the first, second and last chunk of 16
        frame = live.copy()
        frame[11, 7] = views[hit]
        for chunk in (16, 7, 1, 64):
            p = place_dense([anchor("s")], sp, torch.as_tensor(frame), cfg=DenseConfig(score="max", view_chunk=chunk))[0]
            assert p.uv == [7.5, 11.5] and p.similarity == pytest.approx(1.0, abs=1e-5)
    v, u = np.unravel_index(int(np.argmax(brute)), brute.shape)
    p = place_dense([anchor("s")], sp, torch.as_tensor(live), cfg=DenseConfig(score="max", view_chunk=16))[0]
    assert p.uv == [u + 0.5, v + 0.5] and p.similarity == pytest.approx(float(brute.max()), abs=1e-5)


# ----------------------------------------------------------------------------- on the procedural fixture
def test_pooling_gives_unit_descriptors_that_identify_their_anchor(env):
    sp = env.spots
    assert sp.anchor_ids == [a["id"] for a in env.anchors] and sp.unseen() == []
    assert (sp.n_views >= 3).all()  # every authored spot is seen in several of the 16 training views
    assert np.allclose(np.linalg.norm(sp.mean, axis=1), 1.0, atol=1e-5)
    assert sp.dim == env.ext.dim and sp.feature["name"] == "handcrafted"
    own, other = [], []
    for i, v in enumerate(sp.views):
        assert v.shape == (sp.n_views[i], sp.dim) and len(sp.view_names[i]) == sp.n_views[i]
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        rest = [j for j in range(len(env.anchors)) if np.linalg.norm(env.X[j] - env.X[i]) > 1e-6]  # a2 and a5 share a spot
        m = v.mean(0)
        assert np.allclose(sp.mean[i], m / np.linalg.norm(m), atol=1e-6)  # the mean of all the views, renormalised
        own.append(float((v @ sp.mean[i]).mean()))
        other.append(float((v @ sp.mean[rest].T).mean()))
        assert own[-1] > other[-1]
    assert np.mean(own) > np.mean(other) + 0.05  # observed 0.90 against 0.77
    # the pooled views count exactly the views that pass the visibility test
    n = sum(spot_visibility(cam, depth, env.X)[2].astype(int) for cam, _, depth in env.train)
    assert sp.n_views.tolist() == n.tolist()


def test_pooled_view_is_recovered_to_the_pixel(env):
    """Convention check: with a one-pixel window and max-over-views scoring, the descriptor sampled from a
    view matches that view's own pixel exactly, so every placement must land on the pixel the spot projects to."""
    sp = pool_spot_descriptors(env.anchors, env.train, env.ext, window=0)
    n = 0
    for cam, img, depth in env.train[::3]:
        uv, _, ok = spot_visibility(cam, depth, env.X)
        pls = place_dense(env.anchors, sp, env.ext.dense(img), cam, depth, roi=np.isfinite(depth),
                          cfg=DenseConfig(score="max"))
        for i in np.nonzero(ok)[0]:
            assert np.abs(np.asarray(pls[i].uv) - uv[i]).max() <= 0.5 + 1e-6
            n += 1
    assert n >= 20


def test_same_instance_transfer_on_held_out_views(env, tiny_data):
    """Reference anchors placed on the 3 held-out test views of the reference itself, no prior.

    The check that the placement works is the distance to the nearest authored spot of the same kind of part:
    observed median 2.4 cm (9 of 16 within 3 cm), asserted below 3.5 cm. The distance to the anchor's own spot
    is not small (observed median 11.0 cm, 7 of 16 within 3 cm), and the cause is the fixture, not the pipeline
    (see the pixel-exact test above): the handcrafted descriptor sees colour and gradients in a few pixels,
    and the cabinet has four identical hinges and two identical handles, so a hinge step often lands on
    another hinge. With DINOv2 the plain median is 3.1 cm (test_same_instance_transfer_dinov2).
    """
    concept = {p["name"]: p["concept"] for p in load_json(tiny_data["ref"] / "object.json")["parts"]}
    kind = [concept[a["gt_part_name"]] for a in env.anchors]
    plain, alike = [], []
    for (cam, _, depth), dense in zip(env.test, env.dense):
        pls = place_dense(env.anchors, env.spots, dense, cam, depth, roi=np.isfinite(depth))
        assert all(p.source == "dense" and p.xyz is not None for p in pls)
        e, idx = errors_3d(pls, env.X, cam, depth)
        plain += e.tolist()
        alike += [min(np.linalg.norm(np.asarray(pls[i].xyz) - env.X[j]) for j in range(len(kind)) if kind[j] == kind[i])
                  for i in idx]
    plain, alike = np.array(plain), np.array(alike)
    print(f"\nsame instance, handcrafted: n={len(plain)} median {np.median(plain) * 100:.1f} cm, "
          f"{(plain < 0.03).sum()} within 3 cm; to a look-alike spot: median {np.median(alike) * 100:.1f} cm, "
          f"{(alike < 0.03).sum()} within 3 cm")
    assert len(plain) >= 12
    assert np.median(alike) < 0.035 and (alike < 0.03).mean() >= 0.5
    assert np.median(plain) < 0.15 and (plain < 0.03).sum() >= 6


def test_wrong_prior_never_raises_the_confidence(env):
    """Each anchor gets the authored spot of the anchor farthest from it as its prior, on the held-out views.
    Observed: 16 placements, 7 within 3 cm without a prior and 4 with the wrong one; the wrong prior moved 6
    and lowered the raw confidence of all 6 (mean 0.26 to 0.21). It can never raise it."""
    far = [int(np.argmax(np.linalg.norm(env.X - x, axis=1))) for x in env.X]
    prior = {a["id"]: SpotPrior(xyz=env.X[j].tolist(), sigma=0.05) for a, j in zip(env.anchors, far)}
    moved, n, hits = [], 0, [0, 0]
    for (cam, _, depth), dense in zip(env.test, env.dense):
        free = place_dense(env.anchors, env.spots, dense, cam, depth, roi=np.isfinite(depth), cfg=RAW)
        led = place_dense(env.anchors, env.spots, dense, cam, depth, roi=np.isfinite(depth), prior=prior, cfg=RAW)
        capped = place_dense(env.anchors, env.spots, dense, cam, depth, roi=np.isfinite(depth), prior=prior)
        e_free, idx = errors_3d(free, env.X, cam, depth)
        e_led, _ = errors_3d(led, env.X, cam, depth)
        hits = [hits[0] + int((e_free < 0.03).sum()), hits[1] + int((e_led < 0.03).sum())]
        for i in idx:
            n += 1
            assert led[i].confidence <= free[i].confidence + 1e-12
            assert capped[i].confidence <= min(led[i].confidence, DenseConfig().max_confidence) + 1e-12
            if led[i].uv != free[i].uv:
                moved.append((free[i].confidence, led[i].confidence))
    moved = np.array(moved)
    print(f"\nwrong prior: n={n}, within 3 cm {hits[0]} without and {hits[1]} with it; moved {len(moved)}, "
          f"their raw confidence {moved[:, 0].mean():.2f} -> {moved[:, 1].mean():.2f}")
    assert n >= 12 and len(moved) >= 3 and (moved[:, 1] < moved[:, 0]).all()


def test_prior_on_the_truth_never_hurts_and_roi_is_respected(env):
    cam, _, depth = env.test[0]
    dense, on_object = env.dense[0], np.isfinite(depth)
    free = place_dense(env.anchors, env.spots, dense, cam, depth, roi=on_object)
    e_free, idx = errors_3d(free, env.X, cam, depth)
    for prior in ({a["id"]: SpotPrior(xyz=a["position"], sigma=0.05) for a in env.anchors},
                  {a["id"]: SpotPrior(uv=cam.project(np.asarray(a["position"])[None])[0][0].tolist()) for a in env.anchors}):
        led = place_dense(env.anchors, env.spots, dense, cam, depth, roi=on_object, prior=prior)
        e_led, _ = errors_3d(led, env.X, cam, depth)
        print(f"\nprior on the truth ({'xyz' if next(iter(prior.values())).xyz else 'uv'}): "
              f"median {np.median(e_led) * 100:.2f} cm, max {e_led.max() * 100:.2f} cm; "
              f"without: median {np.median(e_free) * 100:.2f} cm, max {e_free.max() * 100:.2f} cm", end="")
        # observed on this frame (10 visible anchors): median 0.9 cm (xyz prior) and 1.3 cm (uv prior), worst 2.9 cm,
        # against a median of 4.9 cm and a worst of 99 cm without a prior
        assert (e_led <= e_free + 0.005).all()  # 5 mm: a uv prior orders pixels by image distance, not by 3D distance
        assert np.median(e_led) < 0.03 and e_led.max() < 0.06
        # the prior improves the placement, and still is not allowed to raise the confidence
        assert all(led[i].confidence <= free[i].confidence + 1e-12 for i in idx)
    xyz_led, _ = errors_3d(place_dense(env.anchors, env.spots, dense, cam, depth, roi=on_object,
                                       prior={a["id"]: SpotPrior(xyz=a["position"], sigma=0.05) for a in env.anchors}),
                           env.X, cam, depth)
    assert (xyz_led <= e_free + 1e-9).all()  # the 3D prior is monotone in exactly the error measured here
    # an roi that excludes the true spot (and the unconstrained placement) moves the placement into the roi
    uv_true, _, ok = spot_visibility(cam, depth, env.X)
    v, u = np.mgrid[0:cam.height, 0:cam.width] + 0.5
    for i in np.nonzero(ok)[0]:
        far_from_truth = np.hypot(u - uv_true[i, 0], v - uv_true[i, 1]) > 12
        roi = on_object & far_from_truth & (np.hypot(u - free[i].uv[0], v - free[i].uv[1]) > 12)
        p = place_dense([env.anchors[i]], env.spots, dense, cam, depth, roi=roi)[0]
        assert roi[int(p.uv[1]), int(p.uv[0])] and p.uv != free[i].uv
        assert all(roi[int(c["uv"][1]), int(c["uv"][0])] for c in p.candidates)


def test_save_load_round_trip_and_extractor_check(env, tmp_path, monkeypatch):
    path = env.spots.save(tmp_path / "sub" / "spots.npz")
    assert path == tmp_path / "sub" / "spots.npz" and list(path.parent.iterdir()) == [path]  # no temporary file left
    temporary, replace = [], os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: temporary.append(Path(a).name) or replace(a, b))
    env.spots.save(path), env.spots.save(path)
    assert len(set(temporary)) == 2 and list(path.parent.iterdir()) == [path]  # two writers never share a temporary file
    # the rename can fail (on Windows, while a reader holds the file open): the old file stays, nothing is left behind
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("in use")))
    with pytest.raises(PermissionError):
        env.spots.save(path)
    monkeypatch.undo()
    assert list(path.parent.iterdir()) == [path]
    back = SpotDescriptors.load(path, env.ext)
    assert back.anchor_ids == env.spots.anchor_ids and back.feature == env.spots.feature and back.meta == env.spots.meta
    assert np.array_equal(back.n_views, env.spots.n_views) and np.allclose(back.mean, env.spots.mean)
    assert all(np.allclose(a, b) for a, b in zip(back.views, env.spots.views)) and back.view_names == env.spots.view_names
    cam, _, depth = env.test[0]
    same = zip(place_dense(env.anchors, back, env.dense[0], cam, depth),
               place_dense(env.anchors, env.spots, env.dense[0], cam, depth))
    assert all(a.uv == b.uv and a.confidence == pytest.approx(b.confidence) for a, b in same)

    class Wider(HandcraftedFeatures):
        dim = 384

    with pytest.raises(ValueError, match="dim=18.*dim=384"):
        SpotDescriptors.load(path, Wider(device="cpu"))
    with pytest.raises(ValueError, match="name='handcrafted'.*name='dinov2'"):
        SpotDescriptors.load(path, {"name": "dinov2", "model": "facebook/dinov2-small", "dim": 18})
    with pytest.raises(ValueError, match="dimension"):
        place_dense(env.anchors, back, torch.zeros(cam.height, cam.width, 384), cam, depth)
    # numpy scalars as settings or in meta must not cost the pooling pass at save time
    odd = pool_spot_descriptors(env.anchors, env.train[:2], env.ext, tol=np.float32(0.03), window=np.int64(1))
    odd.meta.update({"count": np.int64(3), "where": tmp_path, "list": np.arange(2)})
    meta = SpotDescriptors.load(odd.save(tmp_path / "odd.npz")).meta
    assert meta["tol"] == pytest.approx(0.03) and type(meta["tol"]) is float and meta["window"] == 1
    assert meta["count"] == 3 and meta["where"] == tmp_path.as_posix() and meta["list"] == [0, 1]
    odd.meta["bad"] = object()
    with pytest.raises(TypeError, match="header"):
        odd.save(tmp_path / "bad.npz")
    assert not list(tmp_path.glob("bad.npz*"))  # nothing written, nothing left behind


def test_candidates_are_sorted_distinct_and_lead_with_the_placement(env):
    cfg = DenseConfig(n_candidates=3)
    radius = cfg.nms_radius * np.hypot(120, 160)
    n_multi = 0
    for (cam, _, depth), dense in zip(env.test, env.dense):
        for p in place_dense(env.anchors, env.spots, dense, cam, depth, roi=np.isfinite(depth), cfg=cfg):
            probs = [c["prob"] for c in p.candidates]
            assert 1 <= len(probs) <= 3 and all(set(c) == CANDIDATE_KEYS for c in p.candidates)
            assert probs == sorted(probs, reverse=True) and sum(probs) <= 1.0 + 1e-9 and min(probs) >= 0.0
            first = p.candidates[0]
            assert first["uv"] == p.uv and first["xyz"] == p.xyz and first["region"] == -1 and first["region_id"] is None
            assert first["prob"] == p.confidence and 0.0 <= p.confidence <= cfg.max_confidence + 1e-12
            assert p.confidence == pytest.approx(min(p.raw_confidence, cfg.max_confidence)) and 0.0 < p.peak_share <= 1.0
            uv = np.array([c["uv"] for c in p.candidates])
            assert all(np.linalg.norm(uv[i] - uv[j]) > radius - 1 for i in range(len(uv)) for j in range(i))
            assert all(c["xyz"] is None or np.allclose(cam.project(np.asarray(c["xyz"])[None])[0][0], c["uv"], atol=1e-6)
                       for c in p.candidates)
            n_multi += len(probs) > 1
    assert n_multi > 0
    # fewer or more candidates: the same placement with the same confidence
    cam, _, depth = env.test[0]
    runs = [place_dense(env.anchors, env.spots, env.dense[0], cam, depth, roi=np.isfinite(depth),
                        cfg=DenseConfig(n_candidates=n)) for n in (1, 2, 3)]
    for one, two, three in zip(*runs):
        assert one.uv == two.uv == three.uv and one.confidence == two.confidence == three.confidence
        assert one.candidates == three.candidates[:1] and two.candidates == three.candidates[:2]


def test_anchor_that_is_never_visible_gets_no_placement(env, tiny_data, tmp_path):
    b = load_json(tiny_data["ref"] / "object.json")["bounds"]
    inside = {"id": "hidden", "part_id": 0, "position": (0.5 * (np.asarray(b["min"]) + np.asarray(b["max"]))).tolist()}
    behind = {"id": "nowhere", "part_id": 0, "position": None}
    anchors = [env.anchors[0], inside, behind]
    sp = pool_spot_descriptors(anchors, env.train, env.ext)
    assert sp.n_views.tolist()[1:] == [0, 0] and sp.unseen() == ["hidden", "nowhere"] and sp.n_views[0] > 0
    assert sp.index("hidden") is None and sp.index(env.anchors[0]["id"]) == 0
    cam, _, depth = env.test[0]
    pls = place_dense(anchors + [{"id": "unknown", "part_id": 2}], sp, env.dense[0], cam, depth)
    assert [p.source for p in pls] == ["dense", "none", "none", "none"]
    assert all(p.confidence == 0.0 and p.uv is None and p.xyz is None and p.candidates == [] for p in pls[1:])
    assert [p.anchor_id for p in pls] == [env.anchors[0]["id"], "hidden", "nowhere", "unknown"]
    back = SpotDescriptors.load(sp.save(tmp_path / "unseen_spots.npz"))
    assert back.unseen() == ["hidden", "nowhere"] and back.views[1].shape == (0, sp.dim)


def test_reference_frames_render_depth_when_the_split_has_none(tiny_data, tmp_path):
    """A real instance has no depth files: depth then comes from the splat and must agree with the stored depth."""
    import shutil

    from cwar.io.cameras import load_cameras, save_cameras

    ref = tiny_data["ref"]
    cams = load_cameras(ref / "train" / "cameras.json")[:2]
    (tmp_path / "train" / "rgb").mkdir(parents=True)
    save_cameras(tmp_path / "train" / "cameras.json", cams)
    for c in cams:
        shutil.copy(ref / "train" / "rgb" / f"{c.name}.png", tmp_path / "train" / "rgb" / f"{c.name}.png")
    with pytest.raises(FileNotFoundError, match="splat.ply"):
        next(reference_frames(tmp_path, "train", device="cpu"))
    shutil.copy(ref / "splat.ply", tmp_path / "splat.ply")
    rendered = list(reference_frames(tmp_path, "train", device="cpu"))
    stored = list(reference_frames(ref, "train", max_views=16))[:2]
    assert len(rendered) == 2 and len(list(reference_frames(ref, "train", max_views=5))) == 5
    for (cam, img, d), (cam0, img0, d0) in zip(rendered, stored):
        assert cam.name == cam0.name and np.array_equal(img, img0) and d.shape == (cam.height, cam.width)
        both = np.isfinite(d) & np.isfinite(d0)
        assert (np.isfinite(d) == np.isfinite(d0)).mean() > 0.99 and np.abs(d - d0)[both].max() < 2e-3  # PNG depth is in mm


def test_cached_spot_descriptors_pool_once_and_notice_changes(env, tiny_data, tmp_path, monkeypatch):
    import cwar.transfer.dense as dense_mod

    calls = []
    pool = dense_mod.pool_spot_descriptors
    monkeypatch.setattr(dense_mod, "pool_spot_descriptors", lambda *a, **k: calls.append(1) or pool(*a, **k))
    path = tmp_path / "spots.npz"
    first = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, key="cabinet-doors", path=path)
    again = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, key="cabinet-doors", path=path)
    assert len(calls) == 1 and path.exists()
    assert np.allclose(first.mean, again.mean) and np.allclose(first.mean, env.spots.mean)
    assert again.meta["split"] == "train" and again.meta["key"] == "cabinet-doors"
    moved = [dict(a) for a in env.anchors]
    moved[0]["position"] = (np.asarray(moved[0]["position"]) + [0.0, 0.05, 0.0]).tolist()
    cached_spot_descriptors(tiny_data["ref"], moved, env.ext, key="cabinet-doors", path=path)  # re-authored: stale
    assert len(calls) == 2
    cached_spot_descriptors(tiny_data["ref"], moved, env.ext, key="cabinet-doors", path=path, window=0)  # other settings
    assert len(calls) == 3
    # another set of reference views is another file content: fewer views, or another split
    few = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=path, max_views=3)
    assert len(calls) == 4 and few.meta["n_frames"] == 3 and few.meta["max_views"] == 3
    full = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=path)
    assert len(calls) == 5 and full.meta["n_frames"] == 16 and full.n_views.tolist() == env.spots.n_views.tolist()
    held = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=path, split="test")
    assert len(calls) == 6 and held.meta["split"] == "test" and held.meta["n_frames"] == 3
    assert cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=path, split="test").meta == held.meta
    assert len(calls) == 6
    # a file that cannot be written does not cost the pooling pass
    monkeypatch.setattr(SpotDescriptors, "save", lambda self, path: (_ for _ in ()).throw(PermissionError("locked")))
    unsaved = cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=tmp_path / "locked.npz")
    assert len(calls) == 7 and np.allclose(unsaved.mean, env.spots.mean) and not (tmp_path / "locked.npz").exists()
    default = spot_cache_path(tiny_data["ref"], "cabinet-doors", env.ext)
    assert default.parent == tiny_data["ref"] / "spots" and default.name == "cabinet-doors__handcrafted.npz"
    dino = spot_cache_path("x", "espresso shot/1", {"name": "dinov2", "model": "facebook/dinov2-small", "short_side": 448})
    assert dino.name == "espresso_shot_1__dinov2-dinov2-small-448.npz"


def test_cache_of_one_tiling_is_never_served_to_another(env, tiny_data, tmp_path, monkeypatch):
    """A tiled extractor names its tiling in ``info()`` (``features.TiledDinov2Features``). Every tiling gets
    a file of its own, and a file of another tiling that sits at the given path is pooled again, not read."""
    import cwar.transfer.dense as dense_mod

    class Tiled(HandcraftedFeatures):
        def __init__(self, tiling: str) -> None:
            super().__init__(device="cpu")
            self.tiling = tiling

        def info(self) -> dict:
            return {**super().info(), "tiling": self.tiling}

    fine, coarse = Tiled("tile37-stride19-zoom4-4k"), Tiled("tile37-stride19-zoom2-4k")
    names = [spot_cache_path(tiny_data["ref"], "g", e).name for e in (env.ext, fine, coarse)]
    assert names == ["g__handcrafted.npz", "g__handcrafted-tile37-stride19-zoom4-4k.npz",
                     "g__handcrafted-tile37-stride19-zoom2-4k.npz"]
    calls = []
    pool = dense_mod.pool_spot_descriptors
    monkeypatch.setattr(dense_mod, "pool_spot_descriptors", lambda *a, **k: calls.append(1) or pool(*a, **k))
    path = tmp_path / "spots.npz"
    first = cached_spot_descriptors(tiny_data["ref"], env.anchors, fine, path=path)
    assert first.feature["tiling"] == "tile37-stride19-zoom4-4k" and len(calls) == 1
    cached_spot_descriptors(tiny_data["ref"], env.anchors, fine, path=path)
    assert len(calls) == 1  # the same tiling: read
    assert cached_spot_descriptors(tiny_data["ref"], env.anchors, coarse, path=path).feature["tiling"] == coarse.tiling
    assert len(calls) == 2  # another tiling: pooled again
    cached_spot_descriptors(tiny_data["ref"], env.anchors, env.ext, path=path)
    assert len(calls) == 3  # and no tiling is not a tiling either
    with pytest.raises(ValueError, match="pooled with tiling 'tile37-stride19-zoom4-4k' but the extractor has None"):
        first.check_extractor(env.ext)


def test_cache_does_not_serve_views_that_left_the_split(env, tiny_data, tmp_path, monkeypatch):
    """Evaluation leakage: frames moved out of train/ to be held out (plan item 8) must leave the descriptors,
    because a pooled view is matched to the pixel. The cache has to notice that the split changed."""
    import shutil

    import cwar.transfer.dense as dense_mod
    from cwar.io.cameras import load_cameras, save_cameras

    calls = []
    pool = dense_mod.pool_spot_descriptors
    monkeypatch.setattr(dense_mod, "pool_spot_descriptors", lambda *a, **k: calls.append(1) or pool(*a, **k))

    ref = tiny_data["ref"]
    cams = load_cameras(ref / "train" / "cameras.json")[:6]
    for sub in ("rgb", "depth"):
        (tmp_path / "train" / sub).mkdir(parents=True)
        for c in cams:
            shutil.copy(ref / "train" / sub / f"{c.name}.png", tmp_path / "train" / sub / f"{c.name}.png")
    save_cameras(tmp_path / "train" / "cameras.json", cams)
    path = spot_cache_path(tmp_path, "g", env.ext)
    before = cached_spot_descriptors(tmp_path, env.anchors, env.ext, key="g")
    key = frames_key(tmp_path)
    assert path.exists() and before.meta["frames_key"] == key and before.meta["n_frames"] == 6
    out = max(cams, key=lambda c: sum(c.name in names for names in before.view_names))  # the view most anchors use
    assert any(out.name in names for names in before.view_names)
    kept = [c for c in cams if c.name != out.name]
    save_cameras(tmp_path / "train" / "cameras.json", kept)  # held out
    assert frames_key(tmp_path) != key
    after = cached_spot_descriptors(tmp_path, env.anchors, env.ext, key="g")
    assert after.meta["n_frames"] == 5 and not any(out.name in names for names in after.view_names)
    assert SpotDescriptors.load(path).meta["frames_key"] == frames_key(tmp_path)  # and the file was replaced
    again = cached_spot_descriptors(tmp_path, env.anchors, env.ext, key="g")
    assert again.view_names == after.view_names and len(calls) == 2
    # a file written before the view set was recorded is stale, not trusted
    old = SpotDescriptors.load(path)
    del old.meta["frames_key"], old.meta["split"], old.meta["max_views"]
    old.save(path)
    assert "frames_key" in cached_spot_descriptors(tmp_path, env.anchors, env.ext, key="g").meta and len(calls) == 3
    # the key also follows the camera poses, the image and depth files, and the splat when depth is rendered from it
    key = frames_key(tmp_path)
    posed = [Camera.from_dict(c.to_dict()) for c in kept]
    posed[0].w2c[0, 3] += 0.01  # the same frames, registered again
    save_cameras(tmp_path / "train" / "cameras.json", posed)
    assert frames_key(tmp_path) != key
    key = frames_key(tmp_path)
    image = tmp_path / "train" / "rgb" / f"{kept[0].name}.png"
    image.write_bytes(image.read_bytes() + b"\0")
    assert frames_key(tmp_path) != key
    key = frames_key(tmp_path)
    assert frames_key(tmp_path, max_views=2) != key and frames_key(tmp_path, max_views=99) == key
    shutil.rmtree(tmp_path / "train" / "depth")
    no_splat = frames_key(tmp_path)
    shutil.copy(ref / "splat.ply", tmp_path / "splat.ply")
    with_splat = frames_key(tmp_path)
    os.utime(tmp_path / "splat.ply", ns=(1, 1))  # copied without its times (cp -r): the same splat
    assert frames_key(tmp_path) == with_splat
    splat = bytearray((tmp_path / "splat.ply").read_bytes())
    splat[-1] ^= 1  # retrained: same size, other contents
    (tmp_path / "splat.ply").write_bytes(bytes(splat))
    assert len({key, no_splat, with_splat, frames_key(tmp_path)}) == 4


# ----------------------------------------------------------------------------- cross-instance
def _target_truth(tiny_data, anchors) -> np.ndarray:
    agt = load_json(tiny_data["target"] / "object.json")["anchors_gt"]
    return np.array([agt[a["content"]["step"] - 1]["position"] for a in anchors], float)


def _cross_instance(tiny_data, ext, anchors, spots) -> dict:
    """Errors of dense matching (both scorings) and of SingleFrameNN on the target's live frames, same roi (valid depth)."""
    train = list(reference_frames(tiny_data["ref"], "train"))
    k = choose_reference_frame([f[0] for f in train], [f[2] for f in train], [np.asarray(a["position"]) for a in anchors])
    single = SingleFrameNN(RefFrame(train[k][0], ext.dense(train[k][1]), train[k][2], np.isfinite(train[k][2])), anchors)
    Xt = _target_truth(tiny_data, anchors)
    out = {"dense_mean": [], "dense_max": [], "single_frame": []}
    conf = {"mean": [], "max": []}
    for cam, img, depth in reference_frames(tiny_data["target"], "live"):
        dense, roi = ext.dense(img), np.isfinite(depth)
        nn = single.place(anchors, dense, roi)
        for p in nn:  # the baseline returns pixels only; give it the same depth lookup the evaluation uses
            if p.uv is not None and np.isfinite(depth[int(p.uv[1]), int(p.uv[0])]):
                p.xyz = cam.unproject(np.asarray(p.uv)[None], depth[int(p.uv[1]), int(p.uv[0])][None])[0].tolist()
        out["single_frame"] += errors_3d(nn, Xt, cam, depth)[0].tolist()
        for score in ("mean", "max"):
            pls = place_dense(anchors, spots, dense, cam, depth, roi=roi, cfg=DenseConfig(score=score))
            e, idx = errors_3d(pls, Xt, cam, depth)
            out[f"dense_{score}"] += e.tolist()
            conf[score] += [(pls[i].confidence, pls[i].raw_confidence) for i in idx]
    for score, c in conf.items():
        c, hit = np.array(c), np.array(out[f"dense_{score}"]) < 0.03
        print(f"\n  confidence, dense_{score}: mean {c[:, 0].mean():.2f} (raw {c[:, 1].mean():.2f}) at a hit rate of "
              f"{hit.mean():.2f}; raw on hits {c[hit, 1].mean():.2f}, on misses {c[~hit, 1].mean():.2f}", end="")
    return {k: np.array(v) for k, v in out.items()}


def _report(tag: str, res: dict) -> None:
    for name, e in res.items():
        print(f"\n{tag} {name}: n={len(e)} median {np.median(e) * 100:.1f} cm, within 3 cm {(e < 0.03).sum()}/{len(e)}, "
              f"within 5 cm {(e < 0.05).sum()}/{len(e)}", end="")
    print()


def test_cross_instance_against_single_frame_nn(env, tiny_data):
    """An experiment more than a test: cross-instance placement on the target's 4 live frames, against the
    single-view baseline. Observed with the handcrafted descriptor (31 visible placements): dense mean
    4 within 3 cm (median 37.0 cm), dense max 3 (41.5 cm), SingleFrameNN 6 (41.3 cm). Pooling does not help
    here: none of the three finds the spots on this fixture. The confidence is printed next to the hit rate
    (observed: mean 0.30 at a hit rate of 0.13; raw q * share 0.44 on hits and 0.39 on misses), because it is not
    calibrated and with this descriptor it is too high even under the ceiling. Only sanity is asserted."""
    res = _cross_instance(tiny_data, env.ext, env.anchors, env.spots)
    _report("cross-instance, handcrafted,", res)
    assert len(res["dense_mean"]) == len(res["single_frame"]) == len(res["dense_max"]) >= 20
    assert np.isfinite(res["dense_mean"]).all() and np.isfinite(res["dense_max"]).all()


def test_hybrid_with_the_part_matcher_on_live_frames(env, tiny_data):
    """The call sequence the evaluation and the server need: match parts, place anchors, then let dense
    matching take over every anchor the matcher did not assign, with the geometric prediction as prior."""
    from cwar.io.ply import load_gaussians_ply
    from cwar.pipeline import split_frames
    from cwar.synth.dataset import load_label_png
    from cwar.transfer.matching import MatchConfig, match
    from cwar.transfer.placement import place_anchors
    from cwar.transfer.regions import live_regions, reference_regions

    ref = reference_regions(tiny_data["partmap"], load_gaussians_ply(tiny_data["ref"] / "splat.ply").means)
    seen = set()
    live_frames = zip(split_frames(tiny_data["target"], "live"), reference_frames(tiny_data["target"], "live"))
    for fr, (cam, img, depth) in live_frames:
        dense = env.ext.dense(img)
        live = live_regions(load_label_png(fr["gt"]), dense, cam, depth, use_3d=True)
        part = place_anchors(env.anchors, ref, live, match(ref, live, MatchConfig()), cam, depth)
        out = place_hybrid(env.anchors, part, env.spots, dense, cam, depth, roi=np.isfinite(depth))
        assert [p.anchor_id for p in out] == [a["id"] for a in env.anchors]
        for p, q in zip(part, out):
            seen.add((p.source, q.source))
            if p.source == "match":
                assert q is p
            else:
                assert q.source == "dense" and q.ref_part == p.ref_part and q.xyz is not None
                assert isinstance(q, DensePlacement)
                assert 0.0 <= q.confidence <= min(q.raw_confidence, DenseConfig().max_confidence)
                assert q.p_not_visible == p.p_not_visible and q.model_source == p.model_source  # the matcher's verdict stays
                assert set(q.candidates[0]) == CANDIDATE_KEYS and q.to_dict()["source"] == "dense"
    assert ("match", "match") in seen
    print("\nhybrid on live frames: (part source, hybrid source) pairs seen:", sorted(seen))


def _dinov2_available() -> bool:
    from cwar.util import models_dir

    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (models_dir() / "dinov2-small" / "model.safetensors").exists()


@pytest.mark.models
@pytest.mark.slow
@pytest.mark.skipif(not _dinov2_available(), reason="needs the local DINOv2 weights")
def test_same_instance_transfer_dinov2(tiny_data):
    """The same held-out placement with the descriptor the method is meant for. Observed on the CPU
    (16 placements): median 3D error 3.1 cm with the pooled mean, 2.0 cm with max over views. The cross-instance
    numbers are printed for the record: dense mean 10 of 31 within 3 cm (median 8.9 cm), dense max 14 (4.0 cm),
    SingleFrameNN 9 (9.8 cm). 10 of 31 is where DenseConfig.max_confidence comes from, so it is asserted."""
    from cwar.perception.features import Dinov2Features

    ext = Dinov2Features(device="cpu")
    anchors = tiny_data["guidance"]["anchors"]
    X = np.array([a["position"] for a in anchors], float)
    spots = pool_spot_descriptors(anchors, reference_frames(tiny_data["ref"], "train"), ext)
    assert spots.unseen() == [] and spots.dim == 384
    med = {}
    for score in ("mean", "max"):
        e = []
        for cam, img, depth in reference_frames(tiny_data["ref"], "test"):
            pls = place_dense(anchors, spots, ext.dense(img), cam, depth, roi=np.isfinite(depth),
                              cfg=DenseConfig(score=score))
            e += errors_3d(pls, X, cam, depth)[0].tolist()
        med[score] = float(np.median(e))
        print(f"\nsame instance, dinov2, {score}: n={len(e)} median {med[score] * 100:.1f} cm, "
              f"{(np.array(e) < 0.03).sum()} within 3 cm", end="")
    assert med["mean"] < 0.045 and med["max"] < 0.035
    res = _cross_instance(tiny_data, ext, anchors, spots)
    _report("cross-instance, dinov2,", res)
    assert (res["dense_mean"] < 0.03).mean() >= DenseConfig().max_confidence - 0.07  # 10 of 31 = 0.32 observed
