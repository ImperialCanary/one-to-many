"""Tiled feature extraction (cwar.perception.features: tile_starts, stitch_tiles, HiresLookup,
TiledDinov2Features).

The stitching is tested with a model-free stand-in for the tokens; the extractor itself with the local
DINOv2-small weights on small synthetic images, on the CPU (skipped when the weights are not there).
"""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from cwar.perception.features import (Dinov2Features, HiresLookup, TiledDinov2Features, build_extractor, stitch_tiles,
                                      tile_starts, upsample)
from cwar.transfer.dense import SpotDescriptors, spot_cache_path

PATCH = 14


def _dinov2_available() -> bool:
    from cwar.util import models_dir

    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (models_dir() / "dinov2-small" / "model.safetensors").exists()


needs_dinov2 = pytest.mark.skipif(not _dinov2_available(), reason="needs the local DINOv2 weights")


def photo(rng, h: int, w: int) -> np.ndarray:
    """A synthetic photo with structure at several scales, so that tokens differ from cell to cell."""
    v, u = np.mgrid[0:h, 0:w].astype(float)
    img = np.stack([127 + 100 * np.sin(u / 5.0 + v / 11.0), 127 + 100 * np.cos(v / 7.0), 255.0 * u / w], -1)
    return np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)


def patch_means(tiles: torch.Tensor) -> torch.Tensor:
    """Stand-in for a model: the token of a cell is the mean colour of its own patch (and a bias), so it does
    not depend on which tile the cell was computed in."""
    m = F.avg_pool2d(tiles, PATCH)  # (B, 3, th, tw)
    return torch.cat([m, torch.ones_like(m[:, :1])], 1).permute(0, 2, 3, 1)


# ----------------------------------------------------------------------------- stitching, without a model
def test_tile_starts_cover_the_row_and_end_at_the_border():
    assert tile_starts(5, 8, 4) == [0] and tile_starts(8, 8, 4) == [0]  # one tile is enough
    assert tile_starts(9, 8, 4) == [0, 1]  # the last tile is moved back, not padded
    assert tile_starts(274, 37, 19)[-1] == 274 - 37 and len(tile_starts(274, 37, 19)) == 14  # a 4K frame, long side
    assert len(tile_starts(154, 37, 19)) == 8
    for n, tile, stride in ((10, 4, 2), (11, 4, 3), (23, 5, 5), (154, 37, 19), (40, 37, 19)):
        starts = tile_starts(n, tile, stride)
        covered = np.zeros(n, int)
        for s in starts:
            assert 0 <= s and s + tile <= n
            covered[s: s + tile] += 1
        assert covered.min() >= 1 and starts == sorted(set(starts))
        assert max(np.diff(starts), default=0) <= stride  # never further apart than asked


def test_one_tile_gives_the_tokens_of_the_image(rng):
    x = torch.as_tensor(rng.normal(size=(3, 5 * PATCH, 7 * PATCH)).astype(np.float32))
    calls = []

    def tokens_of(tiles):
        calls.append(tuple(tiles.shape))
        return patch_means(tiles)

    grid = stitch_tiles(x, tokens_of, PATCH, tile=8, stride=4)
    assert calls == [(1, 3, 5 * PATCH, 7 * PATCH)]  # the whole image, once
    assert torch.allclose(grid, F.normalize(patch_means(x[None])[0], dim=-1), atol=1e-6)


def test_tokens_that_do_not_depend_on_the_tile_come_back_unchanged(rng):
    """With a token that is a function of its own patch alone, every tile agrees, so any tiling gives the
    tokens of the image, whatever the batch size."""
    x = torch.as_tensor(rng.normal(size=(3, 9 * PATCH, 6 * PATCH)).astype(np.float32))
    want = F.normalize(patch_means(x[None])[0], dim=-1)
    for tile, stride, batch in ((4, 2, 1), (4, 2, 8), (4, 3, 3), (5, 5, 2), (6, 1, 4)):
        grid = stitch_tiles(x, patch_means, PATCH, tile, stride, batch)
        assert grid.shape == (9, 6, 4) and torch.allclose(grid, want, atol=1e-6), (tile, stride, batch)


def test_overlapping_tiles_average(rng):
    """Each tile answers with one vector of its own for all of its cells: a cell must hold the normalised
    mean of the vectors of the tiles that cover it, which are between one and six tiles."""
    gh, gw, tile, stride = 6, 7, 4, 2
    x = torch.zeros(3, gh * PATCH, gw * PATCH)
    at = [(r, c) for r in tile_starts(gh, tile, stride) for c in tile_starts(gw, tile, stride)]
    assert at == [(0, 0), (0, 2), (0, 3), (2, 0), (2, 2), (2, 3)]
    for k, (r, c) in enumerate(at):  # mark every tile's own top-left pixel with its number
        x[0, r * PATCH, c * PATCH] = k + 1
    own = F.normalize(torch.as_tensor(rng.normal(size=(len(at), 5)).astype(np.float32)), dim=-1)

    def tokens_of(tiles):
        k = tiles[:, 0, 0, 0].long() - 1
        return own[k][:, None, None, :].expand(-1, tile, tile, -1) * 3.0  # not unit: the stitching normalises

    grid = stitch_tiles(x, tokens_of, PATCH, tile, stride, batch=4)
    want = torch.zeros(gh, gw, 5)
    count = torch.zeros(gh, gw)
    for k, (r, c) in enumerate(at):
        want[r: r + tile, c: c + tile] += own[k]
        count[r: r + tile, c: c + tile] += 1
    assert sorted(count.unique().tolist()) == [1, 2, 3, 4, 6]
    assert torch.allclose(grid, F.normalize(want / count[..., None], dim=-1), atol=1e-6)
    assert torch.allclose(grid.norm(dim=-1), torch.ones(gh, gw), atol=1e-6)
    assert torch.allclose(grid[0, 0], own[0], atol=1e-6)  # a corner cell belongs to one tile


def test_lookup_finds_the_image_by_the_photo_and_refuses_an_unknown_photo(rng, tmp_path):
    small, big = photo(rng, 28, 42), photo(rng, 56, 84)
    Image.fromarray(small).save(tmp_path / "small.png")
    Image.fromarray(big).save(tmp_path / "big.png")
    look = HiresLookup("4k")
    look.add(tmp_path / "small.png", tmp_path / "big.png")
    assert len(look) == 1 and np.array_equal(look(small), big)
    assert np.array_equal(look(np.dstack([small, np.full(small.shape[:2], 255, np.uint8)])), big)  # alpha is ignored
    other = small.copy()
    other[0, 0, 0] ^= 1  # one bit of one pixel: another photo
    with pytest.raises(ValueError, match=r"no high-resolution image is registered for this photo \(42 x 28\)"):
        look(other)
    look.add(other, tmp_path / "small.png")  # an array works as well as a file
    assert len(look) == 2 and np.array_equal(look(other), small)


def test_settings_are_checked_before_the_model_is_loaded():
    with pytest.raises(ValueError, match="stride must be between 1 and the tile size"):
        TiledDinov2Features(device="cpu", tile=8, stride=9)
    with pytest.raises(ValueError, match="zoom must be positive"):
        TiledDinov2Features(device="cpu", zoom=0)
    with pytest.raises(ValueError, match="context is the share"):
        TiledDinov2Features(device="cpu", context=1.0)
    # a tile of no tokens is said as such, not as a wrong stride; a zoom without end is no zoom
    with pytest.raises(ValueError, match="tile must be at least 1 token"):
        TiledDinov2Features(device="cpu", tile=0)
    with pytest.raises(ValueError, match="zoom must be positive"):
        TiledDinov2Features(device="cpu", zoom=float("inf"))


# ----------------------------------------------------------------------------- cache names and the check
STANDARD = {"name": "dinov2", "model": "facebook/dinov2-small", "dim": 384, "short_side": 448}


def tiled_info(tiling: str, **more) -> dict:
    return {"name": "dinov2-tiled", "model": "facebook/dinov2-small", "dim": 384, "tiling": tiling, **more}


def test_cache_name_differs_per_setting_and_is_unchanged_without_tiling():
    # the standard extractor's file keeps the name it always had (the caches on disk are found again)
    assert spot_cache_path("inst", "espresso-basics-delonghi", STANDARD).name == \
        "espresso-basics-delonghi__dinov2-dinov2-small-448.npz"
    infos = [STANDARD, {**STANDARD, "short_side": 896},
             tiled_info("tile37-stride19-zoom4-4k"), tiled_info("tile37-stride19-zoom2-4k"),
             tiled_info("tile37-stride19-zoom4"), tiled_info("tile37-stride25-zoom4-4k"),
             tiled_info("tile74-stride37-zoom4-4k"),
             tiled_info("tile37-stride19-zoom4-4k-context0.5", dim=768, short_side=448),
             tiled_info("tile37-stride19-zoom4-4k-context0.25", dim=768, short_side=448),
             tiled_info("tile37-stride19-zoom4-4k-context0.5", dim=768, short_side=896)]
    names = [spot_cache_path("inst", "g", i).name for i in infos]
    assert len(set(names)) == len(names), names
    assert names[2] == "g__dinov2-tiled-dinov2-small-tile37-stride19-zoom4-4k.npz"
    assert names[7] == "g__dinov2-tiled-dinov2-small-448-tile37-stride19-zoom4-4k-context0.5.npz"


def test_descriptors_of_another_tiling_are_refused(tmp_path):
    def spots(info: dict) -> SpotDescriptors:
        d = info["dim"]
        return SpotDescriptors(["a"], np.eye(1, d, dtype=np.float32), [np.eye(1, d, dtype=np.float32)],
                               np.array([1]), dict(info))

    a, b = tiled_info("tile37-stride19-zoom4-4k"), tiled_info("tile37-stride19-zoom2-4k")
    path = spots(a).save(tmp_path / "a.npz")
    assert SpotDescriptors.load(path, a).feature == a
    with pytest.raises(ValueError, match="pooled with tiling 'tile37-stride19-zoom4-4k' but the extractor has "
                                         "'tile37-stride19-zoom2-4k'; pool them again"):
        SpotDescriptors.load(path, b)
    # tiles are DINOv2 tokens of the same length as the standard ones, and still other vectors: both ways refused
    with pytest.raises(ValueError, match="name='dinov2-tiled'.*name='dinov2'"):
        SpotDescriptors.load(path, STANDARD)
    with pytest.raises(ValueError, match="tiling None but the extractor has 'tile37-stride19-zoom4-4k'"):
        spots(STANDARD).check_extractor({**a, "name": "dinov2"})
    spots(STANDARD).check_extractor(STANDARD)  # no tiling on either side: as before


# ----------------------------------------------------------------------------- the extractor, DINOv2 on the CPU
@pytest.fixture(scope="module")
def standard():
    return Dinov2Features(device="cpu", short_side=56)


def tiled(**kw) -> TiledDinov2Features:
    return TiledDinov2Features(device="cpu", short_side=56, **kw)


def original_extract(ext: Dinov2Features, image: np.ndarray) -> torch.Tensor:
    """``Dinov2Features.extract`` as it was before tiling was added, line for line."""
    img = np.asarray(image)
    H, W = img.shape[:2]
    s = ext.short_side / min(H, W)
    gh, gw = max(1, round(H * s / ext.patch)), max(1, round(W * s / ext.patch))
    x = torch.as_tensor(np.array(img[..., :3], dtype=np.uint8), device=ext.device).permute(2, 0, 1).float() / 255.0
    x = F.interpolate(x[None], size=(gh * ext.patch, gw * ext.patch), mode="bilinear", align_corners=False,
                      antialias=True)[0]
    x = (x - ext.mean) / ext.std
    with torch.no_grad():
        out = ext.model(pixel_values=x[None]).last_hidden_state[0]
    return F.normalize(out[out.shape[0] - gh * gw:].reshape(gh, gw, -1), dim=-1)


@needs_dinov2
def test_tiling_off_is_unchanged(standard, rng):
    img = photo(rng, 70, 98)
    assert type(build_extractor("dinov2", "cpu")) is Dinov2Features  # nothing tiles unless it is asked to
    assert standard.info() == {"name": "dinov2", "model": "facebook/dinov2-small", "dim": 384, "short_side": 56}
    grid = standard.extract(img)
    assert grid.shape == (4, 6, 384) and torch.equal(grid, original_extract(standard, img))  # bit for bit
    assert torch.equal(standard.dense(img), upsample(grid, (70, 98)))


@needs_dinov2
def test_one_tile_equals_the_single_pass(standard, rng):
    img = photo(rng, 56, 84)  # 4 x 6 tokens at its own resolution
    single = standard.extract(img)
    ext = tiled()  # the default tile, 37 tokens, is larger than the image
    grid = ext.extract(img)
    assert grid.shape == single.shape == (4, 6, 384)
    assert torch.allclose(grid, single, atol=1e-5)
    assert ext.info() == {"name": "dinov2-tiled", "model": "facebook/dinov2-small", "dim": 384,
                            "tiling": "tile37-stride19-zoom1"}
    # the grid is used like any other: upsampled to the photo's size, one unit vector per pixel
    dense = ext.dense(img)
    assert dense.shape == (56, 84, 384) and torch.allclose(dense.norm(dim=-1), torch.ones(56, 84), atol=1e-5)


@needs_dinov2
def test_overlapping_tiles_average_the_tokens_of_each_tile(standard, rng):
    img = photo(rng, 6 * PATCH, 8 * PATCH)
    tile, stride = 4, 2
    grid = tiled(tile=tile, stride=stride, batch=3).extract(img)
    assert grid.shape == (6, 8, 384)
    total = torch.zeros(6, 8, 384)
    for r in tile_starts(6, tile, stride):
        for c in tile_starts(8, tile, stride):
            crop = img[r * PATCH: (r + tile) * PATCH, c * PATCH: (c + tile) * PATCH]  # 56 x 56: run as it is
            total[r: r + tile, c: c + tile] += standard.extract(crop)
    assert torch.allclose(grid, F.normalize(total, dim=-1), atol=1e-5)
    # and it is not what one pass over the whole image gives: a tile sees less
    whole = Dinov2Features(device="cpu", short_side=6 * PATCH).extract(img)
    assert whole.shape == grid.shape and not torch.allclose(grid, whole, atol=1e-3)


@needs_dinov2
def test_zoom_tiles_the_high_resolution_image_and_keeps_the_photo_size(standard, rng, tmp_path):
    big = photo(rng, 112, 168)
    small = np.asarray(Image.fromarray(big).resize((84, 56), Image.BOX))
    Image.fromarray(big).save(tmp_path / "big.png")
    look = HiresLookup("4k")
    look.add(small, tmp_path / "big.png")
    zoomed = tiled(tile=4, zoom=2.0, hires=look)
    grid = zoomed.extract(small)
    assert grid.shape == (8, 12, 384)  # twice the photo's 4 x 6 tokens
    # the same tokens as tiling the high-resolution image itself
    assert torch.allclose(grid, tiled(tile=4).extract(big), atol=1e-5)
    assert zoomed.dense(small).shape == (56, 84, 384)  # cameras, depth and labels stay those of the photo
    assert zoomed.info()["tiling"] == "tile4-stride2-zoom2-4k"
    with pytest.raises(ValueError, match="no high-resolution image is registered"):
        zoomed.extract(photo(rng, 56, 84))
    # without a source the photo itself is enlarged: same grid size, no detail added, and the name says so
    plain = tiled(tile=4, zoom=2.0)
    assert plain.extract(small).shape == (8, 12, 384) and plain.info()["tiling"] == "tile4-stride2-zoom2"


@needs_dinov2
def test_a_high_resolution_image_of_another_shape_is_refused(rng, tmp_path):
    """A frame registered the wrong way up, or the frame of another camera: resized to the photo's shape it would
    give tokens of a squeezed image without a word. One pixel of rounding in the stored photo is not that."""
    small = photo(rng, 56, 84)
    look = HiresLookup("4k")
    ext = tiled(tile=4, zoom=2.0, hires=look)
    Image.fromarray(photo(rng, 168, 112)).save(tmp_path / "turned.png")  # portrait, for a landscape photo
    look.add(small, tmp_path / "turned.png")
    with pytest.raises(ValueError, match=r"high-resolution image of this photo is 112 x 168, not the shape of the "
                                         r"photo \(84 x 56\)"):
        ext.extract(small)
    Image.fromarray(photo(rng, 112, 170)).save(tmp_path / "rounded.png")  # 170 / 2 = 85: stored as 84 or 85
    look.add(small, tmp_path / "rounded.png")
    assert ext.extract(small).shape == (8, 12, 384)


@needs_dinov2
def test_context_joins_whole_frame_and_tile_tokens(standard, rng):
    img = photo(rng, 6 * PATCH, 8 * PATCH)
    tiles = tiled(tile=4).extract(img)
    whole = upsample(standard.extract(img), (6, 8))  # the standard extractor at its short side, on the tile grid
    c = 0.25
    fused = tiled(tile=4, context=c)
    grid = fused.extract(img)
    assert fused.dim == 768 and grid.shape == (6, 8, 768)
    assert torch.allclose(grid.norm(dim=-1), torch.ones(6, 8), atol=1e-5)
    assert torch.allclose(grid[..., :384], math.sqrt(c) * whole, atol=1e-5)
    assert torch.allclose(grid[..., 384:], math.sqrt(1 - c) * tiles, atol=1e-5)
    # the cosine of two joined descriptors is the weighted sum of the two cosines
    a, b = (0, 0), (4, 6)
    cos = float(grid[a] @ grid[b])
    assert cos == pytest.approx(c * float(whole[a] @ whole[b]) + (1 - c) * float(tiles[a] @ tiles[b]), abs=1e-5)
    assert fused.info() == {"name": "dinov2-tiled", "model": "facebook/dinov2-small", "dim": 768, "short_side": 56,
                            "tiling": "tile4-stride2-zoom1-context0.25"}
    # ``dense`` of the joined descriptor: the values of the stock upsampling, in a layout that flattens without a copy
    dense = fused.dense(img)
    assert dense.shape == (6 * PATCH, 8 * PATCH, 768) and dense.is_contiguous()
    assert torch.allclose(dense, upsample(grid, (6 * PATCH, 8 * PATCH)), atol=1e-6)
    assert torch.allclose(fused.dense(img, size=(30, 40)), upsample(grid, (30, 40)), atol=1e-6)
    assert torch.allclose(fused.dense(img, grid=grid), dense, atol=1e-6)
    plain = tiled(tile=4)  # without the whole-frame half it is the stock dense itself
    assert torch.equal(plain.dense(img), upsample(plain.extract(img), (6 * PATCH, 8 * PATCH)))
    names = {spot_cache_path("inst", "g", e).name for e in (standard, tiled(tile=4), fused, tiled(tile=4, context=0.5),
                                                             tiled(tile=4, zoom=2.0), tiled(tile=5))}
    assert len(names) == 6  # one cache file per setting
