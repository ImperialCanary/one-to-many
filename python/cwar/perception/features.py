"""Dense per-pixel descriptors.

* :class:`Dinov2Features` -- DINOv2 patch tokens (the proposal's descriptor), bilinearly upsampled.
* :class:`TiledDinov2Features` -- the same tokens at the scale of a frame's high-resolution image, computed
  in overlapping tiles and stitched into one grid; optionally joined with the whole-frame tokens.
* :class:`HandcraftedFeatures` -- model-free colour/gradient descriptor for fast offline tests.
* :class:`ConceptOracleFeatures` -- synthetic-only: one-hot part *concept* from ground truth, so that
  repeated parts (left/right pedal) are indistinguishable by appearance by construction. Used to
  test that adjacency and geometry, not appearance, resolve repeated-part confusion.

Every extractor returns an L2-normalised (h, w, D) torch grid; ``dense`` upsamples to (H, W, D).
"""
from __future__ import annotations

import hashlib
import math
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import torch.nn.functional as F

from ..util import get_device, resolve_model


class FeatureExtractor:
    name: str = "base"
    dim: int = 0

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(get_device(device))

    def extract(self, image: np.ndarray) -> torch.Tensor:  # (h, w, D)
        raise NotImplementedError

    @torch.no_grad()
    def dense(self, image: np.ndarray, size: tuple[int, int] | None = None, grid: torch.Tensor | None = None) -> torch.Tensor:
        """(H, W, D) normalised features at image resolution (or `size` = (H, W))."""
        if grid is None:
            grid = self.extract(image)
        H, W = size if size is not None else image.shape[:2]
        return upsample(grid.to(self.device), (H, W))

    def info(self) -> dict:
        return {"name": self.name, "dim": self.dim}


def upsample(grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    x = grid.permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return F.normalize(x[0].permute(1, 2, 0), dim=-1)


def masked_mean(dense: torch.Tensor, mask: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Mean descriptor over a boolean (H, W) mask, re-normalised."""
    m = torch.as_tensor(np.asarray(mask), device=dense.device, dtype=torch.bool)
    if m.sum() == 0:
        return torch.zeros(dense.shape[-1], device=dense.device)
    return F.normalize(dense[m].mean(0), dim=0)


def pool_labels(dense: torch.Tensor, labels: np.ndarray, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mask-pooled descriptors for labels 1..n of an (H, W) label map. Returns (n, D) and pixel counts."""
    lab = torch.as_tensor(np.asarray(labels), device=dense.device, dtype=torch.long).reshape(-1)
    if n is None:
        n = int(lab.max().item()) if lab.numel() else 0
    D = dense.shape[-1]
    flat = dense.reshape(-1, D)
    sums = torch.zeros(n + 1, D, device=dense.device)
    sums.index_add_(0, lab.clamp(0, n), flat)
    counts = torch.bincount(lab.clamp(0, n), minlength=n + 1).float()
    desc = F.normalize(sums[1:], dim=1)
    return desc.cpu().numpy(), counts[1:].cpu().numpy()


class Dinov2Features(FeatureExtractor):
    name = "dinov2"

    def __init__(self, model: str = "facebook/dinov2-small", device: str | None = None, short_side: int = 448) -> None:
        super().__init__(device)
        from transformers import AutoModel

        self.model_name = model
        self.model = AutoModel.from_pretrained(resolve_model(model)).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)
        self.patch = int(self.model.config.patch_size)
        self.short_side = short_side
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> torch.Tensor:
        img = np.asarray(image)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        H, W = img.shape[:2]
        s = self.short_side / min(H, W)
        gh, gw = max(1, round(H * s / self.patch)), max(1, round(W * s / self.patch))
        x = torch.as_tensor(np.array(img[..., :3], dtype=np.uint8), device=self.device).permute(2, 0, 1).float() / 255.0
        x = F.interpolate(x[None], size=(gh * self.patch, gw * self.patch), mode="bilinear", align_corners=False,
                          antialias=True)[0]
        x = (x - self.mean) / self.std
        out = self.model(pixel_values=x[None]).last_hidden_state[0]
        tokens = out[out.shape[0] - gh * gw:]  # drop CLS (and register tokens, if any)
        return F.normalize(tokens.reshape(gh, gw, -1), dim=-1)

    def info(self) -> dict:
        return {"name": self.name, "model": self.model_name, "dim": self.dim, "short_side": self.short_side}


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    """Where tiles of ``tile`` cells start so that they cover a row of ``n`` cells: every ``stride`` cells,
    and the last one moved back so that it ends at the border (it overlaps its neighbour by more instead
    of being padded). One tile at 0 when a tile is at least as long as the row."""
    if n <= tile:
        return [0]
    return list(range(0, n - tile, stride)) + [n - tile]


@torch.no_grad()
def stitch_tiles(x: torch.Tensor, tokens_of, patch: int, tile: int, stride: int, batch: int = 8) -> torch.Tensor:
    """One (gh, gw, D) grid of unit tokens for an image, from the tokens of its overlapping tiles.

    ``x`` is the image as (3, gh * patch, gw * patch). It is cut into tiles of ``tile`` x ``tile`` tokens
    (shorter along a side that has fewer tokens than a tile), ``stride`` tokens apart (``tile_starts``), and
    ``tokens_of`` maps a batch of them (B, 3, th * patch, tw * patch) to their tokens (B, th, tw, D). A cell
    that several tiles cover gets the mean of their unit tokens, renormalised: a token near the edge of one
    tile, where it sees half of its surroundings, is near the middle of the next. When one tile covers the
    image the result is the tokens of the image itself.
    """
    gh, gw = x.shape[1] // patch, x.shape[2] // patch
    th, tw = min(tile, gh), min(tile, gw)
    at = [(r, c) for r in tile_starts(gh, th, stride) for c in tile_starts(gw, tw, stride)]
    total = None
    for k in range(0, len(at), batch):
        part = at[k: k + batch]
        tiles = torch.stack([x[:, r * patch: (r + th) * patch, c * patch: (c + tw) * patch] for r, c in part])
        tokens = F.normalize(tokens_of(tiles).float(), dim=-1)
        if total is None:
            total = torch.zeros(gh, gw, tokens.shape[-1], device=tokens.device)
        for (r, c), t in zip(part, tokens):
            total[r: r + th, c: c + tw] += t
    return F.normalize(total, dim=-1)  # the sum of unit tokens, normalised, is their normalised mean


def _load_rgb(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


class HiresLookup:
    """The high-resolution image of a stored photo, found by the photo's own pixels.

    The pooling and the evaluation hand an extractor a photo as an array and nothing else, so the array is
    the key (SHA-1 of its shape and bytes). ``add`` registers a stored photo, as a file or as its array,
    with the file of its high-resolution image; calling the lookup with that photo returns the image as an
    RGB array. A photo that was never registered is an error and not a silent fall back to the photo
    itself: descriptors of two scales must not mix. ``name`` goes into the extractor's ``info()`` and so
    into the name of a spot cache.
    """

    def __init__(self, name: str = "hires") -> None:
        self.name = name
        self.files: dict[str, str] = {}

    @staticmethod
    def key(image: np.ndarray) -> str:
        a = np.asarray(image)
        a = np.ascontiguousarray(a if a.ndim == 2 else a[..., :3], dtype=np.uint8)
        return hashlib.sha1(str(a.shape).encode() + a.tobytes()).hexdigest()

    def add(self, photo, hires_file) -> None:
        self.files[self.key(photo if isinstance(photo, np.ndarray) else _load_rgb(photo))] = str(hires_file)

    def __len__(self) -> int:
        return len(self.files)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        f = self.files.get(self.key(image))
        if f is None:
            shape = np.asarray(image).shape
            raise ValueError(f"no high-resolution image is registered for this photo ({shape[1]} x {shape[0]}): "
                             f"register it with HiresLookup.add, or build the extractor without hires")
        return _load_rgb(f)


class TiledDinov2Features(Dinov2Features):
    """DINOv2 tokens at the scale of a frame's high-resolution image, computed in overlapping tiles.

    At short side 448 one token covers about 1.7 cm of an espresso machine photographed from under a metre:
    more than a button, and the printing that tells two buttons apart is a few pixels. The whole 4K frame
    is 42 000 tokens, too many for one pass, so it is cut into square tiles of ``tile`` x ``tile`` tokens
    (37 = 518 pixels, the size DINOv2 was trained at) every ``stride`` tokens (default: half a tile), each
    tile is run at its own pixels, and the tokens are stitched into one grid for the frame (``stitch_tiles``).

    ``zoom`` is the size of the tiled image relative to the photo handed to ``extract``, rounded to whole
    patches: 4 for a 540 x 960 photo stored from a 2160 x 3840 frame is that frame at its own resolution
    (a token is then about 0.4 cm), 2 is the frame halved. ``hires`` returns the high-resolution image of a
    photo (a :class:`HiresLookup`); without one the photo itself is resized, which adds no detail. Cameras,
    depth and labels stay those of the photo: ``dense`` upsamples the grid to the photo's size like any
    other grid, and the pooling of spot descriptors samples the grid directly.

    At zoom 4 a tile sees about 13 cm of such a machine and not the machine, so its tokens say what a patch
    looks like and little about where on the machine it is. ``context`` > 0 joins them with the whole-frame
    tokens of ``Dinov2Features`` (the photo at ``short_side``, upsampled to the tile grid): the descriptor
    is [sqrt(context) * whole, sqrt(1 - context) * tile], twice as long, so that the cosine of two
    descriptors is ``context`` times the whole-frame cosine plus (1 - ``context``) times the tile cosine.
    After pooling over views a block counts by how well its views agree as well, since each block of the
    mean is shorter the more its unit vectors differ.

    ``info()`` names the tiling ("tiling"), which ``dense.spot_cache_path`` puts into the file name and
    ``SpotDescriptors.check_extractor`` compares: descriptors of different settings are not comparable.
    """

    name = "dinov2-tiled"

    def __init__(self, model: str = "facebook/dinov2-small", device: str | None = None, short_side: int = 448,
                 tile: int = 37, stride: int | None = None, zoom: float = 1.0, hires=None, context: float = 0.0,
                 batch: int = 8) -> None:
        if int(tile) < 1:
            raise ValueError(f"a tile must be at least 1 token wide, not {tile!r}")
        stride = (int(tile) + 1) // 2 if stride is None else stride
        if not 1 <= int(stride) <= int(tile):
            raise ValueError(f"the stride must be between 1 and the tile size ({tile} tokens), not {stride}: "
                             f"a larger one leaves tokens that no tile covers")
        if not 0 < zoom < math.inf:
            raise ValueError(f"zoom must be positive, not {zoom!r}")
        if not 0.0 <= context < 1.0:
            raise ValueError(f"context is the share of the whole-frame features, from 0 to below 1, not {context!r}")
        super().__init__(model, device, short_side)
        self.tile, self.stride, self.zoom, self.batch = int(tile), int(stride), float(zoom), max(1, int(batch))
        self.hires, self.context = hires, float(context)
        self.hidden = self.dim
        if self.context > 0:
            self.dim = 2 * self.hidden

    def _tile_tokens(self, tiles: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=tiles).last_hidden_state
        th, tw = tiles.shape[2] // self.patch, tiles.shape[3] // self.patch
        return out[:, out.shape[1] - th * tw:].reshape(len(tiles), th, tw, -1)  # drop CLS, as ``extract`` does

    @torch.no_grad()
    def tile_grid(self, image: np.ndarray) -> torch.Tensor:
        """(gh, gw, hidden) unit tokens of the photo's tiled image, gh = round(H * zoom / patch)."""
        img = np.asarray(image)
        H, W = img.shape[:2]
        src = img if self.hires is None else np.asarray(self.hires(img))
        # a frame the wrong way up, or another camera's: resized to the photo it would give tokens of a squeezed
        # image without a word (one pixel of rounding in the stored photo is allowed)
        if abs(src.shape[1] * H / src.shape[0] - W) > max(1.0, 0.02 * W):
            raise ValueError(f"the high-resolution image of this photo is {src.shape[1]} x {src.shape[0]}, not the "
                             f"shape of the photo ({W} x {H}): register the frame the photo was stored from")
        if src.ndim == 2:
            src = np.repeat(src[..., None], 3, axis=2)
        gh, gw = max(1, round(H * self.zoom / self.patch)), max(1, round(W * self.zoom / self.patch))
        x = torch.as_tensor(np.array(src[..., :3], dtype=np.uint8), device=self.device).permute(2, 0, 1).float() / 255.0
        x = F.interpolate(x[None], size=(gh * self.patch, gw * self.patch), mode="bilinear", align_corners=False,
                          antialias=True)[0]
        x = (x - self.mean) / self.std
        return stitch_tiles(x, self._tile_tokens, self.patch, self.tile, self.stride, self.batch)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> torch.Tensor:
        grid = self.tile_grid(image)
        if self.context <= 0:
            return grid
        whole = upsample(super().extract(image), grid.shape[:2])
        return torch.cat([math.sqrt(self.context) * whole, math.sqrt(1.0 - self.context) * grid], -1)

    # ``dense`` below is upsample(extract(image)) like the stock one, so the pooling of spot descriptors may
    # sample the grid at the pixels it needs (``dense.pool_spot_descriptors``) instead of asking for the tensor
    dense_is_upsampled_grid = True

    @torch.no_grad()
    def dense(self, image: np.ndarray, size: tuple[int, int] | None = None,
              grid: torch.Tensor | None = None) -> torch.Tensor:
        """As ``FeatureExtractor.dense``; the joined descriptor is built in less memory.

        ``upsample`` holds the (H, W, D) tensor twice and returns it in the layout of its (D, H, W) source, so
        that everything that flattens it copies it once more: for the joined descriptor of a 540 x 960 photo
        that is 3.2 GB and then 1.6 GB per copy, which an 8 GB card does not have beside its other programs.
        Here each half is upsampled into its place and the tensor normalised in place: the same values (to
        float rounding; measured 6e-8 apart) in 2.4 GB, in a layout that flattens without a copy.
        """
        if self.context <= 0:
            return super().dense(image, size, grid)
        if grid is None:
            grid = self.extract(image)
        H, W = size if size is not None else image.shape[:2]
        out = torch.empty(H, W, grid.shape[-1], device=self.device)
        for k in range(0, grid.shape[-1], self.hidden):
            x = grid[..., k: k + self.hidden].to(self.device).permute(2, 0, 1)[None].float()
            out[..., k: k + self.hidden] = F.interpolate(x, size=(H, W), mode="bilinear",
                                                         align_corners=False)[0].permute(1, 2, 0)
        return F.normalize(out, dim=-1, out=out)

    def info(self) -> dict:
        tiling = f"tile{self.tile}-stride{self.stride}-zoom{self.zoom:g}"
        if self.hires is not None:
            tiling += f"-{getattr(self.hires, 'name', 'hires')}"
        out = {"name": self.name, "model": self.model_name, "dim": self.dim}
        if self.context > 0:  # the whole-frame half is the standard extractor's, at its short side
            out["short_side"] = self.short_side
            tiling += f"-context{self.context:g}"
        return {**out, "tiling": tiling}


class HandcraftedFeatures(FeatureExtractor):
    """Colour at three blur scales + gradient-orientation energy at two scales + bias (18-D), stride 2."""

    name = "handcrafted"
    dim = 18

    def __init__(self, device: str | None = None, stride: int = 2) -> None:
        super().__init__(device)
        self.stride = stride

    @staticmethod
    def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
        r = max(1, int(3 * sigma))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
        k = k / k.sum()
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.array(image[..., :3], dtype=np.uint8), device=self.device).permute(2, 0, 1)[None].float() / 255.0
        feats = []
        for s in (1.0, 3.0, 7.0):
            feats.append(self._blur(x, s) - 0.5)
        gray = x.mean(1, keepdim=True)
        for s in (1.5, 4.0):
            g = self._blur(gray, s)
            gx = g[..., :, 2:] - g[..., :, :-2]
            gy = g[..., 2:, :] - g[..., :-2, :]
            gx = F.pad(gx, (1, 1, 0, 0))
            gy = F.pad(gy, (0, 0, 1, 1))
            ang = torch.atan2(gy, gx)
            mag = torch.sqrt(gx ** 2 + gy ** 2)
            for b in range(4):
                c = (b + 0.5) * np.pi / 4
                e = mag * torch.clamp(torch.cos(2 * (ang - c)), min=0)
                feats.append(self._blur(e, s) * 8.0)
        f = torch.cat(feats, 1)[0]  # (24, H, W)
        f = f[:, :: self.stride, :: self.stride]
        f = torch.cat([f, torch.full_like(f[:1], 0.05)], 0)  # 17 channels + bias
        return F.normalize(f.permute(1, 2, 0), dim=-1)


class ConceptOracleFeatures(FeatureExtractor):
    """Synthetic-only descriptor: one-hot concept of the ground-truth part under each pixel (+ noise).

    Repeated parts share a concept, so this descriptor is *maximally* ambiguous about which instance
    of a repeated part a pixel belongs to -- an upper bound on SOCO-style instance confusion.
    """

    name = "concept-oracle"

    def __init__(self, concepts: list[str], device: str | None = None, noise: float = 0.05, seed: int = 0) -> None:
        super().__init__(device)
        self.vocab = sorted(set(concepts))
        self.dim = len(self.vocab) + 1
        self.noise = noise
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def from_gt(self, gt_labels: np.ndarray, part_concepts: list[str]) -> torch.Tensor:
        """gt_labels: (H,W) with 0 = background, k+1 = part k; part_concepts[k] = concept name."""
        idx = {c: i + 1 for i, c in enumerate(self.vocab)}
        lut = np.zeros(len(part_concepts) + 1, np.int64)
        for k, c in enumerate(part_concepts):
            lut[k + 1] = idx.get(c, 0)
        cid = torch.as_tensor(lut[np.asarray(gt_labels)])
        f = F.one_hot(cid, self.dim).float()
        f = f + self.noise * torch.randn(f.shape, generator=self.gen)
        return F.normalize(f, dim=-1).to(self.device)


def build_extractor(name: str, device: str | None = None) -> FeatureExtractor:
    name = name.lower()
    if name in ("dinov2", "dinov2-small", "dino"):
        return Dinov2Features("facebook/dinov2-small", device)
    if name in ("dinov2-base",):
        return Dinov2Features("facebook/dinov2-base", device)
    if name == "handcrafted":
        return HandcraftedFeatures(device)
    raise ValueError(f"unknown feature extractor {name!r}")
