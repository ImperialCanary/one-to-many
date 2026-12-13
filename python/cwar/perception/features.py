"""Dense per-pixel descriptors.

* :class:`Dinov2Features` -- DINOv2 patch tokens (the proposal's descriptor), bilinearly upsampled.
* :class:`HandcraftedFeatures` -- model-free colour/gradient descriptor for fast offline tests.
* :class:`ConceptOracleFeatures` -- synthetic-only: one-hot part *concept* from ground truth, so that
  repeated parts (left/right pedal) are indistinguishable by appearance by construction. Used to
  test that adjacency and geometry, not appearance, resolve repeated-part confusion.

Every extractor returns an L2-normalised (h, w, D) torch grid; ``dense`` upsamples to (H, W, D).
"""
from __future__ import annotations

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
