"""Part-level segmentation: SAM automatic masks and a SAM-like corrupted ground-truth oracle.

Both produce a *partition* label map: 0 = unlabeled, 1..M = segments. SAM returns overlapping
multi-granularity masks (whole object, part, sub-part); we paint them from largest to smallest so
the finest granularity wins, which is the level guidance content anchors to.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from scipy import ndimage

from ..util import get_device, resolve_model


def relabel(labels: np.ndarray) -> np.ndarray:
    """Make labels consecutive 1..M, keeping 0 as unlabeled."""
    lab = np.asarray(labels)
    ids = np.unique(lab[lab > 0])
    lut = np.zeros(int(lab.max()) + 1 if lab.size else 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[lab]


def masks_to_partition(masks: list[np.ndarray], fg: np.ndarray | None = None, min_area: int = 30,
                       max_area_frac: float = 0.5, fg_frac: float = 0.5) -> np.ndarray:
    if not masks:
        return np.zeros((1, 1), np.int32) if fg is None else np.zeros(fg.shape, np.int32)
    H, W = masks[0].shape
    keep = []
    for m in masks:
        a = int(m.sum())
        if a < min_area or a > max_area_frac * H * W:
            continue
        if fg is not None and (m & fg).sum() < fg_frac * a:
            continue
        keep.append((a, m if fg is None else (m & fg)))
    keep.sort(key=lambda t: -t[0])
    lab = np.zeros((H, W), np.int32)
    for k, (_, m) in enumerate(keep):
        lab[m] = k + 1
    # drop fragments left over after painting
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    for i, c in zip(ids, counts):
        if c < min_area:
            lab[lab == i] = 0
    return relabel(lab)


class SamMaskGenerator:
    """SAM automatic mask generation via the transformers pipeline."""

    def __init__(self, model: str = "facebook/sam-vit-base", device: str | None = None, points_per_crop: int = 32,
                 points_per_batch: int = 64, pred_iou_thresh: float = 0.86, stability_score_thresh: float = 0.9,
                 min_area_frac: float = 0.0008, max_area_frac: float = 0.5) -> None:
        from transformers import pipeline

        dev = get_device(device)
        self.pipe = pipeline("mask-generation", model=resolve_model(model), device=0 if dev.startswith("cuda") else -1)
        self.kw = dict(points_per_batch=points_per_batch, points_per_crop=points_per_crop,
                       pred_iou_thresh=pred_iou_thresh, stability_score_thresh=stability_score_thresh)
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.model_name = model

    def raw(self, image: np.ndarray) -> list[np.ndarray]:
        from PIL import Image

        out = self.pipe(Image.fromarray(np.asarray(image)[..., :3]), **self.kw)
        return [np.asarray(m, bool) for m in out["masks"]]

    def __call__(self, image: np.ndarray, fg: np.ndarray | None = None) -> np.ndarray:
        H, W = image.shape[:2]
        masks = self.raw(image)
        return masks_to_partition(masks, fg, min_area=max(8, int(self.min_area_frac * H * W)),
                                  max_area_frac=self.max_area_frac)

    def info(self) -> dict:
        return {"name": "sam", "model": self.model_name, **self.kw}


class OracleMaskGenerator:
    """Ground-truth part masks with SAM-like, view-inconsistent corruption.

    p_merge  probability that two touching segments are merged (under-segmentation)
    p_split  probability that a segment is split along its principal axis (over-segmentation)
    p_drop   probability that a segment is missed
    erode    boundary pixels removed (SAM masks rarely tile the image exactly)
    """

    def __init__(self, p_merge: float = 0.0, p_split: float = 0.0, p_drop: float = 0.0, erode: int = 0,
                 min_area: int = 12, seed: int = 0) -> None:
        self.p_merge, self.p_split, self.p_drop, self.erode = p_merge, p_split, p_drop, erode
        self.min_area = min_area
        self.rng = np.random.default_rng(seed)

    def __call__(self, gt: np.ndarray) -> np.ndarray:
        lab = relabel(np.asarray(gt).astype(np.int32))
        rng = self.rng
        if self.p_merge > 0:
            ids = [i for i in np.unique(lab) if i > 0]
            parent = {i: i for i in ids}

            def find(i):
                while parent[i] != i:
                    i = parent[i]
                return i

            right = lab[:, :-1] != lab[:, 1:]
            down = lab[:-1, :] != lab[1:, :]
            pairs = set()
            for a, b in zip(lab[:, :-1][right], lab[:, 1:][right]):
                if a > 0 and b > 0:
                    pairs.add((min(a, b), max(a, b)))
            for a, b in zip(lab[:-1, :][down], lab[1:, :][down]):
                if a > 0 and b > 0:
                    pairs.add((min(a, b), max(a, b)))
            for a, b in sorted(pairs):
                if rng.random() < self.p_merge:
                    parent[find(b)] = find(a)
            lut = np.zeros(lab.max() + 1, np.int32)
            for i in ids:
                lut[i] = find(i)
            lab = lut[lab]
        if self.p_split > 0:
            nxt = lab.max() + 1
            for i in np.unique(lab[lab > 0]):
                ys, xs = np.nonzero(lab == i)
                if len(ys) < 4 * self.min_area or rng.random() >= self.p_split:
                    continue
                P = np.stack([xs, ys], 1).astype(float)
                P -= P.mean(0)
                _, _, vt = np.linalg.svd(P, full_matrices=False)
                side = P @ vt[0] > 0
                lab[ys[side], xs[side]] = nxt
                nxt += 1
        if self.p_drop > 0:
            for i in np.unique(lab[lab > 0]):
                if rng.random() < self.p_drop:
                    lab[lab == i] = 0
        if self.erode > 0:
            edge = np.zeros_like(lab, bool)
            edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
            edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
            edge[1:, :] |= lab[1:, :] != lab[:-1, :]
            edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
            if self.erode > 1:
                edge = ndimage.binary_dilation(edge, iterations=self.erode - 1)
            lab = np.where(edge, 0, lab)
        ids, counts = np.unique(lab[lab > 0], return_counts=True)
        for i, c in zip(ids, counts):
            if c < self.min_area:
                lab[lab == i] = 0
        return relabel(lab)


def segment_adjacency(labels: np.ndarray, n: int | None = None, dilate: int = 2) -> np.ndarray:
    """(n, n) count of boundary contacts between segments 1..n (gaps up to `dilate` px are bridged)."""
    lab = np.asarray(labels)
    if n is None:
        n = int(lab.max())
    A = np.zeros((n + 1, n + 1), np.int64)
    for dy, dx in [(0, d) for d in range(1, dilate + 1)] + [(d, 0) for d in range(1, dilate + 1)]:
        a = lab[: lab.shape[0] - dy, : lab.shape[1] - dx]
        b = lab[dy:, dx:]
        m = (a != b) & (a > 0) & (b > 0)
        np.add.at(A, (a[m], b[m]), 1)
    A = A + A.T
    return A[1:, 1:]
