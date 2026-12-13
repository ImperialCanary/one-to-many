"""A lean SAM automatic mask generator on top of transformers' SamModel.

Same recipe as the reference SamAutomaticMaskGenerator -- a regular grid of point prompts, three
masks per point, filtering by predicted IoU and stability score, box NMS, plus a layer of zoomed-in
crops so small parts are found -- but each image (or crop) is encoded once, prompts are decoded in
large GPU batches and all filtering happens on the 256x256 low-res logits; only surviving masks are
upsampled. Roughly two orders of magnitude faster than the generic transformers pipeline here.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
import torch.nn.functional as F

from ..util import get_device, resolve_model
from .masks import masks_to_partition


class FastSamAMG:
    def __init__(self, model: str = "facebook/sam-vit-base", device: str | None = None, points_per_side: int = 32,
                 points_per_batch: int = 64, pred_iou_thresh: float = 0.86, stability_score_thresh: float = 0.9,
                 stability_offset: float = 1.0, nms_thresh: float = 0.7, min_area_frac: float = 0.0004,
                 max_area_frac: float = 0.5, crop_layers: int = 0, crop_overlap: float = 0.25, max_masks: int = 400) -> None:
        from transformers import SamModel, SamProcessor

        self.device = torch.device(get_device(device))
        path = resolve_model(model)
        self.model = SamModel.from_pretrained(path).to(self.device).eval()
        self.processor = SamProcessor.from_pretrained(path)
        self.model_name = model
        self.pps, self.ppb = points_per_side, points_per_batch
        self.iou_t, self.stab_t, self.stab_off, self.nms_t = pred_iou_thresh, stability_score_thresh, stability_offset, nms_thresh
        self.min_area_frac, self.max_area_frac = min_area_frac, max_area_frac
        self.crop_layers, self.crop_overlap = crop_layers, crop_overlap
        self.max_masks = max_masks  # cluttered frames (floors, shelves) can yield thousands of near-unique masks

    def info(self) -> dict:
        return {"name": "sam", "impl": "fast-amg", "model": self.model_name, "points_per_side": self.pps,
                "pred_iou_thresh": self.iou_t, "stability_score_thresh": self.stab_t, "crop_layers": self.crop_layers}

    @torch.no_grad()
    def _single(self, img: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Masks (n,H,W bool, on device) and predicted IoUs for one image (or crop)."""
        from PIL import Image
        from torchvision.ops import batched_nms

        H, W = img.shape[:2]
        inputs = self.processor(images=Image.fromarray(np.ascontiguousarray(img)), return_tensors="pt")
        amp = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else torch.autocast("cpu", enabled=False)
        with amp:
            emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        rh, rw = (int(x) for x in inputs["reshaped_input_sizes"][0])
        g = (np.arange(self.pps) + 0.5) / self.pps
        gx, gy = np.meshgrid(g * W, g * H)
        pts = np.stack([gx.ravel(), gy.ravel()], 1) * np.array([rw / W, rh / H])
        all_logits, all_scores, all_boxes = [], [], []
        idx = torch.arange(256, device=self.device)
        for s in range(0, len(pts), self.ppb):
            p = torch.as_tensor(pts[s:s + self.ppb], dtype=torch.float32, device=self.device)
            with amp:
                out = self.model(image_embeddings=emb, input_points=p[None, :, None, :],
                                 input_labels=torch.ones(1, len(p), 1, dtype=torch.long, device=self.device),
                                 multimask_output=True)
            logits = out.pred_masks[0].flatten(0, 1).float()  # (B*3, 256, 256)
            ious = out.iou_scores[0].flatten().float()
            keep = ious > self.iou_t
            logits, ious = logits[keep], ious[keep]
            if len(logits) == 0:
                continue
            hi = (logits > self.stab_off).flatten(1).sum(1).float()
            lo = (logits > -self.stab_off).flatten(1).sum(1).float()
            keep = (hi / lo.clamp(min=1)) > self.stab_t
            logits, ious = logits[keep], ious[keep]
            m = logits > 0
            ys, xs = m.any(2), m.any(1)
            nonempty = ys.any(1)
            logits, ious, ys, xs = logits[nonempty], ious[nonempty], ys[nonempty], xs[nonempty]
            if len(logits) == 0:
                continue
            y0 = torch.where(ys, idx, 256).min(1).values
            y1 = torch.where(ys, idx, -1).max(1).values
            x0 = torch.where(xs, idx, 256).min(1).values
            x1 = torch.where(xs, idx, -1).max(1).values
            all_boxes.append(torch.stack([x0, y0, x1, y1], 1).float())
            all_logits.append(logits)
            all_scores.append(ious)
        if not all_logits:
            return torch.zeros(0, H, W, dtype=torch.bool, device=self.device), torch.zeros(0, device=self.device)
        logits, scores, boxes = torch.cat(all_logits), torch.cat(all_scores), torch.cat(all_boxes)
        keep = batched_nms(boxes, scores, torch.zeros_like(scores, dtype=torch.long), self.nms_t)
        keep = keep[: self.max_masks]  # batched_nms returns indices sorted by decreasing score
        logits, scores = logits[keep], scores[keep]
        masks = []
        for c in range(0, len(logits), 64):  # upsample in chunks to bound memory
            up = F.interpolate(logits[c:c + 64, None], size=(1024, 1024), mode="bilinear", align_corners=False)[:, :, :rh, :rw]
            masks.append(F.interpolate(up, size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0)
        return torch.cat(masks), scores

    def _crops(self, H: int, W: int) -> list[tuple[int, int, int, int, int]]:
        boxes = [(0, 0, W, H, 0)]
        for layer in range(1, self.crop_layers + 1):
            n = 2 ** layer
            ow, oh = int(self.crop_overlap * W / n), int(self.crop_overlap * H / n)
            cw, ch = (W + ow * (n - 1)) // n, (H + oh * (n - 1)) // n
            for i in range(n):
                for j in range(n):
                    x0, y0 = min(i * (cw - ow), W - cw), min(j * (ch - oh), H - ch)
                    boxes.append((x0, y0, x0 + cw, y0 + ch, layer))
        return boxes

    @torch.no_grad()
    def raw(self, image: np.ndarray) -> list[np.ndarray]:
        from torchvision.ops import batched_nms

        img = np.asarray(image)[..., :3]
        H, W = img.shape[:2]
        masks, boxes, prio = [], [], []
        for x0, y0, x1, y1, layer in self._crops(H, W):
            m, sc = self._single(img[y0:y1, x0:x1])
            if len(m) == 0:
                continue
            ys, xs = m.any(2), m.any(1)
            ar_y = torch.arange(m.shape[1], device=self.device)
            ar_x = torch.arange(m.shape[2], device=self.device)
            by0 = torch.where(ys, ar_y, 10 ** 6).min(1).values
            by1 = torch.where(ys, ar_y, -1).max(1).values
            bx0 = torch.where(xs, ar_x, 10 ** 6).min(1).values
            bx1 = torch.where(xs, ar_x, -1).max(1).values
            if layer > 0:  # drop masks cut off by a crop edge that is not an image edge
                cut = ((bx0 <= 1) & (x0 > 0)) | ((by0 <= 1) & (y0 > 0)) | \
                      ((bx1 >= m.shape[2] - 2) & (x1 < W)) | ((by1 >= m.shape[1] - 2) & (y1 < H))
                keep = ~cut
                m, bx0, by0, bx1, by1 = m[keep], bx0[keep], by0[keep], bx1[keep], by1[keep]
            if len(m) == 0:
                continue
            full = torch.zeros(len(m), H, W, dtype=torch.bool, device=self.device)
            full[:, y0:y1, x0:x1] = m
            masks.append(full)
            boxes.append(torch.stack([bx0 + x0, by0 + y0, bx1 + x0, by1 + y0], 1).float())
            prio.append(torch.full((len(m),), 1.0 / ((x1 - x0) * (y1 - y0)), device=self.device))
        if not masks:
            return []
        masks, boxes, prio = torch.cat(masks), torch.cat(boxes), torch.cat(prio)
        # prefer masks from zoomed-in crops when they duplicate a full-image mask
        keep = batched_nms(boxes, prio, torch.zeros(len(prio), dtype=torch.long, device=self.device), self.nms_t)
        return [m.cpu().numpy() for m in masks[keep]]

    def __call__(self, image: np.ndarray, fg: np.ndarray | None = None) -> np.ndarray:
        H, W = image.shape[:2]
        return masks_to_partition(self.raw(image), fg, min_area=max(8, int(self.min_area_frac * H * W)),
                                  max_area_frac=self.max_area_frac)
