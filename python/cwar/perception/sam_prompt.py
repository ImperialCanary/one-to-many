"""SAM prompted with clicks: the mask of one physical part from a few positive and negative points.

Hand annotation of a real machine marks a part with clicks on a photo (cwar.capture.annotate). One positive
click is ambiguous between a sub-part, the part and the whole object, so SAM proposes several masks for a
prompt; ``SamPrompter.mask`` takes the best-scored one that agrees with every click, and ``candidates`` returns
them all so that a check picture can show which was taken (a negative click then settles it).

Built on transformers' SamModel like ``sam_amg.FastSamAMG``: the image is encoded once (``embed``), every
prompt after that is one pass of the small mask decoder.
"""
from __future__ import annotations

import hashlib
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
import torch.nn.functional as F

from ..util import get_device, resolve_model


class SamPrompter:
    """Point-prompted SAM. Points are (x, y) in image coordinates with pixel (column u, row v) centred at
    (u + 0.5, v + 0.5), as everywhere else in cwar; labels are 1 (on the part) or 0 (not on the part)."""

    def __init__(self, model: str = "facebook/sam-vit-base", device: str | None = None, cache: int = 4) -> None:
        from transformers import SamModel, SamProcessor

        self.device = torch.device(get_device(device))
        path = resolve_model(model)
        self.model = SamModel.from_pretrained(path).to(self.device).eval()
        self.processor = SamProcessor.from_pretrained(path)
        self.model_name = model
        self.size = int(self.model.config.vision_config.image_size)  # side of the padded square SAM works on
        self._cache: dict[str, tuple] = {}
        self._cache_size = max(1, int(cache))
        self.last: dict = {}  # what the latest mask() call decided (score, violated clicks, the candidates' scores)

    def info(self) -> dict:
        return {"name": "sam", "impl": "prompt", "model": self.model_name}

    def _autocast(self):
        """Half precision on the GPU, as sam_amg does; plain float on the CPU."""
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return torch.autocast("cpu", enabled=False)

    # ----------------------------------------------------------------- image
    @staticmethod
    def _rgb(image: np.ndarray) -> np.ndarray:
        img = np.ascontiguousarray(np.asarray(image)[..., :3])
        if img.dtype != np.uint8:
            raise ValueError(f"SAM takes an 8-bit RGB image, got dtype {img.dtype}")
        return img

    @torch.no_grad()
    def embed(self, image: np.ndarray) -> tuple:
        """Encode an image (the slow step) and keep the result for the prompts that follow.

        Returns (embedding, (resized height, resized width), (height, width)); cached by the image's content.
        """
        from PIL import Image

        img = self._rgb(image)
        key = hashlib.sha1(img.tobytes()).hexdigest() + f"-{img.shape[0]}x{img.shape[1]}"
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        inputs = self.processor(images=Image.fromarray(img), return_tensors="pt")
        amp = self._autocast()
        with amp:
            emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        rh, rw = (int(x) for x in inputs["reshaped_input_sizes"][0])
        out = (emb, (rh, rw), (int(img.shape[0]), int(img.shape[1])))
        while len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    # ----------------------------------------------------------------- prompts
    @torch.no_grad()
    def candidates(self, image: np.ndarray, points, labels) -> list[dict]:
        """Every mask SAM proposes for the prompt, best score first.

        Each is {"mask": bool (H, W), "score": SAM's predicted IoU, "area": pixels, "output": which of the
        decoder's outputs it is (0 = the single-mask output, 1-3 = the multi-mask outputs, usually sub-part,
        part and whole object), "positives_in": positive clicks inside, "negatives_in": negative clicks inside,
        "fits": every positive click inside and no negative one}.
        """
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        lab = np.asarray(labels, np.int64).reshape(-1)
        if len(pts) == 0 or len(pts) != len(lab):
            raise ValueError(f"SAM needs one label per point and at least one point, got {len(pts)} points and "
                             f"{len(lab)} labels")
        if not np.isin(lab, (0, 1)).all():
            raise ValueError("point labels are 1 (on the part) or 0 (not on the part)")
        emb, (rh, rw), (H, W) = self.embed(image)
        # The prompt encoder adds half a pixel to what it is given (it takes pixel indices of the resized image),
        # so a pixel centre in image coordinates is scaled and then moved back by that half pixel.
        p = pts * np.array([rw / W, rh / H]) - 0.5
        pt = torch.as_tensor(p, dtype=torch.float32, device=self.device)[None, None]
        lt = torch.as_tensor(lab, dtype=torch.long, device=self.device)[None, None]
        amp = self._autocast()
        logits, scores, which = [], [], []
        for multi in (True, False):
            with amp:
                out = self.model(image_embeddings=emb, input_points=pt, input_labels=lt, multimask_output=multi)
            lg = out.pred_masks[0, 0].float()  # (3 or 1, 256, 256)
            logits.append(lg)
            scores.append(out.iou_scores[0, 0].float())
            which.extend(range(1, 1 + len(lg)) if multi else [0])
        logits, scores = torch.cat(logits), torch.cat(scores)
        up = F.interpolate(logits[:, None], size=(self.size, self.size), mode="bilinear", align_corners=False)[:, :, :rh, :rw]
        masks = (F.interpolate(up, size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy()
        u = np.clip(np.floor(pts[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.floor(pts[:, 1]).astype(int), 0, H - 1)
        out = []
        for m, s, w in zip(masks, scores.cpu().numpy(), which):
            inside = m[v, u]
            pos_in, neg_in = int(inside[lab == 1].sum()), int(inside[lab == 0].sum())
            out.append({"mask": m, "score": float(s), "area": int(m.sum()), "output": int(w), "positives_in": pos_in,
                        "negatives_in": neg_in, "fits": pos_in == int((lab == 1).sum()) and neg_in == 0})
        out.sort(key=lambda c: -c["score"])
        return out

    def mask(self, image: np.ndarray, points, labels) -> np.ndarray:
        """The best-scored candidate that contains every positive click and no negative one.

        When no candidate fits every click, the one that breaks the fewest is returned (best score among
        those); ``self.last`` says so, and how many clicks it breaks, so that the caller can report it.
        """
        cands = self.candidates(image, points, labels)
        n_pos = int((np.asarray(labels).reshape(-1) == 1).sum())

        def broken(c: dict) -> int:
            return (n_pos - c["positives_in"]) + c["negatives_in"]

        best = min(cands, key=lambda c: (broken(c), -c["score"]))
        self.last = {"score": best["score"], "output": best["output"], "area": best["area"], "fits": best["fits"],
                     "broken_clicks": broken(best),
                     "candidates": [{k: c[k] for k in ("score", "area", "output", "fits")} for c in cands]}
        return best["mask"]
