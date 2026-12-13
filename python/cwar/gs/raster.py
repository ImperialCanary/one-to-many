"""Pure-PyTorch tile rasterizer for 3D Gaussian splats (forward only, CPU or CUDA).

Implements the 3DGS image-formation model -- EWA projection with the 0.3 px low-pass
dilation, 16x16 tiles, front-to-back alpha compositing in depth order, early termination at
T < 1e-4 -- and exposes the per-(Gaussian, pixel) blending weight

    w_i(p) = alpha_i(p) * prod_{j<i} (1 - alpha_j(p))

through two reductions that share one pass:

* ``render``:    out(p) = sum_i w_i(p) * attr_i     (colour, depth, features, one-hot labels)
* ``aggregate``: agg_i  = sum_p w_i(p) * signal(p)  (2D masks / features pulled back onto Gaussians)

The second reduction is the gradient of <signal, render(attr)> with respect to attr_i, which
is the quantity that training-free uplifting (FlashSplat, LUDVIG) is built on. It lets the
lifting stage assign SAM masks and DINOv2 features to Gaussians without optimisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..io.cameras import Camera
from ..util import get_device
from .model import GaussianCloud
from .sh import eval_sh


@dataclass
class RasterConfig:
    tile: int = 16
    near: float = 0.01
    blur: float = 0.3
    alpha_min: float = 1.0 / 255.0
    alpha_max: float = 0.99
    t_min: float = 1e-4
    chunk: int = 256
    budget: int | None = None  # elements per batched step; default depends on device
    max_pairs: int = 80_000_000


@dataclass
class Projection:
    idx: torch.Tensor  # (M,) global indices of Gaussians that survive culling
    uv: torch.Tensor  # (M,2) pixel coordinates of the projected means
    conic: torch.Tensor  # (M,3) inverse 2D covariance (a, b, c) with b the off-diagonal term
    depth: torch.Tensor  # (M,) camera-space z
    radius: torch.Tensor  # (M,) 3-sigma pixel radius
    opacity: torch.Tensor  # (M,)


@dataclass
class RenderOutput:
    color: torch.Tensor | None  # (H,W,3)
    alpha: torch.Tensor  # (H,W) accumulated opacity
    depth: torch.Tensor  # (H,W) expected z (0 where alpha < 1e-3)
    attrs: torch.Tensor | None  # (H,W,C) un-normalised sum_i w_i attr_i
    agg: torch.Tensor | None  # (N,S) sum_p w_i(p) signal(p)
    weight_sum: torch.Tensor  # (N,) sum_p w_i(p)
    tmax: torch.Tensor | None = None  # (N,) peak transmittance in front of the Gaussian over its pixels

    def visibility(self) -> torch.Tensor:
        """Peak transmittance seen by each Gaussian: ~0.5-1 on a visible surface, ~0 when occluded.

        Achieved-vs-unoccluded weight is a poor visibility test for splat surfaces because overlapping
        splats of the same surface already absorb much of each other's footprint; the transmittance in
        front of a Gaussian at its least-covered pixel separates visible from hidden cleanly.
        """
        return self.tmax

    def np(self, name: str) -> np.ndarray:
        t = getattr(self, name)
        return None if t is None else t.detach().cpu().numpy()


def _as_tensor(x, device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)


class Rasterizer:
    """Holds a Gaussian cloud on a device and renders / aggregates for arbitrary cameras."""

    def __init__(self, g: GaussianCloud, device: str | None = None, config: RasterConfig | None = None,
                 sh_degree: int | None = None) -> None:
        self.device = torch.device(get_device(device))
        self.cfg = config or RasterConfig()
        self.n = g.n
        self.means = _as_tensor(g.means, self.device)
        self.cov3d = _as_tensor(g.covariances(), self.device)
        self.opacity = _as_tensor(g.opacities(), self.device)
        self.sh = _as_tensor(g.sh, self.device)
        self.sh_degree = g.sh_degree if sh_degree is None else min(sh_degree, g.sh_degree)
        t = self.cfg.tile
        self._ly = torch.arange(t, device=self.device).repeat_interleave(t)
        self._lx = torch.arange(t, device=self.device).repeat(t)

    # ------------------------------------------------------------------ projection
    @torch.no_grad()
    def project(self, cam: Camera) -> Projection:
        cfg = self.cfg
        dev = self.device
        R = torch.as_tensor(cam.R, dtype=torch.float32, device=dev)
        tv = torch.as_tensor(cam.t, dtype=torch.float32, device=dev)
        pc = self.means @ R.T + tv
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
        valid = z > cfg.near
        zc = z.clamp(min=cfg.near)
        # Clamp the Jacobian evaluation point to 1.3x the frustum, as the reference implementation does.
        lim_xl, lim_xh = -1.3 * cam.cx / cam.fx, 1.3 * (cam.width - cam.cx) / cam.fx
        lim_yl, lim_yh = -1.3 * cam.cy / cam.fy, 1.3 * (cam.height - cam.cy) / cam.fy
        tx = (x / zc).clamp(lim_xl, lim_xh) * zc
        ty = (y / zc).clamp(lim_yl, lim_yh) * zc
        J = torch.zeros(self.n, 2, 3, device=dev)
        J[:, 0, 0] = cam.fx / zc
        J[:, 0, 2] = -cam.fx * tx / (zc * zc)
        J[:, 1, 1] = cam.fy / zc
        J[:, 1, 2] = -cam.fy * ty / (zc * zc)
        Tm = J @ R
        cov2d = Tm @ self.cov3d @ Tm.transpose(1, 2)
        a = cov2d[:, 0, 0] + cfg.blur
        b = cov2d[:, 0, 1]
        c = cov2d[:, 1, 1] + cfg.blur
        det = a * c - b * b
        valid &= det > 1e-12
        det = torch.where(det > 1e-12, det, torch.ones_like(det))
        conic = torch.stack([c / det, -b / det, a / det], dim=1)
        mid = 0.5 * (a + c)
        lam1 = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        radius = torch.ceil(3.0 * torch.sqrt(lam1))
        u = cam.fx * x / zc + cam.cx
        v = cam.fy * y / zc + cam.cy
        valid &= (u + radius > 0) & (u - radius < cam.width) & (v + radius > 0) & (v - radius < cam.height)
        valid &= self.opacity >= cfg.alpha_min
        idx = torch.nonzero(valid).squeeze(1)
        return Projection(idx=idx, uv=torch.stack([u, v], 1)[idx], conic=conic[idx], depth=z[idx],
                          radius=radius[idx], opacity=self.opacity[idx])

    def _colors(self, cam: Camera, idx: torch.Tensor) -> torch.Tensor:
        if self.sh_degree == 0:
            return torch.clamp(0.28209479177387814 * self.sh[idx, 0] + 0.5, min=0.0)
        center = torch.as_tensor(cam.center, dtype=torch.float32, device=self.device)
        dirs = self.means[idx] - center
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp(min=1e-9)
        k = (self.sh_degree + 1) ** 2
        return eval_sh(self.sh_degree, self.sh[idx, :k], dirs)

    # ------------------------------------------------------------------ main entry point
    @torch.no_grad()
    def render(self, cam: Camera, *, color: bool = True, attrs=None, signal=None,
               background=(0.0, 0.0, 0.0)) -> RenderOutput:
        """Render colour/depth/attributes and/or aggregate a per-pixel signal back onto Gaussians.

        attrs:  (N,C) per-Gaussian attributes to render (e.g. one-hot labels or features).
        signal: (H*W,S) or (H,W,S) per-pixel values to aggregate into (N,S).
        """
        H, W = cam.height, cam.width
        dev = self.device
        proj = self.project(cam)
        M = int(proj.idx.numel())
        payload_parts = []
        if color:
            payload_parts.append(self._colors(cam, proj.idx))
        payload_parts.append(proj.depth[:, None])
        C = 0
        if attrs is not None:
            at = _as_tensor(attrs, dev)
            C = at.shape[1]
            payload_parts.append(at[proj.idx])
        payload = torch.cat(payload_parts, dim=1) if M else torch.zeros(0, sum(p.shape[1] for p in payload_parts), device=dev)
        D = payload.shape[1]
        sig = None
        if signal is not None:
            sig = _as_tensor(signal, dev).reshape(H * W, -1)
        out_payload = torch.zeros(H * W, D, device=dev)
        out_w = torch.zeros(H * W, device=dev)
        agg_vis = torch.zeros(M, sig.shape[1], device=dev) if sig is not None else None
        wsum_vis = torch.zeros(M, device=dev)
        tmax_vis = torch.zeros(M, device=dev)
        if M:
            self._composite(H, W, proj, payload, sig, out_payload, out_w, agg_vis, wsum_vis, tmax_vis)
        off = 0
        col = None
        if color:
            bg = torch.as_tensor(background, dtype=torch.float32, device=dev)
            col = out_payload[:, 0:3] + (1.0 - out_w)[:, None] * bg
            col = col.reshape(H, W, 3)
            off = 3
        depth = torch.where(out_w > 1e-3, out_payload[:, off] / out_w.clamp(min=1e-6), torch.zeros_like(out_w))
        att = out_payload[:, off + 1: off + 1 + C].reshape(H, W, C) if attrs is not None else None
        agg = None
        if sig is not None:
            agg = torch.zeros(self.n, sig.shape[1], device=dev)
            if M:
                agg[proj.idx] = agg_vis
        wsum = torch.zeros(self.n, device=dev)
        tmax = torch.zeros(self.n, device=dev)
        if M:
            wsum[proj.idx] = wsum_vis
            tmax[proj.idx] = tmax_vis
        return RenderOutput(color=col, alpha=out_w.reshape(H, W), depth=depth.reshape(H, W), attrs=att,
                            agg=agg, weight_sum=wsum, tmax=tmax)

    def _composite(self, H: int, W: int, proj: Projection, payload: torch.Tensor, sig: torch.Tensor | None,
                   out_payload: torch.Tensor, out_w: torch.Tensor, agg: torch.Tensor | None,
                   wsum: torch.Tensor, tmax: torch.Tensor) -> None:
        cfg = self.cfg
        dev = self.device
        T = cfg.tile
        M = proj.idx.numel()
        ntx, nty = (W + T - 1) // T, (H + T - 1) // T
        ntiles = ntx * nty
        u, v, r = proj.uv[:, 0], proj.uv[:, 1], proj.radius
        tx0 = torch.floor((u - r) / T).clamp(0, ntx - 1).long()
        tx1 = torch.floor((u + r) / T).clamp(0, ntx - 1).long()
        ty0 = torch.floor((v - r) / T).clamp(0, nty - 1).long()
        ty1 = torch.floor((v + r) / T).clamp(0, nty - 1).long()
        nx = tx1 - tx0 + 1
        cnt = nx * (ty1 - ty0 + 1)
        total = int(cnt.sum())
        if total > cfg.max_pairs:
            raise RuntimeError(f"{total} Gaussian-tile pairs exceed max_pairs={cfg.max_pairs}; "
                               "render at a lower resolution or prune large/low-opacity Gaussians")
        order = torch.argsort(proj.depth)  # front to back
        cnt_o, tx0_o, ty0_o, nx_o = cnt[order], tx0[order], ty0[order], nx[order]
        local = torch.repeat_interleave(torch.arange(M, device=dev), cnt_o)
        start = torch.cumsum(cnt_o, 0) - cnt_o
        k = torch.arange(total, device=dev) - start[local]
        tile_x = tx0_o[local] + k % nx_o[local]
        tile_y = ty0_o[local] + torch.div(k, nx_o[local], rounding_mode="floor")
        tile_id = tile_y * ntx + tile_x
        tile_sorted, perm = torch.sort(tile_id, stable=True)
        g_sorted = order[local[perm]]
        counts = torch.bincount(tile_sorted, minlength=ntiles)
        starts = torch.cumsum(counts, 0) - counts

        nonempty = torch.nonzero(counts > 0).squeeze(1)
        ne_counts = counts[nonempty]
        o = torch.argsort(ne_counts)
        tiles, tcount = nonempty[o], ne_counts[o]
        tcount_l = tcount.tolist()
        P = T * T
        budget = cfg.budget or (2 ** 23 if dev.type == "cuda" else 2 ** 21)
        i, nt = 0, len(tcount_l)
        while i < nt:
            j = i + 1
            while j < nt and (j - i + 1) * min(tcount_l[j], cfg.chunk) * P <= budget:
                j += 1
            self._batch(tiles[i:j], tcount[i:j], starts, g_sorted, proj, payload, sig, H, W, ntx,
                        out_payload, out_w, agg, wsum, tmax)
            i = j

    def _batch(self, btiles, bcounts, starts, g_sorted, proj, payload, sig, H, W, ntx,
               out_payload, out_w, agg, wsum, tmax) -> None:
        cfg = self.cfg
        dev = self.device
        T = cfg.tile
        P = T * T
        B = btiles.numel()
        tx = btiles % ntx
        ty = torch.div(btiles, ntx, rounding_mode="floor")
        colp = tx[:, None] * T + self._lx[None, :]
        rowp = ty[:, None] * T + self._ly[None, :]
        inb = (colp < W) & (rowp < H)
        px = colp.float() + 0.5
        py = rowp.float() + 0.5
        flat = rowp.clamp(max=H - 1) * W + colp.clamp(max=W - 1)
        Tc = torch.ones(B, P, device=dev)
        acc = torch.zeros(B, P, payload.shape[1], device=dev)
        accw = torch.zeros(B, P, device=dev)
        sig_t = sig[flat] * inb[..., None] if sig is not None else None
        bstart = starts[btiles]
        maxc = int(bcounts.max())
        for s in range(0, maxc, cfg.chunk):
            L = min(cfg.chunk, maxc - s)
            lpos = s + torch.arange(L, device=dev)[None, :]
            lvalid = lpos < bcounts[:, None]
            pos = torch.where(lvalid, bstart[:, None] + lpos, torch.zeros_like(lpos))
            g = g_sorted[pos]
            mu = proj.uv[g]
            con = proj.conic[g]
            dx = px[:, None, :] - mu[..., 0:1]
            dy = py[:, None, :] - mu[..., 1:2]
            power = -0.5 * (con[..., 0:1] * dx * dx + con[..., 2:3] * dy * dy) - con[..., 1:2] * dx * dy
            alpha = torch.clamp(proj.opacity[g][..., None] * torch.exp(power), max=cfg.alpha_max)
            keep = (power <= 0) & (alpha >= cfg.alpha_min) & lvalid[..., None] & inb[:, None, :]
            alpha = torch.where(keep, alpha, torch.zeros_like(alpha))
            one_m = 1.0 - alpha
            cp = torch.cumprod(one_m, dim=1)
            t_excl = torch.cat([torch.ones_like(cp[:, :1]), cp[:, :-1]], dim=1) * Tc[:, None, :]
            # 3DGS stops before the Gaussian that would push transmittance below t_min.
            w = torch.where(t_excl * one_m >= cfg.t_min, alpha * t_excl, torch.zeros_like(alpha))
            Tc = Tc * cp[:, -1, :]
            acc += torch.einsum("blp,bld->bpd", w, payload[g])
            accw += w.sum(1)
            gv = g[lvalid]
            if sig_t is not None:
                contrib = torch.einsum("blp,bps->bls", w, sig_t)
                agg.index_add_(0, gv, contrib[lvalid])
            wsum.index_add_(0, gv, w.sum(-1)[lvalid])
            tpk = torch.where(w > 0, t_excl, torch.zeros_like(t_excl)).amax(-1)
            tmax.scatter_reduce_(0, gv, tpk[lvalid], reduce="amax")
            if float(Tc.max()) < cfg.t_min:
                break
        m = inb.reshape(-1)
        fl = flat.reshape(-1)[m]
        out_payload[fl] = acc.reshape(B * P, -1)[m]
        out_w[fl] = accw.reshape(-1)[m]

    # ------------------------------------------------------------------ conveniences
    @torch.no_grad()
    def render_rgb(self, cam: Camera, background=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (rgb uint8 HxWx3, alpha float HxW, depth float HxW)."""
        out = self.render(cam, background=background)
        rgb = (out.color.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        return rgb, out.np("alpha"), out.np("depth")

    @torch.no_grad()
    def render_labels(self, cam: Camera, labels, n_labels: int, min_alpha: float = 0.5,
                      min_share: float = 0.5) -> np.ndarray:
        """Render integer per-Gaussian labels (-1 = none) to an HxW map (-1 = background)."""
        lab = _as_tensor(labels, self.device, torch.long)
        onehot = torch.zeros(self.n, n_labels, device=self.device)
        ok = (lab >= 0) & (lab < n_labels)
        onehot[torch.nonzero(ok).squeeze(1), lab[ok]] = 1.0
        out = self.render(cam, color=False, attrs=onehot)
        att = out.attrs
        mx, am = att.max(dim=-1)
        good = (out.alpha >= min_alpha) & (mx >= min_share * out.alpha)
        res = torch.where(good, am, torch.full_like(am, -1))
        return res.cpu().numpy().astype(np.int32)

    @torch.no_grad()
    def aggregate(self, cam: Camera, signal) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.render(cam, color=False, signal=signal)
        return out.agg, out.weight_sum


def one_hot_signal(label_map: np.ndarray, n: int | None = None, device=None) -> torch.Tensor:
    """(H,W) labels with 0 = none, 1..n = segments -> (H*W, n) float one-hot."""
    lm = torch.as_tensor(np.ascontiguousarray(label_map), device=device, dtype=torch.long).reshape(-1)
    if n is None:
        n = int(lm.max().item()) if lm.numel() else 0
    out = torch.zeros(lm.numel(), max(n, 1), device=lm.device)
    ok = (lm >= 1) & (lm <= n)
    out[torch.nonzero(ok).squeeze(1), lm[ok] - 1] = 1.0
    return out[:, :n] if n else out[:, :0]


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(img) * 255.0), 0, 255).astype(np.uint8)


def look_at_object(lo: np.ndarray, hi: np.ndarray, azimuth_deg: float, elevation_deg: float,
                   width: int = 320, height: int = 240, fov_y_deg: float = 45.0, distance_scale: float = 1.25,
                   up=(0.0, 1.0, 0.0), name: str = "") -> Camera:
    """Camera on a sphere around an axis-aligned box (Y up), framing the box."""
    center = 0.5 * (np.asarray(lo) + np.asarray(hi))
    radius = 0.5 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    dist = distance_scale * radius / math.sin(math.radians(fov_y_deg) / 2)
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    eye = center + dist * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    return Camera.look_at(eye, center, up, width, height, fov_y_deg, name)
