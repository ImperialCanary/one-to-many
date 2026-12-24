"""Dense spot matching: find each step's own image patch, not only whole parts.

The part matcher needs the live frame to segment into the same parts as the reference. On the real
scans it did not: a machine lifts into about 200 pieces, no step found its part, and the geometric
fallback cannot be enough on a different model (docs/real-capture-improvements.md, causes 2 and 4).
This module is plan item 6. It needs no parts at all:

    pool_spot_descriptors()  the dense descriptor at each authored 3D spot, pooled over every
                             reference view in which the spot is visible          (once per reference)
    place_dense()            the best-matching pixel of the live frame, with a search prior, a region
                             of interest, alternative peaks and a confidence      (every live frame)
    place_hybrid()           part match where the matcher assigned a segment, dense match elsewhere

:class:`~cwar.transfer.baselines.SingleFrameNN` is the single-view version of the same idea.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from ..io.cameras import Camera
from ..perception.features import FeatureExtractor
from ..util import log
from .placement import Placement

FORMAT = "cw-spot-descriptors"
SCORES = ("mean", "max")


# ----------------------------------------------------------------------------- reference views
def reference_frames(instance_dir: str | Path, split: str = "train", device: str | None = None,
                     max_views: int | None = None) -> Iterator[tuple[Camera, np.ndarray, np.ndarray]]:
    """Yield (camera, image, depth) for the frames of an instance folder.

    Depth is z-depth in metres with nan where no surface was seen, as ``load_depth_png`` returns it.
    A split with depth PNGs (synthetic data) uses them. Real instances have none, so depth is rendered
    from ``<instance>/splat.ply`` and masked where alpha <= 0.5; the splat is loaded once, on first need.
    ``max_views`` keeps an evenly spaced subset, for captures with hundreds of frames.
    """
    from ..pipeline import load_image
    from ..synth.dataset import load_depth_png

    instance_dir = Path(instance_dir)
    frames = _listed_frames(instance_dir, split, max_views)
    ras = None
    for fr in frames:
        cam = fr["camera"]
        image = load_image(fr["rgb"])
        if fr["depth"] is not None:
            depth = load_depth_png(fr["depth"])
        else:
            if ras is None:
                from ..gs.raster import Rasterizer
                from ..io.ply import load_gaussians_ply

                ply = instance_dir / "splat.ply"
                if not ply.exists():
                    raise FileNotFoundError(f"{instance_dir / split} has no depth files and there is no {ply} "
                                            f"to render depth from")
                ras = Rasterizer(load_gaussians_ply(ply), device=device)
            _, alpha, depth = ras.render_rgb(cam)
            depth = np.where(alpha > 0.5, depth, np.nan).astype(np.float32)
        yield cam, image, depth


def _listed_frames(instance_dir: Path, split: str, max_views: int | None) -> list[dict]:
    """The frames :func:`reference_frames` reads, in its order (``split_frames`` entries)."""
    from ..pipeline import split_frames

    frames = split_frames(instance_dir, split)
    if max_views and len(frames) > max_views:
        keep = np.unique(np.round(np.linspace(0, len(frames) - 1, max_views)).astype(int))
        frames = [frames[i] for i in keep]
    return frames


def _file_sha1(path: Path) -> str:
    """SHA-1 of a file's bytes, read in pieces (a splat is tens of megabytes)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frames_key(instance_dir: str | Path, split: str = "train", max_views: int | None = None) -> str:
    """Fingerprint of what :func:`reference_frames` would yield, without reading an image.

    Pooled descriptors are stale when the set of reference views changes, and silently reusing them can
    leak evaluation frames: a view that was pooled is matched to the pixel, so frames moved out of
    ``train/`` to be held out (plan item 8) must not stay in a cached file. The key covers the camera
    file (poses and names), the selected frames with the sizes of their image and depth files, and, when
    depth has to be rendered, size and SHA-1 of the contents of ``splat.ply`` (a retrained splat can keep its
    size). No modification time is used, so that copying an instance (``cp -r``, which does not keep them)
    does not invalidate it.
    """
    instance_dir = Path(instance_dir)
    frames = _listed_frames(instance_dir, split, max_views)
    size = lambda f: None if f is None or not Path(f).exists() else Path(f).stat().st_size  # noqa: E731
    h = hashlib.sha1((instance_dir / split / "cameras.json").read_bytes())
    h.update(json.dumps([[fr["name"], size(fr["rgb"]), size(fr["depth"])] for fr in frames]).encode())
    if any(fr["depth"] is None for fr in frames):
        ply = instance_dir / "splat.ply"
        h.update(json.dumps(None if not ply.exists() else [ply.stat().st_size, _file_sha1(ply)]).encode())
    return h.hexdigest()[:16]


def spot_visibility(camera: Camera, depth: np.ndarray, X: np.ndarray,
                    tol: float = 0.03) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which 3D spots (N,3) a view sees: in front of the camera, inside the image and not occluded.

    The occlusion test is the one of ``baselines._visible``: the depth at the spot's pixel must agree with
    the spot's own depth to within ``tol`` (relative) plus 1 cm. Returns (uv (N,2), z (N,), visible (N,)).
    """
    uv, z = camera.project(np.asarray(X, float).reshape(-1, 3))
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(uv).all(1) & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < camera.width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height))
    idx = np.nonzero(ok)[0]
    d = depth[uv[idx, 1].astype(int), uv[idx, 0].astype(int)]
    with np.errstate(invalid="ignore"):
        ok[idx] = np.isfinite(d) & (np.abs(d - z[idx]) <= tol * np.maximum(z[idx], 1e-6) + 0.01)
    return uv, z, ok


def descriptors_at(grid: torch.Tensor, size: tuple[int, int], u: np.ndarray, v: np.ndarray) -> torch.Tensor:
    """Rows ``upsample(grid, size)[v, u]`` for integer pixels (u, v), without building the (H,W,D) tensor.

    Pooling needs a handful of pixels per reference view; a full-resolution DINOv2 tensor per view would
    cost hundreds of megabytes for them. The sampling is the bilinear, align_corners=False interpolation of
    ``features.upsample``, so the values equal those of ``extractor.dense`` at the same pixels.
    """
    H, W = size
    x = (torch.as_tensor(np.asarray(u), device=grid.device, dtype=torch.float32) + 0.5) * (2.0 / W) - 1.0
    y = (torch.as_tensor(np.asarray(v), device=grid.device, dtype=torch.float32) + 0.5) * (2.0 / H) - 1.0
    out = F.grid_sample(grid.permute(2, 0, 1)[None].float(), torch.stack([x, y], -1)[None, None], mode="bilinear",
                        padding_mode="border", align_corners=False)
    return F.normalize(out[0, :, 0].T, dim=-1)


def _window(depth: np.ndarray, uv: np.ndarray, z: float, tol: float, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (u, v) of the (2*window+1)^2 neighbourhood of a visible spot that lie on the same surface
    (the depth test of the spot itself), so that a spot next to a silhouette does not average in the
    background or an occluder. The centre pixel always passes."""
    H, W = depth.shape
    u, v = int(uv[0]), int(uv[1])
    v0, v1, u0, u1 = max(0, v - window), min(H, v + window + 1), max(0, u - window), min(W, u + window + 1)
    d = depth[v0:v1, u0:u1]
    with np.errstate(invalid="ignore"):
        same = np.isfinite(d) & (np.abs(d - z) <= tol * max(z, 1e-6) + 0.01)
    vs, us = np.nonzero(same)
    return us + u0, vs + v0


# ----------------------------------------------------------------------------- pooled descriptors
@dataclass
class SpotDescriptors:
    """One pooled descriptor per authored anchor, with the per-view vectors it was pooled from.

    Anchors that no reference view sees are kept, with ``n_views`` 0 and a zero ``mean`` row, so that the
    caller can tell "no descriptor" from "not asked for"; :meth:`unseen` lists them.
    """

    anchor_ids: list[str]
    mean: np.ndarray  # (A, D) L2-normalised mean of the per-view unit vectors; zero row when n_views is 0
    views: list[np.ndarray]  # per anchor (n_views, D) unit vectors
    n_views: np.ndarray  # (A,)
    feature: dict  # FeatureExtractor.info() of the extractor used
    view_names: list[list[str]] = field(default_factory=list)  # per anchor: the frames it was seen in
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[1])

    def index(self, anchor_id: str) -> int | None:
        """Row of an anchor that has a descriptor, else None."""
        try:
            i = self.anchor_ids.index(anchor_id)
        except ValueError:
            return None
        return i if self.n_views[i] > 0 else None

    def unseen(self) -> list[str]:
        return [a for a, n in zip(self.anchor_ids, self.n_views) if n == 0]

    def check_extractor(self, extractor) -> None:
        """Raise ValueError when these descriptors were not made with this extractor (or its info dict).

        Descriptors of different extractors are not comparable even when the dimension happens to agree,
        so name, model and dimension must all match. The input resolution only shifts DINOv2 features
        a little, so a different ``short_side`` is logged, not refused. A tiling is refused
        (``TiledDinov2Features``; "tiling" in its info, absent for every other extractor): tiles at another
        zoom describe patches of another size, and with or without the whole-frame half they are other vectors.
        """
        info = extractor if isinstance(extractor, dict) else extractor.info()
        for k in ("name", "model", "dim"):
            if k in info and k in self.feature and info[k] != self.feature[k]:
                raise ValueError(f"spot descriptors were pooled with feature {k}={self.feature[k]!r} "
                                 f"but the extractor has {k}={info[k]!r}; pool them again with this extractor")
        if info.get("tiling") != self.feature.get("tiling"):
            raise ValueError(f"spot descriptors were pooled with tiling {self.feature.get('tiling')!r} but the "
                             f"extractor has {info.get('tiling')!r}; pool them again with this extractor")
        if int(info.get("dim", self.dim)) != self.dim:
            raise ValueError(f"spot descriptors have dimension {self.dim} but the extractor has dim={info['dim']}")
        if info.get("short_side") != self.feature.get("short_side"):
            log.warning("spot descriptors were pooled at short_side=%s, the extractor runs at %s",
                        self.feature.get("short_side"), info.get("short_side"))

    def save(self, path: str | Path) -> Path:
        """Write everything to one .npz at exactly ``path``. It is written to a temporary file of its own
        and then renamed, so a reader never sees half a file and two writers (server and evaluation) do
        not write into each other's."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = json.dumps({"format": FORMAT, "version": 1, "feature": self.feature, "meta": self.meta}, default=_plain)
        D = self.dim
        flat = np.concatenate([np.zeros((0, D), np.float32)] + [np.asarray(v, np.float32).reshape(-1, D) for v in self.views])
        owner = np.concatenate([np.zeros(0, np.int32)] + [np.full(len(v), i, np.int32) for i, v in enumerate(self.views)])
        names = [n for i, v in enumerate(self.views)
                 for n in (self.view_names[i] if i < len(self.view_names) else [""] * len(v))]
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez_compressed(f, header=np.array(header), anchor_ids=np.array(self.anchor_ids, dtype=str),
                                    mean=self.mean.astype(np.float32), n_views=np.asarray(self.n_views, np.int32),
                                    view_desc=flat, view_anchor=owner, view_names=np.array(names, dtype=str))
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    @staticmethod
    def load(path: str | Path, extractor=None) -> "SpotDescriptors":
        """Read a file written by :meth:`save`. With ``extractor`` (or its info dict), refuse a mismatch."""
        with np.load(Path(path), allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            if header.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            mean, owner, flat, names = z["mean"], z["view_anchor"], z["view_desc"], z["view_names"]
            ids = [str(a) for a in z["anchor_ids"]]
            n_views = z["n_views"].astype(np.int64)
        views = [flat[owner == i] for i in range(len(ids))]
        view_names = [[str(n) for n in names[owner == i]] for i in range(len(ids))]
        sp = SpotDescriptors(ids, mean, views, n_views, header.get("feature", {}), view_names, header.get("meta", {}))
        if extractor is not None:
            sp.check_extractor(extractor)
        return sp


def _plain(o):
    """JSON fallback for the numpy scalars, arrays and paths that end up in ``meta``."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"{type(o).__name__} cannot be stored in the header of a spot descriptor file")


@torch.no_grad()
def pool_spot_descriptors(anchors: list[dict], frames: Iterable[tuple[Camera, np.ndarray, np.ndarray]], extractor,
                          tol: float = 0.03, window: int = 1) -> SpotDescriptors:
    """Pool the dense descriptor at every anchor's authored 3D spot over the views that see it.

    ``frames`` yields (camera, image, depth), e.g. :func:`reference_frames`. Features are computed once
    per frame, only for frames that see at least one anchor, and read at the camera's resolution exactly
    as ``extractor.dense`` would give them. A spot counts as seen when :func:`spot_visibility` says so.
    Pooling is the mean of the per-view unit vectors, renormalised; the per-view vectors are kept for
    max-over-views scoring and for diagnostics.

    ``window`` is the pixel radius averaged around the projected spot (default 1, a 3x3 patch, same-surface
    pixels only). The projection of an authored spot is off by a pixel or so (pose error, splat depth, the
    snap of the anchor onto a Gaussian centre), and flooring it to one pixel picks an arbitrary neighbour.
    Averaging the neighbourhood costs nothing where features are smooth (DINOv2 tokens are upsampled from a
    14-pixel patch grid, so a 3x3 mean is nearly the centre value) and removes that arbitrariness where they
    are not (the handcrafted descriptor has stride 2). A larger window would start to blur small controls.
    This is an argument, not a measurement: on the procedural data, where poses are exact, windows of 0, 1
    and 2 pixels differ by no more than one or two placements in either direction.
    """
    tol, window = float(tol), int(window)
    ids = [str(a["id"]) for a in anchors]
    has_pos = np.array([a.get("position") is not None for a in anchors], bool)
    X = np.array([a["position"] if ok else [np.nan] * 3 for a, ok in zip(anchors, has_pos)], float).reshape(-1, 3)
    per: list[list[np.ndarray]] = [[] for _ in anchors]
    names: list[list[str]] = [[] for _ in anchors]
    n_frames = 0
    info = extractor.info()
    # An extractor with the stock ``dense`` (grid, then bilinear upsampling) is sampled at the needed pixels only,
    # and so is one that says its own ``dense`` gives the same (``dense_is_upsampled_grid``).
    light = hasattr(extractor, "extract") and (getattr(type(extractor), "dense", None) is FeatureExtractor.dense
                                               or bool(getattr(extractor, "dense_is_upsampled_grid", False)))
    for cam, image, depth in frames:
        n_frames += 1
        if depth.shape != (cam.height, cam.width):
            raise ValueError(f"depth of frame {cam.name!r} is {depth.shape}, its camera is {(cam.height, cam.width)}")
        uv, z, ok = spot_visibility(cam, depth, X, tol)
        if not ok.any():
            continue
        seen = np.nonzero(ok)[0]
        pix = [_window(depth, uv[i], float(z[i]), tol, window) for i in seen]
        us, vs = np.concatenate([p[0] for p in pix]), np.concatenate([p[1] for p in pix])
        size = (cam.height, cam.width)
        if light:
            f = descriptors_at(extractor.extract(image), size, us, vs)
        else:
            f = extractor.dense(image, size=size)[torch.as_tensor(vs), torch.as_tensor(us)].float()
        k = 0
        for i, p in zip(seen, pix):
            m = F.normalize(f[k: k + len(p[0])].mean(0), dim=0)
            k += len(p[0])
            per[i].append(m.cpu().numpy().astype(np.float32))
            names[i].append(cam.name)
    D = int(per[int(np.argmax([len(p) for p in per]))][0].shape[0]) if any(per) else int(info.get("dim", 0))
    mean = np.zeros((len(anchors), D), np.float32)
    views = []
    for i, p in enumerate(per):
        v = np.stack(p).astype(np.float32) if p else np.zeros((0, D), np.float32)
        views.append(v)
        if p:
            m = v.mean(0)
            mean[i] = m / max(float(np.linalg.norm(m)), 1e-12)
    sp = SpotDescriptors(ids, mean, views, np.array([len(p) for p in per], np.int64), info, names,
                         {"tol": tol, "window": window, "n_frames": n_frames, "anchors_key": anchors_key(anchors)})
    if sp.unseen():
        log.warning("spot descriptors: %d of %d anchors are visible in none of the %d views and get no descriptor: %s",
                    len(sp.unseen()), len(ids), n_frames, ", ".join(sp.unseen()))
    return sp


def anchors_key(anchors: list[dict]) -> str:
    """Hash of the anchor ids and authored positions: a cached file is stale when this changes."""
    rows = [[str(a["id"]), None if a.get("position") is None else [round(float(x), 5) for x in a["position"]]]
            for a in anchors]
    return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:16]


def spot_cache_path(instance_dir: str | Path, key: str, extractor) -> Path:
    """Where the pooled descriptors of one guidance package (``key`` = its id) live for a reference instance:
    ``<instance>/spots/<key>__<extractor>.npz``, next to ``lifted/``, which holds the part descriptors.
    The extractor's part of the name is its name, model and short side, and its tiling when it has one, so
    that the files of two settings never share a name."""
    info = extractor if isinstance(extractor, dict) else extractor.info()
    tag = "-".join(str(info[k]).split("/")[-1] for k in ("name", "model", "short_side", "tiling")
                   if info.get(k) is not None)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{key}__{tag}")
    return Path(instance_dir) / "spots" / f"{safe}.npz"


def cached_spot_descriptors(instance_dir: str | Path, anchors: list[dict], extractor, key: str = "guidance",
                            split: str = "train", device: str | None = None, max_views: int | None = None,
                            tol: float = 0.03, window: int = 1, path: str | Path | None = None,
                            refresh: bool = False) -> SpotDescriptors:
    """Load the pooled descriptors of a reference instance, pooling and saving them when the file is missing
    or stale.

    Stale is any of: another extractor, re-authored anchors (ids or positions), another ``tol`` or ``window``,
    another ``split`` or ``max_views``, or a changed set of reference views (:func:`frames_key`). A file from
    before the view set was recorded counts as stale. When the file cannot be written (a read-only folder,
    or on Windows a reader holding it open) the pooled descriptors are returned all the same.
    """
    instance_dir = Path(instance_dir)
    path = Path(path) if path is not None else spot_cache_path(instance_dir, key, extractor)
    max_views = int(max_views) if max_views else None
    want = {"anchors_key": anchors_key(anchors), "tol": float(tol), "window": int(window), "split": str(split),
            "max_views": max_views, "frames_key": frames_key(instance_dir, split, max_views)}
    if path.exists() and not refresh:
        try:
            sp = SpotDescriptors.load(path, extractor)
            changed = [k for k, v in want.items() if sp.meta.get(k) != v]
            if not changed:
                return sp
            log.info("spot descriptors at %s are stale (%s changed); pooling again", path, ", ".join(changed))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            log.info("spot descriptors at %s cannot be used (%s); pooling again", path, e)
    sp = pool_spot_descriptors(anchors, reference_frames(instance_dir, split, device, max_views), extractor, tol, window)
    sp.meta.update({**want, "instance": instance_dir.as_posix(), "key": key})
    try:
        sp.save(path)
    except OSError as e:
        log.warning("spot descriptors could not be saved to %s (%s); they will be pooled again next time", path, e)
    return sp


# ----------------------------------------------------------------------------- live placement
@dataclass
class DenseConfig:
    """Parameters of :func:`place_dense`. None of them is fitted to real data yet (plan item 7).

    confidence = min(max_confidence, q * share)  with
        q     = clip((s - sim_lo) / (sim_hi - sim_lo), 0, 1)   s = descriptor similarity at the placed pixel
        share = softmax share (``temperature``) of the placed pixel among the ``n_peaks`` best distinct
                peaks of the similarity map
    (lower still when a prior chose a pixel that looks worse than an alternative: see :func:`place_dense`).

    ``sim_lo`` and ``sim_hi`` are not those of ``baselines._conf_from_sim`` (0.2 and 0.8): a pooled descriptor
    sits higher than a single-view one. On the procedural cabinet the best pixel of a frame has similarity
    0.56-0.92 with DINOv2 (0.68-1.0 handcrafted) and the median object pixel 0.32-0.37, so 0.2-0.8 gave
    q = 1 for nearly every placement. With "max" scoring similarities run higher still (median 0.40-0.67).
    """

    score: str = "mean"  # "mean": similarity to the pooled descriptor; "max": best similarity over the reference views
    n_candidates: int = 3  # distinct peaks reported
    n_peaks: int = 4  # distinct peaks that share the probability; apart from n_candidates so that showing fewer
    #                   candidates does not change the confidence (raised to n_candidates when that is larger)
    nms_radius: float = 0.05  # peaks are at least this far apart, as a fraction of the image diagonal
    sim_lo: float = 0.35  # similarity that maps to quality 0: about the median object pixel (see above)
    sim_hi: float = 1.0  # similarity that maps to quality 1: an exact match, so q does not saturate
    temperature: float = 0.05  # similarity margin scale of the peak softmax
    # Ceiling of the reported confidence. q * share does not tell right from wrong placements on the procedural
    # data (AUROC 0.44-0.54 with the default scoring, on 16 and 31 placements), so until it is fitted no dense
    # placement is reported as more likely right than dense placements were measured to be across instances with
    # DINOv2: 10 of 31 within 3 cm on the procedural cabinet (15 of 42 on the real De'Longhi frames, plan item 6,
    # in-sample). With the handcrafted test descriptor the rate is lower still (4 of 31). 1.0 turns the ceiling off.
    max_confidence: float = 0.32
    prior_weight: float = 0.15  # the most similarity a pixel far from the prior loses when the pixel is chosen
    prior_trust: float = 0.0  # share of that penalty that also counts in the confidence; 0 = appearance alone
    prior_sigma_m: float = 0.05  # default sigma of an xyz prior (metres)
    prior_sigma_frac: float = 0.08  # default sigma of a uv prior, as a fraction of the image diagonal
    view_chunk: int = 16  # reference views scored at once in "max" mode (bounds memory)


@dataclass
class SpotPrior:
    """Where a spot is expected in the live frame: ``uv`` (pixels) or ``xyz`` (world; needs the camera),
    with ``sigma`` in pixels for uv and metres for xyz (None = the DenseConfig default)."""

    uv: list | None = None
    xyz: list | None = None
    sigma: float | None = None


@dataclass
class DensePlacement(Placement):
    """A Placement made by dense matching, with the raw quantities behind its confidence. They are what a
    calibration needs (plan item 7); ``to_dict`` includes them."""

    similarity: float | None = None  # descriptor similarity at the placed pixel, without the prior
    peak_share: float | None = None  # softmax share of the placed pixel among the distinct peaks
    raw_confidence: float | None = None  # q * peak_share, before the max_confidence ceiling


def _similarity(flat: torch.Tensor, spots: SpotDescriptors, i: int, cfg: DenseConfig) -> torch.Tensor:
    if cfg.score == "mean":
        return flat @ torch.as_tensor(spots.mean[i], device=flat.device, dtype=flat.dtype)
    if cfg.score != "max":
        raise ValueError(f"unknown score {cfg.score!r}; use one of {SCORES}")
    views = torch.as_tensor(np.asarray(spots.views[i], np.float32), device=flat.device, dtype=flat.dtype)
    chunk = max(1, int(cfg.view_chunk))
    best = None
    for k in range(0, len(views), chunk):
        s = (flat @ views[k: k + chunk].T).amax(1)
        best = s if best is None else torch.maximum(best, s)
    return best


class _PriorMaps:
    """Per-frame state for the prior: pixel-centre grids and, with depth and a camera, the world point of
    every pixel. Built on first use and shared by all anchors of the frame."""

    def __init__(self, H: int, W: int, camera: Camera | None, depth: np.ndarray | None, device, cfg: DenseConfig) -> None:
        self.H, self.W, self.camera, self.depth, self.device, self.cfg = H, W, camera, depth, device, cfg
        self._grid = None
        self._points = None

    def grid(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._grid is None:
            u = torch.arange(self.W, device=self.device, dtype=torch.float32) + 0.5
            v = torch.arange(self.H, device=self.device, dtype=torch.float32) + 0.5
            self._grid = (u[None, :], v[:, None])
        return self._grid

    def points(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.camera is None or self.depth is None:
            return None
        if self._points is None:
            d = np.asarray(self.depth, np.float64)
            valid = np.isfinite(d) & (d > 0)
            P = self.camera.unproject(self.camera.pixel_centers().reshape(-1, 2), np.where(valid, d, 1.0).reshape(-1))
            self._points = (torch.as_tensor(P.reshape(self.H, self.W, 3), dtype=torch.float32, device=self.device),
                            torch.as_tensor(valid, device=self.device))
        return self._points

    def weight(self, pr: SpotPrior | dict) -> torch.Tensor:
        """(H,W) prior weight in [0,1]: a Gaussian of the distance to the predicted spot.

        An xyz prior measures the distance in 3D where the frame has depth (so a pixel in front of or behind
        the predicted spot is far, as it should be) and in the image elsewhere, with sigma converted to
        pixels at the predicted depth.
        """
        if isinstance(pr, dict):
            pr = SpotPrior(pr.get("uv"), pr.get("xyz"), pr.get("sigma"))
        U, V = self.grid()
        if pr.xyz is not None:
            if self.camera is None:
                raise ValueError("an xyz prior needs the live camera")
            X = np.asarray(pr.xyz, float)
            sigma = float(pr.sigma) if pr.sigma else self.cfg.prior_sigma_m
            uv, z = self.camera.project(X[None])
            if z[0] > 1e-6:
                s_px = max(self.camera.fx * sigma / z[0], 1e-6)
                d2 = ((U - float(uv[0, 0])) ** 2 + (V - float(uv[0, 1])) ** 2) / s_px ** 2
            else:  # predicted behind the camera: the image says nothing about it
                d2 = torch.full((self.H, self.W), float("inf"), device=self.device)
            pts = self.points()
            if pts is not None:
                P, valid = pts
                d3 = ((P - torch.as_tensor(X, dtype=torch.float32, device=self.device)) ** 2).sum(-1) / sigma ** 2
                d2 = torch.where(valid, d3, d2)
        elif pr.uv is not None:
            sigma = float(pr.sigma) if pr.sigma else self.cfg.prior_sigma_frac * math.hypot(self.H, self.W)
            d2 = ((U - float(pr.uv[0])) ** 2 + (V - float(pr.uv[1])) ** 2) / max(sigma, 1e-6) ** 2
        else:
            raise ValueError("a prior needs uv or xyz")
        return torch.exp(-0.5 * d2)


def _window_max(x: torch.Tensor, radius: int, dim: int) -> torch.Tensor:
    """Maximum of ``x`` over the window [i - radius, i + radius] along ``dim``.

    Built by doubling the window (max of two shifted copies), so the cost grows with log(radius). A pooling
    kernel of the same width costs its width per pixel, and the width grows with the image: it took 1.6 s
    per anchor on a 1920x1080 frame on the CPU.
    """
    width = 2 * radius + 1
    pad = list(x.shape)
    pad[dim] = radius
    edge = torch.full(pad, float("-inf"), dtype=x.dtype, device=x.device)
    m = torch.cat([edge, x, edge], dim)
    size = 1  # m[i] is the maximum of ``size`` padded elements from i on
    while 2 * size <= width:
        n = m.shape[dim]
        m = torch.maximum(m.narrow(dim, 0, n - size), m.narrow(dim, size, n - size))
        size *= 2
    if size < width:
        n, shift = m.shape[dim], width - size
        m = torch.maximum(m.narrow(dim, 0, n - shift), m.narrow(dim, shift, n - shift))
    return m


def find_peaks(score: torch.Tensor, radius: int, k: int) -> list[tuple[int, int, float]]:
    """The k highest distinct peaks of an (H,W) map as (u, v, value), best first.

    A peak is the maximum of its own (2*radius+1) square neighbourhood, so the shoulder of a higher peak
    is never reported as an alternative; greedy suppression within ``radius`` then keeps one pixel per
    peak when a peak is a plateau of equal values. -inf (or nan) marks pixels that may not be chosen.
    The first peak is the maximum of the map.
    """
    H, W = score.shape
    score = torch.where(torch.isnan(score), torch.full_like(score, float("-inf")), score)
    pooled = _window_max(_window_max(score, radius, 1), radius, 0)
    cand = torch.where((score >= pooled) & torch.isfinite(score), score, torch.full_like(score, float("-inf")))
    out = []
    for _ in range(k):
        i = int(torch.argmax(cand))
        v, u = divmod(i, W)
        val = float(cand[v, u])
        if not math.isfinite(val):
            break
        out.append((u, v, val))
        v0, v1, u0, u1 = max(0, v - radius), min(H, v + radius + 1), max(0, u - radius), min(W, u + radius + 1)
        dv = torch.arange(v0, v1, device=score.device)[:, None] - v
        du = torch.arange(u0, u1, device=score.device)[None, :] - u
        cand[v0:v1, u0:u1][(dv ** 2 + du ** 2) <= radius ** 2] = float("-inf")
    return out


def _shares(picks: list[tuple[int, int, float]], peaks: list[tuple[int, int, float]], radius: int, t: float) -> np.ndarray:
    """Softmax share of every pick among the distinct peaks of the evidence map.

    ``picks`` are the candidate pixels and ``peaks`` the peaks of the evidence, both as (u, v, evidence),
    the peaks best first. Without a prior the two are the same list and this is a plain softmax. With one,
    a pick need not be a peak. A pick within ``radius`` of a peak stands for that peak (the nearest one,
    and each peak for one pick at most) and competes with all the other peaks; a pick near no peak is an
    extra hypothesis and adds its weight to the total. A pick never has more evidence than the peak it
    stands for, or than the best peak, so no pick gets a larger share than the best peak has on its own,
    and the shares sum to at most 1.
    """
    top = peaks[0][2]
    w = np.exp((np.array([p[2] for p in peaks], float) - top) / t)
    x = np.exp((np.array([p[2] for p in picks], float) - top) / t)
    at = np.array([p[:2] for p in peaks], float)
    unowned = np.ones(len(peaks), bool)
    total = float(w.sum())
    for (u, v, _), xk in zip(picks, x):
        d2 = np.where(unowned, ((at - [u, v]) ** 2).sum(1), np.inf)
        j = int(np.argmin(d2))
        if d2[j] <= radius ** 2:
            unowned[j] = False
        else:
            total += float(xk)
    return x / total


def _ref_part(a: dict) -> int:
    """The anchor's reference part id; place_anchors stores the part's index in the RegionSet instead,
    which place_hybrid keeps."""
    return -1 if a.get("part_id") is None else int(a["part_id"])


def _none(a: dict) -> Placement:
    return Placement(anchor_id=a["id"], ref_part=_ref_part(a), region=-1, region_id=None, uv=None, xyz=None,
                     confidence=0.0, source="none")


@torch.no_grad()
def place_dense(anchors: list[dict], spots: SpotDescriptors, live_dense: torch.Tensor, camera: Camera | None = None,
                depth: np.ndarray | None = None, roi: np.ndarray | None = None,
                prior: dict | None = None, cfg: DenseConfig | None = None) -> list[Placement]:
    """Place every anchor at the live pixel that best matches its pooled spot descriptor.

    live_dense  (H,W,D) unit descriptors of the live frame, on any device, from the extractor that pooled
                ``spots`` (the dimension is checked here; check the rest with ``spots.check_extractor``).
    roi         (H,W) bool: where a placement may land, e.g. where depth is valid (on the object).
    prior       {anchor id: SpotPrior or dict(uv=.. | xyz=.., sigma=..)}: where the spot is expected.
    camera, depth  give each placement its 3D point (``camera.unproject`` at the placed pixel).

    Scoring. The default ``cfg.score="mean"`` compares with the pooled descriptor. It is the variant
    measured on the real scans (15 of 42 De'Longhi steps within 3 cm, plan item 6), it costs one product
    per anchor, and averaging over views removes what is particular to one view. ``"max"`` takes the best
    similarity over the single reference views; it keeps view-dependent appearance (a shiny part seen
    from the side) but is the maximum of many noisy maps, so distractors rise as well. On procedural
    data with DINOv2 "max" placed a few more steps within 3 cm (14 against 10 of 31 on the cabinet), too
    few to decide; it has not been run on real frames. Compare both there before changing the default.

    Prior. The pixel is chosen by ``similarity - prior_weight * (1 - g)``, with g a Gaussian of the distance
    to the predicted spot. The penalty is bounded: a pixel that beats every other by more than
    ``prior_weight`` wins wherever it is, so geometry narrows the search and breaks ties between look-alikes
    but cannot overrule a clear match. It is added, not multiplied, because cosine similarities can be
    negative. The prior chooses the pixel and nothing else: the confidence is computed from appearance
    alone (below), so a prior can lower it, by moving the placement off the best match, and can never raise
    it above what the same frame gives without a prior. A geometric guess must not come back as a
    confident match (plan cause 5). ``cfg.prior_trust`` > 0 lets the prior count as evidence; leave it at 0
    until a calibration shows how much the prior is worth.

    Result per anchor: a :class:`DensePlacement` with ``uv`` at the pixel centre (u + 0.5, v + 0.5), ``xyz``
    when the pixel has depth, ``source="dense"``, no region, and ``candidates``: the distinct peaks of the
    score, best first, in the form ``place_anchors`` uses. The first candidate is the placement and its
    ``prob`` is the confidence. An anchor without a descriptor, or with an empty roi, comes back as a plain
    Placement with ``source="none"`` and confidence 0. There is no "not visible" outcome: a spot that is
    out of view is still placed on its best look-alike.

    Confidence. Every candidate gets  q * share  (see :class:`DenseConfig`). q maps the plain descriptor
    similarity at the pixel to [0,1]: when nothing in the frame looks like the spot, q is low wherever the
    prior put the placement. share is the pixel's softmax share among the ``n_peaks`` best distinct peaks
    of the similarity map: 1/2 for two equally good spots, 1/n for a featureless map, near 1 for a peak
    without a rival. All candidates are then scaled by one factor so that none exceeds
    ``cfg.max_confidence``; ``candidates[0]["prob"]`` is the placement's confidence, the probabilities sum
    to at most 1 and what is missing stands for "none of these". Without a prior they are descending. With
    one, the order is that of the prior-aware score, so a later candidate can carry a higher probability
    than the placement: that is a spot which looks more like the reference than the one the prior chose.
    The values before the ceiling are kept in ``similarity``, ``peak_share`` and ``raw_confidence``.
    This mapping is NOT calibrated. On the procedural data q * share did not separate right from wrong
    placements (AUROC 0.44-0.54), which is why the ceiling is a measured hit rate and not 1. Do not show
    the number as a probability before AUROC and ECE have been measured for ``source="dense"`` on labelled
    real placements.
    """
    cfg = cfg or DenseConfig()
    if cfg.score not in SCORES:
        raise ValueError(f"unknown score {cfg.score!r}; use one of {SCORES}")
    H, W, D = live_dense.shape
    if D != spots.dim:
        raise ValueError(f"live features have dimension {D} but the spot descriptors have {spots.dim} "
                         f"(pooled with {spots.feature}); use the same extractor for both")
    if roi is not None and np.asarray(roi).shape != (H, W):
        raise ValueError(f"roi is {np.asarray(roi).shape}, the live features are {(H, W)}")
    if depth is not None and np.asarray(depth).shape != (H, W):
        raise ValueError(f"depth is {np.asarray(depth).shape}, the live features are {(H, W)}")
    if camera is not None and (camera.height, camera.width) != (H, W):
        raise ValueError(f"the camera is {(camera.height, camera.width)}, the live features are {(H, W)}; "
                         f"compute them with extractor.dense(image, size=(camera.height, camera.width))")
    flat = live_dense.reshape(-1, D).float()
    dev = flat.device
    allowed = None if roi is None else torch.as_tensor(np.asarray(roi, bool), device=dev)
    radius = max(1, round(cfg.nms_radius * math.hypot(H, W)))
    n_peaks = max(2, int(cfg.n_peaks), int(cfg.n_candidates))
    t = max(float(cfg.temperature), 1e-9)
    maps = _PriorMaps(H, W, camera, depth, dev, cfg)
    out = []
    for a in anchors:
        i = spots.index(str(a["id"]))
        if i is None:
            out.append(_none(a))
            continue
        sim = _similarity(flat, spots, i, cfg).reshape(H, W)
        if allowed is not None:
            sim = sim.masked_fill(~allowed, float("-inf"))
        pr = prior.get(a["id"]) if prior else None
        if pr is None:
            evidence = sim
            picks = peaks = find_peaks(sim, radius, n_peaks)
        else:
            penalty = cfg.prior_weight * (1.0 - maps.weight(pr))
            picks = find_peaks(sim - penalty, radius, n_peaks)
            evidence = sim - cfg.prior_trust * penalty if cfg.prior_trust else sim
            peaks = find_peaks(evidence, radius, n_peaks)
        if not picks:
            out.append(_none(a))
            continue
        share = _shares([(u, v, float(evidence[v, u])) for u, v, _ in picks], peaks, radius, t)
        s = np.array([float(sim[v, u]) for u, v, _ in picks])
        raw = np.clip((s - cfg.sim_lo) / max(cfg.sim_hi - cfg.sim_lo, 1e-9), 0.0, 1.0) * share
        probs = raw * min(1.0, cfg.max_confidence / max(float(raw.max()), 1e-12))
        cands = []
        for (cu, cv, _), p in zip(picks[: max(1, cfg.n_candidates)], probs):
            uv = [cu + 0.5, cv + 0.5]
            cands.append({"region": -1, "region_id": None, "prob": float(p), "uv": uv,
                          "xyz": _unproject(camera, depth, uv, cu, cv)})
        out.append(DensePlacement(anchor_id=a["id"], ref_part=_ref_part(a), region=-1, region_id=None,
                                  uv=list(cands[0]["uv"]), xyz=None if cands[0]["xyz"] is None else list(cands[0]["xyz"]),
                                  confidence=float(probs[0]), source="dense", candidates=cands,
                                  similarity=float(s[0]), peak_share=float(share[0]), raw_confidence=float(raw[0])))
    return out


def _unproject(camera: Camera | None, depth: np.ndarray | None, uv: list, u: int, v: int) -> list | None:
    if camera is None or depth is None:
        return None
    d = depth[v, u]
    if not np.isfinite(d) or d <= 0:
        return None
    return camera.unproject(np.asarray(uv, float)[None], np.array([d]))[0].tolist()


def priors_from_placements(placements: list[Placement], sigma_m: float | None = None,
                           sigma_px: float | None = None, use_xyz: bool = True) -> dict[str, SpotPrior]:
    """Search priors from the positions other placements predict (the matcher's geometric fallback):
    xyz when the placement has one (and ``use_xyz``: an xyz prior needs the live camera), else uv.
    A sigma of None leaves the DenseConfig default."""
    out = {}
    for p in placements:
        if p.xyz is not None and use_xyz:
            out[p.anchor_id] = SpotPrior(xyz=list(p.xyz), sigma=sigma_m)
        elif p.uv is not None:
            out[p.anchor_id] = SpotPrior(uv=list(p.uv), sigma=sigma_px)
    return out


def place_hybrid(anchors: list[dict], part_placements: list[Placement], spots: SpotDescriptors, live_dense: torch.Tensor,
                 camera: Camera | None = None, depth: np.ndarray | None = None, roi: np.ndarray | None = None,
                 cfg: DenseConfig | None = None, sigma_m: float | None = None,
                 sigma_px: float | None = None) -> list[Placement]:
    """Part match where the matcher assigned a segment, dense spot match everywhere else.

    ``part_placements`` are the placements of ``place_anchors`` for the same anchors, in the same order.
    A placement with ``source="match"`` is returned unchanged. For any other one the anchor is placed
    by :func:`place_dense`; where the matcher fell back to its geometric prediction, that prediction is
    the search prior (plan cause 4: geometry narrows the search, matching decides). The dense result
    replaces position, confidence, candidates and source ("dense") and keeps every other field of the
    part placement, so what the matcher said about the part (for example its "not visible" probability)
    survives. An anchor that has no spot descriptor keeps its part placement as it was.

    The confidence that replaces the matcher's fallback hit rate is the dense one, and it is uncalibrated:
    it never exceeds ``cfg.max_confidence`` and the prior does not raise it (see :func:`place_dense`).
    The matcher's "not visible" probability is not folded into it; a display should use both.
    """
    if len(anchors) != len(part_placements) or any(a["id"] != p.anchor_id for a, p in zip(anchors, part_placements)):
        raise ValueError("part_placements must hold one placement per anchor, in the order of anchors")
    todo = [k for k, p in enumerate(part_placements) if p.source != "match"]
    prior = priors_from_placements([part_placements[k] for k in todo if part_placements[k].source == "geometry"],
                                   sigma_m, sigma_px, use_xyz=camera is not None)
    dense = place_dense([anchors[k] for k in todo], spots, live_dense, camera, depth, roi, prior, cfg)
    out = list(part_placements)
    for k, d in zip(todo, dense):
        if d.source == "dense":
            kept = {f.name: getattr(part_placements[k], f.name) for f in fields(Placement)}
            kept.update(region=-1, region_id=None, uv=d.uv, xyz=d.xyz, confidence=d.confidence, source="dense",
                        candidates=d.candidates, similarity=d.similarity, peak_share=d.peak_share,
                        raw_confidence=d.raw_confidence)
            out[k] = DensePlacement(**kept)
    return out
