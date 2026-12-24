"""Instance preparation for real captures: a normalised machine frame, and held-out views.

Both are plain numpy so they can be tested without gsplat or COLMAP (``scripts/real`` only wires them up).

**Normalised frame.** ``scripts/real/prep_instance.py`` puts +Z toward the tripod camera (about 20 deg off the
machine's front) and the origin on the table under the point the cameras looked at. Two captures of one machine
then differ by a yaw and a shift, and two machines are not comparable. `footprint_frame` turns the frame about
the vertical so that +Z is the machine's front and puts the origin under the centre of its footprint:

* the footprint is the horizontal extent of the machine's Gaussians, without a band just above the table (ruler,
  cables, table remnants), without anything that stands apart from the machine (a cup, a jug, floaters: only the
  heaviest connected object of an occupancy grid is kept) and with a small share trimmed on every side (haze;
  thin protrusions such as a steam wand or a portafilter handle, which may be in or out);
* its orientation is that of the minimum-area bounding rectangle, found by scanning the angle. The trimmed area
  of a filled footprint has two shallow minima 1-2 deg either side of the true angle, so the angle taken is the
  centre of the basin around the minimum, not the minimum itself;
* a part that holds about as large a share of the points as the trim makes one trim level unstable, so the
  fit is made at several levels and the yaw and the centre are the medians;
* the front is the rectangle axis closest to the hint (the tripod direction), so the result never flips by
  90 or 180 deg relative to the hint;
* when the footprint has no usable orientation (round, or the hint is on the rectangle's diagonal) the hint's
  yaw is kept and the diagnostics say so. The origin still moves to the footprint centre.

Limits, all to be checked by eye on the real scans. An object that touches the machine, or stands within about
3 cm of it, cannot be told apart from it and moves the frame (`detached_share` in the diagnostics reports only
what was recognised as separate): clear the table. A part to one side that holds more of the points than the
trim (a tank bulging out at the back left) can turn the trimmed rectangle by several degrees; the trim levels
then disagree (`yaw_trim_spread_deg`). Either way two captures of one machine still get the same frame, as long
as the same things stand in the same places.

**Held-out views.** `choose_splits` removes every Nth walk view, plus explicitly listed frames (tripod frames at
rest, frames with step parts hidden), before the splat is trained, so that they can serve as transfer targets
the splat has never seen. `splits_from_flags` is that choice as train_splat.py's flags ask for it, and
`views_by_split` reads it back from views.json (train_splat.py and prep_instance.py both go through it).
`prep_changes` tells prep_instance.py whether a new run leaves lifted parts of an older run stale.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

TRAIN, HELDOUT = "train", "heldout"
DEFAULT_TRIMS = (0.01, 0.015, 0.02, 0.025, 0.03)


# ----------------------------------------------------------------------------- footprint frame
@dataclass
class FootprintFrame:
    """A machine frame: x_normalised = T @ x_current (rigid; +Y up, +Z the machine's front, origin on the table)."""
    yaw: float                # radians about up, from the hint to the front (0 when the hint's yaw was kept)
    origin: np.ndarray        # (3,) new origin in the current frame: footprint centre, on the table plane
    T: np.ndarray             # (4,4) current frame -> normalised frame
    diagnostics: dict = field(default_factory=dict)


def _wquantile(v: np.ndarray, w: np.ndarray | None, qs: Sequence[float]) -> np.ndarray:
    """Quantiles of `v`, weighted by `w` (midpoint rule) when given."""
    if w is None:
        return np.quantile(v, qs)
    order = np.argsort(v, kind="stable")
    cw = np.cumsum(w[order])
    return np.interp(np.asarray(qs) * cw[-1], cw - 0.5 * w[order], v[order])


def _extents(ab: np.ndarray, w: np.ndarray | None, deg: float, trims: np.ndarray) -> np.ndarray:
    """Per trim level, the trimmed extent (lo, hi) along the axis at `deg` from the first coordinate, then
    (lo, hi) across it: an array (len(trims), 4). All levels share one sort."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    qs = np.r_[trims, 1.0 - trims]
    qu = _wquantile(ab[:, 0] * c + ab[:, 1] * s, w, qs)
    qv = _wquantile(ab[:, 1] * c - ab[:, 0] * s, w, qs)
    k = len(trims)
    return np.stack([qu[:k], qu[k:], qv[:k], qv[k:]], axis=1)


def _wrap45(deg):
    """An angle between rectangle axes, which repeat every 90 deg, in [-45, 45)."""
    return (np.asarray(deg, dtype=np.float64) + 45.0) % 90.0 - 45.0


def _horizontal_basis(front_hint, up) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    z0 = np.asarray(front_hint, dtype=np.float64)
    z0 = z0 - (z0 @ up) * up
    if np.linalg.norm(z0) < 1e-6:
        raise ValueError("front_hint is parallel to up: it gives no horizontal direction")
    z0 /= np.linalg.norm(z0)
    return np.cross(up, z0), up, z0


def _components(occ: np.ndarray, diagonal: bool = True) -> np.ndarray:
    """Connected components of a boolean grid: a label >= 1 per occupied cell, 0 elsewhere. Cells that touch at
    a corner are connected when `diagonal`. Plain numpy (every cell takes the smallest label around it until
    nothing changes), which is enough for a grid this small."""
    big = occ.size + 1
    lab = np.where(occ, np.arange(1, big).reshape(occ.shape), big)
    n, m = occ.shape
    around = [(i, j) for i in range(3) for j in range(3) if diagonal or i == 1 or j == 1]
    while True:
        p = np.pad(lab, 1, constant_values=big)
        new = np.where(occ, np.minimum.reduce([p[i:i + n, j:j + m] for i, j in around]), big)
        if np.array_equal(new, lab):
            return np.where(occ, lab, 0)
        lab = new


def main_component(ab: np.ndarray, w: np.ndarray | None = None, *, cell: float = 0.01, join: float = 0.03,
                   haze: float = 0.05) -> tuple[np.ndarray, dict]:
    """Which horizontal points (N,2) belong to the heaviest connected object: (boolean mask, report).

    The points are binned to a grid of `cell` metres (coarser when the cloud is sparse or very wide; the report
    gives the size used). A cell counts as occupied when it holds at least `haze` times the weight of a typical
    cell (the cell at the middle of the weight), so that floaters, which come one to a cell, cannot bridge two
    objects. Occupied cells less than about `join` apart (to within a cell) are one object. A point is kept when
    its cell is that close to the heaviest object or enclosed by it: the top of a machine is thin next to its
    walls and may not count as occupied, but it is inside them.
    A cup 5 cm or more from the machine is left out however many points it holds, as long as the machine holds
    more; one within about 3 cm of the machine is taken for a part of it.
    """
    ab = np.asarray(ab, dtype=np.float64).reshape(-1, 2)
    wt = np.ones(len(ab)) if w is None else np.asarray(w, dtype=np.float64).reshape(-1)
    lo, hi = ab.min(axis=0), ab.max(axis=0)
    q = np.quantile(ab, [0.02, 0.98], axis=0)
    dense = 2.0 * math.sqrt(max(float(np.prod(q[1] - q[0])), 1e-12) / len(ab))  # about four points a cell
    size = max(cell, dense, float((hi - lo).max()) / 400.0)
    ij = np.floor((ab - lo) / size).astype(np.int64)
    n, m = int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1
    flat = ij[:, 0] * m + ij[:, 1]
    cw = np.bincount(flat, weights=wt, minlength=n * m)
    heavy = np.sort(cw)[::-1]
    typical = heavy[int(np.searchsorted(np.cumsum(heavy), 0.5 * heavy.sum()))]
    occ = ((cw > 0) & (cw >= haze * typical)).reshape(n, m)
    for _ in range(max(1, int(join / (2.0 * size) + 1e-9))):  # grow by half the joining distance on every side
        p = np.pad(occ, 1)
        occ = np.logical_or.reduce([p[i:i + n, j:j + m] for i in range(3) for j in range(3)])
    grid = _components(occ)
    lab = grid.ravel()[flat]
    share = np.bincount(lab, weights=wt) / wt.sum()         # label 0: lone points, near no object
    share[0] = 0.0
    main = int(np.argmax(share))
    rest = share.copy()
    rest[main] = 0.0
    second = int(np.argmax(rest))
    # enclosed cells: whatever the outside cannot reach without crossing the object (no diagonal steps)
    outside = _components(np.pad(grid != main, 1, constant_values=True), diagonal=False)
    keep = (outside[1:-1, 1:-1] != outside[0, 0]).ravel()[flat]
    report = {"cell_m": round(size, 4), "objects": int((share > 0).sum()),
              "dropped_share": round(float(1.0 - wt[keep].sum() / wt.sum()), 4),
              "detached_share": round(float(rest[second]), 4),
              "detached_at": None if rest[second] <= 0 else np.average(ab[lab == second], axis=0, weights=wt[lab == second])}
    return keep, report


def _basin_centre(k: np.ndarray, area: np.ndarray, basin: float) -> float:
    """Centre of the basin around the minimum of an area-versus-angle curve, in the units of `k`.

    The basin is the run of angles around the minimum whose area is within `basin` (relative) of it, and its
    centre is the centroid of the depth below that level. For a footprint with a left and a right half that
    mirror each other the curve is symmetric about the front axis, so the centre is on it even when the minimum
    is not: per-angle trimming of a filled footprint gives two minima either side of a low ridge.
    """
    i0 = int(np.argmin(area))
    level = (1.0 + basin) * float(area[i0])
    lo = hi = i0
    while lo > 0 and area[lo - 1] < level:
        lo -= 1
    while hi < len(area) - 1 and area[hi + 1] < level:
        hi += 1
    depth = level - area[lo:hi + 1]
    return float(k[lo:hi + 1] @ depth / depth.sum())


def footprint_frame(points: np.ndarray, weights: np.ndarray | None = None, front_hint=(0.0, 0.0, 1.0),
                    up=(0.0, 1.0, 0.0), *, band: float = 0.03, max_height: float | None = None,
                    table_height: float = 0.0, trim: float | Sequence[float] = DEFAULT_TRIMS,
                    cell: float | None = 0.01, join: float = 0.03, haze: float = 0.05, min_weight: float = 0.0,
                    min_contrast: float = 0.08, basin: float = 0.02, max_spread_deg: float = 20.0,
                    min_hint_margin_deg: float = 3.0, coarse_deg: float = 1.0, fine_deg: float = 0.2,
                    max_points: int = 100_000) -> FootprintFrame:
    """Front and origin of a machine from the horizontal footprint of its points.

    `points` (N,3) are in metres in a frame whose table plane is at `table_height` along `up`; `weights`
    (opacities) weigh the trimming. Points up to `band` above the table are ignored, as are points above
    `max_height`, points with a weight below `min_weight`, and everything that is not part of the heaviest
    connected object (`main_component` with `cell`, `join` and `haze`; `cell=None` keeps every point). The
    diagnostics give the share left out (`dropped_share`) and that of the largest separate object
    (`detached_share`, with `detached_at_m`: metres to the right of and in front of the new origin).

    `trim` is the share of the weight cut from each side of the rectangle, so that a part holding less than
    that (a wand, a handle, haze) does not move the frame. With several levels (the default) the yaw is the
    median of the fits and the centre the median of the rectangle centres; the rectangle sides and the area curve
    in the diagnostics are those of the middle level, and `yaw_by_trim_deg` shows how far the levels disagree.
    Each level's yaw is the centre of the basin of its area curve (angles within `basin` of the smallest area),
    see `_basin_centre`; keep the trims small, because the ridge inside the basin grows with them.

    The orientation is called ambiguous, and the hint's yaw kept, when the bounding-rectangle area changes by
    less than `min_contrast` (relative) over all angles, when the angles within `basin` of the smallest area
    span more than `max_spread_deg` (an octagon: two rectangles 45 deg apart fit equally well), or when the hint
    is within `min_hint_margin_deg` of the rectangle's diagonal.
    """
    x0, up_v, z0 = _horizontal_basis(front_hint, up)
    trims = np.sort(np.atleast_1d(np.asarray(trim, dtype=np.float64)))
    if trims.ndim != 1 or len(trims) == 0 or trims[0] < 0 or trims[-1] >= 0.25:
        raise ValueError("trim levels must be shares in [0, 0.25)")
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w is not None and len(w) != len(P):
        raise ValueError(f"{len(w)} weights for {len(P)} points")
    h = P @ up_v - table_height
    keep = np.isfinite(P).all(axis=1) & (h > band)
    if max_height is not None:
        keep &= h <= max_height
    if w is not None:
        keep &= np.isfinite(w) & (w > 0) & (w >= min_weight)
    n_above = int(keep.sum())
    if n_above < 20:
        raise ValueError(f"only {n_above} of {len(P)} points lie more than {band} m above the table: "
                         "no footprint to fit (check the crop, the table plane and the band)")
    idx = np.nonzero(keep)[0]
    if len(idx) > max_points:  # an even, deterministic subsample keeps the angle scan fast
        idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(np.int64)]
    ab = np.stack([P[idx] @ x0, P[idx] @ z0], axis=1)  # across the hint (right), along the hint
    wk = None if w is None else w[idx]
    apart = {"cell_m": None, "objects": None, "dropped_share": 0.0, "detached_share": 0.0, "detached_at": None}
    if cell is not None:
        near, apart = main_component(ab, wk, cell=cell, join=join, haze=haze)
        if int(near.sum()) < 20:
            raise ValueError(f"the heaviest connected object has only {int(near.sum())} points: no footprint to fit")
        ab, wk = ab[near], (None if wk is None else wk[near])
    n_used = len(ab)

    # Areas on a cyclic grid of 90 deg / n_fine: index k is the angle k * step from the "right" axis. The
    # rectangle axes are at that angle and 90 deg further, and the hint is at 90 deg, so the axis closest to
    # the hint is at a yaw of minus the angle from it, taken in [-45, 45).
    n_fine = max(4, int(round(90.0 / fine_deg)))
    step = 90.0 / n_fine
    every = max(1, int(round(coarse_deg / step)))
    cache: dict[int, np.ndarray] = {}

    def areas(k: int) -> np.ndarray:
        k %= n_fine
        if k not in cache:
            e = _extents(ab, wk, k * step, trims)
            cache[k] = (e[:, 1] - e[:, 0]) * (e[:, 3] - e[:, 2])
        return cache[k]

    coarse = np.arange(0, n_fine, every)
    A = np.array([areas(int(k)) for k in coarse])                  # (angles, trim levels)
    mid = len(trims) // 2
    a_min, a_max = float(A[:, mid].min()), float(A[:, mid].max())
    contrast = (a_max - a_min) / max(a_min, 1e-12)
    # how wide a range of angles is as good as the best one (the scan has a period of 90 deg)
    good = np.sort(coarse[A[:, mid] <= (1.0 + basin) * a_min]) * step
    spread = 90.0 - float(np.diff(np.r_[good, good[0] + 90.0]).max())
    reach = int(math.ceil(max_spread_deg / (every * step)))        # a basin wider than this is ambiguous anyway
    yaws = []
    for j in range(len(trims)):
        m = int(np.argmin(A[:, j]))
        if contrast < min_contrast:                                # nearly round: no basin worth refining
            yaws.append(float(_wrap45(-coarse[m] * step)))
            continue
        level, left, right = (1.0 + basin) * A[m, j], 1, 1
        while left < reach and A[(m - left) % len(coarse), j] <= level:
            left += 1
        while right < reach and A[(m + right) % len(coarse), j] <= level:
            right += 1
        ks = np.arange(int(coarse[m]) - left * every, int(coarse[m]) + right * every + 1)
        yaws.append(float(_wrap45(-_basin_centre(ks, np.array([areas(int(k))[j] for k in ks]), basin) * step)))
    yaw_fit = float(_wrap45(yaws[mid] + np.median(_wrap45(np.asarray(yaws) - yaws[mid]))))
    margin = 45.0 - abs(yaw_fit)
    reason = None
    if contrast < min_contrast:
        reason = f"the footprint is nearly round (area contrast {contrast:.3f} < {min_contrast})"
    elif spread > max_spread_deg:
        reason = f"no single best angle (angles within {basin:.0%} of the smallest area span {spread:.0f} deg)"
    elif margin < min_hint_margin_deg:
        reason = f"the hint is within {min_hint_margin_deg} deg of the rectangle's diagonal"
    yaw_deg = 0.0 if reason else yaw_fit

    # rectangle in the chosen frame: front f at yaw from the hint, right r = up x f
    e = _extents(ab, wk, -yaw_deg, trims)
    c_r, c_f = float(np.median(0.5 * (e[:, 0] + e[:, 1]))), float(np.median(0.5 * (e[:, 2] + e[:, 3])))
    width, depth = float(e[mid, 1] - e[mid, 0]), float(e[mid, 3] - e[mid, 2])
    yaw = math.radians(yaw_deg)
    f = math.sin(yaw) * x0 + math.cos(yaw) * z0
    r_ax = np.cross(up_v, f)
    origin = c_r * r_ax + c_f * f + table_height * up_v
    R = np.stack([r_ax, up_v, f])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ origin
    at = apart["detached_at"]
    if at is not None:  # from (across the hint, along the hint) to (right, front) of the new frame
        at = [round(float(v), 3) for v in ((at[0] * x0 + at[1] * z0 - origin) @ r_ax, (at[0] * x0 + at[1] * z0 - origin) @ f)]
    diag = {
        "points": int(len(P)), "points_above_band": n_above, "points_used": int(n_used),
        "band_m": band, "trims": [float(t) for t in trims],
        "cell_m": apart["cell_m"], "objects": apart["objects"], "dropped_share": apart["dropped_share"],
        "detached_share": apart["detached_share"], "detached_at_m": at,
        "width_m": round(width, 4), "depth_m": round(depth, 4),
        "aspect": round(max(width, depth) / max(min(width, depth), 1e-9), 3),
        "area_m2": round(width * depth, 5), "area_contrast": round(contrast, 4),
        "near_min_spread_deg": round(spread, 2),
        "yaw_deg": round(yaw_deg, 3), "yaw_fit_deg": round(yaw_fit, 3), "hint_margin_deg": round(margin, 3),
        "yaw_by_trim_deg": [round(y, 2) for y in yaws],
        "yaw_trim_spread_deg": round(float(np.ptp(_wrap45(np.asarray(yaws) - yaws[mid]))), 2),
        "ambiguous": reason is not None, "hint_yaw_kept": reason is not None, "reason": reason,
        "shift_m": [round(float(v), 4) for v in (origin @ x0, origin @ up_v, origin @ z0)],
    }
    return FootprintFrame(yaw=yaw, origin=origin, T=T, diagnostics=diag)


def normalised_frame(points: np.ndarray, weights: np.ndarray | None = None, *, crop_lo, crop_hi,
                     front_hint=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), iterations: int = 6,
                     tol_changed: float = 0.002, tol_deg: float = 0.5, tol_m: float = 0.002, **kw) -> FootprintFrame:
    """`footprint_frame` on the points inside the crop box, repeated because the box moves with the frame.

    The first crop is centred where the cameras looked, not on the machine, so it can cut a side off or let
    clutter in; after each fit the uncropped points are cropped again in the new frame. `crop_lo` and `crop_hi`
    are in the frame's own axes (x right, y up, z front) and the table is at height 0, as in prep_instance.py.

    The fits have settled when the new crop holds the same points as the one before (up to a share
    `tol_changed`), or when a fit would move the frame by less than `tol_deg` and `tol_m`. That last fit is not
    applied: it is a second fit of the same footprint and would only add the scan's own noise (a few tenths of
    a degree), which can otherwise go back and forth for ever.

    Returns the composed transform from the input frame. The diagnostics are those of the last fit that was
    applied (so `dropped_share`, `detached_share` and `detached_at_m` describe the final crop), with the total
    yaw and shift; `fits` lists every fit, `ambiguous` is true when that fit or the final check was, and
    `hint_yaw_kept` only when no fit found an orientation. Other keywords go to `footprint_frame`.
    """
    if "table_height" in kw:
        raise ValueError("normalised_frame expects the table at height 0")
    lo, hi = np.asarray(crop_lo, dtype=np.float64), np.asarray(crop_hi, dtype=np.float64)
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    x0, up_v, z0 = _horizontal_basis(front_hint, up)
    T = np.eye(4)
    T[:3, :3] = np.stack([x0, up_v, z0])  # the identity for the default hint and up
    fits, converged, applied, before = [], False, None, None
    for _ in range(max(1, iterations)):
        Q = P @ T[:3, :3].T + T[:3, 3]
        inside = np.all((Q >= lo) & (Q <= hi), axis=1)
        changed = None if before is None else float((inside != before).sum() / max(int(inside.sum()), 1))
        fr = footprint_frame(Q[inside], None if w is None else w[inside], **kw)
        d, move = fr.diagnostics, float(np.linalg.norm(fr.origin))
        fits.append({"yaw_deg": d["yaw_deg"], "shift_m": round(move, 5), "points_in_crop": int(inside.sum()),
                     "crop_changed": None if changed is None else round(changed, 5),
                     "detached_share": d["detached_share"],
                     "yaw_fit_deg": d["yaw_fit_deg"], "hint_margin_deg": d["hint_margin_deg"],
                     "yaw_by_trim_deg": d["yaw_by_trim_deg"], "ambiguous": d["ambiguous"], "applied": True})
        if applied is not None and (changed <= tol_changed or (abs(d["yaw_deg"]) <= tol_deg and move <= tol_m)):
            fits[-1]["applied"] = False
            converged = True
            break
        T, applied, before = fr.T @ T, fr, inside
    R = T[:3, :3]
    origin = -R.T @ T[:3, 3]
    yaw = math.atan2(float(R[2] @ x0), float(R[2] @ z0))
    diag = {**applied.diagnostics, "yaw_deg": round(math.degrees(yaw), 3),
            "ambiguous": applied.diagnostics["ambiguous"] or fits[-1]["ambiguous"],
            "hint_yaw_kept": all(f["ambiguous"] for f in fits if f["applied"]),
            "shift_m": [round(float(v), 4) for v in (origin @ x0, origin @ up_v, origin @ z0)],
            "fits": fits, "converged": converged}
    for key in ("yaw_fit_deg", "hint_margin_deg", "yaw_by_trim_deg"):  # relative to that fit's own frame: see fits
        del diag[key]
    return FootprintFrame(yaw=yaw, origin=origin, T=T, diagnostics=diag)


# ----------------------------------------------------------------------------- applying a frame
def _rigid(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0 or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("expected a rigid 4x4 transform (rotation and shift, no scale)")
    return T


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Points (N,3) in the frame the 4x4 `T` maps to."""
    T = np.asarray(T, dtype=np.float64)
    return np.asarray(points, dtype=np.float64).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]


def transform_w2c(w2c: np.ndarray, T: np.ndarray) -> np.ndarray:
    """World-to-camera matrix after the world moved by the rigid `T` (x' = T x): the camera sees the same thing."""
    T = _rigid(T)
    inv = np.eye(4)
    inv[:3, :3] = T[:3, :3].T
    inv[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return np.asarray(w2c, dtype=np.float64).reshape(4, 4) @ inv


def transform_cameras(cams: Iterable, T: np.ndarray) -> list:
    """`cwar.io.cameras.Camera` objects (any dataclass with a `w2c` field) in the frame `T` maps to."""
    return [dataclasses.replace(c, w2c=transform_w2c(c.w2c, T)) for c in cams]


def compose_instance_transform(T_frame: np.ndarray, T_colmap_to_instance: np.ndarray) -> np.ndarray:
    """COLMAP -> normalised instance, in prep.json's convention x_instance = s * R x_colmap + T[:3,3].

    The metric transform keeps its scale `s` outside the matrix, and a rigid frame change commutes with it:
    T_frame (s R x + t) = s (R_f R) x + (R_f t + t_f), which is the plain matrix product.
    """
    return _rigid(T_frame) @ np.asarray(T_colmap_to_instance, dtype=np.float64).reshape(4, 4)


def yaw_transform(deg: float) -> np.ndarray:
    """The rigid 4x4 turn by `deg` degrees about +Y (x' = T x): x' = x cos + z sin, z' = -x sin + z cos.

    Right-handed: a positive angle turns the object counter-clockwise seen from above (from +Y), and moves the point
    on +Z toward +X. The origin stays where it is.
    """
    a = math.radians(float(deg))
    T = np.eye(4)
    T[0, 0], T[0, 2], T[2, 0], T[2, 2] = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    return T


def top_rectangle(points: np.ndarray, weights: np.ndarray | None = None, *, share: float = 0.25,
                  min_weight: float = 0.3, step_deg: float = 0.25, min_points: int = 200) -> dict | None:
    """How far the top of an object is turned in its frame (+Y up, the table at y = 0), measured apart from
    footprint_frame: a check of the frame, not a fit of it.

    Takes the points of weight >= `min_weight` in the top `share` of the object's height (from (1 - share) times
    the 98th percentile of their heights upward) and the angle `a` in [-45, 45) degrees, in steps of `step_deg`,
    that gives the smallest rectangle between the 3rd and 97th percentiles of u = x cos a + z sin a and
    v = -x sin a + z cos a. `yaw_transform(a)` turns the object so that this rectangle is square with the axes
    (prep_instance.py --yaw a). Returns the band (lo_m, hi_m), the number of points, `yaw_deg` and the rectangle's
    size along u and v (`size_m`); None with fewer than `min_points` points. A top that is round, or nearly square
    in plan, has no meaningful angle.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if weights is not None:
        P = P[np.asarray(weights, dtype=np.float64).reshape(-1) >= min_weight]
    P = P[P[:, 1] > 0]
    if len(P) < min_points:
        return None
    hi = float(np.quantile(P[:, 1], 0.98))
    lo = (1.0 - share) * hi
    Q = P[P[:, 1] >= lo][:, [0, 2]]
    if len(Q) < min_points:
        return None
    best = None
    for a in np.arange(-45.0, 45.0, step_deg):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = Q[:, 0] * c + Q[:, 1] * s, -Q[:, 0] * s + Q[:, 1] * c
        (lu, hu), (lv, hv) = np.percentile(u, [3, 97]), np.percentile(v, [3, 97])
        if best is None or (hu - lu) * (hv - lv) < best[0]:
            best = ((hu - lu) * (hv - lv), float(a), [float(hu - lu), float(hv - lv)])
    return {"lo_m": round(lo, 4), "hi_m": round(hi, 4), "n": int(len(Q)), "yaw_deg": best[1],
            "size_m": [round(x, 4) for x in best[2]]}


# ----------------------------------------------------------------------------- held-out views
def _stem(name: str) -> str:
    return Path(str(name).replace("\\", "/")).stem


def _name_list(names: Iterable[str] | str | None) -> list[str]:
    if names is None:
        return []
    if isinstance(names, str):
        names = names.split(",")
    return [_stem(n.strip()) for n in names if n and n.strip()]


def choose_splits(names: Sequence[str], times: Sequence[float], walk_from: float, holdout_every: int | None = None,
                  heldout_names: Iterable[str] | str | None = None,
                  keep_names: Iterable[str] | str | None = None) -> tuple[dict[str, str], dict]:
    """Which registered frames train the splat and which are held out: ({name: "train" | "heldout"}, report).

    `times` are seconds or frame indices, in the unit of `walk_from`. Walk views (time >= walk_from) train the
    splat, except every `holdout_every`-th in time order, starting in the middle of the first group so that the
    held-out views are spread evenly and the walk's first and last views stay. `heldout_names` are held out
    wherever they are in the take: tripod frames at rest from before the walk, or frames with step parts hidden.
    `keep_names` are walk frames that must stay training views (the frames the labels were clicked on).
    Frames before the walk that are not listed are in neither split. Names are compared by stem, so "04591",
    "04591.png" and "frames/04591.jpg" are one frame. The result depends only on the arguments.
    """
    stems = [_stem(n) for n in names]
    if len(stems) != len(times):
        raise ValueError(f"{len(stems)} names for {len(times)} times")
    if len(set(stems)) != len(stems):
        dup = sorted({s for s in stems if stems.count(s) > 1})
        raise ValueError(f"frame names are not unique: {', '.join(dup[:5])}")
    if holdout_every is not None and holdout_every < 2:
        raise ValueError("holdout_every must be at least 2 (1 would hold out every walk view)")
    listed, kept = _name_list(heldout_names), _name_list(keep_names)
    for what, given in (("held-out", listed), ("training", kept)):
        unknown = sorted(set(given) - set(stems))
        if unknown:
            raise ValueError(f"{what} frame(s) {', '.join(unknown)} are not registered frames of this capture: "
                             "give frame stems as in work/frames (COLMAP may also have failed to place them)")
    both = sorted(set(listed) & set(kept))
    if both:
        raise ValueError(f"frame(s) {', '.join(both)} are listed both as held out and as training")
    t = {s: float(x) for s, x in zip(stems, times)}
    not_walk = sorted(s for s in kept if t[s] < walk_from)
    if not_walk:
        raise ValueError(f"training frame(s) {', '.join(not_walk)} are before the walk: only walk views can train")
    walk = sorted((s for s in stems if t[s] >= walk_from), key=lambda s: (t[s], s))
    every = set(walk[holdout_every // 2::holdout_every]) if holdout_every else set()
    spared = sorted(every & set(kept))
    held = (every - set(kept)) | set(listed)
    splits = {s: (HELDOUT if s in held else TRAIN) for s in stems if s in held or t[s] >= walk_from}
    n_train = sum(v == TRAIN for v in splits.values())
    if n_train == 0:
        raise ValueError("no training views left: no walk frames at or after walk_from, or all of them held out")
    report = {
        "walk_from": walk_from, "holdout_every": holdout_every, "walk_views": len(walk), "train": n_train,
        "heldout": len(held),
        "heldout_walk": [s for s in walk if s in every and s not in kept and s not in listed],
        "heldout_listed": sorted(set(listed), key=lambda s: (t[s], s)),
        "heldout_listed_before_walk": sum(t[s] < walk_from for s in set(listed)),
        "kept_in_train": spared,
    }
    return splits, report


def splits_from_flags(stems: Sequence[str], fps: float, walk_from: float, holdout_every: int = 0,
                      heldout_frames: Iterable[str] | str | None = "",
                      train_frames: Iterable[str] | str | None = "") -> tuple[dict[str, str], dict | None]:
    """The views train_splat.py uses, from its flags: ({frame stem: "train" | "heldout"}, report or None).

    `stems` are the registered frames, named by their frame number in the take, so a frame's time is its number
    over `fps`; `walk_from` is in seconds. With no flag the result is the walk, all of it training, and the
    report is None: views.json then carries no "split" at all and stays what it always was. With --holdout-every
    or --heldout-frames the report of `choose_splits` comes back and every view is to be tagged.

    Asking for held-out views and getting none is an error here, before a splat is trained for half an hour:
    --train-frames without --holdout-every (it only spares frames from that rule), or an N larger than the walk.
    """
    listed, kept = _name_list(heldout_frames), _name_list(train_frames)
    if holdout_every < 0:
        raise ValueError("--holdout-every must be 0 (hold out no walk view) or at least 2")
    if kept and not holdout_every:
        raise ValueError("--train-frames only spares frames from --holdout-every: give that flag too, or drop this one")
    try:
        times = [int(st) / fps for st in stems]
    except ValueError:
        raise ValueError("frame names must be frame numbers (work/frames/<number>.jpg) to tell the walk by time") from None
    splits, report = choose_splits(stems, times, walk_from, holdout_every=holdout_every or None,
                                   heldout_names=listed, keep_names=kept)
    if not (holdout_every or listed):
        return splits, None
    if report["heldout"] == 0:
        raise ValueError(f"--holdout-every {holdout_every} holds out nothing: the walk has {report['walk_views']} views"
                         + (f", and {len(report['kept_in_train'])} of every {holdout_every}th are in --train-frames"
                            if report["kept_in_train"] else ""))
    return splits, report


def views_by_split(views: Sequence[dict]) -> dict[str, list[int]] | None:
    """Indices of the training and the held-out views of a views.json, or None when no view is held out.

    None covers older runs, whose views carry no "split", and a views.json in which every view is "train":
    both are to be handled as before the splits existed, so that nobody takes an empty heldout/ for a test set.
    """
    out: dict[str, list[int]] = {TRAIN: [], HELDOUT: []}
    for i, v in enumerate(views):
        split = v.get("split", TRAIN)
        if split not in out:
            raise ValueError(f"view {v.get('name', i)!r} has an unknown split {split!r}")
        out[split].append(i)
    return out if out[HELDOUT] else None


def prep_changes(old: dict | None, old_train: Sequence[str] | None, new: dict, new_train: Sequence[str]) -> list[str]:
    """What a new prep_instance.py run changes for the results built on an older run in the same folder.

    `old` and `new` are prep.json contents, `old_train` and `new_train` the names in train/cameras.json. The
    lifted parts index the splat's Gaussians and were built from the training views, and everything after them
    (names, exported assets, authored steps, transfers) is in the instance frame; so a changed frame, a changed
    set of Gaussians or changed training views make all of it stale. Returns the reasons, empty when the run
    reproduced the old one. Without an old prep.json nothing can be compared, which is itself a reason.
    """
    if old is None or old_train is None:
        return ["there is no earlier prep.json and train/cameras.json to compare with"]
    why = []
    T_old, T_new = np.asarray(old.get("T_colmap_to_instance", np.nan), dtype=np.float64), np.asarray(new["T_colmap_to_instance"])
    scale_old = float(old.get("metres_per_unit", np.nan))
    if T_old.shape != T_new.shape or not np.allclose(T_old, T_new, atol=1e-7) or not math.isclose(
            scale_old, float(new["metres_per_unit"]), rel_tol=1e-9):
        why.append("the instance frame changed (T_colmap_to_instance or the scale)")
    if old.get("gaussians") != new["gaussians"]:
        why.append(f"the splat has {new['gaussians']} Gaussians, not {old.get('gaussians')} (another crop or another splat)")
    if list(old_train) != list(new_train):
        gone = len(set(old_train) - set(new_train))
        why.append(f"the training views changed ({len(old_train)} before, {len(new_train)} now, {gone} no longer in train/)")
    return why
