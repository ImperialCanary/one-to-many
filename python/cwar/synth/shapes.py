"""Surface samplers for procedural objects.

Every sampler returns a :class:`Surface`: points with an oriented local frame and a per-sample
Gaussian extent, so that a part can be turned into flat, surface-aligned splats the way a 3DGS
reconstruction of a real object looks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..gs.model import GaussianCloud
from ..util import normalize


@dataclass
class Surface:
    p: np.ndarray  # (M,3) positions
    n: np.ndarray  # (M,3) unit normals
    t: np.ndarray  # (M,3) unit tangents, orthogonal to n
    s: np.ndarray  # (M,3) Gaussian sigma along (t, n x t, n)

    @staticmethod
    def empty() -> "Surface":
        z = np.zeros((0, 3))
        return Surface(z, z.copy(), z.copy(), z.copy())

    def __len__(self) -> int:
        return len(self.p)

    def __add__(self, o: "Surface") -> "Surface":
        return Surface(np.concatenate([self.p, o.p]), np.concatenate([self.n, o.n]),
                       np.concatenate([self.t, o.t]), np.concatenate([self.s, o.s]))

    def transformed(self, R: np.ndarray, t: np.ndarray) -> "Surface":
        R = np.asarray(R, float)
        return Surface(self.p @ R.T + np.asarray(t, float), self.n @ R.T, self.t @ R.T, self.s.copy())


def concat(surfs: list[Surface]) -> Surface:
    out = Surface.empty()
    for s in surfs:
        out = out + s
    return out


def _perp(v: np.ndarray) -> np.ndarray:
    """A unit vector orthogonal to each row of v."""
    v = np.atleast_2d(v)
    a = np.where(np.abs(v[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    return normalize(np.cross(v, a))


def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = normalize(np.asarray(axis, float))
    e1 = _perp(a)[0]
    e2 = np.cross(a, e1)
    return a, e1, e2


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rect(center, u, v, spacing: float, rng: np.random.Generator, normal=None, jitter: float = 0.3) -> Surface:
    """Rectangle center +- u +- v (u, v are half-extent vectors)."""
    center, u, v = (np.asarray(x, float) for x in (center, u, v))
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    nu, nv = max(1, math.ceil(2 * lu / spacing)), max(1, math.ceil(2 * lv / spacing))
    iu, iv = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    fu = (iu.ravel() + 0.5 + rng.uniform(-jitter, jitter, iu.size)) / nu * 2 - 1
    fv = (iv.ravel() + 0.5 + rng.uniform(-jitter, jitter, iv.size)) / nv * 2 - 1
    p = center + fu[:, None] * u + fv[:, None] * v
    n = normalize(np.cross(u, v)) if normal is None else normalize(np.asarray(normal, float))
    m = len(p)
    t = np.tile(normalize(u), (m, 1))
    s = np.tile([0.6 * 2 * lu / nu, 0.6 * 2 * lv / nv, 0.1 * spacing], (m, 1))
    return Surface(p, np.tile(n, (m, 1)), t, s)


def box(center, half, spacing: float, rng, R=None, faces: str = "xXyYzZ") -> Surface:
    """Axis-aligned (then rotated by R) box surface. faces: subset of 'xXyYzZ' (lower = negative side)."""
    c = np.zeros(3)
    hx, hy, hz = (float(h) for h in half)
    ex, ey, ez = np.eye(3)
    spec = {
        "X": (c + hx * ex, hy * ey, hz * ez, ex), "x": (c - hx * ex, hz * ez, hy * ey, -ex),
        "Y": (c + hy * ey, hz * ez, hx * ex, ey), "y": (c - hy * ey, hx * ex, hz * ez, -ey),
        "Z": (c + hz * ez, hx * ex, hy * ey, ez), "z": (c - hz * ez, hy * ey, hx * ex, -ez),
    }
    surf = concat([rect(*spec[f][:3], spacing, rng, normal=spec[f][3]) for f in faces])
    Rm = np.eye(3) if R is None else np.asarray(R, float)
    return surf.transformed(Rm, center)


def cylinder(p0, p1, radius: float, spacing: float, rng, caps: bool = True, jitter: float = 0.3) -> Surface:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    a, e1, e2 = _basis(axis)
    n_along = max(1, math.ceil(length / spacing))
    circ = 2 * math.pi * radius
    if circ < 2.5 * spacing:  # thin rod: a line of elongated splats
        k = (np.arange(n_along) + 0.5 + rng.uniform(-jitter, jitter, n_along)) / n_along
        p = p0 + k[:, None] * axis
        m = len(p)
        return Surface(p, np.tile(e1, (m, 1)), np.tile(a, (m, 1)),
                       np.tile([0.6 * length / n_along, radius, radius], (m, 1)))
    n_around = math.ceil(circ / spacing)
    ia, ir = np.meshgrid(np.arange(n_along), np.arange(n_around), indexing="ij")
    k = (ia.ravel() + 0.5 + rng.uniform(-jitter, jitter, ia.size)) / n_along
    th = (ir.ravel() + rng.uniform(-jitter, jitter, ir.size)) / n_around * 2 * math.pi
    radial = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    p = p0 + k[:, None] * axis + radius * radial
    m = len(p)
    surf = Surface(p, radial, np.tile(a, (m, 1)), np.tile([0.6 * length / n_along, 0.6 * circ / n_around, 0.1 * spacing], (m, 1)))
    if caps:
        surf = surf + disc(p1, a, radius, 0.0, spacing, rng) + disc(p0, -a, radius, 0.0, spacing, rng)
    return surf


def disc(center, normal, r_outer: float, r_inner: float, spacing: float, rng, jitter: float = 0.3) -> Surface:
    center = np.asarray(center, float)
    a, e1, e2 = _basis(normal)
    nr = max(1, math.ceil((r_outer - r_inner) / spacing))
    pts, nts, tts, sts = [], [], [], []
    for i in range(nr):
        rho = r_inner + (i + 0.5) / nr * (r_outer - r_inner)
        n_ar = max(3, math.ceil(2 * math.pi * rho / spacing))
        th = (np.arange(n_ar) + rng.uniform(-jitter, jitter, n_ar)) / n_ar * 2 * math.pi
        radial = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        tang = -np.sin(th)[:, None] * e1 + np.cos(th)[:, None] * e2
        pts.append(center + rho * radial)
        tts.append(tang)
        nts.append(np.tile(a, (n_ar, 1)))
        sts.append(np.tile([0.6 * 2 * math.pi * rho / n_ar, 0.6 * (r_outer - r_inner) / nr, 0.1 * spacing], (n_ar, 1)))
    return Surface(np.concatenate(pts), np.concatenate(nts), np.concatenate(tts), np.concatenate(sts))


def plate(center, normal, r_outer: float, r_inner: float, thickness: float, spacing: float, rng) -> Surface:
    """Two back-to-back discs, i.e. a flat ring visible from both sides."""
    a = normalize(np.asarray(normal, float))
    c = np.asarray(center, float)
    return disc(c + 0.5 * thickness * a, a, r_outer, r_inner, spacing, rng) + \
        disc(c - 0.5 * thickness * a, -a, r_outer, r_inner, spacing, rng)


def torus(center, axis, R: float, r: float, spacing: float, rng, arc: tuple[float, float] = (0.0, 2 * math.pi),
          jitter: float = 0.3) -> Surface:
    center = np.asarray(center, float)
    a, e1, e2 = _basis(axis)
    span = arc[1] - arc[0]
    n_major = max(3, math.ceil(R * span / spacing))
    circ = 2 * math.pi * r
    if circ < 2.5 * spacing:  # thin ring
        ph = arc[0] + (np.arange(n_major) + 0.5 + rng.uniform(-jitter, jitter, n_major)) / n_major * span
        radial = np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2
        tang = -np.sin(ph)[:, None] * e1 + np.cos(ph)[:, None] * e2
        m = len(ph)
        return Surface(center + R * radial, radial, tang, np.tile([0.6 * R * span / n_major, r, r], (m, 1)))
    n_minor = math.ceil(circ / spacing)
    im, jn = np.meshgrid(np.arange(n_major), np.arange(n_minor), indexing="ij")
    ph = arc[0] + (im.ravel() + 0.5 + rng.uniform(-jitter, jitter, im.size)) / n_major * span
    th = (jn.ravel() + rng.uniform(-jitter, jitter, jn.size)) / n_minor * 2 * math.pi
    radial = np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2
    tang = -np.sin(ph)[:, None] * e1 + np.cos(ph)[:, None] * e2
    nrm = np.cos(th)[:, None] * radial + np.sin(th)[:, None] * a
    p = center + (R + r * np.cos(th))[:, None] * radial + (r * np.sin(th))[:, None] * a
    m = len(p)
    return Surface(p, nrm, tang, np.tile([0.6 * R * span / n_major, 0.6 * circ / n_minor, 0.1 * spacing], (m, 1)))


def ellipsoid(center, radii, spacing: float, rng, R=None) -> Surface:
    a, b, c = (float(x) for x in radii)
    pp = 1.6075
    area = 4 * math.pi * (((a * b) ** pp + (a * c) ** pp + (b * c) ** pp) / 3) ** (1 / pp)
    n = max(8, math.ceil(area / spacing ** 2))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i + rng.uniform(0, 0.3, n)
    u = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)
    p = u * np.array([a, b, c])
    nrm = normalize(p / np.array([a * a, b * b, c * c]))
    t = _perp(nrm)
    s = np.tile([0.6 * math.sqrt(area / n), 0.6 * math.sqrt(area / n), 0.1 * spacing], (n, 1))
    Rm = np.eye(3) if R is None else np.asarray(R, float)
    return Surface(p, nrm, t, s).transformed(Rm, np.asarray(center, float))


def tube(points, radius: float, spacing: float, rng) -> Surface:
    pts = [np.asarray(p, float) for p in points]
    surfs = [cylinder(pts[i], pts[i + 1], radius, spacing, rng, caps=False) for i in range(len(pts) - 1)]
    return concat(surfs)


def surface_to_gaussians(surf: Surface, color, rng, opacity: float = 0.95, shading: bool = True,
                         ambient: float = 0.45, color_jitter: float = 0.025, view_dep: float = 0.0,
                         light=(0.35, 0.85, 0.4)) -> GaussianCloud:
    """Flat, surface-aligned splats with baked Lambertian shading (and optional view-dependent SH)."""
    m = len(surf)
    t1 = normalize(surf.t)
    nrm = normalize(surf.n)
    t2 = normalize(np.cross(nrm, t1))
    t1 = np.cross(t2, nrm)
    R = np.stack([t1, t2, nrm], axis=2)
    col = np.broadcast_to(np.asarray(color, float), (m, 3))
    if shading:
        L = normalize(np.asarray(light, float))
        lam = ambient + (1 - ambient) * np.abs(nrm @ L) ** 0.8
        col = col * lam[:, None]
    col = np.clip(col + rng.normal(0, color_jitter, (m, 3)), 0, 1)
    g = GaussianCloud.from_points(surf.p, col, np.maximum(surf.s, 1e-5), rotations=R, opacities=opacity,
                                  sh_degree=1 if view_dep > 0 else 0)
    if view_dep > 0:
        # A coherent per-part view-dependent tint: the colour swings with the viewing direction.
        d = normalize(rng.normal(size=(3, 3)))
        g.sh[:, 1:4, :] = view_dep * d[None, :, :]
    return g
