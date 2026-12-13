"""Gaussian-splat container in the standard 3DGS parameterisation.

Storage follows the INRIA 3DGS PLY layout so that real captures (trained with any
3DGS trainer) and our procedural objects go through the same code:

* ``means``          (N,3) world positions
* ``log_scales``     (N,3) log standard deviations along the local axes
* ``quats``          (N,4) rotations as (w, x, y, z), not necessarily normalised
* ``opacity_logits`` (N,)  pre-sigmoid opacity
* ``sh``             (N,K,3) spherical-harmonic colour coefficients, K=(deg+1)^2, sh[:,0] is DC
* ``extra``          per-Gaussian attributes such as ``gt_part`` or ``part_id``
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SH_C0 = 0.28209479177387814


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(...,4) wxyz quaternions -> (...,3,3) rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """(...,3,3) rotation matrices -> (...,4) unit wxyz quaternions (Shepperd's method)."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q = np.zeros((R.shape[0], 4))

    c0 = tr > 0
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2
    q[c0, 0] = 0.25 * s
    q[c0, 1] = (m21[c0] - m12[c0]) / s
    q[c0, 2] = (m02[c0] - m20[c0]) / s
    q[c0, 3] = (m10[c0] - m01[c0]) / s

    c1 = ~c0 & (m00 > m11) & (m00 > m22)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1, 0] = (m21[c1] - m12[c1]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (m01[c1] + m10[c1]) / s
    q[c1, 3] = (m02[c1] + m20[c1]) / s

    c2 = ~c0 & ~c1 & (m11 > m22)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2, 0] = (m02[c2] - m20[c2]) / s
    q[c2, 1] = (m01[c2] + m10[c2]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (m12[c2] + m21[c2]) / s

    c3 = ~c0 & ~c1 & ~c2
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3, 0] = (m10[c3] - m01[c3]) / s
    q[c3, 1] = (m02[c3] + m20[c3]) / s
    q[c3, 2] = (m12[c3] + m21[c3]) / s
    q[c3, 3] = 0.25 * s

    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1  # canonical hemisphere
    return q.reshape(shape + (4,))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class GaussianCloud:
    means: np.ndarray
    log_scales: np.ndarray
    quats: np.ndarray
    opacity_logits: np.ndarray
    sh: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.means = np.ascontiguousarray(self.means, dtype=np.float32).reshape(-1, 3)
        n = self.means.shape[0]
        self.log_scales = np.ascontiguousarray(self.log_scales, dtype=np.float32).reshape(n, 3)
        self.quats = np.ascontiguousarray(self.quats, dtype=np.float32).reshape(n, 4)
        self.opacity_logits = np.ascontiguousarray(self.opacity_logits, dtype=np.float32).reshape(n)
        sh = np.asarray(self.sh, dtype=np.float32)
        if sh.ndim == 2:
            sh = sh[:, None, :]
        if sh.shape[0] != n or sh.shape[2] != 3:
            raise ValueError(f"sh must be (N,K,3); got {sh.shape} for N={n}")
        k = sh.shape[1]
        if int(round(np.sqrt(k))) ** 2 != k:
            raise ValueError(f"number of SH coefficients {k} is not a perfect square")
        self.sh = np.ascontiguousarray(sh)
        for key, val in list(self.extra.items()):
            val = np.asarray(val)
            if val.shape[0] != n:
                raise ValueError(f"extra[{key!r}] has {val.shape[0]} rows, expected {n}")
            self.extra[key] = val

    # ------------------------------------------------------------------ properties
    @property
    def n(self) -> int:
        return int(self.means.shape[0])

    def __len__(self) -> int:
        return self.n

    @property
    def sh_degree(self) -> int:
        return int(round(np.sqrt(self.sh.shape[1]))) - 1

    def scales(self) -> np.ndarray:
        return np.exp(self.log_scales)

    def opacities(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.opacity_logits))

    def rotations(self) -> np.ndarray:
        return quat_to_rotmat(self.quats).astype(np.float32)

    def covariances(self) -> np.ndarray:
        R = quat_to_rotmat(self.quats)
        S2 = np.exp(2.0 * self.log_scales.astype(np.float64))
        cov = np.einsum("nij,nj,nkj->nik", R, S2, R)
        return cov.astype(np.float32)

    def colors_dc(self) -> np.ndarray:
        """View-independent RGB in [0,1] from the DC SH term."""
        return np.clip(self.sh[:, 0, :] * SH_C0 + 0.5, 0.0, 1.0)

    def view_dependence(self) -> np.ndarray:
        """Per-Gaussian energy of the non-DC SH terms relative to the DC term.

        Large values mean the colour of the Gaussian changes strongly with the viewing
        direction, which is exactly the property a ComplicitSplat-style camouflage exploits.
        """
        if self.sh.shape[1] == 1:
            return np.zeros(self.n, np.float32)
        rest = np.linalg.norm(self.sh[:, 1:, :].reshape(self.n, -1), axis=1)
        dc = np.linalg.norm(self.sh[:, 0, :], axis=1) + 0.5 / SH_C0
        return (rest / dc).astype(np.float32)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_points(
        means: np.ndarray,
        colors: np.ndarray,
        scales: np.ndarray,
        rotations: np.ndarray | None = None,
        quats: np.ndarray | None = None,
        opacities: np.ndarray | float = 0.9,
        sh_degree: int = 0,
        extra: dict[str, np.ndarray] | None = None,
    ) -> "GaussianCloud":
        means = np.asarray(means, dtype=np.float32).reshape(-1, 3)
        n = means.shape[0]
        colors = np.broadcast_to(np.asarray(colors, dtype=np.float32), (n, 3))
        scales = np.broadcast_to(np.asarray(scales, dtype=np.float32), (n, 3))
        if quats is None:
            if rotations is None:
                quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
            else:
                quats = rotmat_to_quat(rotations)
        op = np.broadcast_to(np.asarray(opacities, dtype=np.float32), (n,))
        k = (sh_degree + 1) ** 2
        sh = np.zeros((n, k, 3), np.float32)
        sh[:, 0, :] = (colors - 0.5) / SH_C0
        return GaussianCloud(
            means=means,
            log_scales=np.log(np.maximum(scales, 1e-8)),
            quats=quats,
            opacity_logits=_logit(op),
            sh=sh,
            extra=dict(extra or {}),
        )

    def subset(self, idx: np.ndarray) -> "GaussianCloud":
        idx = np.asarray(idx)
        return GaussianCloud(
            means=self.means[idx],
            log_scales=self.log_scales[idx],
            quats=self.quats[idx],
            opacity_logits=self.opacity_logits[idx],
            sh=self.sh[idx],
            extra={k: v[idx] for k, v in self.extra.items()},
        )

    @staticmethod
    def concat(clouds: list["GaussianCloud"]) -> "GaussianCloud":
        if not clouds:
            raise ValueError("nothing to concatenate")
        kmax = max(c.sh.shape[1] for c in clouds)
        shs = []
        for c in clouds:
            pad = np.zeros((c.n, kmax, 3), np.float32)
            pad[:, : c.sh.shape[1]] = c.sh
            shs.append(pad)
        keys = set(clouds[0].extra)
        for c in clouds[1:]:
            keys &= set(c.extra)
        return GaussianCloud(
            means=np.concatenate([c.means for c in clouds]),
            log_scales=np.concatenate([c.log_scales for c in clouds]),
            quats=np.concatenate([c.quats for c in clouds]),
            opacity_logits=np.concatenate([c.opacity_logits for c in clouds]),
            sh=np.concatenate(shs),
            extra={k: np.concatenate([c.extra[k] for c in clouds]) for k in sorted(keys)},
        )

    def transformed(self, T: np.ndarray, scale: float = 1.0) -> "GaussianCloud":
        """Apply x' = scale * R x + t (T is a 4x4 rigid transform). View-dependent SH is not rotated."""
        T = np.asarray(T, dtype=np.float64)
        R, t = T[:3, :3], T[:3, 3]
        means = (self.means.astype(np.float64) @ R.T) * scale + t
        Rg = quat_to_rotmat(self.quats)
        quats = rotmat_to_quat(np.einsum("ij,njk->nik", R, Rg))
        return GaussianCloud(
            means=means,
            log_scales=self.log_scales + np.float32(np.log(scale)),
            quats=quats,
            opacity_logits=self.opacity_logits.copy(),
            sh=self.sh.copy(),
            extra={k: v.copy() for k, v in self.extra.items()},
        )

    def bounds(self, opacity_min: float = 0.05, q: tuple[float, float] = (0.005, 0.995)) -> tuple[np.ndarray, np.ndarray]:
        m = self.means[self.opacities() >= opacity_min]
        if len(m) == 0:
            m = self.means
        return np.quantile(m, q[0], axis=0), np.quantile(m, q[1], axis=0)

    def crop(self, lo: np.ndarray, hi: np.ndarray) -> "GaussianCloud":
        inside = np.all((self.means >= lo) & (self.means <= hi), axis=1)
        return self.subset(np.nonzero(inside)[0])
