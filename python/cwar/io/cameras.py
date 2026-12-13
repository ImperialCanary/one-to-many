"""Pinhole cameras (OpenCV convention: x right, y down, z forward) and pose-file loaders.

Pixel (col i, row j) has its centre at (i + 0.5, j + 0.5); a point projects to
u = fx * x / z + cx, v = fy * y / z + cy.

Supported pose sources, all mapped to the same world frame as the splat:

* our own ``cameras.json``             {"cameras": [{name,width,height,fx,fy,cx,cy,w2c}]}
* INRIA 3DGS ``cameras.json``          [{img_name,width,height,position,rotation,fx,fy}]
* COLMAP text model                    cameras.txt + images.txt
* nerfstudio / instant-ngp             transforms.json (OpenGL camera axes)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..gs.model import quat_to_rotmat
from ..util import dump_json


@dataclass
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: np.ndarray = field(default_factory=lambda: np.eye(4))
    name: str = ""

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        self.w2c = np.asarray(self.w2c, dtype=np.float64).reshape(4, 4)

    # ----------------------------------------------------------------- geometry
    @property
    def R(self) -> np.ndarray:
        return self.w2c[:3, :3]

    @property
    def t(self) -> np.ndarray:
        return self.w2c[:3, 3]

    @property
    def c2w(self) -> np.ndarray:
        return np.linalg.inv(self.w2c)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def to_camera(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        return X @ self.R.T + self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixel coords (N,2) and camera-space depth z (N,)."""
        Xc = self.to_camera(X)
        z = Xc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        uv = np.stack([self.fx * Xc[:, 0] / zs + self.cx, self.fy * Xc[:, 1] / zs + self.cy], axis=1)
        return uv, z

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Pixel coords (N,2) and z-depth (N,) -> world points (N,3)."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        d = np.asarray(depth, dtype=np.float64).reshape(-1)
        Xc = np.stack([(uv[:, 0] - self.cx) / self.fx * d, (uv[:, 1] - self.cy) / self.fy * d, d], axis=1)
        return (Xc - self.t) @ self.R

    def pixel_centers(self) -> np.ndarray:
        """(H,W,2) array of pixel-centre coordinates."""
        u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        return np.stack([u, v], axis=-1)

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-space ray origin and unit direction through pixel coords (N,2)."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        d_cam = np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], 1)
        d = d_cam @ self.R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.broadcast_to(self.center, d.shape).copy(), d

    def in_image(self, uv: np.ndarray, z: np.ndarray | None = None, margin: float = 0.0) -> np.ndarray:
        ok = (uv[:, 0] >= -margin) & (uv[:, 0] < self.width + margin) & (uv[:, 1] >= -margin) & (uv[:, 1] < self.height + margin)
        if z is not None:
            ok &= z > 1e-6
        return ok

    def scaled(self, s: float) -> "Camera":
        return Camera(round(self.width * s), round(self.height * s), self.fx * s, self.fy * s, self.cx * s, self.cy * s,
                      self.w2c.copy(), self.name)

    def resized(self, width: int, height: int) -> "Camera":
        sx, sy = width / self.width, height / self.height
        return Camera(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, self.w2c.copy(), self.name)

    @property
    def fov_y(self) -> float:
        return 2 * math.degrees(math.atan(0.5 * self.height / self.fy))

    @staticmethod
    def look_at(eye, target, up=(0.0, 1.0, 0.0), width: int = 320, height: int = 240,
                fov_y_deg: float = 50.0, name: str = "", roll_deg: float = 0.0) -> "Camera":
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        up = np.asarray(up, dtype=np.float64)
        f = target - eye
        f /= np.linalg.norm(f)
        if abs(np.dot(f, up / np.linalg.norm(up))) > 0.999:
            up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        d = np.cross(f, r)
        if roll_deg:
            a = math.radians(roll_deg)
            r, d = math.cos(a) * r + math.sin(a) * d, -math.sin(a) * r + math.cos(a) * d
        R_c2w = np.stack([r, d, f], axis=1)
        w2c = np.eye(4)
        w2c[:3, :3] = R_c2w.T
        w2c[:3, 3] = -R_c2w.T @ eye
        fy = 0.5 * height / math.tan(math.radians(fov_y_deg) / 2)
        return Camera(width, height, fy, fy, width / 2.0, height / 2.0, w2c, name)

    # ----------------------------------------------------------------- (de)serialisation
    def to_dict(self) -> dict:
        return {"name": self.name, "width": self.width, "height": self.height, "fx": self.fx, "fy": self.fy,
                "cx": self.cx, "cy": self.cy, "w2c": self.w2c.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(d["width"], d["height"], d["fx"], d["fy"], d["cx"], d["cy"], np.asarray(d["w2c"]), d.get("name", ""))


def save_cameras(path: str | Path, cams: list[Camera]) -> Path:
    return dump_json({"format": "cw-cameras", "cameras": [c.to_dict() for c in cams]}, path)


def load_cameras(path: str | Path) -> list[Camera]:
    """Load cameras from any supported source; see module docstring."""
    path = Path(path)
    if path.is_dir():
        for cand in ("cameras.json", "transforms.json", "sparse/0/images.txt", "images.txt"):
            if (path / cand).exists():
                return load_cameras(path / cand)
        raise FileNotFoundError(f"no camera file found in {path}")
    if path.name in ("images.txt", "cameras.txt"):
        return load_colmap_text(path.parent)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "cameras" in data:
        return [Camera.from_dict(c) for c in data["cameras"]]
    if isinstance(data, list):
        return _from_inria(data)
    if isinstance(data, dict) and "frames" in data:
        return _from_transforms(data)
    raise ValueError(f"unrecognised camera file {path}")


def _from_inria(entries: list[dict]) -> list[Camera]:
    cams = []
    for e in entries:
        c2w = np.eye(4)
        c2w[:3, :3] = np.asarray(e["rotation"])
        c2w[:3, 3] = np.asarray(e["position"])
        w, h = e["width"], e["height"]
        cams.append(Camera(w, h, e["fx"], e["fy"], w / 2.0, h / 2.0, np.linalg.inv(c2w), e.get("img_name", str(e.get("id", "")))))
    return cams


def _from_transforms(data: dict) -> list[Camera]:
    flip = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL camera axes -> OpenCV
    cams = []
    for fr in data["frames"]:
        w = int(fr.get("w", data.get("w")))
        h = int(fr.get("h", data.get("h")))
        fx = fr.get("fl_x", data.get("fl_x"))
        fy = fr.get("fl_y", data.get("fl_y", fx))
        if fx is None and "camera_angle_x" in data:
            fx = fy = 0.5 * w / math.tan(0.5 * data["camera_angle_x"])
        cx = fr.get("cx", data.get("cx", w / 2.0))
        cy = fr.get("cy", data.get("cy", h / 2.0))
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64) @ flip
        cams.append(Camera(w, h, fx, fy, cx, cy, np.linalg.inv(c2w), Path(fr.get("file_path", "")).name))
    return cams


def load_colmap_text(folder: str | Path) -> list[Camera]:
    folder = Path(folder)
    intr: dict[int, tuple] = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        cid, model, w, h = int(tok[0]), tok[1], int(tok[2]), int(tok[3])
        p = [float(x) for x in tok[4:]]
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:  # PINHOLE, OPENCV, FULL_OPENCV, ... (distortion ignored)
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        # COLMAP puts pixel centres at integer + 0.5 as well, so cx, cy carry over unchanged.
        intr[cid] = (w, h, fx, fy, cx, cy)
    cams = []
    lines = [ln for ln in (folder / "images.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    for line in lines[0::2]:
        tok = line.split()
        qw, qx, qy, qz, tx, ty, tz = (float(x) for x in tok[1:8])
        cid, name = int(tok[8]), tok[9]
        w2c = np.eye(4)
        w2c[:3, :3] = quat_to_rotmat(np.array([qw, qx, qy, qz]))
        w2c[:3, 3] = [tx, ty, tz]
        w, h, fx, fy, cx, cy = intr[cid]
        cams.append(Camera(w, h, fx, fy, cx, cy, w2c, name))
    return cams
