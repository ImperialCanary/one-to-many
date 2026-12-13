"""Read/write 3D Gaussian Splatting PLY files (INRIA layout) with extra per-Gaussian attributes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..gs.model import SH_C0, GaussianCloud

_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}
_NP_TO_PLY = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int", "u4": "uint",
              "f4": "float", "f8": "double"}

_KNOWN = {"x", "y", "z", "nx", "ny", "nz", "opacity", "red", "green", "blue", "alpha"}


def read_ply_vertices(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Return the vertex element as a structured array, plus header comments."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt = None
        elements: list[dict] = []
        comments: list[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError("truncated PLY header")
            line = raw.strip().decode("ascii", "replace")
            if line == "end_header":
                break
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] in ("comment", "obj_info"):
                comments.append(line.split(" ", 1)[1] if " " in line else "")
            elif tok[0] == "element":
                elements.append({"name": tok[1], "count": int(tok[2]), "props": []})
            elif tok[0] == "property":
                if tok[1] == "list":
                    elements[-1]["props"].append(("__list__", tok[2], tok[3], tok[4]))
                else:
                    elements[-1]["props"].append((tok[2], _PLY_TYPES[tok[1]]))
        if not elements or elements[0]["name"] != "vertex":
            raise ValueError("expected 'vertex' as the first PLY element")
        vert = elements[0]
        if any(p[0] == "__list__" for p in vert["props"]):
            raise ValueError("list properties on vertices are not supported")
        if fmt == "ascii":
            rows = [f.readline().decode("ascii").split() for _ in range(vert["count"])]
            dtype = np.dtype([(name, t) for name, t in vert["props"]])
            arr = np.zeros(vert["count"], dtype=dtype)
            for j, (name, _) in enumerate(vert["props"]):
                arr[name] = [r[j] for r in rows]
            return arr, comments
        endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt or "")
        if endian is None:
            raise ValueError(f"unsupported PLY format {fmt!r}")
        dtype = np.dtype([(name, endian + t) for name, t in vert["props"]])
        data = f.read(dtype.itemsize * vert["count"])
        if len(data) < dtype.itemsize * vert["count"]:
            raise ValueError("truncated PLY body")
        return np.frombuffer(data, dtype=dtype, count=vert["count"]).copy(), comments


def _sorted_fields(names: tuple[str, ...], prefix: str) -> list[str]:
    fields = [n for n in names if n.startswith(prefix)]
    return sorted(fields, key=lambda s: int(s[len(prefix):]))


def load_gaussians_ply(path: str | Path) -> GaussianCloud:
    v, _ = read_ply_vertices(path)
    names = v.dtype.names or ()
    n = len(v)
    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)

    dc_fields = _sorted_fields(names, "f_dc_")
    if dc_fields:
        dc = np.stack([v[k] for k in dc_fields], axis=1).astype(np.float32)
    elif {"red", "green", "blue"} <= set(names):
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32)
        if rgb.max() > 1.0:
            rgb /= 255.0
        dc = (rgb - 0.5) / SH_C0
    else:
        dc = np.zeros((n, 3), np.float32)
    rest_fields = _sorted_fields(names, "f_rest_")
    if rest_fields:
        rest = np.stack([v[k] for k in rest_fields], axis=1).astype(np.float32)
        k1 = rest.shape[1] // 3
        rest = rest.reshape(n, 3, k1).transpose(0, 2, 1)  # channel-major -> (N, K-1, 3)
        sh = np.concatenate([dc[:, None, :], rest], axis=1)
    else:
        sh = dc[:, None, :]

    scale_fields = _sorted_fields(names, "scale_")
    if scale_fields:
        log_scales = np.stack([v[k] for k in scale_fields], axis=1).astype(np.float32)
    else:  # plain point cloud: small isotropic splats
        log_scales = np.full((n, 3), np.log(0.005), np.float32)
    rot_fields = _sorted_fields(names, "rot_")
    if rot_fields:
        quats = np.stack([v[k] for k in rot_fields], axis=1).astype(np.float32)
    else:
        quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
    if "opacity" in names:
        opacity_logits = np.asarray(v["opacity"], np.float32)
    else:
        opacity_logits = np.full(n, 4.0, np.float32)

    extra = {}
    consumed = set(_KNOWN) | set(dc_fields) | set(rest_fields) | set(scale_fields) | set(rot_fields)
    for name in names:
        if name not in consumed:
            extra[name] = np.asarray(v[name])
    return GaussianCloud(means, log_scales, quats, opacity_logits, sh, extra)


def save_gaussians_ply(path: str | Path, g: GaussianCloud, include_extra: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = g.n
    k1 = g.sh.shape[1] - 1
    fields: list[tuple[str, np.ndarray]] = [
        ("x", g.means[:, 0]), ("y", g.means[:, 1]), ("z", g.means[:, 2]),
        ("nx", np.zeros(n, np.float32)), ("ny", np.zeros(n, np.float32)), ("nz", np.zeros(n, np.float32)),
    ]
    for c in range(3):
        fields.append((f"f_dc_{c}", g.sh[:, 0, c]))
    if k1 > 0:
        rest = g.sh[:, 1:, :].transpose(0, 2, 1).reshape(n, 3 * k1)  # channel-major
        for j in range(3 * k1):
            fields.append((f"f_rest_{j}", rest[:, j]))
    fields.append(("opacity", g.opacity_logits))
    for j in range(3):
        fields.append((f"scale_{j}", g.log_scales[:, j]))
    for j in range(4):
        fields.append((f"rot_{j}", g.quats[:, j]))
    if include_extra:
        for name, arr in g.extra.items():
            arr = np.asarray(arr)
            if arr.ndim != 1:
                continue
            if np.issubdtype(arr.dtype, np.integer):
                arr = arr.astype(np.int32)
            else:
                arr = arr.astype(np.float32)
            fields.append((name, arr))
    dtype = np.dtype([(name, "<" + np.asarray(a).dtype.str[1:]) for name, a in fields])
    data = np.empty(n, dtype=dtype)
    for name, a in fields:
        data[name] = a
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    for name, _ in fields:
        header.append(f"property {_NP_TO_PLY[dtype[name].str[1:]]} {name}")
    header.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())
    return path
