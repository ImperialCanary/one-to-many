"""`.cwsplat`: a compact little-endian container the WebXR runtime loads directly.

Layout::

    b"CWS1" | uint32 header_bytes | header JSON (space-padded to 4-byte multiple) | arrays

Header JSON::

    {"format": "cwsplat", "version": 1, "count": N,
     "attributes": {"position": {"type": "float32", "components": 3, "offset": 0}, ...},
     "bounds": {"min": [...], "max": [...]}, "meta": {...}}

Attributes: position (f32x3), covariance (f32x6: xx xy xz yy yz zz), color (u8x4 RGBA, A = opacity),
part (i32, -1 = unassigned). Offsets are relative to the start of the array block.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from ..gs.model import GaussianCloud

MAGIC = b"CWS1"


def save_cwsplat(path: str | Path, g: GaussianCloud, part_ids: np.ndarray | None = None,
                 meta: dict | None = None, min_opacity: float = 1.0 / 255.0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = g.opacities() >= min_opacity
    if part_ids is None:
        part_ids = np.full(g.n, -1, np.int32)
    part_ids = np.asarray(part_ids)[keep]
    g = g.subset(np.nonzero(keep)[0])
    n = g.n
    cov = g.covariances()
    cov6 = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1)
    rgb = np.clip(np.round(g.colors_dc() * 255), 0, 255).astype(np.uint8)
    alpha = np.clip(np.round(g.opacities() * 255), 0, 255).astype(np.uint8)
    arrays = [
        ("position", "float32", 3, g.means.astype("<f4")),
        ("covariance", "float32", 6, cov6.astype("<f4")),
        ("color", "uint8", 4, np.concatenate([rgb, alpha[:, None]], axis=1)),
        ("part", "int32", 1, part_ids.astype("<i4").reshape(n, 1)),
    ]
    attrs = {}
    offset = 0
    blobs = []
    for name, typ, comp, arr in arrays:
        b = np.ascontiguousarray(arr).tobytes()
        attrs[name] = {"type": typ, "components": comp, "offset": offset}
        blobs.append(b)
        offset += len(b)
        pad = (-offset) % 4
        if pad:
            blobs.append(b"\0" * pad)
            offset += pad
    lo = g.means.min(axis=0) if n else np.zeros(3)
    hi = g.means.max(axis=0) if n else np.zeros(3)
    header = {"format": "cwsplat", "version": 1, "count": n, "attributes": attrs,
              "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "meta": meta or {}}
    hbytes = json.dumps(header).encode("utf-8")
    hbytes += b" " * ((-len(hbytes)) % 4)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)
    return path


def load_cwsplat(path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError("not a cwsplat file")
    (hlen,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    n = header["count"]
    out = {}
    for name, a in header["attributes"].items():
        dt = np.dtype({"float32": "<f4", "uint8": "u1", "int32": "<i4"}[a["type"]])
        count = n * a["components"]
        start = base + a["offset"]
        out[name] = np.frombuffer(data, dtype=dt, count=count, offset=start).reshape(n, a["components"])
    return header, out
