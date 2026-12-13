"""Write small fixtures that the TypeScript tests use to check Python/TS agreement:

* web/src/lib/__fixtures__/tiny.cwsplat       a .cwsplat written by python/cwar/io/webfmt.py
* web/src/lib/__fixtures__/tiny.expected.json the values the TS parser must recover
* web/src/lib/__fixtures__/anchors.json       a web part map + anchors placed with python/cwar/geometry.py

Run from the repository root:  python scripts/make_web_fixtures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cwar.geometry import offset_to_point, part_box, point_to_offset, snap_to_points  # noqa: E402
from cwar.gs.model import GaussianCloud  # noqa: E402
from cwar.io.webfmt import save_cwsplat  # noqa: E402


def main() -> None:
    out = ROOT / "web" / "src" / "lib" / "__fixtures__"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 5
    g = GaussianCloud.from_points(rng.normal(0, 0.1, (n, 3)), rng.uniform(0, 1, (n, 3)), rng.uniform(0.01, 0.05, (n, 3)),
                                  quats=rng.normal(size=(n, 4)), opacities=rng.uniform(0.3, 0.9, n))
    parts = np.array([0, 1, 1, -1, 2], np.int32)
    save_cwsplat(out / "tiny.cwsplat", g, parts, meta={"fixture": True})
    cov = g.covariances()
    json.dump({"count": n, "positions": g.means.tolist(), "cov_xx": cov[:, 0, 0].tolist(), "cov_yz": cov[:, 1, 2].tolist(),
               "alpha": np.round(g.opacities() * 255).astype(int).tolist(), "parts": parts.tolist()},
              open(out / "tiny.expected.json", "w"), indent=1)

    # two parts made of points; anchors at given offsets, snapped (the authoring convention)
    pts = {0: rng.uniform([0, 0, 0], [0.2, 0.1, 0.05], (60, 3)), 1: rng.uniform([0.25, 0, 0], [0.3, 0.3, 0.05], (60, 3))}
    parts_web, anchors = [], []
    for pid, P in pts.items():
        c, h = part_box(P)
        parts_web.append({"id": pid, "name": f"p{pid}", "concept": "c", "label": f"part {pid}", "n": len(P),
                          "centroid": P.mean(0).tolist(), "box_center": c.tolist(), "box_half": h.tolist(),
                          "obb_center": c.tolist(), "obb_axes": np.eye(3).tolist(), "obb_half": h.tolist(), "color": [1, 0, 0]})
        for off in ([0, 1, 0], [0.5, -0.5, 1], [-1, 0, 0]):
            q, _ = snap_to_points(offset_to_point(c, h, off), P)
            anchors.append({"part": pid, "offset": off, "position": q.tolist(),
                            "offset_back": point_to_offset(c, h, q).tolist()})
    web = {"format": "cw-partmap-web", "version": 1, "parts": parts_web, "edges": [[0, 1, 0.2]],
           "points": {str(k): v.tolist() for k, v in pts.items()},
           "bounds": {"min": np.min(np.concatenate(list(pts.values())), 0).tolist(),
                      "max": np.max(np.concatenate(list(pts.values())), 0).tolist()},
           "object_frame": np.eye(4).tolist()}
    json.dump({"partmap": web, "anchors": anchors}, open(out / "anchors.json", "w"))
    print("wrote fixtures to", out)


if __name__ == "__main__":
    main()
