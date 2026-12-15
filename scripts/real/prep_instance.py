"""Turn a walk splat (COLMAP frame) into a cwar instance: metres, +Y up, origin on the table under the
machine, +Z toward the tripod camera (about 20 deg off the machine's front), cropped to the machine.

Usage (from the repo root): prep_instance.py CLIP OUT_DIR --ruler-m 0.32
Reads captures/<CLIP>/work/sfm.json (object frame, table plane, blue-ruler length), work/splat/splat.ply,
views.json and rgb/. Writes OUT_DIR/splat.ply (DC colour only: the transform does not rotate higher SH),
OUT_DIR/train/cameras.json (cw-cameras), OUT_DIR/train/rgb/*.png, OUT_DIR/test/ (every 8th view) and
OUT_DIR/prep.json (the transform, so anything else in the COLMAP frame can be mapped the same way)."""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'python')
from cwar.io.cameras import Camera, save_cameras  # noqa: E402
from cwar.io.ply import load_gaussians_ply, save_gaussians_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('clip'); ap.add_argument('out')
ap.add_argument('--ruler-m', type=float, default=0.32, help='length of the blue ruler cluster in metres')
ap.add_argument('--half', type=float, default=0.30, help='crop half-width in metres')
ap.add_argument('--top', type=float, default=0.55, help='crop height above the table in metres')
ap.add_argument('--floor', type=float, default=0.004, help='crop lower bound above the table in metres')
ap.add_argument('--min-opacity', type=float, default=0.02)
a = ap.parse_args()
take, out = Path('captures') / a.clip, Path(a.out)
sfm = json.loads((take / 'work' / 'sfm.json').read_text())
of, pl = sfm['object_frame'], sfm['scene']['plane']
up = np.asarray(pl['normal'], float); up /= np.linalg.norm(up)
e1 = np.asarray(of['e1'], float); e1 -= (e1 @ up) * up; e1 /= np.linalg.norm(e1)   # toward the tripod camera
e2 = np.cross(up, e1)
R = np.stack([e2, up, e1])                                                          # rows: x, y (up), z
assert np.linalg.det(R) > 0.99
X, p0 = np.asarray(of['centre'], float), np.asarray(pl['point'], float)
c0 = X - ((X - p0) @ up) * up                                                       # machine centre dropped onto the table
ruler = (sfm['scene'].get('blue_ruler_candidates') or [{}])[0].get('length')
if not ruler:
    sys.exit('no blue ruler in this capture: give a scale another way')
s = a.ruler_m / ruler
T = np.eye(4); T[:3, :3] = R; T[:3, 3] = -s * R @ c0

g = load_gaussians_ply(take / 'work' / 'splat' / 'splat.ply')
n0 = g.n
g = g.transformed(T, scale=s)
g.sh = np.ascontiguousarray(g.sh[:, :1, :])
g = g.crop(np.array([-a.half, a.floor, -a.half]), np.array([a.half, a.top, a.half]))
g = g.subset(np.nonzero(g.opacities() >= a.min_opacity)[0])
out.mkdir(parents=True, exist_ok=True)
save_gaussians_ply(out / 'splat.ply', g)

views = json.loads((take / 'work' / 'splat' / 'views.json').read_text())
cams = []
for v in views['views']:
    Rc, tc = np.asarray(v['R']), np.asarray(v['t'])
    w2c = np.eye(4); w2c[:3, :3] = Rc @ R.T; w2c[:3, 3] = s * (Rc @ c0 + tc)      # x_cam(m) = s (Rc x + tc)
    W, H = v['width'], v['height']
    cams.append(Camera(W, H, v['fx'], v['fy'], W / 2.0, H / 2.0, w2c, v['name'] + '.png'))
for split, sel in (('train', cams), ('test', cams[::8])):
    (out / split / 'rgb').mkdir(parents=True, exist_ok=True)
    save_cameras(out / split / 'cameras.json', sel)
    for c in sel:
        shutil.copy(take / 'work' / 'splat' / 'rgb' / c.name, out / split / 'rgb' / c.name)
centres = np.array([c.camera_center if hasattr(c, 'camera_center') else -c.w2c[:3, :3].T @ c.w2c[:3, 3] for c in cams])
lo, hi = g.bounds()
info = {'clip': a.clip, 'metres_per_unit': s, 'ruler_units': ruler, 'ruler_m': a.ruler_m, 'T_colmap_to_instance': T.tolist(),
        'note': 'x_instance = s * R x_colmap + T[:3,3]; +Y up (table normal), +Z toward the tripod camera, origin on the table under the machine centre',
        'gaussians_before_crop': n0, 'gaussians': g.n, 'bounds_m': [lo.tolist(), hi.tolist()],
        'camera_distance_m': [round(float(np.linalg.norm(c[[0, 2]])), 3) for c in centres[:: max(1, len(centres) // 6)]],
        'camera_height_m': [round(float(c[1]), 3) for c in centres[:: max(1, len(centres) // 6)]], 'views': len(cams)}
(out / 'prep.json').write_text(json.dumps(info, indent=1))
print(json.dumps({k: v for k, v in info.items() if k != 'T_colmap_to_instance'}, indent=1))
