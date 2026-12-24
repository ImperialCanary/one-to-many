"""Name lifted parts of a real instance by hand: for each (name, pixel) on one training view, take the lifted
part under the pixel and give it that name, concept and label. These are the hand labels the transfer is
scored against. Saves <instance>/lifted and a check picture.

Usage (repo root): name_parts.py INSTANCE_DIR FRAME LABELS_JSON OUT_JPG [--lifted FOLDER]
--lifted FOLDER names the part map in <instance>/FOLDER instead of <instance>/lifted: after an in-place merge
(cwar.lifting.merge.merge_instance) the names belong on lifted_raw, the map the merge is made from.
scripts/real/annotate_instance.py names the parts from physical-part masks instead of one click each."""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, 'python')
from cwar.gs.raster import Rasterizer  # noqa: E402
from cwar.io.cameras import load_cameras  # noqa: E402
from cwar.io.ply import load_gaussians_ply  # noqa: E402
from cwar.lifting.parts import PartMap  # noqa: E402

LIFTED = 'lifted'
if '--lifted' in sys.argv:              # optional, anywhere on the line; the positional arguments stay as they were
    i = sys.argv.index('--lifted'); LIFTED = sys.argv[i + 1]; del sys.argv[i:i + 2]
inst, frame, labels_json, out_jpg = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
LABELS = json.loads(labels_json.read_text())
pm = PartMap.load(inst / LIFTED)
for p in pm.parts:                      # fresh naming on every run, so no name is left on two parts
    p.name = p.concept = p.label = ''
g = load_gaussians_ply(inst / 'splat.ply')
cams = {c.name: c for c in load_cameras(inst / 'train' / 'cameras.json')}
ras = Rasterizer(g, device='cuda')
labs = {}
def labels_for(f):
    if f not in labs:
        labs[f] = ras.render_labels(cams[f], pm.gaussian_part, pm.n_parts)
    return labs[f]
cam = cams[frame]
lab = labels_for(frame)
named, clash = {}, []
for L in LABELS:
    u, v = L['px']
    win = labels_for(L.get('frame', frame))[max(0, v - 4):v + 5, max(0, u - 4):u + 5].ravel()
    win = win[win >= 0]
    if not len(win):
        print('no part under', L); continue
    pid = int(np.bincount(win).argmax())
    if pid in named.values():
        clash.append((L['name'], pid, [k for k, x in named.items() if x == pid]))
    named[L['name']] = pid
    p = pm.parts[pid]
    p.name, p.concept, p.label = L['name'], L.get('concept', L['name'].split('_')[-1]), L['name'].replace('_', ' ')
pm.save(inst / LIFTED)
photo = Image.open(inst / 'train' / 'rgb' / frame).convert('RGB')
rng = np.random.default_rng(1)
pal = rng.integers(40, 255, (pm.n_parts + 1, 3)).astype(np.uint8)
over = np.asarray(photo).copy()
for name, pid in named.items():
    m = lab == pid
    over[m] = (0.45 * over[m] + 0.55 * pal[pid]).astype(np.uint8)
img = Image.fromarray(over); d = ImageDraw.Draw(img)
for L in LABELS:
    u, v = L['px']; d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 0, 0), width=2); d.text((u + 8, v - 8), L['name'], fill=(255, 255, 0))
img.save(out_jpg, quality=88)
print(json.dumps({'parts': pm.n_parts, 'named': named, 'sizes': {n: int((pm.gaussian_part == p).sum()) for n, p in named.items()},
                  'same_part_twice': clash}, indent=1))
