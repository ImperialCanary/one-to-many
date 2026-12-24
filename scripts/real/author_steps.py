"""Author steps on a lifted real instance without the web UI: pick a pixel of a training view, look up the
lifted part under it, unproject the rendered depth, and store the anchor with cwar.pipeline.anchor_from_point.

Usage (repo root): author_steps.py INSTANCE_DIR FRAME GUIDANCE_ID REF_KEY OUT_JSON OUT_JPG STEPS_JSON [TITLE]
                                   [--lifted FOLDER] [--task TASK_ID]
STEPS_JSON lists the steps: text, part name, pixel in the 540x960 frame, and optionally another frame to pick it on.
A step whose pixel has no lifted part under it is skipped and reported.
--lifted FOLDER authors on the part map in <instance>/FOLDER instead of <instance>/lifted. The package is stamped
with the part map it was authored on ("partmap"), so that a server or a merge holding another map can refuse it.
--task TASK_ID records the task the steps belong to ("task": anchor k is step k - 1 of that task, which is how a
target's hand-marked spots are matched). scripts/real/annotate_instance.py authors from hand-marked spots instead."""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, 'python')
from cwar.gs.raster import Rasterizer  # noqa: E402
from cwar.io.cameras import load_cameras  # noqa: E402
from cwar.io.ply import load_gaussians_ply  # noqa: E402
from cwar.lifting.merge import partmap_stamp  # noqa: E402
from cwar.lifting.parts import PartMap  # noqa: E402
from cwar.pipeline import anchor_from_point  # noqa: E402


def flag(name, default=None):
    """An optional '--name VALUE' anywhere on the command line; the positional arguments stay as they were."""
    if name not in sys.argv:
        return default
    i = sys.argv.index(name); value = sys.argv[i + 1]; del sys.argv[i:i + 2]
    return value


LIFTED, TASK = flag('--lifted', 'lifted'), flag('--task')
inst, frame, gid, ref_key, out_json, out_jpg = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), Path(sys.argv[6])
STEPS = json.loads(Path(sys.argv[7]).read_text())
TITLE = sys.argv[8] if len(sys.argv) > 8 else 'Hamilton Beach: six steps (real capture)'

pm = PartMap.load(inst / LIFTED)
g = load_gaussians_ply(inst / 'splat.ply')
cams = {c.name: c for c in load_cameras(inst / 'train' / 'cameras.json')}
ras = Rasterizer(g, device='cuda')
cache = {}
def view(f):
    if f not in cache:
        c = cams[f]
        _rgb, _alpha, d = ras.render_rgb(c)
        cache[f] = (c, ras.render_labels(c, pm.gaussian_part, pm.n_parts), d)
    return cache[f]
cam, lab, depth = view(frame)
photo = Image.open(inst / 'train' / 'rgb' / frame).convert('RGB')

anchors, steps, report = [], [], []
for k, st in enumerate(STEPS, 1):
    cam, lab, depth = view(st.get('frame', frame))
    u, v = st['px']
    win = lab[max(0, v - 4):v + 5, max(0, u - 4):u + 5].ravel()
    win = win[win >= 0]
    if not len(win):
        report.append({'step': st['text'], 'px': [u, v], 'part': None, 'why': 'no lifted part under the pixel'}); continue
    pid = int(np.bincount(win).argmax())
    dwin = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
    z = float(np.median(dwin[dwin > 0])) if (dwin > 0).any() else None
    if z is None:
        report.append({'step': st['text'], 'px': [u, v], 'part': pid, 'why': 'no depth'}); continue
    xc = np.array([(u + 0.5 - cam.cx) / cam.fx * z, (v + 0.5 - cam.cy) / cam.fy * z, z])
    xw = cam.R.T @ (xc - cam.t)
    a = anchor_from_point(pm, g, pid, xw)
    a['part_name'] = st['part']          # real lifted parts are unnamed; name them for the plan and the report
    a['part_label'] = st['part'].replace('_', ' ')
    a['id'] = f'a{k}'
    a['content'] = {'type': 'instruction', 'text': st['text'], 'step': k}
    anchors.append(a)
    steps.append({'id': f's{k}', 'anchor': a['id'], 'text': st['text'], 'target_part': st['part']})
    report.append({'step': st['text'], 'px': [u, v], 'part': pid, 'part_gaussians': int((pm.gaussian_part == pid).sum()),
                   'depth_m': round(z, 3), 'position': [round(x, 3) for x in a['position']]})
pkg = {'format': 'cw-guidance', 'version': 1, 'id': gid, 'title': TITLE,
       'category': 'espresso-real', 'reference_instance': ref_key, 'anchors': anchors, 'steps': steps,
       'partmap': partmap_stamp(pm)}     # the part map the anchors' ids and offsets refer to
if TASK:
    pkg['task'] = TASK                   # anchor k is step k - 1 of this task
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(pkg, indent=1))

# picture: photo | lifted parts with the authored anchors (steps picked on the main frame only)
cam, lab, depth = view(frame)
STEPS_DRAWN = [s for s in STEPS if s.get('frame', frame) == frame]
rng = np.random.default_rng(1)
pal = rng.integers(40, 255, (pm.n_parts + 1, 3)).astype(np.uint8)
parts_img = np.where(lab[..., None] >= 0, pal[np.clip(lab, 0, None)], np.asarray(photo) // 3)
canvas = Image.new('RGB', (2 * cam.width, cam.height))
canvas.paste(photo, (0, 0)); canvas.paste(Image.fromarray(parts_img.astype(np.uint8)), (cam.width, 0))
d = ImageDraw.Draw(canvas)
for st in STEPS_DRAWN:
    u, v = st['px']
    for ox in (0, cam.width):
        d.ellipse([ox + u - 6, v - 6, ox + u + 6, v + 6], outline=(255, 0, 0), width=3)
    d.text((u + 9, v - 8), f"{STEPS.index(st) + 1}", fill=(255, 255, 0))
canvas.save(out_jpg, quality=88)
print(json.dumps({'parts': pm.n_parts, 'anchors': len(anchors), 'report': report}, indent=1))
