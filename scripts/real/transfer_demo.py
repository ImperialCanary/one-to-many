"""Transfer authored steps from a reference machine to a real frame of a target machine with the repo's
TransferService (SAM + DINOv2 on the frame, matching to the reference's lifted parts, anchor placement),
using depth rendered from the target's splat. Draws reference anchors and transferred placements side by side.

Usage (repo root, CWAR_MODELS_DIR set): transfer_demo.py DATA_ROOT REF_KEY GUIDANCE_JSON REF_INSTANCE REF_FRAME
                                         TGT_INSTANCE TGT_FRAME OUT_JSON OUT_JPG [TGT_KEY]

Environment variables:
  TGT_SPLIT  "train" (default) or "heldout": the folder of the target instance that TGT_FRAME and its camera are
             read from. "heldout" is a view the target's splat never saw (prep_instance.py with held-out views).
  METHOD     "parts" | "hybrid" | "dense" (default: CWAR_TRANSFER_METHOD, else by the kind of the pair: "hybrid" on
             a different model and without TGT_KEY, "parts" on the same machine or the same model). The output
             says which ran and who chose it (method, method_source) and, when hybrid was the default and could
             not run, why the part matcher ran instead (method_fallback).
  CANONICAL  "auto" (default) | "1" / "true" / "on" | "0" / "false" / "off": the canonical alignment. The camera
             is in the target's instance frame, so auto switches it on when TGT_KEY is given and either both
             exports say their frame is canonical or the two are exports of one capture ("same machine").
  MASK_BG    "1" greys out everything the target's splat does not cover.
The markers are green for a matched part, blue for a dense spot match and orange for a geometry fallback."""
import json, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, 'python')
from cwar.gs.raster import Rasterizer  # noqa: E402
from cwar.io.cameras import load_cameras  # noqa: E402
from cwar.io.ply import load_gaussians_ply  # noqa: E402
from cwar.server.app import TransferService, parse_canonical  # noqa: E402

data, ref_key, gjson, ref_inst, ref_frame, tgt_inst, tgt_frame, out_json, out_jpg = sys.argv[1:10]
guidance = json.loads(Path(gjson).read_text())
tgt = Path(tgt_inst)
split = os.environ.get('TGT_SPLIT', 'train')                    # 'heldout': a view the target's splat never saw
cam = {c.name: c for c in load_cameras(tgt / split / 'cameras.json')}[tgt_frame]
image = np.asarray(Image.open(tgt / split / 'rgb' / tgt_frame).convert('RGB'))
_, alpha, depth = Rasterizer(load_gaussians_ply(tgt / 'splat.ply'), device='cuda').render_rgb(cam)
depth = np.where(alpha > 0.5, depth, 0.0).astype(np.float32)   # metres; 0 = no surface of the machine
if os.environ.get('MASK_BG') == '1':                            # grey out everything the machine's splat does not cover
    image = np.where((alpha > 0.5)[..., None], image, 128).astype(np.uint8)
t0 = time.time()
svc = TransferService(Path(data))
tgt_key = sys.argv[10] if len(sys.argv) > 10 else None    # scores each placement against the target's named parts
res = svc.run(ref_key, guidance, image, cam, depth, target=tgt_key, method=os.environ.get('METHOD') or None,
              canonical=parse_canonical(os.environ.get('CANONICAL')))
secs = round(time.time() - t0, 1)
placements = res['placements']
# everything else the service reports (method, frame, canonical, model, support, calibration, ...) is kept as it came
top = {k: v for k, v in res.items() if k != 'placements'}
Path(out_json).write_text(json.dumps({'reference': ref_key, 'target': tgt_key, 'target_frame': tgt_frame, 'target_split': split,
                                      'secs': secs, **top, 'placements': placements}, indent=1, default=str))

# figure: reference frame with authored anchors | target frame with transferred placements
refc = {c.name: c for c in load_cameras(Path(ref_inst) / 'train' / 'cameras.json')}[ref_frame]
ref_img = Image.open(Path(ref_inst) / 'train' / 'rgb' / ref_frame).convert('RGB')
W, H = refc.width, refc.height
canvas = Image.new('RGB', (2 * W, H + 40), (20, 20, 20))
canvas.paste(ref_img, (0, 40)); canvas.paste(Image.fromarray(image), (W, 40))
d = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype('arial.ttf', 15); big = ImageFont.truetype('arial.ttf', 20)
except OSError:
    font = big = ImageFont.load_default()
NAMES = {'hamilton-beach': 'Hamilton Beach', 'delonghi': "De'Longhi"}
COLOURS = {'match': (0, 220, 120), 'dense': (60, 140, 255), 'geometry': (255, 120, 0)}   # green, blue, orange
name_of = lambda p: NAMES.get(Path(p).name, Path(p).name)   # noqa: E731
d.text((10, 10), f'{name_of(ref_inst)}: authored', fill=(255, 255, 255), font=big)
d.text((W + 10, 10), f'{name_of(tgt_inst)}: transferred', fill=(255, 255, 255), font=big)
for a in guidance['anchors']:
    p = np.asarray(a['position'], float)
    xc = refc.R @ p + refc.t
    u, v = refc.fx * xc[0] / xc[2] + refc.cx, refc.fy * xc[1] / xc[2] + refc.cy + 40
    d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=(255, 200, 0), outline=(0, 0, 0))
    d.text((u + 9, v - 9), str(a['content']['step']), fill=(255, 220, 0), font=font)
for p in placements:
    step = next((a['content']['step'] for a in guidance['anchors'] if a['id'] == p.get('anchor_id')), '?')
    uv = p.get('uv')
    conf = p.get('confidence')
    if uv is None:
        continue
    u, v = uv[0] + W, uv[1] + 40
    col = COLOURS.get(p.get('source'), COLOURS['geometry'])
    d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=col, outline=(0, 0, 0))
    d.text((u + 9, v - 9), f"{step} ({conf:.0%})" if conf is not None else str(step), fill=col, font=font)
canvas.save(out_jpg, quality=90)
print(json.dumps({'secs': secs, **{k: top.get(k) for k in ('method', 'method_source', 'method_fallback', 'frame', 'canonical', 'canonical_reason',
                                             'model_source')},
                  'placements': [{k: p.get(k) for k in ('anchor_id', 'uv', 'confidence', 'source', 'region', 'confirm_required')}
                                 for p in placements]}, indent=1, default=str))
