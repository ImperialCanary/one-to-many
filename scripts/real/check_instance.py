"""Render an instance's splat from a few of its training cameras next to the photos (and print the API it used)."""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, 'python')
from cwar.gs.raster import Rasterizer
from cwar.io.cameras import load_cameras
from cwar.io.ply import load_gaussians_ply
inst, out = Path(sys.argv[1]), Path(sys.argv[2])
g = load_gaussians_ply(inst / 'splat.ply'); cams = load_cameras(inst / 'train' / 'cameras.json')
ras = Rasterizer(g)  # CWAR_DEVICE, else the GPU when there is one, else the CPU
tiles = []
for c in [cams[0], cams[len(cams) // 3], cams[2 * len(cams) // 3]]:
    rgb, _alpha, _depth = ras.render_rgb(c, background=(0.5, 0.5, 0.5))   # uint8 HxWx3
    photo = np.asarray(Image.open(inst / 'train' / 'rgb' / c.name).convert('RGB')).astype(np.float32) / 255
    tiles.append(np.concatenate([rgb.astype(np.float32) / 255, photo], 1))
Image.fromarray((np.concatenate(tiles, 0) * 255).astype(np.uint8)).resize((540, 1440)).save(out, quality=85)
print('saved', out, 'gaussians', g.n)
