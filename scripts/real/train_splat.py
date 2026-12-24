"""Train a 3D Gaussian splat (gsplat 1.5) on the walk frames of a capture's COLMAP model.

Usage: train_splat.py CLIP_ROOT OUT_DIR --walk-from SECONDS --fps FPS [--iters 15000] [--down 4]
Writes OUT_DIR/splat.ply (INRIA layout, COLMAP world frame), OUT_DIR/views.json (the training views: name,
world-to-camera R and t, fx fy cx cy, width, height, in COLMAP's convention), OUT_DIR/rgb/<name>.png (the
downscaled images) and OUT_DIR/train_log.json. Only the walk is used: during the steps the machine is being
taken apart, which a static splat cannot represent.

Held-out views (off by default): --holdout-every N keeps every Nth walk view out of the optimisation, and
--heldout-frames a,b,c does the same for the listed frame stems, which may be from before the walk (tripod
frames at rest, frames with step parts hidden). --train-frames a,b keeps the listed walk frames in training
whatever N is: give the frames the labels and the steps were clicked on (name_parts.py and author_steps.py read
them from train/), since every Nth may otherwise take them. Held-out views are still written to views.json and
rgb/; every view then carries "split": "train" or "heldout", and train_log.json reports the PSNR on the held-out
views. Without these flags views.json is what it always was (no "split" key). Flags that would hold out nothing
(--train-frames alone, an N larger than the walk) are refused before training starts.

Train held-out runs into a folder of their own (say work/splat-heldout, then prep_instance.py --splat-dir) to
keep the splat in work/splat that the saved results were made from."""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from cwar.capture.instance import HELDOUT, TRAIN, splits_from_flags, views_by_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('clip_root'); ap.add_argument('out_dir')
ap.add_argument('--walk-from', type=float, required=True); ap.add_argument('--fps', type=float, required=True)
ap.add_argument('--iters', type=int, default=15000); ap.add_argument('--down', type=int, default=4)
ap.add_argument('--sh', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--holdout-every', type=int, default=0, help='hold out every Nth walk view (0: none)')
ap.add_argument('--heldout-frames', default='', help='frame stems to hold out, comma-separated; may be before the walk')
ap.add_argument('--train-frames', default='', help='walk frame stems that must stay training views, comma-separated')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda'
root, out = Path(a.clip_root), Path(a.out_dir)
(out / 'rgb').mkdir(parents=True, exist_ok=True)
sfm = json.loads((root / 'work' / 'sfm.json').read_text())
rec = pycolmap.Reconstruction(str(root / 'work' / 'sfm' / 'sparse' / str(sfm['main_model'])))

# ---- views: registered walk frames (plus listed held-out frames, which may be from before the walk)
reg_ids = sorted(rec.reg_image_ids())
stems = [Path(rec.image(iid).name.replace('\\', '/').split('/')[-1]).stem for iid in reg_ids]
try:
    splits, split_report = splits_from_flags(stems, a.fps, a.walk_from, a.holdout_every, a.heldout_frames, a.train_frames)
except ValueError as e:
    ap.error(str(e))
use_splits = split_report is not None           # only with the new flags: views.json then says which view is which
views, imgs = [], []
for iid in reg_ids:
    im = rec.image(iid)
    name = im.name.replace('\\', '/').split('/')[-1]
    if Path(name).stem not in splits:           # without the flags: exactly the frames before the walk
        continue
    cam = rec.cameras[im.camera_id]
    T = im.cam_from_world() if callable(getattr(im, 'cam_from_world', None)) else im.cam_from_world
    R = np.asarray(T.rotation.matrix()); t = np.asarray(T.translation)
    f, cx, cy = cam.params[0], cam.params[1], cam.params[2]   # SIMPLE_RADIAL: f, cx, cy, k (k ignored)
    W, H = cam.width // a.down, cam.height // a.down
    s = W / cam.width
    pil = Image.open(root / 'work' / 'frames' / name).convert('RGB').resize((W, H), Image.LANCZOS)
    pil.save(out / 'rgb' / (Path(name).stem + '.png'))
    imgs.append(torch.from_numpy(np.asarray(pil)).float() / 255.0)
    views.append({'name': Path(name).stem, 'R': R.tolist(), 't': t.tolist(), 'fx': f * s, 'fy': f * s,
                  'cx': (cx + 0.5) * s - 0.5, 'cy': (cy + 0.5) * s - 0.5, 'width': W, 'height': H})
    if use_splits:
        views[-1]['split'] = splits[Path(name).stem]
assert views, 'no walk frames registered'
(out / 'views.json').write_text(json.dumps({'convention': 'COLMAP world-to-camera: x_cam = R x_world + t; '
                                            'pinhole fx fy cx cy in pixels of the downscaled image',
                                            'clip': root.name, 'walk_from_s': a.walk_from, 'down': a.down,
                                            **({'splits': split_report} if use_splits else {}),
                                            'views': views}, indent=1))
# held-out views leave here: everything below, up to the held-out PSNR at the end, sees training views only
by_split = views_by_split(views)                # None when nothing is held out
held = [(views[i], imgs[i]) for i in by_split[HELDOUT]] if by_split else []
if by_split:
    views, imgs = [views[i] for i in by_split[TRAIN]], [imgs[i] for i in by_split[TRAIN]]
print(f'{len(views)} walk views at {views[0]["width"]}x{views[0]["height"]}', flush=True)
if use_splits:
    print(f'{len(held)} more views held out: {" ".join(v["name"] for v, _ in held)}', flush=True)
gt = torch.stack(imgs).to(dev)                                   # [V,H,W,3]
viewmats = torch.zeros(len(views), 4, 4, device=dev)
for i, v in enumerate(views):
    viewmats[i, :3, :3] = torch.tensor(v['R']); viewmats[i, :3, 3] = torch.tensor(v['t']); viewmats[i, 3, 3] = 1
Ks = torch.tensor([[[v['fx'], 0, v['cx']], [0, v['fy'], v['cy']], [0, 0, 1]] for v in views], device=dev, dtype=torch.float32)
W, H = views[0]['width'], views[0]['height']
centres = -torch.einsum('vij,vi->vj', viewmats[:, :3, :3], viewmats[:, :3, 3])  # C = -R^T t
scene_scale = float((centres - centres.mean(0)).norm(dim=1).max()) * 1.1

# ---- init from the sparse points
pts = np.array([p.xyz for p in rec.points3D.values()]); cols = np.array([p.color for p in rec.points3D.values()]) / 255.0
P = torch.tensor(pts, dtype=torch.float32, device=dev)
d2 = torch.cat([torch.cdist(P[i:i + 2048], P).topk(4, largest=False).values[:, 1:].pow(2).mean(1)
                for i in range(0, len(P), 2048)]).clamp_min(1e-10)   # 3 nearest neighbours, in chunks
C0 = 0.28209479177387814
K_sh = (a.sh + 1) ** 2
params = torch.nn.ParameterDict({
    'means': torch.nn.Parameter(P),
    'scales': torch.nn.Parameter(torch.log(d2.sqrt())[:, None].repeat(1, 3)),
    'quats': torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(len(P), 1)),
    'opacities': torch.nn.Parameter(torch.logit(torch.full((len(P),), 0.1, device=dev))),
    'sh0': torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32, device=dev) - 0.5) / C0)[:, None, :]),
    'shN': torch.nn.Parameter(torch.zeros(len(P), K_sh - 1, 3, device=dev)),
})
lrs = {'means': 1.6e-4 * scene_scale, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
opts = {k: torch.optim.Adam([{'params': params[k], 'lr': lrs[k], 'name': k}], eps=1e-15) for k in params}
means_sched = torch.optim.lr_scheduler.ExponentialLR(opts['means'], gamma=0.01 ** (1.0 / a.iters))
strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(a.iters * 0.6), reset_every=3000, refine_every=100,
                           verbose=False)
strategy.check_sanity(params, opts)
state = strategy.initialize_state(scene_scale=scene_scale)

def ssim(x, y, w=11):
    g = torch.exp(-((torch.arange(w, device=x.device) - w // 2) ** 2) / (2 * 1.5 ** 2)); g = (g / g.sum())
    k = (g[:, None] * g[None, :]).expand(3, 1, w, w)
    mu_x = F.conv2d(x, k, padding=w // 2, groups=3); mu_y = F.conv2d(y, k, padding=w // 2, groups=3)
    sxx = F.conv2d(x * x, k, padding=w // 2, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, k, padding=w // 2, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, k, padding=w // 2, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))).mean()

log, t0 = [], time.time()
for step in range(a.iters):
    i = int(np.random.randint(len(views)))
    sh_deg = min(a.sh, step // 1000)
    colors = torch.cat([params['sh0'], params['shN']], 1)
    render, alpha, info = rasterization(params['means'], F.normalize(params['quats'], dim=-1), torch.exp(params['scales']),
                                        torch.sigmoid(params['opacities']), colors, viewmats[i:i + 1], Ks[i:i + 1], W, H,
                                        sh_degree=sh_deg, packed=False, absgrad=False)
    img = render[0].clamp(0, 1)
    strategy.step_pre_backward(params, opts, state, step, info)
    l1 = (img - gt[i]).abs().mean()
    loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt[i].permute(2, 0, 1)[None]))
    loss.backward()
    for o in opts.values():
        o.step(); o.zero_grad(set_to_none=True)
    means_sched.step()
    strategy.step_post_backward(params, opts, state, step, info, packed=False)
    if step % 500 == 0 or step == a.iters - 1:
        with torch.no_grad():
            psnr = -10 * math.log10(float(((img - gt[i]) ** 2).mean()) + 1e-12)
        log.append({'step': step, 'loss': float(loss), 'psnr': round(psnr, 2), 'gaussians': len(params['means']),
                    'secs': round(time.time() - t0, 1), 'mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)})
        print(log[-1], flush=True)

# ---- evaluation on every view, then INRIA-layout PLY
with torch.no_grad():
    psnrs = []
    colors = torch.cat([params['sh0'], params['shN']], 1)
    for i in range(len(views)):
        r, _a, _ = rasterization(params['means'], F.normalize(params['quats'], dim=-1), torch.exp(params['scales']),
                                 torch.sigmoid(params['opacities']), colors, viewmats[i:i + 1], Ks[i:i + 1], W, H, sh_degree=a.sh)
        psnrs.append(-10 * math.log10(float(((r[0].clamp(0, 1) - gt[i]) ** 2).mean()) + 1e-12))
        if i in (0, len(views) // 3, 2 * len(views) // 3):
            Image.fromarray((torch.cat([r[0].clamp(0, 1), gt[i]], 1).cpu().numpy() * 255).astype(np.uint8)).save(out / f'check_{views[i]["name"]}.jpg', quality=88)
    n = len(params['means'])
    fields = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'] + [f'f_rest_{j}' for j in range(3 * (K_sh - 1))] + \
             ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    rest = params['shN'].transpose(1, 2).reshape(n, -1)              # INRIA stores f_rest channel-major
    data = torch.cat([params['means'], torch.zeros(n, 3, device=dev), params['sh0'][:, 0, :], rest, params['opacities'][:, None],
                      params['scales'], F.normalize(params['quats'], dim=-1)], 1).float().cpu().numpy()
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % n + ''.join(f'property float {f}\n' for f in fields) + 'end_header\n'
    with open(out / 'splat.ply', 'wb') as fh:
        fh.write(header.encode('ascii')); fh.write(data.astype('<f4').tobytes())
summary = {'clip': root.name, 'views': len(views), 'resolution': [W, H], 'iters': a.iters, 'gaussians': n,
           'psnr_train_mean': round(float(np.mean(psnrs)), 2), 'psnr_train_min': round(float(np.min(psnrs)), 2),
           'secs': round(time.time() - t0, 1), 'max_mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), 'log': log}
if use_splits:
    summary['splits'] = split_report
if held:
    # After the PLY is saved and inside a try: a slip here must not cost a finished training run. Frames from
    # before the walk can show hands or a machine in another state, so their PSNR is listed apart from the walk's.
    try:
        with torch.no_grad():
            hp = {}
            for v, im in held:
                vm = torch.zeros(1, 4, 4, device=dev)
                vm[0, :3, :3] = torch.tensor(v['R']); vm[0, :3, 3] = torch.tensor(v['t']); vm[0, 3, 3] = 1
                K = torch.tensor([[[v['fx'], 0, v['cx']], [0, v['fy'], v['cy']], [0, 0, 1]]], device=dev, dtype=torch.float32)
                r, _a, _ = rasterization(params['means'], F.normalize(params['quats'], dim=-1), torch.exp(params['scales']),
                                         torch.sigmoid(params['opacities']), colors, vm, K, v['width'], v['height'], sh_degree=a.sh)
                hp[v['name']] = round(-10 * math.log10(float(((r[0].clamp(0, 1) - im.to(dev)) ** 2).mean()) + 1e-12), 2)
        walk_p = [hp[k] for k in split_report['heldout_walk'] if k in hp]
        summary.update({'heldout_views': len(hp), 'psnr_heldout': hp,
                        'psnr_heldout_walk_mean': round(float(np.mean(walk_p)), 2) if walk_p else None,
                        'psnr_heldout_walk_min': round(float(np.min(walk_p)), 2) if walk_p else None})
    except Exception as e:  # noqa: BLE001
        summary['psnr_heldout_error'] = repr(e)
        print(f'WARNING: the held-out PSNR failed ({e!r}); the splat and views.json are complete', file=sys.stderr, flush=True)
(out / 'train_log.json').write_text(json.dumps(summary, indent=1))
print({k: v for k, v in summary.items() if k != 'log'}, flush=True)
