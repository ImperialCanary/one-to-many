"""Turn a walk splat (COLMAP frame) into a cwar instance: metres, +Y up, origin on the table under the
machine, +Z toward the tripod camera (about 20 deg off the machine's front), cropped to the machine.

Usage (from the repo root): prep_instance.py CLIP OUT_DIR --ruler-m 0.32
Reads captures/<CLIP>/work/sfm.json (object frame, table plane, blue-ruler length), work/splat/splat.ply,
views.json and rgb/. Writes OUT_DIR/splat.ply (DC colour only: the transform does not rotate higher SH),
OUT_DIR/train/cameras.json (cw-cameras), OUT_DIR/train/rgb/*.png, OUT_DIR/test/ (every 8th view) and
OUT_DIR/prep.json (the transform, so anything else in the COLMAP frame can be mapped the same way).

--normalise (off by default) then turns the frame about the vertical so that +Z is the machine's front (the
axis of its footprint rectangle closest to the tripod direction) and moves the origin under the footprint's
centre, so that two captures of a machine, and two machines, get comparable frames
(cwar.capture.instance.footprint_frame). The crop is then centred on the machine. prep.json records the fit.
The frame and the crop change, so everything built on the instance must be made again: lifting, names, export,
authored steps, transfers. Write to a new OUT_DIR to keep the old instance; the script warns when it finds
lifted/ from a run it no longer matches.

--yaw DEG turns the instance by DEG degrees about +Y after --normalise (or after the tripod frame without it),
about the origin: positive is counter-clockwise seen from above (cwar.capture.instance.yaw_transform). Use it when
the footprint gave the wrong front: prep.json's "top" block measures how far the top of the machine is turned
(cwar.capture.instance.top_rectangle), and --yaw with that angle squares it. The crop is applied after the turn.
Like --normalise, it changes the frame, so everything built on the instance must be made again.

--splat-dir DIR reads splat.ply, views.json and rgb/ from DIR instead of captures/<CLIP>/work/splat (a splat
trained with held-out views next to the one the saved results were made from).

When views.json has held-out views (train_splat.py --holdout-every / --heldout-frames), train/ holds the
training views, heldout/ the held-out ones (cameras.json and rgb/, same layout and frame as train/), and test/
is a copy of heldout/. Otherwise test/ is every 8th training view, which is not held out, and there is no
heldout/; prep.json says which of the two it is. Images and held-out folders of an earlier run that the new
cameras.json files do not list are removed."""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'python')
from cwar.capture.instance import (compose_instance_transform, normalised_frame, prep_changes,  # noqa: E402
                                   top_rectangle, transform_w2c, views_by_split, yaw_transform)
from cwar.io.cameras import Camera, save_cameras  # noqa: E402
from cwar.io.ply import load_gaussians_ply, save_gaussians_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('clip'); ap.add_argument('out')
ap.add_argument('--ruler-m', type=float, default=0.32, help='length of the blue ruler cluster in metres')
ap.add_argument('--half', type=float, default=0.30, help='crop half-width in metres')
ap.add_argument('--top', type=float, default=0.55, help='crop height above the table in metres')
ap.add_argument('--floor', type=float, default=0.004, help='crop lower bound above the table in metres')
ap.add_argument('--min-opacity', type=float, default=0.02)
ap.add_argument('--normalise', action='store_true', help="+Z = the machine's front, origin under its footprint centre")
ap.add_argument('--footprint-band', type=float, default=0.03,
                help='with --normalise: height above the table ignored by the footprint (ruler, cables), metres')
ap.add_argument('--yaw', type=float, default=0.0,
                help='turn the instance by this many degrees about +Y after --normalise (counter-clockwise seen from above)')
ap.add_argument('--splat-dir', default=None, help='folder with splat.ply, views.json and rgb/ (default: captures/CLIP/work/splat)')
a = ap.parse_args()
take, out = Path('captures') / a.clip, Path(a.out)
splat_dir = Path(a.splat_dir) if a.splat_dir else take / 'work' / 'splat'


def earlier(path):
    """A file an earlier run left in OUT_DIR, or None."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


old_info, old_train = earlier(out / 'prep.json'), earlier(out / 'train' / 'cameras.json')
old_train = [c.get('name') for c in old_train.get('cameras', [])] if isinstance(old_train, dict) else None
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

g = load_gaussians_ply(splat_dir / 'splat.ply')
n0 = g.n
g = g.transformed(T, scale=s)
g.sh = np.ascontiguousarray(g.sh[:, :1, :])
frame = None
F = None  # the turn and shift after the metric transform: the normalised frame, then --yaw
# A yaw would have to rotate the higher SH bands; only the DC colour is kept (line above), and it does not
# depend on direction, so the turn is safe. Keep it that way, or rotate the SH coefficients here.
if a.normalise:
    frame = normalised_frame(g.means, g.opacities(), crop_lo=[-a.half, a.floor, -a.half], crop_hi=[a.half, a.top, a.half],
                             band=a.footprint_band, min_weight=a.min_opacity)
    F = frame.T
if a.yaw:
    F = yaw_transform(a.yaw) if F is None else yaw_transform(a.yaw) @ F
if F is not None:
    g = g.transformed(F)
    T = compose_instance_transform(F, T)
g = g.crop(np.array([-a.half, a.floor, -a.half]), np.array([a.half, a.top, a.half]))
g = g.subset(np.nonzero(g.opacities() >= a.min_opacity)[0])
out.mkdir(parents=True, exist_ok=True)
save_gaussians_ply(out / 'splat.ply', g)

views = json.loads((splat_dir / 'views.json').read_text())
cams = []
for v in views['views']:
    Rc, tc = np.asarray(v['R']), np.asarray(v['t'])
    w2c = np.eye(4); w2c[:3, :3] = Rc @ R.T; w2c[:3, 3] = s * (Rc @ c0 + tc)      # x_cam(m) = s (Rc x + tc)
    if F is not None:
        w2c = transform_w2c(w2c, F)                                                 # the same turn and shift as the splat
    W, H = v['width'], v['height']
    cams.append(Camera(W, H, v['fx'], v['fy'], W / 2.0, H / 2.0, w2c, v['name'] + '.png'))
by_split = views_by_split(views['views'])        # None when no view is held out: older runs, or all of them "train"
if by_split is None:
    sets = (('train', cams), ('test', cams[::8]))
else:
    held = [cams[i] for i in by_split['heldout']]
    sets = (('train', [cams[i] for i in by_split['train']]), ('heldout', held), ('test', held))
for split, sel in sets:
    (out / split / 'rgb').mkdir(parents=True, exist_ok=True)
    save_cameras(out / split / 'cameras.json', sel)
    for c in sel:
        shutil.copy(splat_dir / 'rgb' / c.name, out / split / 'rgb' / c.name)
    # an earlier run with other splits or views left images that this cameras.json does not list
    for old in set((out / split / 'rgb').glob('*.png')) - {out / split / 'rgb' / c.name for c in sel}:
        old.unlink()
stale_heldout = by_split is None and (out / 'heldout').is_dir()
if stale_heldout:
    # Left by a run with held-out views. Its cameras may be in another frame, and test/ is no longer its copy:
    # remove what this script wrote there (and the folders, when nothing else is in them).
    for old in [out / 'heldout' / 'cameras.json', *(out / 'heldout' / 'rgb').glob('*.png')]:
        old.unlink(missing_ok=True)
    for d in (out / 'heldout' / 'rgb', out / 'heldout'):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
centres = np.array([c.camera_center if hasattr(c, 'camera_center') else -c.w2c[:3, :3].T @ c.w2c[:3, 3] for c in cams])
lo, hi = g.bounds()
note = 'x_instance = s * R x_colmap + T[:3,3]; +Y up (table normal), +Z toward the tripod camera, origin on the table under the machine centre'
if frame is not None and frame.diagnostics['hint_yaw_kept']:
    note = ('x_instance = s * R x_colmap + T[:3,3]; +Y up (table normal), +Z toward the tripod camera (the footprint gave no '
            'orientation), origin on the table under the centre of the footprint')
elif frame is not None:
    note = ("x_instance = s * R x_colmap + T[:3,3]; +Y up (table normal), +Z the machine's front (the axis of its footprint "
            'rectangle closest to the tripod camera), origin on the table under the centre of the footprint rectangle')
if a.yaw:
    note += f', then turned {a.yaw:+g} deg about +Y (--yaw: counter-clockwise seen from above)'
info = {'clip': a.clip, 'metres_per_unit': s, 'ruler_units': ruler, 'ruler_m': a.ruler_m, 'T_colmap_to_instance': T.tolist(),
        'note': note,
        'gaussians_before_crop': n0, 'gaussians': g.n, 'bounds_m': [lo.tolist(), hi.tolist()],
        'camera_distance_m': [round(float(np.linalg.norm(c[[0, 2]])), 3) for c in centres[:: max(1, len(centres) // 6)]],
        'camera_height_m': [round(float(c[1]), 3) for c in centres[:: max(1, len(centres) // 6)]], 'views': len(cams)}
info['options'] = {'half': a.half, 'top': a.top, 'floor': a.floor, 'min_opacity': a.min_opacity, 'normalise': a.normalise,
                   'footprint_band': a.footprint_band if a.normalise else None, 'yaw_deg': a.yaw,
                   'splat_dir': splat_dir.as_posix()}
info['normalised'] = None if frame is None else {
    **frame.diagnostics, 'T_unnormalised_to_instance': F.tolist(),
    'note': 'x_instance = T_unnormalised_to_instance x_old, where x_old is the frame this script gives without --normalise'
            + (' (or --yaw); the footprint\'s own turn and shift are T_footprint' if a.yaw else ''),
    **({'T_footprint': frame.T.tolist()} if a.yaw else {})}
info['yaw'] = None if not a.yaw else {
    'deg': a.yaw, 'T': yaw_transform(a.yaw).tolist(),
    'note': 'x_instance = T x_before: a turn about +Y through the origin, after --normalise (counter-clockwise seen from above)'}
top = top_rectangle(g.means, g.opacities())
info['top'] = None if top is None else {
    **top, 'note': 'the rectangle of the top quarter of the machine in plan (cwar.capture.instance.top_rectangle): '
                   'yaw_deg is how far it is turned in this frame, and --yaw with it (added to this run\'s) squares it'}
info['test_is_held_out'] = by_split is not None
info['splits'] = ({'train': len(cams), 'test': len(cams[::8]), 'note': 'test/ is every 8th training view: not held out',
                   'removed_stale_heldout': stale_heldout}
                  if by_split is None else
                  {'train': len(by_split['train']), 'heldout': len(by_split['heldout']), 'test': len(by_split['heldout']),
                   'heldout_names': [c.name for c in held], 'note': 'test/ is a copy of heldout/: views the splat never saw',
                   'train_splat': views.get('splits')})
(out / 'prep.json').write_text(json.dumps(info, indent=1))
print(json.dumps({k: v for k, v in info.items() if k != 'T_colmap_to_instance'}, indent=1))
# warnings last, after the long printout, so that they are what is left on the screen
if frame is not None:
    d = frame.diagnostics
    if d['ambiguous'] or not d['converged'] or d['yaw_trim_spread_deg'] > 4.0:
        print('WARNING: the footprint fit is not reliable (see "normalised" above: ambiguous, not converged, or the trim '
              'levels disagree by more than 4 deg): check the frame by eye', file=sys.stderr)
    if d['detached_share'] > 0.02:
        print(f"WARNING: an object apart from the machine ({d['detached_share']:.0%} of the footprint, {d['detached_at_m']} m "
              'right of / in front of the origin) was left out of the footprint fit. It is inside the crop, so it is in '
              'splat.ply: check the frame by eye, and clear the table for the next capture', file=sys.stderr)
# without --normalise or --yaw, +Z is the tripod direction, which is not meant to be the machine's front
if F is not None and top is not None and abs(top['yaw_deg']) > 4.0:
    print(f"WARNING: the top of the machine ({top['lo_m']:.2f} to {top['hi_m']:.2f} m above the table) is turned "
          f"{top['yaw_deg']:+.2f} deg in this frame (see \"top\" above): check the frame by eye. If the machine's front "
          f"is turned, run again with --yaw {a.yaw + top['yaw_deg']:g}. A round or nearly square top has no meaningful "
          'angle', file=sys.stderr)
if (out / 'lifted').exists():
    why = prep_changes(old_info, old_train, info, [c.name for c in sets[0][1]])
    if why:
        print(f"WARNING: {(out / 'lifted').as_posix()} was built on an earlier run and no longer fits this one: {'; '.join(why)}. "
              'Run the lifting again and everything after it (README steps 3 to 8: lift, name_parts.py, export, '
              'author_steps.py, transfer_demo.py, build_plan.py).', file=sys.stderr)
