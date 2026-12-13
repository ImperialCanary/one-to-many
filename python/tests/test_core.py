"""Gaussian model, I/O, cameras and the rasterizer (checked against a brute-force compositor)."""
import math

import numpy as np
import pytest
import torch

from cwar.gs.model import GaussianCloud, quat_to_rotmat, rotmat_to_quat
from cwar.gs.raster import RasterConfig, Rasterizer, one_hot_signal
from cwar.io.cameras import Camera, load_cameras, save_cameras
from cwar.io.ply import load_gaussians_ply, save_gaussians_ply
from cwar.io.webfmt import load_cwsplat, save_cwsplat


def random_cloud(rng, n=60, sh_degree=0, spread=0.4):
    means = rng.normal(0, spread, (n, 3))
    q = rng.normal(size=(n, 4))
    scales = np.exp(rng.uniform(np.log(0.02), np.log(0.12), (n, 3)))
    colors = rng.uniform(0, 1, (n, 3))
    g = GaussianCloud.from_points(means, colors, scales, quats=q, opacities=rng.uniform(0.2, 0.95, n),
                                  sh_degree=sh_degree)
    if sh_degree:
        g.sh[:, 1:, :] = rng.normal(0, 0.2, g.sh[:, 1:, :].shape)
    return g


def brute_force(g: GaussianCloud, cam: Camera, cfg: RasterConfig, signal=None):
    """Independent per-pixel reference: same image model, no tiles, float64."""
    H, W = cam.height, cam.width
    Xc = cam.to_camera(g.means)
    cov = g.covariances().astype(np.float64)
    op = g.opacities().astype(np.float64)
    col = g.colors_dc().astype(np.float64)
    R = cam.R
    params = []
    for i in np.argsort(Xc[:, 2], kind="stable"):
        x, y, z = Xc[i]
        if z <= cfg.near:
            continue
        tx = np.clip(x / z, -1.3 * cam.cx / cam.fx, 1.3 * (W - cam.cx) / cam.fx) * z
        ty = np.clip(y / z, -1.3 * cam.cy / cam.fy, 1.3 * (H - cam.cy) / cam.fy) * z
        J = np.array([[cam.fx / z, 0, -cam.fx * tx / z ** 2], [0, cam.fy / z, -cam.fy * ty / z ** 2]])
        c2 = J @ R @ cov[i] @ R.T @ J.T + cfg.blur * np.eye(2)
        det = np.linalg.det(c2)
        mid = 0.5 * (c2[0, 0] + c2[1, 1])
        rad = math.ceil(3 * math.sqrt(mid + math.sqrt(max(0.1, mid * mid - det))))
        mu = np.array([cam.fx * x / z + cam.cx, cam.fy * y / z + cam.cy])
        # Same tile-level culling as the rasterizer: only tiles overlapping the 3-sigma square.
        T = cfg.tile
        ntx, nty = (W + T - 1) // T, (H + T - 1) // T
        t0x = min(max(math.floor((mu[0] - rad) / T), 0), ntx - 1)
        t1x = min(max(math.floor((mu[0] + rad) / T), 0), ntx - 1)
        t0y = min(max(math.floor((mu[1] - rad) / T), 0), nty - 1)
        t1y = min(max(math.floor((mu[1] + rad) / T), 0), nty - 1)
        if not (mu[0] + rad > 0 and mu[0] - rad < W and mu[1] + rad > 0 and mu[1] - rad < H):
            continue
        params.append((i, mu, np.linalg.inv(c2), (t0x * T, (t1x + 1) * T, t0y * T, (t1y + 1) * T)))
    img = np.zeros((H, W, 3))
    acc = np.zeros((H, W))
    wsum = np.zeros(g.n)
    agg = np.zeros((g.n, signal.shape[1])) if signal is not None else None
    for r in range(H):
        for c in range(W):
            p = np.array([c + 0.5, r + 0.5])
            Tr = 1.0
            for i, mu, conic, (x0, x1, y0, y1) in params:
                if not (x0 <= c < x1 and y0 <= r < y1):
                    continue
                d = p - mu
                power = -0.5 * d @ conic @ d
                if power > 0:
                    continue
                a = min(cfg.alpha_max, op[i] * math.exp(power))
                if a < cfg.alpha_min:
                    continue
                if Tr * (1 - a) < cfg.t_min:
                    break
                w = a * Tr
                img[r, c] += w * col[i]
                acc[r, c] += w
                wsum[i] += w
                if agg is not None:
                    agg[i] += w * signal[r * W + c]
                Tr *= 1 - a
    return img, acc, wsum, agg


def test_quaternion_roundtrip(rng):
    q = rng.normal(size=(200, 4))
    R = quat_to_rotmat(q)
    assert np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(R), 1.0)
    q2 = rotmat_to_quat(R)
    assert np.allclose(quat_to_rotmat(q2), R, atol=1e-9)


def test_camera_project_unproject(rng):
    cam = Camera.look_at([1.0, 0.7, 2.0], [0, 0, 0], width=200, height=150, fov_y_deg=50)
    X = rng.normal(0, 0.3, (50, 3))
    uv, z = cam.project(X)
    X2 = cam.unproject(uv, z)
    assert np.allclose(X, X2, atol=1e-9)
    # The target projects to the principal point.
    uv0, z0 = cam.project(np.zeros((1, 3)))
    assert np.allclose(uv0[0], [cam.cx, cam.cy]) and z0[0] > 0
    # y-down convention: a point above the target projects to a smaller v.
    uv_up, _ = cam.project(np.array([[0.0, 0.2, 0.0]]))
    assert uv_up[0, 1] < cam.cy


def test_camera_io(tmp_path):
    cams = [Camera.look_at([0, 0, 3], [0, 0, 0], name="a"), Camera.look_at([3, 1, 0], [0, 0, 0], name="b")]
    save_cameras(tmp_path / "cameras.json", cams)
    back = load_cameras(tmp_path / "cameras.json")
    assert [c.name for c in back] == ["a", "b"]
    assert np.allclose(back[1].w2c, cams[1].w2c)


def test_ply_roundtrip(tmp_path, rng):
    g = random_cloud(rng, 100, sh_degree=2)
    g.extra["gt_part"] = rng.integers(0, 5, g.n).astype(np.int32)
    p = save_gaussians_ply(tmp_path / "s.ply", g)
    h = load_gaussians_ply(p)
    assert h.n == g.n and h.sh_degree == 2
    for name in ("means", "log_scales", "quats", "opacity_logits", "sh"):
        assert np.allclose(getattr(g, name), getattr(h, name)), name
    assert np.array_equal(h.extra["gt_part"], g.extra["gt_part"])


def test_cwsplat_roundtrip(tmp_path, rng):
    g = random_cloud(rng, 80)
    parts = rng.integers(-1, 4, g.n)
    save_cwsplat(tmp_path / "s.cwsplat", g, parts, meta={"k": 1})
    header, arr = load_cwsplat(tmp_path / "s.cwsplat")
    assert header["count"] == g.n and header["meta"] == {"k": 1}
    assert np.allclose(arr["position"], g.means)
    cov = g.covariances()
    assert np.allclose(arr["covariance"][:, 0], cov[:, 0, 0]) and np.allclose(arr["covariance"][:, 4], cov[:, 1, 2])
    assert np.array_equal(arr["part"][:, 0], parts)


@pytest.mark.parametrize("sh_degree", [0])
def test_raster_matches_brute_force(rng, sh_degree):
    g = random_cloud(rng, 70)
    cam = Camera.look_at([0.6, 0.5, 2.2], [0, 0, 0], width=40, height=30, fov_y_deg=45)
    cfg = RasterConfig(chunk=16, budget=4096)  # tiny chunks exercise the batching and carry logic
    ras = Rasterizer(g, device="cpu", config=cfg)
    signal = rng.uniform(0, 1, (cam.height * cam.width, 2))
    out = ras.render(cam, signal=signal)
    img, acc, wsum, agg = brute_force(g, cam, cfg, signal)
    assert np.abs(out.np("color") - img).max() < 1e-4
    assert np.abs(out.np("alpha") - acc).max() < 1e-4
    assert np.abs(out.np("weight_sum") - wsum).max() < 1e-3
    assert np.abs(out.np("agg") - agg).max() < 1e-3
    assert acc.max() > 0.5  # the scene is actually visible


def test_raster_saturated_early_termination(rng):
    # Many opaque Gaussians stacked along the view ray exercise the T < 1e-4 cut-off.
    n = 40
    means = np.zeros((n, 3))
    means[:, 2] = np.linspace(-0.5, 0.5, n)
    g = GaussianCloud.from_points(means, rng.uniform(0, 1, (n, 3)), np.full((n, 3), 0.3), opacities=0.98)
    cam = Camera.look_at([0, 0, 3], [0, 0, 0], width=24, height=24, fov_y_deg=40)
    cfg = RasterConfig(chunk=8, budget=1024)
    out = Rasterizer(g, device="cpu", config=cfg).render(cam)
    img, acc, _, _ = brute_force(g, cam, cfg)
    assert np.abs(out.np("color") - img).max() < 1e-4
    assert np.abs(out.np("alpha") - acc).max() < 1e-4


def test_render_attrs_and_labels(rng):
    g = random_cloud(rng, 50, spread=0.3)
    labels = (g.means[:, 0] > 0).astype(np.int64)
    cam = Camera.look_at([0, 0, 2.5], [0, 0, 0], width=48, height=36, fov_y_deg=45)
    ras = Rasterizer(g, device="cpu")
    lab = ras.render_labels(cam, labels, 2, min_alpha=0.3)
    assert set(np.unique(lab)) <= {-1, 0, 1}
    # Points with x>0 project to the right half (x right in the camera since it looks along -Z).
    left = lab[:, : cam.width // 2]
    right = lab[:, cam.width // 2:]
    assert (right == 1).sum() > (right == 0).sum()
    assert (left == 0).sum() > (left == 1).sum()


def test_one_hot_signal():
    lm = np.array([[0, 1], [2, 2]])
    s = one_hot_signal(lm)
    assert s.shape == (4, 2)
    assert torch.equal(s, torch.tensor([[0, 0], [1, 0], [0, 1], [0, 1]], dtype=torch.float32))


def test_sh_view_dependence(rng):
    g = random_cloud(rng, 30, sh_degree=1)
    cam_a = Camera.look_at([0, 0, 2.5], [0, 0, 0], width=32, height=32)
    cam_b = Camera.look_at([2.5, 0, 0], [0, 0, 0], width=32, height=32)
    ras = Rasterizer(g, device="cpu")
    pa = ras.project(cam_a)
    ca = ras._colors(cam_a, pa.idx)
    cb = ras._colors(cam_b, pa.idx)
    assert not torch.allclose(ca, cb)
    assert g.view_dependence().mean() > 0
