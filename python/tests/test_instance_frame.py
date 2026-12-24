"""Instance preparation for real captures: the normalised machine frame and the held-out views (numpy only)."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cwar.capture import instance as inst
from cwar.io.cameras import Camera, load_cameras

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1.0, 0], [-math.sin(a), 0, math.cos(a)]])


def box_surface(rng, n, w, d, h):
    """Points on the four sides and the top of a box standing on the table (y = 0), centred in x and z."""
    p = rng.uniform(-0.5, 0.5, (n, 3)) * [w, h, d] + [0, h / 2, 0]
    face = rng.integers(0, 5, n)
    p[face == 0, 0], p[face == 1, 0] = -w / 2, w / 2
    p[face == 2, 2], p[face == 3, 2] = -d / 2, d / 2
    p[face == 4, 1] = h
    return p


def machine_cloud(seed=0, noise=0.001):
    """A 24 x 30 cm body with a drip tray sticking 10 cm out of its front (+Z), a wand on its right side, a
    ruler lying on the table in front of it and a few floaters. Footprint rectangle: 24 x 40 cm, centre (0, 0.05)."""
    rng = np.random.default_rng(seed)
    body = box_surface(rng, 20000, 0.24, 0.30, 0.32)
    tray = box_surface(rng, 3000, 0.20, 0.10, 0.08) + [0, 0, 0.20]
    wand = np.c_[rng.uniform(0.12, 0.20, 60), rng.uniform(0.10, 0.20, 60), rng.uniform(0.09, 0.10, 60)]
    ruler = np.c_[rng.uniform(-0.16, 0.16, 800), rng.uniform(0.004, 0.012, 800), rng.uniform(-0.015, 0.015, 800)] + [0.05, 0, 0.33]
    floaters = np.c_[rng.uniform(-0.45, 0.45, 60), rng.uniform(0.05, 0.5, 60), rng.uniform(-0.45, 0.45, 60)]
    pts = np.vstack([body, tray, wand, ruler, floaters])
    return pts + rng.normal(scale=noise, size=pts.shape)


CENTRE = np.array([0.0, 0.0, 0.05])  # of the machine's footprint rectangle, in machine_cloud's own frame


def place(pts, yaw_deg, shift):
    return pts @ rot_y(yaw_deg).T + np.asarray(shift, float)


# ----------------------------------------------------------------------------- footprint frame
@pytest.mark.parametrize("yaw,shift", [(20.0, (0.06, 0, -0.04)), (-33.0, (-0.05, 0, 0.08)), (0.0, (0, 0, 0))])
def test_footprint_frame_recovers_yaw_and_centre(yaw, shift):
    P = place(machine_cloud(), yaw, shift)
    fr = inst.footprint_frame(P)
    d = fr.diagnostics
    assert math.degrees(fr.yaw) == pytest.approx(yaw, abs=1.0)
    assert np.allclose(fr.origin, rot_y(yaw) @ CENTRE + shift, atol=0.003)
    assert not d["ambiguous"] and not d["hint_yaw_kept"] and d["reason"] is None
    assert d["width_m"] == pytest.approx(0.24, abs=0.005) and d["depth_m"] == pytest.approx(0.40, abs=0.005)
    assert d["aspect"] == pytest.approx(0.40 / 0.24, abs=0.05) and d["area_contrast"] > 0.3
    assert len(d["yaw_by_trim_deg"]) == len(d["trims"]) == 5 and d["yaw_trim_spread_deg"] < 1.0
    # the transform is rigid, keeps the table plane, and brings the machine back to its own frame
    assert np.allclose(fr.T[:3, :3] @ fr.T[:3, :3].T, np.eye(3), atol=1e-12) and fr.T[1, 3] == pytest.approx(0.0, abs=1e-12)
    back = inst.transform_points(place(machine_cloud(noise=0.0), yaw, shift), fr.T)
    assert np.abs(back - (machine_cloud(noise=0.0) - CENTRE)).max() < 0.006


def test_footprint_frame_ignores_the_ruler_only_through_the_band():
    P = place(machine_cloud(), 10.0, (0.02, 0, 0.01))
    with_band = inst.footprint_frame(P).diagnostics
    without = inst.footprint_frame(P, band=0.0, trim=0.0, cell=None).diagnostics
    assert with_band["depth_m"] < 0.41 < without["depth_m"]  # ruler and floaters stretch the untrimmed rectangle
    assert without["trims"] == [0.0]


def test_a_single_trim_level_can_be_asked_for():
    """The wand holds 0.25% of the points: a 1% trim drops it, no trim keeps it."""
    P = machine_cloud(noise=0.0)[:23060]  # body, tray and wand: no ruler, no floaters
    assert inst.footprint_frame(P, trim=0.01).diagnostics["width_m"] == pytest.approx(0.24, abs=0.003)
    assert inst.footprint_frame(P, trim=0.0, cell=None).diagnostics["width_m"] > 0.30
    with pytest.raises(ValueError, match="trim"):
        inst.footprint_frame(P, trim=0.4)


@pytest.mark.parametrize("hint_off", [-40.0, -25.0, -5.0, 15.0, 40.0])
def test_front_stays_on_the_hint_side(hint_off):
    """The tripod stood `hint_off` degrees off the machine's front: the front found is still the true front."""
    P = place(machine_cloud(), 0.0, (0.03, 0, 0.02))
    fr = inst.footprint_frame(P, front_hint=rot_y(hint_off) @ np.array([0, 0, 1.0]))
    assert not fr.diagnostics["ambiguous"]
    front = fr.T[2, :3]
    assert math.degrees(math.acos(np.clip(front @ np.array([0, 0, 1.0]), -1, 1))) < 1.0
    assert math.degrees(fr.yaw) == pytest.approx(-hint_off, abs=1.0)


def test_weights_downweight_a_cloud_of_faint_floaters():
    rng = np.random.default_rng(3)
    P = place(machine_cloud(), 12.0, (0, 0, 0))
    haze = np.c_[rng.uniform(0.15, 0.30, 4000), rng.uniform(0.05, 0.4, 4000), rng.uniform(-0.3, 0.3, 4000)]
    pts = np.vstack([P, haze])
    w = np.r_[np.full(len(P), 0.9), np.full(len(haze), 0.01)]
    fr = inst.footprint_frame(pts, w)
    assert math.degrees(fr.yaw) == pytest.approx(12.0, abs=1.0) and fr.diagnostics["width_m"] == pytest.approx(0.24, abs=0.01)
    cut = inst.footprint_frame(pts, w, min_weight=0.02)
    assert cut.diagnostics["points_used"] <= len(P)
    assert inst.footprint_frame(pts).diagnostics["width_m"] > 0.30  # unweighted, the haze widens the rectangle


def test_cylinder_is_ambiguous_and_keeps_the_hint():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 2 * math.pi, 20000)
    cyl = np.c_[0.12 * np.cos(a), rng.uniform(0, 0.3, 20000), 0.12 * np.sin(a)] + rng.normal(scale=0.001, size=(20000, 3))
    fr = inst.footprint_frame(place(cyl, 37.0, (0.04, 0, -0.07)))
    d = fr.diagnostics
    assert d["ambiguous"] and d["hint_yaw_kept"] and "round" in d["reason"]
    assert fr.yaw == 0.0 and np.allclose(fr.T[:3, :3], np.eye(3))
    assert np.allclose(fr.origin, [0.04, 0, -0.07], atol=0.003)  # the origin still moves under the centre
    hint = rot_y(25.0) @ np.array([0, 0, 1.0])
    assert np.allclose(inst.footprint_frame(cyl, front_hint=hint).T[2, :3], hint, atol=1e-9)


def test_square_with_the_hint_on_its_diagonal_is_ambiguous():
    rng = np.random.default_rng(2)
    sq = box_surface(rng, 20000, 0.25, 0.25, 0.3) + rng.normal(scale=0.001, size=(20000, 3))
    on_diagonal = inst.footprint_frame(place(sq, 44.0, (0, 0, 0)))
    assert on_diagonal.diagnostics["ambiguous"] and "diagonal" in on_diagonal.diagnostics["reason"] and on_diagonal.yaw == 0.0
    clear = inst.footprint_frame(place(sq, 30.0, (0, 0, 0)))
    assert not clear.diagnostics["ambiguous"] and math.degrees(clear.yaw) == pytest.approx(30.0, abs=1.0)


def test_too_few_points_is_a_clear_error():
    with pytest.raises(ValueError, match="above the table"):
        inst.footprint_frame(np.zeros((500, 3)))
    with pytest.raises(ValueError, match="parallel to up"):
        inst.footprint_frame(machine_cloud(), front_hint=(0, 1, 0))


def filled_box(rng, n, w, d, h=0.3):
    """Points all through a box standing on the table: a footprint that is filled, not an outline."""
    return rng.uniform(-0.5, 0.5, (n, 3)) * [w, h, d] + [0, h / 2, 0]


def ring_wall(rng, n, radius, x, z, h):
    """The wall of a cup or a jug standing on the table at (x, z)."""
    a = rng.uniform(0, 2 * math.pi, n)
    return np.c_[radius * np.cos(a) + x, rng.uniform(0.0, h, n), radius * np.sin(a) + z]


@pytest.mark.parametrize("yaw", [-31.0, -8.0, 3.0, 17.0, 38.0])
def test_filled_footprint_has_no_yaw_bias(yaw):
    """Trimming afresh at every angle gives a filled footprint two area minima, 1-2 deg either side of the true
    angle; taking the minimum itself was off by up to 1.6 deg with a random sign. The basin's centre is not."""
    rng = np.random.default_rng(int(abs(yaw)))
    P = place(filled_box(rng, 60000, 0.24, 0.40), yaw, (0.02, 0, -0.03))
    fr = inst.footprint_frame(P)
    assert math.degrees(fr.yaw) == pytest.approx(yaw, abs=0.5) and not fr.diagnostics["ambiguous"]
    assert np.allclose(fr.origin, [0.02, 0, -0.03], atol=0.003)


def test_basin_centre_is_between_two_minima():
    k = np.arange(-30, 31)
    two_wells = np.minimum((k - 8.0) ** 2, (k + 8.0) ** 2) / 6400.0 + 1.0  # minima at -8 and 8, a ridge of 1% between
    assert abs(inst._basin_centre(k, two_wells, 0.02)) < 1e-9
    assert inst._basin_centre(k, two_wells, 0.002) == pytest.approx(-8.0, abs=1e-9)  # a level below the ridge: one well
    one_well = np.abs(k - 3.4) / 50.0 + 1.0
    assert inst._basin_centre(k, one_well, 0.02) == pytest.approx(3.4, abs=0.2)
    assert inst._basin_centre(k + 100, one_well, 0.02) == pytest.approx(103.4, abs=0.2)


@pytest.mark.parametrize("share,floaters", [(0.012, 0), (0.035, 0), (0.08, 0), (0.08, 2000)])
def test_an_object_beside_the_machine_does_not_move_the_frame(share, floaters):
    """A cup 6 cm from the machine. Holding more than the trim (3%), it used to drag the centre by centimetres."""
    rng = np.random.default_rng(4)
    base = machine_cloud()
    n_cup = int(share * len(base))
    cup = ring_wall(rng, n_cup, 0.045, 0.12 + 0.06 + 0.045, 0.0, 0.10) + rng.normal(scale=0.001, size=(n_cup, 3))
    haze = np.c_[rng.uniform(-0.3, 0.3, floaters), rng.uniform(0.03, 0.5, floaters), rng.uniform(-0.3, 0.3, floaters)]
    fr = inst.footprint_frame(place(np.vstack([base, cup, haze]), 20.0, (0.03, 0, -0.02)))
    d = fr.diagnostics
    assert math.degrees(fr.yaw) == pytest.approx(20.0, abs=1.0) and not d["ambiguous"]
    assert np.allclose(fr.origin, rot_y(20.0) @ CENTRE + [0.03, 0, -0.02], atol=0.003)
    assert d["width_m"] == pytest.approx(0.24, abs=0.005) and d["depth_m"] == pytest.approx(0.40, abs=0.005)
    # the cup is reported: its share of the points above the band, and where it stands in the new frame
    assert d["detached_share"] == pytest.approx(0.7 * n_cup / (len(base) - 800 + 0.7 * n_cup), rel=0.15)
    assert d["dropped_share"] >= d["detached_share"] and d["objects"] >= 2 and d["cell_m"] == 0.01
    assert np.allclose(d["detached_at_m"], [0.225, -0.05], atol=0.01)
    json.dumps(d)
    everything = inst.footprint_frame(place(np.vstack([base, cup, haze]), 20.0, (0.03, 0, -0.02)), cell=None)
    assert everything.diagnostics["detached_share"] == 0.0 and everything.diagnostics["objects"] is None
    if share > 0.03 and not floaters:  # without the filter the frame goes with the cup
        assert np.linalg.norm(everything.origin - fr.origin) > 0.01


def test_two_captures_with_the_cup_moved_end_in_the_same_frame():
    rng = np.random.default_rng(6)
    base = machine_cloud(noise=0.0)
    box = dict(crop_lo=[-0.30, 0.004, -0.30], crop_hi=[0.30, 0.55, 0.30])
    a = place(np.vstack([base, ring_wall(rng, 1500, 0.045, 0.23, 0.0, 0.10)]), 15.0, (0.03, 0, -0.02))
    b = place(np.vstack([base, ring_wall(rng, 1500, 0.045, -0.22, 0.15, 0.10)]), -25.0, (-0.04, 0, 0.05))
    fa, fb = inst.normalised_frame(a, **box), inst.normalised_frame(b, **box)
    assert fa.diagnostics["detached_share"] > 0.03 and fb.diagnostics["detached_share"] > 0.03
    assert all("detached_share" in f for f in fa.diagnostics["fits"])
    in_a = inst.transform_points(place(base, 15.0, (0.03, 0, -0.02)), fa.T)
    in_b = inst.transform_points(place(base, -25.0, (-0.04, 0, 0.05)), fb.T)
    assert np.abs(in_a - in_b).max() < 0.003


def test_main_component_keeps_what_the_object_encloses_and_drops_what_stands_apart():
    rng = np.random.default_rng(8)
    wall = box_surface(rng, 8000, 0.30, 0.20, 0.3)[:, [0, 2]]
    wall = wall[(np.abs(wall[:, 0]) > 0.149) | (np.abs(wall[:, 1]) > 0.099)]   # the four walls only: an outline
    inside = rng.uniform(-0.1, 0.1, (40, 2)) * [1.0, 0.5]                        # thin, like a machine's top
    apart = rng.normal(scale=0.01, size=(600, 2)) + [0.30, 0.0]                  # 14 cm from the right wall
    lone = np.array([[0.22, 0.05], [-0.3, -0.25], [0.0, 0.4]])                   # floaters, one of them in the gap
    ab = np.vstack([wall, inside, apart, lone])
    keep, rep = inst.main_component(ab)
    n = len(wall)
    assert keep[:n].all() and keep[n:n + 40].all() and not keep[n + 40:].any()
    assert rep["objects"] == 2 and rep["detached_share"] == pytest.approx(600 / len(ab), abs=0.002)
    assert np.allclose(rep["detached_at"], [0.30, 0.0], atol=0.005)
    assert rep["dropped_share"] == pytest.approx(603 / len(ab), abs=1e-3)
    # weights decide which object is the machine
    w = np.r_[np.full(n + 40, 0.05), np.full(600, 1.0), np.full(3, 0.05)]
    keep_w, rep_w = inst.main_component(ab, w)
    assert keep_w[n + 40:n + 640].all() and not keep_w[:n].any()
    assert rep_w["detached_share"] == pytest.approx(0.05 * n / w.sum(), abs=0.01) and rep_w["detached_share"] > 0.3
    # ... and a wall as faint as haze next to it is not an object at all
    faint = inst.main_component(ab, np.r_[np.full(n + 40, 0.005), np.full(600, 1.0), np.full(3, 0.005)])[1]
    assert faint["objects"] == 1 and faint["detached_share"] == 0.0 and faint["dropped_share"] > 0.03
    # an object closer than the joining distance is one with the machine: the limit of this filter
    touching = np.vstack([wall, rng.normal(scale=0.01, size=(600, 2)) + [0.18, 0.0]])
    keep_t, rep_t = inst.main_component(touching)
    assert keep_t.all() and rep_t["objects"] == 1 and rep_t["detached_share"] == 0.0 and rep_t["detached_at"] is None
    # a sparse cloud gets a coarser grid instead of falling apart
    few = ab[rng.choice(n, 150, replace=False)]
    keep_f, rep_f = inst.main_component(few)
    assert keep_f.all() and rep_f["cell_m"] > 0.01
    lab = inst._components(np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 0, 0]], bool))
    assert lab[0, 0] == lab[1, 1] != 0 and lab[0, 3] == lab[1, 3] != lab[0, 0] and lab[0, 1] == 0
    assert len(set(inst._components(np.eye(3, dtype=bool), diagonal=False)[np.eye(3, dtype=bool)])) == 3


def test_octagon_has_no_single_best_angle():
    """Two rectangles 45 deg apart fit an octagon equally well: the area contrast is fine, the choice is not."""
    rng = np.random.default_rng(9)
    side = rng.integers(0, 8, 24000)
    along = rng.uniform(-1, 1, 24000) * 0.12 * math.tan(math.pi / 8)
    ang = side * math.pi / 4
    octagon = np.c_[0.12 * np.cos(ang) - along * np.sin(ang), rng.uniform(0, 0.3, 24000), 0.12 * np.sin(ang) + along * np.cos(ang)]
    fr = inst.footprint_frame(place(octagon + rng.normal(scale=0.001, size=octagon.shape), 10.0, (0.02, 0, 0.01)))
    d = fr.diagnostics
    assert d["area_contrast"] > 0.08 and d["near_min_spread_deg"] > 40
    assert d["ambiguous"] and d["hint_yaw_kept"] and "no single best angle" in d["reason"] and fr.yaw == 0.0
    assert np.allclose(fr.origin, [0.02, 0, 0.01], atol=0.003)


def test_table_height_and_max_height():
    rng = np.random.default_rng(10)
    P = place(machine_cloud(), 20.0, (0.03, 0, -0.02))
    ref = inst.footprint_frame(P)
    raised = inst.footprint_frame(P + [0, 0.5, 0], table_height=0.5)   # the table plane is not at height 0
    assert np.allclose(raised.origin, ref.origin + [0, 0.5, 0], atol=1e-9) and raised.yaw == pytest.approx(ref.yaw, abs=1e-9)
    assert np.allclose(inst.transform_points(P + [0, 0.5, 0], raised.T), inst.transform_points(P, ref.T), atol=1e-9)
    assert raised.diagnostics["depth_m"] == ref.diagnostics["depth_m"]  # the ruler is still under the band
    # a shelf above the machine, wider than it: only max_height keeps it out of the footprint
    shelf = np.c_[rng.uniform(-0.28, 0.28, 6000), rng.uniform(0.45, 0.47, 6000), rng.uniform(-0.10, 0.10, 6000)]
    both = np.vstack([P, shelf])
    assert inst.footprint_frame(both).diagnostics["width_m"] > 0.30
    capped = inst.footprint_frame(both, max_height=0.40)
    assert capped.diagnostics["width_m"] == pytest.approx(0.24, abs=0.005) and np.allclose(capped.origin, ref.origin, atol=0.002)
    assert capped.diagnostics["points_above_band"] == int(((P[:, 1] > 0.03) & (P[:, 1] <= 0.40)).sum())


def test_any_up_and_hint_give_the_same_machine_frame():
    """The scene in an arbitrary world frame (up and the tripod direction are whatever they are there)."""
    rng = np.random.default_rng(12)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Q *= np.sign(np.linalg.det(Q))
    shift = rng.normal(size=3)
    P = place(machine_cloud(), 20.0, (0.03, 0, -0.02))
    world = P @ Q.T + shift
    up, hint = Q @ [0, 1.0, 0], Q @ [0, 0.3, 1.0]                       # the hint need not be horizontal
    ref = inst.footprint_frame(P)
    fr = inst.footprint_frame(world, front_hint=hint, up=up, table_height=float(shift @ up))
    assert fr.yaw == pytest.approx(ref.yaw, abs=1e-6)
    assert np.allclose(inst.transform_points(world, fr.T), inst.transform_points(P, ref.T), atol=1e-6)
    assert np.allclose(fr.origin, Q @ ref.origin + shift, atol=1e-6)
    # normalised_frame: the table is at height 0 there, so the world only turns
    box = dict(crop_lo=[-0.30, 0.004, -0.30], crop_hi=[0.30, 0.55, 0.30])
    ref_n = inst.normalised_frame(P, **box)
    fr_n = inst.normalised_frame(P @ Q.T, front_hint=hint, up=up, **box)
    assert np.allclose(inst.transform_points(P @ Q.T, fr_n.T), inst.transform_points(P, ref_n.T), atol=1e-6)
    assert fr_n.diagnostics["yaw_deg"] == pytest.approx(ref_n.diagnostics["yaw_deg"], abs=1e-3)
    assert np.allclose(fr_n.diagnostics["shift_m"], ref_n.diagnostics["shift_m"], atol=1e-4)
    with pytest.raises(ValueError, match="height 0"):
        inst.normalised_frame(P, table_height=0.1, **box)


# ----------------------------------------------------------------------------- cameras
def ring_cameras(n=8, radius=0.9, height=0.35, target=(0.0, 0.15, 0.0)):
    return [Camera.look_at([radius * math.sin(2 * math.pi * i / n), height, radius * math.cos(2 * math.pi * i / n)], target,
                           width=270, height=480, fov_y_deg=45.0, name=f"{i:05d}.png") for i in range(n)]


def test_transform_keeps_every_projection():
    P = place(machine_cloud(), 20.0, (0.06, 0, -0.04))
    fr = inst.footprint_frame(P)
    cams = ring_cameras()
    moved = inst.transform_cameras(cams, fr.T)
    P2 = inst.transform_points(P, fr.T)
    assert abs(math.degrees(fr.yaw)) > 10  # the transform is not trivial
    for c, c2 in zip(cams, moved):
        uv, z = c.project(P)
        uv2, z2 = c2.project(P2)
        assert np.abs(uv - uv2).max() < 1e-6 and np.abs(z - z2).max() < 1e-9
        assert (c2.name, c2.fx, c2.cx, c2.width) == (c.name, c.fx, c.cx, c.width)
        assert np.allclose(c2.center, inst.transform_points(c.center, fr.T)[0])
    assert np.allclose(cams[0].w2c, ring_cameras()[0].w2c)  # the input cameras are not modified
    with pytest.raises(ValueError, match="rigid"):
        inst.transform_w2c(np.eye(4), np.diag([2.0, 2.0, 2.0, 1.0]))


def test_composed_transform_matches_how_prep_instance_builds_cameras():
    """COLMAP frame -> metric instance frame (scale kept outside the matrix) -> normalised frame."""
    rng = np.random.default_rng(7)
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R *= np.sign(np.linalg.det(R))
    s, c0 = 0.37, rng.normal(size=3)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -s * R @ c0                        # prep.json: x_instance = s * R x_colmap + T[:3,3]
    P_inst = place(machine_cloud(), -18.0, (0.03, 0, 0.05))
    X_colmap = (P_inst / s) @ R + c0
    fr = inst.footprint_frame(P_inst)
    T2 = inst.compose_instance_transform(fr.T, T)
    assert np.allclose(s * X_colmap @ T2[:3, :3].T + T2[:3, 3], inst.transform_points(P_inst, fr.T), atol=1e-9)
    for cam in ring_cameras(4):
        Rc, tc = cam.R @ R, cam.t / s - cam.R @ R @ c0          # the same camera as COLMAP stores it
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = Rc @ R.T, s * (Rc @ c0 + tc)  # prep_instance.py
        assert np.allclose(w2c, cam.w2c, atol=1e-9)
        cam2 = Camera(cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, inst.transform_w2c(w2c, fr.T))
        uv, _ = cam.project(P_inst)
        uv2, _ = cam2.project(s * X_colmap @ T2[:3, :3].T + T2[:3, 3])
        assert np.abs(uv - uv2).max() < 1e-6


# ----------------------------------------------------------------------------- two captures, one frame
def test_two_captures_end_in_the_same_frame():
    base = machine_cloud(noise=0.0)
    a = place(base, 15.0, (0.05, 0, -0.03))
    b = place(base, -25.0, (-0.04, 0, 0.06))
    fa, fb = inst.footprint_frame(a), inst.footprint_frame(b)
    assert np.abs(inst.transform_points(a, fa.T) - inst.transform_points(b, fb.T)).max() < 0.003
    assert np.allclose(fa.T @ np.r_[rot_y(15.0) @ CENTRE + [0.05, 0, -0.03], 1], [0, 0, 0, 1], atol=0.003)


def test_normalised_frame_recentres_the_crop():
    """The first crop box is centred where the cameras looked. Here that is 12 cm off the machine, so the box
    cuts the tray off in one capture; cropping again in the fitted frame must give both captures one frame."""
    base = machine_cloud(noise=0.0)
    box = dict(crop_lo=[-0.30, 0.004, -0.30], crop_hi=[0.30, 0.55, 0.30])
    a = place(base, 18.0, (0.02, 0, 0.12))
    b = place(base, -22.0, (-0.06, 0, -0.05))
    first = np.all((a >= box["crop_lo"]) & (a <= box["crop_hi"]), axis=1)
    assert inst.footprint_frame(a[first]).diagnostics["depth_m"] < 0.37  # a single fit sees a clipped machine
    fa, fb = inst.normalised_frame(a, **box), inst.normalised_frame(b, **box)
    for fr, yaw in ((fa, 18.0), (fb, -22.0)):
        d = fr.diagnostics
        assert d["converged"] and not d["ambiguous"] and not d["hint_yaw_kept"]
        assert len(d["fits"]) >= 2 and not d["fits"][-1]["applied"] and all(f["applied"] for f in d["fits"][:-1])
        assert d["yaw_deg"] == pytest.approx(yaw, abs=1.0) and math.degrees(fr.yaw) == pytest.approx(yaw, abs=1.0)
        assert d["depth_m"] == pytest.approx(0.40, abs=0.005)
        json.dumps(d)  # goes into prep.json
    refit = fa.diagnostics["fits"][1]  # the second crop took the tray back in, and that fit moved the frame
    assert refit["crop_changed"] > 0.02 and refit["applied"] and refit["shift_m"] > 0.01
    assert np.abs(inst.transform_points(a, fa.T) - inst.transform_points(b, fb.T)).max() < 0.003
    assert np.allclose(fa.origin, rot_y(18.0) @ CENTRE + [0.02, 0, 0.12], atol=0.003)
    again = inst.normalised_frame(inst.transform_points(a, fa.T), **box)  # already normalised: nothing left to do
    assert abs(again.diagnostics["yaw_deg"]) < 0.5 and np.linalg.norm(again.origin) < 0.002 and len(again.diagnostics["fits"]) == 2


def test_procedural_espresso_machine_gets_one_frame_from_two_captures():
    """The repo's procedural espresso machine (body, tray, portafilter, wand, tank; front +Z), reconstructed
    twice: another 70% of its Gaussians, 2 mm of noise, other floaters, another tripod direction and centre."""
    from cwar.synth.categories import make_object

    g = make_object("espresso", "ref", seed=0, reference=True, detail=0.4).to_gaussians(np.random.default_rng(0))
    P = g.means.astype(np.float64)
    P -= [0, P[:, 1].min(), 0]
    box = dict(crop_lo=[-0.35, 0.004, -0.35], crop_hi=[0.35, 0.6, 0.35])
    normalised = []
    for k, (yaw, shift) in enumerate(((22.0, (0.04, 0, -0.05)), (-31.0, (-0.05, 0, 0.03)))):
        rng = np.random.default_rng(k)
        sel = rng.random(len(P)) < 0.7
        floaters = np.c_[rng.uniform(-0.3, 0.3, 100), rng.uniform(0.03, 0.5, 100), rng.uniform(-0.3, 0.3, 100)]
        seen = np.vstack([P[sel] + rng.normal(scale=0.002, size=(int(sel.sum()), 3)), floaters])
        fr = inst.normalised_frame(place(seen, yaw, shift), np.r_[g.opacities()[sel], np.full(100, 0.3)], **box)
        assert fr.diagnostics["converged"] and not fr.diagnostics["ambiguous"]
        assert fr.diagnostics["yaw_deg"] == pytest.approx(yaw, abs=2.0)   # the object's own front, within 2 deg
        normalised.append(inst.transform_points(place(P, yaw, shift), fr.T))
    assert np.abs(normalised[0] - normalised[1]).max() < 0.006


# ----------------------------------------------------------------------------- held-out views
def take(n_tripod=20, n_walk=40, fps=60.0):
    """Frame stems of a take: tripod frames every half second, then the walk."""
    idx = [15 + 30 * i for i in range(n_tripod + n_walk)]
    return [f"{i:05d}" for i in idx], [i / fps for i in idx], idx[n_tripod] / fps


def test_choose_splits_without_options_is_the_walk():
    names, times, walk_from = take()
    splits, report = inst.choose_splits(names, times, walk_from)
    assert list(splits) == names[20:] and set(splits.values()) == {"train"}
    assert report["train"] == 40 and report["heldout"] == 0 and report["walk_views"] == 40


def test_choose_splits_holds_out_every_nth_walk_view_and_listed_frames():
    names, times, walk_from = take()
    tripod = [names[1], names[18]]
    splits, report = inst.choose_splits(names, times, walk_from, holdout_every=8, heldout_names=tripod + [names[25] + ".png"])
    walk = names[20:]
    assert report["heldout_walk"] == walk[4::8] and len(report["heldout_walk"]) == 5
    assert np.all(np.diff([walk.index(n) for n in report["heldout_walk"]]) == 8)  # spread evenly
    assert splits[walk[0]] == splits[walk[-1]] == "train"
    assert all(splits[n] == "heldout" for n in tripod + [names[25]] + walk[4::8])
    assert report["heldout_listed"] == [names[1], names[18], names[25]] and report["heldout_listed_before_walk"] == 2
    # nothing before the walk trains the splat, and unlisted tripod frames are in neither split
    assert all(times[names.index(n)] >= walk_from for n, s in splits.items() if s == "train")
    assert names[0] not in splits and names[19] not in splits
    assert report["train"] == 40 - 5 - 1 and report["heldout"] == 8 == sum(s == "heldout" for s in splits.values())
    json.dumps(report)


def test_choose_splits_is_deterministic_and_order_independent():
    names, times, walk_from = take()
    kw = dict(holdout_every=6, heldout_names=f"{names[3]}, {names[7]}")
    first = inst.choose_splits(names, times, walk_from, **kw)
    assert first == inst.choose_splits(names, times, walk_from, **kw)
    order = np.random.default_rng(0).permutation(len(names))
    shuffled, _ = inst.choose_splits([names[i] for i in order], [times[i] for i in order], walk_from, **kw)
    assert shuffled == first[0]
    indexed, _ = inst.choose_splits(names, [int(n) for n in names], walk_from * 60.0, **kw)  # frame indices as times
    assert indexed == first[0]


def test_choose_splits_keeps_label_frames_in_training():
    names, times, walk_from = take()
    walk = names[20:]
    splits, report = inst.choose_splits(names, times, walk_from, holdout_every=8, keep_names=[walk[12], walk[13]])
    assert splits[walk[12]] == "train" and report["kept_in_train"] == [walk[12]]
    assert report["heldout_walk"] == [walk[4], walk[20], walk[28], walk[36]]


def test_choose_splits_rejects_bad_input():
    names, times, walk_from = take()
    with pytest.raises(ValueError, match="99999.*not registered"):
        inst.choose_splits(names, times, walk_from, heldout_names=["99999", names[2]])
    with pytest.raises(ValueError, match="not registered"):
        inst.choose_splits(names, times, walk_from, keep_names="12345")
    with pytest.raises(ValueError, match="both"):
        inst.choose_splits(names, times, walk_from, heldout_names=[names[30]], keep_names=[names[30]])
    with pytest.raises(ValueError, match="before the walk"):
        inst.choose_splits(names, times, walk_from, keep_names=[names[2]])
    with pytest.raises(ValueError, match="at least 2"):
        inst.choose_splits(names, times, walk_from, holdout_every=1)
    with pytest.raises(ValueError, match="no training views"):
        inst.choose_splits(names, times, times[-1] + 1.0)
    with pytest.raises(ValueError, match="not unique"):
        inst.choose_splits(names + [names[0] + ".jpg"], times + [0.0], walk_from)


def test_views_by_split_reads_old_and_new_views_json():
    assert inst.views_by_split([{"name": "a"}, {"name": "b"}]) is None
    views = [{"name": "a", "split": "train"}, {"name": "b", "split": "heldout"}, {"name": "c", "split": "train"}]
    assert inst.views_by_split(views) == {"train": [0, 2], "heldout": [1]}
    assert inst.views_by_split([{"name": "a"}, {"name": "b", "split": "heldout"}]) == {"train": [0], "heldout": [1]}
    # splits without a single held-out view are no splits: an empty heldout/ must not pass for a test set
    assert inst.views_by_split([{"name": "a", "split": "train"}, {"name": "b", "split": "train"}]) is None
    with pytest.raises(ValueError, match="unknown split"):
        inst.views_by_split([{"name": "a", "split": "test"}])


def test_train_splat_flags_without_any_give_the_walk_untagged():
    names, _, walk_from = take()                      # stems are frame numbers at 60 fps
    splits, report = inst.splits_from_flags(names, 60.0, walk_from)
    assert report is None and list(splits) == names[20:] and set(splits.values()) == {"train"}
    # exactly the frames the script used before the flags existed
    assert list(splits) == [n for n in names if not int(n) / 60.0 < walk_from]
    assert inst.views_by_split([{"name": n} for n in splits]) is None
    assert inst.splits_from_flags(names, 60.0, walk_from, 0, "", " , ") == (splits, None)


def test_train_splat_flags_tag_every_view_and_keep_held_out_views_from_training():
    names, _, walk_from = take()
    walk = names[20:]
    splits, report = inst.splits_from_flags(names, 60.0, walk_from, 8, f"{names[1]}, {names[18]}.jpg", walk[12])
    # as train_splat.py does it: one view per frame in `splits`, tagged, then split by views_by_split
    views = [{"name": n, "split": splits[n]} for n in names if n in splits]
    by = inst.views_by_split(views)
    held = [views[i]["name"] for i in by["heldout"]]
    train = [views[i]["name"] for i in by["train"]]
    assert held == [names[1], names[18], walk[4], walk[20], walk[28], walk[36]]
    assert train == [n for n in walk if n not in held] and walk[12] in train and len(train) == 36
    assert report["heldout"] == len(held) and report["train"] == len(train) and report["kept_in_train"] == [walk[12]]
    assert report["heldout_walk"] == [walk[4], walk[20], walk[28], walk[36]]
    only_listed, rep = inst.splits_from_flags(names, 60.0, walk_from, 0, [names[3]])
    assert rep["heldout"] == 1 and only_listed[names[3]] == "heldout" and sum(v == "train" for v in only_listed.values()) == 40


def test_train_splat_flags_that_hold_out_nothing_are_refused():
    names, _, walk_from = take()
    walk = names[20:]
    with pytest.raises(ValueError, match="--train-frames only spares"):
        inst.splits_from_flags(names, 60.0, walk_from, train_frames=walk[3])
    with pytest.raises(ValueError, match="--train-frames only spares"):
        inst.splits_from_flags(names, 60.0, walk_from, heldout_frames=names[2], train_frames=walk[3])
    with pytest.raises(ValueError, match="holds out nothing: the walk has 40 views"):
        inst.splits_from_flags(names, 60.0, walk_from, 100)
    with pytest.raises(ValueError, match="holds out nothing.*--train-frames"):
        inst.splits_from_flags(names, 60.0, walk_from, 30, train_frames=walk[15])
    with pytest.raises(ValueError, match="--holdout-every must be"):
        inst.splits_from_flags(names, 60.0, walk_from, -8)
    with pytest.raises(ValueError, match="at least 2"):
        inst.splits_from_flags(names, 60.0, walk_from, 1)
    with pytest.raises(ValueError, match="not registered"):
        inst.splits_from_flags(names, 60.0, walk_from, 8, "99999")
    with pytest.raises(ValueError, match="frame numbers"):
        inst.splits_from_flags(["a", "b"], 60.0, 0.0)


def test_prep_changes_names_what_makes_lifted_parts_stale():
    old = {"T_colmap_to_instance": np.eye(4).tolist(), "metres_per_unit": 0.4, "gaussians": 1000}
    names = ["00000.png", "00001.png", "00002.png"]
    assert inst.prep_changes(old, names, dict(old), list(names)) == []
    T = np.eye(4)
    T[0, 3] = 0.01
    assert "frame changed" in inst.prep_changes(old, names, {**old, "T_colmap_to_instance": T.tolist()}, names)[0]
    assert "frame changed" in inst.prep_changes(old, names, {**old, "metres_per_unit": 0.41}, names)[0]
    assert "1200 Gaussians, not 1000" in inst.prep_changes(old, names, {**old, "gaussians": 1200}, names)[0]
    why = inst.prep_changes(old, names, old, names[:2])
    assert len(why) == 1 and "3 before, 2 now, 1 no longer in train/" in why[0]
    assert len(inst.prep_changes(old, names, {**old, "T_colmap_to_instance": T.tolist(), "gaussians": 5}, names[1:])) == 3
    assert "no earlier prep.json" in inst.prep_changes(None, None, old, names)[0]
    assert "no earlier prep.json" in inst.prep_changes(old, None, old, names)[0]
    assert "frame changed" in inst.prep_changes({"gaussians": 1000}, names, old, names)[0]   # an unreadable old file


# ----------------------------------------------------------------------------- prep_instance.py end to end
def fake_capture(root: Path, splits: dict[str, str] | None = None, extra: np.ndarray | None = None) -> dict:
    """A capture folder as prep_instance.py reads it: a splat of machine_cloud in an arbitrary COLMAP frame,
    with the machine turned 20 deg from the tripod direction and 5 cm off the point the cameras looked at."""
    from PIL import Image

    from cwar.gs.model import GaussianCloud
    from cwar.io.ply import save_gaussians_ply

    rng = np.random.default_rng(11)
    P_inst = place(machine_cloud() if extra is None else np.vstack([machine_cloud(), extra]), 20.0, (0.05, 0, -0.03))
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R *= np.sign(np.linalg.det(R))                                # rows: e2, up, e1
    s, c0 = 0.4, rng.normal(size=3)
    X = (P_inst / s) @ R + c0
    work = root / "captures" / "FAKE" / "work"
    (work / "splat" / "rgb").mkdir(parents=True)
    n = len(X)
    cloud = GaussianCloud(X, np.full((n, 3), math.log(0.004 / s)), np.tile([1.0, 0, 0, 0], (n, 1)), np.full(n, 3.0),
                          rng.normal(scale=0.2, size=(n, 4, 3)))
    save_gaussians_ply(work / "splat" / "splat.ply", cloud)
    (work / "sfm.json").write_text(json.dumps({
        "object_frame": {"e1": (R[2] + 0.1 * R[1]).tolist(), "centre": (c0 + 0.5 * R[1]).tolist()},
        "scene": {"plane": {"normal": (2.0 * R[1]).tolist(), "point": (c0 + 0.7 * R[0]).tolist()},
                  "blue_ruler_candidates": [{"length": 0.32 / s}]}}))
    cams = ring_cameras(16)
    views = []
    for cam in cams:
        stem = Path(cam.name).stem
        Rc, tc = cam.R @ R, cam.t / s - cam.R @ R @ c0
        views.append({"name": stem, "R": Rc.tolist(), "t": tc.tolist(), "fx": cam.fx, "fy": cam.fy, "cx": cam.cx - 0.5,
                      "cy": cam.cy - 0.5, "width": cam.width, "height": cam.height})
        if splits is not None:
            views[-1]["split"] = splits.get(stem, "train")
        Image.new("RGB", (27, 48), (int(stem) * 9 % 255, 80, 120)).save(work / "splat" / "rgb" / f"{stem}.png")
    (work / "splat" / "views.json").write_text(json.dumps({"clip": "FAKE", "views": views}))
    return {"P_inst": P_inst, "X_colmap": X, "cams": cams, "s": s}


def run_prep_warnings(root: Path, out: str, *flags: str) -> tuple[dict, str]:
    """Run prep_instance.py on the fake capture: (prep.json, what it printed to stderr)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "real" / "prep_instance.py"), "FAKE", out, "--ruler-m", "0.32",
                          *flags], cwd=root, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return json.loads((root / out / "prep.json").read_text()), res.stderr


def run_prep(root: Path, out: str, *flags: str) -> dict:
    return run_prep_warnings(root, out, *flags)[0]


def split_names(out: Path) -> dict[str, list[str]]:
    """The camera names of every split folder of an instance."""
    folders = [d for d in sorted(out.iterdir()) if (d / "cameras.json").exists()]
    return {d.name: [c.name for c in load_cameras(d / "cameras.json")] for d in folders}


def retag(root: Path, splits: dict[str, str] | None, folder: str = "splat") -> None:
    """Rewrite the fake capture's views.json with other splits (None: no "split" key, as older runs wrote it)."""
    path = root / "captures" / "FAKE" / "work" / folder / "views.json"
    doc = json.loads(path.read_text())
    for v in doc["views"]:
        v.pop("split", None)
        if splits is not None:
            v["split"] = splits.get(v["name"], "train")
    path.write_text(json.dumps(doc))


def test_both_scripts_compile():
    for name in ("prep_instance.py", "train_splat.py"):   # train_splat.py needs gsplat and pycolmap to run
        path = ROOT / "scripts" / "real" / name
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_prep_instance_script_normalises_and_keeps_projections(tmp_path):
    from cwar.io.ply import load_gaussians_ply

    cap = fake_capture(tmp_path)
    plain = run_prep(tmp_path, "plain")
    norm = run_prep(tmp_path, "norm", "--normalise")
    assert plain["normalised"] is None and plain["options"]["normalise"] is False and "tripod" in plain["note"]
    assert plain["test_is_held_out"] is False and plain["splits"]["test"] == 2
    d = norm["normalised"]
    assert norm["options"]["normalise"] is True and "front" in norm["note"]
    assert d["yaw_deg"] == pytest.approx(20.0, abs=1.0) and not d["ambiguous"] and d["converged"]
    assert np.allclose(d["shift_m"], rot_y(20.0) @ CENTRE + [0.05, 0, -0.03], atol=0.003)

    # without the flag the instance frame is the capture's own; with it the machine is centred and faces +Z
    g0, g1 = load_gaussians_ply(tmp_path / "plain" / "splat.ply"), load_gaussians_ply(tmp_path / "norm" / "splat.ply")
    assert g0.sh.shape[1] == 1 and g1.sh.shape[1] == 1
    body = g1.means[g1.means[:, 1] > 0.1]
    lo, hi = np.quantile(body, 0.01, axis=0), np.quantile(body, 0.99, axis=0)
    assert np.allclose((lo + hi)[[0, 2]] / 2, [0.0, -0.05], atol=0.004)    # the body sits 5 cm behind the centre
    assert np.allclose((hi - lo)[[0, 2]], [0.24, 0.30], atol=0.006)

    # prep.json's transform maps COLMAP points to where the cameras of the same run see them, in both runs
    for out, info in (("plain", plain), ("norm", norm)):
        T = np.asarray(info["T_colmap_to_instance"])
        X = info["metres_per_unit"] * cap["X_colmap"] @ T[:3, :3].T + T[:3, 3]
        if out == "plain":
            assert np.allclose(X, cap["P_inst"], atol=1e-6)
        cams = load_cameras(tmp_path / out / "train" / "cameras.json")
        assert [c.name for c in cams] == [c.name for c in cap["cams"]]
        for c, ref in zip(cams, cap["cams"]):
            uv, z = c.project(X)
            uv_ref, z_ref = ref.project(cap["P_inst"])
            assert np.abs(uv - uv_ref).max() < 1e-4 and np.abs(z - z_ref).max() < 1e-6
    assert [c.name for c in load_cameras(tmp_path / "plain" / "test" / "cameras.json")] == ["00000.png", "00008.png"]
    assert not (tmp_path / "plain" / "heldout").exists()


def test_yaw_transform_turns_counter_clockwise_seen_from_above():
    T = inst.yaw_transform(90.0)
    assert np.allclose(T[:3, :3] @ [0, 0, 1], [1, 0, 0]) and np.allclose(T[:3, :3] @ [1, 0, 0], [0, 0, -1])
    assert np.allclose(inst.yaw_transform(18.5)[:3, :3], rot_y(18.5)) and np.allclose(inst.yaw_transform(0), np.eye(4))
    assert np.allclose(inst.yaw_transform(10) @ inst.yaw_transform(8.5), inst.yaw_transform(18.5))  # turns add up
    assert np.allclose(inst.compose_instance_transform(inst.yaw_transform(5), np.eye(4)), inst.yaw_transform(5))


@pytest.mark.parametrize("turned", [-12.0, 0.0, 18.5, 30.0])
def test_top_rectangle_gives_the_yaw_that_squares_the_top(turned):
    P = place(machine_cloud(), turned, (0.03, 0, -0.02))
    top = inst.top_rectangle(P)
    assert top["yaw_deg"] == pytest.approx(-turned, abs=0.6)
    assert top["lo_m"] == pytest.approx(0.75 * top["hi_m"]) and 0.30 < top["hi_m"] < 0.33 and top["n"] > 3000
    assert sorted(top["size_m"]) == pytest.approx([0.24, 0.30], abs=0.01)   # the body's top, not the tray or the wand
    again = inst.top_rectangle(inst.transform_points(P, inst.yaw_transform(top["yaw_deg"])))
    assert abs(again["yaw_deg"]) <= 0.5


def test_top_rectangle_skips_faint_points_and_needs_enough_of_them():
    P = machine_cloud()
    w = np.full(len(P), 0.9)
    tilted = place(machine_cloud(seed=3), 30.0, (0, 0, 0))
    top = inst.top_rectangle(np.vstack([P, tilted]), np.r_[w, np.full(len(tilted), 0.1)])
    assert abs(top["yaw_deg"]) <= 0.5 and top["n"] < len(P)
    assert inst.top_rectangle(P[:150]) is None and inst.top_rectangle(P, np.zeros(len(P))) is None


def test_prep_instance_script_turns_the_frame_by_yaw(tmp_path):
    from cwar.io.ply import load_gaussians_ply

    cap = fake_capture(tmp_path)
    plain = run_prep(tmp_path, "plain")
    norm, norm_err = run_prep_warnings(tmp_path, "norm", "--normalise")
    turned, turned_err = run_prep_warnings(tmp_path, "turned", "--normalise", "--yaw", "10")
    squared = run_prep(tmp_path, "squared", "--yaw", "-20")
    # the capture's own frame has the machine turned 20 deg; the footprint and --yaw -20 both square it
    assert plain["top"]["yaw_deg"] == pytest.approx(-20.0, abs=0.75) and plain["yaw"] is None
    assert abs(norm["top"]["yaw_deg"]) <= 0.75 and abs(squared["top"]["yaw_deg"]) <= 0.75
    assert turned["top"]["yaw_deg"] == pytest.approx(-10.0, abs=0.75)
    assert "WARNING: the top of the machine" in turned_err and "WARNING: the top" not in norm_err
    assert "WARNING" not in run_prep_warnings(tmp_path, "plain")[1]   # +Z is the tripod's direction there, not the front
    assert f"--yaw {10 + turned['top']['yaw_deg']:g}" in turned_err

    Y = inst.yaw_transform(10.0)
    assert turned["options"]["yaw_deg"] == 10.0 and norm["options"]["yaw_deg"] == 0.0 and norm["yaw"] is None
    assert turned["yaw"]["deg"] == 10.0 and np.allclose(turned["yaw"]["T"], Y) and "+10 deg about +Y" in turned["note"]
    assert np.allclose(turned["T_colmap_to_instance"], Y @ np.asarray(norm["T_colmap_to_instance"]), atol=1e-9)
    assert np.allclose(turned["normalised"]["T_footprint"], norm["normalised"]["T_unnormalised_to_instance"])
    assert np.allclose(turned["normalised"]["T_unnormalised_to_instance"],
                       Y @ np.asarray(norm["normalised"]["T_unnormalised_to_instance"]))
    assert "T_footprint" not in norm["normalised"]
    assert np.allclose(squared["T_colmap_to_instance"], inst.yaw_transform(-20.0) @ np.asarray(plain["T_colmap_to_instance"]))

    # the splat turned with the frame (the body, away from the crop's corners), and the cameras with it
    g0, g1 = load_gaussians_ply(tmp_path / "norm" / "splat.ply"), load_gaussians_ply(tmp_path / "turned" / "splat.ply")
    body0, body1 = (g.means[(g.means[:, 1] > 0.1) & (np.linalg.norm(g.means[:, [0, 2]], axis=1) < 0.25)] for g in (g0, g1))
    assert len(body0) == len(body1)
    assert np.allclose(np.sort(inst.transform_points(body0, Y), 0), np.sort(body1, 0), atol=1e-5)
    T = np.asarray(turned["T_colmap_to_instance"])
    X = turned["metres_per_unit"] * cap["X_colmap"] @ T[:3, :3].T + T[:3, 3]
    for c, ref in zip(load_cameras(tmp_path / "turned" / "train" / "cameras.json"), cap["cams"]):
        uv, z = c.project(X)
        uv_ref, z_ref = ref.project(cap["P_inst"])
        assert np.abs(uv - uv_ref).max() < 1e-4 and np.abs(z - z_ref).max() < 1e-6


def test_prep_instance_script_says_a_new_yaw_makes_lifted_parts_stale(tmp_path):
    fake_capture(tmp_path)
    run_prep(tmp_path, "inst", "--normalise")
    (tmp_path / "inst" / "lifted").mkdir()
    _, err = run_prep_warnings(tmp_path, "inst", "--normalise")
    assert "no longer fits" not in err
    _, err = run_prep_warnings(tmp_path, "inst", "--normalise", "--yaw", "18.5")
    assert "no longer fits" in err and "the instance frame changed" in err


def test_prep_instance_script_writes_heldout_views(tmp_path):
    held = {"00003": "heldout", "00011": "heldout"}
    fake_capture(tmp_path, held)
    out = tmp_path / "inst"
    (out / "train" / "rgb").mkdir(parents=True)
    (out / "train" / "rgb" / "00003.png").write_bytes(b"left by a run without splits")
    info = run_prep(tmp_path, "inst")
    names = {split: [c.name for c in load_cameras(out / split / "cameras.json")] for split in ("train", "heldout", "test")}
    assert names["heldout"] == names["test"] == ["00003.png", "00011.png"]
    assert len(names["train"]) == 14 and not set(names["train"]) & set(names["heldout"])
    for split, listed in names.items():
        assert sorted(p.name for p in (out / split / "rgb").glob("*.png")) == sorted(listed)
    assert info["test_is_held_out"] is True and info["splits"]["train"] == 14 and info["splits"]["heldout"] == 2
    assert info["splits"]["heldout_names"] == ["00003.png", "00011.png"] and info["views"] == 16


def test_prep_instance_script_treats_splits_without_heldout_views_as_no_splits(tmp_path):
    """views.json tagged, but every view "train": test/ must be the old every-8th set, not an empty held-out set."""
    fake_capture(tmp_path, {})
    info = run_prep(tmp_path, "inst")
    names = split_names(tmp_path / "inst")
    assert set(names) == {"train", "test"} and len(names["train"]) == 16 and names["test"] == ["00000.png", "00008.png"]
    assert info["test_is_held_out"] is False and info["splits"]["test"] == 2 and "not held out" in info["splits"]["note"]


def test_prep_instance_script_cleans_up_after_a_run_with_other_splits(tmp_path):
    fake_capture(tmp_path, {"00003": "heldout", "00011": "heldout"})
    out = tmp_path / "inst"
    assert run_prep(tmp_path, "inst")["test_is_held_out"] is True and (out / "heldout" / "rgb" / "00003.png").exists()
    (out / "heldout" / "notes.txt").write_text("not written by the script")
    retag(tmp_path, None)                                   # the same capture, trained again without held-out views
    info = run_prep(tmp_path, "inst")
    names = split_names(out)
    assert info["test_is_held_out"] is False and info["splits"]["removed_stale_heldout"] is True
    assert set(names) == {"train", "test"} and names["test"] == ["00000.png", "00008.png"] and len(names["train"]) == 16
    for split, listed in names.items():                     # no image without a camera, in either folder
        assert sorted(p.name for p in (out / split / "rgb").glob("*.png")) == sorted(listed)
    assert [p.name for p in (out / "heldout").iterdir()] == ["notes.txt"]   # only the script's own files went
    (out / "heldout" / "notes.txt").unlink()
    assert run_prep(tmp_path, "inst")["splits"]["removed_stale_heldout"] is True and not (out / "heldout").exists()
    assert run_prep(tmp_path, "inst")["splits"]["removed_stale_heldout"] is False
    retag(tmp_path, {"00005": "heldout"})                   # and back: other held-out views than the first time
    assert run_prep(tmp_path, "inst")["splits"]["heldout_names"] == ["00005.png"]
    names = split_names(out)
    assert names["heldout"] == names["test"] == ["00005.png"] and len(names["train"]) == 15
    for split, listed in names.items():
        assert sorted(p.name for p in (out / split / "rgb").glob("*.png")) == sorted(listed)


def test_prep_instance_script_warns_when_lifted_parts_no_longer_fit(tmp_path):
    fake_capture(tmp_path)
    _, err = run_prep_warnings(tmp_path, "inst")
    assert "WARNING" not in err
    (tmp_path / "inst" / "lifted").mkdir()
    (tmp_path / "inst" / "lifted" / "parts.json").write_text("{}")
    _, err = run_prep_warnings(tmp_path, "inst")            # the same run again: the parts still fit
    assert "WARNING" not in err
    info, err = run_prep_warnings(tmp_path, "inst", "--normalise")
    assert "inst/lifted was built on an earlier run" in err and "the instance frame changed" in err and "steps 3 to 8" in err
    assert "footprint fit is not reliable" not in err and "apart from the machine" not in err
    assert info["normalised"]["detached_share"] == 0.0
    _, err = run_prep_warnings(tmp_path, "inst", "--normalise")
    assert "WARNING" not in err
    retag(tmp_path, {"00003": "heldout"})                   # held-out views leave train/, which the parts were lifted from
    _, err = run_prep_warnings(tmp_path, "inst", "--normalise")
    assert "the training views changed (16 before, 15 now, 1 no longer in train/)" in err and "frame changed" not in err


def test_prep_instance_script_reads_another_splat_folder(tmp_path):
    """A splat trained with held-out views sits next to the baseline one: --splat-dir picks it, work/splat is not read."""
    import shutil

    fake_capture(tmp_path)
    work = tmp_path / "captures" / "FAKE" / "work"
    shutil.copytree(work / "splat", work / "splat-heldout")
    retag(tmp_path, {"00002": "heldout", "00009": "heldout"}, folder="splat-heldout")
    base = run_prep(tmp_path, "base")
    held = run_prep(tmp_path, "held", "--splat-dir", str(work / "splat-heldout"))
    assert base["test_is_held_out"] is False and base["options"]["splat_dir"] == "captures/FAKE/work/splat"
    assert held["test_is_held_out"] is True and held["options"]["splat_dir"].endswith("work/splat-heldout")
    assert split_names(tmp_path / "held")["heldout"] == ["00002.png", "00009.png"]
    assert np.allclose(base["T_colmap_to_instance"], held["T_colmap_to_instance"]) and base["gaussians"] == held["gaussians"]


def test_prep_instance_script_reports_an_object_beside_the_machine(tmp_path):
    rng = np.random.default_rng(13)
    cup = ring_wall(rng, 1800, 0.045, 0.12 + 0.07 + 0.045, 0.0, 0.10)
    cap = fake_capture(tmp_path, extra=cup)
    info, err = run_prep_warnings(tmp_path, "norm", "--normalise")
    d = info["normalised"]
    assert "apart from the machine" in err and d["detached_share"] > 0.03 and not d["ambiguous"]
    assert d["yaw_deg"] == pytest.approx(20.0, abs=1.0)
    assert np.allclose(d["shift_m"], rot_y(20.0) @ CENTRE + [0.05, 0, -0.03], atol=0.003)
    assert cap["P_inst"].shape[0] == len(machine_cloud()) + 1800
