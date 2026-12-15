"""Capture checks: the pure-numpy parts (coverage geometry, spans, blur runs, camera export)."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cwar.capture import frames as fr
from cwar.capture import mov, sfm
from cwar.io.cameras import load_cameras


def ring_poses(n=24, radius=2.0, elev_deg=30.0, up=(0.0, 0.0, 1.0), fps=30.0, step_frames=15, start_frame=0):
    """Cameras on a ring around the origin, looking at it, image y pointing down (OpenCV)."""
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    el = math.radians(elev_deg)
    poses = []
    for i in range(n):
        th = 2 * math.pi * i / n
        C = radius * (math.cos(el) * (math.cos(th) * a + math.sin(th) * b) + math.sin(el) * up)
        f = -C / np.linalg.norm(C)
        d = -up + (up @ f) * f
        d /= np.linalg.norm(d)
        x = np.cross(d, f)
        R = np.stack([x, d, f])
        poses.append({"name": f"{start_frame + i * step_frames:05d}.jpg", "R": R, "t": -R @ C, "C": C, "camera_id": 1})
    return poses


def test_focal_from_35mm_matches_iphone_numbers():
    assert mov.focal_px_from_35mm(33, 1080, 1920) == pytest.approx(1680, abs=1)
    assert mov.focal_px_from_35mm(24, 1080, 1920) == pytest.approx(1222, abs=1)


def test_object_frame_and_coverage_on_a_ring():
    poses = ring_poses()
    frame = sfm.object_frame(poses)
    assert np.allclose(frame["centre"], 0, atol=1e-6)
    assert frame["up"] @ np.array([0, 0, 1.0]) == pytest.approx(1.0, abs=1e-6)
    cov = sfm.coverage(poses, frame, {"": 30.0})
    assert cov["turns"]["-"] == pytest.approx(23 / 24, abs=0.01)  # reported to 2 decimals
    assert cov["largest_azimuth_gap_deg"] == pytest.approx(15.0, abs=0.2)
    assert all(q["elev"] == pytest.approx(30.0, abs=0.1) for q in cov["per_image"])
    assert cov["per_image"][0]["az"] == pytest.approx(0.0, abs=0.1)
    assert len(cov["rings"]) == 1 and cov["rings"][0]["n"] == 24


def test_two_rings_are_split_by_unwrapped_azimuth():
    poses = ring_poses(elev_deg=40.0) + ring_poses(elev_deg=10.0, start_frame=24 * 15)
    frame = sfm.object_frame(poses)
    cov = sfm.coverage(poses, frame, {"": 30.0})
    rings = cov["rings"]
    assert [r["n"] for r in rings] == [24, 24]
    assert rings[0]["elev_median"] > rings[1]["elev_median"]


def test_with_up_corrects_a_tilted_camera_average():
    poses = ring_poses(n=8, elev_deg=35.0)[:5]  # a partial ring biases the mean camera tilt
    frame = sfm.object_frame(poses)
    fixed = sfm.with_up(frame, poses, np.array([0, 0, 1.0]))
    assert fixed["camera_up_vs_plane_deg"] > 1.0
    cov = sfm.coverage(poses, fixed, {"": 30.0})
    assert all(q["elev"] == pytest.approx(35.0, abs=0.5) for q in cov["per_image"])


def test_missing_spans_group_consecutive_frames():
    names = [f"{i * 15:05d}.jpg" for i in range(10)]
    registered = set(names) - {names[2], names[3], names[7]}
    spans = sfm.missing_spans(names, registered, {"": 30.0}, 0.5)
    assert [(s["start_s"], s["end_s"], s["frames"]) for s in spans] == [(1.0, 2.0, 2), (3.5, 4.0, 1)]


def test_blurry_runs_find_a_dip():
    sharp = np.full(300, 200.0)
    sharp[90:120] = 5.0
    runs = fr.blurry_runs(sharp, 30.0)
    assert len(runs) == 1
    # the 5-frame smoothing moves each edge by up to 2 frames
    assert runs[0]["start_s"] == pytest.approx(3.0, abs=0.1 + 2 / 30) and runs[0]["end_s"] == pytest.approx(4.0, abs=0.1 + 2 / 30)


def test_support_plane_is_a_narrow_table_above_a_textured_floor():
    """A wooden floor can hold several times the points of a white table top; the table must still win,
    and a level slab inside the machine's footprint (a drip tray) must not."""
    rng = np.random.default_rng(5)

    def disc(n, z, r0, r1):
        r = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2, n))
        a = rng.uniform(0, 2 * math.pi, n)
        return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z) + rng.normal(scale=0.002, size=n)]

    floor = disc(6000, -1.5, 0.0, 5.0)          # 0.75 camera distances below the machine's centre
    table = disc(1000, -0.45, 0.4, 0.9)          # a sixth of the floor's points, just around the machine
    tray = disc(800, -0.35, 0.0, 0.3)            # level, but inside the machine's footprint
    side = rng.uniform(-0.3, 0.3, (1500, 2))
    machine = np.c_[side[:, 0], np.where(rng.random(1500) < 0.5, -0.3, 0.3), rng.uniform(-0.45, 0.25, 1500)]
    pts = np.vstack([floor, table, tray, machine])
    rec = SimpleNamespace(points3D={i: SimpleNamespace(xyz=p, color=np.array([128, 128, 128]), track=SimpleNamespace(elements=[]))
                                    for i, p in enumerate(pts)})
    frame = {"up": np.array([0, 0, 1.0]), "centre": np.zeros(3), "e1": np.array([1.0, 0, 0]), "e2": np.array([0, 1.0, 0]),
             "cam_dist_median": 2.0}
    plane = sfm.table_and_extents(rec, ring_poses(), frame)["plane"]
    assert plane["centre_height"] == pytest.approx(0.45, abs=0.01)
    assert plane["dominant_plane_below"] == pytest.approx(1.05, abs=0.01)


def test_ransac_similarity_recovers_a_transform_despite_wrong_links():
    from cwar.capture import align

    rng = np.random.default_rng(3)
    Q = rng.normal(size=(300, 3))
    th = 0.7
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
    s, t = 2.5, np.array([1.0, -2.0, 0.5])
    P = s * Q @ R.T + t + rng.normal(scale=1e-3, size=Q.shape)
    wrong = rng.choice(300, 120, replace=False)  # 40% wrong links
    P[wrong] = rng.normal(scale=3.0, size=(120, 3))
    s2, R2, t2, inl, _r = align.ransac_similarity(Q, P, thr=0.02)
    assert s2 == pytest.approx(s, rel=1e-3)
    assert np.allclose(R2, R, atol=1e-3) and np.allclose(t2, t, atol=1e-2)
    assert inl.sum() >= 170 and not inl[wrong].any()


def test_machine_placement_survives_a_room_that_outvotes_it():
    """The machine was turned 90 deg on its table between two clips: the room agrees ten to one on the
    wrong placement for the machine, and the links on the machine alone must give the right one."""
    from cwar.capture import align

    rng = np.random.default_rng(4)

    def rot_z(deg):
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])

    s, t = 1.7, np.array([0.3, -0.2, 0.1])
    room_Q = rng.uniform(-3, 3, (1000, 3))
    machine_Q = rng.uniform(-0.3, 0.3, (100, 3))
    R_room, R_machine = rot_z(10), rot_z(100)  # the machine turned 90 deg relative to the room
    P = np.vstack([s * room_Q @ R_room.T + t, s * machine_Q @ R_machine.T + t]) + rng.normal(scale=1e-3, size=(1100, 3))
    Q = np.vstack([room_Q, machine_Q])
    on_machine = np.r_[np.zeros(1000, bool), np.ones(100, bool)]
    _s, R_all, _t, inl_all, _r = align.ransac_similarity(Q, P, thr=0.02)
    assert np.allclose(R_all, R_room, atol=1e-3) and inl_all[:1000].all()  # the room wins on all links
    sm, Rm, tm, inl, _r = align.machine_placement(Q, P, on_machine, thr=0.02)
    assert sm == pytest.approx(s, rel=1e-3) and np.allclose(Rm, R_machine, atol=1e-3)
    assert inl[1000:].all() and not inl[:1000].any()
    assert align.machine_placement(Q, P, np.zeros(1100, bool), thr=0.02) is None


def test_exported_cameras_load_with_the_same_centres(tmp_path):
    poses = ring_poses(n=6)
    rec = SimpleNamespace(cameras={1: SimpleNamespace(params=np.array([1661.0, 540.0, 960.0, 0.01]), model="SIMPLE_RADIAL",
                                                      width=1080, height=1920)})
    path = tmp_path / "cameras.json"
    sfm.export_cameras(rec, poses, path)
    cams = load_cameras(path)
    assert json.loads(path.read_text())["format"] == "cw-cameras"
    for cam, p in zip(cams, sorted(poses, key=lambda q: q["name"])):
        assert np.allclose(cam.center, p["C"], atol=1e-5)
        assert cam.fx == pytest.approx(1661.0) and cam.cx == pytest.approx(540.0)
