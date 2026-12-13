"""Parametric object categories with ground-truth parts, mirroring the proposal's three categories.

* bicycle   articulated, many repeated parts (left/right cranks, pedals, levers, stays; front/rear wheels)
* espresso  dense fine-grained parts (a row of identical buttons, two identical knobs)
* cabinet   large planar parts and discrete steps (two doors, four identical hinges, handles)

World frame: Y up, metres. For appliances and furniture the user stands at +Z facing -Z, so the
user's right is +X. The bicycle faces +X; its right (drive) side is +Z.

Instances differ in proportions, colours, articulation (crank angle, door opening) and optional
parts, which is what makes cross-instance anchoring hard.
"""
from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field

import numpy as np

from ..gs.model import GaussianCloud
from ..util import normalize, rng_from
from .shapes import (Surface, box, concat, cylinder, ellipsoid, plate, rot_y, rot_z, surface_to_gaussians, torus,
                     tube)


@dataclass
class PartGeom:
    name: str
    concept: str
    label: str
    surface: Surface
    color: tuple
    opacity: float = 0.95
    view_dep: float = 0.0


@dataclass
class SynthObject:
    category: str
    instance: str
    params: dict
    parts: list[PartGeom]
    front: tuple = (0.0, 0.0, 1.0)

    def part_table(self) -> list[dict]:
        return [{"id": i, "name": p.name, "concept": p.concept, "label": p.label} for i, p in enumerate(self.parts)]

    def to_gaussians(self, rng=None) -> GaussianCloud:
        rng = rng_from(rng)
        clouds = []
        for i, p in enumerate(self.parts):
            if len(p.surface) == 0:
                continue
            g = surface_to_gaussians(p.surface, p.color, rng, opacity=p.opacity, view_dep=p.view_dep)
            g.extra["gt_part"] = np.full(g.n, i, np.int32)
            clouds.append(g)
        return GaussianCloud.concat(clouds)


def _hsv(h: float, s: float, v: float) -> tuple:
    return tuple(colorsys.hsv_to_rgb(h % 1.0, s, v))


# ----------------------------------------------------------------------------- bicycle
def bicycle_params(rng: np.random.Generator | None = None) -> dict:
    if rng is None:
        return dict(wheel_r=0.335, tire_r=0.019, wheelbase=1.03, bb_drop=0.065, chainstay=0.435, seat_tube=0.51,
                    seat_angle=73.5, head_angle=71.5, fork_len=0.395, head_tube=0.14, tube_r=0.0175, stay_r=0.0095,
                    seatpost_ext=0.15, saddle_len=0.265, saddle_w=0.14, stem_len=0.095, bar_width=0.64,
                    crank_len=0.17, crank_phase=math.radians(20), chainring_r=0.1,
                    frame_color=(0.12, 0.33, 0.72), component_color=(0.22, 0.22, 0.24), tire_color=(0.1, 0.1, 0.1),
                    rim_color=(0.72, 0.72, 0.74), saddle_color=(0.12, 0.11, 0.1), grip_color=(0.1, 0.1, 0.1),
                    lever_color=(0.25, 0.25, 0.27), clamp_color=(0.75, 0.2, 0.15), chainring_color=(0.7, 0.7, 0.72),
                    crank_color=(0.68, 0.68, 0.7), pedal_color=(0.2, 0.2, 0.21), cage_color=(0.15, 0.15, 0.15),
                    bottle_cage=True, kickstand=False)
    u = rng.uniform
    dark = rng.random() < 0.5
    comp = (0.2, 0.2, 0.22) if dark else (0.66, 0.66, 0.68)
    return dict(wheel_r=u(0.31, 0.36), tire_r=u(0.013, 0.027), wheelbase=u(0.98, 1.10), bb_drop=u(0.05, 0.075),
                chainstay=u(0.42, 0.46), seat_tube=u(0.46, 0.56), seat_angle=u(72, 75), head_angle=u(69.5, 73),
                fork_len=u(0.37, 0.42), head_tube=u(0.11, 0.18), tube_r=u(0.014, 0.021), stay_r=u(0.008, 0.011),
                seatpost_ext=u(0.09, 0.22), saddle_len=u(0.24, 0.28), saddle_w=u(0.12, 0.16), stem_len=u(0.07, 0.12),
                bar_width=u(0.56, 0.74), crank_len=u(0.165, 0.175), crank_phase=u(0, 2 * math.pi),
                chainring_r=u(0.085, 0.11),
                frame_color=_hsv(u(0, 1), u(0.5, 0.85), u(0.45, 0.85)), component_color=comp,
                tire_color=(0.1, 0.1, 0.1) if rng.random() < 0.7 else (0.55, 0.42, 0.28),
                rim_color=(0.72, 0.72, 0.74) if rng.random() < 0.5 else (0.12, 0.12, 0.13),
                saddle_color=(0.12, 0.11, 0.1) if rng.random() < 0.6 else (0.45, 0.28, 0.15),
                grip_color=(0.1, 0.1, 0.1) if rng.random() < 0.7 else _hsv(u(0, 1), 0.6, 0.6),
                lever_color=comp, clamp_color=_hsv(u(0, 1), 0.7, 0.75) if rng.random() < 0.5 else comp,
                chainring_color=(0.7, 0.7, 0.72) if rng.random() < 0.6 else (0.15, 0.15, 0.16), crank_color=comp,
                pedal_color=(0.2, 0.2, 0.21), cage_color=(0.15, 0.15, 0.15) if rng.random() < 0.5 else (0.75, 0.75, 0.77),
                bottle_cage=bool(rng.random() < 0.5), kickstand=bool(rng.random() < 0.3))


def build_bicycle(p: dict, sp: float, rng) -> list[PartGeom]:
    parts: list[PartGeom] = []

    def add(name, concept, label, surf, color, **kw):
        parts.append(PartGeom(name, concept, label, surf, tuple(color), **kw))

    Rw, tr = p["wheel_r"], p["tire_r"]
    rear = np.array([0.0, Rw, 0.0])
    front = np.array([p["wheelbase"], Rw, 0.0])
    bb = np.array([math.sqrt(p["chainstay"] ** 2 - p["bb_drop"] ** 2), Rw - p["bb_drop"], 0.0])
    sa = math.radians(p["seat_angle"])
    sdir = np.array([-math.cos(sa), math.sin(sa), 0.0])
    st_top = bb + p["seat_tube"] * sdir
    ha = math.radians(p["head_angle"])
    hdir = np.array([-math.cos(ha), math.sin(ha), 0.0])
    hb = front + p["fork_len"] * hdir
    ht = hb + p["head_tube"] * hdir
    frame, comp = p["frame_color"], p["component_color"]
    tube_r, stay_r = p["tube_r"], p["stay_r"]
    Z = np.array([0.0, 0.0, 1.0])

    add("top_tube", "top tube", "top tube", cylinder(st_top - 0.035 * sdir, ht - 0.025 * hdir, tube_r * 0.9, sp, rng, caps=False), frame)
    add("down_tube", "down tube", "down tube",
        cylinder(bb + 0.03 * normalize(hb - bb), hb + 0.02 * hdir, tube_r * 1.1, sp, rng, caps=False), frame)
    add("seat_tube", "seat tube", "seat tube", cylinder(bb + 0.02 * sdir, st_top - 0.012 * sdir, tube_r, sp, rng, caps=False), frame)
    add("head_tube", "head tube", "head tube", cylinder(hb, ht, tube_r * 1.25, sp, rng), frame)
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        add(f"chainstay_{side}", "chainstay", f"{side} chainstay",
            cylinder(bb + sgn * 0.035 * Z + 0.035 * normalize(rear - bb), rear + sgn * 0.065 * Z, stay_r, sp, rng, caps=False), frame)
        add(f"seatstay_{side}", "seatstay", f"{side} seatstay",
            cylinder(st_top - 0.06 * sdir + sgn * 0.02 * Z, rear + sgn * 0.065 * Z + np.array([0.012, 0.012, 0]),
                     stay_r * 0.85, sp, rng, caps=False), frame)
        add(f"fork_{side}", "fork blade", f"{side} fork blade",
            cylinder(hb - 0.015 * hdir + sgn * 0.035 * Z, front + sgn * 0.05 * Z, stay_r * 1.25, sp, rng, caps=False), frame)

    for wheel, c in (("front", front), ("rear", rear)):
        add(f"{wheel}_tire", "tire", f"{wheel} tire", torus(c, Z, Rw - tr, tr, sp, rng), p["tire_color"])
        rim_R = Rw - 2 * tr - 0.008
        add(f"{wheel}_rim", "rim", f"{wheel} rim", torus(c, Z, rim_R, 0.0095, sp, rng), p["rim_color"])
        add(f"{wheel}_hub", "hub", f"{wheel} hub", cylinder(c - 0.05 * Z, c + 0.05 * Z, 0.019, sp * 0.7, rng), comp)
        spokes = []
        for k in range(18):
            ang = 2 * math.pi * k / 18
            d = np.array([math.cos(ang), math.sin(ang), 0.0])
            zf = 0.032 if k % 2 else -0.032
            spokes.append(cylinder(c + zf * Z + 0.025 * d, c + (rim_R - 0.008) * d, 0.0012, sp, rng, caps=False))
        add(f"{wheel}_spokes", "spokes", f"{wheel} spokes", concat(spokes), (0.78, 0.78, 0.8), opacity=0.85)

    sp_top = st_top + p["seatpost_ext"] * sdir
    add("seatpost", "seatpost", "seatpost", cylinder(st_top, sp_top, 0.0136, sp, rng), comp)
    clamp = cylinder(st_top - 0.012 * sdir, st_top + 0.012 * sdir, tube_r * 1.4, sp * 0.6, rng) + \
        box(st_top + np.array([0.015, 0.0, tube_r * 1.4 + 0.006]), [0.035, 0.007, 0.004], sp * 0.5, rng)
    add("seatpost_clamp", "seatpost clamp", "seatpost clamp", clamp, p["clamp_color"])
    add("saddle", "saddle", "saddle",
        ellipsoid(sp_top + np.array([0.02, 0.035, 0.0]), [p["saddle_len"] / 2, 0.028, p["saddle_w"] / 2], sp, rng),
        p["saddle_color"])

    stem_start = ht + 0.02 * hdir
    stem_end = stem_start + p["stem_len"] * normalize(np.array([1.0, 0.25, 0.0]))
    add("stem", "stem", "stem", cylinder(stem_start, stem_end, 0.016, sp * 0.8, rng), comp)
    bw, grip_len = p["bar_width"] / 2, 0.12
    add("handlebar", "handlebar", "handlebar",
        cylinder(stem_end - (bw - grip_len) * Z, stem_end + (bw - grip_len) * Z, 0.0115, sp * 0.8, rng, caps=False), comp)
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        add(f"grip_{side}", "grip", f"{side} grip",
            cylinder(stem_end + sgn * (bw - grip_len) * Z, stem_end + sgn * bw * Z, 0.016, sp * 0.7, rng), p["grip_color"])
        lever_c = stem_end + np.array([0.04, -0.012, sgn * (bw - grip_len * 0.55)])
        add(f"brake_lever_{side}", "brake lever", f"{side} brake lever",
            box(lever_c, [0.012, 0.007, 0.05], sp * 0.5, rng), p["lever_color"])

    add("bottom_bracket", "bottom bracket", "bottom bracket", cylinder(bb - 0.036 * Z, bb + 0.036 * Z, 0.021, sp * 0.7, rng), comp)
    add("chainring", "chainring", "chainring",
        plate(bb + 0.05 * Z, Z, p["chainring_r"], p["chainring_r"] - 0.016, 0.004, sp * 0.8, rng), p["chainring_color"])
    for side, sgn, ph in (("right", 1.0, p["crank_phase"]), ("left", -1.0, p["crank_phase"] + math.pi)):
        d = np.array([math.cos(ph), math.sin(ph), 0.0])
        z = sgn * 0.064 * Z
        c1 = bb + p["crank_len"] * d + z
        mid = bb + 0.5 * p["crank_len"] * d + z
        add(f"crank_{side}", "crank arm", f"{side} crank arm",
            box(mid, [p["crank_len"] / 2 + 0.014, 0.013, 0.007], sp * 0.6, rng, R=rot_z(math.degrees(ph))), p["crank_color"])
        add(f"pedal_{side}", "pedal", f"{side} pedal", box(c1 + sgn * 0.058 * Z, [0.045, 0.012, 0.045], sp * 0.6, rng),
            p["pedal_color"])

    if p.get("bottle_cage"):
        dt = normalize(hb - bb)
        n_up = np.array([-dt[1], dt[0], 0.0])
        mid = bb + 0.5 * (hb - bb) + n_up * (tube_r + 0.04)
        add("bottle_cage", "bottle cage", "bottle cage", cylinder(mid - 0.075 * dt, mid + 0.075 * dt, 0.034, sp, rng),
            p["cage_color"])
    if p.get("kickstand"):
        top = bb + 0.35 * (rear - bb) - 0.07 * Z
        foot = np.array([top[0] - 0.05, 0.004, top[2] - 0.11])
        add("kickstand", "kickstand", "kickstand", cylinder(top, foot, 0.007, sp * 0.7, rng), comp)
    return parts


# ----------------------------------------------------------------------------- espresso machine
def espresso_params(rng: np.random.Generator | None = None) -> dict:
    if rng is None:
        return dict(W=0.32, H=0.36, D=0.31, recess=0.11, n_buttons=4, tank_pos="back", pf_angle=10.0,
                    body_color=(0.74, 0.75, 0.78), panel_color=(0.16, 0.16, 0.17), button_color=(0.86, 0.86, 0.84),
                    handle_color=(0.1, 0.1, 0.1), metal_color=(0.8, 0.8, 0.82), tank_color=(0.55, 0.72, 0.88))
    u = rng.uniform
    body = [(0.74, 0.75, 0.78), (0.13, 0.13, 0.14), (0.68, 0.12, 0.1), (0.9, 0.86, 0.76)][rng.integers(4)]
    return dict(W=u(0.26, 0.38), H=u(0.30, 0.40), D=u(0.26, 0.36), recess=u(0.09, 0.13), n_buttons=int(rng.integers(3, 5)),
                tank_pos="back" if rng.random() < 0.6 else "left", pf_angle=u(-25, 25), body_color=body,
                panel_color=(0.16, 0.16, 0.17) if rng.random() < 0.6 else body,
                button_color=(0.86, 0.86, 0.84) if rng.random() < 0.6 else (0.2, 0.2, 0.22),
                handle_color=(0.1, 0.1, 0.1) if rng.random() < 0.7 else (0.42, 0.27, 0.15),
                metal_color=(0.8, 0.8, 0.82), tank_color=(0.55, 0.72, 0.88))


def build_espresso(p: dict, sp: float, rng) -> list[PartGeom]:
    parts: list[PartGeom] = []

    def add(name, concept, label, surf, color, **kw):
        parts.append(PartGeom(name, concept, label, surf, tuple(color), **kw))

    W, H, D, rec = p["W"], p["H"], p["D"], p["recess"]
    foot = 0.025
    ys = foot + 0.55 * (H - foot)
    body = box([0, (foot + ys) / 2, -rec / 2], [W / 2, (ys - foot) / 2, (D - rec) / 2], sp, rng, faces="xXyzZ") + \
        box([0, (ys + H) / 2, 0], [W / 2, (H - ys) / 2, D / 2], sp, rng)
    add("body", "body", "machine body", body, p["body_color"])
    gz = D / 2 - rec / 2
    add("group_head", "group head", "group head", cylinder([0, ys, gz], [0, ys - 0.035, gz], 0.034, sp * 0.7, rng),
        p["metal_color"])
    a = math.radians(p["pf_angle"])
    hdir = normalize(np.array([math.sin(a), -0.12, math.cos(a)]))
    base = np.array([0, ys - 0.055, gz])
    pf = cylinder([0, ys - 0.035, gz], [0, ys - 0.075, gz], 0.032, sp * 0.7, rng) + \
        cylinder(base + 0.03 * hdir, base + 0.17 * hdir, 0.011, sp * 0.6, rng)
    add("portafilter", "portafilter", "portafilter", pf, p["handle_color"])
    add("drip_tray", "drip tray", "drip tray",
        box([0, foot + 0.018, D / 2 - rec / 2 + 0.008], [0.42 * W, 0.018, rec / 2 + 0.008], sp * 0.8, rng), p["panel_color"])
    add("drip_grate", "drip grate", "drip grate",
        box([0, foot + 0.039, D / 2 - rec / 2 + 0.008], [0.38 * W, 0.003, rec / 2], sp * 0.6, rng), p["metal_color"])
    if p["tank_pos"] == "back":
        tank = box([0, (ys + H + 0.03) / 2, -D / 2 - 0.035], [0.3 * W, (H + 0.03 - ys) / 2, 0.035], sp, rng)
    else:
        tank = box([-W / 2 - 0.035, (ys + H) / 2, 0], [0.035, (H - ys) / 2, 0.3 * D], sp, rng)
    add("water_tank", "water tank", "water tank", tank, p["tank_color"], opacity=0.7)
    add("cup_warmer", "cup warmer", "cup warmer", box([0, H + 0.003, 0], [0.42 * W, 0.003, 0.42 * D], sp * 0.8, rng, faces="yY"),
        p["metal_color"])
    yb = ys + 0.62 * (H - ys)
    gap = 0.042
    x0 = -0.12 * W - gap * (p["n_buttons"] - 1) / 2
    for i in range(p["n_buttons"]):
        x = x0 + i * gap
        add(f"button_{i + 1}", "button", f"button {i + 1}", cylinder([x, yb, D / 2], [x, yb, D / 2 + 0.009], 0.012, sp * 0.4, rng),
            p["button_color"])
    gauge = plate([0.27 * W, yb, D / 2 + 0.003], [0, 0, 1], 0.03, 0.0, 0.004, sp * 0.5, rng)
    add("pressure_gauge", "pressure gauge", "pressure gauge", gauge, (0.93, 0.93, 0.9))
    yk = ys + 0.5 * (H - ys)
    add("steam_knob", "knob", "steam knob", cylinder([W / 2, yk, D / 2 - 0.06], [W / 2 + 0.025, yk, D / 2 - 0.06], 0.02, sp * 0.5, rng),
        p["handle_color"])
    if p["tank_pos"] == "back":
        add("hot_water_knob", "knob", "hot-water knob",
            cylinder([-W / 2, yk, D / 2 - 0.06], [-W / 2 - 0.025, yk, D / 2 - 0.06], 0.02, sp * 0.5, rng), p["handle_color"])
    else:
        add("hot_water_knob", "knob", "hot-water knob",
            cylinder([-0.3 * W, H, 0.3 * D], [-0.3 * W, H + 0.022, 0.3 * D], 0.02, sp * 0.5, rng), p["handle_color"])
    wand = tube([[0.36 * W, ys, D / 2 - 0.03], [0.4 * W, ys - 0.05, D / 2], [0.43 * W, ys - 0.16, D / 2 + 0.02]], 0.005, sp * 0.5, rng)
    add("steam_wand", "steam wand", "steam wand", wand, p["metal_color"])
    add("power_switch", "switch", "power switch",
        box([-0.38 * W, foot + 0.6 * (ys - foot), D / 2 - rec + 0.006], [0.012, 0.018, 0.006], sp * 0.4, rng), (0.75, 0.12, 0.1))
    for fz, fname in ((1, "front"), (-1, "back")):
        for fx, sname in ((-1, "left"), (1, "right")):
            add(f"foot_{fname}_{sname}", "foot", f"{fname} {sname} foot",
                cylinder([fx * (W / 2 - 0.03), 0.0, fz * (D / 2 - 0.03)], [fx * (W / 2 - 0.03), foot, fz * (D / 2 - 0.03)],
                         0.012, sp * 0.5, rng), (0.1, 0.1, 0.1))
    return parts


# ----------------------------------------------------------------------------- cabinet
def cabinet_params(rng: np.random.Generator | None = None) -> dict:
    if rng is None:
        return dict(W=0.76, H=0.82, D=0.42, leg_h=0.1, leg_r=0.016, handle="bar", handle_h=0.55, handle_len=0.14,
                    drawer=False, drawer_h=0.18, door_left_open=0.0, door_right_open=0.0,
                    wood_color=(0.78, 0.62, 0.43), back_color=(0.6, 0.5, 0.38), metal_color=(0.25, 0.25, 0.27),
                    leg_color=(0.78, 0.62, 0.43))
    u = rng.uniform
    wood = [(0.78, 0.62, 0.43), (0.42, 0.28, 0.18), (0.92, 0.92, 0.9), (0.55, 0.56, 0.58)][rng.integers(4)]
    metal = [(0.25, 0.25, 0.27), (0.78, 0.78, 0.8), (0.72, 0.58, 0.3)][rng.integers(3)]
    open_l = u(20, 45) if rng.random() < 0.25 else 0.0
    open_r = u(20, 45) if (rng.random() < 0.25 and open_l == 0) else 0.0
    return dict(W=u(0.6, 0.92), H=u(0.68, 1.0), D=u(0.34, 0.5), leg_h=u(0.07, 0.14), leg_r=u(0.012, 0.022),
                handle="bar" if rng.random() < 0.6 else "knob", handle_h=u(0.45, 0.65), handle_len=u(0.1, 0.18),
                drawer=bool(rng.random() < 0.4), drawer_h=u(0.14, 0.2), door_left_open=open_l, door_right_open=open_r,
                wood_color=wood, back_color=tuple(np.clip(np.array(wood) * 0.8, 0, 1)), metal_color=metal,
                leg_color=wood if rng.random() < 0.5 else (0.12, 0.12, 0.12))


def build_cabinet(p: dict, sp: float, rng) -> list[PartGeom]:
    parts: list[PartGeom] = []

    def add(name, concept, label, surf, color, **kw):
        parts.append(PartGeom(name, concept, label, surf, tuple(color), **kw))

    W, H, D, th, lh = p["W"], p["H"], p["D"], 0.018, p["leg_h"]
    wood, metal = p["wood_color"], p["metal_color"]
    y0, y1 = lh, lh + H
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        add(f"side_{side}", "side panel", f"{side} side panel",
            box([sgn * (W / 2 - th / 2), (y0 + y1) / 2, 0], [th / 2, H / 2, D / 2], sp, rng), wood)
    add("top_panel", "top panel", "top panel", box([0, y1 + th / 2, 0], [W / 2 + 0.012, th / 2, D / 2 + 0.012], sp, rng), wood)
    add("bottom_panel", "bottom panel", "bottom panel", box([0, y0 + th / 2, 0], [W / 2 - th, th / 2, D / 2], sp, rng, faces="yYZ"), wood)
    add("back_panel", "back panel", "back panel", box([0, (y0 + y1) / 2, -D / 2 + 0.003], [W / 2 - th, H / 2, 0.003], sp, rng),
        p["back_color"])
    add("shelf", "shelf", "shelf", box([0, y0 + 0.5 * H, -0.01], [W / 2 - th, th / 2, D / 2 - 0.03], sp, rng), wood)
    d_bot = y0 + 0.004
    d_top = (y1 - p["drawer_h"] - 0.004) if p["drawer"] else (y1 - 0.004)
    dh, dw = d_top - d_bot, W / 2 - 0.003
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        door = box([-sgn * dw / 2, (d_bot + d_top) / 2, th / 2], [dw / 2, dh / 2, th / 2], sp, rng)
        hx, hy = -sgn * (dw - 0.045), d_bot + dh * p["handle_h"]
        if p["handle"] == "bar":
            L = p["handle_len"]
            handle = cylinder([hx, hy - L / 2, th + 0.028], [hx, hy + L / 2, th + 0.028], 0.0065, sp * 0.4, rng) + \
                cylinder([hx, hy - L / 2 + 0.01, th], [hx, hy - L / 2 + 0.01, th + 0.028], 0.0045, sp * 0.4, rng, caps=False) + \
                cylinder([hx, hy + L / 2 - 0.01, th], [hx, hy + L / 2 - 0.01, th + 0.028], 0.0045, sp * 0.4, rng, caps=False)
        else:
            handle = ellipsoid([hx, hy, th + 0.026], [0.016, 0.016, 0.012], sp * 0.4, rng) + \
                cylinder([hx, hy, th], [hx, hy, th + 0.016], 0.005, sp * 0.4, rng, caps=False)
        hinges = []
        for hy_h in (d_top - 0.1, d_bot + 0.1):
            hinges.append(cylinder([0.0, hy_h - 0.03, th / 2], [0.0, hy_h + 0.03, th / 2], 0.0075, sp * 0.4, rng))
        R = rot_y(sgn * p[f"door_{side}_open"])
        T = np.array([sgn * W / 2, 0.0, D / 2])
        add(f"door_{side}", "door", f"{side} door", door.transformed(R, T), wood)
        add(f"handle_{side}", "handle", f"{side} door handle", handle.transformed(R, T), metal)
        add(f"hinge_{side}_upper", "hinge", f"{side} upper hinge", hinges[0].transformed(R, T), metal)
        add(f"hinge_{side}_lower", "hinge", f"{side} lower hinge", hinges[1].transformed(R, T), metal)
    if p["drawer"]:
        yc = y1 - p["drawer_h"] / 2
        add("drawer_front", "drawer", "drawer front", box([0, yc, D / 2 + th / 2], [W / 2 - 0.003, p["drawer_h"] / 2 - 0.004, th / 2],
                                                           sp, rng), wood)
        add("drawer_handle", "handle", "drawer handle",
            cylinder([-0.07, yc, D / 2 + th + 0.025], [0.07, yc, D / 2 + th + 0.025], 0.0065, sp * 0.4, rng), metal)
    for fz, fname in ((1, "front"), (-1, "back")):
        for fx, sname in ((-1, "left"), (1, "right")):
            add(f"leg_{fname}_{sname}", "leg", f"{fname} {sname} leg",
                cylinder([fx * (W / 2 - 0.04), 0.0, fz * (D / 2 - 0.04)], [fx * (W / 2 - 0.04), lh, fz * (D / 2 - 0.04)],
                         p["leg_r"], sp * 0.7, rng), p["leg_color"])
    return parts


# ----------------------------------------------------------------------------- registry & tasks
@dataclass
class CategorySpec:
    name: str
    params: callable
    build: callable
    spacing: float
    front: tuple
    tasks: list[dict] = field(default_factory=list)
    title: str = ""


TASKS = {
    "bicycle": {
        "id": "bicycle-preride", "title": "Pre-ride check and saddle height",
        "steps": [
            {"part": "brake_lever_left", "offset": [0.6, 0.0, -0.4], "text": "Squeeze the left brake lever"},
            {"part": "brake_lever_right", "offset": [0.6, 0.0, 0.4], "text": "Squeeze the right brake lever"},
            {"part": "front_tire", "offset": [0.0, 1.0, 0.0], "text": "Check the front tire tread at the top"},
            {"part": "front_hub", "offset": [0.0, 0.0, 1.0], "text": "Check the front hub quick-release"},
            {"part": "seatpost_clamp", "offset": [0.5, 0.0, 1.0], "text": "Open the seatpost clamp lever"},
            {"part": "saddle", "offset": [0.0, 1.0, 0.0], "text": "Raise the saddle by 2 cm"},
            {"part": "seatpost_clamp", "offset": [0.5, 0.0, 1.0], "text": "Close the seatpost clamp lever"},
            {"part": "pedal_right", "offset": [0.0, 1.0, 0.0], "text": "Turn the right pedal backwards"},
            {"part": "crank_left", "offset": [0.0, 0.0, -1.0], "text": "Check that the left crank arm is tight"},
            {"part": "rear_tire", "offset": [0.0, 1.0, 0.0], "text": "Check the rear tire tread at the top"},
        ],
    },
    "espresso": {
        "id": "espresso-shot", "title": "Pull a single shot",
        "steps": [
            {"part": "water_tank", "offset": [0.0, 1.0, 0.0], "text": "Fill the water tank"},
            {"part": "power_switch", "offset": [0.0, 0.0, 1.0], "text": "Turn on the power switch"},
            {"part": "button_1", "offset": [0.0, 0.0, 1.0], "text": "Press the first button to preheat"},
            {"part": "portafilter", "offset": [0.0, 0.0, 1.0], "text": "Lock the portafilter into the group head"},
            {"part": "drip_grate", "offset": [0.0, 1.0, 0.0], "text": "Place a cup on the drip grate"},
            {"part": "button_2", "offset": [0.0, 0.0, 1.0], "text": "Press the second button for a single shot"},
            {"part": "pressure_gauge", "offset": [0.0, 0.0, 1.0], "text": "Watch the gauge reach 9 bar"},
            {"part": "steam_knob", "offset": [1.0, 0.0, 0.0], "text": "Open the steam knob"},
            {"part": "steam_wand", "offset": [0.0, -1.0, 0.0], "text": "Purge the steam wand"},
            {"part": "drip_tray", "offset": [0.0, 0.0, 1.0], "text": "Empty the drip tray"},
        ],
    },
    "cabinet": {
        "id": "cabinet-doors", "title": "Align the cabinet doors",
        "steps": [
            {"part": "door_left", "offset": [0.8, 0.0, 1.0], "text": "Open the left door"},
            {"part": "hinge_left_upper", "offset": [0.0, 0.0, 1.0], "text": "Loosen the upper left hinge screw"},
            {"part": "hinge_left_lower", "offset": [0.0, 0.0, 1.0], "text": "Loosen the lower left hinge screw"},
            {"part": "side_left", "offset": [0.0, 0.0, 1.0], "text": "Align the left door with the side panel"},
            {"part": "hinge_left_upper", "offset": [0.0, 0.0, 1.0], "text": "Tighten the upper left hinge screw"},
            {"part": "door_right", "offset": [-0.8, 0.0, 1.0], "text": "Open the right door"},
            {"part": "hinge_right_lower", "offset": [0.0, 0.0, 1.0], "text": "Adjust the lower right hinge"},
            {"part": "hinge_right_upper", "offset": [0.0, 0.0, 1.0], "text": "Adjust the upper right hinge"},
            {"part": "handle_right", "offset": [0.0, 0.0, 1.0], "text": "Check that the right handle is tight"},
            {"part": "handle_left", "offset": [0.0, 0.0, 1.0], "text": "Close both doors using the left handle"},
        ],
    },
}

CATEGORIES: dict[str, CategorySpec] = {
    "bicycle": CategorySpec("bicycle", bicycle_params, build_bicycle, spacing=0.0075, front=(0.0, 0.0, 1.0),
                            title="Bicycle"),
    "espresso": CategorySpec("espresso", espresso_params, build_espresso, spacing=0.0042, front=(0.0, 0.0, 1.0),
                             title="Espresso machine"),
    "cabinet": CategorySpec("cabinet", cabinet_params, build_cabinet, spacing=0.0095, front=(0.0, 0.0, 1.0),
                            title="Cabinet"),
}


def make_object(category: str, instance: str = "ref", seed: int | None = None, reference: bool = False,
                detail: float = 1.0, params: dict | None = None) -> SynthObject:
    """Build an instance. reference=True gives the canonical (default-parameter) instance.

    detail scales sample density (1.0 is the full-resolution object; 0.4 is fast for tests).
    """
    spec = CATEGORIES[category]
    rng = np.random.default_rng(seed)
    if params is None:
        params = spec.params(None) if reference else spec.params(rng)
    parts = spec.build(params, spec.spacing / max(detail, 1e-3), rng)
    return SynthObject(category=category, instance=instance, params=params, parts=parts, front=spec.front)
