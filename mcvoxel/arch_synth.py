"""
Ouranos 3.5 — Parametric Intact Standalone Architecture Corpus Generator (`mcvoxel/arch_synth.py`).

Generates 100% intact, closed-roof, well-proportioned standalone 64^3 Minecraft buildings across
12 iconic world architectural archetypes — with EXACT ground-truth 9-class semantic part masks
AND rich bilingual (Chinese + English) architectural descriptions!

Mixed with user-supplied verified real intact standalone builds so Ouranos 3.5 `GeoDiT3D-v2` and
`Ouranos-PartNet3D` learn:
  - 0% chopped-off wall slices (100% complete 4-wall + intact-roof standalone silhouettes!)
  - Rich, unmistakable architectural silhouettes for Tang pagodas, Gothic cathedrals, Santorini
    domes, Alpine chalets, Suzhou courtyards, Sakura castles, Medieval keeps, Modern villas, etc.
  - Real walkable hollow interiors, arched portals, recessed window bays, columns, eaves & roofs!
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

from .vocab import BlockVocab, DEFAULT_VOCAB
from .arch_parts import compile_parts_to_mc, select_master_palette


# Part IDs matching mcvoxel/arch_parts.py:
# 0=air, 1=ground, 2=foundation, 3=primary_wall, 4=secondary_wall,
# 5=pillar_trim, 6=roof, 7=window_opening, 8=foliage_water


def _fill_box(p: np.ndarray, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, val: int) -> None:
    sx, sy, sz = p.shape
    ax0, ax1 = max(0, x0), min(sx, x1)
    ay0, ay1 = max(0, y0), min(sy, y1)
    az0, az1 = max(0, z0), min(sz, z1)
    if ax0 < ax1 and ay0 < ay1 and az0 < az1:
        p[ax0:ax1, ay0:ay1, az0:az1] = val


def _hollow_room(
    p: np.ndarray, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int,
    wall_p: int = 3, pillar_p: int = 5, win_p: int = 7, floor_p: int = 2,
    win_spacing: int = 4, door_side: int = 0,
) -> None:
    """Build a crisp hollow rectangular architectural room with corner pillars, floor, windows & doorway!"""
    _fill_box(p, x0, y0, z0, x1, y1, z1, wall_p)
    # Hollow interior
    if (x1 - x0) >= 4 and (z1 - z0) >= 4 and (y1 - y0) >= 3:
        _fill_box(p, x0 + 1, y0 + 1, z0 + 1, x1 - 1, y1 - 1, z1 - 1, 0)
        _fill_box(p, x0 + 1, y0, z0 + 1, x1 - 1, y0 + 1, z1 - 1, floor_p)
    # Corner vertical pillars
    for px in (x0, x1 - 1):
        for pz in (z0, z1 - 1):
            _fill_box(p, px, y0, pz, px + 1, y1, pz + 1, pillar_p)
    # Horizontal top cornice trim
    _fill_box(p, x0, y1 - 1, z0, x1, y1, z0 + 1, pillar_p)
    _fill_box(p, x0, y1 - 1, z1 - 1, x1, y1, z1, pillar_p)
    _fill_box(p, x0, y1 - 1, z0, x0 + 1, y1, z1, pillar_p)
    _fill_box(p, x1 - 1, y1 - 1, z0, x1, y1, z1, pillar_p)

    # Regular recessed window bays along all 4 walls
    wy0 = y0 + 2
    wy1 = min(y1 - 1, wy0 + max(2, (y1 - y0) // 2 - 1))
    if wy1 > wy0 and win_spacing >= 3:
        for wx in range(x0 + 2, x1 - 2, win_spacing):
            ww = min(2, x1 - 2 - wx)
            if ww >= 1:
                _fill_box(p, wx, wy0, z0, wx + ww, wy1, z0 + 1, win_p)
                _fill_box(p, wx, wy0, z1 - 1, wx + ww, wy1, z1, win_p)
        for wz in range(z0 + 2, z1 - 2, win_spacing):
            ww = min(2, z1 - 2 - wz)
            if ww >= 1:
                _fill_box(p, x0, wy0, wz, x0 + 1, wy1, wz + ww, win_p)
                _fill_box(p, x1 - 1, wy0, wz, x1, wy1, wz + ww, win_p)

    # Arched front entrance doorway
    if door_side >= 0 and (y1 - y0) >= 5:
        mx = (x0 + x1) // 2
        mz = (z0 + z1) // 2
        dh = min(4, y1 - y0 - 2)
        if door_side == 0:
            _fill_box(p, mx - 1, y0 + 1, z0, mx + 2, y0 + 1 + dh, z0 + 1, 0)
            _fill_box(p, mx - 2, y0 + 1, z0, mx - 1, y0 + 1 + dh, z0 + 1, pillar_p)
            _fill_box(p, mx + 2, y0 + 1, z0, mx + 3, y0 + 1 + dh, z0 + 1, pillar_p)
        elif door_side == 1:
            _fill_box(p, mx - 1, y0 + 1, z1 - 1, mx + 2, y0 + 1 + dh, z1, 0)
        elif door_side == 2:
            _fill_box(p, x0, y0 + 1, mz - 1, x0 + 1, y0 + 1 + dh, mz + 2, 0)
        else:
            _fill_box(p, x1 - 1, y0 + 1, mz - 1, x1, y0 + 1 + dh, mz + 2, 0)


def _add_tree(p: np.ndarray, cx: int, y0: int, cz: int, h: int, r: int, rng: np.random.Generator) -> None:
    _fill_box(p, cx, y0, cz, cx + 1, y0 + h, cz + 1, 5)
    cy = y0 + h
    for dx in range(-r, r + 1):
        for dy in range(-r + 1, r + 1):
            for dz in range(-r, r + 1):
                d = math.sqrt(dx * dx + (dy * 1.25) ** 2 + dz * dz)
                if d <= r + rng.uniform(-0.25, 0.25):
                    x, y, z = cx + dx, cy + dy, cz + dz
                    if 1 <= x < 63 and 1 <= y < 62 and 1 <= z < 63 and p[x, y, z] == 0:
                        p[x, y, z] = 8


def _add_pagoda_eave_roof(p: np.ndarray, cx: int, cz: int, y_base: int, half_w: int, rise: int, upturn: bool = True) -> None:
    """East Asian sweeping tiered roof with gracefully upturned corner eaves!"""
    for step in range(rise + 1):
        hw = max(1, half_w - step)
        y = y_base + step
        if y >= 62:
            break
        # Hollow outer ring of roof tiles so interior ceiling stays crisp
        for x in range(cx - hw, cx + hw + 1):
            for z in range(cz - hw, cz + hw + 1):
                if 1 <= x < 63 and 1 <= z < 63:
                    on_ring = (abs(x - cx) >= hw - 1) or (abs(z - cz) >= hw - 1) or (step == rise)
                    if on_ring:
                        # Upturned sweeping corner eaves at bottom 2 courses!
                        corner_d = min(abs(x - cx), abs(z - cz))
                        dy_up = 0
                        if upturn and step == 0 and corner_d >= max(2, hw - 2):
                            dy_up = 1 if (abs(x - cx) == hw and abs(z - cz) == hw) else 0
                        if y + dy_up < 62:
                            p[x, y + dy_up, z] = 6
                            if dy_up > 0 and y + 1 < 62:
                                p[x, y, z] = 5  # wooden eave bracket under upturned tip


def _add_gable_roof(p: np.ndarray, x0: int, z0: int, x1: int, z1: int, y_base: int, overhang: int = 1, axis: str = "x", slope: float = 1.0) -> int:
    """Crisp European/Alpine/Jiangnan pitched gable roof along X or Z axis. Returns ridge top y."""
    ax0, ax1 = x0 - overhang, x1 + overhang
    az0, az1 = z0 - overhang, z1 + overhang
    top_y = y_base
    if axis == "x":
        # Ridge runs along X, slopes fall off along Z
        span_z = az1 - az0
        half_z = max(1, span_z // 2)
        for s in range(half_z + 1):
            y = y_base + int(round(s * slope))
            if y >= 62:
                break
            top_y = max(top_y, y)
            zl = az0 + s
            zr = az1 - 1 - s
            if zl > zr:
                break
            # Gable infill triangle walls inside x0..x1-1
            if s > 0 and zl + 1 <= zr - 1:
                _fill_box(p, x0, y, zl + 1, x0 + 1, y + 1, zr, 4)
                _fill_box(p, x1 - 1, y, zl + 1, x1, y + 1, zr, 4)
            # Roof slopes
            _fill_box(p, ax0, y, zl, ax1, y + 1, zl + 1, 6)
            _fill_box(p, ax0, y, zr, ax1, y + 1, zr + 1, 6)
            if slope > 1.15 and y > y_base:
                _fill_box(p, ax0, y - 1, zl, ax1, y, zl + 1, 6)
                _fill_box(p, ax0, y - 1, zr, ax1, y, zr + 1, 6)
    else:
        span_x = ax1 - ax0
        half_x = max(1, span_x // 2)
        for s in range(half_x + 1):
            y = y_base + int(round(s * slope))
            if y >= 62:
                break
            top_y = max(top_y, y)
            xl = ax0 + s
            xr = ax1 - 1 - s
            if xl > xr:
                break
            if s > 0 and xl + 1 <= xr - 1:
                _fill_box(p, xl + 1, y, z0, xr, y + 1, z0 + 1, 4)
                _fill_box(p, xl + 1, y, z1 - 1, xr, y + 1, z1, 4)
            _fill_box(p, xl, y, az0, xl + 1, y + 1, az1, 6)
            _fill_box(p, xr, y, az0, xr + 1, y + 1, az1, 6)
            if slope > 1.15 and y > y_base:
                _fill_box(p, xl, y - 1, az0, xl + 1, y, az1, 6)
                _fill_box(p, xr, y - 1, az0, xr + 1, y, az1, 6)
    return top_y


def _add_dome(p: np.ndarray, cx: int, y_base: int, cz: int, r: int, stretch_y: float = 1.0, val: int = 6) -> int:
    """Smooth hemispherical or bulbous architectural dome (Santorini / Persian / Classical)."""
    h_max = int(round(r * stretch_y))
    for dy in range(0, h_max + 1):
        y = y_base + dy
        if y >= 61:
            break
        frac = dy / max(float(h_max), 1.0)
        rad = r * math.sqrt(max(0.0, 1.0 - frac * frac))
        ri = int(math.ceil(rad))
        for dx in range(-ri, ri + 1):
            for dz in range(-ri, ri + 1):
                d = math.sqrt(dx * dx + dz * dz)
                if rad - 1.35 <= d <= rad + 0.35:
                    x, z = cx + dx, cz + dz
                    if 1 <= x < 63 and 1 <= z < 63:
                        p[x, y, z] = val
    return min(61, y_base + h_max)


def _add_spire_tower(p: np.ndarray, cx: int, y0: int, cz: int, half_w: int, h_body: int, h_spire: int, round_plan: bool = False) -> None:
    """Tall architectural tower/turret with conical or pyramidal spire roof."""
    for y in range(y0, min(61, y0 + h_body)):
        for dx in range(-half_w, half_w + 1):
            for dz in range(-half_w, half_w + 1):
                x, z = cx + dx, cz + dz
                if not (1 <= x < 63 and 1 <= z < 63):
                    continue
                if round_plan:
                    d = math.sqrt(dx * dx + dz * dz)
                    if half_w - 1.2 <= d <= half_w + 0.3:
                        p[x, y, z] = 3
                else:
                    on_edge = (abs(dx) == half_w) or (abs(dz) == half_w)
                    is_corner = (abs(dx) == half_w) and (abs(dz) == half_w)
                    if on_edge:
                        p[x, y, z] = 5 if is_corner else 3
        # Vertical lancet windows every 5 blocks
        if (y - y0) % 6 in (3, 4) and y < y0 + h_body - 2:
            for ox, oz in ((0, -half_w), (0, half_w), (-half_w, 0), (half_w, 0)):
                if 1 <= cx + ox < 63 and 1 <= cz + oz < 63:
                    p[cx + ox, y, cz + oz] = 7

    # Spire roof
    ys = y0 + h_body
    for dy in range(h_spire + 1):
        y = ys + dy
        if y >= 62:
            break
        frac = 1.0 - dy / max(float(h_spire), 1.0)
        rad = (half_w + 1) * frac
        ri = int(math.ceil(rad))
        for dx in range(-ri, ri + 1):
            for dz in range(-ri, ri + 1):
                x, z = cx + dx, cz + dz
                if not (1 <= x < 63 and 1 <= z < 63):
                    continue
                if round_plan:
                    d = math.sqrt(dx * dx + dz * dz)
                    if max(0.0, rad - 1.3) <= d <= rad + 0.35:
                        p[x, y, z] = 6
                else:
                    md = max(abs(dx), abs(dz))
                    if md <= max(0, int(round(rad))) and (md >= max(0, int(round(rad)) - 1) or dy == h_spire):
                        p[x, y, z] = 6
    # Finial tip
    if ys + h_spire + 1 < 62:
        p[cx, ys + h_spire + 1, cz] = 5


# ---------------------------------------------------------------------------
# 12 Museum-Grade Intact Standalone Architectural Archetypes
# ---------------------------------------------------------------------------

def _gen_tang_pagoda(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    cx, cz = 32, 32
    tiers = int(rng.integers(3, 6))
    base_hw = int(rng.integers(12, 17))
    # Courtyard ground + stepped white marble plinth
    _fill_box(p, 6, 0, 6, 58, 1, 58, 1)
    _fill_box(p, cx - base_hw - 3, 1, cz - base_hw - 3, cx + base_hw + 4, 3, cz + base_hw + 4, 2)
    _fill_box(p, cx - base_hw - 1, 3, cz - base_hw - 1, cx + base_hw + 2, 5, cz + base_hw + 2, 2)
    # 4 axial grand entry stairs
    for d in range(4):
        _fill_box(p, cx - 2, 1, cz - base_hw - 5, cx + 3, 4, cz - base_hw - 1, 2)
        _fill_box(p, cx - 2, 1, cz + base_hw + 2, cx + 3, 4, cz + base_hw + 6, 2)

    cur_y = 5
    for t in range(tiers):
        hw = max(4, base_hw - t * 2 - (1 if t > 0 else 0))
        th = int(rng.integers(7, 10)) if t == 0 else int(rng.integers(6, 8))
        if cur_y + th + 6 >= 59:
            break
        _hollow_room(p, cx - hw, cur_y, cz - hw, cx + hw + 1, cur_y + th, cz + hw + 1,
                     wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0 if t == 0 else -1)
        # Outer wraparound wooden balcony gallery
        _fill_box(p, cx - hw - 1, cur_y, cz - hw - 1, cx + hw + 2, cur_y + 1, cz + hw + 2, 5)
        _fill_box(p, cx - hw + 1, cur_y, cz - hw + 1, cx + hw, cur_y + 1, cz + hw, 2)
        # Sweeping upturned corner roof
        eave_hw = hw + 4
        rise = 3 if t < tiers - 1 else min(6, hw + 2)
        _add_pagoda_eave_roof(p, cx, cz, cur_y + th - 1, eave_hw, rise, upturn=True)
        cur_y += th + 2
    # Golden spire finial
    top_y = int(np.nonzero(p.any(axis=(0, 2)))[0].max())
    _fill_box(p, cx, top_y + 1, cz, cx + 1, min(61, top_y + 6), cz + 1, 5)
    # Courtyard pine/garden trees in corners
    for tx, tz in ((11, 11), (52, 11), (11, 52), (52, 52)):
        if rng.random() < 0.7:
            _add_tree(p, tx, 1, tz, int(rng.integers(4, 7)), int(rng.integers(2, 4)), rng)
    cap = f"唐风红墙{tiers}层古塔，朱红立柱宫墙，深青灰瓦重檐飞檐翘角屋顶，汉白玉多层台基与园林庭院 | Tang Dynasty {tiers}-tier Chinese pagoda with crimson walls, upturned dark tiled eaves, white marble stepped plinth and courtyard"
    return p, "tang_imperial", cap


def _gen_suzhou_courtyard(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    # Outer white-walled courtyard perimeter with dark tile cap
    _fill_box(p, 7, 1, 7, 57, 6, 57, 3)
    _fill_box(p, 8, 1, 8, 56, 6, 56, 0)
    _fill_box(p, 7, 6, 7, 57, 7, 57, 6)
    _fill_box(p, 8, 6, 8, 56, 7, 56, 0)
    # Front gatehouse opening
    _fill_box(p, 29, 1, 7, 35, 5, 8, 0)
    _fill_box(p, 27, 6, 6, 37, 8, 9, 6)
    # Main North Hall (two-story Jiangnan mansion with pitched dark-tile roof & stepped gable walls!)
    mh = int(rng.integers(10, 14))
    _hollow_room(p, 16, 1, 36, 48, 1 + mh, 53, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    _add_gable_roof(p, 16, 36, 48, 53, 1 + mh, overhang=2, axis="x", slope=0.9)
    # Flanking East & West Pavilions
    sh = int(rng.integers(7, 10))
    _hollow_room(p, 10, 1, 16, 22, 1 + sh, 33, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=3)
    _add_gable_roof(p, 10, 16, 22, 33, 1 + sh, overhang=1, axis="z", slope=0.9)
    _hollow_room(p, 42, 1, 16, 54, 1 + sh, 33, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=2)
    _add_gable_roof(p, 42, 16, 54, 33, 1 + sh, overhang=1, axis="z", slope=0.9)
    # Central pond + scholar garden trees
    _fill_box(p, 26, 0, 19, 38, 1, 30, 8)
    _add_tree(p, 24, 1, 14, 5, 3, rng)
    _add_tree(p, 39, 1, 32, 6, 3, rng)
    cap = "江南苏州白墙黛瓦中式四合院园林府邸，马头墙正厅配东西厢房、池塘假山与翠绿庭院 | Classical Suzhou Jiangnan courtyard mansion with white plaster walls, dark tiled gable roofs, side pavilions and lotus garden"
    return p, "suzhou_jiangnan", cap


def _gen_gothic_cathedral(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 6, 0, 5, 58, 1, 59, 1)
    cx = 32
    nave_hw = int(rng.integers(9, 12))
    nave_h = int(rng.integers(18, 24))
    z0, z1 = 12, 54
    # Foundation stone plinth
    _fill_box(p, cx - nave_hw - 2, 1, z0 - 2, cx + nave_hw + 3, 3, z1 + 2, 2)
    # Main Nave
    _hollow_room(p, cx - nave_hw, 3, z0, cx + nave_hw + 1, 3 + nave_h, z1, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=5, door_side=0)
    # Steep Gothic Nave Roof
    _add_gable_roof(p, cx - nave_hw, z0, cx + nave_hw + 1, z1, 3 + nave_h, overhang=1, axis="z", slope=1.35)
    # Transept Cross Wing
    tr_z0, tr_z1 = 27, 41
    tr_x0, tr_x1 = cx - nave_hw - 9, cx + nave_hw + 10
    _hollow_room(p, tr_x0, 3, tr_z0, tr_x1, 3 + nave_h - 2, tr_z1, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=-1)
    _add_gable_roof(p, tr_x0, tr_z0, tr_x1, tr_z1, 3 + nave_h - 2, overhang=1, axis="x", slope=1.3)
    # Twin Soaring Front Bell Towers + Pointed Spires!
    tw = int(rng.integers(4, 6))
    th = int(rng.integers(26, 33))
    sh = int(rng.integers(14, 20))
    _add_spire_tower(p, cx - nave_hw - 1, 3, z0 + 2, tw, th, sh, round_plan=False)
    _add_spire_tower(p, cx + nave_hw + 1, 3, z0 + 2, tw, th, sh, round_plan=False)
    # Rose Window centered on front facade
    ry = 3 + int(nave_h * 0.62)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            if dx * dx + dy * dy <= 10:
                p[cx + dx, ry + dy, z0] = 7
    # Flying Buttresses along nave flanks
    for bz in range(z0 + 7, z1 - 3, 7):
        for side in (-1, 1):
            bx = cx + side * (nave_hw + 4)
            _fill_box(p, bx - 1, 3, bz, bx + 2, 3 + nave_h - 4, bz + 2, 5)
            # Flying arch rib connecting buttress to upper nave
            for step in range(4):
                rx = cx + side * (nave_hw + 1 + step)
                ry_b = 3 + nave_h - 3 - step
                _fill_box(p, rx, ry_b, bz, rx + 1, ry_b + 2, bz + 2, 5)
    cap = "中世纪哥特式双尖塔大教堂，高耸石砖双钟楼与深板岩尖顶、飞扶壁、十字翼廊与玫瑰花窗 | Medieval Gothic cathedral with twin soaring spires, flying buttresses, steep dark slate roof, transept and rose window"
    return p, "gothic_cathedral", cap


def _gen_santorini_villa(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    # Stepped Mediterranean limestone cliff terrace
    _fill_box(p, 6, 0, 6, 58, 2, 58, 1)
    _fill_box(p, 10, 2, 16, 54, 6, 54, 2)
    _fill_box(p, 14, 6, 26, 50, 10, 52, 2)
    # Lower infinity plunge pool on front terrace
    _fill_box(p, 14, 1, 9, 34, 2, 15, 8)
    # Main central white stucco volume + iconic cobalt blue dome!
    _hollow_room(p, 20, 10, 28, 44, 23, 48, wall_p=3, pillar_p=3, win_p=7, floor_p=2, win_spacing=5, door_side=0)
    # Flat parapet roof trim
    _fill_box(p, 20, 23, 28, 44, 25, 48, 3)
    _fill_box(p, 21, 23, 29, 43, 25, 47, 0)
    _fill_box(p, 21, 22, 29, 43, 23, 47, 4)
    _add_dome(p, 32, 23, 38, int(rng.integers(7, 10)), stretch_y=0.95, val=6)
    # Flanking asymmetric lower cubic guest wing + smaller secondary blue dome
    _hollow_room(p, 10, 6, 20, 22, 16, 36, wall_p=3, pillar_p=3, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    _fill_box(p, 10, 16, 20, 22, 17, 36, 4)
    _add_dome(p, 16, 17, 28, int(rng.integers(4, 6)), stretch_y=0.9, val=6)
    # East sunlit pergola terrace wing
    _hollow_room(p, 42, 6, 18, 54, 17, 34, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    _fill_box(p, 42, 17, 18, 54, 18, 34, 6)
    # White exterior cliffside staircase
    for s in range(9):
        _fill_box(p, 36, 2 + s, 16 + s, 41, 3 + s, 18 + s, 2)
    cap = "地中海圣托里尼悬崖海景别墅，阶梯露台泳池、纯白石灰石错落体块与鲜艳钴蓝大圆顶 | Mediterranean Santorini cliffside villa with terraced whitewashed cubic walls, vivid cobalt blue domes, arched terrace and pool"
    return p, "santorini_mediterranean", cap


def _gen_alpine_chalet(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 6, 0, 6, 58, 1, 58, 1)
    hw_x = int(rng.integers(12, 16))
    hw_z = int(rng.integers(14, 18))
    cx, cz = 32, 32
    # Heavy stone basement story
    _hollow_room(p, cx - hw_x, 1, cz - hw_z, cx + hw_x + 1, 9, cz + hw_z + 1, wall_p=2, pillar_p=5, win_p=7, floor_p=2, win_spacing=5, door_side=0)
    # Cantilevered timber upper story + wraparound wooden balcony!
    _fill_box(p, cx - hw_x - 3, 9, cz - hw_z - 3, cx + hw_x + 4, 10, cz + hw_z + 4, 5)
    _fill_box(p, cx - hw_x - 3, 10, cz - hw_z - 3, cx + hw_x + 4, 11, cz + hw_z + 4, 7)
    _fill_box(p, cx - hw_x - 2, 10, cz - hw_z - 2, cx + hw_x + 3, 11, cz + hw_z + 3, 0)
    _hollow_room(p, cx - hw_x, 10, cz - hw_z, cx + hw_x + 1, 19, cz + hw_z + 1, wall_p=3, pillar_p=5, win_p=7, floor_p=3, win_spacing=4, door_side=0)
    # Wide sweeping steep A-frame / Alpine chalet gable roof with deep overhang!
    top_y = _add_gable_roof(p, cx - hw_x, cz - hw_z, cx + hw_x + 1, cz + hw_z + 1, 18, overhang=4, axis="z", slope=0.85)
    # Tall stone fireplace chimney piercing the roof
    _fill_box(p, cx + hw_x - 5, 1, cz + 2, cx + hw_x - 2, min(60, top_y + 5), cz + 5, 2)
    # Flanking alpine spruce pine trees
    for tx, tz in ((10, 12), (53, 14), (11, 50), (52, 48)):
        _add_tree(p, tx, 1, tz, int(rng.integers(6, 10)), int(rng.integers(2, 4)), rng)
    cap = "瑞士阿尔卑斯山木石度假木屋，石砌底层与深棕云杉木挑廊阳台、大挑檐坡屋顶、石砌烟囱与冷杉林 | Swiss Alpine timber-and-stone mountain chalet with wraparound wooden balcony, sweeping overhanging gable roof, stone chimney and pine trees"
    return p, "alpine_chalet", cap


def _gen_sakura_castle(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    cx, cz = 32, 32
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    # Outer white castle courtyard wall with corner turrets
    _fill_box(p, 8, 1, 8, 56, 6, 56, 2)
    _fill_box(p, 10, 1, 10, 54, 6, 54, 0)
    _fill_box(p, 8, 6, 8, 56, 9, 56, 3)
    _fill_box(p, 9, 6, 9, 55, 9, 55, 0)
    _fill_box(p, 8, 9, 8, 56, 10, 56, 6)
    _fill_box(p, 9, 9, 9, 55, 10, 55, 0)
    _fill_box(p, 29, 1, 8, 35, 7, 10, 0)  # Gate opening
    # Battered stone rampart base (ishigaki) for main Tenshukaku keep
    for dy in range(9):
        hw = 15 - dy // 3
        _fill_box(p, cx - hw, 1 + dy, cz - hw + 4, cx + hw + 1, 2 + dy, cz + hw + 5, 2)
    # 3 stacked white-walled Tenshukaku castle tiers with flared dark eaves
    cur_y = 10
    for t, (hw, th) in enumerate(((12, 8), (9, 7), (6, 7))):
        _hollow_room(p, cx - hw, cur_y, cz - hw + 4, cx + hw + 1, cur_y + th, cz + hw + 5,
                     wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=-1)
        _add_pagoda_eave_roof(p, cx, cz + 4, cur_y + th - 1, hw + 4, 3 if t < 2 else 5, upturn=True)
        cur_y += th + 2
    # Lush pink Sakura cherry blossom trees framing the courtyard!
    for tx, tz in ((15, 16), (48, 17), (16, 46), (48, 44)):
        _add_tree(p, tx, 1, tz, int(rng.integers(5, 8)), int(rng.integers(3, 5)), rng)
    cap = "日式和风樱花天守阁城堡，斜坡石垣高台、三层白墙黑瓦飞檐天守主城、外郭城墙与盛开粉红樱花树 | Japanese Tenshukaku samurai castle with sloped stone ramparts, multi-tier white plaster walls, dark flared eaves and blooming pink sakura trees"
    return p, "sakura_castle", cap


def _gen_medieval_castle(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    # Outer curtain wall with battlements
    x0, z0, x1, z1 = 10, 10, 54, 54
    wh = int(rng.integers(10, 14))
    _fill_box(p, x0, 1, z0, x1, 1 + wh, z1, 2)
    _fill_box(p, x0 + 3, 1, z0 + 3, x1 - 3, 1 + wh, z1 - 3, 0)
    # Crenelations every 2 blocks on curtain wall top
    for i in range(x0, x1, 2):
        p[i, 1 + wh, z0] = 5; p[i, 1 + wh, z1 - 1] = 5
    for i in range(z0, z1, 2):
        p[x0, 1 + wh, i] = 5; p[x1 - 1, 1 + wh, i] = 5
    # Gatehouse arch
    _fill_box(p, 29, 1, z0, 35, 8, z0 + 3, 0)
    _fill_box(p, 27, 1 + wh, z0 - 1, 37, 1 + wh + 5, z0 + 4, 3)
    # 4 corner cylindrical turrets with conical roofs
    r_tur = int(rng.integers(4, 6))
    for tx, tz in ((x0 + 1, z0 + 1), (x1 - 2, z0 + 1), (x0 + 1, z1 - 2), (x1 - 2, z1 - 2)):
        _add_spire_tower(p, tx, 1, tz, r_tur, wh + 8, int(rng.integers(8, 12)), round_plan=True)
    # Tall Central Citadel Keep with gable roof & watchtower
    _hollow_room(p, 22, 1, 24, 42, 26, 44, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    _add_gable_roof(p, 22, 24, 42, 44, 26, overhang=1, axis="x", slope=1.0)
    _add_spire_tower(p, 38, 22, 40, 4, 14, 10, round_plan=False)
    cap = "欧洲中世纪石砌骑士城堡要塞，四角圆塔配尖锥屋顶、城垛围墙、拱门箭楼与高耸中央主堡 | Medieval European stone castle fortress with four corner round turrets, crenelated curtain walls, gatehouse and tall central keep"
    return p, "medieval_timber_keep", cap


def _gen_modern_villa(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 6, 0, 6, 58, 1, 58, 1)
    # Reflecting swimming pool
    _fill_box(p, 12, 0, 10, 36, 1, 20, 8)
    # Ground floor modern glass pavilion
    _hollow_room(p, 14, 1, 22, 50, 11, 46, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=3, door_side=0)
    # Wide glass window wall facing pool
    _fill_box(p, 17, 2, 22, 47, 10, 23, 7)
    # Cantilevered flat overhanging roof slab
    _fill_box(p, 11, 11, 19, 53, 13, 49, 6)
    # Second floor asymmetric cantilevered white box volume
    _hollow_room(p, 22, 13, 18, 52, 23, 40, wall_p=4, pillar_p=5, win_p=7, floor_p=2, win_spacing=3, door_side=-1)
    _fill_box(p, 25, 14, 18, 49, 22, 19, 7)
    _fill_box(p, 20, 23, 16, 54, 25, 42, 6)
    # Rooftop glass terrace railing + third-floor studio penthouse
    _fill_box(p, 12, 13, 40, 24, 15, 48, 7)
    _fill_box(p, 13, 13, 41, 23, 15, 47, 0)
    if rng.random() < 0.65:
        _hollow_room(p, 32, 25, 24, 48, 33, 38, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=3, door_side=-1)
        _fill_box(p, 30, 33, 22, 50, 35, 40, 6)
    _add_tree(p, 10, 1, 48, 5, 3, rng)
    _add_tree(p, 53, 1, 14, 6, 3, rng)
    cap = "现代极简悬挑玻璃豪华别墅，大面积落地玻璃幕墙、不对称悬浮平屋顶露台与泳池花园 | Modern minimalist luxury concrete-and-glass villa with cantilevered upper volumes, floor-to-ceiling windows, flat terrace roof and pool"
    return p, "modern_villa", cap


def _gen_classical_temple(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 6, 0, 6, 58, 1, 58, 1)
    # 3-step marble crepidoma platform
    for s in range(3):
        _fill_box(p, 11 + s, 1 + s, 9 + s, 53 - s, 2 + s, 55 - s, 2)
    # Inner cella sanctuary
    _hollow_room(p, 21, 4, 18, 43, 21, 46, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=6, door_side=0)
    # Peripteral fluted marble colonnade all around!
    for x in range(15, 50, 5):
        _fill_box(p, x, 4, 13, x + 2, 21, 15, 5)
        _fill_box(p, x, 4, 49, x + 2, 21, 51, 5)
    for z in range(18, 47, 5):
        _fill_box(p, 15, 4, z, 17, 21, z + 2, 5)
        _fill_box(p, 47, 4, z, 49, 21, z + 2, 5)
    # Classical entablature cornice
    _fill_box(p, 14, 21, 12, 50, 24, 52, 5)
    _fill_box(p, 16, 21, 14, 48, 24, 50, 0)
    # Low-pitched classical triangular pediment roof
    _add_gable_roof(p, 15, 13, 49, 51, 24, overhang=1, axis="z", slope=0.45)
    cap = "古希腊罗马大理石帕特农神庙，多层汉白玉石阶台基、四周宏伟石柱柱廊与经典三角形山花屋顶 | Classical Greco-Roman marble temple with stepped crepidoma plinth, peripteral colonnade and low-pitched triangular pediment roof"
    return p, "classical_marble", cap


def _gen_mayan_pyramid(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    cx, cz = 32, 32
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    tiers = int(rng.integers(5, 8))
    cur_y = 1
    for t in range(tiers):
        hw = 24 - t * 3
        if hw < 6:
            break
        th = 4
        _fill_box(p, cx - hw, cur_y, cz - hw, cx + hw + 1, cur_y + th, cz + hw + 1, 3 if t % 2 == 0 else 2)
        # Decorative red sandstone cornice band on each step!
        _fill_box(p, cx - hw, cur_y + th - 1, cz - hw, cx + hw + 1, cur_y + th, cz + hw + 1, 5)
        _fill_box(p, cx - hw + 1, cur_y + th - 1, cz - hw + 1, cx + hw, cur_y + th, cz + hw, 3)
        cur_y += th
    # 4 grand axial ceremonial staircases ascending all 4 faces!
    for s in range(cur_y - 1):
        dist = 25 - int(s * 21 / max(cur_y - 1, 1))
        _fill_box(p, cx - 3, 1 + s, cz - dist - 1, cx + 4, 2 + s, cz - dist + 2, 4)
        _fill_box(p, cx - 3, 1 + s, cz + dist - 1, cx + 4, 2 + s, cz + dist + 2, 4)
        _fill_box(p, cx - dist - 1, 1 + s, cz - 3, cx - dist + 2, 2 + s, cz + 4, 4)
        _fill_box(p, cx + dist - 1, 1 + s, cz - 3, cx + dist + 2, 2 + s, cz + 4, 4)
    # Summit golden temple shrine
    sh_hw = max(5, 24 - (tiers - 1) * 3 - 1)
    _hollow_room(p, cx - sh_hw, cur_y, cz - sh_hw, cx + sh_hw + 1, cur_y + 8, cz + sh_hw + 1, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    _add_pagoda_eave_roof(p, cx, cz, cur_y + 8, sh_hw + 1, 4, upturn=False)
    cap = "玛雅黄金太阳神庙阶梯金字塔，多层砂岩阶梯主体、四面宏伟祭祀石阶与顶部镀金神殿 | Mayan stepped sandstone sun pyramid temple with tiered stone plinths, four axial ceremonial staircases and crowning summit shrine"
    return p, "desert_mayan_temple", cap


def _gen_islamic_palace(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    cx, cz = 32, 32
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    _fill_box(p, 10, 1, 10, 54, 3, 54, 2)
    # Main square domed prayer hall / palace pavilion
    _hollow_room(p, 18, 3, 18, 46, 20, 46, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=5, door_side=0)
    # Grand front Iwan arched entrance portal
    _fill_box(p, 26, 3, 15, 38, 23, 19, 4)
    _fill_box(p, 28, 3, 15, 36, 17, 19, 0)
    # Central turquoise bulbous dome + flanking minor domes
    _add_dome(p, cx, 20, cz, int(rng.integers(10, 13)), stretch_y=1.15, val=6)
    # 4 corner slender minarets with domed caps
    for mx, mz in ((13, 13), (50, 13), (13, 50), (50, 50)):
        _add_spire_tower(p, mx, 3, mz, 2, int(rng.integers(28, 36)), 7, round_plan=True)
    # Courtyard reflecting pool
    _fill_box(p, 29, 1, 7, 35, 3, 14, 8)
    cap = "伊斯兰波斯青铜穹顶宫殿清真寺，宏伟砂岩拱门、中央大青绿色穹顶与四角修长宣礼塔 | Persian Islamic sandstone palace with grand arched iwan portal, majestic turquoise central dome, four slender minarets and courtyard pool"
    return p, "islamic_turquoise", cap


def _gen_redbrick_academy(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    # U-shaped European Red-Brick Academy / Victorian University Hall!
    h_main = int(rng.integers(15, 20))
    _hollow_room(p, 12, 1, 28, 52, 1 + h_main, 48, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    # Horizontal stone belt course mid-facade
    mid_y = 1 + h_main // 2
    _fill_box(p, 12, mid_y, 28, 52, mid_y + 1, 48, 5)
    _fill_box(p, 13, mid_y, 29, 51, mid_y + 1, 47, 0)
    _add_gable_roof(p, 12, 28, 52, 48, 1 + h_main, overhang=1, axis="x", slope=0.95)
    # Two forward-projecting wings framing a lawn quadrangle!
    h_w = h_main - 2
    _hollow_room(p, 12, 1, 14, 24, 1 + h_w, 30, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=3)
    _add_gable_roof(p, 12, 14, 24, 30, 1 + h_w, overhang=1, axis="z", slope=0.95)
    _hollow_room(p, 40, 1, 14, 52, 1 + h_w, 30, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=2)
    _add_gable_roof(p, 40, 14, 52, 30, 1 + h_w, overhang=1, axis="z", slope=0.95)
    # Central clock / bell tower rising above main hall
    _add_spire_tower(p, 32, 1 + h_main, 38, 4, 11, 10, round_plan=False)
    # Courtyard fountain
    _fill_box(p, 30, 1, 19, 34, 2, 23, 8)
    cap = "欧洲古典红砖大学学院建筑，U形合围草坪庭院、白色石材腰线与门廊、深灰石板坡屋顶与中央钟楼 | Classic European red-brick university academy with U-shaped courtyard wings, crisp white stone belt trim, dark slate gable roofs and central clock tower"
    return p, "european_redbrick", cap


def _gen_artdeco_grand_hall(rng: np.random.Generator) -> Tuple[np.ndarray, str, str]:
    p = np.zeros((64, 64, 64), dtype=np.uint8)
    _fill_box(p, 5, 0, 5, 59, 1, 59, 1)
    # Grand Art Deco stepped marble podium
    _fill_box(p, 10, 1, 10, 54, 4, 54, 2)
    # Lower opulent ballroom hall with golden exterior pilasters
    _hollow_room(p, 14, 4, 16, 50, 20, 48, wall_p=3, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=0)
    for x in range(14, 51, 6):
        _fill_box(p, x, 4, 15, x + 2, 20, 17, 5)
        _fill_box(p, x, 4, 47, x + 2, 20, 49, 5)
    # Stepped Art Deco setback second tier + royal blue roof terrace!
    _fill_box(p, 13, 20, 15, 51, 22, 49, 6)
    _hollow_room(p, 20, 22, 22, 44, 38, 42, wall_p=4, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=-1)
    _fill_box(p, 19, 38, 21, 45, 40, 43, 6)
    # Crowning Art Deco golden spire crown
    _hollow_room(p, 26, 40, 27, 38, 49, 37, wall_p=5, pillar_p=5, win_p=7, floor_p=2, win_spacing=4, door_side=-1)
    _add_dome(p, 32, 49, 32, 5, stretch_y=1.2, val=6)
    _fill_box(p, 32, 55, 32, 33, 60, 33, 5)
    cap = "装饰艺术黄金宫殿大剧院，多层阶梯退台大理石外墙、璀璨金色立柱浮雕与皇家蓝穹顶 | Opulent Art Deco golden palace hall with stepped marble setbacks, shimmering gold pilasters and royal blue crown roof"
    return p, "gilded_artdeco", cap


ARCHETYPE_GENERATORS = [
    ("tang_pagoda", _gen_tang_pagoda),
    ("suzhou_courtyard", _gen_suzhou_courtyard),
    ("gothic_cathedral", _gen_gothic_cathedral),
    ("santorini_villa", _gen_santorini_villa),
    ("alpine_chalet", _gen_alpine_chalet),
    ("sakura_castle", _gen_sakura_castle),
    ("medieval_castle", _gen_medieval_castle),
    ("modern_villa", _gen_modern_villa),
    ("classical_temple", _gen_classical_temple),
    ("mayan_pyramid", _gen_mayan_pyramid),
    ("islamic_palace", _gen_islamic_palace),
    ("redbrick_academy", _gen_redbrick_academy),
    ("artdeco_grand_hall", _gen_artdeco_grand_hall),
]


def sample_synthetic_building(
    archetype_idx: int,
    seed: int,
    vocab: BlockVocab = DEFAULT_VOCAB,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """
    Generate one 100% intact 64^3 architectural building with exact ground-truth blocks, states,
    9-class architectural part labels, palette key, and bilingual Chinese+English caption!
    """
    rng = np.random.default_rng(seed)
    name, fn = ARCHETYPE_GENERATORS[archetype_idx % len(ARCHETYPE_GENERATORS)]
    parts, style_key, caption = fn(rng)
    # Apply random 90-deg rotation, random mirror & subtle XY shift (-3..+3) for rich spatial diversity!
    rot_k = int(rng.integers(0, 4))
    if rot_k > 0:
        parts = np.ascontiguousarray(np.rot90(parts, k=rot_k, axes=(0, 2)))
    if rng.random() < 0.5:
        parts = np.ascontiguousarray(parts[::-1, :, :])
    dx = int(rng.integers(-3, 4))
    dz = int(rng.integers(-3, 4))
    if dx != 0 or dz != 0:
        shifted = np.zeros_like(parts)
        sx0, sx1 = max(0, -dx), min(64, 64 - dx)
        tx0, tx1 = max(0, dx), min(64, 64 + dx)
        sz0, sz1 = max(0, -dz), min(64, 64 - dz)
        tz0, tz1 = max(0, dz), min(64, 64 + dz)
        shifted[tx0:tx1, :, tz0:tz1] = parts[sx0:sx1, :, sz0:sz1]
        parts = shifted
    occ = parts > 0
    bg, sg, _ = compile_parts_to_mc(
        occ, parts, vocab=vocab, palette=select_master_palette(style_key=style_key),
        regularize=False, compile_stairs_slabs=True,
    )
    return bg, sg, parts, name, caption
