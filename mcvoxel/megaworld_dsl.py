"""
Ouranos-MegaWorld 1024³ Engine (`mcvoxel/megaworld_dsl.py`).

One-click 1024x1024x1024 Minecraft Java Edition 1.21.11 World Builder with automatic
Height-Unlocker Datapack (Y=-64..1023 -> 1,088 blocks vertical span, or up to 2,048!).

Architecture:
  - **External Backend & Unverified Fallback Notice**: Originally backed by an external
    `wonders_core.WonderCanvas` module whose original source file was lost. When external
    `wonders_core` is not present (via `PYTHONPATH` or `MCVOXEL_WONDERS_CORE_DIR`), this module
    falls back to the attached reconstructed shim `mcvoxel/wonders_core_compat.py`
    (**后补兼容文件，未经 Minecraft 客户端实际验证 / unverified reconstructed fallback**).
    For a 100% self-contained `.mca` exporter, see `mcvoxel/mca_writer.py` and `scripts/generate_megaworld.py`.
  - Vectorized NumPy 1024x1024 macro terrain generator (<2s for 1,048,576 columns!) with 360-degree
    seamless edge tapering into surrounding superflat terrain.
  - Bridges seamlessly to `Ouranos-ArchDSL` (`stamp_arch_dsl`) so ANY intricate architectural
    masterpiece (lighthouses, pagodas, museums, observatories, cyberpunk towers, steampunk clocktowers)
    stamps directly into the 1024³ world with exact 1.21.11 blockstates & slope-hugging foundations!
  - Adds colossal macro primitives: `mega_sky_island` (hovering up to Y=900!), `mega_spire` (300-700
    blocks tall!), `mega_bridge` (200-500 block mountain/sky span!), `mega_waterfall`, `district_cluster`
    (slope-hugging town districts), and `forest_scatter` (hundreds of 6-connected organic trees).
  - Outputs:
      1. Playable Minecraft 1.21.11 Save Folder (with pre-enabled Height-1088/2048 datapack!)
      2. Ready-to-install `.zip` world archive
      3. 1024x1024 Shaded Satellite Top-Down Map PNG
      4. 4-View 3D Isometric Overview PNG (for instant visual QA & self-critique)
      5. 128³ Macro-LOD `.schem` + `.megaworld.json` for 60 FPS WebGL inspection in Artismix Studio!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

# Optional external backend `wonders_core`; falls back to reconstructed unverified compat shim if absent
_WONDERS_CORE_DIR = os.environ.get("MCVOXEL_WONDERS_CORE_DIR", "")
if _WONDERS_CORE_DIR and os.path.isdir(_WONDERS_CORE_DIR) and _WONDERS_CORE_DIR not in sys.path:
    sys.path.insert(0, _WONDERS_CORE_DIR)

try:
    import wonders_core as wc  # type: ignore[import-not-found]
    USING_RECONSTRUCTED_COMPAT = False
except ImportError:
    from . import wonders_core_compat as wc
    USING_RECONSTRUCTED_COMPAT = True

from .vocab import BlockVocab, DEFAULT_VOCAB, decode_geom_state
from .arch_dsl import compile_arch_dsl, _hash_noise
from .exporter import export_sponge_schem_v3, render_4view_preview


def _build_state_spec(bname: str, state_id: int) -> str:
    """Convert canonical Ouranos block name + compact geom_state int -> full MC 1.21.11 blockstate string."""
    props = decode_geom_state(bname, state_id)
    if not props:
        return bname
    pstr = ",".join(f"{k}={v}" for k, v in sorted(props.items()))
    return f"{bname}[{pstr}]"


def _estimate_peak_y(bp: Dict[str, Any], default_max: int = 511) -> int:
    """Inspect a MegaWorld blueprint to pick lean-RAM `grid_y1` covering every mountain, sky island & spire."""
    peak = 180
    for op in bp.get("ops", []):
        if not isinstance(op, dict):
            continue
        kind = str(op.get("op", "")).lower()
        if kind == "macro_terrain":
            peak = max(peak, int(op.get("base_y", 64)) + int(op.get("peak_height", 180)) + 24)
        elif kind == "mega_sky_island":
            peak = max(peak, int(op.get("top_y", 360)) + 40)
        elif kind == "mega_spire":
            peak = max(peak, int(op.get("y", 64)) + int(op.get("h", 300)) + 32)
        elif kind == "mega_bridge":
            peak = max(peak, max(int(op.get("y1", 80)), int(op.get("y2", 80))) + int(op.get("arch_rise", 20)) + 24)
        elif kind == "stamp_arch_dsl":
            sz = op.get("blueprint", {}).get("size", [96, 96, 96])
            hy = int(sz[1]) if isinstance(sz, (list, tuple)) and len(sz) == 3 else 96
            wy = op.get("wy", op.get("y", 120))
            wy_i = int(wy) if isinstance(wy, (int, float)) else 260
            peak = max(peak, wy_i + hy + 16)
    return min(default_max, peak)


class MegaWorldBuilder:
    """1024x1024x1024 Height-Unlocker World Engine backed by WonderCanvas."""

    def __init__(
        self,
        w: int = 1024,
        d: int = 1024,
        max_y: int = 1023,
        min_y: int = -64,
        grid_y1: Optional[int] = None,
        seed: int = 2026,
        vocab: BlockVocab = DEFAULT_VOCAB,
        biomes: Optional[List[str]] = None,
    ):
        w = max(128, (int(w) // 16) * 16)
        d = max(128, (int(d) // 16) * 16)
        max_y = max(319, ((int(max_y) + 1) // 16) * 16 - 1)
        x0, z0 = -(w // 2), -(d // 2)
        if grid_y1 is None:
            grid_y1 = max_y
        else:
            grid_y1 = min(max_y, max(127, ((int(grid_y1) + 1) // 16) * 16 - 1))

        self.w, self.d = w, d
        self.x0, self.z0 = x0, z0
        self.min_y, self.max_y = min_y, max_y
        self.grid_y1 = grid_y1
        self.seed = int(seed)
        self.vocab = vocab
        self.water_y = 64

        if USING_RECONSTRUCTED_COMPAT:
            warnings.warn(
                "External `wonders_core` was not found; falling back to `mcvoxel/wonders_core_compat.py` "
                "(reconstructed replacement for lost original source — NOT empirically verified in-game / "
                "由于原 wonders_core 源文件丢失，当前使用后补重构兼容文件，未经实际客户端验证).",
                RuntimeWarning,
                stacklevel=2,
            )

        self.cv = wc.WonderCanvas(
            w=w, d=d, x0=x0, z0=z0,
            min_y=min_y, max_y=max_y,
            grid_y0=0, grid_y1=grid_y1,
            biome_list=biomes or ["minecraft:plains", "minecraft:meadow", "minecraft:cherry_grove", "minecraft:snowy_peaks", "minecraft:ocean"],
        )
        # Cached 2D terrain surface heightfield [d, w] for O(1) grounding & town placement
        self.heightmap = np.full((d, w), 64, dtype=np.int32)
        self.reserved_circles: List[Tuple[float, float, float]] = []
        self.spawn_point: Tuple[int, int, int] = (0, 72, 180)
        self.op_logs: List[str] = []

    def _to_idx(self, wx: int, wz: int) -> Tuple[int, int]:
        return max(0, min(self.w - 1, int(wx) - self.x0)), max(0, min(self.d - 1, int(wz) - self.z0))

    def surface_y(self, wx: int, wz: int) -> int:
        ix, iz = self._to_idx(wx, wz)
        return int(self.heightmap[iz, ix])

    def set_raw(self, wx: int, wy: int, wz: int, bid: int) -> None:
        ix = wx - self.x0
        iz = wz - self.z0
        if 0 <= ix < self.w and 0 <= iz < self.d and 0 <= wy <= self.grid_y1:
            self.cv.grid[wy, iz, ix] = bid

    def ground_column(self, wx: int, y_start: int, wz: int, bid: int, max_drop: int = 24) -> None:
        ix = wx - self.x0
        iz = wz - self.z0
        if not (0 <= ix < self.w and 0 <= iz < self.d):
            return
        water_id = self.cv.bid("water")
        for py in range(min(self.grid_y1, y_start - 1), max(-1, y_start - 1 - max_drop), -1):
            cur = int(self.cv.grid[py, iz, ix])
            if cur != 0 and cur != water_id:
                break
            self.cv.grid[py, iz, ix] = bid

    # -------------------------------------------------------------------------
    # MACRO WORLD OPS (VECTORIZED FOR 1024x1024 SPEED!)
    # -------------------------------------------------------------------------

    def op_macro_terrain(self, op: Dict[str, Any]) -> None:
        """Vectorized NumPy 1024x1024 landscape with 360-degree seamless edge taper to flat outer terrain."""
        t0 = time.time()
        profile = str(op.get("profile", "alpine_peaks")).lower()
        base_y = int(op.get("base_y", 64))
        water_y = int(op.get("water_y", base_y))
        self.water_y = water_y
        peak_h = int(op.get("peak_height", 260))
        snow_y = int(op.get("snow_y", base_y + int(peak_h * 0.62)))
        seed = int(op.get("seed", self.seed))

        top_blk = str(op.get("top", "grass_block"))
        sub_blk = str(op.get("sub", "dirt"))
        rock_blk = str(op.get("rock", "stone"))
        cliff_blk = str(op.get("cliff", "andesite"))
        snow_blk = str(op.get("snow", "snow_block"))
        sand_blk = str(op.get("sand", "sand"))

        yy, xx = np.mgrid[0:self.d, 0:self.w].astype(np.float32)
        cx, cz = self.w * 0.5, self.d * 0.5
        nx = (xx - cx) / max(1.0, self.w * 0.5)
        nz = (yy - cz) / max(1.0, self.d * 0.5)
        rad = np.sqrt(nx * nx + nz * nz)

        # 360-degree smooth radial edge taper (zero box/frame cliff edges!)
        n_edge = wc.fbm_2d(self.d, self.w, [(160.0, 0.7), (70.0, 0.3)], seed=seed + 13)
        rad_jit = np.clip(rad + (n_edge - 0.5) * 0.14, 0.0, 1.5)
        edge_taper = 1.0 - wc.smoothstep(0.68, 0.96, rad_jit)

        f_macro = wc.fbm_2d(self.d, self.w, [(240.0, 0.55), (110.0, 0.28), (48.0, 0.12), (20.0, 0.05)], seed=seed)
        r_ridge = wc.ridged_2d(self.d, self.w, [(200.0, 0.55), (95.0, 0.30), (42.0, 0.15)], seed=seed + 7)

        if profile == "archipelago":
            # Central majestic mountain island + turquoise shallow lagoon + outer ring islands!
            ring = np.exp(-((rad_jit - 0.52) / 0.14) ** 2) * 0.45
            core = np.exp(-(rad_jit / 0.28) ** 2) * 1.0
            h_f = (water_y - 10.0) + edge_taper * (
                12.0 * f_macro
                + core * (peak_h * (0.45 + 0.55 * r_ridge))
                + ring * (peak_h * 0.38 * f_macro)
            )
            # Smoothly blend sea floor at map boundary to flat plain/water_y
            h_f = h_f * edge_taper + float(water_y - 3) * (1.0 - edge_taper)
        elif profile == "floating_realm":
            # Lush emerald valley & tranquil sea ring beneath floating sky continents!
            basin = wc.smoothstep(0.18, 0.52, rad_jit)
            rim_peaks = np.exp(-((rad_jit - 0.62) / 0.16) ** 2) * (peak_h * 0.55 * r_ridge)
            h_f = float(base_y - 6) + edge_taper * (14.0 * f_macro + basin * 10.0 + rim_peaks)
            h_f = h_f * edge_taper + float(base_y) * (1.0 - edge_taper)
        elif profile == "canyon_mesa":
            # Dramatic terraced red sandstone plateaus carved by a deep central meandering river gorge!
            river_x = cx + np.sin(yy * 0.011) * (self.w * 0.14) + (f_macro - 0.5) * 60.0
            dist_riv = np.abs(xx - river_x)
            gorge = wc.smoothstep(24.0, 95.0, dist_riv)
            raw_mesa = (0.35 + 0.65 * f_macro) * peak_h * gorge * edge_taper
            # Quantize into natural stepped mesa terraces (every 18 blocks!)
            stepped = np.floor(raw_mesa / 18.0) * 18.0 + np.clip((raw_mesa % 18.0) * 1.4, 0.0, 18.0) * 0.25
            h_f = float(base_y - 8) + stepped + (1.0 - gorge) * 2.0
            h_f = h_f * edge_taper + float(base_y) * (1.0 - edge_taper)
        elif profile == "flat_imperial":
            # Ceremonial gently rolling imperial basin with distant dramatic mountain amphitheater backdrop!
            back_mtn = wc.smoothstep(-0.15, -0.65, nz) * edge_taper * (peak_h * (0.4 + 0.6 * r_ridge))
            h_f = float(base_y) + edge_taper * ((f_macro - 0.45) * 10.0 + back_mtn)
        else:
            # Default: alpine_peaks — towering sharp mountain ring & central valley citadel plateau!
            valley_mask = wc.smoothstep(0.14, 0.42, rad_jit)
            center_plat = np.exp(-(rad_jit / 0.20) ** 2) * 22.0
            mountains = valley_mask * edge_taper * (peak_h * (0.35 * f_macro + 0.65 * (r_ridge ** 1.35)))
            h_f = float(base_y) + edge_taper * ((f_macro - 0.4) * 14.0 + center_plat) + mountains

        hm = np.clip(np.rint(h_f).astype(np.int32), 4, self.grid_y1 - 8)
        self.heightmap = hm

        # Optional flat central plaza terrace carving
        if op.get("center_plaza_r", 0) > 0:
            pr = float(op["center_plaza_r"])
            py = int(op.get("center_plaza_y", int(hm[self.d // 2, self.w // 2])))
            p_cx = int(op.get("center_plaza_cx", 0)) - self.x0
            p_cz = int(op.get("center_plaza_cz", 0)) - self.z0
            dist_p = np.sqrt((xx - p_cx) ** 2 + (yy - p_cz) ** 2)
            blend = 1.0 - wc.smoothstep(pr * 0.72, pr * 1.18, dist_p)
            hm = np.rint(hm * (1.0 - blend) + py * blend).astype(np.int32)
            self.heightmap = hm

        # Compute slope magnitude for realistic exposed rock cliffs vs grassy meadows
        gx = np.abs(np.diff(hm, axis=1, prepend=hm[:, :1]))
        gz = np.abs(np.diff(hm, axis=0, prepend=hm[:1, :]))
        slope = np.maximum(gx, gz)

        id_rock = self.cv.bid(rock_blk)
        id_cliff = self.cv.bid(cliff_blk)
        id_sub = self.cv.bid(sub_blk)
        id_top = self.cv.bid(top_blk)
        id_snow = self.cv.bid(snow_blk)
        id_sand = self.cv.bid(sand_blk)
        id_water = self.cv.bid("water")
        id_bed = self.cv.bid("bedrock")

        # Ultra-fast Y-slice vectorized fill (only iterates Y from 0..max_h instead of 1M Python cells!)
        y_max_hm = int(hm.max())
        grid = self.cv.grid
        grid[0, :, :] = id_bed
        y_hi_fill = max(y_max_hm, water_y)
        for y in range(1, min(self.grid_y1 + 1, y_hi_fill + 1)):
            solid = hm >= y
            if not solid.any() and y > water_y:
                break
            if solid.any():
                is_surf = (hm == y)
                is_sub = (hm > y) & (hm <= y + 3) & (slope <= 2)
                row = grid[y]
                row[solid] = id_rock
                if is_sub.any():
                    row[is_sub & (hm > water_y + 1)] = id_sub
                if is_surf.any():
                    # Snow peaks / rocky cliffs / coastal sandy beaches / lush meadows
                    row[is_surf] = id_top
                    row[is_surf & (slope >= 2)] = id_cliff
                    if profile == "archipelago":
                        row[is_surf & (hm <= water_y + 2)] = id_sand
                    else:
                        row[is_surf & (hm < water_y)] = id_sand
                    if y >= snow_y:
                        row[is_surf & (slope <= 3)] = id_snow
            if y <= water_y:
                wmask = hm < y
                if wmask.any():
                    grid[y][wmask] = id_water

        # Assign biomes cleanly
        b_snow = self.cv.biome_list.index("minecraft:snowy_peaks") if "minecraft:snowy_peaks" in self.cv.biome_list else 0
        b_ocean = self.cv.biome_list.index("minecraft:ocean") if "minecraft:ocean" in self.cv.biome_list else 0
        hm4 = hm[::4, ::4]
        self.cv.biomes[hm4 >= snow_y] = b_snow
        self.cv.biomes[hm4 < water_y - 1] = b_ocean
        self.op_logs.append(f"macro_terrain({profile}): y={int(hm.min())}..{y_max_hm} in {time.time()-t0:.2f}s")

    def op_mega_sky_island(self, op: Dict[str, Any]) -> None:
        """Colossal floating sky continent (up to 300 wide, hovering at Y=250..900!) with craggy roots & crystals."""
        t0 = time.time()
        cx = int(op.get("cx", 0))
        cz = int(op.get("cz", 0))
        top_y = int(op.get("top_y", 360))
        rx = max(16.0, float(op.get("rx", 75)))
        rz = max(16.0, float(op.get("rz", rx)))
        depth = max(20, int(op.get("depth", 95)))
        top_id = self.cv.bid(str(op.get("top", "grass_block")))
        alt_id = self.cv.bid(str(op.get("top_alt", "moss_block")))
        dirt_id = self.cv.bid(str(op.get("sub", "dirt")))
        rock_id = self.cv.bid(str(op.get("rock", "stone")))
        cliff_id = self.cv.bid(str(op.get("cliff", "deepslate")))
        crys_id = self.cv.bid(str(op.get("crystal", "sea_lantern")))

        x0 = max(self.x0 + 2, int(cx - rx - 8))
        x1 = min(self.x0 + self.w - 3, int(cx + rx + 8))
        z0 = max(self.z0 + 2, int(cz - rz - 8))
        z1 = min(self.z0 + self.d - 3, int(cz + rz + 8))
        iw, id_ = x1 - x0 + 1, z1 - z0 + 1
        if iw <= 0 or id_ <= 0:
            return

        yy, xx = np.mgrid[z0:z1+1, x0:x1+1].astype(np.float32)
        n1 = wc.fbm_2d(id_, iw, [(42.0, 0.6), (18.0, 0.4)], seed=self.seed + abs(cx) + 17)
        n2 = wc.ridged_2d(id_, iw, [(28.0, 0.6), (12.0, 0.4)], seed=self.seed + abs(cz) + 31)
        r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cz) / rz) ** 2) + (n1 - 0.5) * 0.24
        inside = r <= 1.0

        # Craggy tapering mountain-root underside!
        cone = np.clip(1.0 - np.clip(r, 0.0, 1.0) ** 1.35, 0.0, 1.0)
        bot_f = top_y - (cone * depth * (0.65 + 0.55 * n2))
        surf_f = top_y + np.where(r < 0.75, (n1 - 0.45) * 4.0, 0.0)
        bot_y = np.clip(np.rint(bot_f).astype(np.int32), 4, self.grid_y1 - 2)
        surf_y = np.clip(np.rint(surf_f).astype(np.int32), 4, self.grid_y1 - 2)

        ix0, iz0 = x0 - self.x0, z0 - self.z0
        y_lo = int(bot_y[inside].min()) if inside.any() else top_y
        y_hi = int(surf_y[inside].max()) if inside.any() else top_y
        grid = self.cv.grid
        for y in range(max(1, y_lo), min(self.grid_y1 + 1, y_hi + 1)):
            m = inside & (y >= bot_y) & (y <= surf_y)
            if not m.any():
                continue
            sl = grid[y, iz0:iz0+id_, ix0:ix0+iw]
            sl[m] = rock_id
            sl[m & (y < top_y - depth * 0.45)] = cliff_id
            sl[m & (y >= surf_y - 2) & (y < surf_y)] = dirt_id
            sl[m & (y == surf_y)] = top_id
            sl[m & (y == surf_y) & (n2 > 0.72)] = alt_id
            if op.get("crystals", True):
                sl[m & (y == bot_y) & (r < 0.55) & (n2 > 0.80)] = crys_id

        self.cv.mark_intentionally_floating(x0, y_lo, z0, x1, y_hi + 40, z1, label="mega_sky_island")
        self.op_logs.append(f"mega_sky_island(cx={cx},cz={cz},top_y={top_y},r={rx:.0f}) in {time.time()-t0:.2f}s")

    def op_mega_spire(self, op: Dict[str, Any]) -> None:
        """Colossal 150-700 block tall architectural spire / celestial tower / citadel monolith!"""
        t0 = time.time()
        cx = int(op.get("cx", 0))
        cz = int(op.get("cz", 0))
        y0 = int(op.get("y", self.surface_y(cx, cz)))
        h = max(40, min(self.grid_y1 - y0 - 8, int(op.get("h", 340))))
        r_bot = max(10.0, float(op.get("r_bottom", 34)))
        r_top = max(2.0, float(op.get("r_top", 3.5)))
        wall_id = self.cv.bid(str(op.get("wall", "smooth_quartz")))
        pil_id = self.cv.bid(str(op.get("pillar", "quartz_pillar")))
        trim_id = self.cv.bid(str(op.get("trim", "gold_block")))
        win_id = self.cv.bid(str(op.get("window", "cyan_stained_glass")))
        glow_id = self.cv.bid(str(op.get("glow", "sea_lantern")))
        roof_id = self.cv.bid(str(op.get("roof", "prismarine_bricks")))
        ribs = int(op.get("ribs", 8))
        ring_every = max(24, int(op.get("ring_every", 48)))
        twist = float(op.get("twist", 0.0))  # Optional sculptural helical twist!

        # Ground base cleanly into mountain/terrain
        rb_i = int(math.ceil(r_bot)) + 2
        for dx in range(-rb_i, rb_i + 1):
            for dz in range(-rb_i, rb_i + 1):
                if math.hypot(dx, dz) <= r_bot + 0.5:
                    self.ground_column(cx + dx, y0, cz + dz, wall_id, max_drop=24)

        for dy in range(h):
            y = y0 + dy
            if y > self.grid_y1:
                break
            t = dy / max(1.0, float(h - 1))
            # Graceful concave architectural taper + stepped setback ledges
            r = r_bot * ((1.0 - t) ** 0.85) + r_top * (t ** 0.85)
            if t > 0.82:
                # Tall needle crown spire
                u_sp = (t - 0.82) / 0.18
                r = r * (1.0 - u_sp * 0.85)
            is_ring = (dy > 10 and dy < h * 0.82 and dy % ring_every in (0, 1, 2))
            is_balcony = (dy > 20 and dy < h * 0.78 and dy % (ring_every * 2) == 0)
            r_eff = r + (3.5 if is_balcony else (1.2 if is_ring else 0.0))
            ri = int(math.ceil(r_eff)) + 2

            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    dist = math.hypot(dx, dz)
                    if dist > r_eff + 0.5:
                        continue
                    if is_balcony and dist >= r - 1.0:
                        self.set_raw(cx + dx, y, cz + dz, trim_id if dist >= r_eff - 0.6 else wall_id)
                        if dist >= r_eff - 0.8:
                            self.set_raw(cx + dx, y + 1, cz + dz, glow_id if (dx + dz) % 4 == 0 else pil_id)
                        continue
                    if dist < r - 2.0:
                        continue
                    ang = math.atan2(dz, dx) + t * twist * math.pi * 2.0
                    sa = 2.0 * math.pi / max(1, ribs)
                    on_rib = abs(((ang + sa * 0.5) % sa) - sa * 0.5) < 0.14
                    if t > 0.82:
                        self.set_raw(cx + dx, y, cz + dz, trim_id if on_rib else roof_id)
                    elif is_ring:
                        self.set_raw(cx + dx, y, cz + dz, trim_id if dy % ring_every == 1 else glow_id)
                    elif on_rib:
                        self.set_raw(cx + dx, y, cz + dz, pil_id)
                    elif (dy % 12 in (3, 4, 5, 6, 7)) and abs(((ang) % sa) - sa * 0.5) < 0.12:
                        self.set_raw(cx + dx, y, cz + dz, win_id)
                    else:
                        self.set_raw(cx + dx, y, cz + dz, wall_id)

        # Glowing celestial floating halo rings around upper spire!
        for frac in (0.45, 0.70):
            ry = y0 + int(h * frac)
            rr = (r_bot * (1.0 - frac) + r_top * frac) + 12.0
            ri = int(math.ceil(rr)) + 2
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    if abs(math.hypot(dx, dz) - rr) <= 1.2:
                        self.set_raw(cx + dx, ry, cz + dz, trim_id)
                        self.set_raw(cx + dx, ry + 1, cz + dz, glow_id if (dx + dz) % 3 == 0 else trim_id)
        self.reserved_circles.append((cx, cz, r_bot + 16.0))
        self.op_logs.append(f"mega_spire(cx={cx},cz={cz},y={y0}..{y0+h},r={r_bot:.0f}) in {time.time()-t0:.2f}s")

    def op_mega_bridge(self, op: Dict[str, Any]) -> None:
        """Colossal 100-500 block multi-arch stone aqueduct / skybridge spanning valleys or floating continents!"""
        x1, y1, z1 = int(op.get("x1", -120)), int(op.get("y1", 120)), int(op.get("z1", 0))
        x2, y2, z2 = int(op.get("x2", 120)), int(op.get("y2", y1)), int(op.get("z2", 0))
        width = max(5, int(op.get("width", 11)))
        arch_span = max(16, int(op.get("arch_span", 32)))
        arch_rise = float(op.get("arch_rise", 10.0))
        grounded_piers = bool(op.get("grounded_piers", True))
        wall_id = self.cv.bid(str(op.get("wall", "stone_bricks")))
        deck_id = self.cv.bid(str(op.get("deck", "smooth_stone")))
        trim_id = self.cv.bid(str(op.get("trim", "polished_deepslate")))
        glow_id = self.cv.bid(str(op.get("glow", "lantern")))

        dist = max(1.0, math.hypot(x2 - x1, z2 - z1))
        steps = int(math.ceil(dist * 1.4))
        nx, nz = -(z2 - z1) / dist, (x2 - x1) / dist
        hw = width / 2.0
        n_arches = max(1, int(round(dist / arch_span)))

        for i in range(steps + 1):
            t = i / float(steps)
            bx = x1 + (x2 - x1) * t
            bz = z1 + (z2 - z1) * t
            by = y1 + (y2 - y1) * t + math.sin(math.pi * t) * arch_rise
            iy = int(round(by))

            arch_phase = (t * n_arches) % 1.0
            is_pier = (arch_phase < 0.11 or arch_phase > 0.89) and (0.04 < t < 0.96)
            arch_clear = math.sin(math.pi * arch_phase) * min(22.0, arch_span * 0.48)

            for w_off in np.linspace(-hw, hw, width + 2):
                px = int(round(bx + nx * w_off))
                pz = int(round(bz + nz * w_off))
                is_edge = abs(w_off) >= hw - 0.6
                self.set_raw(px, iy, pz, trim_id if is_edge else deck_id)
                self.set_raw(px, iy - 1, pz, wall_id)
                if is_edge:
                    self.set_raw(px, iy + 1, pz, wall_id)
                    if i % 10 == 0:
                        self.set_raw(px, iy + 2, pz, trim_id)
                        self.set_raw(px, iy + 3, pz, glow_id)
                # Masonry arch spandrel & grounded valley piers!
                if is_pier and grounded_piers:
                    self.ground_column(px, iy - 1, pz, wall_id, max_drop=240)
                else:
                    drop_h = max(2, int(round(12.0 - arch_clear * 0.45)))
                    for dy in range(2, drop_h + 1):
                        self.set_raw(px, iy - dy, pz, wall_id)
        self.op_logs.append(f"mega_bridge(({x1},{y1},{z1})->({x2},{y2},{z2}), len={dist:.0f})")

    def op_mega_waterfall(self, op: Dict[str, Any]) -> None:
        """Colossal 50-500 block waterfall cascading from a sky island or mountain rim down to water_y!"""
        x = int(op.get("x", 0))
        z = int(op.get("z", 0))
        y_top = int(op.get("y_top", 355))
        y_bot = int(op.get("y_bot", self.water_y))
        width = max(3, int(op.get("width", 7)))
        facing = str(op.get("facing", "south")).lower()
        ddx, ddz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}.get(facing, (0, 1))
        px, pz = -ddz, ddx
        w_id = self.cv.bid("water")
        foam_id = self.cv.bid("white_stained_glass")
        hw = width // 2
        for y in range(min(self.grid_y1, y_top), max(1, y_bot - 1), -1):
            t = (y_top - y) / max(1.0, float(y_top - y_bot))
            out = int(round(1.0 + 4.5 * (t ** 0.7)))
            for k in range(-hw, hw + 1):
                self.set_raw(x + ddx * out + px * k, y, z + ddz * out + pz * k, w_id)
        # Misty foam ring at splash base
        cx_p, cz_p = x + ddx * 6, z + ddz * 6
        for dx in range(-width - 3, width + 4):
            for dz in range(-width - 3, width + 4):
                r = math.hypot(dx, dz)
                if r <= width + 2:
                    self.set_raw(cx_p + dx, y_bot, cz_p + dz, w_id)
                    if r <= width and _hash_noise(cx_p + dx, y_bot, cz_p + dz, 33) < 0.35:
                        self.set_raw(cx_p + dx, y_bot + 1, cz_p + dz, foam_id)

    def op_stamp_arch_dsl(self, op: Dict[str, Any]) -> None:
        """Compile ANY Ouranos-ArchDSL JSON blueprint & stamp it with exact 1.21.11 blockstates into 1024³!"""
        t0 = time.time()
        bp = op.get("blueprint", {})
        if not isinstance(bp, dict) or not bp.get("ops"):
            return
        wx = int(op.get("wx", op.get("cx", 0)))
        wz = int(op.get("wz", op.get("cz", 0)))
        wy_spec = op.get("wy", op.get("y", "auto_ground"))
        bg, sg, _audit = compile_arch_dsl(bp, vocab=self.vocab, seed=int(op.get("seed", self.seed)))
        occ = bg > 0
        if not occ.any():
            return
        xs, ys, zs = np.nonzero(occ)
        x0_b, x1_b = int(xs.min()), int(xs.max())
        y0_b = int(ys.min())
        z0_b, z1_b = int(zs.min()), int(zs.max())
        cx_b = (x0_b + x1_b) // 2
        cz_b = (z0_b + z1_b) // 2

        if isinstance(wy_spec, (int, float)):
            wy0 = int(wy_spec)
        else:
            wy0 = self.surface_y(wx, wz)

        # Cache (bid, state) -> WonderCanvas palette ID for ultra-fast stamping!
        pair_cache: Dict[Tuple[int, int], int] = {}
        ground_skirt = bool(op.get("ground_skirt", wy0 <= self.water_y + 180))
        skirt_id = self.cv.bid(str(op.get("skirt_block", "stone_bricks")))
        lowest_map: Dict[Tuple[int, int], int] = {}

        for lx, ly, lz in zip(xs.tolist(), ys.tolist(), zs.tolist()):
            b = int(bg[lx, ly, lz])
            s = int(sg[lx, ly, lz])
            key = (b, s)
            wcid = pair_cache.get(key)
            if wcid is None:
                bname = self.vocab.decode_id(b)
                spec = _build_state_spec(bname, s)
                wcid = self.cv.bid(spec)
                pair_cache[key] = wcid
            gx = wx + (lx - cx_b)
            gy = wy0 + (ly - y0_b)
            gz = wz + (lz - cz_b)
            self.set_raw(gx, gy, gz, wcid)
            if ground_skirt and (ly - y0_b) <= 2:
                prev = lowest_map.get((gx, gz))
                if prev is None or gy < prev:
                    lowest_map[(gx, gz)] = gy

        if ground_skirt:
            for (gx, gz), gy in lowest_map.items():
                self.ground_column(gx, gy, gz, skirt_id, max_drop=18)

        r_res = max(x1_b - x0_b, z1_b - z0_b) * 0.55 + 6.0
        self.reserved_circles.append((wx, wz, r_res))
        self.op_logs.append(f"stamp_arch_dsl({bp.get('title','build')} @ {wx},{wy0},{wz}, {len(xs):,}v) in {time.time()-t0:.2f}s")

    def op_district_cluster(self, op: Dict[str, Any]) -> None:
        """Scatter 15-60 slope-hugging custom district houses & towers around a center or ring with ZERO floating bases!"""
        t0 = time.time()
        cx = int(op.get("cx", 0))
        cz = int(op.get("cz", 0))
        r_min = float(op.get("r_min", 65))
        r_max = float(op.get("r_max", 220))
        count = max(4, min(80, int(op.get("count", 28))))
        style = str(op.get("style", "timber_frame")).lower()
        roof_kind = str(op.get("roof_kind", "roof_gable")).lower()
        wall_blk = str(op.get("wall", "calcite"))
        roof_blk = str(op.get("roof", "deepslate_tiles"))
        pil_blk = str(op.get("pillar", "spruce_log"))
        win_blk = str(op.get("window", "yellow_stained_glass"))
        max_y_allow = int(op.get("max_y", self.water_y + 110))
        min_y_allow = int(op.get("min_y", self.water_y + 2))

        rng = np.random.default_rng(self.seed + abs(cx * 31 + cz * 17) + count)
        placed = 0
        tries = 0
        while placed < count and tries < count * 12:
            tries += 1
            ang = rng.uniform(0, 2.0 * math.pi)
            rr = math.sqrt(rng.uniform(r_min * r_min, r_max * r_max))
            hx = int(round(cx + math.cos(ang) * rr))
            hz = int(round(cz + math.sin(ang) * rr))
            if abs(hx) > self.w * 0.42 or abs(hz) > self.d * 0.42:
                continue
            hy = self.surface_y(hx, hz)
            if hy < min_y_allow or hy > max_y_allow:
                continue
            # Slope check — avoid sheer cliffs!
            hy_n = self.surface_y(hx, hz - 6)
            hy_s = self.surface_y(hx, hz + 6)
            hy_e = self.surface_y(hx + 6, hz)
            hy_w = self.surface_y(hx - 6, hz)
            if max(hy_n, hy_s, hy_e, hy_w) - min(hy_n, hy_s, hy_e, hy_w) > 8:
                continue
            if any(math.hypot(hx - rx, hz - rz) < r_res + 12.0 for rx, rz, r_res in self.reserved_circles):
                continue

            bw = int(rng.choice([10, 12, 14, 16]))
            bd = int(rng.choice([10, 12, 14]))
            bh = int(rng.choice([7, 9, 11]))
            # Natural slope embedding: drop 1-2 blocks into hillside so building grows organically out of terrain!
            y_med = int(np.median([hy, hy_n, hy_s, hy_e, hy_w])) - 1
            mini_bp = {
                "title": f"house_{placed}",
                "size": [32, 32, 32],
                "palette": {"wall": wall_blk, "roof": roof_blk, "pillar": pil_blk, "window": win_blk, "foundation": "stone_bricks"},
                "ops": [
                    {"op": "hall_box", "cx": 16, "y": 2, "cz": 16, "w": bw, "h": bh, "d": bd, "floors": max(1, bh // 5), "style": style, "door_side": str(rng.choice(["north", "south", "east", "west"])), "ground_skirt": False},
                    {"op": roof_kind, "cx": 16, "y": 2 + bh, "cz": 16, "w": bw, "d": bd, "overhang": 2, "roof": roof_blk},
                ],
            }
            self.op_stamp_arch_dsl({"blueprint": mini_bp, "wx": hx, "wy": y_med, "wz": hz, "ground_skirt": True, "skirt_block": "stone_bricks", "seed": self.seed + placed})
            placed += 1
        self.op_logs.append(f"district_cluster({placed}/{count} houses, style={style}) in {time.time()-t0:.2f}s")

    def op_forest_scatter(self, op: Dict[str, Any]) -> None:
        """Plant 100-600 organic multi-cluster trees across valid valleys, slopes & islands!"""
        t0 = time.time()
        count = max(10, min(800, int(op.get("count", 260))))
        kind = str(op.get("kind", "spruce")).lower()
        min_y = int(op.get("min_y", self.water_y + 2))
        max_y = int(op.get("max_y", self.water_y + 130))
        r_min = float(op.get("r_min", 40))
        r_max = float(op.get("r_max", self.w * 0.42))
        cx = int(op.get("cx", 0))
        cz = int(op.get("cz", 0))

        log_map = {
            "cherry": ("cherry_log", "cherry_leaves"),
            "spruce": ("spruce_log", "spruce_leaves"),
            "oak": ("oak_log", "oak_leaves"),
            "fantasy": ("warped_stem", "amethyst_block"),
        }
        ln, lfn = log_map.get(kind, ("oak_log", "oak_leaves"))
        log_id, leaf_id = self.cv.bid(ln), self.cv.bid(lfn)
        rng = np.random.default_rng(self.seed + 777 + count)
        placed = 0
        for _ in range(count * 5):
            if placed >= count:
                break
            ang = rng.uniform(0, 2.0 * math.pi)
            rr = math.sqrt(rng.uniform(r_min * r_min, r_max * r_max))
            tx = int(round(cx + math.cos(ang) * rr))
            tz = int(round(cz + math.sin(ang) * rr))
            if abs(tx) > self.w * 0.45 or abs(tz) > self.d * 0.45:
                continue
            if any(math.hypot(tx - rx, tz - rz) < r_res + 4.0 for rx, rz, r_res in self.reserved_circles):
                continue
            ty = self.surface_y(tx, tz)
            if ty < min_y or ty > max_y:
                continue
            if abs(self.surface_y(tx + 2, tz) - ty) > 3:
                continue
            th = int(rng.integers(8, 16))
            # Fast crisp 6-connected tree directly on WonderCanvas
            for dy in range(th):
                self.set_raw(tx, ty + 1 + dy, tz, log_id)
            if kind == "spruce":
                for dy in range(3, th + 3):
                    rad = max(1.0, (1.0 - (dy - 3) / float(th)) * 3.8) * (1.15 if dy % 2 == 0 else 0.72)
                    ri = int(math.ceil(rad))
                    for dx in range(-ri, ri + 1):
                        for dz in range(-ri, ri + 1):
                            if dx * dx + dz * dz <= rad * rad:
                                self.set_raw(tx + dx, ty + 1 + dy, tz + dz, leaf_id)
            else:
                rad = max(2.8, th * 0.34)
                ri = int(math.ceil(rad))
                for ox, oy, oz, rr_c in ((0, 0, 0, rad), (2, -1, 1, rad * 0.75), (-2, 0, -1, rad * 0.75), (0, 2, 0, rad * 0.65)):
                    rci = int(math.ceil(rr_c))
                    for dx in range(-rci, rci + 1):
                        for dy in range(-rci, rci + 1):
                            for dz in range(-rci, rci + 1):
                                if dx * dx + (dy * 1.2) ** 2 + dz * dz <= rr_c * rr_c:
                                    self.set_raw(tx + ox + dx, ty + th + oy + dy, tz + oz + dz, leaf_id)
            placed += 1
        self.op_logs.append(f"forest_scatter({placed} {kind} trees) in {time.time()-t0:.2f}s")

    def execute_blueprint(self, bp: Dict[str, Any]) -> None:
        for op in bp.get("ops", []):
            if not isinstance(op, dict):
                continue
            kind = str(op.get("op", op.get("type", ""))).strip().lower()
            fn = getattr(self, f"op_{kind}", None)
            if fn is not None:
                fn(op)
        sp = bp.get("spawn")
        if isinstance(sp, (list, tuple)) and len(sp) == 3:
            self.spawn_point = (int(sp[0]), int(sp[1]), int(sp[2]))
        else:
            sx_p, sz_p = 0, min(self.d // 3, 180)
            self.spawn_point = (sx_p, self.surface_y(sx_p, sz_p) + 4, sz_p)

    def build_lod_preview_grid(self, lod_size: int = 128) -> np.ndarray:
        """Downsample the entire 1024x1024x1024 world into a crisp 128³ macro-LOD block_id grid for 60 FPS WebGL & 4-view render!"""
        g = self.cv.grid  # [H, D, W] uint16 (WonderCanvas palette ids)
        H, D, W = g.shape
        # Map WonderCanvas palette IDs -> Ouranos canonical BlockVocab IDs once via O(1) LUT!
        lut = np.zeros(len(self.cv.pal.id_to_key) + 2, dtype=np.uint16)
        for pid, pname in enumerate(self.cv.pal.id_to_key):
            if pid == 0:
                continue
            base = pname.split("[")[0].replace("minecraft:", "").strip().lower()
            lut[pid] = int(self.vocab.name_to_id.get(base, self.vocab.name_to_id.get("stone", 1)))

        # Compute aspect-preserving downsampling strides so 1024x1024xH fits cleanly inside lod_size³!
        sx_step = max(1, W // lod_size)
        sz_step = max(1, D // lod_size)
        sy_step = max(1, max(H, 128) // lod_size)
        nx = min(lod_size, W // sx_step)
        nz = min(lod_size, D // sz_step)
        ny = min(lod_size, H // sy_step)

        # Max-occupied surface-preserving subsample: pick top-most non-air block inside each macro cell!
        sub = g[: ny * sy_step, : nz * sz_step, : nx * sx_step]
        sub = sub.reshape(ny, sy_step, nz, sz_step, nx, sx_step)
        # Check center & top slice of each macro cell (super fast, preserves spires & roofs!)
        c_z = sz_step // 2
        c_x = sx_step // 2
        # For each (y_bin, z_bin, x_bin), take highest non-zero along sy_step at center (or any non-zero!)
        col = sub[:, :, :, c_z, :, c_x]  # [ny, sy_step, nz, nx]
        nz_mask = col > 0
        any_nz = nz_mask.any(axis=1)
        # Index of highest non-zero along axis=1
        rev_idx = (sy_step - 1) - np.argmax(nz_mask[:, ::-1, :, :], axis=1)
        yi, zi, xi = np.meshgrid(np.arange(ny), np.arange(nz), np.arange(nx), indexing="ij")
        picked = np.where(any_nz, col[yi, rev_idx, zi, xi], 0)
        # Convert [Y, Z, X] -> Ouranos [X, Y, Z]
        lod_yzx = lut[np.clip(picked, 0, len(lut) - 1)]
        return np.transpose(lod_yzx, (2, 0, 1)).astype(np.uint16)


def generate_megaworld_1024(
    blueprint: Dict[str, Any],
    out_dir: str,
    world_name: str = "Ouranos_1024_World",
    vocab: BlockVocab = DEFAULT_VOCAB,
    export_mca: bool = True,
    export_zip: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    One-Click 1024x1024x1024 Height-Unlocker World Generator!
    Returns exact paths & metrics for:
      - Playable Minecraft 1.21.11 World Save Folder (with pre-installed Height-1088/2048 Datapack!)
      - Ready-to-drop `.zip` archive
      - 1024x1024 Satellite Top-Down Map PNG
      - 4-View 3D Isometric Overview PNG
      - 128³ Macro-LOD `.schem` for 60 FPS WebGL preview in Artismix Studio!
    """
    t0 = time.time()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    raw_size = blueprint.get("size", [1024, 1024, 1024])
    w = int(raw_size[0]) if isinstance(raw_size, (list, tuple)) and len(raw_size) == 3 else 1024
    h_span = int(raw_size[1]) if isinstance(raw_size, (list, tuple)) and len(raw_size) == 3 else 1024
    d = int(raw_size[2]) if isinstance(raw_size, (list, tuple)) and len(raw_size) == 3 else 1024
    max_y = max(319, h_span - 1)  # 1024 -> max_y=1023, min_y=-64 -> world_h=1088 (Height-1024+ Datapack!)
    peak_est = _estimate_peak_y(blueprint, default_max=max_y)
    grid_y1 = min(max_y, max(255, ((peak_est + 48) // 16) * 16 - 1))

    builder = MegaWorldBuilder(w=w, d=d, max_y=max_y, min_y=-64, grid_y1=grid_y1, seed=seed, vocab=vocab)
    builder.execute_blueprint(blueprint)
    t_build = time.time() - t0

    # Save blueprint JSON
    bp_path = out_root / f"{world_name}.blueprint.json"
    with open(bp_path, "w", encoding="utf-8") as f:
        json.dump(blueprint, f, ensure_ascii=False, indent=2)

    # Render 1024x1024 Top-Down Satellite Map PNG with crisp ASCII landmark pins
    sat_path = out_root / f"{world_name}_satellite.png"
    sat_labels: List[Tuple[int, int, str]] = []
    for idx_op, op in enumerate(blueprint.get("ops", [])):
        if not isinstance(op, dict):
            continue
        k = str(op.get("op", "")).lower()
        if k == "stamp_arch_dsl":
            raw_t = str(op.get("label") or op.get("blueprint", {}).get("slug") or f"Landmark_{idx_op}")
            clean_t = "".join(ch for ch in raw_t if 32 <= ord(ch) < 127)[:18] or f"Landmark_{idx_op}"
            sat_labels.append((int(op.get("wx", op.get("cx", 0))), int(op.get("wz", op.get("cz", 0))), clean_t))
        elif k == "mega_spire":
            sat_labels.append((int(op.get("cx", 0)), int(op.get("cz", 0)), f"Spire Y={int(op.get('y',0))+int(op.get('h',0))}"))
    wc.render_satellite_map(builder.cv, sat_path, labels=sat_labels, scale=1 if w >= 1024 else 2)

    # Build 128³ Macro-LOD .schem + 4-View 3D Isometric Overview PNG (for Artismix 60 FPS WebGL + Visual QA!)
    lod_bg = builder.build_lod_preview_grid(lod_size=128)
    lod_sg = np.zeros_like(lod_bg, dtype=np.uint8)
    lod_schem_path = out_root / f"{world_name}_LOD128.schem"
    export_sponge_schem_v3(lod_bg, lod_sg, str(lod_schem_path), vocab=vocab, postprocess=False, trim_air=True)

    iso_path = out_root / f"{world_name}_4view.png"
    render_4view_preview(
        lod_bg, vocab, tile_size=280, out_path=str(iso_path),
        title=f"Ouranos 1024³ | {blueprint.get('title', world_name)} (Y=-64..{max_y})",
    )

    # Export full Minecraft Java 1.21.11 World Save + Native Height-Unlocker Datapack!
    world_dir = out_root / world_name
    zip_path = out_root / f"{world_name}_MC1.21.11_Height{max_y+1}.zip"
    dp_zip = out_root / f"{world_name}_height_datapack.zip"
    export_info: Dict[str, Any] = {}
    zip_mb = 0.0
    if export_mca:
        export_info = builder.cv.export_world(
            out_dir=world_dir,
            level_name=blueprint.get("title", world_name),
            spawn=builder.spawn_point,
            datapack_name=f"ouranos_height_{builder.cv.world_h}",
            datapack_zip_out=dp_zip,
            cloud_height=float(min(max_y - 32, max(360, peak_est + 40))),
        )
        if export_zip:
            zip_mb = wc.zip_save_folder(world_dir, zip_path)

    solid_total = int(np.count_nonzero(builder.cv.grid))
    meta = {
        "mode": "megaworld_1024",
        "wonders_core_backend": "reconstructed_compat_unverified" if USING_RECONSTRUCTED_COMPAT else "external",
        "title": blueprint.get("title", world_name),
        "world_size": [w, max_y + 1, d],
        "y_bounds": [-64, max_y],
        "world_height_total": builder.cv.world_h,
        "grid_y1_allocated": grid_y1,
        "solid_blocks": solid_total,
        "spawn": list(builder.spawn_point),
        "world_dir": str(world_dir),
        "world_zip": str(zip_path) if (export_mca and export_zip) else "",
        "world_zip_mb": round(float(zip_mb), 2),
        "datapack_zip": str(dp_zip) if export_mca else "",
        "lod_schem": str(lod_schem_path),
        "satellite_png": str(sat_path),
        "preview_4view_png": str(iso_path),
        "blueprint_json": str(bp_path),
        "build_sec": round(t_build, 2),
        "total_sec": round(time.time() - t0, 2),
        "op_logs": builder.op_logs,
        "export_info": {k: str(v) if isinstance(v, Path) else v for k, v in export_info.items()},
    }
    meta_path = out_root / f"{world_name}_LOD128.megaworld.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta
