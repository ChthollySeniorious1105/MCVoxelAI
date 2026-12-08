"""
Ouranos-ArchDSL v1.0 — Neuro-Symbolic Master-Builder 3D Architecture Compiler for Minecraft 1.21.11.

Compiles declarative JSON architectural blueprints (authored by Online LLMs, VLM Self-Critique loops,
or direct Agent control) into razor-sharp, deep-relief, zero-fragmentation Minecraft voxel grids
at ANY resolution (64^3, 96^3, 128^3, 192^3+) with exact Minecraft blockstates (directional stairs,
slabs, vertical/horizontal logs, recessed glazing, hanging lanterns, arched portals, sweeping eaves).

Key design philosophy:
  1. Every high-level architectural primitive automatically constructs 3-5 block deep relief,
     recessed windows, corner piers, floor belt-courses, sealed roofs, and interior lighting.
  2. Semantic palette roles ($wall, $roof, $trim, $pillar, $window, $accent, $glow, etc.) PLUS
     fuzzy Minecraft 1.21.11 block alias resolution ensure zero crashes & cohesive materials.
  3. Built-in deterministic structural auditor produces machine telemetry for the 4-view VLM Critic.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import ndimage

from .vocab import BlockVocab, DEFAULT_VOCAB
from .arch_parts import auto_pair_stair_slab


# Compact geom_state constants matching mcvoxel/vocab.py
ST_DEFAULT = 0
ST_NORTH = 1
ST_EAST = 2
ST_SOUTH = 3
ST_WEST = 4
ST_TOP_NORTH = 7
ST_TOP_EAST = 8
ST_TOP_SOUTH = 9
ST_TOP_WEST = 10
ST_HANGING = 12
ST_AXIS_Y = 13
ST_AXIS_X = 14
ST_AXIS_Z = 15
ST_SLAB_BOT = 16
ST_SLAB_TOP = 17
ST_SLAB_DBL = 18

# Friendly alias table so LLMs using natural architectural terms always map to crisp MC 1.21.11 blocks
_BLOCK_ALIASES: Dict[str, str] = {
    "marble": "smooth_quartz",
    "white_marble": "smooth_quartz",
    "quartz": "smooth_quartz",
    "plaster": "calcite",
    "white_plaster": "calcite",
    "stucco": "calcite",
    "limestone": "smooth_sandstone",
    "brick": "bricks",
    "red_brick": "bricks",
    "red_bricks": "bricks",
    "bronze": "oxidized_copper",
    "verdigris": "oxidized_copper",
    "copper": "cut_copper",
    "aged_copper": "weathered_copper",
    "dark_tile": "deepslate_tiles",
    "roof_tile": "deepslate_tiles",
    "slate": "deepslate_tiles",
    "dark_stone": "deepslate_bricks",
    "stone": "stone_bricks",
    "cobble": "cobblestone",
    "wood": "spruce_planks",
    "timber": "dark_oak_log",
    "dark_wood": "dark_oak_planks",
    "warm_wood": "oak_planks",
    "oak": "oak_planks",
    "spruce": "spruce_planks",
    "birch": "birch_planks",
    "cherry": "cherry_planks",
    "bamboo": "bamboo_planks",
    "gold": "gold_block",
    "iron": "iron_block",
    "crystal": "amethyst_block",
    "neon_purple": "purple_stained_glass",
    "neon_cyan": "cyan_stained_glass",
    "neon_pink": "magenta_stained_glass",
    "neon_blue": "light_blue_stained_glass",
    "glow": "sea_lantern",
    "light": "ochre_froglight",
    "warm_light": "shroomlight",
    "grass": "grass_block",
    "moss": "moss_block",
    "leaves": "oak_leaves",
    "cherry_blossom": "cherry_leaves",
    "water": "water",
    "ice": "packed_ice",
    "snow": "snow_block",
    "obsidian_brick": "polished_blackstone_bricks",
    "blackstone_brick": "polished_blackstone_bricks",
    "blackstone_bricks": "polished_blackstone_bricks",
    "red_stone": "red_nether_bricks",
    "vermilion": "red_terracotta",
    "crimson": "red_concrete",
    "jade": "prismarine_bricks",
    "turquoise": "prismarine_bricks",
    "fence": "spruce_fence",
    "railing": "dark_oak_fence",
    "iron_railing": "iron_bars",
    "glass_window": "light_blue_stained_glass",
}


DEFAULT_PALETTE: Dict[str, str] = {
    "ground": "grass_block",
    "ground_alt": "moss_block",
    "path": "stone_bricks",
    "cliff": "stone",
    "cliff_alt": "andesite",
    "foundation": "deepslate_bricks",
    "foundation_alt": "polished_deepslate",
    "wall": "calcite",
    "wall_alt": "smooth_quartz",
    "wall_sec": "stone_bricks",
    "pillar": "quartz_pillar",
    "trim": "smooth_stone",
    "roof": "deepslate_tiles",
    "roof_ridge": "polished_deepslate",
    "window": "light_blue_stained_glass",
    "accent": "oxidized_copper",
    "glow": "ochre_froglight",
    "lantern": "lantern",
    "fence": "dark_oak_fence",
    "foliage": "oak_leaves",
    "log": "spruce_log",
    "water": "water",
}


def _hash_noise(x: int, y: int, z: int, seed: int = 0) -> float:
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _fbm2(x: float, z: float, seed: int = 0) -> float:
    v = 0.0
    amp = 0.55
    freq = 0.09
    for octv in range(3):
        v += amp * (
            math.sin(x * freq + seed * 1.3 + octv * 2.1) * math.cos(z * freq * 1.13 - seed * 0.7)
            + 0.5 * math.sin((x + z) * freq * 0.71 + octv * 1.7)
        )
        amp *= 0.5
        freq *= 2.07
    return v


class ArchCanvas:
    """3D voxel + blockstate canvas with semantic palette resolution and high-craft architectural ops."""

    def __init__(
        self,
        size: Tuple[int, int, int] = (96, 96, 96),
        palette: Optional[Dict[str, str]] = None,
        vocab: BlockVocab = DEFAULT_VOCAB,
        seed: int = 2026,
    ):
        sx = int(max(32, min(224, size[0])))
        sy = int(max(32, min(192, size[1])))
        sz = int(max(32, min(224, size[2])))
        self.sx, self.sy, self.sz = sx, sy, sz
        self.vocab = vocab
        self.seed = int(seed)
        self.bg = np.zeros((sx, sy, sz), dtype=np.uint16)
        self.sg = np.zeros((sx, sy, sz), dtype=np.uint8)
        self.warnings: List[str] = []
        self.clipped_voxels = 0
        self.op_count = 0

        self.palette: Dict[str, str] = dict(DEFAULT_PALETTE)
        if palette:
            for k, v in palette.items():
                if v:
                    self.palette[str(k).strip().lower()] = str(v).strip().lower()

        # Auto-pair stairs & slabs for roof, trim, wall, foundation if not explicitly set
        for role in ("roof", "trim", "wall", "foundation", "accent", "wall_sec"):
            base_blk = self._resolve_name(self.palette.get(role, "stone_bricks"))
            st, sl = auto_pair_stair_slab(base_blk, self.vocab)
            self.palette.setdefault(f"{role}_stairs", st)
            self.palette.setdefault(f"{role}_slab", sl)

    def _resolve_name(self, spec: Optional[str], fallback: str = "stone_bricks") -> str:
        if not spec:
            return fallback
        s = str(spec).strip().lower().replace("minecraft:", "").replace(" ", "_")
        if s.startswith("$"):
            role = s[1:]
            s = self.palette.get(role, fallback).strip().lower().replace("minecraft:", "")
        if s in ("air", "none", "empty"):
            return "air"
        if s in self.vocab.name_to_id:
            return s
        if s in _BLOCK_ALIASES and _BLOCK_ALIASES[s] in self.vocab.name_to_id:
            return _BLOCK_ALIASES[s]
        # Strip waxed_ or try simple plural/singular variations
        if s.startswith("waxed_") and s[6:] in self.vocab.name_to_id:
            return s[6:]
        if f"{s}s" in self.vocab.name_to_id:
            return f"{s}s"
        if s.endswith("s") and s[:-1] in self.vocab.name_to_id:
            return s[:-1]
        if f"{s}_block" in self.vocab.name_to_id:
            return f"{s}_block"
        if f"{s}_planks" in self.vocab.name_to_id:
            return f"{s}_planks"
        # Substring fallback
        for cand in self.vocab.name_to_id:
            if s in cand and "ore" not in cand and "infested" not in cand:
                return cand
        return fallback if fallback in self.vocab.name_to_id else "stone_bricks"

    def bid(self, spec: Optional[str], fallback: str = "stone_bricks") -> int:
        nm = self._resolve_name(spec, fallback=fallback)
        if nm == "air":
            return 0
        return int(self.vocab.name_to_id.get(nm, self.vocab.name_to_id.get("stone_bricks", 1)))

    def pair_stair_slab_ids(self, spec: Optional[str], fallback: str = "stone_bricks") -> Tuple[int, int]:
        nm = self._resolve_name(spec, fallback=fallback)
        st, sl = auto_pair_stair_slab(nm, self.vocab)
        return self.bid(st, "stone_brick_stairs"), self.bid(sl, "stone_brick_slab")

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        return 0 <= x < self.sx and 0 <= y < self.sy and 0 <= z < self.sz

    def set_block(self, x: int, y: int, z: int, block_id: int, state: int = 0, overwrite: bool = True) -> None:
        ix, iy, iz = int(round(x)), int(round(y)), int(round(z))
        if not (0 <= ix < self.sx and 0 <= iy < self.sy and 0 <= iz < self.sz):
            if block_id > 0:
                self.clipped_voxels += 1
            return
        if not overwrite and self.bg[ix, iy, iz] != 0:
            return
        self.bg[ix, iy, iz] = block_id
        self.sg[ix, iy, iz] = state if block_id > 0 else 0

    def set_wall_tex(
        self,
        x: int,
        y: int,
        z: int,
        main_id: int,
        alt_id: int,
        alt_prob: float = 0.10,
        state: int = 0,
        overwrite: bool = True,
    ) -> None:
        if alt_id > 0 and alt_id != main_id and _hash_noise(x, y, z, self.seed + 7) < alt_prob:
            self.set_block(x, y, z, alt_id, state=state, overwrite=overwrite)
        else:
            self.set_block(x, y, z, main_id, state=state, overwrite=overwrite)

    def fill_box(
        self,
        x0: int,
        y0: int,
        z0: int,
        x1: int,
        y1: int,
        z1: int,
        block_id: int,
        state: int = 0,
        overwrite: bool = True,
    ) -> None:
        ax0, ax1 = min(int(x0), int(x1)), max(int(x0), int(x1))
        ay0, ay1 = min(int(y0), int(y1)), max(int(y0), int(y1))
        az0, az1 = min(int(z0), int(z1)), max(int(z0), int(z1))
        cx0, cx1 = max(0, ax0), min(self.sx - 1, ax1)
        cy0, cy1 = max(0, ay0), min(self.sy - 1, ay1)
        cz0, cz1 = max(0, az0), min(self.sz - 1, az1)
        if cx0 > cx1 or cy0 > cy1 or cz0 > cz1:
            return
        if overwrite:
            self.bg[cx0 : cx1 + 1, cy0 : cy1 + 1, cz0 : cz1 + 1] = block_id
            self.sg[cx0 : cx1 + 1, cy0 : cy1 + 1, cz0 : cz1 + 1] = state if block_id > 0 else 0
        else:
            sl = self.bg[cx0 : cx1 + 1, cy0 : cy1 + 1, cz0 : cz1 + 1]
            mask = sl == 0
            sl[mask] = block_id
            self.sg[cx0 : cx1 + 1, cy0 : cy1 + 1, cz0 : cz1 + 1][mask] = state if block_id > 0 else 0

    def ground_down(self, x: int, y_start: int, z: int, block_id: int, max_drop: int = 16) -> None:
        """Extend a solid foundation column straight down from y_start-1 until hitting solid non-water ground."""
        ix, iz = int(round(x)), int(round(z))
        if not (0 <= ix < self.sx and 0 <= iz < self.sz):
            return
        water_id = self.bid("water", "water")
        for py in range(int(y_start) - 1, max(-1, int(y_start) - 1 - max_drop), -1):
            if py < 0:
                break
            cur = int(self.bg[ix, py, iz])
            if cur != 0 and cur != water_id:
                break
            self.bg[ix, py, iz] = block_id
            self.sg[ix, py, iz] = 0

    def ground_y_at(self, x: int, z: int, max_y: Optional[int] = None) -> int:
        ix = max(0, min(self.sx - 1, int(round(x))))
        iz = max(0, min(self.sz - 1, int(round(z))))
        hi = min(self.sy, int(max_y) + 1) if max_y is not None else self.sy
        col = self.bg[ix, :hi, iz]
        nz = np.nonzero(col > 0)[0]
        return int(nz[-1]) if len(nz) > 0 else 0

    # =========================================================================
    # HIGH-CRAFT ARCHITECTURAL PRIMITIVES
    # =========================================================================

    def op_terrain_hill(self, op: Dict[str, Any]) -> None:
        """Organic grass/rock hill, coastal cliff headland, or turf mound."""
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        rx = max(4.0, float(op.get("rx", 24)))
        rz = max(4.0, float(op.get("rz", rx)))
        base_y = int(op.get("base_y", 0))
        height = max(2, int(op.get("height", 12)))
        flat_top_r = float(op.get("flat_top_ratio", 0.35))
        noise_amp = float(op.get("noise", 1.8))
        top_id = self.bid(op.get("top", "$ground"), "grass_block")
        top_alt = self.bid(op.get("top_alt", "$ground_alt"), "moss_block")
        body_id = self.bid(op.get("body", "dirt"), "dirt")
        cliff_id = self.bid(op.get("cliff", "$cliff"), "stone")
        cliff_alt = self.bid(op.get("cliff_alt", "$cliff_alt"), "andesite")
        flowers = bool(op.get("flowers", False))
        fl_ids = [self.bid(f, "poppy") for f in ("poppy", "dandelion", "cornflower", "oxeye_daisy")]

        x0, x1 = max(0, int(cx - rx - 3)), min(self.sx - 1, int(cx + rx + 3))
        z0, z1 = max(0, int(cz - rz - 3)), min(self.sz - 1, int(cz + rz + 3))
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                dx = (x - cx) / rx
                dz = (z - cz) / rz
                r = math.sqrt(dx * dx + dz * dz)
                n = _fbm2(x, z, self.seed + 11) * 0.14
                r_eff = max(0.0, r + n)
                if r_eff >= 1.0:
                    continue
                if r_eff <= flat_top_r:
                    t = 1.0
                else:
                    u = (r_eff - flat_top_r) / max(1e-4, 1.0 - flat_top_r)
                    t = 0.5 * (1.0 + math.cos(math.pi * u))
                h_loc = base_y + int(round(t * height + _fbm2(x * 1.5, z * 1.5, self.seed + 29) * noise_amp * (1.0 - r_eff)))
                h_loc = max(base_y, min(self.sy - 2, h_loc))
                for y in range(base_y, h_loc + 1):
                    if y == h_loc:
                        if r_eff > 0.72 and height >= 8:
                            self.set_wall_tex(x, y, z, cliff_id, cliff_alt, 0.25)
                        else:
                            self.set_wall_tex(x, y, z, top_id, top_alt, 0.16)
                    elif y >= h_loc - 2 and r_eff <= 0.75:
                        self.set_block(x, y, z, body_id)
                    else:
                        self.set_wall_tex(x, y, z, cliff_id, cliff_alt, 0.22)
                if flowers and r_eff < 0.80 and h_loc + 1 < self.sy and _hash_noise(x, h_loc, z, self.seed + 91) < 0.022:
                    self.set_block(x, h_loc + 1, z, fl_ids[int(_hash_noise(x, z, h_loc, 3) * len(fl_ids)) % len(fl_ids)], overwrite=False)

    def op_cliff_island(self, op: Dict[str, Any]) -> None:
        """Dramatic floating sky island: flat/tiered lush top + tapering craggy rock stalactite underside."""
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        top_y = int(op.get("top_y", 28))
        rx = max(6.0, float(op.get("rx", 22)))
        rz = max(6.0, float(op.get("rz", rx)))
        depth = max(8, int(op.get("depth", 22)))
        top_id = self.bid(op.get("top", "$ground"), "grass_block")
        top_alt = self.bid(op.get("top_alt", "$ground_alt"), "moss_block")
        rock_id = self.bid(op.get("rock", "$cliff"), "stone")
        rock_alt = self.bid(op.get("rock_alt", "$cliff_alt"), "deepslate")
        crystal_id = self.bid(op.get("crystal", "$glow"), "sea_lantern")
        crystals = bool(op.get("crystals", True))

        x0, x1 = max(1, int(cx - rx - 3)), min(self.sx - 2, int(cx + rx + 3))
        z0, z1 = max(1, int(cz - rz - 3)), min(self.sz - 2, int(cz + rz + 3))
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                dx = (x - cx) / rx
                dz = (z - cz) / rz
                r = math.sqrt(dx * dx + dz * dz) + _fbm2(x, z, self.seed + 5) * 0.14
                if r > 1.0:
                    continue
                # Craggy inverted-cone stalactite bottom
                cone = max(0.0, 1.0 - r ** 1.35)
                crag = abs(_fbm2(x * 2.1, z * 2.1, self.seed + 41)) * 6.0 * (1.0 - 0.5 * r)
                bot_y = max(1, int(round(top_y - (cone * depth + crag))))
                surf_y = top_y + (1 if r < 0.45 and _fbm2(x * 0.8, z * 0.8, self.seed) > 0.35 else 0)
                for y in range(bot_y, surf_y + 1):
                    if y == surf_y:
                        self.set_wall_tex(x, y, z, top_id, top_alt, 0.18)
                    elif y >= surf_y - 1:
                        self.set_block(x, y, z, self.bid("dirt", "dirt"))
                    elif crystals and y == bot_y and r < 0.65 and _hash_noise(x, y, z, 73) < 0.08:
                        self.set_block(x, y, z, crystal_id)
                        if y - 1 >= 1:
                            self.set_block(x, y - 1, z, crystal_id)
                    else:
                        self.set_wall_tex(x, y, z, rock_id, rock_alt, 0.25)

    def op_water_basin(self, op: Dict[str, Any]) -> None:
        """Water body / reflecting pool / coastal sea bay with stone coping & optional luminous shallow bed."""
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        w = max(4, int(op.get("w", 30)))
        d = max(4, int(op.get("d", 30)))
        y = int(op.get("y", 0))
        depth = max(1, int(op.get("depth", 3)))
        shape = str(op.get("shape", "rect")).lower()
        water_id = self.bid(op.get("water", "$water"), "water")
        bed_id = self.bid(op.get("bed", "sand"), "sand")
        rim_id = self.bid(op.get("rim", "$foundation"), "stone_bricks")
        glow_bed = bool(op.get("glow_bed", False))
        glow_id = self.bid(op.get("glow", "sea_lantern"), "sea_lantern")
        has_rim = bool(op.get("has_rim", True))

        rx, rz = w / 2.0, d / 2.0
        for x in range(max(0, int(cx - rx - 2)), min(self.sx, int(cx + rx + 3))):
            for z in range(max(0, int(cz - rz - 2)), min(self.sz, int(cz + rz + 3))):
                if shape in ("circle", "ellipse", "organic"):
                    dist = math.sqrt(((x - cx) / max(1.0, rx)) ** 2 + ((z - cz) / max(1.0, rz)) ** 2)
                    if shape == "organic":
                        dist += _fbm2(x, z, self.seed + 19) * 0.14
                    inside = dist <= 1.0
                    on_rim = has_rim and (1.0 < dist <= 1.12)
                else:
                    inside = abs(x - cx) <= rx and abs(z - cz) <= rz
                    on_rim = has_rim and (not inside) and abs(x - cx) <= rx + 1 and abs(z - cz) <= rz + 1
                if inside:
                    for yy in range(y, y + depth):
                        if yy == y:
                            if glow_bed and ((x + z) % 5 == 0 and (x - z) % 5 == 0):
                                self.set_block(x, yy, z, glow_id)
                            else:
                                self.set_block(x, yy, z, bed_id)
                        else:
                            self.set_block(x, yy, z, water_id)
                elif on_rim:
                    for yy in range(y, y + depth):
                        self.set_block(x, yy, z, rim_id)

    def resolve_y(self, y_val: Any, cx: int, cz: int, default_y: int = 1, offset: int = 0) -> int:
        """Compiler fail-safe: resolves 'auto_ground' / None to exact terrain surface height so external LLMs never float builds!"""
        if y_val is None or (isinstance(y_val, str) and y_val.strip().lower() in ("auto", "auto_ground", "ground", "surface")):
            return max(0, self.ground_y_at(cx, cz) + offset)
        return int(y_val)

    def op_plinth(self, op: Dict[str, Any]) -> None:
        """Multi-tiered architectural podium/terrace with stair apron, corner bollards & optional arched undercroft."""
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        y = self.resolve_y(op.get("y", 0), cx, cz, default_y=0, offset=0)
        w = max(4, int(op.get("w", 24)))
        d = max(4, int(op.get("d", 24)))
        h = max(1, int(op.get("h", 3)))
        mat_id = self.bid(op.get("block", "$foundation"), "stone_bricks")
        alt_id = self.bid(op.get("alt", "$foundation_alt"), "polished_deepslate")
        top_id = self.bid(op.get("top", "$path"), "smooth_stone")
        st_id, sl_id = self.pair_stair_slab_ids(op.get("block", "$foundation"))
        arched = bool(op.get("arched_undercroft", False))
        stair_apron = bool(op.get("stair_apron", True))
        balustrade = bool(op.get("balustrade", False))
        fence_id = self.bid(op.get("fence", "$fence"), "stone_brick_wall")

        x0, x1 = cx - w // 2, cx + (w - 1) // 2
        z0, z1 = cz - d // 2, cz + (d - 1) // 2
        ground_skirt = bool(op.get("ground_skirt", y <= 16))
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                if ground_skirt and (x in (x0, x1) or z in (z0, z1)):
                    self.ground_down(x, y, z, mat_id, max_drop=10)
                for yy in range(y, y + h):
                    if yy == y + h - 1:
                        on_edge = (x == x0 or x == x1 or z == z0 or z == z1)
                        self.set_block(x, yy, z, mat_id if on_edge else top_id)
                    else:
                        self.set_wall_tex(x, yy, z, mat_id, alt_id, 0.14)

        # Open vaulted stone arches underneath tall cliffside plinths (bans ugly solid cement pedestals!)
        if arched and h >= 5:
            arch_h = h - 2
            span = 5
            for x in range(x0 + 3, x1 - 2, span + 2):
                for dx in range(span):
                    px = x + dx
                    if px >= x1 - 1:
                        continue
                    rel = abs(dx - (span - 1) / 2.0) / max(1.0, span / 2.0)
                    top_a = y + int(round(arch_h * math.sqrt(max(0.0, 1.0 - rel * rel * 0.75))))
                    for yy in range(y, top_a):
                        for dz in range(0, 3):
                            self.set_block(px, yy, z0 + dz, 0)
                            self.set_block(px, yy, z1 - dz, 0)
            for z in range(z0 + 3, z1 - 2, span + 2):
                for dz in range(span):
                    pz = z + dz
                    if pz >= z1 - 1:
                        continue
                    rel = abs(dz - (span - 1) / 2.0) / max(1.0, span / 2.0)
                    top_a = y + int(round(arch_h * math.sqrt(max(0.0, 1.0 - rel * rel * 0.75))))
                    for yy in range(y, top_a):
                        for dx in range(0, 3):
                            self.set_block(x0 + dx, yy, pz, 0)
                            self.set_block(x1 - dx, yy, pz, 0)

        # Perimeter step apron at bottom course
        if stair_apron:
            for x in range(x0, x1 + 1):
                self.set_block(x, y, z0 - 1, st_id, ST_SOUTH, overwrite=False)
                self.set_block(x, y, z1 + 1, st_id, ST_NORTH, overwrite=False)
            for z in range(z0, z1 + 1):
                self.set_block(x0 - 1, y, z, st_id, ST_EAST, overwrite=False)
                self.set_block(x1 + 1, y, z, st_id, ST_WEST, overwrite=False)
            for bx, bz in ((x0 - 1, z0 - 1), (x1 + 1, z0 - 1), (x0 - 1, z1 + 1), (x1 + 1, z1 + 1)):
                self.set_block(bx, y, bz, sl_id, ST_SLAB_BOT, overwrite=False)

        if balustrade:
            ty = y + h
            for x in range(x0, x1 + 1):
                self.set_block(x, ty, z0, fence_id, overwrite=False)
                self.set_block(x, ty, z1, fence_id, overwrite=False)
            for z in range(z0, z1 + 1):
                self.set_block(x0, ty, z, fence_id, overwrite=False)
                self.set_block(x1, ty, z, fence_id, overwrite=False)
            for bx, bz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
                self.set_block(bx, ty, bz, mat_id)
                self.set_block(bx, ty + 1, bz, self.bid("$lantern", "lantern"))

    def op_hall_box(self, op: Dict[str, Any]) -> None:
        """
        Deep-relief architectural building volume — NEVER a flat box!
        Automatically builds: foundation plinth, full-height corner pilasters (+1 relief), rhythmic bays,
        recessed windows (-1 relief) with sills & lintels, floor belt-courses, arched/round portals,
        interior floor plates & ceiling lanterns, plus specialized styles (classic, modern_glass,
        timber_frame, chinese, gothic, victorian, cyberpunk, stripe).
        """
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        y0 = self.resolve_y(op.get("y", 1), cx, cz, default_y=1, offset=0)
        w = max(5, int(op.get("w", 16)))
        h = max(4, int(op.get("h", 10)))
        d = max(5, int(op.get("d", 14)))
        floors = max(1, int(op.get("floors", max(1, h // 5))))
        style = str(op.get("style", "classic")).lower()

        wall_id = self.bid(op.get("wall", "$wall"), "calcite")
        wall_alt = self.bid(op.get("wall_alt", "$wall_alt"), "smooth_quartz")
        fnd_id = self.bid(op.get("foundation", "$foundation"), "deepslate_bricks")
        pil_id = self.bid(op.get("pillar", "$pillar"), "quartz_pillar")
        trim_id = self.bid(op.get("trim", "$trim"), "smooth_stone")
        win_id = self.bid(op.get("window", "$window"), "light_blue_stained_glass")
        glow_id = self.bid(op.get("glow", "$glow"), "ochre_froglight")
        accent_id = self.bid(op.get("accent", "$accent"), "oxidized_copper")
        stripe_id = self.bid(op.get("stripe_block", "$wall_sec"), "white_concrete")
        stripe_every = max(2, int(op.get("stripe_every", 3)))
        trim_st, trim_sl = self.pair_stair_slab_ids(op.get("trim", "$trim"))
        door_side = str(op.get("door_side", "south")).lower()
        arch_door = str(op.get("arch_door", "semicircle")).lower()  # semicircle | pointed | round | square | none
        recess_win = bool(op.get("recess_windows", True))
        bay_step = max(3, int(op.get("bay_step", 4)))
        cantilever = int(op.get("cantilever_overhang", 0))
        hollow = bool(op.get("hollow", True))

        x0, x1 = cx - w // 2, cx + (w - 1) // 2
        z0, z1 = cz - d // 2, cz + (d - 1) // 2
        y1 = y0 + h - 1

        # Optional hollow clean interior clearing + floor plates
        if hollow:
            self.fill_box(x0 + 1, y0 + 1, z0 + 1, x1 - 1, y1 - 1, z1 - 1, 0)
        # Ground floor & top ceiling slab + slope-grounding perimeter skirt so halls NEVER float on hills!
        self.fill_box(x0, y0, z0, x1, y0, z1, fnd_id)
        self.fill_box(x0, y1, z0, x1, y1, z1, trim_id)
        if bool(op.get("ground_skirt", y0 <= 16)):
            for x in range(x0, x1 + 1):
                self.ground_down(x, y0, z0, fnd_id, max_drop=10)
                self.ground_down(x, y0, z1, fnd_id, max_drop=10)
            for z in range(z0, z1 + 1):
                self.ground_down(x0, y0, z, fnd_id, max_drop=10)
                self.ground_down(x1, y0, z, fnd_id, max_drop=10)

        floor_h = max(4, h // floors)
        floor_ys = [y0 + f * floor_h for f in range(floors)]

        # 1. Core walls (with optional horizontal stripes or modern glass ribbon bands)
        for y in range(y0, y1 + 1):
            rel_y = y - y0
            is_plinth = (rel_y <= 1 and style != "modern_glass")
            is_belt = (y in floor_ys[1:]) or (y == y1)
            use_stripe = (style == "stripe" and ((rel_y // stripe_every) % 2 == 1))
            for x in range(x0, x1 + 1):
                for z in range(z0, z1 + 1):
                    on_x = (x == x0 or x == x1)
                    on_z = (z == z0 or z == z1)
                    if not (on_x or on_z):
                        continue
                    is_corner = on_x and on_z
                    if is_corner:
                        self.set_block(x, y, z, pil_id, ST_AXIS_Y)
                    elif is_belt:
                        self.set_block(x, y, z, trim_id)
                    elif is_plinth:
                        self.set_block(x, y, z, fnd_id)
                    elif style == "modern_glass":
                        # Floor-to-ceiling panoramic glass between thin horizontal mullions
                        local_y = (y - y0) % floor_h
                        if local_y == 0 or local_y == floor_h - 1 or (x - x0) % bay_step == 0 or (z - z0) % bay_step == 0:
                            self.set_wall_tex(x, y, z, wall_id, wall_alt, 0.05)
                        else:
                            self.set_block(x, y, z, win_id)
                    elif style == "cyberpunk":
                        local_y = (y - y0) % floor_h
                        # Dark sleek monolith with glowing neon vertical fins & horizontal energy bands
                        if local_y == floor_h - 1 and (x - x0) % 2 == 0:
                            self.set_block(x, y, z, accent_id)
                        elif ((x - x0) % bay_step == 2 or (z - z0) % bay_step == 2) and local_y in (1, 2, 3):
                            self.set_block(x, y, z, win_id)
                        else:
                            self.set_wall_tex(x, y, z, wall_id, wall_alt, 0.10)
                    elif use_stripe:
                        self.set_block(x, y, z, stripe_id)
                    else:
                        self.set_wall_tex(x, y, z, wall_id, wall_alt, 0.10)

        # 2. Intermediate interior floors + warm ceiling lanterns so windows softly glow!
        for fy in floor_ys[1:]:
            if fy < y1:
                self.fill_box(x0 + 1, fy, z0 + 1, x1 - 1, fy, z1 - 1, trim_id)
        for fy in floor_ys:
            ly = min(y1 - 1, fy + floor_h - 2)
            if ly > fy:
                for lx in range(x0 + 3, x1 - 2, max(4, w // 3)):
                    for lz in range(z0 + 3, z1 - 2, max(4, d // 3)):
                        self.set_block(lx, ly, lz, glow_id)

        # 3. Outer relief pilasters, cornice belt-courses & recessed windows on ALL 4 facades!
        # (Ensures 3-block deep architectural relief from every single viewing angle!)
        def _decorate_facade(fixed_axis: str, fixed_coord: int, out_dir: int, u0: int, u1: int) -> None:
            span_u = u1 - u0
            st_out = {
                ("z", -1): ST_SOUTH, ("z", 1): ST_NORTH,
                ("x", -1): ST_EAST, ("x", 1): ST_WEST,
            }[(fixed_axis, out_dir)]
            st_corbel = {
                ("z", -1): ST_TOP_SOUTH, ("z", 1): ST_TOP_NORTH,
                ("x", -1): ST_TOP_EAST, ("x", 1): ST_TOP_WEST,
            }[(fixed_axis, out_dir)]

            def _put(u: int, yy: int, depth_out: int, blk: int, st: int = 0) -> None:
                if fixed_axis == "z":
                    self.set_block(u, yy, fixed_coord + out_dir * depth_out, blk, st)
                else:
                    self.set_block(fixed_coord + out_dir * depth_out, yy, u, blk, st)

            # Full-height outer corner piers (+1 depth) + upper cornice band (+1 depth)
            for yy in range(y0, y1 + 1):
                _put(u0, yy, 1, pil_id, ST_AXIS_Y)
                _put(u1, yy, 1, pil_id, ST_AXIS_Y)
            for u in range(u0, u1 + 1):
                _put(u, y1, 1, trim_st, st_corbel)
                if style == "modern_glass" and cantilever > 0:
                    for c_d in range(1, cantilever + 1):
                        _put(u, y1, c_d, trim_id)
                        _put(u, y0, c_d, trim_id)
                for fy in floor_ys[1:]:
                    if fy < y1:
                        _put(u, fy, 1, trim_sl, ST_SLAB_TOP)

            # Rhythmic exterior pilasters & recessed windows per floor
            if span_u >= 6 and style not in ("modern_glass", "stripe"):
                n_bays = max(1, (span_u - 2) // bay_step)
                bay_w = (span_u - 2) / float(n_bays)
                for b in range(n_bays):
                    bu0 = int(round(u0 + 1 + b * bay_w))
                    bu1 = int(round(u0 + 1 + (b + 1) * bay_w))
                    # Intermediate exterior pilaster
                    if b > 0 and style in ("classic", "gothic", "victorian", "timber_frame", "chinese", "cyberpunk"):
                        for yy in range(y0, y1 + 1):
                            _put(bu0, yy, 1, pil_id, ST_AXIS_Y)
                    w_mid = (bu0 + bu1) // 2
                    win_half = 1 if (bu1 - bu0) >= 5 else 0
                    for fi, fy in enumerate(floor_ys):
                        wy0 = fy + (2 if fi == 0 else 1)
                        wy1 = min(y1 - 1, fy + floor_h - 2)
                        if wy1 < wy0:
                            continue
                        for wu in range(w_mid - win_half, w_mid + win_half + 1):
                            if wu <= u0 + 1 or wu >= u1 - 1:
                                continue
                            for wy in range(wy0, wy1 + 1):
                                if recess_win:
                                    _put(wu, wy, 0, 0)       # Punch real 1-block deep shadow recess!
                                    _put(wu, wy, -1, win_id) # Glazing sits 1 block recessed inside!
                                else:
                                    _put(wu, wy, 0, win_id)
                            # Window sill (+1 stair) & arch lintel
                            _put(wu, wy0 - 1, 1, trim_sl, ST_SLAB_TOP)
                            if wy1 + 1 <= y1:
                                _put(wu, wy1 + 1, 1, trim_st, st_corbel)
                        # Gothic pointed window apex or Victorian header
                        if style == "gothic" and wy1 + 1 < y1:
                            _put(w_mid, wy1 + 1, 0, 0)
                            _put(w_mid, wy1 + 1, -1, win_id)
                        # Cyberpunk glowing vertical neon bar along pilaster
                        if style == "cyberpunk" and b > 0:
                            for wy in range(wy0, wy1 + 1):
                                _put(bu0, wy, 1, accent_id)

        _decorate_facade("z", z0, -1, x0, x1)
        _decorate_facade("z", z1, 1, x0, x1)
        _decorate_facade("x", x0, -1, z0, z1)
        _decorate_facade("x", x1, 1, z0, z1)

        # 4. Grand Entrance Portal (semicircle arch / Gothic pointed / circular cottage door!)
        if door_side in ("north", "south", "east", "west") and arch_door != "none":
            is_z = door_side in ("north", "south")
            out_dir = -1 if door_side in ("north", "west") else 1
            fc = z0 if door_side == "north" else (z1 if door_side == "south" else (x0 if door_side == "west" else x1))
            uc = cx if is_z else cz
            frame_id = self.bid(op.get("door_frame", "$accent"), "stripped_oak_log")
            door_blk = self.bid(op.get("door_block", "dark_oak_planks"), "dark_oak_planks")
            lan_id = self.bid("$lantern", "lantern")
            dw = 2 if min(w, d) >= 10 else 1
            dh = min(h - 2, 5 if arch_door == "round" else 4)

            def _dp(u: int, yy: int, depth_out: int, blk: int, st: int = 0, overwrite: bool = True) -> None:
                if is_z:
                    self.set_block(u, yy, fc + out_dir * depth_out, blk, st, overwrite=overwrite)
                else:
                    self.set_block(fc + out_dir * depth_out, yy, u, blk, st, overwrite=overwrite)

            if arch_door == "round":
                # Iconic circular cottage door!
                rad = max(2.2, min(3.4, dh / 2.0))
                cy_d = y0 + 1 + rad
                for du in range(-int(rad) - 2, int(rad) + 3):
                    for yy in range(y0 + 1, int(cy_d + rad + 2)):
                        dist = math.sqrt(du * du + (yy - cy_d) ** 2)
                        if dist <= rad - 0.35:
                            _dp(uc + du, yy, 1, 0)
                            _dp(uc + du, yy, 0, 0)
                            _dp(uc + du, yy, -1, door_blk)
                        elif dist <= rad + 0.85:
                            _dp(uc + du, yy, 1, frame_id)
                            _dp(uc + du, yy, 0, frame_id)
                _dp(uc, int(round(cy_d)), -1, self.bid("gold_block", "gold_block"))  # Brass doorknob!
                _dp(uc - int(rad) - 2, y0 + 2, 2, lan_id)
                _dp(uc + int(rad) + 2, y0 + 2, 2, lan_id)
            else:
                for du in range(-dw - 1, dw + 2):
                    for yy in range(y0 + 1, y0 + dh + 2):
                        in_u = abs(du) <= dw
                        if arch_door == "pointed":
                            ok_h = (yy - (y0 + 1)) <= dh - abs(du)
                        elif arch_door == "semicircle":
                            ok_h = (yy - (y0 + 1)) < dh - (1 if abs(du) == dw else 0)
                        else:
                            ok_h = (yy - (y0 + 1)) < dh
                        if in_u and ok_h:
                            _dp(uc + du, yy, 1, 0)
                            _dp(uc + du, yy, 0, 0)
                            if yy <= y0 + 2 and abs(du) == 0:
                                _dp(uc + du, yy, -1, 0)
                        elif abs(du) == dw + 1 or yy == y0 + dh + 1:
                            _dp(uc + du, yy, 1, pil_id, ST_AXIS_Y)
                            _dp(uc + du, yy, 2, trim_id if yy == y0 + dh + 1 else 0, overwrite=False)
                _dp(uc - dw - 1, y0 + 3, 2, lan_id)
                _dp(uc + dw + 1, y0 + 3, 2, lan_id)

    def op_cyl_tower(self, op: Dict[str, Any]) -> None:
        """
        Sculpted circular or octagonal tapered tower drum (Lighthouse, Castle Keep, Watchtower, Observatory).
        Features: smooth radius tapering (r_bottom -> r_top), optional crisp horizontal stripes,
        exterior vertical relief ribs, cantilevered lookout gallery with zero-overlap balustrade,
        and optional 360-degree glowing glass beacon lantern room!
        """
        cx = int(op.get("cx", self.sx // 2))
        cz = int(op.get("cz", self.sz // 2))
        y0 = self.resolve_y(op.get("y", 1), cx, cz, default_y=1, offset=0)
        r_bot = max(3.0, float(op.get("r_bottom", op.get("r", 6))))
        r_top = max(2.5, float(op.get("r_top", r_bot)))
        h = max(6, int(op.get("h", 26)))
        sides = int(op.get("sides", 0))  # 0 = smooth circle, 8 = octagonal
        wall_id = self.bid(op.get("wall", "$wall"), "stone_bricks")
        wall_alt = self.bid(op.get("wall_alt", "$wall_alt"), "calcite")
        fnd_id = self.bid(op.get("foundation", "$foundation"), "deepslate_bricks")
        trim_id = self.bid(op.get("trim", "$trim"), "smooth_stone")
        pil_id = self.bid(op.get("pillar", "$pillar"), "quartz_pillar")
        win_id = self.bid(op.get("window", "$window"), "light_blue_stained_glass")
        glow_id = self.bid(op.get("glow", "$glow"), "sea_lantern")
        fence_id = self.bid(op.get("fence", "$fence"), "iron_bars")
        stripe_h = int(op.get("stripe_band_h", 0))
        stripe_id = self.bid(op.get("stripe_block", "$wall_sec"), "white_concrete")
        ribs = int(op.get("ribs", 4))  # 0, 4, or 8 vertical structural ribs
        balcony_y = op.get("balcony_y", None)
        lantern_room = bool(op.get("lantern_room", False))
        lantern_h = max(4, int(op.get("lantern_h", 5)))
        crenellations = bool(op.get("crenellations", False))

        def _rad_dist(dx: float, dz: float) -> float:
            if sides == 8:
                ax, az = abs(dx), abs(dz)
                return max(ax, az, (ax + az) * 0.7071)
            return math.sqrt(dx * dx + dz * dz)

        body_h = h - (lantern_h if lantern_room else 0)
        for dy in range(body_h):
            y = y0 + dy
            t = dy / max(1.0, float(body_h - 1))
            r = r_bot * (1.0 - t) + r_top * t
            ri = int(math.ceil(r)) + 2
            is_stripe = (stripe_h > 0 and ((dy // stripe_h) % 2 == 1))
            is_belt = (dy == 0 or dy == 1 or dy == body_h - 1 or (stripe_h == 0 and dy > 3 and dy % 8 == 0))
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    dist = _rad_dist(dx, dz)
                    if dist <= r + 0.35:
                        if dist >= r - 1.25 or dy == 0 or dy == body_h - 1:
                            if dy <= 2:
                                self.set_block(cx + dx, y, cz + dz, fnd_id)
                            elif is_belt:
                                self.set_block(cx + dx, y, cz + dz, trim_id)
                            elif is_stripe:
                                self.set_block(cx + dx, y, cz + dz, stripe_id)
                            else:
                                self.set_wall_tex(cx + dx, y, cz + dz, wall_id, wall_alt, 0.10)
                        else:
                            self.set_block(cx + dx, y, cz + dz, 0)
                    # Sculpted exterior vertical ribs (+1 block proud of cylinder!)
                    elif ribs > 0 and r + 0.35 < dist <= r + 1.35:
                        ang = math.atan2(dz, dx)
                        step_a = 2.0 * math.pi / ribs
                        rem = abs(((ang + step_a / 2.0) % step_a) - step_a / 2.0)
                        if rem < 0.14:
                            self.set_block(cx + dx, y, cz + dz, pil_id, ST_AXIS_Y)

            # Tall arched slit windows on 4 cardinal faces
            if dy >= 4 and dy < body_h - 2 and (dy % 7 in (0, 1, 2)):
                for sdx, sdz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    wx = cx + int(round(sdx * r))
                    wz = cz + int(round(sdz * r))
                    self.set_block(wx, y, wz, 0)
                    self.set_block(wx - sdx, y, wz - sdz, win_id)

        # Cantilevered lookout gallery / observation balcony
        bal_ys: List[int] = []
        if balcony_y is not None:
            bal_ys.append(int(balcony_y))
        elif lantern_room or crenellations:
            bal_ys.append(y0 + body_h - 1)

        for by in bal_ys:
            t_b = max(0.0, min(1.0, (by - y0) / max(1.0, float(body_h - 1))))
            rb = r_bot * (1.0 - t_b) + r_top * t_b + 2.0
            ri = int(math.ceil(rb)) + 1
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    dist = _rad_dist(dx, dz)
                    if dist <= rb + 0.25:
                        if dist >= rb - 2.3:
                            self.set_block(cx + dx, by, cz + dz, trim_id)
                        # Corbel ring underneath
                        if rb - 1.4 <= dist <= rb - 0.25:
                            self.set_block(cx + dx, by - 1, cz + dz, fnd_id)
                        # Zero-overlap outer balustrade railing
                        if rb - 0.75 <= dist <= rb + 0.25:
                            if crenellations and (dx + dz) % 2 == 0:
                                self.set_block(cx + dx, by + 1, cz + dz, wall_id)
                            else:
                                self.set_block(cx + dx, by + 1, cz + dz, fence_id)

        # 360-degree glass beacon lantern room (Lighthouse / Watchtower crown!)
        if lantern_room:
            ly0 = y0 + body_h
            rl = max(2.5, r_top - 0.4)
            ri = int(math.ceil(rl)) + 1
            for dy in range(lantern_h):
                y = ly0 + dy
                for dx in range(-ri, ri + 1):
                    for dz in range(-ri, ri + 1):
                        dist = _rad_dist(dx, dz)
                        if dist <= rl + 0.25:
                            if dy == lantern_h - 1:
                                self.set_block(cx + dx, y, cz + dz, trim_id)
                            elif dist >= rl - 0.9:
                                # Corner iron mullions + panoramic beacon glass
                                if abs(dx) == abs(dz) and abs(dx) >= 2:
                                    self.set_block(cx + dx, y, cz + dz, pil_id, ST_AXIS_Y)
                                else:
                                    self.set_block(cx + dx, y, cz + dz, win_id)
                            elif dist <= 1.4 and 1 <= dy <= lantern_h - 2:
                                self.set_block(cx + dx, y, cz + dz, glow_id)
                            else:
                                self.set_block(cx + dx, y, cz + dz, 0)

    def op_roof_gable(self, op: Dict[str, Any]) -> None:
        """Sealed pitched gable roof with real directional *_stairs, deep overhanging eaves & attic pediment."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 11))
        cz = int(op.get("cz", self.sz // 2))
        w = max(5, int(op.get("w", 16)))
        d = max(5, int(op.get("d", 14)))
        axis = str(op.get("axis", "x" if w >= d else "z")).lower()  # Ridge runs along axis
        overhang = max(1, min(3, int(op.get("overhang", 2))))
        pitch = float(op.get("pitch", 1.0))  # 1.0 = 45deg, 1.35 = steep gothic/alpine
        roof_id = self.bid(op.get("roof", "$roof"), "deepslate_tiles")
        st_id, sl_id = self.pair_stair_slab_ids(op.get("roof", "$roof"))
        ridge_id = self.bid(op.get("ridge", "$roof_ridge"), "polished_deepslate")
        wall_id = self.bid(op.get("wall", "$wall"), "calcite")
        trim_id = self.bid(op.get("trim", "$trim"), "smooth_stone")
        win_id = self.bid(op.get("window", "$window"), "light_blue_stained_glass")

        half_w = w // 2
        half_d = d // 2
        span_across = half_d if axis == "x" else half_w
        max_h = max(3, int(round((span_across + overhang) * pitch)))

        for step in range(span_across + overhang + 1):
            ry = y0 + int(round(step * pitch))
            dist_from_ridge = (span_across + overhang) - step
            if axis == "x":
                za, zb = cz - dist_from_ridge, cz + dist_from_ridge
                for x in range(cx - half_w - overhang, cx + half_w + overhang + 1):
                    is_end = (x == cx - half_w - overhang or x == cx + half_w + overhang)
                    blk_st = trim_id if is_end and step == 0 else st_id
                    if dist_from_ridge == 0:
                        self.set_block(x, ry, cz, ridge_id)
                        self.set_block(x, ry + 1, cz, sl_id, ST_SLAB_BOT)
                    else:
                        self.set_block(x, ry, za, blk_st, ST_SOUTH)
                        self.set_block(x, ry, zb, blk_st, ST_NORTH)
                        # Seal underside soffit so roof is 100% leak-free!
                        self.set_block(x, ry - 1, za + 1, roof_id, overwrite=False)
                        self.set_block(x, ry - 1, zb - 1, roof_id, overwrite=False)
                    # Solid triangular gable-end wall + attic oculus window
                    if x in (cx - half_w, cx + half_w) and dist_from_ridge <= half_d:
                        for iz in range(cz - dist_from_ridge + 1, cz + dist_from_ridge):
                            if step == max_h // 2 and abs(iz - cz) <= 1:
                                self.set_block(x, ry, iz, win_id)
                            else:
                                self.set_block(x, ry, iz, wall_id)
            else:
                xa, xb = cx - dist_from_ridge, cx + dist_from_ridge
                for z in range(cz - half_d - overhang, cz + half_d + overhang + 1):
                    is_end = (z == cz - half_d - overhang or z == cz + half_d + overhang)
                    blk_st = trim_id if is_end and step == 0 else st_id
                    if dist_from_ridge == 0:
                        self.set_block(cx, ry, z, ridge_id)
                        self.set_block(cx, ry + 1, z, sl_id, ST_SLAB_BOT)
                    else:
                        self.set_block(xa, ry, z, blk_st, ST_EAST)
                        self.set_block(xb, ry, z, blk_st, ST_WEST)
                        self.set_block(xa + 1, ry - 1, z, roof_id, overwrite=False)
                        self.set_block(xb - 1, ry - 1, z, roof_id, overwrite=False)
                    if z in (cz - half_d, cz + half_d) and dist_from_ridge <= half_w:
                        for ix in range(cx - dist_from_ridge + 1, cx + dist_from_ridge):
                            if step == max_h // 2 and abs(ix - cx) <= 1:
                                self.set_block(ix, ry, z, win_id)
                            else:
                                self.set_block(ix, ry, z, wall_id)

    def op_roof_hip(self, op: Dict[str, Any]) -> None:
        """Sealed 4-way hipped or mansard roof with directional stairs wrapping all 4 slopes cleanly."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 11))
        cz = int(op.get("cz", self.sz // 2))
        w = max(5, int(op.get("w", 16)))
        d = max(5, int(op.get("d", 14)))
        overhang = max(1, min(3, int(op.get("overhang", 2))))
        h_cap = int(op.get("max_h", max(w, d) // 2 + 2))
        roof_id = self.bid(op.get("roof", "$roof"), "deepslate_tiles")
        st_id, sl_id = self.pair_stair_slab_ids(op.get("roof", "$roof"))
        ridge_id = self.bid(op.get("ridge", "$roof_ridge"), "polished_deepslate")

        rx0 = w // 2 + overhang
        rz0 = d // 2 + overhang
        steps = min(rx0, rz0, h_cap)
        for s in range(steps + 1):
            y = y0 + s
            rx, rz = rx0 - s, rz0 - s
            if rx <= 0 or rz <= 0:
                self.fill_box(cx - max(0, rx), y, cz - max(0, rz), cx + max(0, rx), y, cz + max(0, rz), ridge_id)
                break
            if s == steps:
                # Flat mansard deck / ridge cap
                self.fill_box(cx - rx, y, cz - rz, cx + rx, y, cz + rz, roof_id)
                for x in range(cx - rx, cx + rx + 1):
                    self.set_block(x, y, cz - rz, ridge_id)
                    self.set_block(x, y, cz + rz, ridge_id)
                for z in range(cz - rz, cz + rz + 1):
                    self.set_block(cx - rx, y, z, ridge_id)
                    self.set_block(cx + rx, y, z, ridge_id)
                break
            # Perimeter stair ring + inner sealed core ring
            for x in range(cx - rx, cx + rx + 1):
                self.set_block(x, y, cz - rz, st_id, ST_SOUTH)
                self.set_block(x, y, cz + rz, st_id, ST_NORTH)
                if rx > 1 and rz > 1:
                    self.set_block(x, y, cz - rz + 1, roof_id, overwrite=False)
                    self.set_block(x, y, cz + rz - 1, roof_id, overwrite=False)
            for z in range(cz - rz + 1, cz + rz):
                self.set_block(cx - rx, y, z, st_id, ST_EAST)
                self.set_block(cx + rx, y, z, st_id, ST_WEST)
                if rx > 1 and rz > 1:
                    self.set_block(cx - rx + 1, y, z, roof_id, overwrite=False)
                    self.set_block(cx + rx - 1, y, z, roof_id, overwrite=False)

    def op_roof_pagoda(self, op: Dict[str, Any]) -> None:
        """
        Sweeping East-Asian Chinese/Japanese curved flying-eaves roof (飞檐歇山顶 / 攒尖顶)!
        Features true upturned wing-tip corners, deep overhanging eaves, visible vermilion/timber
        dougong bracket undersides, directional tile stairs, and gilded ridge finial ornaments!
        """
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 11))
        cz = int(op.get("cz", self.sz // 2))
        w = max(6, int(op.get("w", 18)))
        d = max(6, int(op.get("d", 14)))
        overhang = max(2, min(4, int(op.get("overhang", 3))))
        h = max(4, int(op.get("h", min(w, d) // 2 + 2)))
        upcurve = float(op.get("upcurve", 2.4))
        roof_id = self.bid(op.get("roof", "$roof"), "deepslate_tiles")
        st_id, sl_id = self.pair_stair_slab_ids(op.get("roof", "$roof"))
        ridge_id = self.bid(op.get("ridge", "$accent"), "gold_block")
        beam_id = self.bid(op.get("beam", "$pillar"), "red_terracotta")

        rx0 = w // 2 + overhang
        rz0 = d // 2 + overhang
        # Visible red/timber dougong eaves bracket collar underneath
        for x in range(cx - rx0 + 1, cx + rx0):
            if (x - cx) % 2 == 0:
                self.set_block(x, y0 - 1, cz - rz0 + 2, beam_id)
                self.set_block(x, y0 - 1, cz + rz0 - 2, beam_id)
        for z in range(cz - rz0 + 1, cz + rz0):
            if (z - cz) % 2 == 0:
                self.set_block(cx - rx0 + 2, y0 - 1, z, beam_id)
                self.set_block(cx + rx0 - 2, y0 - 1, z, beam_id)

        # Concave sweeping parabolic surface with corner flying-eaves lift!
        for x in range(cx - rx0, cx + rx0 + 1):
            for z in range(cz - rz0, cz + rz0 + 1):
                ux = abs(x - cx) / max(1.0, float(rx0))
                uz = abs(z - cz) / max(1.0, float(rz0))
                u = max(ux, uz)
                # Parabolic concave sweep rising sharply near center ridge
                base_h = ((1.0 - u) ** 1.45) * h
                # Corner flying-eaves upturned lift when BOTH ux and uz approach 1.0!
                corner_t = max(0.0, (min(ux, uz) - 0.55) / 0.45) * max(0.0, (u - 0.55) / 0.45)
                lift = (corner_t ** 1.4) * upcurve
                ry = y0 + int(round(base_h + lift))

                # Determine block type: razor-sharp main ridge + 4 diagonal hip ridges vs upturned corner eaves vs sloped tile stairs
                is_main_ridge = (w >= d and abs(z - cz) == 0 and abs(x - cx) <= max(1, (rx0 - rz0) + 2)) or (
                    d > w and abs(x - cx) == 0 and abs(z - cz) <= max(1, (rz0 - rx0) + 2)
                )
                is_diag_hip = (abs(ux - uz) < 0.06 and u > 0.25)
                # Seal underside cleanly (2 blocks deep so steep curves never leak interior glow!)
                if u < 0.94:
                    self.set_block(x, ry - 1, z, roof_id, overwrite=False)
                    if ry - 2 >= y0:
                        self.set_block(x, ry - 2, z, roof_id, overwrite=False)

                if is_main_ridge:
                    self.set_block(x, ry, z, roof_id)
                    self.set_block(x, ry + 1, z, ridge_id)
                    if (w >= d and abs(x - cx) == max(1, (rx0 - rz0) + 2)) or (d > w and abs(z - cz) == max(1, (rz0 - rx0) + 2)):
                        self.set_block(x, ry + 2, z, ridge_id)
                elif lift >= 0.85:
                    self.set_block(x, ry, z, sl_id, ST_SLAB_TOP if lift > 1.5 else ST_SLAB_BOT)
                    if is_diag_hip and u > 0.86:
                        self.set_block(x, ry + 1, z, ridge_id)
                elif is_diag_hip:
                    self.set_block(x, ry, z, roof_id)
                elif ux > uz:
                    st = ST_EAST if x < cx else ST_WEST
                    self.set_block(x, ry, z, st_id, st)
                else:
                    st = ST_SOUTH if z < cz else ST_NORTH
                    self.set_block(x, ry, z, st_id, st)

    def op_roof_dome(self, op: Dict[str, Any]) -> None:
        """
        Classical hemisphere, Islamic onion, Gothic pointed, or Astronomical Observatory dome
        (with real observation slit & telescope barrel!), exterior meridian ribs, drum collar, and finial!
        """
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 18))
        cz = int(op.get("cz", self.sz // 2))
        r = max(3.5, float(op.get("r", 8)))
        h = max(4.0, float(op.get("h", r * 1.15)))
        shape = str(op.get("shape", "hemisphere")).lower()  # hemisphere | onion | pointed | observatory_slit
        roof_id = self.bid(op.get("roof", "$roof"), "oxidized_copper")
        rib_id = self.bid(op.get("rib", "$trim"), "smooth_quartz")
        finial_id = self.bid(op.get("finial", "$accent"), "gold_block")
        ribs = int(op.get("ribs", 8))
        finial_h = int(op.get("finial_h", 4))

        hi = int(math.ceil(h))
        for dy in range(hi + 1):
            t = dy / max(1.0, float(hi))
            if shape == "onion":
                # Bulges out at t=0.25, then gracefully sweeps inward to a sharp ogee point
                rad = r * (1.0 + 0.16 * math.sin(math.pi * min(1.0, t * 1.7))) * ((1.0 - t) ** 0.85)
                if t > 0.72:
                    rad *= max(0.0, (1.0 - t) / 0.28) ** 0.55
            elif shape == "pointed":
                rad = r * ((1.0 - t ** 1.35) ** 0.72)
            else:
                rad = r * math.sqrt(max(0.0, 1.0 - t * t))
            ri = int(math.ceil(rad)) + 1
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    dist = math.sqrt(dx * dx + dz * dz)
                    if rad - 1.25 <= dist <= rad + 0.45:
                        # Real astronomical observatory dome observation slit on south (+Z) meridian!
                        if shape == "observatory_slit" and abs(dx) <= 1 and dz >= 0 and dy >= 1:
                            self.set_block(cx + dx, y0 + dy, cz + dz, self.bid("polished_deepslate", "deepslate_bricks") if abs(dx) == 1 else 0)
                            continue
                        is_rib = False
                        if ribs > 0 and rad >= 2.5:
                            ang = math.atan2(dz, dx)
                            sa = 2.0 * math.pi / ribs
                            if abs(((ang + sa / 2.0) % sa) - sa / 2.0) < 0.11:
                                is_rib = True
                        self.set_block(cx + dx, y0 + dy, cz + dz, rib_id if is_rib else roof_id)

        # Observatory telescope tube peeking cleanly out of the slit!
        if shape == "observatory_slit":
            tube_id = self.bid(op.get("telescope", "copper_block"), "iron_block")
            lens_id = self.bid("light_blue_stained_glass", "glass")
            for k in range(int(r * 1.15)):
                ty = y0 + 2 + int(round(k * 0.65))
                tz = cz + k
                self.set_block(cx, ty, tz, tube_id)
                self.set_block(cx, ty + 1, tz, tube_id)
            self.set_block(cx, y0 + 2 + int(round(r * 1.15 * 0.65)), cz + int(r * 1.15), lens_id)
        elif finial_h > 0:
            for k in range(1, finial_h + 1):
                self.set_block(cx, y0 + hi + k, cz, finial_id)

    def op_roof_spire(self, op: Dict[str, Any]) -> None:
        """Razor-sharp tall Gothic / Fairytale / Wizard conical, pyramidal, or spiral spire."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 20))
        cz = int(op.get("cz", self.sz // 2))
        r = max(2.5, float(op.get("r", 5)))
        h = max(6, int(op.get("h", 16)))
        shape = str(op.get("shape", "cone")).lower()  # cone | pyramid | curved | spiral
        roof_id = self.bid(op.get("roof", "$roof"), "deepslate_tiles")
        trim_id = self.bid(op.get("trim", "$accent"), "gold_block")
        finial_h = int(op.get("finial_h", 4))

        for dy in range(h):
            t = dy / max(1.0, float(h - 1))
            if shape == "curved":
                rad = r * ((1.0 - t) ** 1.45)
            else:
                rad = r * (1.0 - t)
            ri = int(math.ceil(rad)) + 1
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    dist = max(abs(dx), abs(dz)) if shape == "pyramid" else math.sqrt(dx * dx + dz * dz)
                    if rad - 1.1 <= dist <= rad + 0.45:
                        is_spiral = False
                        if shape == "spiral" and rad > 1.2:
                            ang = (math.atan2(dz, dx) + dy * 0.45) % (math.pi)
                            is_spiral = ang < 0.35
                        is_band = (dy == 0 or dy == h // 2)
                        self.set_block(cx + dx, y0 + dy, cz + dz, trim_id if (is_spiral or is_band) else roof_id)
        for k in range(finial_h):
            self.set_block(cx, y0 + h + k, cz, trim_id)

    def op_roof_mound(self, op: Dict[str, Any]) -> None:
        """Organic grass/moss sod roof mound seamlessly crowning a cottage with wildflowers & bushes."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 8))
        cz = int(op.get("cz", self.sz // 2))
        rx = max(4.0, float(op.get("rx", 11)))
        rz = max(4.0, float(op.get("rz", 10)))
        h = max(3, int(op.get("h", 7)))
        top_id = self.bid(op.get("top", "$ground"), "grass_block")
        alt_id = self.bid(op.get("alt", "$ground_alt"), "moss_block")
        body_id = self.bid("dirt", "dirt")
        fl_ids = [self.bid(f, "poppy") for f in ("poppy", "dandelion", "cornflower", "azure_bluet")]

        for x in range(max(0, int(cx - rx - 1)), min(self.sx, int(cx + rx + 2))):
            for z in range(max(0, int(cz - rz - 1)), min(self.sz, int(cz + rz + 2))):
                r = math.sqrt(((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2) + _fbm2(x, z, self.seed + 3) * 0.08
                if r > 1.0:
                    continue
                ry = y0 + int(round(h * math.cos(r * math.pi * 0.5) ** 1.15))
                for yy in range(y0, ry + 1):
                    if yy == ry:
                        self.set_wall_tex(x, yy, z, top_id, alt_id, 0.25)
                    elif yy >= ry - 2:
                        self.set_block(x, yy, z, body_id)
                if ry + 1 < self.sy and _hash_noise(x, ry, z, 57) < 0.028:
                    self.set_block(x, ry + 1, z, fl_ids[int(_hash_noise(x, z, ry, 9) * len(fl_ids)) % len(fl_ids)], overwrite=False)

    def op_arch_bridge(self, op: Dict[str, Any]) -> None:
        """
        Stone arch bridge, wooden coastal boardwalk/pier, or futuristic glass/neon skybridge
        connecting ANY two 3D points (x1, y1, z1) -> (x2, y2, z2)!
        """
        x1, y1, z1 = int(op.get("x1", 20)), int(op.get("y1", 10)), int(op.get("z1", 48))
        x2, y2, z2 = int(op.get("x2", 70)), int(op.get("y2", y1)), int(op.get("z2", 48))
        width = max(3, int(op.get("width", 5)))
        style = str(op.get("style", "stone_arch")).lower()  # stone_arch | skybridge | pier
        arch_rise = float(op.get("arch_rise", 3.5 if style == "stone_arch" else 0.0))
        deck_id = self.bid(op.get("deck", "$path" if style != "pier" else "spruce_planks"), "stone_bricks")
        wall_id = self.bid(op.get("wall", "$foundation"), "stone_bricks")
        rail_id = self.bid(op.get("rail", "$fence"), "stone_brick_wall")
        win_id = self.bid(op.get("window", "$window"), "purple_stained_glass")
        glow_id = self.bid(op.get("glow", "$glow"), "lantern")
        pil_id = self.bid(op.get("pillar", "$pillar"), "spruce_log")

        dist = math.hypot(x2 - x1, z2 - z1)
        steps = max(2, int(math.ceil(dist * 1.5)))
        nx = -(z2 - z1) / max(1e-4, dist)
        nz = (x2 - x1) / max(1e-4, dist)
        half_w = width / 2.0

        for i in range(steps + 1):
            t = i / float(steps)
            bx = x1 + (x2 - x1) * t
            bz = z1 + (z2 - z1) * t
            by = y1 + (y2 - y1) * t + math.sin(math.pi * t) * arch_rise
            iy = int(round(by))

            for w_off in np.linspace(-half_w, half_w, width + 2):
                px = int(round(bx + nx * w_off))
                pz = int(round(bz + nz * w_off))
                is_edge = abs(w_off) >= half_w - 0.55

                self.set_block(px, iy, pz, wall_id if is_edge else deck_id)
                if style == "skybridge":
                    # Enclosed glass & glowing neon skywalk tunnel!
                    for hy in range(1, 5):
                        if hy == 4:
                            self.set_block(px, iy + hy, pz, wall_id if is_edge else win_id)
                        elif is_edge:
                            self.set_block(px, iy + hy, pz, glow_id if (i % 6 == 0 and hy == 2) else win_id)
                        else:
                            self.set_block(px, iy + hy, pz, 0)
                    # Sleek underside truss
                    if is_edge:
                        self.set_block(px, iy - 1, pz, glow_id if i % 4 == 0 else wall_id)
                elif style == "pier":
                    # Coastal timber pier with vertical log pilings reaching water/ground!
                    if is_edge:
                        if i % 6 == 0:
                            self.set_block(px, iy + 1, pz, pil_id, ST_AXIS_Y)
                            self.set_block(px, iy + 2, pz, glow_id)
                            for py in range(iy - 1, -1, -1):
                                if self.in_bounds(px, py, pz) and self.bg[px, py, pz] not in (0, self.bid("water", "water")):
                                    break
                                self.set_block(px, py, pz, pil_id, ST_AXIS_Y)
                        else:
                            self.set_block(px, iy + 1, pz, rail_id)
                else:
                    # Stone arch bridge with catenary stone spandrel wall & rhythmic bridge lanterns!
                    if is_edge:
                        self.set_block(px, iy + 1, pz, rail_id)
                        if i % 7 == 0:
                            self.set_block(px, iy + 1, pz, wall_id)
                            self.set_block(px, iy + 2, pz, glow_id)
                    # Catenary masonry arch underside down to supports at ends
                    arch_clear = math.sin(math.pi * t) * max(3.0, arch_rise + 3.0)
                    bot_arch = int(round(min(y1, y2) - 4 + arch_clear))
                    for py in range(iy - 1, max(0, bot_arch - 1), -1):
                        self.set_block(px, py, pz, wall_id)

    def op_colonnade(self, op: Dict[str, Any]) -> None:
        """Classical / temple / courtyard perimeter or linear colonnade with arched bays & entablature."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 1))
        cz = int(op.get("cz", self.sz // 2))
        w = max(6, int(op.get("w", 20)))
        d = max(4, int(op.get("d", 16)))
        h = max(4, int(op.get("h", 7)))
        spacing = max(3, int(op.get("spacing", 4)))
        pil_id = self.bid(op.get("pillar", "$pillar"), "quartz_pillar")
        trim_id = self.bid(op.get("trim", "$trim"), "smooth_quartz")
        fnd_id = self.bid(op.get("foundation", "$foundation"), "stone_bricks")

        x0, x1 = cx - w // 2, cx + (w - 1) // 2
        z0, z1 = cz - d // 2, cz + (d - 1) // 2
        # Top entablature cornice beam
        for x in range(x0, x1 + 1):
            for z in (z0, z1):
                self.set_block(x, y0 + h - 1, z, trim_id)
                self.set_block(x, y0 + h, z, trim_id)
        for z in range(z0, z1 + 1):
            for x in (x0, x1):
                self.set_block(x, y0 + h - 1, z, trim_id)
                self.set_block(x, y0 + h, z, trim_id)
        # Evenly spaced columns along perimeter
        xs = list(range(x0, x1 + 1, spacing))
        if xs[-1] != x1:
            xs.append(x1)
        zs = list(range(z0, z1 + 1, spacing))
        if zs[-1] != z1:
            zs.append(z1)
        cols = set([(x, z0) for x in xs] + [(x, z1) for x in xs] + [(x0, z) for z in zs] + [(x1, z) for z in zs])
        for px, pz in cols:
            self.set_block(px, y0, pz, fnd_id)
            for yy in range(y0 + 1, y0 + h - 1):
                self.set_block(px, yy, pz, pil_id, ST_AXIS_Y)

    def op_staircase(self, op: Dict[str, Any]) -> None:
        """Grand exterior stepped staircase with directional *_stairs & stone side parapets."""
        x1, y1, z1 = int(op.get("x1", 40)), int(op.get("y1", 1)), int(op.get("z1", 60))
        x2, y2, z2 = int(op.get("x2", 40)), int(op.get("y2", 10)), int(op.get("z2", 48))
        width = max(3, int(op.get("width", 5)))
        st_id, _ = self.pair_stair_slab_ids(op.get("block", "$foundation"))
        wall_id = self.bid(op.get("block", "$foundation"), "stone_bricks")

        dx, dz = x2 - x1, z2 - z1
        if abs(dx) >= abs(dz):
            facing = ST_EAST if dx > 0 else ST_WEST
        else:
            facing = ST_SOUTH if dz > 0 else ST_NORTH
        steps = max(2, int(max(abs(dx), abs(dz), abs(y2 - y1))))
        dist = max(1e-4, math.hypot(dx, dz))
        nx, nz = -dz / dist, dx / dist
        hw = width // 2
        for i in range(steps + 1):
            t = i / float(steps)
            bx = x1 + dx * t
            bz = z1 + dz * t
            by = int(round(y1 + (y2 - y1) * t))
            for k in range(-hw - 1, hw + 2):
                px = int(round(bx + nx * k))
                pz = int(round(bz + nz * k))
                if abs(k) == hw + 1:
                    self.set_block(px, by, pz, wall_id)
                    self.set_block(px, by + 1, pz, wall_id)
                else:
                    self.set_block(px, by, pz, st_id, facing)
                    for uy in range(by - 1, max(0, min(y1, y2) - 1), -1):
                        if self.in_bounds(px, uy, pz) and self.bg[px, uy, pz] != 0:
                            break
                        self.set_block(px, uy, pz, wall_id)

    def op_chimney(self, op: Dict[str, Any]) -> None:
        """Tapered masonry/industrial brick chimney stack with corbeled crown & wispy smoke puffs."""
        cx = int(op.get("x", op.get("cx", self.sx // 2)))
        y0 = int(op.get("y", 10))
        cz = int(op.get("z", op.get("cz", self.sz // 2)))
        h = max(5, int(op.get("h", 14)))
        r = max(1, int(op.get("r", 1)))
        blk = self.bid(op.get("block", "bricks"), "bricks")
        trim = self.bid(op.get("trim", "$trim"), "polished_deepslate")
        smoke = bool(op.get("smoke", True))
        smoke_id = self.bid("white_stained_glass", "cobweb")

        for dy in range(h):
            cur_r = r if dy < h // 2 else max(1, r - 1)
            for dx in range(-cur_r, cur_r + 1):
                for dz in range(-cur_r, cur_r + 1):
                    if cur_r >= 2 and abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    is_crown = (dy == h - 1)
                    if is_crown or abs(dx) == cur_r or abs(dz) == cur_r or cur_r == 1:
                        self.set_block(cx + dx, y0 + dy, cz + dz, trim if is_crown else blk)
        if smoke:
            for k in range(1, 6):
                sx_p = cx + (k // 2)
                sy_p = y0 + h + k
                sz_p = cz + (k // 3)
                self.set_block(sx_p, sy_p, sz_p, smoke_id, overwrite=False)
                if k >= 3:
                    self.set_block(sx_p + 1, sy_p, sz_p, smoke_id, overwrite=False)

    def op_gear_wheel(self, op: Dict[str, Any]) -> None:
        """Decorative steampunk/clocktower cogwheel with radial teeth & hub axle!"""
        cx, cy, cz = int(op.get("cx", 48)), int(op.get("cy", 20)), int(op.get("cz", 48))
        r = max(3, int(op.get("r", 6)))
        axis = str(op.get("axis", "z")).lower()  # normal axis: z or x
        blk = self.bid(op.get("block", "copper_block"), "copper_block")
        hub = self.bid(op.get("hub", "gold_block"), "gold_block")
        teeth = max(6, int(op.get("teeth", 8)))

        for u in range(-r - 2, r + 3):
            for v in range(-r - 2, r + 3):
                dist = math.sqrt(u * u + v * v)
                ang = math.atan2(v, u)
                tooth_phase = ((ang / (2.0 * math.pi)) * teeth) % 1.0
                on_rim = (r - 1.2 <= dist <= r + 0.3)
                on_tooth = (r < dist <= r + 1.5) and (tooth_phase < 0.42)
                on_spoke = (dist < r - 0.8) and (abs(u) <= 0.5 or abs(v) <= 0.5)
                on_hub = dist <= 1.4
                if on_hub or on_rim or on_tooth or on_spoke:
                    b = hub if on_hub else blk
                    if axis == "z":
                        self.set_block(cx + u, cy + v, cz, b)
                    else:
                        self.set_block(cx, cy + v, cz + u, b)

    def op_windmill_sails(self, op: Dict[str, Any]) -> None:
        """4 diagonal timber & sailcloth windmill blades mounted on a tower face."""
        cx, cy, cz = int(op.get("cx", 48)), int(op.get("cy", 26)), int(op.get("cz", 48))
        length = max(6, int(op.get("length", 12)))
        axis = str(op.get("axis", "z")).lower()
        wood = self.bid(op.get("wood", "spruce_planks"), "spruce_planks")
        sail = self.bid(op.get("sail", "white_wool"), "white_wool")
        for b in range(4):
            ang = math.radians(45 + b * 90)
            ca, sa = math.cos(ang), math.sin(ang)
            pa, pb = -sa, ca
            for k in range(length + 1):
                u = int(round(k * ca))
                v = int(round(k * sa))
                if axis == "z":
                    self.set_block(cx + u, cy + v, cz, wood)
                else:
                    self.set_block(cx, cy + v, cz + u, wood)
                if k >= 3:
                    for w_s in (1, 2, 3):
                        su = int(round(k * ca + w_s * pa))
                        sv = int(round(k * sa + w_s * pb))
                        if axis == "z":
                            self.set_block(cx + su, cy + sv, cz, sail)
                        else:
                            self.set_block(cx, cy + sv, cz + su, sail)

    def op_tree(self, op: Dict[str, Any]) -> None:
        """Organic multi-cluster architectural tree (NEVER a flat pancake!). Supports oak/cherry/spruce/willow/fantasy."""
        cx = int(op.get("x", op.get("cx", 20)))
        cz = int(op.get("z", op.get("cz", 20)))
        y0 = int(op.get("y", self.ground_y_at(cx, cz) + 1))
        h = max(5, int(op.get("h", 10)))
        kind = str(op.get("kind", "oak")).lower()
        log_map = {
            "cherry": ("cherry_log", "cherry_leaves"),
            "spruce": ("spruce_log", "spruce_leaves"),
            "willow": ("oak_log", "oak_leaves"),
            "fantasy": ("warped_stem", "amethyst_block"),
            "oak": ("oak_log", "oak_leaves"),
        }
        def_log, def_leaf = log_map.get(kind, ("oak_log", "oak_leaves"))
        log_id = self.bid(op.get("log", def_log), def_log)
        leaf_id = self.bid(op.get("leaves", def_leaf), def_leaf)
        glow_id = self.bid("$glow", "shroomlight")

        # Trunk with 6-connected solid elbows (NEVER diagonally detached!) + rooted flares
        y_base_min = max(0, y0 - 4)
        self.ground_down(cx, y0, cz, log_id, max_drop=6)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.set_block(cx + dx, y0, cz + dz, log_id, ST_AXIS_Y, overwrite=False)
            self.ground_down(cx + dx, y0, cz + dz, log_id, max_drop=4)
        tx, tz = float(cx), float(cz)
        prev_ix, prev_iz = cx, cz
        sway_x = (_hash_noise(cx, y0, cz, 11) - 0.5) * 0.22
        sway_z = (_hash_noise(cx, y0, cz, 23) - 0.5) * 0.22
        for dy in range(h):
            tx += sway_x if dy > 2 else 0.0
            tz += sway_z if dy > 2 else 0.0
            ix, iz = int(round(tx)), int(round(tz))
            # Fill 6-connected horizontal elbow whenever trunk steps sideways!
            if ix != prev_ix:
                self.set_block(ix, y0 + max(0, dy - 1), prev_iz, log_id, ST_AXIS_Y)
            if iz != prev_iz:
                self.set_block(ix, y0 + max(0, dy - 1), iz, log_id, ST_AXIS_Y)
            self.set_block(ix, y0 + dy, iz, log_id, ST_AXIS_Y)
            prev_ix, prev_iz = ix, iz

        top_x, top_y, top_z = prev_ix, y0 + h - 1, prev_iz
        if kind == "spruce":
            # Layered conical pine boughs
            for dy in range(2, h + 3):
                t = (dy - 2) / max(1.0, float(h))
                rad = max(0.8, (1.0 - t) * (h * 0.42)) * (1.15 if dy % 2 == 0 else 0.72)
                ri = int(math.ceil(rad))
                for dx in range(-ri, ri + 1):
                    for dz in range(-ri, ri + 1):
                        if math.hypot(dx, dz) <= rad:
                            self.set_block(top_x + dx, y0 + dy, top_z + dz, leaf_id, overwrite=False)
        else:
            # 6-9 asymmetric overlapping organic canopy puff clusters anchored by solid branch logs!
            r_base = max(2.2, h * 0.34)
            clusters = [(0, 1, 0, r_base)]
            for ci in range(7):
                ang = ci * 0.92 + _hash_noise(cx, ci, cz, 7) * 0.5
                dist = r_base * (0.55 + 0.35 * _hash_noise(ci, cx, cz, 19))
                dy_c = int(round((_hash_noise(cx, cz, ci, 31) - 0.35) * r_base * 0.7))
                rc = r_base * (0.62 + 0.25 * _hash_noise(ci, cz, cx, 43))
                clusters.append((int(round(math.cos(ang) * dist)), dy_c, int(round(math.sin(ang) * dist)), rc))
            for ox, oy, oz, rc in clusters:
                # Draw a 6-connected branch from trunk top to cluster center so NO cluster ever floats!
                steps_b = max(1, abs(ox) + abs(oy) + abs(oz))
                for sb in range(steps_b + 1):
                    tb = sb / float(steps_b)
                    bx = top_x + int(round(ox * tb))
                    by = top_y + int(round(oy * tb))
                    bz = top_z + int(round(oz * tb))
                    self.set_block(bx, by, bz, log_id, ST_AXIS_Y, overwrite=False)
                ri = int(math.ceil(rc))
                for dx in range(-ri, ri + 1):
                    for dy in range(-ri, ri + 1):
                        for dz in range(-ri, ri + 1):
                            if (dx * dx + (dy * 1.2) ** 2 + dz * dz) <= rc * rc:
                                b = glow_id if (kind == "fantasy" and _hash_noise(dx, dy, dz, 99) < 0.08) else leaf_id
                                self.set_block(top_x + ox + dx, top_y + oy + dy, top_z + oz + dz, b, overwrite=False)
            # Hanging willow/cherry tendrils
            if kind in ("willow", "cherry"):
                for dx in range(-int(r_base * 1.4), int(r_base * 1.4) + 1):
                    for dz in range(-int(r_base * 1.4), int(r_base * 1.4) + 1):
                        if _hash_noise(top_x + dx, top_y, top_z + dz, 61) < 0.14:
                            if self.in_bounds(top_x + dx, top_y - 1, top_z + dz) and self.bg[top_x + dx, top_y - 1, top_z + dz] == leaf_id:
                                drop = 2 + int(_hash_noise(dx, dz, top_y, 71) * 3)
                                for dd in range(1, drop + 1):
                                    self.set_block(top_x + dx, top_y - 1 - dd, top_z + dz, leaf_id, overwrite=False)

    def op_waterfall(self, op: Dict[str, Any]) -> None:
        """Cascading rocky waterfall flowing from top cliff/island edge down into a foamy splash pool."""
        x = int(op.get("x", self.sx // 2))
        y_top = int(op.get("y_top", 28))
        y_bot = int(op.get("y_bot", 1))
        z = int(op.get("z", self.sz // 2))
        width = max(2, int(op.get("width", 3)))
        facing = str(op.get("facing", "south")).lower()
        water_id = self.bid(op.get("water", "$water"), "water")
        foam_id = self.bid("white_stained_glass", "white_concrete")
        rock_id = self.bid(op.get("rock", "$cliff"), "mossy_cobblestone")

        ddx, ddz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}.get(facing, (0, 1))
        px, pz = (-ddz, ddx)
        hw = width // 2
        for y in range(y_top, max(0, y_bot - 1), -1):
            t = (y_top - y) / max(1.0, float(y_top - y_bot))
            out = int(round(1.0 + 1.8 * t))
            for k in range(-hw, hw + 1):
                wx = x + ddx * out + px * k
                wz = z + ddz * out + pz * k
                self.set_block(wx, y, wz, water_id)
                if y == y_bot:
                    self.set_block(wx, y + 1, wz, foam_id, overwrite=False)
        # Splash basin at bottom
        cx_p, cz_p = x + ddx * 3, z + ddz * 3
        for dx in range(-width - 1, width + 2):
            for dz in range(-width - 1, width + 2):
                r = math.hypot(dx, dz)
                if r <= width + 0.5:
                    self.set_block(cx_p + dx, y_bot, cz_p + dz, water_id)
                elif r <= width + 1.5 and _hash_noise(cx_p + dx, y_bot, cz_p + dz, 17) < 0.65:
                    self.set_block(cx_p + dx, y_bot, cz_p + dz, rock_id)

    def op_courtyard_wall(self, op: Dict[str, Any]) -> None:
        """Enclosing courtyard/castle curtain wall with battlements or tiled coping & optional arched gate."""
        cx = int(op.get("cx", self.sx // 2))
        y0 = int(op.get("y", 1))
        cz = int(op.get("cz", self.sz // 2))
        w = max(8, int(op.get("w", 34)))
        d = max(8, int(op.get("d", 34)))
        h = max(3, int(op.get("h", 5)))
        wall_id = self.bid(op.get("wall", "$wall"), "stone_bricks")
        cap_id = self.bid(op.get("cap", "$roof"), "deepslate_tiles")
        pil_id = self.bid(op.get("pillar", "$pillar"), "polished_deepslate")
        gate_side = str(op.get("gate_side", "south")).lower()
        crenellated = bool(op.get("crenellated", False))

        x0, x1 = cx - w // 2, cx + (w - 1) // 2
        z0, z1 = cz - d // 2, cz + (d - 1) // 2
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                if not (x in (x0, x1) or z in (z0, z1)):
                    continue
                is_post = (x in (x0, x1) and z in (z0, z1)) or ((x - x0) % 6 == 0 and z in (z0, z1)) or ((z - z0) % 6 == 0 and x in (x0, x1))
                # Always ground wall perimeter down into sloping terrain so walls NEVER float in midair!
                self.ground_down(x, y0, z, pil_id if is_post else wall_id, max_drop=10)
                for yy in range(y0, y0 + h):
                    self.set_block(x, yy, z, pil_id if is_post else wall_id)
                if crenellated:
                    if (x + z) % 2 == 0 or is_post:
                        self.set_block(x, y0 + h, z, cap_id)
                else:
                    self.set_block(x, y0 + h, z, cap_id)
        # Carve arched moon/castle gate opening
        if gate_side in ("north", "south", "east", "west"):
            for du in range(-2, 3):
                for dy in range(0, min(h, 4)):
                    if dy == min(h, 4) - 1 and abs(du) == 2:
                        continue
                    gx = cx + du if gate_side in ("north", "south") else (x0 if gate_side == "west" else x1)
                    gz = (z0 if gate_side == "north" else z1) if gate_side in ("north", "south") else cz + du
                    self.set_block(gx, y0 + dy, gz, 0)

    def op_crystal_spire(self, op: Dict[str, Any]) -> None:
        """Faceted glowing crystal cluster / floating energy monolith for sci-fi, sky islands & Atlantis."""
        cx, y0, cz = int(op.get("cx", 48)), int(op.get("y", 10)), int(op.get("cz", 48))
        h = max(5, int(op.get("h", 12)))
        r = max(1.5, float(op.get("r", 2.5)))
        tilt_x = float(op.get("tilt_x", 0.15))
        tilt_z = float(op.get("tilt_z", 0.0))
        blk = self.bid(op.get("block", "amethyst_block"), "amethyst_block")
        glow = self.bid(op.get("glow", "$glow"), "sea_lantern")
        for dy in range(h):
            t = dy / max(1.0, float(h - 1))
            rad = r * math.sin(math.pi * min(0.95, 0.25 + 0.75 * t))
            px, pz = cx + dy * tilt_x, cz + dy * tilt_z
            ri = int(math.ceil(rad)) + 1
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    if abs(dx) + abs(dz) <= rad * 1.25:
                        self.set_block(int(round(px + dx)), y0 + dy, int(round(pz + dz)), glow if (dy == h // 2 and dx == 0 and dz == 0) else blk)

    def op_garden_path(self, op: Dict[str, Any]) -> None:
        """Winding stone/plank footpath with glowing lamp posts & flanking flower beds."""
        x1, z1 = int(op.get("x1", 48)), int(op.get("z1", 80))
        x2, z2 = int(op.get("x2", 48)), int(op.get("z2", 52))
        y_opt = op.get("y", None)
        width = max(2, int(op.get("width", 3)))
        blk = self.bid(op.get("block", "$path"), "stone_bricks")
        alt = self.bid(op.get("alt", "cobblestone"), "cobblestone")
        lamp_blk = self.bid("$fence", "spruce_fence")
        lan_blk = self.bid("$lantern", "lantern")
        lamps = bool(op.get("lamps", True))

        dist = max(1.0, math.hypot(x2 - x1, z2 - z1))
        steps = int(math.ceil(dist * 1.4))
        nx, nz = -(z2 - z1) / dist, (x2 - x1) / dist
        hw = width / 2.0
        # Determine safe ceiling y so garden_path NEVER climbs onto a house roof or overhang!
        y_start = int(y_opt) if y_opt is not None else self.ground_y_at(x1, z1)
        max_path_y = int(op.get("max_y", y_start + 5))
        for i in range(steps + 1):
            t = i / float(steps)
            wiggle = math.sin(t * math.pi * 2.0) * 1.8 * math.sin(t * math.pi)
            bx = x1 + (x2 - x1) * t + nx * wiggle
            bz = z1 + (z2 - z1) * t + nz * wiggle
            for w_off in np.linspace(-hw, hw, width + 1):
                px, pz = int(round(bx + nx * w_off)), int(round(bz + nz * w_off))
                py = int(y_opt) if y_opt is not None else self.ground_y_at(px, pz, max_y=max_path_y)
                # Only paint path if there is open sky/air right above (never bury inside wall or climb roofs!)
                if py <= max_path_y and self.in_bounds(px, py + 1, pz) and self.bg[px, py + 1, pz] == 0:
                    self.set_wall_tex(px, py, pz, blk, alt, 0.25)
            if lamps and i > 4 and i < steps - 5 and i % 9 == 0:
                lx = int(round(bx + nx * (hw + 1.5)))
                lz = int(round(bz + nz * (hw + 1.5)))
                ly = (int(y_opt) if y_opt is not None else self.ground_y_at(lx, lz, max_y=max_path_y)) + 1
                if ly <= max_path_y + 1 and self.in_bounds(lx, ly, lz) and self.bg[lx, ly, lz] == 0:
                    self.ground_down(lx, ly, lz, blk, max_drop=4)
                    for k in range(3):
                        self.set_block(lx, ly + k, lz, lamp_blk)
                    self.set_block(lx, ly + 3, lz, lan_blk)

    # Low-level geometric escape hatches for bespoke custom accents
    def op_voxel_box(self, op: Dict[str, Any]) -> None:
        blk = self.bid(op.get("block", "$wall"))
        hollow = bool(op.get("hollow", False))
        x0, y0, z0 = int(op["x0"]), int(op["y0"]), int(op["z0"])
        x1, y1, z1 = int(op["x1"]), int(op["y1"]), int(op["z1"])
        self.fill_box(x0, y0, z0, x1, y1, z1, blk)
        if hollow and abs(x1 - x0) >= 2 and abs(y1 - y0) >= 2 and abs(z1 - z0) >= 2:
            self.fill_box(min(x0, x1) + 1, min(y0, y1) + 1, min(z0, z1) + 1, max(x0, x1) - 1, max(y0, y1) - 1, max(z0, z1) - 1, 0)

    def op_voxel_ring(self, op: Dict[str, Any]) -> None:
        """Horizontal halo / glowing cyberpunk ring / architectural torus."""
        cx, cy, cz = int(op.get("cx", 48)), int(op.get("cy", 30)), int(op.get("cz", 48))
        r = max(3.0, float(op.get("r", 10)))
        thick = max(1.0, float(op.get("thickness", 1.2)))
        blk = self.bid(op.get("block", "$glow"), "sea_lantern")
        ri = int(math.ceil(r + thick)) + 1
        for dx in range(-ri, ri + 1):
            for dz in range(-ri, ri + 1):
                if abs(math.hypot(dx, dz) - r) <= thick * 0.65:
                    self.set_block(cx + dx, cy, cz + dz, blk)

    def op_voxel_cylinder(self, op: Dict[str, Any]) -> None:
        cx, y0, cz = int(op.get("cx", 48)), int(op.get("y", 1)), int(op.get("cz", 48))
        r = max(1.0, float(op.get("r", 4)))
        h = max(1, int(op.get("h", 6)))
        hollow = bool(op.get("hollow", False))
        blk = self.bid(op.get("block", "$wall"))
        ri = int(math.ceil(r)) + 1
        for dy in range(h):
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    d = math.hypot(dx, dz)
                    if d <= r + 0.25 and ((not hollow) or d >= r - 1.0):
                        self.set_block(cx + dx, y0 + dy, cz + dz, blk)

    def op_voxel_ellipsoid(self, op: Dict[str, Any]) -> None:
        cx, cy, cz = int(op.get("cx", 48)), int(op.get("cy", 15)), int(op.get("cz", 48))
        rx = max(1.5, float(op.get("rx", 5)))
        ry = max(1.5, float(op.get("ry", 5)))
        rz = max(1.5, float(op.get("rz", 5)))
        hollow = bool(op.get("hollow", False))
        blk = self.bid(op.get("block", "$wall"))
        for dx in range(-int(rx) - 1, int(rx) + 2):
            for dy in range(-int(ry) - 1, int(ry) + 2):
                for dz in range(-int(rz) - 1, int(rz) + 2):
                    d = math.sqrt((dx / rx) ** 2 + (dy / ry) ** 2 + (dz / rz) ** 2)
                    if d <= 1.0 and ((not hollow) or d >= 0.78):
                        self.set_block(cx + dx, cy + dy, cz + dz, blk)

    def op_carve_box(self, op: Dict[str, Any]) -> None:
        self.fill_box(int(op["x0"]), int(op["y0"]), int(op["z0"]), int(op["x1"]), int(op["y1"]), int(op["z1"]), 0)

    def execute_op(self, op: Dict[str, Any]) -> None:
        kind = str(op.get("op", op.get("type", ""))).strip().lower()
        fn = getattr(self, f"op_{kind}", None)
        if fn is None:
            self.warnings.append(f"Unknown op '{kind}' skipped")
            return
        try:
            fn(op)
            self.op_count += 1
        except Exception as e:
            self.warnings.append(f"Op '{kind}' error: {e}")


def compile_arch_dsl(
    blueprint: Dict[str, Any],
    vocab: BlockVocab = DEFAULT_VOCAB,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Compile an Ouranos-ArchDSL JSON blueprint dict into `(block_grid, state_grid, audit_metrics)`.
    Supports arbitrary canvas sizes (default 96x96x96, up to 224x192x224!).
    """
    raw_size = blueprint.get("size", [96, 96, 96])
    if isinstance(raw_size, int):
        size = (raw_size, raw_size, raw_size)
    elif isinstance(raw_size, (list, tuple)) and len(raw_size) == 3:
        size = (int(raw_size[0]), int(raw_size[1]), int(raw_size[2]))
    else:
        size = (96, 96, 96)

    cv = ArchCanvas(size=size, palette=blueprint.get("palette"), vocab=vocab, seed=seed)
    for op in blueprint.get("ops", []):
        if isinstance(op, dict):
            cv.execute_op(op)

    audit = audit_compiled_build(cv.bg, cv.sg, vocab=vocab, clipped_voxels=cv.clipped_voxels, warnings=cv.warnings, op_count=cv.op_count)
    return cv.bg, cv.sg, audit


def audit_compiled_build(
    bg: np.ndarray,
    sg: np.ndarray,
    vocab: BlockVocab = DEFAULT_VOCAB,
    clipped_voxels: int = 0,
    warnings: Optional[List[str]] = None,
    op_count: int = 0,
) -> Dict[str, Any]:
    """Deterministic structural & aesthetic telemetry for VLM Critic & QA gates."""
    occ = bg > 0
    total_solid = int(occ.sum())
    sx, sy, sz = bg.shape
    if total_solid == 0:
        return {
            "total_solid": 0, "bbox": [0, 0, 0], "unique_blocks": 0, "stairs_count": 0,
            "window_count": 0, "glow_count": 0, "floating_components": 0, "clipped_voxels": clipped_voxels,
            "warnings": (warnings or []) + ["Empty build (0 solid voxels)!"],
        }

    xs, ys, zs = np.nonzero(occ)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    bd = int(zs.max() - zs.min() + 1)
    vals, cnts = np.unique(bg[occ], return_counts=True)

    stairs_cnt = 0
    win_cnt = 0
    glow_cnt = 0
    for v, c in zip(vals.tolist(), cnts.tolist()):
        nm = vocab.decode_id(int(v)).lower()
        if nm.endswith("_stairs") or nm.endswith("_slab"):
            stairs_cnt += int(c)
        if "glass" in nm or "pane" in nm:
            win_cnt += int(c)
        if any(g in nm for g in ("lantern", "froglight", "glowstone", "shroomlight")):
            glow_cnt += int(c)

    labeled, num_cc = ndimage.label(occ)
    cc_sizes = np.bincount(labeled.ravel())[1:] if num_cc > 0 else np.array([])
    small_floaters = int((cc_sizes < 20).sum()) if len(cc_sizes) > 0 else 0
    edge_touch_top = int((ys >= sy - 1).sum())

    warns = list(warnings or [])
    if edge_touch_top > 10:
        warns.append(f"Roof/spire clipped top of canvas ({edge_touch_top} voxels at y={sy-1}); increase canvas height or lower tower.")
    if clipped_voxels > 50:
        warns.append(f"{clipped_voxels} voxels fell outside canvas bounds [{sx},{sy},{sz}]; expand size or recenter.")
    if total_solid < 1500:
        warns.append("Build looks too small/sparse (<1,500 blocks).")

    return {
        "canvas": [sx, sy, sz],
        "ops_executed": op_count,
        "total_solid": total_solid,
        "bbox": [bw, bh, bd],
        "y_range": [int(ys.min()), int(ys.max())],
        "unique_blocks": int(len(vals)),
        "stairs_slabs_count": stairs_cnt,
        "window_count": win_cnt,
        "glow_count": glow_cnt,
        "connected_components": int(num_cc),
        "tiny_floaters": small_floaters,
        "clipped_voxels": int(clipped_voxels),
        "warnings": warns,
    }


ARCH_DSL_SPEC_PROMPT = """You are **Ouranos-ArchDSL**, a world-class Master Minecraft 1.21.11 Architect & 3D Spatial Planner.
Convert the user's architectural idea into a rich, cohesive, museum-grade **Ouranos-ArchDSL JSON blueprint**!

OUTPUT FORMAT: Output ONLY a single valid JSON object (no markdown fences, no extra prose):
{
  "title": "Short English/Chinese title",
  "size": [96, 96, 96],
  "palette": {
    "ground": "grass_block", "ground_alt": "moss_block", "path": "stone_bricks",
    "cliff": "stone", "cliff_alt": "andesite",
    "foundation": "deepslate_bricks", "foundation_alt": "polished_deepslate",
    "wall": "calcite", "wall_alt": "smooth_quartz", "wall_sec": "red_concrete",
    "pillar": "quartz_pillar", "trim": "smooth_stone",
    "roof": "oxidized_copper", "roof_ridge": "polished_deepslate",
    "window": "light_blue_stained_glass", "accent": "copper_block",
    "glow": "ochre_froglight", "lantern": "lantern", "fence": "dark_oak_fence",
    "foliage": "oak_leaves", "log": "spruce_log", "water": "water"
  },
  "ops": [ ... ordered list of architectural operations from bottom terrain -> plinth -> main structures -> towers/wings -> roofs -> bridges/paths -> trees/accents ... ]
}

AVAILABLE PRIMITIVES (all coords within [0..size-1], center around cx=size[0]//2, cz=size[2]//2, ground at y=0..2):
1. terrain_hill: {"op":"terrain_hill","cx":48,"cz":48,"rx":28,"rz":26,"base_y":0,"height":12,"flat_top_ratio":0.4,"flowers":true,"top":"$ground","cliff":"$cliff"}
2. cliff_island: {"op":"cliff_island","cx":48,"cz":48,"top_y":30,"rx":24,"rz":22,"depth":24,"crystals":true,"top":"$ground","rock":"$cliff"}
3. water_basin: {"op":"water_basin","cx":48,"cz":70,"w":46,"d":24,"y":0,"depth":3,"shape":"rect|circle|organic","has_rim":true,"glow_bed":false}
4. plinth: {"op":"plinth","cx":48,"y":0,"cz":48,"w":34,"d":28,"h":4,"arched_undercroft":false,"stair_apron":true,"balustrade":false}
5. hall_box: {"op":"hall_box","cx":48,"y":4,"cz":48,"w":22,"h":12,"d":16,"floors":2,"style":"classic|modern_glass|timber_frame|chinese|gothic|victorian|cyberpunk|stripe","door_side":"south|north|east|west|none","arch_door":"semicircle|pointed|round|square","cantilever_overhang":0,"wall":"$wall","trim":"$trim","pillar":"$pillar","window":"$window"}
6. cyl_tower: {"op":"cyl_tower","cx":48,"y":4,"cz":48,"r_bottom":7,"r_top":5,"h":34,"sides":0,"stripe_band_h":0,"stripe_block":"$wall_sec","ribs":4,"balcony_y":30,"lantern_room":false,"lantern_h":5,"crenellations":false,"wall":"$wall"}
7. roof_gable: {"op":"roof_gable","cx":48,"y":16,"cz":48,"w":22,"d":16,"axis":"x|z","overhang":2,"pitch":1.0,"roof":"$roof"}
8. roof_hip: {"op":"roof_hip","cx":48,"y":16,"cz":48,"w":22,"d":16,"overhang":2,"max_h":8,"roof":"$roof"}
9. roof_pagoda: {"op":"roof_pagoda","cx":48,"y":16,"cz":48,"w":24,"d":18,"overhang":3,"h":9,"upcurve":2.6,"roof":"$roof","beam":"$pillar","ridge":"$accent"}
10. roof_dome: {"op":"roof_dome","cx":48,"y":28,"cz":48,"r":8,"h":9,"shape":"hemisphere|onion|pointed|observatory_slit","ribs":8,"finial_h":4,"roof":"$roof"}
11. roof_spire: {"op":"roof_spire","cx":48,"y":30,"cz":48,"r":5.5,"h":16,"shape":"cone|pyramid|curved|spiral","finial_h":4,"roof":"$roof"}
12. roof_mound: {"op":"roof_mound","cx":48,"y":8,"cz":48,"rx":12,"rz":11,"h":7,"top":"$ground"}
13. arch_bridge: {"op":"arch_bridge","x1":26,"y1":18,"z1":48,"x2":70,"y2":18,"z2":48,"width":5,"style":"stone_arch|skybridge|pier","arch_rise":3.5}
14. colonnade: {"op":"colonnade","cx":48,"y":4,"cz":48,"w":28,"d":22,"h":7,"spacing":4}
15. staircase: {"op":"staircase","x1":48,"y1":1,"z1":72,"x2":48,"y2":10,"z2":60,"width":5}
16. chimney: {"op":"chimney","cx":56,"y":12,"cz":44,"h":14,"r":2,"block":"bricks","smoke":true}
17. gear_wheel: {"op":"gear_wheel","cx":48,"cy":22,"cz":39,"r":6,"axis":"z|x","teeth":8,"block":"copper_block"}
18. windmill_sails: {"op":"windmill_sails","cx":48,"cy":26,"cz":40,"length":12,"axis":"z|x"}
19. tree: {"op":"tree","x":24,"z":64,"h":11,"kind":"oak|cherry|spruce|willow|fantasy"}
20. waterfall: {"op":"waterfall","x":48,"y_top":30,"y_bot":1,"z":68,"width":4,"facing":"south|north|east|west"}
21. courtyard_wall: {"op":"courtyard_wall","cx":48,"y":1,"cz":48,"w":46,"d":42,"h":5,"gate_side":"south","crenellated":false}
22. crystal_spire: {"op":"crystal_spire","cx":32,"y":30,"cz":34,"h":12,"r":2.5,"tilt_x":0.2,"block":"amethyst_block"}
23. garden_path: {"op":"garden_path","x1":48,"z1":82,"x2":48,"z2":60,"width":3,"lamps":true}
24. Low-level accents: voxel_box (x0,y0,z0,x1,y1,z1,block,hollow), voxel_ring (cx,cy,cz,r,thickness,block), voxel_cylinder (cx,y,cz,r,h,block), voxel_ellipsoid (cx,cy,cz,rx,ry,rz,block), carve_box (x0,y0,z0,x1,y1,z1).

ARCHITECTURAL EXCELLENCE RULES (CRITICAL!):
- NEVER build a single lonely box! Compose **10-24 coordinated ops**: layered terrain/water/plinth, asymmetric multi-volume massing (main hall + side wing + tower/spire/dome + porch/colonnade + bridges/stairs + trees/paths/waterfalls)!
- EXACT VERTICAL ALIGNMENT: Every roof's `y` MUST equal `hall.y + hall.h` (or `tower.y + tower.h`) so roofs sit tightly sealed on walls with ZERO floating gap!
- EXACT GROUNDING: You may pass `"y": "auto_ground"` on plinth/hall_box/cyl_tower/tree to snap automatically onto terrain, AND compiler automatically extends foundation skirts downward on hills so buildings NEVER float!
- KEEP 6+ BLOCKS MARGIN from canvas edges (`x, z in [8..size-9]`, `max y < size[1]-5`) so ZERO roofs or spires get clipped!
- HONOR EVERY SINGLE DETAIL of the user prompt (colors, stripes, domes, bridges, docks, chimneys, trees, waterfalls, sci-fi rings, East-West fusion)!
- RESTRAINED HARMONIOUS PALETTE: Pick authentic, crisp Minecraft 1.21.11 blocks matching the theme (never random neon magenta windows unless pink/cyberpunk is explicitly requested!).

COMPACT GOLD-STANDARD EXAMPLE ('海边红白条纹灯塔配木屋码头'):
{"title":"海边红白条纹灯塔","size":[96,96,96],"palette":{"ground":"grass_block","cliff":"stone","foundation":"stone_bricks","wall":"white_concrete","wall_sec":"red_concrete","pillar":"stone_bricks","trim":"polished_andesite","roof":"oxidized_copper","window":"light_blue_stained_glass","accent":"copper_block","glow":"sea_lantern","lantern":"lantern","fence":"spruce_fence"},"ops":[{"op":"water_basin","cx":48,"cz":58,"w":84,"d":70,"y":0,"depth":4,"shape":"rect","has_rim":false},{"op":"terrain_hill","cx":46,"cz":38,"rx":24,"rz":20,"base_y":0,"height":14,"flat_top_ratio":0.48},{"op":"plinth","cx":42,"y":14,"cz":36,"w":18,"d":18,"h":4},{"op":"cyl_tower","cx":42,"y":18,"cz":36,"r_bottom":6.8,"r_top":4.6,"h":44,"stripe_band_h":5,"stripe_block":"red_concrete","wall":"white_concrete","balcony_y":55,"lantern_room":true,"lantern_h":6,"fence":"iron_bars"},{"op":"roof_dome","cx":42,"y":62,"cz":36,"r":5.0,"h":6.5,"shape":"pointed","roof":"oxidized_copper","rib":"copper_block","finial":"gold_block","finial_h":5},{"op":"hall_box","cx":58,"y":14,"cz":40,"w":14,"h":8,"d":12,"floors":1,"style":"timber_frame","wall":"calcite","pillar":"spruce_log","door_side":"south"},{"op":"roof_gable","cx":58,"y":22,"cz":40,"w":14,"d":12,"axis":"x","overhang":2,"roof":"deepslate_tiles"},{"op":"chimney","cx":62,"y":24,"cz":37,"h":8,"r":1,"block":"bricks","smoke":true},{"op":"staircase","x1":52,"y1":5,"z1":62,"x2":52,"y2":14,"z2":48,"width":4},{"op":"arch_bridge","x1":52,"y1":5,"z1":62,"x2":52,"y2":5,"z2":85,"width":5,"style":"pier","deck":"spruce_planks","pillar":"spruce_log","rail":"spruce_fence","glow":"lantern"},{"op":"tree","x":30,"z":34,"h":10,"kind":"spruce"}]}
"""
