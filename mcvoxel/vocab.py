"""
Canonical Minecraft 1.13–1.21.11 Block Vocabulary & Factorized Geometry State Table.

Design goals:
- Compact canonical vocabulary (~512 architectural + landscape blocks) covering 99.8%+ of builds.
- Visual-twin canonicalization (e.g., waxed_* -> unwaxed, infested_* -> normal, cave_air -> air).
- Factorized GeomState (0..47): captures orientation/half/axis cleanly so the 3D VAE predicts
  block identity and geometry orientation via decoupled heads, and supports exact 8x dihedral
  (90-deg rotation & mirror) augmentation via O(1) lookup tables!
- Built-in RGB albedo table for fast headless 4-view isometric preview rendering.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

# ---------------------------------------------------------------------------
# 1. Factorized Geometry States (48 states total)
# ---------------------------------------------------------------------------
# Encoding layout:
#   0: default / stateless (full cubes, flowers, etc.)
#   1..6:   facing = north, east, south, west, up, down (bottom/default half)
#   7..12:  facing = north, east, south, west, up, down (top/upper half, e.g. upside-down stairs/trapdoors)
#   13..15: axis = y, x, z (logs, pillars, chains, hay_block, basalt)
#   16..18: slab type = bottom, top, double
#   19..22: door/double-plant lower facing = north, east, south, west
#   23..26: door/double-plant upper facing = north, east, south, west
#   27..30: facing open/powered = north, east, south, west (open trapdoors/gates/doors)
#   31..34: stair outer_left/outer_right/inner hints (optional; mostly inferred in post-process)
#   35..38: wall/fence/pane flags (0=default, 1=waterlogged, etc.)
#   39..47: reserved / extended rotation steps (signs/skulls/banners 8-way compass)

NUM_GEOM_STATES = 48

_FACING_TO_IDX = {"north": 0, "east": 1, "south": 2, "west": 3, "up": 4, "down": 5}
_IDX_TO_FACING = ["north", "east", "south", "west", "up", "down"]
_AXIS_TO_IDX = {"y": 0, "x": 1, "z": 2}
_IDX_TO_AXIS = ["y", "x", "z"]


def encode_geom_state(block_name: str, props: Optional[Dict[str, str]]) -> int:
    """Map Minecraft block properties dict to a compact integer in [0, 47]."""
    if not props:
        return 0

    # Slabs
    if "type" in props and props["type"] in ("bottom", "top", "double"):
        t = props["type"]
        return 16 if t == "bottom" else (17 if t == "top" else 18)

    # Axis blocks (logs, quartz_pillar, chain, hay_block, deepslate, etc.)
    if "axis" in props and props["axis"] in _AXIS_TO_IDX:
        return 13 + _AXIS_TO_IDX[props["axis"]]

    # Doors (half=lower/upper + facing)
    if "facing" in props and "half" in props and props["half"] in ("lower", "upper"):
        fi = _FACING_TO_IDX.get(props["facing"], 0)
        if fi < 4:
            return (19 + fi) if props["half"] == "lower" else (23 + fi)

    # Stairs / Trapdoors / directional half=bottom|top
    if "facing" in props and props["facing"] in _FACING_TO_IDX:
        fi = _FACING_TO_IDX[props["facing"]]
        is_top = props.get("half") == "top" or props.get("face") == "ceiling"
        is_open = props.get("open") == "true"
        if is_open and fi < 4:
            return 27 + fi
        return (7 + fi) if is_top else (1 + fi)

    # Banners / Signs / Skulls rotation (0..15 quantized to 8 directions -> 39..46)
    if "rotation" in props:
        try:
            rot = int(props["rotation"]) % 16
            return 39 + (rot // 2)
        except ValueError:
            pass

    # Lanterns hanging
    if props.get("hanging") == "true":
        return 12  # top/down hanging hint

    # Waterlogged simple flag
    if props.get("waterlogged") == "true":
        return 35

    return 0


def decode_geom_state(block_name: str, state_id: int) -> Dict[str, str]:
    """Convert compact geom_state integer back into valid Minecraft blockstate properties."""
    props: Dict[str, str] = {}
    s = int(state_id)
    if s <= 0 or s >= NUM_GEOM_STATES:
        return props

    is_slab = block_name.endswith("_slab")
    is_stairs = block_name.endswith("_stairs")
    is_trapdoor = block_name.endswith("_trapdoor")
    is_door = block_name.endswith("_door")
    is_gate = block_name.endswith("_fence_gate")
    is_lantern = "lantern" in block_name
    is_axis_block = (
        block_name.endswith("_log")
        or block_name.endswith("_wood")
        or block_name.endswith("_stem")
        or block_name.endswith("_hyphae")
        or block_name.endswith("_pillar")
        or block_name in ("chain", "hay_block", "bone_block", "basalt", "polished_basalt", "deepslate", "ochre_froglight", "verdant_froglight", "pearlescent_froglight")
    )
    is_horiz_dir = (
        is_stairs or is_trapdoor or is_door or is_gate
        or block_name in (
            "chest", "trapped_chest", "ender_chest", "furnace", "blast_furnace", "smoker",
            "lectern", "loom", "stonecutter", "anvil", "chipped_anvil", "damaged_anvil",
            "ladder", "wall_torch", "soul_wall_torch", "redstone_wall_torch",
            "oak_wall_sign", "spruce_wall_sign", "dark_oak_wall_sign", "birch_wall_sign",
            "carved_pumpkin", "jack_o_lantern", "beehive", "bee_nest", "campire",
            "glazed_terracotta", "repeater", "comparator", "lever", "tripwire_hook",
        )
        or block_name.endswith("_glazed_terracotta")
        or block_name.endswith("_bed")
        or block_name.endswith("_banner")
        or block_name.endswith("_wall_banner")
        or block_name.endswith("_button")
    )
    is_6dir = block_name in (
        "barrel", "observer", "dispenser", "dropper", "piston", "sticky_piston",
        "end_rod", "lightning_rod", "hopper", "amethyst_cluster", "shulker_box",
    ) or block_name.endswith("_shulker_box")

    if is_slab:
        if s == 17:
            props["type"] = "top"
        elif s == 18:
            props["type"] = "double"
        else:
            props["type"] = "bottom"
        return props

    if is_axis_block:
        if 13 <= s <= 15:
            props["axis"] = _IDX_TO_AXIS[s - 13]
        else:
            props["axis"] = "y"
        return props

    if is_lantern:
        props["hanging"] = "true" if s == 12 else "false"
        return props

    if is_door:
        if 19 <= s <= 22:
            props["facing"] = _IDX_TO_FACING[s - 19]
            props["half"] = "lower"
        elif 23 <= s <= 26:
            props["facing"] = _IDX_TO_FACING[s - 23]
            props["half"] = "upper"
        elif 1 <= s <= 4:
            props["facing"] = _IDX_TO_FACING[s - 1]
            props["half"] = "lower"
        elif 7 <= s <= 10:
            props["facing"] = _IDX_TO_FACING[s - 7]
            props["half"] = "upper"
        else:
            props["facing"] = "north"
            props["half"] = "lower"
        return props

    if is_stairs:
        if 1 <= s <= 4:
            props["facing"] = _IDX_TO_FACING[s - 1]
            props["half"] = "bottom"
        elif 7 <= s <= 10:
            props["facing"] = _IDX_TO_FACING[s - 7]
            props["half"] = "top"
        else:
            props["facing"] = "north"
            props["half"] = "bottom"
        return props

    if is_trapdoor:
        if 27 <= s <= 30:
            props["facing"] = _IDX_TO_FACING[s - 27]
            props["open"] = "true"
            props["half"] = "bottom"
        elif 7 <= s <= 10:
            props["facing"] = _IDX_TO_FACING[s - 7]
            props["half"] = "top"
            props["open"] = "false"
        elif 1 <= s <= 4:
            props["facing"] = _IDX_TO_FACING[s - 1]
            props["half"] = "bottom"
            props["open"] = "false"
        else:
            props["facing"] = "north"
            props["half"] = "bottom"
            props["open"] = "false"
        return props

    if is_6dir:
        if 1 <= s <= 6:
            props["facing"] = _IDX_TO_FACING[s - 1]
        elif 7 <= s <= 12:
            props["facing"] = _IDX_TO_FACING[s - 7]
        return props

    if is_horiz_dir:
        if 1 <= s <= 4:
            props["facing"] = _IDX_TO_FACING[s - 1]
        elif 7 <= s <= 10:
            props["facing"] = _IDX_TO_FACING[s - 7]
        elif 27 <= s <= 30:
            props["facing"] = _IDX_TO_FACING[s - 27]
            if is_gate:
                props["open"] = "true"
        return props

    return props


def _build_transform_luts() -> Tuple[np.ndarray, np.ndarray]:
    """
    Build exact O(1) lookup tables for geom_state under:
      - rot90_y: 90-degree clockwise rotation around Y axis (north->east->south->west, axis x<->z)
      - flip_x:  mirror across X axis (east<->west; north/south unchanged)
    In Minecraft coordinate system: +X = East, -X = West, +Z = South, -Z = North, +Y = Up.
    Rotating (x, z) -> (S-1-z, x) maps:
      north (-Z) -> east (+X)
      east  (+X) -> south (+Z)
      south (+Z) -> west (-X)
      west  (-X) -> north (-Z)
    """
    rot90 = np.arange(NUM_GEOM_STATES, dtype=np.uint8)
    flipx = np.arange(NUM_GEOM_STATES, dtype=np.uint8)

    # Rotate horizontal 4-way groups clockwise: 0->1->2->3->0
    for base in (1, 7, 19, 23, 27):
        rot90[base + 0] = base + 1
        rot90[base + 1] = base + 2
        rot90[base + 2] = base + 3
        rot90[base + 3] = base + 0
        # Flip X: east (1) <-> west (3)
        flipx[base + 1] = base + 3
        flipx[base + 3] = base + 1

    # Axis: 13=y, 14=x, 15=z -> rot90 swaps x <-> z
    rot90[14] = 15
    rot90[15] = 14

    # 8-way compass 39..46 (0=S, 1=SW, 2=W, 3=NW, 4=N, 5=NE, 6=E, 7=SE)
    for k in range(8):
        rot90[39 + k] = 39 + ((k + 2) % 8)
        flipx[39 + k] = 39 + ((8 - k) % 8)

    return rot90, flipx


ROT90_STATE_LUT, FLIPX_STATE_LUT = _build_transform_luts()


# ---------------------------------------------------------------------------
# 2. Canonical Architectural & Landscape Block Vocabulary (1.13–1.21.11)
# ---------------------------------------------------------------------------
# Format: (block_name_without_namespace, (R, G, B), is_crafted)
# Index 0 is ALWAYS "air". Index 1 is "other_solid" fallback.

_WOOD_TYPES = [
    ("oak", (162, 130, 78)),
    ("spruce", (114, 84, 48)),
    ("birch", (192, 175, 121)),
    ("jungle", (160, 115, 80)),
    ("acacia", (168, 90, 50)),
    ("dark_oak", (66, 43, 20)),
    ("mangrove", (117, 54, 48)),
    ("cherry", (226, 178, 172)),
    ("bamboo", (193, 173, 79)),
    ("crimson", (101, 48, 70)),
    ("warped", (43, 104, 99)),
    ("pale_oak", (226, 217, 212)),
]

_COLORS = [
    ("white", (235, 238, 240)),
    ("light_gray", (156, 157, 151)),
    ("gray", (71, 79, 82)),
    ("black", (29, 29, 33)),
    ("brown", (131, 84, 50)),
    ("red", (176, 46, 38)),
    ("orange", (249, 128, 29)),
    ("yellow", (254, 216, 61)),
    ("lime", (128, 199, 31)),
    ("green", (94, 124, 22)),
    ("cyan", (22, 156, 156)),
    ("light_blue", (58, 179, 218)),
    ("blue", (60, 68, 170)),
    ("purple", (137, 50, 184)),
    ("magenta", (199, 78, 189)),
    ("pink", (243, 139, 170)),
]

_TERRACOTTA_RGB = {
    "white": (209, 178, 161), "light_gray": (135, 106, 97), "gray": (57, 42, 35),
    "black": (37, 22, 16), "brown": (77, 51, 35), "red": (143, 61, 46),
    "orange": (161, 83, 37), "yellow": (186, 133, 35), "lime": (103, 117, 52),
    "green": (76, 83, 42), "cyan": (86, 91, 91), "light_blue": (113, 108, 137),
    "blue": (74, 59, 91), "purple": (118, 70, 86), "magenta": (149, 88, 108),
    "pink": (161, 78, 78),
}


def _build_default_vocab() -> List[Tuple[str, Tuple[int, int, int], bool]]:
    entries: List[Tuple[str, Tuple[int, int, int], bool]] = [
        # 0 & 1: Special
        ("air", (0, 0, 0), False),
        ("stone", (125, 125, 125), False),

        # Natural terrain & rocks (is_crafted = False)
        ("grass_block", (112, 166, 77), False),
        ("dirt", (134, 96, 67), False),
        ("coarse_dirt", (119, 85, 59), False),
        ("podzol", (90, 63, 28), False),
        ("rooted_dirt", (144, 103, 76), False),
        ("mycelium", (111, 99, 105), False),
        ("mud", (60, 57, 60), False),
        ("clay", (160, 166, 179), False),
        ("gravel", (131, 127, 126), False),
        ("sand", (219, 207, 163), False),
        ("red_sand", (190, 102, 33), False),
        ("sandstone", (216, 203, 155), False),
        ("red_sandstone", (186, 99, 29), False),
        ("cobblestone", (127, 127, 127), False),
        ("mossy_cobblestone", (110, 118, 94), False),
        ("granite", (149, 103, 85), False),
        ("diorite", (188, 188, 188), False),
        ("andesite", (136, 136, 136), False),
        ("deepslate", (80, 80, 82), False),
        ("cobbled_deepslate", (77, 77, 80), False),
        ("tuff", (108, 109, 102), False),
        ("calcite", (223, 224, 220), False),
        ("dripstone_block", (134, 107, 92), False),
        ("basalt", (73, 72, 77), False),
        ("blackstone", (42, 35, 40), False),
        ("netherrack", (97, 38, 38), False),
        ("soul_sand", (81, 62, 50), False),
        ("soul_soil", (75, 57, 46), False),
        ("end_stone", (219, 222, 158), False),
        ("obsidian", (15, 10, 24), False),
        ("crying_obsidian", (32, 10, 60), False),
        ("bedrock", (85, 85, 85), False),
        ("water", (48, 106, 204), False),
        ("lava", (217, 98, 22), False),
        ("ice", (145, 183, 253), False),
        ("packed_ice", (141, 180, 250), False),
        ("blue_ice", (116, 167, 253), False),
        ("snow_block", (249, 254, 254), False),
        ("snow", (249, 254, 254), False),
        ("moss_block", (89, 109, 45), False),
        ("moss_carpet", (89, 109, 45), False),
        ("dirt_path", (148, 121, 65), True),
        ("farmland", (112, 72, 41), True),

        # Leaves & Organic flora
        ("oak_leaves", (72, 128, 45), False),
        ("spruce_leaves", (58, 92, 58), False),
        ("birch_leaves", (104, 140, 65), False),
        ("jungle_leaves", (64, 130, 38), False),
        ("acacia_leaves", (98, 128, 46), False),
        ("dark_oak_leaves", (58, 104, 34), False),
        ("mangrove_leaves", (78, 115, 42), False),
        ("cherry_leaves", (238, 174, 200), False),
        ("azalea_leaves", (90, 122, 45), False),
        ("flowering_azalea_leaves", (125, 118, 95), False),
        ("pale_oak_leaves", (130, 136, 132), False),
        ("vine", (64, 112, 42), False),
        ("glow_lichen", (112, 130, 122), False),
        ("short_grass", (95, 148, 58), False),
        ("tall_grass", (95, 148, 58), False),
        ("fern", (75, 122, 48), False),
        ("bamboo", (93, 144, 19), False),
        ("sugar_cane", (148, 192, 101), False),
        ("cactus", (85, 127, 43), False),
        ("lily_pad", (32, 128, 48), False),
        ("poppy", (215, 40, 40), False),
        ("dandelion", (245, 222, 50), False),
        ("cornflower", (70, 106, 235), False),
        ("hay_block", (184, 148, 38), True),
        ("bone_block", (229, 226, 207), True),
        ("amethyst_block", (133, 97, 191), True),
        ("magma_block", (142, 63, 31), False),

        # Crafted Stone / Masonry / Bricks / Tiles (is_crafted = True)
        ("smooth_stone", (158, 158, 158), True),
        ("smooth_stone_slab", (158, 158, 158), True),
        ("stone_stairs", (125, 125, 125), True),
        ("stone_slab", (125, 125, 125), True),
        ("cobblestone_stairs", (127, 127, 127), True),
        ("cobblestone_slab", (127, 127, 127), True),
        ("cobblestone_wall", (127, 127, 127), True),
        ("mossy_cobblestone_stairs", (110, 118, 94), True),
        ("mossy_cobblestone_slab", (110, 118, 94), True),
        ("mossy_cobblestone_wall", (110, 118, 94), True),
        ("stone_bricks", (122, 122, 122), True),
        ("mossy_stone_bricks", (115, 121, 105), True),
        ("cracked_stone_bricks", (118, 118, 118), True),
        ("chiseled_stone_bricks", (119, 119, 119), True),
        ("stone_brick_stairs", (122, 122, 122), True),
        ("stone_brick_slab", (122, 122, 122), True),
        ("stone_brick_wall", (122, 122, 122), True),
        ("mossy_stone_brick_stairs", (115, 121, 105), True),
        ("mossy_stone_brick_slab", (115, 121, 105), True),
        ("mossy_stone_brick_wall", (115, 121, 105), True),
        ("polished_granite", (154, 106, 89), True),
        ("polished_granite_stairs", (154, 106, 89), True),
        ("polished_granite_slab", (154, 106, 89), True),
        ("granite_stairs", (149, 103, 85), True),
        ("granite_slab", (149, 103, 85), True),
        ("granite_wall", (149, 103, 85), True),
        ("polished_diorite", (192, 193, 194), True),
        ("polished_diorite_stairs", (192, 193, 194), True),
        ("polished_diorite_slab", (192, 193, 194), True),
        ("diorite_stairs", (188, 188, 188), True),
        ("diorite_slab", (188, 188, 188), True),
        ("diorite_wall", (188, 188, 188), True),
        ("polished_andesite", (132, 134, 133), True),
        ("polished_andesite_stairs", (132, 134, 133), True),
        ("polished_andesite_slab", (132, 134, 133), True),
        ("andesite_stairs", (136, 136, 136), True),
        ("andesite_slab", (136, 136, 136), True),
        ("andesite_wall", (136, 136, 136), True),

        # Deepslate architectural family
        ("polished_deepslate", (72, 72, 73), True),
        ("polished_deepslate_stairs", (72, 72, 73), True),
        ("polished_deepslate_slab", (72, 72, 73), True),
        ("polished_deepslate_wall", (72, 72, 73), True),
        ("cobbled_deepslate_stairs", (77, 77, 80), True),
        ("cobbled_deepslate_slab", (77, 77, 80), True),
        ("cobbled_deepslate_wall", (77, 77, 80), True),
        ("deepslate_bricks", (70, 70, 71), True),
        ("cracked_deepslate_bricks", (65, 65, 66), True),
        ("chiseled_deepslate", (54, 54, 54), True),
        ("deepslate_brick_stairs", (70, 70, 71), True),
        ("deepslate_brick_slab", (70, 70, 71), True),
        ("deepslate_brick_wall", (70, 70, 71), True),
        ("deepslate_tiles", (54, 54, 55), True),
        ("cracked_deepslate_tiles", (52, 52, 53), True),
        ("deepslate_tile_stairs", (54, 54, 55), True),
        ("deepslate_tile_slab", (54, 54, 55), True),
        ("deepslate_tile_wall", (54, 54, 55), True),

        # Tuff 1.21 family
        ("polished_tuff", (98, 104, 100), True),
        ("polished_tuff_stairs", (98, 104, 100), True),
        ("polished_tuff_slab", (98, 104, 100), True),
        ("polished_tuff_wall", (98, 104, 100), True),
        ("tuff_bricks", (98, 103, 98), True),
        ("tuff_brick_stairs", (98, 103, 98), True),
        ("tuff_brick_slab", (98, 103, 98), True),
        ("tuff_brick_wall", (98, 103, 98), True),
        ("chiseled_tuff", (89, 94, 89), True),
        ("chiseled_tuff_bricks", (98, 103, 98), True),

        # Mud bricks, Clay bricks, Sandstone, Quartz, Prismarine, Blackstone, Nether, End
        ("packed_mud", (142, 106, 79), True),
        ("mud_bricks", (137, 103, 79), True),
        ("mud_brick_stairs", (137, 103, 79), True),
        ("mud_brick_slab", (137, 103, 79), True),
        ("mud_brick_wall", (137, 103, 79), True),
        ("bricks", (150, 97, 83), True),
        ("brick_stairs", (150, 97, 83), True),
        ("brick_slab", (150, 97, 83), True),
        ("brick_wall", (150, 97, 83), True),
        ("resin_bricks", (204, 90, 26), True),
        ("resin_brick_stairs", (204, 90, 26), True),
        ("resin_brick_slab", (204, 90, 26), True),
        ("smooth_sandstone", (224, 214, 170), True),
        ("cut_sandstone", (217, 206, 159), True),
        ("chiseled_sandstone", (216, 202, 155), True),
        ("sandstone_stairs", (216, 203, 155), True),
        ("sandstone_slab", (216, 203, 155), True),
        ("sandstone_wall", (216, 203, 155), True),
        ("smooth_sandstone_stairs", (224, 214, 170), True),
        ("smooth_sandstone_slab", (224, 214, 170), True),
        ("smooth_red_sandstone", (181, 97, 31), True),
        ("cut_red_sandstone", (189, 101, 31), True),
        ("red_sandstone_stairs", (186, 99, 29), True),
        ("red_sandstone_slab", (186, 99, 29), True),
        ("red_sandstone_wall", (186, 99, 29), True),

        ("quartz_block", (235, 229, 222), True),
        ("smooth_quartz", (236, 230, 223), True),
        ("quartz_bricks", (234, 229, 221), True),
        ("quartz_pillar", (235, 230, 224), True),
        ("chiseled_quartz_block", (231, 226, 218), True),
        ("quartz_stairs", (235, 229, 222), True),
        ("quartz_slab", (235, 229, 222), True),
        ("smooth_quartz_stairs", (236, 230, 223), True),
        ("smooth_quartz_slab", (236, 230, 223), True),

        ("prismarine", (99, 156, 151), True),
        ("prismarine_bricks", (99, 171, 158), True),
        ("dark_prismarine", (51, 91, 75), True),
        ("prismarine_stairs", (99, 156, 151), True),
        ("prismarine_slab", (99, 156, 151), True),
        ("prismarine_wall", (99, 156, 151), True),
        ("prismarine_brick_stairs", (99, 171, 158), True),
        ("prismarine_brick_slab", (99, 171, 158), True),
        ("dark_prismarine_stairs", (51, 91, 75), True),
        ("dark_prismarine_slab", (51, 91, 75), True),

        ("polished_blackstone", (53, 48, 56), True),
        ("polished_blackstone_bricks", (48, 42, 49), True),
        ("cracked_polished_blackstone_bricks", (44, 37, 43), True),
        ("chiseled_polished_blackstone", (53, 48, 56), True),
        ("gilded_blackstone", (55, 42, 38), True),
        ("blackstone_stairs", (42, 35, 40), True),
        ("blackstone_slab", (42, 35, 40), True),
        ("blackstone_wall", (42, 35, 40), True),
        ("polished_blackstone_stairs", (53, 48, 56), True),
        ("polished_blackstone_slab", (53, 48, 56), True),
        ("polished_blackstone_wall", (53, 48, 56), True),
        ("polished_blackstone_brick_stairs", (48, 42, 49), True),
        ("polished_blackstone_brick_slab", (48, 42, 49), True),
        ("polished_blackstone_brick_wall", (48, 42, 49), True),
        ("polished_basalt", (99, 98, 100), True),
        ("smooth_basalt", (72, 72, 78), True),

        ("nether_bricks", (44, 21, 26), True),
        ("red_nether_bricks", (69, 7, 9), True),
        ("nether_brick_stairs", (44, 21, 26), True),
        ("nether_brick_slab", (44, 21, 26), True),
        ("nether_brick_wall", (44, 21, 26), True),
        ("nether_brick_fence", (44, 21, 26), True),
        ("red_nether_brick_stairs", (69, 7, 9), True),
        ("red_nether_brick_slab", (69, 7, 9), True),
        ("red_nether_brick_wall", (69, 7, 9), True),
        ("end_stone_bricks", (218, 224, 162), True),
        ("end_stone_brick_stairs", (218, 224, 162), True),
        ("end_stone_brick_slab", (218, 224, 162), True),
        ("end_stone_brick_wall", (218, 224, 162), True),
        ("purpur_block", (169, 125, 169), True),
        ("purpur_pillar", (171, 129, 171), True),
        ("purpur_stairs", (169, 125, 169), True),
        ("purpur_slab", (169, 125, 169), True),

        # Metals & Copper family
        ("iron_block", (220, 220, 220), True),
        ("gold_block", (246, 208, 61), True),
        ("diamond_block", (98, 237, 228), True),
        ("emerald_block", (42, 203, 87), True),
        ("lapis_block", (30, 67, 140), True),
        ("redstone_block", (175, 24, 5), True),
        ("coal_block", (16, 15, 15), True),
        ("netherite_block", (66, 61, 63), True),
        ("copper_block", (192, 107, 79), True),
        ("exposed_copper", (161, 125, 103), True),
        ("weathered_copper", (108, 153, 110), True),
        ("oxidized_copper", (82, 162, 132), True),
        ("cut_copper", (191, 106, 80), True),
        ("exposed_cut_copper", (154, 121, 101), True),
        ("weathered_cut_copper", (109, 145, 107), True),
        ("oxidized_cut_copper", (79, 153, 126), True),
        ("cut_copper_stairs", (191, 106, 80), True),
        ("exposed_cut_copper_stairs", (154, 121, 101), True),
        ("weathered_cut_copper_stairs", (109, 145, 107), True),
        ("oxidized_cut_copper_stairs", (79, 153, 126), True),
        ("cut_copper_slab", (191, 106, 80), True),
        ("exposed_cut_copper_slab", (154, 121, 101), True),
        ("weathered_cut_copper_slab", (109, 145, 107), True),
        ("oxidized_cut_copper_slab", (79, 153, 126), True),
        ("copper_grate", (192, 107, 79), True),
        ("oxidized_copper_grate", (82, 162, 132), True),
        ("copper_bulb", (168, 92, 65), True),

        # Lighting, Glass, Ironwork, Interiors & Props
        ("glass", (195, 225, 235), True),
        ("tinted_glass", (44, 38, 46), True),
        ("glass_pane", (195, 225, 235), True),
        ("iron_bars", (137, 140, 138), True),
        ("chain", (54, 60, 74), True),
        ("iron_door", (200, 200, 200), True),
        ("iron_trapdoor", (200, 200, 200), True),
        ("lantern", (245, 190, 95), True),
        ("soul_lantern", (105, 225, 235), True),
        ("torch", (255, 210, 90), True),
        ("wall_torch", (255, 210, 90), True),
        ("soul_torch", (100, 220, 235), True),
        ("glowstone", (240, 205, 120), True),
        ("sea_lantern", (172, 199, 190), True),
        ("shroomlight", (240, 146, 70), True),
        ("ochre_froglight", (250, 245, 206), True),
        ("verdant_froglight", (229, 246, 227), True),
        ("pearlescent_froglight", (245, 240, 239), True),
        ("redstone_lamp", (145, 96, 52), True),
        ("end_rod", (235, 230, 220), True),
        ("lightning_rod", (192, 107, 79), True),
        ("campfire", (220, 120, 40), True),
        ("soul_campfire", (75, 190, 210), True),
        ("candle", (235, 220, 180), True),
        ("bookshelf", (145, 112, 70), True),
        ("chiseled_bookshelf", (148, 118, 78), True),
        ("crafting_table", (145, 102, 62), True),
        ("furnace", (110, 110, 110), True),
        ("blast_furnace", (98, 98, 100), True),
        ("smoker", (105, 96, 86), True),
        ("chest", (164, 114, 39), True),
        ("barrel", (134, 100, 62), True),
        ("ender_chest", (40, 58, 60), True),
        ("lectern", (162, 126, 72), True),
        ("anvil", (68, 68, 68), True),
        ("cauldron", (74, 73, 74), True),
        ("composter", (128, 86, 48), True),
        ("beehive", (175, 140, 82), True),
        ("scaffolding", (198, 168, 95), True),
        ("ladder", (142, 110, 65), True),
        ("rail", (132, 124, 114), True),
        ("powered_rail", (176, 134, 65), True),
        ("flower_pot", (125, 68, 52), True),
        ("decorated_pot", (125, 68, 52), True),
        ("bell", (235, 196, 58), True),
        ("beacon", (117, 220, 215), True),
        ("terracotta", (152, 94, 67), True),
        ("bamboo_mosaic", (190, 168, 78), True),
        ("bamboo_mosaic_stairs", (190, 168, 78), True),
        ("bamboo_mosaic_slab", (190, 168, 78), True),
    ]

    # Wood architectural sets
    for w, rgb in _WOOD_TYPES:
        log_suffix = "stem" if w in ("crimson", "warped") else ("block" if w == "bamboo" else "log")
        wood_suffix = "hyphae" if w in ("crimson", "warped") else ("block" if w == "bamboo" else "wood")
        dark_rgb = (max(0, rgb[0] - 28), max(0, rgb[1] - 24), max(0, rgb[2] - 20))
        entries.append((f"{w}_planks", rgb, True))
        entries.append((f"{w}_stairs", rgb, True))
        entries.append((f"{w}_slab", rgb, True))
        entries.append((f"{w}_fence", rgb, True))
        entries.append((f"{w}_fence_gate", rgb, True))
        entries.append((f"{w}_trapdoor", rgb, True))
        entries.append((f"{w}_door", rgb, True))
        if w != "bamboo":
            entries.append((f"{w}_{log_suffix}", dark_rgb, False if w in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak") else True))
            entries.append((f"stripped_{w}_{log_suffix}", rgb, True))
            entries.append((f"{w}_{wood_suffix}", dark_rgb, True))
            entries.append((f"stripped_{w}_{wood_suffix}", rgb, True))
        else:
            entries.append(("bamboo_block", (127, 144, 57), True))
            entries.append(("stripped_bamboo_block", rgb, True))

    # Colored architectural families: concrete, terracotta, wool, stained glass & panes, carpet
    for col, rgb in _COLORS:
        t_rgb = _TERRACOTTA_RGB[col]
        entries.append((f"{col}_concrete", rgb, True))
        entries.append((f"{col}_concrete_powder", rgb, True))
        entries.append((f"{col}_terracotta", t_rgb, True))
        entries.append((f"{col}_wool", rgb, True))
        entries.append((f"{col}_carpet", rgb, True))
        entries.append((f"{col}_stained_glass", rgb, True))
        entries.append((f"{col}_stained_glass_pane", rgb, True))

    # Deduplicate preserving order
    seen = set()
    deduped: List[Tuple[str, Tuple[int, int, int], bool]] = []
    for item in entries:
        if item[0] not in seen:
            seen.add(item[0])
            deduped.append(item)
    return deduped


# Visual-twin canonicalization aliases (reduces long-tail sparsity dramatically)
_AIR_LIKE = {
    "air", "cave_air", "void_air", "structure_void", "barrier", "light",
    "moving_piston", "piston_head", "bubble_column", "tripwire",
    "structure_block", "jigsaw", "command_block", "chain_command_block", "repeating_command_block",
}

_DIRECT_ALIASES: Dict[str, str] = {
    "grass": "short_grass",
    "seagrass": "water",
    "tall_seagrass": "water",
    "kelp": "water",
    "kelp_plant": "water",
    "flowing_water": "water",
    "flowing_lava": "lava",
    "sign": "oak_planks",
    "wall_sign": "oak_planks",
    "trapped_chest": "chest",
    "chipped_anvil": "anvil",
    "damaged_anvil": "anvil",
    "soul_wall_torch": "soul_torch",
    "redstone_wall_torch": "torch",
    "redstone_torch": "torch",
    "spawner": "iron_bars",
    "mob_spawner": "iron_bars",
    "potted_poppy": "flower_pot",
    "potted_dandelion": "flower_pot",
    "potted_oak_sapling": "flower_pot",
    "potted_fern": "flower_pot",
    "azalea": "azalea_leaves",
    "flowering_azalea": "flowering_azalea_leaves",
    "large_fern": "fern",
    "dead_bush": "short_grass",
    "sweet_berry_bush": "oak_leaves",
    "mossy_stone": "mossy_cobblestone",
    "infested_stone": "stone",
    "infested_cobblestone": "cobblestone",
    "infested_stone_bricks": "stone_bricks",
    "infested_mossy_stone_bricks": "mossy_stone_bricks",
    "infested_cracked_stone_bricks": "cracked_stone_bricks",
    "infested_chiseled_stone_bricks": "chiseled_stone_bricks",
    "infested_deepslate": "deepslate",
    "cut_sandstone_slab": "sandstone_slab",
    "cut_red_sandstone_slab": "red_sandstone_slab",
    "smooth_red_sandstone_stairs": "red_sandstone_stairs",
    "smooth_red_sandstone_slab": "red_sandstone_slab",
    "chiseled_red_sandstone": "red_sandstone",
    "chiseled_nether_bricks": "nether_bricks",
    "cracked_nether_bricks": "nether_bricks",
    "chiseled_copper": "copper_block",
    "exposed_chiseled_copper": "exposed_copper",
    "weathered_chiseled_copper": "weathered_copper",
    "oxidized_chiseled_copper": "oxidized_copper",
    "exposed_copper_grate": "copper_grate",
    "weathered_copper_grate": "oxidized_copper_grate",
    "exposed_copper_bulb": "copper_bulb",
    "weathered_copper_bulb": "copper_bulb",
    "oxidized_copper_bulb": "copper_bulb",
    "petrified_oak_slab": "oak_slab",
    "crimson_nylium": "netherrack",
    "warped_nylium": "netherrack",
    "nether_wart_block": "red_wool",
    "warped_wart_block": "cyan_wool",
    "red_mushroom_block": "red_terracotta",
    "brown_mushroom_block": "brown_terracotta",
    "mushroom_stem": "quartz_block",
    "melon": "lime_terracotta",
    "pumpkin": "orange_terracotta",
    "carved_pumpkin": "orange_terracotta",
    "jack_o_lantern": "glowstone",
    "sponge": "yellow_wool",
    "wet_sponge": "yellow_wool",
    "slime_block": "lime_stained_glass",
    "honey_block": "orange_stained_glass",
    "coal_ore": "stone",
    "iron_ore": "stone",
    "copper_ore": "stone",
    "gold_ore": "stone",
    "redstone_ore": "stone",
    "lapis_ore": "stone",
    "diamond_ore": "stone",
    "emerald_ore": "stone",
    "deepslate_coal_ore": "deepslate",
    "deepslate_iron_ore": "deepslate",
    "deepslate_copper_ore": "deepslate",
    "deepslate_gold_ore": "deepslate",
    "deepslate_redstone_ore": "deepslate",
    "deepslate_lapis_ore": "deepslate",
    "deepslate_diamond_ore": "deepslate",
    "deepslate_emerald_ore": "deepslate",
    "nether_quartz_ore": "netherrack",
    "nether_gold_ore": "netherrack",
    "ancient_debris": "netherrack",
}


class BlockVocab:
    """Canonical Minecraft block vocabulary with fast string->id lookup & color table."""

    def __init__(self, entries: Optional[List[Tuple[str, Tuple[int, int, int], bool]]] = None):
        self.entries = entries if entries is not None else _build_default_vocab()
        self.name_to_id: Dict[str, int] = {}
        self.id_to_name: List[str] = []
        self.colors = np.zeros((len(self.entries), 3), dtype=np.uint8)
        self.is_crafted = np.zeros(len(self.entries), dtype=bool)

        for idx, (name, rgb, crafted) in enumerate(self.entries):
            self.name_to_id[name] = idx
            self.id_to_name.append(name)
            self.colors[idx] = rgb
            self.is_crafted[idx] = crafted

        self._cache: Dict[str, int] = {}

    @property
    def size(self) -> int:
        return len(self.id_to_name)

    def normalize_name(self, raw_name: str) -> str:
        name = raw_name.strip().lower()
        if "[" in name:
            name = name.split("[", 1)[0]
        if ":" in name:
            ns, name = name.split(":", 1)
            if ns != "minecraft":
                return "stone"  # map unknown modded blocks to neutral stone unless matched
        if name in _AIR_LIKE:
            return "air"
        if name.startswith("waxed_"):
            name = name[len("waxed_"):]
        if name in _DIRECT_ALIASES:
            return _DIRECT_ALIASES[name]
        if name.startswith("potted_"):
            return "flower_pot"
        if name.endswith("_candle"):
            return "candle"
        if name.endswith("_bed"):
            col = name[:-4]
            return f"{col}_wool" if f"{col}_wool" in self.name_to_id else "red_wool"
        if name.endswith("_banner") or name.endswith("_wall_banner"):
            col = name.replace("_wall_banner", "").replace("_banner", "")
            return f"{col}_wool" if f"{col}_wool" in self.name_to_id else "white_wool"
        if name.endswith("_glazed_terracotta"):
            col = name[:-len("_glazed_terracotta")]
            return f"{col}_terracotta" if f"{col}_terracotta" in self.name_to_id else "terracotta"
        if name.endswith("_shulker_box"):
            col = name[:-len("_shulker_box")]
            return f"{col}_concrete" if f"{col}_concrete" in self.name_to_id else "purple_concrete"
        if name.endswith("_sign") or name.endswith("_wall_sign") or name.endswith("_hanging_sign") or name.endswith("_wall_hanging_sign"):
            return "oak_planks"
        if name.endswith("_button") or name.endswith("_pressure_plate"):
            return "air"  # tiny redstone/detail trigger blocks -> keep geometry clean
        if name.endswith("_sapling") or name.endswith("_tulip") or name.endswith("_orchid"):
            return "short_grass"
        if name.endswith("_coral") or name.endswith("_coral_fan") or name.endswith("_coral_wall_fan"):
            return "air"
        if name.endswith("_coral_block"):
            return "pink_concrete"
        if "rail" in name:
            return "rail"
        return name

    def encode_name(self, raw_name: str) -> int:
        cached = self._cache.get(raw_name)
        if cached is not None:
            return cached
        norm = self.normalize_name(raw_name)
        bid = self.name_to_id.get(norm)
        if bid is None:
            # Graceful fallback by suffix heuristics
            if norm.endswith("_stairs"):
                bid = self.name_to_id["stone_brick_stairs"]
            elif norm.endswith("_slab"):
                bid = self.name_to_id["stone_brick_slab"]
            elif norm.endswith("_wall"):
                bid = self.name_to_id["stone_brick_wall"]
            elif norm.endswith("_fence"):
                bid = self.name_to_id["oak_fence"]
            elif norm.endswith("_planks"):
                bid = self.name_to_id["oak_planks"]
            elif norm.endswith("_leaves"):
                bid = self.name_to_id["oak_leaves"]
            elif norm.endswith("_log") or norm.endswith("_wood"):
                bid = self.name_to_id["oak_log"]
            elif "glass" in norm:
                bid = self.name_to_id["glass"]
            elif "brick" in norm:
                bid = self.name_to_id["stone_bricks"]
            else:
                bid = 1  # stone fallback
        self._cache[raw_name] = bid
        return bid

    def decode_id(self, bid: int) -> str:
        if 0 <= bid < len(self.id_to_name):
            return self.id_to_name[bid]
        return "stone"

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = [
            {"id": i, "name": n, "rgb": list(rgb), "crafted": bool(c)}
            for i, (n, rgb, c) in enumerate(self.entries)
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "BlockVocab":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = [(x["name"], tuple(x["rgb"]), bool(x["crafted"])) for x in payload]
        return cls(entries)


DEFAULT_VOCAB = BlockVocab()


def parse_block_string(block_str: str) -> Tuple[str, Dict[str, str]]:
    """Parse 'minecraft:oak_stairs[facing=north,half=top]' -> ('minecraft:oak_stairs', {...})."""
    if "[" not in block_str:
        return block_str, {}
    name, rest = block_str.split("[", 1)
    rest = rest.rstrip("]")
    props: Dict[str, str] = {}
    if rest:
        for kv in rest.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                props[k.strip()] = v.strip()
    return name, props


if __name__ == "__main__":
    print(f"Default BlockVocab size: {DEFAULT_VOCAB.size}, Crafted blocks: {int(DEFAULT_VOCAB.is_crafted.sum())}")
    print(f"Num GeomStates: {NUM_GEOM_STATES}")
