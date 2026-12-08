"""
Benchmark & Visual QA for Ouranos-ArchDSL v1.0 across the EXACT 6 Wild Creative Chinese Prompts
+ 2 Bonus Imaginative Themes (8 total, 96x96x96 high resolution).
Compiles every blueprint via mcvoxel/arch_dsl.py, exports valid Sponge v3 .schem files,
runs deterministic structural audits, and stitches a crisp 4x2 visual inspection showcase!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.arch_dsl import compile_arch_dsl
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


BLUEPRINTS = [
    # 1. 海边悬崖红白条纹高耸灯塔配石砌基座、青铜灯室穹顶与木栈道小码头
    {
        "slug": "01_Lighthouse",
        "title": "海边悬崖红白条纹灯塔与木栈道码头",
        "size": [96, 96, 96],
        "palette": {
            "ground": "grass_block", "ground_alt": "moss_block", "path": "cobblestone",
            "cliff": "stone", "cliff_alt": "andesite",
            "foundation": "stone_bricks", "foundation_alt": "mossy_stone_bricks",
            "wall": "white_concrete", "wall_alt": "smooth_quartz", "wall_sec": "red_concrete",
            "pillar": "stone_bricks", "trim": "polished_andesite",
            "roof": "oxidized_copper", "roof_ridge": "weathered_copper",
            "window": "light_blue_stained_glass", "accent": "copper_block",
            "glow": "sea_lantern", "lantern": "lantern", "fence": "spruce_fence",
            "foliage": "spruce_leaves", "log": "spruce_log", "water": "water",
        },
        "ops": [
            {"op": "water_basin", "cx": 48, "cz": 58, "w": 84, "d": 70, "y": 0, "depth": 4, "shape": "rect", "has_rim": False},
            {"op": "terrain_hill", "cx": 46, "cz": 38, "rx": 24, "rz": 20, "base_y": 0, "height": 14, "flat_top_ratio": 0.48, "flowers": True},
            {"op": "plinth", "cx": 42, "y": 14, "cz": 36, "w": 18, "d": 18, "h": 4, "stair_apron": True, "balustrade": False},
            {"op": "cyl_tower", "cx": 42, "y": 18, "cz": 36, "r_bottom": 6.8, "r_top": 4.6, "h": 44, "stripe_band_h": 5, "stripe_block": "red_concrete", "wall": "white_concrete", "ribs": 0, "balcony_y": 55, "lantern_room": True, "lantern_h": 6, "fence": "iron_bars"},
            {"op": "roof_dome", "cx": 42, "y": 62, "cz": 36, "r": 5.0, "h": 6.5, "shape": "pointed", "roof": "oxidized_copper", "rib": "copper_block", "finial": "gold_block", "finial_h": 5},
            # Keeper's coastal stone-and-timber cottage beside the tower
            {"op": "hall_box", "cx": 58, "y": 14, "cz": 40, "w": 14, "h": 8, "d": 12, "floors": 1, "style": "timber_frame", "wall": "calcite", "pillar": "spruce_log", "door_side": "south", "arch_door": "semicircle"},
            {"op": "roof_gable", "cx": 58, "y": 22, "cz": 40, "w": 14, "d": 12, "axis": "x", "overhang": 2, "pitch": 1.0, "roof": "deepslate_tiles"},
            {"op": "chimney", "cx": 62, "y": 24, "cz": 37, "h": 8, "r": 1, "block": "bricks", "smoke": True},
            # Winding hillside stair down to timber boardwalk pier over the sea!
            {"op": "staircase", "x1": 52, "y1": 5, "z1": 62, "x2": 52, "y2": 14, "z2": 48, "width": 4},
            {"op": "arch_bridge", "x1": 52, "y1": 5, "z1": 62, "x2": 52, "y2": 5, "z2": 85, "width": 5, "style": "pier", "deck": "spruce_planks", "pillar": "spruce_log", "rail": "spruce_fence", "glow": "lantern"},
            {"op": "arch_bridge", "x1": 38, "y1": 5, "z1": 80, "x2": 66, "y2": 5, "z2": 80, "width": 4, "style": "pier", "deck": "spruce_planks", "pillar": "spruce_log", "rail": "spruce_fence", "glow": "lantern"},
            {"op": "tree", "x": 30, "z": 34, "h": 10, "kind": "spruce"},
            {"op": "tree", "x": 64, "z": 30, "h": 9, "kind": "spruce"},
        ],
    },
    # 2. 半地下绿色草丘圆门童话木屋配石砌烟囱与鲜花小花园
    {
        "slug": "02_HillsideCottage",
        "title": "绿色草丘圆门童话木屋",
        "size": [96, 96, 96],
        "palette": {
            "ground": "grass_block", "ground_alt": "moss_block", "path": "cobblestone",
            "cliff": "stone", "cliff_alt": "mossy_cobblestone",
            "foundation": "mossy_stone_bricks", "foundation_alt": "cobblestone",
            "wall": "oak_planks", "wall_alt": "stripped_oak_log", "wall_sec": "birch_planks",
            "pillar": "spruce_log", "trim": "spruce_planks",
            "roof": "moss_block", "roof_ridge": "grass_block",
            "window": "yellow_stained_glass", "accent": "stripped_spruce_log",
            "glow": "shroomlight", "lantern": "lantern", "fence": "oak_fence",
            "foliage": "oak_leaves", "log": "oak_log", "water": "water",
        },
        "ops": [
            {"op": "terrain_hill", "cx": 48, "cz": 44, "rx": 36, "rz": 34, "base_y": 0, "height": 5, "flat_top_ratio": 0.65, "flowers": True},
            {"op": "terrain_hill", "cx": 48, "cz": 38, "rx": 24, "rz": 18, "base_y": 4, "height": 15, "flat_top_ratio": 0.35, "flowers": True},
            # Main hillside cottage tucked directly into the grassy mound with circular wooden door!
            {"op": "hall_box", "cx": 48, "y": 5, "cz": 52, "w": 22, "h": 10, "d": 14, "floors": 1, "style": "timber_frame", "door_side": "south", "arch_door": "round", "door_block": "green_terracotta", "door_frame": "stripped_oak_log", "window": "yellow_stained_glass"},
            # Side wing cottage
            {"op": "hall_box", "cx": 33, "y": 5, "cz": 54, "w": 12, "h": 8, "d": 11, "floors": 1, "style": "timber_frame", "door_side": "none", "window": "yellow_stained_glass"},
            # Lush grass & wildflower sod roofs seamlessly merging into the green mound!
            {"op": "roof_mound", "cx": 48, "y": 14, "cz": 50, "rx": 14.5, "rz": 11.5, "h": 9},
            {"op": "roof_mound", "cx": 33, "y": 12, "cz": 54, "rx": 8.5, "rz": 8.0, "h": 6},
            {"op": "chimney", "cx": 54, "y": 19, "cz": 45, "h": 9, "r": 1, "block": "bricks", "smoke": True},
            {"op": "chimney", "cx": 33, "y": 16, "cz": 51, "h": 7, "r": 1, "block": "cobblestone", "smoke": True},
            # Cozy low stone garden wall, winding flower footpath & pond!
            {"op": "courtyard_wall", "cx": 48, "y": 5, "cz": 64, "w": 36, "d": 22, "h": 3, "wall": "cobblestone", "cap": "mossy_cobblestone", "pillar": "mossy_stone_bricks", "gate_side": "south"},
            {"op": "water_basin", "cx": 62, "cz": 66, "w": 11, "d": 9, "y": 3, "depth": 3, "shape": "organic", "rim": "mossy_cobblestone", "bed": "sand"},
            {"op": "garden_path", "x1": 48, "z1": 80, "x2": 48, "z2": 56, "width": 3, "lamps": True},
            {"op": "tree", "x": 46, "z": 31, "h": 12, "kind": "oak"},
            {"op": "tree", "x": 26, "z": 66, "h": 9, "kind": "cherry"},
            {"op": "tree", "x": 70, "z": 58, "h": 10, "kind": "oak"},
        ],
    },
    # 3. 悬浮天空岛白色大理石水晶天文观测塔配圆顶、拱桥与瀑布
    {
        "slug": "03_SkyObservatory",
        "title": "悬浮天空岛白色大理石水晶天文观测塔",
        "size": [96, 96, 96],
        "palette": {
            "ground": "grass_block", "ground_alt": "moss_block", "path": "smooth_quartz",
            "cliff": "stone", "cliff_alt": "calcite",
            "foundation": "quartz_bricks", "foundation_alt": "smooth_quartz",
            "wall": "smooth_quartz", "wall_alt": "calcite", "wall_sec": "white_concrete",
            "pillar": "quartz_pillar", "trim": "smooth_quartz",
            "roof": "prismarine_bricks", "roof_ridge": "gold_block",
            "window": "cyan_stained_glass", "accent": "gold_block",
            "glow": "sea_lantern", "lantern": "sea_lantern", "fence": "quartz_pillar",
            "foliage": "cherry_leaves", "log": "birch_log", "water": "water",
        },
        "ops": [
            # Main floating sky island + satellite floating crystal isle linked by marble arch bridge!
            {"op": "cliff_island", "cx": 42, "cz": 46, "top_y": 30, "rx": 22, "rz": 21, "depth": 24, "crystals": True, "crystal": "amethyst_block"},
            {"op": "cliff_island", "cx": 76, "cz": 52, "top_y": 28, "rx": 11, "rz": 11, "depth": 15, "crystals": True, "crystal": "sea_lantern"},
            # Marble colonnade terrace + classical observatory rotunda & real telescope-slit dome!
            {"op": "plinth", "cx": 42, "y": 30, "cz": 44, "w": 24, "d": 24, "h": 4, "stair_apron": True, "balustrade": True, "fence": "diorite_wall"},
            {"op": "cyl_tower", "cx": 42, "y": 34, "cz": 44, "r_bottom": 9.5, "r_top": 8.8, "h": 24, "sides": 0, "ribs": 8, "balcony_y": 56, "fence": "diorite_wall", "wall": "smooth_quartz", "pillar": "quartz_pillar"},
            {"op": "roof_dome", "cx": 42, "y": 58, "cz": 44, "r": 9.0, "h": 11.0, "shape": "observatory_slit", "roof": "prismarine_bricks", "rib": "gold_block", "telescope": "gold_block"},
            # Graceful marble arch bridge connecting main sky island to satellite pavilion isle!
            {"op": "arch_bridge", "x1": 56, "y1": 31, "z1": 48, "x2": 72, "y2": 29, "z2": 52, "width": 5, "style": "stone_arch", "arch_rise": 4.0, "wall": "smooth_quartz", "deck": "quartz_bricks", "rail": "diorite_wall", "glow": "sea_lantern"},
            {"op": "colonnade", "cx": 76, "y": 29, "cz": 52, "w": 10, "d": 10, "h": 7, "spacing": 4},
            {"op": "roof_dome", "cx": 76, "y": 36, "cz": 52, "r": 5.5, "h": 6.0, "shape": "hemisphere", "roof": "prismarine_bricks", "rib": "gold_block", "finial": "sea_lantern", "finial_h": 4},
            # Cascading sky-island waterfall + glowing floating crystal clusters + cherry trees!
            {"op": "waterfall", "x": 38, "y_top": 30, "y_bot": 2, "z": 64, "width": 4, "facing": "south"},
            {"op": "crystal_spire", "cx": 26, "y": 31, "cz": 38, "h": 12, "r": 2.6, "tilt_x": -0.22, "block": "amethyst_block"},
            {"op": "crystal_spire", "cx": 29, "y": 31, "cz": 56, "h": 9, "r": 2.0, "tilt_z": 0.2, "block": "cyan_stained_glass"},
            {"op": "voxel_ring", "cx": 42, "cy": 46, "cz": 44, "r": 14.5, "thickness": 1.4, "block": "gold_block"},
            {"op": "tree", "x": 54, "z": 34, "h": 9, "kind": "cherry"},
            {"op": "tree", "x": 28, "z": 48, "h": 8, "kind": "cherry"},
        ],
    },
    # 4. 赛博朋克未来主义黑曜石紫光霓虹双子摩天高塔配高空紫晶玻璃连廊
    {
        "slug": "04_CyberTower",
        "title": "赛博朋克黑曜石紫光霓虹双子摩天高塔",
        "size": [96, 104, 96],
        "palette": {
            "ground": "deepslate_bricks", "ground_alt": "polished_deepslate", "path": "polished_blackstone_bricks",
            "cliff": "obsidian", "cliff_alt": "blackstone",
            "foundation": "obsidian", "foundation_alt": "polished_blackstone_bricks",
            "wall": "polished_blackstone_bricks", "wall_alt": "deepslate_bricks", "wall_sec": "black_concrete",
            "pillar": "obsidian", "trim": "polished_deepslate",
            "roof": "obsidian", "roof_ridge": "purple_concrete",
            "window": "purple_stained_glass", "accent": "magenta_stained_glass",
            "glow": "sea_lantern", "lantern": "soul_lantern", "fence": "iron_bars",
            "foliage": "warped_wart_block", "log": "warped_stem", "water": "water",
        },
        "ops": [
            # Multi-level neon tech plaza + glowing dark reflecting pools
            {"op": "plinth", "cx": 48, "y": 0, "cz": 48, "w": 76, "d": 56, "h": 3, "block": "polished_blackstone_bricks", "top": "deepslate_tiles", "stair_apron": True},
            {"op": "water_basin", "cx": 48, "cz": 64, "w": 46, "d": 12, "y": 1, "depth": 2, "shape": "rect", "rim": "obsidian", "bed": "polished_blackstone_bricks", "glow_bed": True, "glow": "sea_lantern"},
            # TALL TOWER A (Left, 72 blocks high with stepped crown & glowing neon rings!)
            {"op": "hall_box", "cx": 30, "y": 3, "cz": 46, "w": 18, "h": 42, "d": 18, "floors": 7, "style": "cyberpunk", "door_side": "south", "arch_door": "square", "accent": "purple_concrete", "window": "purple_stained_glass"},
            {"op": "hall_box", "cx": 30, "y": 45, "cz": 46, "w": 14, "h": 24, "d": 14, "floors": 4, "style": "cyberpunk", "door_side": "none", "accent": "cyan_stained_glass", "window": "magenta_stained_glass"},
            {"op": "roof_spire", "cx": 30, "y": 69, "cz": 46, "r": 5.5, "h": 22, "shape": "pyramid", "roof": "obsidian", "trim": "sea_lantern", "finial_h": 7},
            # TALL TOWER B (Right, asymmetric 58 blocks high + cantilevered sky-deck!)
            {"op": "hall_box", "cx": 66, "y": 3, "cz": 46, "w": 18, "h": 34, "d": 18, "floors": 6, "style": "cyberpunk", "door_side": "south", "arch_door": "square", "accent": "cyan_stained_glass", "window": "purple_stained_glass"},
            {"op": "hall_box", "cx": 66, "y": 37, "cz": 46, "w": 14, "h": 20, "d": 14, "floors": 3, "style": "cyberpunk", "door_side": "none", "accent": "purple_concrete", "window": "cyan_stained_glass"},
            {"op": "roof_spire", "cx": 66, "y": 57, "cz": 46, "r": 5.0, "h": 18, "shape": "pyramid", "roof": "obsidian", "trim": "magenta_stained_glass", "finial_h": 6},
            # DOUBLE HIGH-ALTITUDE GLASS & NEON SKYBRIDGES connecting the twin towers!
            {"op": "arch_bridge", "x1": 38, "y1": 28, "z1": 46, "x2": 58, "y2": 28, "z2": 46, "width": 6, "style": "skybridge", "wall": "obsidian", "deck": "polished_deepslate", "window": "purple_stained_glass", "glow": "sea_lantern"},
            {"op": "arch_bridge", "x1": 37, "y1": 48, "z1": 46, "x2": 59, "y2": 44, "z2": 46, "width": 5, "style": "skybridge", "wall": "obsidian", "deck": "purple_concrete", "window": "cyan_stained_glass", "glow": "sea_lantern"},
            # Floating futuristic neon halo rings around Tower A & Tower B!
            {"op": "voxel_ring", "cx": 30, "cy": 56, "cz": 46, "r": 11.5, "thickness": 1.6, "block": "magenta_stained_glass"},
            {"op": "voxel_ring", "cx": 66, "cy": 48, "cz": 46, "r": 11.0, "thickness": 1.5, "block": "cyan_stained_glass"},
            # Glowing amethyst energy pylons flanking entrance plaza
            {"op": "crystal_spire", "cx": 16, "y": 3, "cz": 64, "h": 11, "r": 2.2, "block": "amethyst_block"},
            {"op": "crystal_spire", "cx": 80, "y": 3, "cz": 64, "h": 11, "r": 2.2, "block": "amethyst_block"},
        ],
    },
    # 5. 中式朱红飞檐屋顶混搭现代极简大面积悬挑玻璃幕墙艺术博物馆
    {
        "slug": "05_EastModMuseum",
        "title": "中式朱红飞檐混搭现代悬挑玻璃艺术博物馆",
        "size": [96, 96, 96],
        "palette": {
            "ground": "grass_block", "ground_alt": "moss_block", "path": "smooth_quartz",
            "cliff": "stone", "cliff_alt": "andesite",
            "foundation": "smooth_stone", "foundation_alt": "stone_bricks",
            "wall": "smooth_quartz", "wall_alt": "white_concrete", "wall_sec": "red_terracotta",
            "pillar": "red_concrete", "trim": "polished_deepslate",
            "roof": "deepslate_tiles", "roof_ridge": "gold_block",
            "window": "light_blue_stained_glass", "accent": "gold_block",
            "glow": "sea_lantern", "lantern": "lantern", "fence": "dark_oak_fence",
            "foliage": "cherry_leaves", "log": "cherry_log", "water": "water",
        },
        "ops": [
            # Grand stepped white marble museum terrace + serene reflecting pool
            {"op": "plinth", "cx": 48, "y": 0, "cz": 48, "w": 74, "d": 62, "h": 3, "block": "smooth_quartz", "top": "smooth_quartz", "stair_apron": True},
            {"op": "water_basin", "cx": 48, "cz": 68, "w": 52, "d": 14, "y": 1, "depth": 2, "shape": "rect", "rim": "smooth_quartz", "bed": "polished_deepslate", "glow_bed": True},
            # Ground-floor minimalist cantilevered glass gallery pavilion!
            {"op": "hall_box", "cx": 44, "y": 3, "cz": 44, "w": 42, "h": 11, "d": 24, "floors": 2, "style": "modern_glass", "wall": "smooth_quartz", "trim": "polished_deepslate", "pillar": "red_concrete", "cantilever_overhang": 2, "door_side": "south", "arch_door": "square"},
            # Dramatic cantilevered second-story glass wing jutting sideways (+X)!
            {"op": "hall_box", "cx": 58, "y": 14, "cz": 44, "w": 36, "h": 9, "d": 20, "floors": 1, "style": "modern_glass", "wall": "white_concrete", "trim": "red_terracotta", "pillar": "red_concrete", "cantilever_overhang": 3, "door_side": "none"},
            # Classical Chinese Vermilion & Gold-Trimmed Sweeping Flying-Eaves Crown crowning the modern glass hall!
            {"op": "hall_box", "cx": 46, "y": 23, "cz": 44, "w": 26, "h": 9, "d": 18, "floors": 1, "style": "chinese", "wall": "red_terracotta", "wall_alt": "red_concrete", "pillar": "red_concrete", "trim": "gold_block", "window": "light_blue_stained_glass", "door_side": "none"},
            {"op": "roof_pagoda", "cx": 46, "y": 32, "cz": 44, "w": 28, "d": 20, "overhang": 4, "h": 11, "upcurve": 3.2, "roof": "deepslate_tiles", "beam": "red_concrete", "ridge": "gold_block"},
            # Secondary lower Chinese flying-eaves wing roof on the cantilevered East gallery!
            {"op": "roof_pagoda", "cx": 64, "y": 23, "cz": 44, "w": 18, "d": 18, "overhang": 3, "h": 7, "upcurve": 2.4, "roof": "deepslate_tiles", "beam": "red_concrete", "ridge": "gold_block"},
            # Minimalist marble footbridge crossing the reflecting pool to museum entry
            {"op": "arch_bridge", "x1": 44, "y1": 3, "z1": 76, "x2": 44, "y2": 3, "z2": 58, "width": 6, "style": "pier", "deck": "smooth_quartz", "pillar": "red_concrete", "rail": "iron_bars", "glow": "lantern"},
            # Sculpted cherry blossom trees framing East-West balance
            {"op": "tree", "x": 18, "z": 62, "h": 11, "kind": "cherry"},
            {"op": "tree", "x": 78, "z": 60, "h": 10, "kind": "cherry"},
            {"op": "tree", "x": 20, "z": 30, "h": 12, "kind": "oak"},
        ],
    },
    # 6. 维多利亚蒸汽朋克红砖齿轮钟楼工坊配氧化青铜屋顶、高耸烟囱与飞艇平台
    {
        "slug": "06_SteamWorkshop",
        "title": "维多利亚蒸汽朋克红砖齿轮钟楼工坊",
        "size": [96, 96, 96],
        "palette": {
            "ground": "cobblestone", "ground_alt": "andesite", "path": "stone_bricks",
            "cliff": "deepslate", "cliff_alt": "andesite",
            "foundation": "deepslate_bricks", "foundation_alt": "polished_deepslate",
            "wall": "bricks", "wall_alt": "terracotta", "wall_sec": "cut_copper",
            "pillar": "polished_deepslate", "trim": "copper_block",
            "roof": "oxidized_copper", "roof_ridge": "deepslate_tiles",
            "window": "orange_stained_glass", "accent": "copper_block",
            "glow": "ochre_froglight", "lantern": "lantern", "fence": "iron_bars",
            "foliage": "spruce_leaves", "log": "dark_oak_log", "water": "water",
        },
        "ops": [
            {"op": "plinth", "cx": 48, "y": 0, "cz": 48, "w": 68, "d": 56, "h": 4, "block": "deepslate_bricks", "top": "stone_bricks", "stair_apron": True, "balustrade": True, "fence": "iron_bars"},
            # Main Red-Brick Victorian Foundry Hall
            {"op": "hall_box", "cx": 42, "y": 4, "cz": 48, "w": 28, "h": 16, "d": 22, "floors": 2, "style": "victorian", "door_side": "south", "arch_door": "semicircle"},
            {"op": "roof_hip", "cx": 42, "y": 20, "cz": 48, "w": 28, "d": 22, "overhang": 2, "max_h": 8, "roof": "oxidized_copper", "ridge": "copper_block"},
            # Tall Steampunk Clocktower rising asymmetrically on the right wing!
            {"op": "hall_box", "cx": 60, "y": 4, "cz": 44, "w": 14, "h": 38, "d": 14, "floors": 4, "style": "victorian", "door_side": "none", "trim": "copper_block"},
            {"op": "roof_spire", "cx": 60, "y": 42, "cz": 44, "r": 7.8, "h": 20, "shape": "pyramid", "roof": "oxidized_copper", "trim": "gold_block", "finial_h": 6},
            # Signature Steampunk Copper Cogwheels mounted on clocktower & foundry facades!
            {"op": "gear_wheel", "cx": 60, "cy": 33, "cz": 52, "r": 5, "axis": "z", "teeth": 8, "block": "copper_block", "hub": "ochre_froglight"},
            {"op": "gear_wheel", "cx": 68, "cy": 33, "cz": 44, "r": 5, "axis": "x", "teeth": 8, "block": "copper_block", "hub": "ochre_froglight"},
            {"op": "gear_wheel", "cx": 34, "cy": 14, "cz": 60, "r": 4, "axis": "z", "teeth": 8, "block": "gold_block", "hub": "copper_block"},
            # Twin tall smoking brick foundry chimneys!
            {"op": "chimney", "cx": 30, "y": 24, "cz": 40, "h": 22, "r": 2, "block": "bricks", "trim": "deepslate_bricks", "smoke": True},
            {"op": "chimney", "cx": 36, "y": 24, "cz": 38, "h": 17, "r": 2, "block": "bricks", "trim": "deepslate_bricks", "smoke": True},
            # Cantilevered elevated Airship Landing Platform projecting from the clocktower!
            {"op": "arch_bridge", "x1": 66, "y1": 24, "z1": 44, "x2": 84, "y2": 24, "z2": 44, "width": 7, "style": "pier", "deck": "dark_oak_planks", "pillar": "polished_deepslate", "rail": "iron_bars", "glow": "ochre_froglight"},
            {"op": "plinth", "cx": 82, "y": 22, "cz": 44, "w": 12, "d": 16, "h": 3, "block": "copper_block", "top": "dark_oak_planks", "stair_apron": False, "balustrade": True, "fence": "iron_bars"},
            {"op": "garden_path", "x1": 42, "z1": 80, "x2": 42, "z2": 62, "width": 4, "lamps": True},
        ],
    },
    # 7. 深海亚特兰蒂斯海晶石碧蓝穹顶水下水晶圣殿配大理石廊柱与海晶灯
    {
        "slug": "07_AtlantisTemple",
        "title": "亚特兰蒂斯海晶石碧蓝穹顶圣殿",
        "size": [96, 96, 96],
        "palette": {
            "ground": "sand", "ground_alt": "prismarine", "path": "smooth_quartz",
            "cliff": "prismarine", "cliff_alt": "dark_prismarine",
            "foundation": "prismarine_bricks", "foundation_alt": "dark_prismarine",
            "wall": "smooth_quartz", "wall_alt": "calcite", "wall_sec": "prismarine_bricks",
            "pillar": "quartz_pillar", "trim": "gold_block",
            "roof": "prismarine_bricks", "roof_ridge": "gold_block",
            "window": "cyan_stained_glass", "accent": "gold_block",
            "glow": "sea_lantern", "lantern": "sea_lantern", "fence": "prismarine_wall",
            "foliage": "warped_wart_block", "log": "prismarine_bricks", "water": "water",
        },
        "ops": [
            {"op": "water_basin", "cx": 48, "cz": 48, "w": 84, "d": 84, "y": 0, "depth": 4, "shape": "circle", "has_rim": True, "rim": "prismarine_bricks", "bed": "sand", "glow_bed": True},
            {"op": "plinth", "cx": 48, "y": 2, "cz": 48, "w": 46, "d": 46, "h": 5, "block": "prismarine_bricks", "top": "smooth_quartz", "stair_apron": True, "balustrade": True, "fence": "prismarine_wall"},
            # Grand circular classical colonnade surrounding the inner sanctuary
            {"op": "colonnade", "cx": 48, "y": 7, "cz": 48, "w": 36, "d": 36, "h": 11, "spacing": 4, "pillar": "quartz_pillar", "trim": "smooth_quartz"},
            {"op": "cyl_tower", "cx": 48, "y": 7, "cz": 48, "r_bottom": 12.0, "r_top": 11.5, "h": 22, "ribs": 8, "wall": "smooth_quartz", "pillar": "quartz_pillar", "trim": "gold_block", "window": "cyan_stained_glass"},
            {"op": "roof_dome", "cx": 48, "y": 29, "cz": 48, "r": 12.2, "h": 14.0, "shape": "onion", "roof": "prismarine_bricks", "rib": "gold_block", "finial": "sea_lantern", "finial_h": 7},
            # 4 corner beacon pavilions with glowing aquamarine crystal spires!
            {"op": "cyl_tower", "cx": 28, "y": 7, "cz": 28, "r_bottom": 4.2, "r_top": 3.8, "h": 17, "ribs": 4, "wall": "smooth_quartz", "lantern_room": True, "lantern_h": 5},
            {"op": "roof_dome", "cx": 28, "y": 24, "cz": 28, "r": 4.4, "h": 5.5, "shape": "pointed", "roof": "dark_prismarine", "rib": "gold_block"},
            {"op": "cyl_tower", "cx": 68, "y": 7, "cz": 28, "r_bottom": 4.2, "r_top": 3.8, "h": 17, "ribs": 4, "wall": "smooth_quartz", "lantern_room": True, "lantern_h": 5},
            {"op": "roof_dome", "cx": 68, "y": 24, "cz": 28, "r": 4.4, "h": 5.5, "shape": "pointed", "roof": "dark_prismarine", "rib": "gold_block"},
            {"op": "cyl_tower", "cx": 28, "y": 7, "cz": 68, "r_bottom": 4.2, "r_top": 3.8, "h": 17, "ribs": 4, "wall": "smooth_quartz", "lantern_room": True, "lantern_h": 5},
            {"op": "roof_dome", "cx": 28, "y": 24, "cz": 68, "r": 4.4, "h": 5.5, "shape": "pointed", "roof": "dark_prismarine", "rib": "gold_block"},
            {"op": "cyl_tower", "cx": 68, "y": 7, "cz": 68, "r_bottom": 4.2, "r_top": 3.8, "h": 17, "ribs": 4, "wall": "smooth_quartz", "lantern_room": True, "lantern_h": 5},
            {"op": "roof_dome", "cx": 68, "y": 24, "cz": 68, "r": 4.4, "h": 5.5, "shape": "pointed", "roof": "dark_prismarine", "rib": "gold_block"},
            # Ceremonial entry bridge over the luminous lagoon
            {"op": "arch_bridge", "x1": 48, "y1": 7, "z1": 86, "x2": 48, "y2": 7, "z2": 69, "width": 6, "style": "stone_arch", "arch_rise": 2.5, "wall": "smooth_quartz", "deck": "prismarine_bricks", "rail": "prismarine_wall", "glow": "sea_lantern"},
            {"op": "crystal_spire", "cx": 16, "y": 4, "cz": 48, "h": 14, "r": 2.8, "tilt_x": 0.18, "block": "cyan_stained_glass", "glow": "sea_lantern"},
            {"op": "crystal_spire", "cx": 80, "y": 4, "cz": 48, "h": 14, "r": 2.8, "tilt_x": -0.18, "block": "cyan_stained_glass", "glow": "sea_lantern"},
        ],
    },
    # 8. 童话奶油粉色与薄荷绿糖果甜品城堡配旋转塔尖、彩色玻璃窗与樱花庭院
    {
        "slug": "08_CandyPalace",
        "title": "奶油粉薄荷绿童话旋转尖塔糖果城堡",
        "size": [96, 96, 96],
        "palette": {
            "ground": "grass_block", "ground_alt": "moss_block", "path": "smooth_quartz",
            "cliff": "calcite", "cliff_alt": "white_concrete",
            "foundation": "white_concrete", "foundation_alt": "calcite",
            "wall": "pink_concrete", "wall_alt": "pink_terracotta", "wall_sec": "white_concrete",
            "pillar": "quartz_pillar", "trim": "white_concrete",
            "roof": "oxidized_copper", "roof_ridge": "white_concrete",
            "window": "light_blue_stained_glass", "accent": "gold_block",
            "glow": "ochre_froglight", "lantern": "lantern", "fence": "birch_fence",
            "foliage": "cherry_leaves", "log": "cherry_log", "water": "water",
        },
        "ops": [
            {"op": "terrain_hill", "cx": 48, "cz": 48, "rx": 38, "rz": 36, "base_y": 0, "height": 4, "flat_top_ratio": 0.72, "flowers": True},
            {"op": "plinth", "cx": 48, "y": 4, "cz": 48, "w": 46, "d": 38, "h": 3, "block": "white_concrete", "top": "smooth_quartz", "stair_apron": True, "balustrade": True, "fence": "birch_fence"},
            # Cream-pink palace main keep + stepped romantic upper gallery
            {"op": "hall_box", "cx": 48, "y": 7, "cz": 46, "w": 26, "h": 15, "d": 18, "floors": 2, "style": "classic", "door_side": "south", "arch_door": "pointed"},
            {"op": "roof_hip", "cx": 48, "y": 22, "cz": 46, "w": 26, "d": 18, "overhang": 2, "max_h": 7, "roof": "oxidized_copper", "ridge": "white_concrete"},
            # Tall central spiral-striped mint-and-cream fairytale spire tower!
            {"op": "cyl_tower", "cx": 48, "y": 24, "cz": 44, "r_bottom": 6.5, "r_top": 5.8, "h": 22, "ribs": 8, "balcony_y": 44, "wall": "white_concrete", "pillar": "pink_concrete"},
            {"op": "roof_spire", "cx": 48, "y": 46, "cz": 44, "r": 6.6, "h": 24, "shape": "spiral", "roof": "oxidized_copper", "trim": "pink_concrete", "finial_h": 6},
            # Asymmetric flanking fairytale turrets of different heights!
            {"op": "cyl_tower", "cx": 32, "y": 7, "cz": 52, "r_bottom": 5.0, "r_top": 4.6, "h": 26, "ribs": 4, "balcony_y": 31, "wall": "pink_concrete", "pillar": "quartz_pillar"},
            {"op": "roof_spire", "cx": 32, "y": 33, "cz": 52, "r": 5.4, "h": 18, "shape": "spiral", "roof": "oxidized_copper", "trim": "white_concrete", "finial_h": 5},
            {"op": "cyl_tower", "cx": 64, "y": 7, "cz": 42, "r_bottom": 5.5, "r_top": 5.0, "h": 31, "ribs": 4, "balcony_y": 36, "wall": "pink_concrete", "pillar": "quartz_pillar"},
            {"op": "roof_spire", "cx": 64, "y": 38, "cz": 42, "r": 5.8, "h": 20, "shape": "curved", "roof": "prismarine_bricks", "trim": "gold_block", "finial_h": 5},
            # Cherry blossom courtyard trees & grand white marble garden path
            {"op": "garden_path", "x1": 48, "z1": 82, "x2": 48, "z2": 62, "width": 4, "block": "smooth_quartz", "alt": "pink_concrete", "lamps": True},
            {"op": "tree", "x": 22, "z": 66, "h": 11, "kind": "cherry"},
            {"op": "tree", "x": 74, "z": 64, "h": 12, "kind": "cherry"},
            {"op": "tree", "x": 24, "z": 32, "h": 10, "kind": "cherry"},
        ],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile 8 procedural 96^3 Ouranos-ArchDSL showcase builds.")
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT, "runs", "ouranos_archdsl_showcase"))
    args = parser.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    cards = []
    t_all = time.time()
    for bp in BLUEPRINTS:
        slug = bp["slug"]
        t0 = time.time()
        bg, sg, audit = compile_arch_dsl(bp, vocab=vocab, seed=2026)
        schem_p = os.path.join(out_dir, f"archdsl_{slug}.schem")
        bp_p = os.path.join(out_dir, f"archdsl_{slug}.blueprint.json")
        png_p = os.path.join(out_dir, f"archdsl_{slug}.png")
        export_sponge_schem_v3(bg, sg, schem_p, vocab=vocab, postprocess=True)
        with open(bp_p, "w", encoding="utf-8") as f:
            json.dump(bp, f, ensure_ascii=False, indent=2)
        card = render_4view_preview(
            bg, vocab, tile_size=240, out_path=png_p,
            title=f"ArchDSL | {slug} | {audit['total_solid']:,}b | {audit['unique_blocks']}blk | {audit['stairs_slabs_count']}st",
        )
        cards.append(card)
        dt = time.time() - t0
        print(
            f"  [{slug:18s}] solid={audit['total_solid']:6d} | bbox={audit['bbox']} | "
            f"{audit['unique_blocks']:2d} blk | {audit['stairs_slabs_count']:4d} stairs/slabs | "
            f"clip={audit['clipped_voxels']} | warns={len(audit['warnings'])} | {dt:.2f}s",
            flush=True,
        )
        for w in audit["warnings"]:
            print(f"     WARN: {w}", flush=True)

    w, h = cards[0].width, cards[0].height
    grid = Image.new("RGB", (w * 4, h * 2))
    for i, c in enumerate(cards):
        grid.paste(c, ((i % 4) * w, (i // 4) * h))
    out_sheet = os.path.join(out_dir, "OURANOS_ARCHDSL_SHOWCASE.png")
    grid.save(out_sheet)
    print(f"\nALL 8 DONE in {time.time() - t_all:.1f}s -> {out_sheet}", flush=True)


if __name__ == "__main__":
    main()
