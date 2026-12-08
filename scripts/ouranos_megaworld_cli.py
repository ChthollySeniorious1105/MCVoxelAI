"""
Ouranos 1024x1024x1024 One-Click Mega-World CLI (`scripts/ouranos_megaworld_cli.py`).

Directly driven by AI Agents (or any script) to compile a 1024x1024x1024 Height-Unlocker
Minecraft Java 1.21.11 World Save (.mca + Height-1088/2048 Datapack + .zip + Satellite Map +
4-View Overview + 128³ Artismix LOD WebGL Preview) in ONE command!

Note: Originally depended on external `wonders_core` (original source lost). When `wonders_core`
is not supplied via `MCVOXEL_WONDERS_CORE_DIR` / `PYTHONPATH`, automatically falls back to the
attached reconstructed shim `mcvoxel/wonders_core_compat.py` (后补兼容文件，未经实际验证; see README.md).

Example:
  python scripts/ouranos_megaworld_cli.py --blueprint my_world.json --name SkyCitadel_1024
  python scripts/ouranos_megaworld_cli.py --demo-skycitadel   # Built-in 1024x1024x1024 demo world!
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.megaworld_dsl import generate_megaworld_1024


def build_demo_skycitadel_1024_blueprint() -> dict:
    """Epic 1024x1024x1024 'Celestial Sky-Citadel & Mountain Realm' showcase blueprint (reaches Y=740+!)."""
    return {
        "title": "云端苍穹天城 · 1024³ 破限奇观世界",
        "size": [1024, 1024, 1024],
        "spawn": [0, 88, 220],
        "ops": [
            # 1. Seamless 1024x1024 alpine mountain ring + tranquil turquoise valley basin + 360° flat boundary!
            {
                "op": "macro_terrain",
                "profile": "floating_realm",
                "base_y": 64,
                "water_y": 64,
                "peak_height": 240,
                "snow_y": 190,
                "center_plaza_r": 78,
                "center_plaza_y": 72,
            },
            # 2. COLOSSAL CENTRAL FLOATING SKY CONTINENT hovering at Y=360 + 2 Satellite Sky Islands at Y=280 & Y=440!
            {"op": "mega_sky_island", "cx": 0, "cz": 0, "top_y": 360, "rx": 125, "rz": 115, "depth": 145, "crystals": True},
            {"op": "mega_sky_island", "cx": -190, "cz": 95, "top_y": 290, "rx": 68, "rz": 64, "depth": 85, "crystals": True, "crystal": "amethyst_block"},
            {"op": "mega_sky_island", "cx": 185, "cz": -85, "top_y": 430, "rx": 62, "rz": 58, "depth": 80, "crystals": True, "crystal": "sea_lantern"},
            # 3. 380-BLOCK-TALL CELESTIAL WORLD SPIRE soaring from Y=360 up to Y=740 (impossible in vanilla 320!!)!
            {
                "op": "mega_spire",
                "cx": 0, "cz": -15, "y": 360, "h": 380,
                "r_bottom": 32, "r_top": 3.5,
                "wall": "smooth_quartz", "pillar": "quartz_pillar",
                "trim": "gold_block", "roof": "prismarine_bricks",
                "window": "cyan_stained_glass", "glow": "sea_lantern",
                "ribs": 8, "ring_every": 48, "twist": 0.35,
            },
            # 4. GRAND SKY-ARCH BRIDGES linking the 3 floating sky continents across 200+ block chasms!
            {"op": "mega_bridge", "x1": -145, "y1": 292, "z1": 72, "x2": -65, "y2": 360, "z2": 28, "width": 11, "arch_span": 36, "arch_rise": 12, "grounded_piers": False, "wall": "smooth_quartz", "deck": "quartz_bricks", "trim": "gold_block", "glow": "sea_lantern"},
            {"op": "mega_bridge", "x1": 65, "y1": 362, "z1": -28, "x2": 148, "y2": 430, "z2": -68, "width": 11, "arch_span": 36, "arch_rise": 12, "grounded_piers": False, "wall": "smooth_quartz", "deck": "quartz_bricks", "trim": "gold_block", "glow": "sea_lantern"},
            # 5. COLOSSAL 300-BLOCK-TALL WATERFALLS pouring off the floating continents into the valley sea below!
            {"op": "mega_waterfall", "x": -18, "y_top": 358, "y_bot": 64, "z": 105, "width": 9, "facing": "south"},
            {"op": "mega_waterfall", "x": 165, "y_top": 428, "y_bot": 64, "z": -32, "width": 7, "facing": "south"},
            {"op": "mega_waterfall", "x": -175, "y_top": 288, "y_bot": 64, "z": 148, "width": 7, "facing": "south"},
            # 6. HIGH-CRAFT ARCH-DSL HERO LANDMARKS stamped directly on the sky continents & valley overlook!
            {
                "op": "stamp_arch_dsl",
                "wx": -190, "wy": 290, "wz": 95,
                "ground_skirt": True, "skirt_block": "smooth_quartz",
                "blueprint": {
                    "title": "西岛水晶天文台",
                    "size": [80, 80, 80],
                    "palette": {"wall": "smooth_quartz", "pillar": "quartz_pillar", "roof": "prismarine_bricks", "trim": "gold_block", "window": "cyan_stained_glass", "glow": "sea_lantern"},
                    "ops": [
                        {"op": "plinth", "cx": 40, "y": 0, "cz": 40, "w": 30, "d": 30, "h": 4, "balustrade": True, "fence": "diorite_wall"},
                        {"op": "cyl_tower", "cx": 40, "y": 4, "cz": 40, "r_bottom": 11, "r_top": 10, "h": 26, "ribs": 8, "balcony_y": 28},
                        {"op": "roof_dome", "cx": 40, "y": 30, "cz": 40, "r": 10.5, "h": 12, "shape": "observatory_slit", "roof": "prismarine_bricks", "rib": "gold_block", "telescope": "gold_block"},
                    ],
                },
            },
            {
                "op": "stamp_arch_dsl",
                "wx": 185, "wy": 430, "wz": -85,
                "ground_skirt": True, "skirt_block": "deepslate_bricks",
                "blueprint": {
                    "title": "东岛云巅飞檐圣阁",
                    "size": [80, 80, 80],
                    "palette": {"wall": "red_terracotta", "pillar": "red_concrete", "roof": "deepslate_tiles", "trim": "gold_block", "window": "light_blue_stained_glass", "accent": "gold_block"},
                    "ops": [
                        {"op": "plinth", "cx": 40, "y": 0, "cz": 40, "w": 34, "d": 28, "h": 4, "block": "smooth_quartz"},
                        {"op": "hall_box", "cx": 40, "y": 4, "cz": 40, "w": 24, "h": 14, "d": 18, "floors": 2, "style": "chinese", "door_side": "south"},
                        {"op": "roof_pagoda", "cx": 40, "y": 18, "cz": 40, "w": 26, "d": 20, "overhang": 4, "h": 12, "upcurve": 3.4, "roof": "deepslate_tiles", "ridge": "gold_block"},
                    ],
                },
            },
            {
                "op": "stamp_arch_dsl",
                "wx": 0, "wy": 72, "wz": 0,
                "ground_skirt": True, "skirt_block": "stone_bricks",
                "blueprint": {
                    "title": "山谷圣泉神殿",
                    "size": [80, 80, 80],
                    "palette": {"wall": "calcite", "pillar": "quartz_pillar", "roof": "oxidized_copper", "trim": "smooth_quartz", "window": "cyan_stained_glass", "glow": "sea_lantern"},
                    "ops": [
                        {"op": "plinth", "cx": 40, "y": 0, "cz": 40, "w": 42, "d": 42, "h": 4, "block": "stone_bricks", "balustrade": True},
                        {"op": "colonnade", "cx": 40, "y": 4, "cz": 40, "w": 34, "d": 34, "h": 10, "spacing": 4},
                        {"op": "cyl_tower", "cx": 40, "y": 4, "cz": 40, "r_bottom": 11, "r_top": 10.5, "h": 18, "ribs": 8},
                        {"op": "roof_dome", "cx": 40, "y": 22, "cz": 40, "r": 11.2, "h": 13, "shape": "onion", "roof": "oxidized_copper", "rib": "gold_block", "finial": "sea_lantern", "finial_h": 7},
                    ],
                },
            },
            # 7. GRAND VALLEY BRIDGES & LIVING HILLSIDE TOWN DISTRICTS + 500 ORGANIC TREES!
            {"op": "mega_bridge", "x1": 0, "y1": 74, "z1": 45, "x2": 0, "y2": 74, "z2": 210, "width": 9, "arch_span": 30, "arch_rise": 8, "grounded_piers": True, "wall": "stone_bricks", "deck": "smooth_stone", "glow": "lantern"},
            {"op": "district_cluster", "cx": 0, "cz": 0, "r_min": 85, "r_max": 280, "count": 42, "style": "timber_frame", "roof_kind": "roof_gable", "wall": "calcite", "roof": "deepslate_tiles", "pillar": "spruce_log", "min_y": 66, "max_y": 145},
            {"op": "forest_scatter", "cx": 0, "cz": 0, "r_min": 55, "r_max": 420, "count": 320, "kind": "spruce", "min_y": 66, "max_y": 170},
            {"op": "forest_scatter", "cx": 0, "cz": 0, "r_min": 45, "r_max": 260, "count": 140, "kind": "cherry", "min_y": 66, "max_y": 125},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ouranos 1024³ One-Click Height-Unlocker World Builder")
    parser.add_argument("--blueprint", type=str, default=None, help="Path to MegaWorld JSON blueprint")
    parser.add_argument("--demo-skycitadel", action="store_true", help="Build built-in 1024x1024x1024 Sky-Citadel world")
    parser.add_argument("--name", type=str, default="Ouranos_SkyCitadel_1024", help="World save folder name")
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT, "runs", "ouranos_megaworlds"))
    parser.add_argument("--no-zip", action="store_true", help="Skip zipping world folder")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    if args.demo_skycitadel:
        bp = build_demo_skycitadel_1024_blueprint()
    elif args.blueprint:
        with open(args.blueprint, "r", encoding="utf-8") as f:
            bp = json.load(f)
    else:
        raise SystemExit("Specify --blueprint <json> or --demo-skycitadel")

    meta = generate_megaworld_1024(
        bp, out_dir=args.out_dir, world_name=args.name,
        vocab=vocab, export_mca=True, export_zip=(not args.no_zip), seed=args.seed,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
