"""
Option B Visual QA Benchmark: MultiViewControlNetPainter vs Old MatDiT-12k!
Tests BOTH:
  1. 4 Zero-Shot Showcase White-Models (Tang Pagoda, Santorini Villa, Gothic Cathedral, Mesh Pyramid)
     -> Side-by-side [Old MatDiT-12k | NEW Option-B MV-ControlNet] + SDXL 2x2 debug images!
  2. 4 Curated Dataset Anchor White-Models (#0 Red-Brick Academy, #1 Dark Gothic Cathedral,
     #2 Art Deco Golden Hall, #3 Cherry Blossom Castle)
     -> Side-by-side [GT | NEW Option-B MV-ControlNet]!
Prints exact quantitative palette coherence stats (uniq blocks, top-5 coverage %, top 6 blocks).
"""

from __future__ import annotations

import os
import sys
import time
from typing import List, Tuple
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.parsers import parse_schem_bytes
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview
from mcvoxel.mv_painter import MultiViewControlNetPainter
from mcvoxel.postprocess import polish_living_world
from scripts.train_matdit import _load_anchor_gt_voxels


def _palette_stats(bg: np.ndarray, vocab: BlockVocab) -> Tuple[int, float, str]:
    occ = bg > 0
    total = max(int(occ.sum()), 1)
    vals, cnts = np.unique(bg[occ], return_counts=True)
    order = np.argsort(-cnts)
    vals, cnts = vals[order], cnts[order]
    top5 = float(cnts[:5].sum()) / total * 100.0
    top_str = ", ".join(f"{vocab.decode_id(int(v))}({100.0 * int(c) / total:.1f}%)" for v, c in zip(vals[:6], cnts[:6]))
    return int(len(vals)), top5, top_str


def main() -> None:
    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB
    out_dir = os.path.join(ROOT, "runs", "mv_painter_qa")
    os.makedirs(out_dir, exist_ok=True)

    painter = MultiViewControlNetPainter(device="cuda")

    # ── PART 1: 4 Zero-Shot Builds (Before MatDiT-12k vs After Option-B MV-ControlNet) ──
    showcase_dir = os.path.join(ROOT, "runs", "ouranos3_e2e_showcase")
    zeroshot_cases = [
        (
            "01_tang_pagoda",
            "唐风红墙三层古塔，朱红立柱与宫墙，深青灰瓦飞檐屋顶，白色汉白玉台基与青石庭院",
        ),
        (
            "03_santorini_villa",
            "地中海圣托里尼悬崖海景别墅，纯白石灰石外墙，鲜艳钴蓝色圆顶屋顶与浅蓝门窗，米色石板露台",
        ),
        (
            "04_gothic_cathedral",
            "中世纪哥特式大教堂，深炭灰黑石板尖顶屋顶，冷灰石砖扶壁与高耸尖拱外墙，浅灰石雕窗棂",
        ),
        (
            "08_mesh_obj_pyramid",
            "玛雅黄金太阳神庙金字塔，暖金色平滑砂岩阶梯主体，红砂岩装饰线条，顶部镀金神殿与青铜装饰",
        ),
    ]

    print("=" * 80, flush=True)
    print("PART 1: ZERO-SHOT BEFORE (MatDiT-12k) vs AFTER (Option-B MV-ControlNet)", flush=True)
    print("=" * 80, flush=True)

    zs_rows: List[Image.Image] = []
    for stem, prompt in zeroshot_cases:
        schem_p = os.path.join(showcase_dir, f"{stem}.schem")
        if not os.path.exists(schem_p):
            print(f"[SKIP] Missing {schem_p}")
            continue
        with open(schem_p, "rb") as f:
            b_old, s_old = parse_schem_bytes(f.read(), vocab)
        occ = b_old > 0

        t0 = time.time()
        dbg_dir = os.path.join(out_dir, f"dbg_{stem}")
        b_new, s_new, meta = painter.paint_white_model(
            occ, prompt=prompt, vocab=vocab,
            steps=28, cfg_scale=7.5, controlnet_scale=0.88, max_palette=16,
            seed=42, use_qwen_enrich=True, save_debug_dir=dbg_dir,
        )
        b_new, s_new, _ = polish_living_world(b_new, s_new, vocab=vocab, enable_lighting=True, enable_ground_repair=True)
        dt = time.time() - t0

        u_old, t5_old, top_old = _palette_stats(b_old, vocab)
        u_new, t5_new, top_new = _palette_stats(b_new, vocab)
        print(f"\n[{stem}] painted in {dt:.1f}s | brief: {meta['arch_brief']}", flush=True)
        print(f"  OLD MatDiT-12k : uniq={u_old:3d}  top5={t5_old:5.1f}%  top: {top_old}", flush=True)
        print(f"  NEW Option-B MV: uniq={u_new:3d}  top5={t5_new:5.1f}%  top: {top_new}", flush=True)

        export_sponge_schem_v3(b_new, s_new, os.path.join(out_dir, f"{stem}_mv.schem"), vocab=vocab, postprocess=True)
        im_old = render_4view_preview(b_old, vocab, tile_size=192, title=f"OLD MatDiT ({u_old} blks) {stem}")
        im_new = render_4view_preview(b_new, vocab, tile_size=192, title=f"NEW Option-B ({u_new} blks) {stem}")
        pair = Image.new("RGB", (im_old.width + im_new.width, im_old.height))
        pair.paste(im_old, (0, 0))
        pair.paste(im_new, (im_old.width, 0))
        pair.save(os.path.join(out_dir, f"compare_{stem}.png"))
        zs_rows.append(pair)

    if zs_rows:
        grid = Image.new("RGB", (zs_rows[0].width, zs_rows[0].height * len(zs_rows)))
        for idx, rim in enumerate(zs_rows):
            grid.paste(rim, (0, idx * zs_rows[0].height))
        grid.save(os.path.join(out_dir, "COMPARE_ZEROSHOT_BEFORE_AFTER.png"))

    # ── PART 2: 4 Curated Anchors (GT vs Option-B MV-ControlNet) ──
    print("\n" + "=" * 80, flush=True)
    print("PART 2: 4 CURATED ANCHORS (GT vs Option-B MV-ControlNet)", flush=True)
    print("=" * 80, flush=True)

    anc_rows_p = os.path.join(ROOT, "data", "geo_latents_v3", "geo_anchor_rows.npy")
    anc_pos = np.load(anc_rows_p).astype(np.int64).tolist()[:4]
    keep_idx_p = os.path.join(ROOT, "data", "v2_patch", "v2_keep_indices.npy")
    gt_blocks, _ = _load_anchor_gt_voxels(
        os.path.join(ROOT, "data", "curated_stage2_shards"),
        keep_idx_p,
        anc_pos,
        vocab,
    )
    anchor_prompts = [
        "European red brick historic academy building, deep crimson terracotta brick walls, cream sandstone trim and quoins, dark slate gable roof, lush green grass courtyard",
        "Dark medieval Gothic cathedral, charcoal deepslate and blackstone spires and pitched roofs, cool gray stone brick walls and buttresses, white limestone arches",
        "Opulent Art Deco golden palace hall, warm white marble and smooth quartz facade, bright gold trim columns and balconies, deep royal blue roof accents, cream stone plaza",
        "Japanese fantasy cherry blossom castle, white plaster castle walls, dark blue-gray tiled multi-tier roofs, natural stone rampart base, vibrant pink sakura cherry blossom trees",
    ]

    anc_imgs_gt = []
    anc_imgs_mv = []
    for i in range(len(gt_blocks)):
        occ = gt_blocks[i] > 0
        t0 = time.time()
        dbg_dir = os.path.join(out_dir, f"dbg_anchor_{i}")
        b_new, s_new, meta = painter.paint_white_model(
            occ, prompt=anchor_prompts[i], vocab=vocab,
            steps=28, cfg_scale=7.5, controlnet_scale=0.88, max_palette=16,
            seed=42 + i, use_qwen_enrich=False, save_debug_dir=dbg_dir,
        )
        dt = time.time() - t0
        u_gt, t5_gt, top_gt = _palette_stats(gt_blocks[i], vocab)
        u_mv, t5_mv, top_mv = _palette_stats(b_new, vocab)
        print(f"\n[Anchor #{i}] painted in {dt:.1f}s", flush=True)
        print(f"  GT           : uniq={u_gt:3d}  top5={t5_gt:5.1f}%  top: {top_gt}", flush=True)
        print(f"  Option-B MV  : uniq={u_mv:3d}  top5={t5_mv:5.1f}%  top: {top_mv}", flush=True)
        export_sponge_schem_v3(b_new, s_new, os.path.join(out_dir, f"anchor_{i}_mv.schem"), vocab=vocab, postprocess=True)
        anc_imgs_gt.append(render_4view_preview(gt_blocks[i], vocab, tile_size=160, title=f"GT #{i} ({u_gt} blks)"))
        anc_imgs_mv.append(render_4view_preview(b_new, vocab, tile_size=160, title=f"Option-B #{i} ({u_mv} blks)"))

    w0, h0 = anc_imgs_gt[0].width, anc_imgs_gt[0].height
    anc_grid = Image.new("RGB", (w0 * 4, h0 * 2))
    for i in range(4):
        anc_grid.paste(anc_imgs_gt[i], (i * w0, 0))
        anc_grid.paste(anc_imgs_mv[i], (i * w0, h0))
    anc_grid.save(os.path.join(out_dir, "COMPARE_ANCHORS_GT_VS_MV.png"))
    print(f"\nALL QA OUTPUTS SAVED -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
