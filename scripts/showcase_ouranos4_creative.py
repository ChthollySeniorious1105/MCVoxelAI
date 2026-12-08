"""
Ouranos 4.0 Wild Open-Creative Bare-Exam Showcase (100% Native Self-Developed Engine).
Generates 8 unseen, cross-style & imaginative Chinese architectural builds via:
  1. Ouranos 4.0 GeoDiT3D (Qwen2.5-3B 48x2048 Spatial Cross-Attention + SigLIP2)
  2. Ouranos-PartNet3D (Native 8-Class 3D Architectural Part Segmenter)
  3. Open-Vocabulary Qwen2.5-VL Dynamic MC Palette Director + Master-Builder Stair/Slab Compiler
Saves Sponge v3 .schem files + crisp 4x2 contact sheet for strict visual QA.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
from mcvoxel.models.partnet3d import OuranosPartNet3D, PartNetConfig
from mcvoxel.arch_parts import compile_parts_to_mc, design_palette_with_qwen
from mcvoxel.exporter import render_4view_preview, export_sponge_schem_v3
from mcvoxel.postprocess import polish_living_world
from mcvoxel.conditioner import MultimodalConditioner
from mcvoxel.qwen_text import encode_qwen_text_seq, unload_shared_qwen_vl


SCENES = [
    ("01_Lighthouse", "海边悬崖红白条纹高耸灯塔配石砌基座、青铜灯室穹顶与木栈道码头", 2026),
    ("02_HillsideCottage", "半地下绿色草丘圆门童话原木小屋配石砌烟囱与鲜花小花园", 2027),
    ("03_SkyObservatory", "悬浮天空岛白色大理石水晶天文观测塔配圆顶、拱桥与瀑布", 2028),
    ("04_CyberTower", "赛博朋克未来主义黑曜石紫光霓虹双子摩天高塔配高空紫晶玻璃连廊", 2029),
    ("05_EastModMuseum", "中式朱红飞檐屋顶混搭现代极简大面积悬挑玻璃幕墙艺术博物馆", 2030),
    ("06_SteamWorkshop", "维多利亚蒸汽朋克红砖齿轮钟楼工坊配氧化青铜屋顶、高耸烟囱与飞艇平台", 2031),
    ("07_AtlantisTemple", "深海亚特兰蒂斯海晶石碧蓝穹顶水下水晶圣殿配大理石廊柱与海晶灯", 2032),
    ("08_CandyPalace", "童话奶油粉色与薄荷绿糖果甜品城堡配旋转塔尖、彩色玻璃窗与樱花庭院", 2033),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ouranos 4.0 Wild Open-Creative 8-Scene Showcase")
    parser.add_argument("--dit", default=os.path.join(ROOT, "runs", "ouranos4_creative_geodit", "dit_latest.pt"))
    parser.add_argument("--geovae", default=os.path.join(ROOT, "runs", "geovae_v3", "geovae_step_0004000.pt"))
    parser.add_argument("--partnet", default=os.path.join(ROOT, "runs", "ouranos35_partnet", "partnet_best.pt"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "ouranos4_showcase"))
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--cfg", type=float, default=4.5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    prompts = [p for _, p, _ in SCENES]
    print(f"[1/4] Encoding Qwen2.5-3B 48x2048 text tokens + designing open-vocab MC palettes for {len(SCENES)} wild scenes...", flush=True)
    tseq_all, tmsk_all = encode_qwen_text_seq(prompts, max_len=48, device=str(device))
    palettes = [design_palette_with_qwen(p, vocab=vocab, device=str(device)) for p in prompts]
    for (name, _, _), pal in zip(SCENES, palettes):
        print(f"  [Palette] {name:18s} -> wall={pal.wall_primary}/{pal.wall_secondary} roof={pal.roof_main} (+{pal.roof_stairs}) win={pal.window}", flush=True)
    unload_shared_qwen_vl()

    dck = torch.load(args.dit, map_location="cpu", weights_only=False)
    siglip_repo = dck.get("siglip_repo", "google/siglip2-base-patch16-224")
    ce = MultimodalConditioner(device=device, siglip_repo=siglip_repo)
    sig_all = ce.encode_siglip_text(prompts).to(device)
    del ce
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[2/4] Loading Ouranos 4.0 GeoDiT3D (step {dck.get('step')}) + GeoVAE3D + Ouranos-PartNet3D...", flush=True)
    dit = VoxelDiT3D(DiTConfig.from_dict(dck["cfg"])).to(device).eval()
    dit.load_state_dict(dck.get("ema_model", dck["model"]))
    lmean, lstd = float(dck.get("latent_mean", -0.05)), float(dck.get("latent_std", 1.3114))
    step_num = int(dck.get("step", 0))
    del dck

    gvck = torch.load(args.geovae, map_location="cpu", weights_only=False)
    geovae = GeoVAE3D(GeoVAEConfig.from_dict(gvck["cfg"])).to(device).eval()
    geovae.load_state_dict(gvck.get("ema_model", gvck["model"]))
    del gvck

    pck = torch.load(args.partnet, map_location="cpu", weights_only=False)
    partnet = OuranosPartNet3D(PartNetConfig.from_dict(pck["cfg"])).to(device).eval()
    partnet.load_state_dict(pck.get("ema_model", pck["model"]))
    del pck

    print(f"[3/4] Generating 8 wild open-creative 3D buildings (steps={args.steps}, cfg={args.cfg})...", flush=True)
    cards = []
    intact_cnt = 0
    for idx, (name, prompt, seed) in enumerate(SCENES):
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_norm = dit.sample(
                batch_size=1, steps=args.steps, cfg_scale=args.cfg,
                siglip=sig_all[idx:idx+1], dino=None,
                text_seq=tseq_all[idx:idx+1], text_mask=tmsk_all[idx:idx+1],
                device=device, seed=seed,
            )
            occ = geovae.decode_occupancy(z_norm.float() * lstd + lmean, threshold=0.5)[0].cpu().numpy() > 0

        xs, ys, zs = np.nonzero(occ)
        if len(xs) > 0:
            hi = ys >= 3
            b_cut = int(((xs == 0) & hi).sum() + ((xs == 63) & hi).sum() + ((zs == 0) & hi).sum() + ((zs == 63) & hi).sum())
            top_cut = int((ys >= 62).sum())
            if b_cut <= 25 and top_cut <= 15 and len(xs) >= 1500:
                intact_cnt += 1
        else:
            b_cut = 999

        parts = partnet.predict_parts_sliding(occ, device=device)
        cb, cs, meta = compile_parts_to_mc(occ, parts, prompt=prompt, vocab=vocab, palette=palettes[idx])
        cb, cs, _ = polish_living_world(cb, cs, vocab=vocab, enable_skirt_blend=False)
        dt = time.time() - t0

        schem_p = os.path.join(args.out_dir, f"ouranos4_{name}.schem")
        export_sponge_schem_v3(cb, cs, schem_p, vocab=vocab, postprocess=True)
        card = render_4view_preview(
            cb, vocab, tile_size=220,
            title=f"Ouranos 4.0 | {name} | cut={b_cut} | {meta['unique_blocks']}b, {meta['stairs_count']}st ({dt:.1f}s)",
        )
        card.save(os.path.join(args.out_dir, f"ouranos4_{name}.png"))
        cards.append(card)
        print(
            f"  [{idx+1}/{len(SCENES)}] {name:18s} | solid={int((cb>0).sum()):6d} | cut={b_cut:3d} | "
            f"{meta['unique_blocks']:2d} blocks, {meta['stairs_count']:4d} stairs | {dt:.1f}s",
            flush=True,
        )

    print(f"[4/4] Stitching 4x2 Showcase Sheet (intact={intact_cnt}/{len(SCENES)})...", flush=True)
    w, h = cards[0].width, cards[0].height
    grid = Image.new("RGB", (w * 4, h * 2))
    for i, c in enumerate(cards):
        grid.paste(c, ((i % 4) * w, (i // 4) * h))
    out_sheet = os.path.join(args.out_dir, "OURANOS4_CREATIVE_SHOWCASE.png")
    grid.save(out_sheet)
    print(f"DONE! Saved -> {out_sheet} (Ouranos 4.0 step={step_num}, intact={intact_cnt}/{len(SCENES)})", flush=True)


if __name__ == "__main__":
    main()
