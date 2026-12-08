"""
Ouranos 4.0 — Open-Creative Self-Developed 3D Architecture Model (`GeoDiT3D-v3` with Qwen2.5-3B 2048d Cross-Attention).

Unlocks genuine open-ended compositional 3D invention (NOT locked to 13 templates!):
  1. Trained on ~80% real diverse standalone buildings (`data/ouranos4_creative_64/`),
     100% auto-captioned by local Qwen2.5-VL-3B-Instruct!
  2. Activates FULL `Qwen2.5-3B` 48-token 2048-dim Spatial Text Cross-Attention (`text_seq_dim=2048`)
     + `use_ctx_norm=True` across all 16 3D DiT blocks so every architectural concept word in a user's
     prompt ("灯塔", "木栈道", "圆门", "玻璃幕墙", "飞檐", "浮空岛") drives dedicated 3D spatial tokens!
  3. Warm-starts all 16 3D geometry blocks from Ouranos 3.5 (`dit_step_0001500.pt`) with 2.0x LR boost
     on `text_seq_proj` & Cross-Attention layers!
  4. Strict Bare-Exam QA every 500 steps on 6 WILD, OUT-OF-DISTRIBUTION CREATIVE CHINESE PROMPTS
     (Lighthouse, Hillside Sod Cottage, Floating Crystal Observatory, Cyberpunk Obsidian Twin Towers,
     Chinese Eaves + Modern Glass Museum Fusion, Steampunk Clocktower Workshop) — compiled through
     `Ouranos-PartNet3D` + Open-Vocabulary `Qwen2.5-VL` Dynamic MC Palette Director!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
from mcvoxel.models.partnet3d import OuranosPartNet3D, PartNetConfig
from mcvoxel.arch_parts import compile_parts_to_mc, design_palette_with_qwen, infer_parts_heuristic
from mcvoxel.exporter import render_4view_preview, export_sponge_schem_v3
from mcvoxel.conditioner import MultimodalConditioner
from mcvoxel.qwen_text import encode_qwen_text_seq, unload_shared_qwen_vl


class Ouranos4CreativeDataset(Dataset):
    """RAM-cached 100% Bilingual (ZH+EN) Ouranos 4.0 dataset: 80.6% REAL human builds + Qwen 48x2048 text_seq!"""

    def __init__(self, data_dir: str):
        with open(os.path.join(data_dir, "dataset_stats.json"), "r", encoding="utf-8") as f:
            self.stats = json.load(f)
        self.lmean = float(self.stats["latent_mean"])
        self.lstd = float(self.stats["latent_std"])
        self.siglip_repo = self.stats.get("siglip_repo", "google/siglip2-base-patch16-224")

        with np.load(os.path.join(data_dir, "ouranos4_geo_creative.npz")) as z:
            self.latents = z["latents"]          # [N*2, 8, 16, 16, 16] fp16
            self.sig_img = z["siglip_img"]       # [N, 768] fp16
            self.dinos = z["dinos"]              # [N, 37, 768] fp16
            self.src_tags = z["src_tags"]        # [N] str

        self.text_seq_en = np.load(os.path.join(data_dir, "qwen_text_seq_en.npy"))
        self.text_mask_en = np.load(os.path.join(data_dir, "qwen_text_mask_en.npy"))
        self.sig_txt_en = np.load(os.path.join(data_dir, "siglip_txt_en.npy"))

        self.text_seq_zh = np.load(os.path.join(data_dir, "qwen_text_seq_zh.npy"))
        self.text_mask_zh = np.load(os.path.join(data_dir, "qwen_text_mask_zh.npy"))
        self.sig_txt_zh = np.load(os.path.join(data_dir, "siglip_txt_zh.npy"))
        assert len(self.latents) == len(self.text_seq_zh) * 2

        # Build balanced sampling indices: ~88% REAL diverse human builds, ~12% synthetic anchors!
        real_rows = [i for i in range(len(self.latents)) if not str(self.src_tags[i // 2]).startswith("synth_")]
        synth_rows = [i for i in range(len(self.latents)) if str(self.src_tags[i // 2]).startswith("synth_")]
        self.real_rows = np.array(real_rows, dtype=np.int64)
        self.synth_rows = np.array(synth_rows, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 88% REAL diverse human buildings (zero 13-template collapse!) / 12% synthetic anchors
        if np.random.random() < 0.88 and len(self.real_rows) > 0:
            row = int(self.real_rows[np.random.randint(0, len(self.real_rows))])
        elif len(self.synth_rows) > 0:
            row = int(self.synth_rows[np.random.randint(0, len(self.synth_rows))])
        else:
            row = idx
        base = row // 2
        z = (self.latents[row].astype(np.float32) - self.lmean) / self.lstd

        # 55% Chinese / 45% English across all dataset buildings -> zero language-to-template bias!
        use_zh = (np.random.random() < 0.55)
        tseq = (self.text_seq_zh[base] if use_zh else self.text_seq_en[base]).astype(np.float32)
        tmsk = self.text_mask_zh[base] if use_zh else self.text_mask_en[base]
        st = (self.sig_txt_zh[base] if use_zh else self.sig_txt_en[base]).astype(np.float32)
        si = self.sig_img[base].astype(np.float32)

        r = np.random.random()
        if r < 0.70:
            sig = st
        elif r < 0.85:
            sig = si
        else:
            sig = 0.65 * st + 0.35 * si
            sig = sig / max(float(np.linalg.norm(sig)), 1e-6)
        return {
            "z": torch.from_numpy(z),
            "siglip": torch.from_numpy(sig),
            "dino": torch.from_numpy(self.dinos[base].astype(np.float32)),
            "text_seq": torch.from_numpy(tseq),
            "text_mask": torch.from_numpy(tmsk),
        }


def _update_ema(ema_m: torch.nn.Module, m: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema_m.parameters(), m.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def _save_creative_bare_exam_qa(
    model: VoxelDiT3D,
    geovae: GeoVAE3D,
    partnet: Optional[OuranosPartNet3D],
    qa_sigs: torch.Tensor,
    qa_tseq: torch.Tensor,
    qa_tmsk: torch.Tensor,
    qa_palettes: list,
    qa_labels: List[str],
    lmean: float,
    lstd: float,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    n = len(qa_labels)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        # 1. Mathematical probe: verify BOTH full text (Qwen+SigLIP) AND pure Qwen 48-token Cross-Attention are alive!
        g_p = torch.Generator(device=device).manual_seed(77)
        z_probe = torch.randn((n, model.cfg.z_channels, 16, 16, 16), device=device, dtype=torch.bfloat16, generator=g_p)
        t_mid = torch.full((n,), 0.5, device=device)
        v_u = model(z_probe, t_mid, force_drop_cond=True)
        # Pure Qwen 48-token text_seq sensitivity
        ts_p = model.project_text_seq(qa_tseq.to(torch.bfloat16))
        if model.cfg.use_ctx_norm:
            ts_p = model.ctx_in_norm(ts_p.float()).to(torch.bfloat16)
        denom = qa_tmsk.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        q_ada = ((ts_p.float() * qa_tmsk[:, :, None].float()).sum(dim=1) / denom).to(torch.bfloat16)
        v_qwen = model(z_probe, t_mid, ctx_tokens=ts_p, ctx_valid_mask=qa_tmsk, siglip_vec=q_ada)
        # Full text (SigLIP + Qwen 48-token)
        s_in = model.ctx_in_norm(qa_sigs.float()).to(torch.bfloat16) if model.cfg.use_ctx_norm else qa_sigs.to(torch.bfloat16)
        s_tok = s_in[:, None, :] + model.siglip_type_emb.to(torch.bfloat16)
        ctx_full = torch.cat([s_tok, ts_p], dim=1)
        msk_full = torch.cat([torch.ones((n, 1), dtype=torch.bool, device=device), qa_tmsk], dim=1)
        v_full = model(z_probe, t_mid, ctx_tokens=ctx_full, ctx_valid_mask=msk_full, siglip_vec=qa_sigs.to(torch.bfloat16))
        dv_qwen = (v_qwen.float() - v_u.float()).pow(2).mean().sqrt().item()
        dv_full = (v_full.float() - v_u.float()).pow(2).mean().sqrt().item()

        # 2. Pure OPEN-CREATIVE TEXT-ONLY zero-shot generation (dino=None!)
        z_norm = model.sample(
            batch_size=n, steps=40, cfg_scale=4.0,
            siglip=qa_sigs, dino=None, text_seq=qa_tseq, text_mask=qa_tmsk,
            device=device, seed=2026,
        )
        occ_b = geovae.decode_occupancy(z_norm.float() * lstd + lmean, threshold=0.5).cpu().numpy()

    cards_w, cards_c = [], []
    white_id = vocab.name_to_id.get("smooth_quartz") or 1
    intact_cnt = 0
    for i, label in enumerate(qa_labels):
        occ = occ_b[i] > 0
        xs, ys, zs = np.nonzero(occ)
        if len(xs) > 0:
            hi = ys >= 3
            b_cut = int(((xs == 0) & hi).sum() + ((xs == 63) & hi).sum() + ((zs == 0) & hi).sum() + ((zs == 63) & hi).sum())
            top_cut = int((ys >= 62).sum())
            if b_cut <= 25 and top_cut <= 15 and len(xs) >= 1500:
                intact_cnt += 1
        else:
            b_cut = 999
        w_grid = np.where(occ, white_id, 0).astype(np.uint16)
        parts = partnet.predict_parts_sliding(occ, device=device) if partnet is not None else infer_parts_heuristic(occ)
        cb, cs, meta = compile_parts_to_mc(occ, parts, vocab=vocab, palette=qa_palettes[i])
        ub, sc = meta["unique_blocks"], meta["stairs_count"]
        cards_w.append(render_4view_preview(w_grid, vocab, tile_size=144, title=f"s{step} {label} (cut={b_cut})"))
        cards_c.append(render_4view_preview(cb, vocab, tile_size=144, title=f"{label} ({ub}b,{sc}st)"))
        if step >= 1500:
            export_sponge_schem_v3(cb, cs, os.path.join(out_dir, f"ouranos4_s{step:06d}_{i}_{label}.schem"), vocab=vocab, postprocess=True)

    w, h = cards_w[0].width, cards_w[0].height
    grid = Image.new("RGB", (w * n, h * 2))
    for i in range(n):
        grid.paste(cards_w[i], (i * w, 0))
        grid.paste(cards_c[i], (i * w, h))
    grid.save(os.path.join(out_dir, f"ouranos4_creative_step_{step:06d}.png"))
    print(
        f"  [Ouranos 4.0 Bare-Exam @ step {step}] ||v_full-v_u||={dv_full:.3f} ||v_qwen48-v_u||={dv_qwen:.3f} | "
        f"Wild Creative Intact: {intact_cnt}/{n}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ouranos 4.0 Open-Creative GeoDiT3D (Qwen2.5-3B 2048d Cross-Attn)")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "ouranos4_creative_64"))
    parser.add_argument("--init-ckpt", default=os.path.join(ROOT, "runs", "ouranos3_geodit_B", "dit_step_0015000.pt"))
    parser.add_argument("--geovae-ckpt", default=os.path.join(ROOT, "runs", "geovae_v3", "geovae_step_0004000.pt"))
    parser.add_argument("--partnet-ckpt", default=os.path.join(ROOT, "runs", "ouranos35_partnet", "partnet_best.pt"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "runs", "ouranos4_creative_geodit"))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--xattn-lr-mult", type=float, default=2.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--qa-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1500)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    qa_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(qa_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    ds = Ouranos4CreativeDataset(args.data_dir)
    print(f"Loaded Ouranos 4.0 Creative Dataset: {len(ds)} rows ({ds.stats.get('real_human_pct')}% REAL human builds!)", flush=True)

    # 6 WILD, OUT-OF-DISTRIBUTION CREATIVE CHINESE PROMPTS (true bare-exam — NOT the 13 templates!)
    bare_exam = [
        ("Lighthouse", "海边悬崖红白条纹高耸灯塔配石砌基座、灯室穹顶与木栈道小码头"),
        ("HillsideCottage", "半地下绿色草丘圆门童话木屋配石砌烟囱与鲜花小花园"),
        ("SkyObservatory", "悬浮天空岛白色大理石水晶天文观测塔配圆顶、拱桥与瀑布"),
        ("CyberTower", "赛博朋克未来主义黑曜石紫光霓虹双子摩天高塔配高空玻璃连廊"),
        ("EastModMuseum", "中式朱红飞檐屋顶混搭现代极简大面积悬挑玻璃幕墙艺术博物馆"),
        ("SteamWorkshop", "维多利亚蒸汽朋克红砖齿轮钟楼工坊配青铜屋顶、高耸烟囱与飞艇平台"),
    ]
    qa_labels = [x[0] for x in bare_exam]
    qa_prompts = [x[1] for x in bare_exam]

    # Pre-encode Qwen2.5-3B 48x2048 text tokens + open-vocab dynamic MC palettes, then unload Qwen cleanly!
    qa_tseq, qa_tmsk = encode_qwen_text_seq(qa_prompts, max_len=48, device=str(device))
    qa_palettes = [design_palette_with_qwen(pr, vocab=vocab, device=str(device)) for pr in qa_prompts]
    for lb, pal in zip(qa_labels, qa_palettes):
        print(f"  [Qwen Palette] {lb:14s} -> wall={pal.wall_primary} roof={pal.roof_main} (+{pal.roof_stairs}) win={pal.window}", flush=True)
    unload_shared_qwen_vl()

    ce = MultimodalConditioner(device=device, siglip_repo=ds.siglip_repo)
    qa_sigs = ce.encode_siglip_text(qa_prompts).to(device)
    del ce
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load GeoVAE3D & empty-air latent vector
    gvck = torch.load(args.geovae_ckpt, map_location="cpu", weights_only=False)
    geovae = GeoVAE3D(GeoVAEConfig.from_dict(gvck["cfg"])).to(device).eval()
    geovae.load_state_dict(gvck.get("ema_model", gvck["model"]))
    del gvck
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        z_air_raw, _ = geovae.encode(torch.zeros((1, 64, 64, 64), device=device, dtype=torch.float32))
    z_air_vec = ((z_air_raw.float() - ds.lmean) / ds.lstd).mean(dim=(0, 2, 3, 4)).to(device)

    partnet = None
    if args.partnet_ckpt and os.path.exists(args.partnet_ckpt):
        pck = torch.load(args.partnet_ckpt, map_location="cpu", weights_only=False)
        partnet = OuranosPartNet3D(PartNetConfig.from_dict(pck["cfg"])).to(device).eval()
        partnet.load_state_dict(pck.get("ema_model", pck["model"]))
        del pck

    # Build Ouranos 4.0 Creative GeoDiT3D with `text_seq_dim=2048` + `use_ctx_norm=True`!
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        dcfg = DiTConfig.from_dict(rck["cfg"])
        model = VoxelDiT3D(dcfg).to(device)
        model.load_state_dict(rck["model"])
        ema_model = copy.deepcopy(model).eval()
        if "ema_model" in rck:
            ema_model.load_state_dict(rck["ema_model"])
        start_step = int(rck.get("step", 0))
        del rck
        print(f"Resumed Ouranos 4.0 Creative GeoDiT3D from step {start_step} -> {args.resume}", flush=True)
    else:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        dcfg = DiTConfig.from_dict(ck["cfg"])
        dcfg.text_seq_dim = 2048     # ACTIVATE Qwen2.5-3B 48-token multi-token spatial Cross-Attention!
        dcfg.use_ctx_norm = True     # Normalize SigLIP + Qwen 48-tokens + DINOv2 to identical unit RMS!
        dcfg.inpaint_prob = 0.08
        model = VoxelDiT3D(dcfg).to(device)
        raw_sd = ck.get("ema_model", ck["model"])
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in raw_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(compat_sd, strict=False)
        del ck, raw_sd, compat_sd
        # Healthy non-zero init on newly added Qwen projection so multi-token Cross-Attention wakes up from Step 1!
        with torch.no_grad():
            torch.nn.init.normal_(model.text_seq_proj.weight, std=0.02)
            torch.nn.init.zeros_(model.text_seq_proj.bias)
        ema_model = copy.deepcopy(model).eval()
        print(
            f"Initialized Ouranos 4.0 Creative GeoDiT3D ({sum(p.numel() for p in model.parameters())/1e6:.1f}M, "
            f"text_seq_dim=2048) | warm-started from {args.init_ckpt} | new params: {len(missing)}",
            flush=True,
        )

    # Higher LR group (2.5x) for newly activated Qwen2.5-3B projection + ALL 16 Cross-Attention blocks!
    fast_params, base_params = [], []
    for nm, p in model.named_parameters():
        if any(k in nm for k in ("text_seq", "cross", "ctx_in_norm", "dino_to_ada", "siglip_to_ada", "type_emb")):
            fast_params.append(p)
        else:
            base_params.append(p)
    print(f"  Optimizer groups: base={sum(p.numel() for p in base_params)/1e6:.1f}M (1.0x LR) | cross/text={sum(p.numel() for p in fast_params)/1e6:.1f}M ({args.xattn_lr_mult:.1f}x LR)", flush=True)
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": args.lr},
        {"params": fast_params, "lr": args.lr * args.xattn_lr_mult},
    ], weight_decay=1e-2, betas=(0.9, 0.99))

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    it = iter(dl)

    t0 = time.time()
    loss_acc = 0.0
    step_cnt = 0
    total_steps = args.steps

    for step in range(start_step + 1, total_steps + 1):
        rel = step - start_step
        rem_total = max(1, total_steps - start_step)
        warm = min(args.warmup_steps, max(100, rem_total // 12)) if start_step > 0 else args.warmup_steps
        if rel <= warm:
            lr = args.lr * (rel / float(max(1, warm)))
        else:
            prog = (rel - warm) / max(1.0, float(rem_total - warm))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr
        opt.param_groups[1]["lr"] = lr * args.xattn_lr_mult

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)
            z = batch["z"].to(device, non_blocking=True)
            sig = batch["siglip"].to(device, non_blocking=True)
            din = batch["dino"].to(device, non_blocking=True)
            tseq = batch["text_seq"].to(device, non_blocking=True)
            tmsk = batch["text_mask"].to(device, non_blocking=True)
            # Drop DINO 70% of batches (text-first open creativity!) and drop SigLIP 35% of text-only batches
            # so Qwen 48-token 2048d Cross-Attention is FORCED to carry rich compositional semantics!
            use_din = din if (np.random.random() < 0.30) else None
            use_sig = sig if (use_din is not None or np.random.random() < 0.65) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                raw_loss, _m = model.compute_flow_loss(
                    z, cond=None, siglip=use_sig, dino=use_din, text_seq=tseq, text_mask=tmsk, z_air_vec=z_air_vec,
                )
                loss = raw_loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _update_ema(ema_model, model, decay=0.995 if step > 250 else 0.985)

        loss_acc += step_loss
        step_cnt += 1

        if step % args.log_every == 0 or step == start_step + 1:
            dt = time.time() - t0
            sps = (rel * args.batch_size * args.grad_accum) / max(dt, 1e-3)
            print(f"[Ouranos 4.0 step {step:5d}/{total_steps}] loss={loss_acc/step_cnt:.4f} lr={lr:.2e} ({sps:.1f} samples/s, {dt:.0f}s)", flush=True)
            loss_acc = 0.0
            step_cnt = 0

        if step % args.qa_every == 0 or step == total_steps:
            _save_creative_bare_exam_qa(
                ema_model, geovae, partnet, qa_sigs, qa_tseq, qa_tmsk, qa_palettes, qa_labels,
                ds.lmean, ds.lstd, vocab, qa_dir, step, device,
            )

        if step % args.save_every == 0 or step == total_steps:
            ckpt = {
                "step": step,
                "cfg": dcfg.to_dict(),
                "latent_mean": ds.lmean,
                "latent_std": ds.lstd,
                "siglip_repo": ds.siglip_repo,
                "qwen_text_max_len": 48,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
            }
            torch.save(ckpt, os.path.join(args.output_dir, f"dit_step_{step:07d}.pt"))
            torch.save(ckpt, os.path.join(args.output_dir, "dit_latest.pt"))

    print(f"ALL DONE! Ouranos 4.0 Creative GeoDiT3D saved -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
