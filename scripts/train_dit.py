"""
Stage 2 Pretraining: 3D Latent Rectified-Flow Diffusion Transformer (VoxelDiT3D).

Trains on pre-encoded 16^3 x 16 latents with:
  - BF16 AMP + FlashAttention SDPA + 3D RoPE + QK-Norm
  - Multi-task 3D Generation + Lateral Outpainting + Terrain-to-Building Inpainting
  - EMA weights + Cosine LR + CFG dropout
  - Periodic decoding through Stage 1 VAE into 4-view PNG previews & Sponge v3 .schem files!
  - Full checkpoint resume + Hugging Face private repo auto-sync for Colab H100 sessions.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import LatentShardDataset
from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


PRESETS = {
    "S": dict(hidden_dim=512, depth=12, num_heads=8),   # ~45M params (blazing fast local 5090 test)
    "B": dict(hidden_dim=768, depth=16, num_heads=12),  # ~135M params (5090 / Colab H100 sweet spot)
    "L": dict(hidden_dim=1024, depth=24, num_heads=16), # ~340M params (Colab H100 80GB full pretrain)
}


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _push_to_hf(local_path: str, repo_id: str, path_in_repo: str) -> None:
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
        print(f"  [HF Hub] Pushed {path_in_repo} -> {repo_id}")
    except Exception as e:
        print(f"  [HF Hub] Warning: push failed ({e})")


@torch.no_grad()
def _sample_and_save(
    dit: VoxelDiT3D,
    vae: Optional[VoxelVAE3D],
    vocab: BlockVocab,
    ref_conds: torch.Tensor,
    ref_siglips: Optional[torch.Tensor],
    ref_dinos: Optional[torch.Tensor],
    latent_mean: float,
    latent_std: float,
    out_dir: str,
    step: int,
    device: torch.device,
    ref_text_seqs: Optional[torch.Tensor] = None,
    ref_text_masks: Optional[torch.Tensor] = None,
    cfg_scale: float = 2.5,
    tag: str = "",
) -> None:
    if vae is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    dit.eval()
    vae.eval()
    n = min(4, ref_conds.shape[0])
    cond = ref_conds[:n].to(device)
    sig = ref_siglips[:n].to(device) if ref_siglips is not None else None
    din = ref_dinos[:n].to(device) if ref_dinos is not None else None
    tseq = ref_text_seqs[:n].to(device) if ref_text_seqs is not None else None
    tmsk = ref_text_masks[:n].to(device) if ref_text_masks is not None else None

    # Quick 0.2s conditioning-strength probe at structure-forming t=0.75
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pgen = torch.Generator(device=device).manual_seed(777)
        L_cur = dit.cfg.latent_size
        z_probe = torch.randn((n, dit.cfg.z_channels, L_cur, L_cur, L_cur), generator=pgen, device=device, dtype=torch.float32)
        t_p = torch.full((n,), 0.75, device=device, dtype=torch.float32)
        v_u = dit(z_probe, t_p, cond=None, ctx_tokens=None, force_drop_cond=True).float()
        parts, pmasks = [], []
        if sig is not None:
            parts.append(sig[:, None, :] + dit.siglip_type_emb.to(sig.dtype))
            pmasks.append(torch.ones((n, 1), dtype=torch.bool, device=device))
        if din is not None:
            parts.append(din + dit.dino_type_emb.to(din.dtype))
            pmasks.append(torch.ones((n, din.shape[1]), dtype=torch.bool, device=device))
        if parts:
            ctx_all = torch.cat(parts, dim=1)
            m_all = torch.cat(pmasks, dim=1)
            v_all = dit(z_probe, t_p, cond=cond, ctx_tokens=ctx_all, ctx_valid_mask=m_all, siglip_vec=sig).float()
            dv_all = (v_all - v_u).pow(2).mean().sqrt().item()
            dv_sig = 0.0
            dv_din = 0.0
            if sig is not None:
                m_s = torch.zeros_like(m_all); m_s[:, 0] = True
                v_s = dit(z_probe, t_p, cond=None, ctx_tokens=ctx_all, ctx_valid_mask=m_s, siglip_vec=sig).float()
                dv_sig = (v_s - v_u).pow(2).mean().sqrt().item()
            if din is not None:
                m_d = torch.zeros_like(m_all); m_d[:, (1 if sig is not None else 0):] = True
                v_d = dit(z_probe, t_p, cond=None, ctx_tokens=ctx_all, ctx_valid_mask=m_d, siglip_vec=None).float()
                dv_din = (v_d - v_u).pow(2).mean().sqrt().item()
            print(
                f"  [Probe @ step {step} t=0.75] ||v_all-v_u||={dv_all:.4f} | "
                f"||v_siglip-v_u||={dv_sig:.4f} | ||v_dino-v_u||={dv_din:.4f} | shift={dit.cfg.time_shift:.1f} cfg={cfg_scale:.1f}"
            )

        z_norm = dit.sample(
            batch_size=n, steps=35, cfg_scale=cfg_scale, cond=cond, siglip=sig, dino=din,
            text_seq=tseq, text_mask=tmsk, device=device, seed=1234,
        )
        z = z_norm * latent_std + latent_mean
        # Decode one-by-one to keep peak VRAM lean even at 96^3!
        pred_b_list, pred_s_list = [], []
        is_geo = isinstance(vae, GeoVAE3D)
        clay_id = 1
        if is_geo:
            for cand in ("minecraft:smooth_quartz", "minecraft:quartz_block", "minecraft:calcite", "minecraft:white_concrete", "minecraft:stone"):
                cid = vocab.name_to_id.get(cand)
                if cid is not None and cid > 0:
                    clay_id = int(cid)
                    break
        for i in range(n):
            if is_geo:
                occ_i = vae.decode_occupancy(z[i:i + 1], threshold=0.5)[0].cpu().numpy().astype(np.uint16)
                pred_b_list.append(occ_i * np.uint16(clay_id))
                pred_s_list.append(np.zeros_like(occ_i, dtype=np.uint8))
            else:
                pb_i, ps_i = vae.decode_voxels(z[i:i + 1], occ_threshold=0.5)
                pred_b_list.append(pb_i[0].cpu().numpy().astype(np.uint16))
                pred_s_list.append(ps_i[0].cpu().numpy().astype(np.uint8))

    suffix = f"_{tag}" if tag else ""
    imgs = []
    for i in range(n):
        b_np = pred_b_list[i]
        s_np = pred_s_list[i]
        im = render_4view_preview(
            b_np, vocab, tile_size=192,
            title=f"{'Ouranos 3.0 Geo' if is_geo else 'Ouranos 2.1'} step {step}{suffix} | #{i}",
        )
        imgs.append(im)
        if i == 0:
            export_sponge_schem_v3(
                b_np, s_np,
                os.path.join(out_dir, f"sample_step_{step:07d}{suffix}.schem"),
                vocab=vocab, postprocess=True,
            )

    grid = Image.new("RGB", (imgs[0].width * len(imgs), imgs[0].height))
    for i, im in enumerate(imgs):
        grid.paste(im, (i * imgs[0].width, 0))
    grid.save(os.path.join(out_dir, f"samples_step_{step:07d}{suffix}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Stage 2 3D Latent Rectified-Flow DiT.")
    parser.add_argument("--latent-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vae-ckpt", type=str, default=None, help="Optional Stage 1 VoxelVAE3D ckpt for periodic .schem sampling")
    parser.add_argument("--geovae-ckpt", type=str, default=None, help="Optional Ouranos 3.0 Stage A1 GeoVAE3D ckpt for white-model geometry DiT!")
    parser.add_argument("--patch-size", type=int, default=2, help="3D DiT patch size (2 -> 512 tokens; 1 -> 4,096 tokens)")
    parser.add_argument("--vocab", type=str, default=None)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="B")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--sample-every", type=int, default=2000)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None, help="Warm-start model & EMA weights from a previous checkpoint (fresh optimizer/LR schedule)")
    parser.add_argument("--keep-step", action="store_true", help="When used with --init-from, continue global step counter from origin_step (e.g. hot-patch from step 2000)")
    parser.add_argument("--time-shift", type=float, default=3.0, help="SD3/FLUX/TRELLIS 3D resolution flow time-shift (3.0 for 64^3/96^3; 1.0 disables)")
    parser.add_argument("--inpaint-prob", type=float, default=0.15, help="Fraction of training batches given inpaint/outpaint context (0.15 forces cross-attn!)")
    parser.add_argument("--active-loss-weight", type=float, default=5.0, help="Spatial loss weight on building+silhouette cells vs 1.0x sky air")
    parser.add_argument("--air-dist-thresh", type=float, default=0.55, help="Latent L2 air-separation threshold (0.55 V1 VAE; 1.0 GeoVAE3D)")
    parser.add_argument("--cfg-drop-prob", type=float, default=0.12, help="Synchronized joint unconditional CFG dropout probability")
    parser.add_argument("--cross-lr-mult", type=float, default=3.0, help="LR multiplier for cross-attention & conditioning layers to wake them up fast")
    parser.add_argument("--sample-cfg", type=float, default=2.5, help="CFG scale used for periodic preview sampling")
    parser.add_argument("--keep-indices", type=str, default=None, help="Optional V2 filter .npy row indices into existing latents_v1")
    parser.add_argument("--siglips-patch", type=str, default=None, help="Optional V2 VLM-upgraded siglips .npz patch")
    parser.add_argument("--anchor-rows", type=str, default=None, help="Optional curated 4-anchor .npy rows for fixed architectural/tree previews")
    parser.add_argument("--text-seq-path", type=str, default=None, help="Optional V3 Qwen2.5-3B multi-token spatial text dir or .npz")
    parser.add_argument("--latent-size", type=int, default=None, help="Override latent grid size (16 for 64^3, 24 for 96^3); auto-detected if omitted")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing (recommended for 96^3 on 24-32GB GPUs)")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if device.type == "cuda" and os.name == "nt":
        # Prevent Windows WDDM Shared-GPU-Memory thrashing on high-VRAM GPUs
        torch.cuda.set_per_process_memory_fraction(0.84)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            print("Windows anti-sleep lock enabled (ES_SYSTEM_REQUIRED) + VRAM cap 84%.")
        except Exception:
            pass

    stats_path = os.path.join(args.latent_dir, "latent_stats.json")
    with open(stats_path, "r", encoding="utf-8") as f:
        lstats = json.load(f)
    latent_mean = float(lstats["latent_mean"])
    latent_std = max(1e-5, float(lstats["latent_std"]))
    z_channels = int(lstats["z_channels"])
    ctx_dim = int(lstats.get("ctx_dim", 0))
    siglip_repo = lstats.get("siglip_repo")

    vocab = BlockVocab.load(args.vocab) if (args.vocab and os.path.exists(args.vocab)) else DEFAULT_VOCAB

    train_ds = LatentShardDataset(
        args.latent_dir,
        split="all",
        keep_indices_path=args.keep_indices,
        siglips_patch_path=args.siglips_patch,
        anchor_rows_path=args.anchor_rows,
        text_seq_path=args.text_seq_path,
    )
    latent_size = int(args.latent_size) if args.latent_size else int(train_ds.latents.shape[-1])
    text_seq_dim = int(train_ds.text_seq_dim)
    print(
        f"Loaded {len(train_ds)} latents (L={latent_size}, mean={latent_mean:.4f}, std={latent_std:.4f}, ctx_dim={ctx_dim}"
        + (f", text_seq_dim={text_seq_dim}" if text_seq_dim > 0 else "")
        + (f", filtered={os.path.basename(args.keep_indices)}" if args.keep_indices else "")
        + (f", siglips_patch={os.path.basename(args.siglips_patch)}" if args.siglips_patch else "")
        + ")"
    )

    loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,  # already in RAM!
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch_size),
    )

    ref_text_seqs = None
    ref_text_masks = None
    if train_ds.anchor_conds is not None:
        ref_conds = torch.from_numpy(train_ds.anchor_conds.copy())
        ref_siglips = torch.from_numpy(train_ds.anchor_siglips.astype(np.float32)) if train_ds.anchor_siglips is not None else None
        ref_dinos = torch.from_numpy(train_ds.anchor_dinos.astype(np.float32)) if train_ds.anchor_dinos is not None else None
        if train_ds.anchor_text_seqs is not None:
            ref_text_seqs = torch.from_numpy(train_ds.anchor_text_seqs.copy())
            ref_text_masks = torch.from_numpy(train_ds.anchor_text_masks.copy())
        print(f"Using {len(ref_conds)} curated fixed preview anchors from {args.anchor_rows}!")
    else:
        ref_conds = torch.from_numpy(train_ds.conds[:4].copy())
        ref_siglips = torch.from_numpy(train_ds.siglips[:4].astype(np.float32)) if train_ds.siglips is not None else None
        ref_dinos = torch.from_numpy(train_ds.dinos[:4].astype(np.float32)) if train_ds.dinos is not None else None
        if train_ds.text_seq_store is not None:
            ref_text_seqs = torch.stack([train_ds[i]["text_seq"] for i in range(min(4, len(train_ds)))])
            ref_text_masks = torch.stack([train_ds[i]["text_mask"] for i in range(min(4, len(train_ds)))])

    p_cfg = PRESETS[args.preset]
    cfg = DiTConfig(
        z_channels=z_channels,
        latent_size=latent_size,
        patch_size=int(args.patch_size),
        hidden_dim=p_cfg["hidden_dim"],
        depth=p_cfg["depth"],
        num_heads=p_cfg["num_heads"],
        use_inpainting=True,
        ctx_dim=ctx_dim,
        text_seq_dim=text_seq_dim,
        grad_checkpoint=bool(args.grad_checkpoint),
        cfg_drop_prob=float(args.cfg_drop_prob),
        time_shift=float(args.time_shift),
        inpaint_prob=float(args.inpaint_prob),
        active_loss_weight=float(args.active_loss_weight),
        air_dist_thresh=float(args.air_dist_thresh),
    )
    model = VoxelDiT3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"VoxelDiT3D-{args.preset} initialized: {n_params:.2f}M params | tokens={model.num_tokens} (p={cfg.patch_size}, z={cfg.z_channels}) | "
        f"shift={cfg.time_shift:.1f} | bld_w={cfg.active_loss_weight:.1f}x | inpaint={cfg.inpaint_prob:.0%} | "
        f"cfg_drop={cfg.cfg_drop_prob:.0%} | xattn_lr={args.cross_lr_mult:.1f}x | device={device}"
    )

    vae = None
    z_air_vec = None
    if args.geovae_ckpt and os.path.exists(args.geovae_ckpt):
        vckpt = torch.load(args.geovae_ckpt, map_location=device, weights_only=False)
        vae = GeoVAE3D(GeoVAEConfig.from_dict(vckpt["cfg"])).to(device).eval()
        vae.load_state_dict(vckpt["ema_model"])
        for p in vae.parameters():
            p.requires_grad_(False)
        print(f"Loaded Stage A1 GeoVAE3D decoder for white-model sampling: {args.geovae_ckpt}")
        if args.active_loss_weight > 1.0:
            if "z_air_vec" in lstats:
                z_air_vec = torch.tensor(lstats["z_air_vec"], dtype=torch.float32, device=device).view(1, -1)
            else:
                with torch.no_grad():
                    zb0 = torch.zeros((1, 64, 64, 64), dtype=torch.long, device=device)
                    mu_air, _ = vae.encode(zb0)
                    z_air_full = (mu_air.float() - latent_mean) / latent_std
                    z_air_vec = z_air_full[:, :, 2:-2, 2:-2, 2:-2].mean(dim=(2, 3, 4)).contiguous()
            print(f"Loaded exact GeoVAE3D air baseline z_air_vec ({tuple(z_air_vec.shape)}) for {args.active_loss_weight:.1f}x geometry-weighted flow loss!")
    elif args.vae_ckpt and os.path.exists(args.vae_ckpt):
        vckpt = torch.load(args.vae_ckpt, map_location=device, weights_only=False)
        vae = VoxelVAE3D(VAEConfig.from_dict(vckpt["cfg"])).to(device).eval()
        vae.load_state_dict(vckpt["ema_model"])
        for p in vae.parameters():
            p.requires_grad_(False)
        print(f"Loaded VAE decoder for periodic sampling: {args.vae_ckpt}")
        if args.active_loss_weight > 1.0:
            with torch.no_grad():
                zb0 = torch.zeros((1, 64, 64, 64), dtype=torch.long, device=device)
                zs0 = torch.zeros((1, 64, 64, 64), dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    mu_air, _ = vae.encode(zb0, zs0)
                z_air_full = (mu_air.float() - latent_mean) / latent_std
                z_air_vec = z_air_full[:, :, 2:-2, 2:-2, 2:-2].mean(dim=(2, 3, 4)).contiguous()  # [1, C]
            print(f"Calibrated exact Stage-1 VAE air baseline z_air_vec ({tuple(z_air_vec.shape)}) for {args.active_loss_weight:.1f}x building-weighted flow loss!")

    CROSS_KEYWORDS = (
        "cross_", "norm_cross", "siglip_to_ada", "siglip_type_emb",
        "dino_type_emb", "null_ctx_token", "text_seq_", "cond_mlp", "null_cond",
    )
    cross_params, base_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(kw in name for kw in CROSS_KEYWORDS):
            cross_params.append(p)
        else:
            base_params.append(p)
    if args.cross_lr_mult != 1.0 and cross_params:
        param_groups = [
            {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
            {"params": cross_params, "lr": args.lr * args.cross_lr_mult, "lr_mult": float(args.cross_lr_mult)},
        ]
        n_cp = sum(p.numel() for p in cross_params) / 1e6
        print(f"Optimizer 2-group split: backbone={n_params - n_cp:.1f}M (1.0x LR), cross/cond={n_cp:.1f}M ({args.cross_lr_mult:.1f}x LR)")
    else:
        param_groups = [{"params": list(model.parameters()), "lr": args.lr, "lr_mult": 1.0}]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    warmup_origin = 0
    resume_path: Optional[str] = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "dit_latest.pt")
        resume_path = latest if os.path.exists(latest) else None
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        if len(ckpt["optimizer"]["param_groups"]) == len(optimizer.param_groups):
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            print("Note: optimizer param_groups changed -> re-initializing fresh AdamW moments!")
        start_step = int(ckpt["step"])
        del ckpt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Resumed DiT from {resume_path} at step {start_step}")
    elif args.init_from and os.path.exists(args.init_from):
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        origin_step = int(ckpt.get("step", 0))
        # Warm-start from EMA weights of previous stage (supports V1->V2, V2->V2.1 hot-patch, and V2 64^3 -> V3 96^3!)
        src_sd = ckpt.get("ema_model", ckpt["model"])
        miss, unexp = model.load_pretrained_compat(src_sd)
        ema_model.load_pretrained_compat(src_sd)
        del ckpt, src_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.keep_step:
            start_step = origin_step
            warmup_origin = origin_step
            print(f"Hot-patched DiT from {args.init_from} (continuing cleanly from step {start_step}, warmup={args.warmup_steps} steps, new_keys={len(miss)})!")
        else:
            print(f"Warm-started DiT from {args.init_from} (origin step={origin_step}, new_v3_keys={len(miss)}) -> starting fresh at step 0!")
        if vae is not None:
            _sample_and_save(
                ema_model, vae, vocab, ref_conds, ref_siglips, ref_dinos, latent_mean, latent_std,
                os.path.join(args.output_dir, "samples"), start_step, device,
                ref_text_seqs=ref_text_seqs, ref_text_masks=ref_text_masks,
                cfg_scale=args.sample_cfg, tag=("patch_init" if args.keep_step else ""),
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"Saved step {start_step} warm-start baseline preview on curated anchors!")

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    def _lr_at(step: int) -> float:
        rel = step - warmup_origin
        if rel < args.warmup_steps:
            # Start at 10% LR on hot-patch so fresh Adam moments don't jolt warm-started weights
            frac = (rel + 1) / max(1, args.warmup_steps)
            return args.lr * (0.1 + 0.9 * frac if warmup_origin > 0 else frac)
        prog = (step - (warmup_origin + args.warmup_steps)) / max(1, args.steps - (warmup_origin + args.warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    loss_acc = 0.0
    bld_acc = 0.0
    air_acc = 0.0
    raw_acc = 0.0
    gnorm_acc = 0.0
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        lr = _lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_bld = 0.0
        step_air = 0.0
        step_raw = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            z = batch["latent"].to(device, non_blocking=True)
            z = (z - latent_mean) / latent_std
            cond = batch["cond"].to(device, non_blocking=True)
            sig = batch["siglip"].to(device, non_blocking=True) if "siglip" in batch else None
            din = batch["dino"].to(device, non_blocking=True) if "dino" in batch else None
            tseq = batch["text_seq"].to(device, non_blocking=True) if "text_seq" in batch else None
            tmsk = batch["text_mask"].to(device, non_blocking=True) if "text_mask" in batch else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, mdict = model.compute_flow_loss(
                    z, cond=cond, siglip=sig, dino=din, text_seq=tseq, text_mask=tmsk, z_air_vec=z_air_vec,
                )
                (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            step_bld += mdict["bld_loss"] / args.grad_accum
            step_air += mdict["air_loss"] / args.grad_accum
            step_raw += mdict["raw_loss"] / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        decay = min(args.ema_decay, (1 + step) / (10 + step))
        _update_ema(ema_model, raw_model, decay)

        loss_acc += step_loss
        bld_acc += step_bld
        air_acc += step_air
        raw_acc += step_raw
        gnorm_acc += gnorm
        log_n += 1

        if step % args.log_every == 0 or step == start_step + 1 or step == args.steps:
            dt = time.time() - t_log
            sps = (log_n * args.batch_size * args.grad_accum) / max(dt, 1e-3)
            d_n = max(log_n, 1)
            print(
                f"[DiT-{args.preset} step {step:6d}/{args.steps}] "
                f"loss={loss_acc / d_n:.5f} (bld={bld_acc / d_n:.4f} air={air_acc / d_n:.4f} raw={raw_acc / d_n:.4f}) | "
                f"gnorm={gnorm_acc / d_n:.2f} | lr={lr:.2e} (xattn={lr * args.cross_lr_mult:.2e}) | {sps:.1f} samples/s"
            )
            loss_acc = bld_acc = air_acc = raw_acc = gnorm_acc = 0.0
            log_n = 0
            t_log = time.time()

        if step % args.sample_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _sample_and_save(
                ema_model, vae, vocab, ref_conds, ref_siglips, ref_dinos, latent_mean, latent_std,
                os.path.join(args.output_dir, "samples"), step, device,
                ref_text_seqs=ref_text_seqs, ref_text_masks=ref_text_masks,
                cfg_scale=args.sample_cfg,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "dit_latest.pt")
            tmp_path = ckpt_path + ".tmp"
            payload = {
                "step": step,
                "cfg": cfg.to_dict(),
                "latent_mean": latent_mean,
                "latent_std": latent_std,
                "siglip_repo": siglip_repo,
                "model": raw_model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            torch.save(payload, tmp_path)
            os.replace(tmp_path, ckpt_path)
            if step % (args.save_every * 5) == 0 or step == args.steps:
                torch.save(payload, os.path.join(args.output_dir, f"dit_step_{step:07d}.pt"))
            if args.hf_repo:
                _push_to_hf(ckpt_path, args.hf_repo, "dit/dit_latest.pt")

        if device.type == "cuda" and step % 200 == 0:
            torch.cuda.empty_cache()

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # restore ES_CONTINUOUS
        except Exception:
            pass
    print("Stage 2 VoxelDiT3D pretraining complete!")


if __name__ == "__main__":
    main()
