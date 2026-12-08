"""
Stage 1 Pretraining: 3D Masked-Head Voxel VAE (64^3 -> 16^3 x 16).

Features:
  - Pure PyTorch BF16 AMP (fast on consumer 24-32GB & datacenter 80GB GPUs).
  - Exponential Moving Average (EMA) weights for crisp reconstruction.
  - KL warmup + cosine LR decay + gradient clipping.
  - Periodic visual QA: saves side-by-side GT vs Reconstruction 4-view PNGs & Sponge v3 .schem!
  - Full checkpoint resume + optional Hugging Face private repo auto-sync for Colab 24h sessions.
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

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB, NUM_GEOM_STATES
from mcvoxel.dataset import SparseVoxelShardDataset
from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _save_recon_preview(
    model: VoxelVAE3D,
    batch: dict,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        bids = batch["block_ids"][:2].to(device)
        states = batch["geom_states"][:2].to(device)
        mu, _ = model.encode(bids, states)
        rec_b, rec_s = model.decode_voxels(mu, occ_threshold=0.5)

    gt_b0 = bids[0].cpu().numpy().astype(np.uint16)
    rec_b0 = rec_b[0].cpu().numpy().astype(np.uint16)
    rec_s0 = rec_s[0].cpu().numpy().astype(np.uint8)

    im_gt = render_4view_preview(gt_b0, vocab, tile_size=224, title=f"Step {step} | Ground Truth")
    im_rec = render_4view_preview(rec_b0, vocab, tile_size=224, title=f"Step {step} | VAE Recon")
    side = Image.new("RGB", (im_gt.width + im_rec.width, im_gt.height))
    side.paste(im_gt, (0, 0))
    side.paste(im_rec, (im_gt.width, 0))
    side.save(os.path.join(out_dir, f"recon_step_{step:07d}.png"))

    export_sponge_schem_v3(
        rec_b0, rec_s0,
        os.path.join(out_dir, f"recon_step_{step:07d}.schem"),
        vocab=vocab, postprocess=True,
    )
    model.train()


def _push_to_hf(local_path: str, repo_id: str, path_in_repo: str) -> None:
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
        print(f"  [HF Hub] Pushed {path_in_repo} -> {repo_id}")
    except Exception as e:
        print(f"  [HF Hub] Warning: push failed ({e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Stage 1 3D Voxel VAE (64^3 -> 16^3 x 16)")
    parser.add_argument("--data-dir", required=True, help="Directory with .tar shards or .npz files")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints & recon previews")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--kl-weight", type=float, default=5e-5)
    parser.add_argument("--kl-warmup-steps", type=int, default=3000)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--z-channels", type=int, default=16)
    parser.add_argument("--no-mid-attn", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Halves VAE VRAM (keeps 5090 fast & lets H100 use larger batch)")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--preview-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset size (great for overfit smoke tests)")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-ram-cache", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt or 'auto'")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional HF private repo id for Colab auto-backup")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (Linux/Colab H100 recommended)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda" and os.name == "nt":
        # Keep strict headroom on Windows WDDM so PyTorch NEVER spills into slow Shared GPU Memory
        torch.cuda.set_per_process_memory_fraction(0.75)

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    vocab = BlockVocab.load(vocab_path) if os.path.exists(vocab_path) else DEFAULT_VOCAB
    vocab.save(os.path.join(args.output_dir, "vocab.json"))

    train_ds = SparseVoxelShardDataset(
        args.data_dir, vocab=vocab, augment=(not args.no_augment),
        split="all" if args.max_samples else "train",
        max_samples=args.max_samples, cache_in_ram=(not args.no_ram_cache),
    )
    val_ds = SparseVoxelShardDataset(
        args.data_dir, vocab=vocab, augment=False,
        split="all" if args.max_samples else "val",
        max_samples=min(16, args.max_samples) if args.max_samples else 32,
        cache_in_ram=True,
    )
    print(f"Dataset loaded: train={len(train_ds)}, val={len(val_ds)}, vocab={vocab.size}")

    loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=args.workers if os.name != "nt" else min(args.workers, 2),
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch_size),
        persistent_workers=(args.workers > 0),
    )
    val_batch = next(iter(DataLoader(val_ds, batch_size=min(2, len(val_ds)), shuffle=False)))

    cfg = VAEConfig(
        vocab_size=vocab.size,
        num_geom_states=NUM_GEOM_STATES,
        base_channels=args.base_channels,
        z_channels=args.z_channels,
        use_mid_attn=(not args.no_mid_attn),
        grad_checkpoint=args.grad_checkpoint,
    )
    model = VoxelVAE3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"VoxelVAE3D initialized: {n_params:.2f}M params | z_shape=({cfg.z_channels}, 16, 16, 16) | device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)

    start_step = 0
    resume_path: Optional[str] = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "vae_latest.pt")
        resume_path = latest if os.path.exists(latest) else None

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        del ckpt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Resumed from {resume_path} at step {start_step}")

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    def _lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    running = {"loss": 0.0, "occ": 0.0, "block": 0.0, "state": 0.0, "iou": 0.0, "block_acc": 0.0, "state_acc": 0.0}
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        lr = _lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        kl_w = args.kl_weight * min(1.0, step / max(1, args.kl_warmup_steps))
        optimizer.zero_grad(set_to_none=True)

        step_metrics = {}
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            bids = batch["block_ids"].to(device, non_blocking=True)
            states = batch["geom_states"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, metrics = model.compute_loss(bids, states, kl_weight=kl_w)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            step_metrics = metrics

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        decay = min(args.ema_decay, (1 + step) / (10 + step))
        _update_ema(ema_model, raw_model, decay)

        for k in running:
            running[k] += step_metrics[k]
        log_n += 1

        if step % 100 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            dt = time.time() - t_log
            sps = (log_n * args.batch_size * args.grad_accum) / max(dt, 1e-3)
            avg = {k: v / max(log_n, 1) for k, v in running.items()}
            print(
                f"[VAE step {step:6d}/{args.steps}] "
                f"loss={avg['loss']:.4f} (occ={avg['occ']:.3f} blk={avg['block']:.3f} st={avg['state']:.3f}) | "
                f"IoU={avg['iou']:.3f} BlkAcc={avg['block_acc']:.3f} StAcc={avg['state_acc']:.3f} | "
                f"lr={lr:.2e} | {sps:.1f} samples/s"
            )
            running = {k: 0.0 for k in running}
            log_n = 0
            t_log = time.time()

        if step % args.preview_every == 0 or step == args.steps:
            _save_recon_preview(ema_model, val_batch, vocab, os.path.join(args.output_dir, "previews"), step, device)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "vae_latest.pt")
            payload = {
                "step": step,
                "cfg": cfg.to_dict(),
                "model": raw_model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            torch.save(payload, ckpt_path)
            if step % (args.save_every * 5) == 0 or step == args.steps:
                arch_path = os.path.join(args.output_dir, f"vae_step_{step:07d}.pt")
                torch.save(payload, arch_path)
            if args.hf_repo:
                _push_to_hf(ckpt_path, args.hf_repo, "vae/vae_latest.pt")

    print("Stage 1 VoxelVAE3D pretraining complete!")


if __name__ == "__main__":
    main()
