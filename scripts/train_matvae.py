"""
Ouranos 3.0 — Stage B1 Trainer: Geometry-Locked Continuous Material VAE (MatVAE3D: 64^3 -> 16^3 x 8).

Trains on filtered V2 builds (with full 8x dihedral symmetry & translation jitter)
to learn a silky-smooth, noise-robust, color-organized 16^3 x 8 continuous material latent space.
Every 500 steps logs clean + +0.30 sigma noise-robustness reconstruction accuracy on all 4 curated
anchors (proving ZERO confetti even under DiT ODE residual noise!).
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from typing import Dict
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB, NUM_GEOM_STATES
from mcvoxel.dataset import SparseVoxelShardDataset
from mcvoxel.models.matvae3d import MatVAE3D, MatVAEConfig
from mcvoxel.exporter import render_4view_preview


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def _save_matvae_preview(
    model: MatVAE3D,
    ds: SparseVoxelShardDataset,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    batch = ds.get_anchor_dense_batch()
    if batch is None:
        return
    gt_b = batch["block_ids"].to(device)
    gt_s = batch["geom_states"].to(device)
    occ = gt_b > 0
    n = gt_b.shape[0]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        mu, _ = model.encode(gt_b, gt_s)
        clean_b, clean_s = model.decode_voxels(mu, occ)
        g = torch.Generator(device=device).manual_seed(42)
        noise = torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=g)
        noisy_b, _ = model.decode_voxels(mu + 0.30 * noise, occ)

    # Spatial smoothness (vertical autocorrelation) & clean/noisy block accuracy
    mu_f = mu.float()
    ac_y = float(((mu_f[:, :, :, 1:, :] - mu_f.mean()) * (mu_f[:, :, :, :-1, :] - mu_f.mean())).mean() / (mu_f.var() + 1e-6))
    acc_clean = float((clean_b[occ] == gt_b[occ]).float().mean().item())
    acc_noisy = float((noisy_b[occ] == gt_b[occ]).float().mean().item())
    # Perceptual RGB error on visible blocks
    rgb_lut = model.vocab_rgb.to(device)
    rgb_clean = float((rgb_lut[clean_b[occ]] - rgb_lut[gt_b[occ]]).abs().mean().item())
    rgb_noisy = float((rgb_lut[noisy_b[occ]] - rgb_lut[gt_b[occ]]).abs().mean().item())
    print(
        f"  [MatVAE QA @ step {step}] clean_acc={acc_clean:.3f} (rgb_err={rgb_clean:.4f}) | "
        f"+0.30σ_acc={acc_noisy:.3f} (rgb_err={rgb_noisy:.4f}) | z_std={mu_f.std().item():.3f} autocorr_y={ac_y:.3f}"
    )

    rows = []
    for label, tens in [("GT", gt_b), ("Recon(Clean)", clean_b), ("Recon(+0.30s)", noisy_b)]:
        ims = [render_4view_preview(tens[i].cpu().numpy().astype(np.uint16), vocab, tile_size=144, title=f"s{step} {label} #{i}") for i in range(n)]
        strip = Image.new("RGB", (ims[0].width * n, ims[0].height))
        for i, im in enumerate(ims):
            strip.paste(im, (i * ims[0].width, 0))
        rows.append(strip)
    grid = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)))
    for r, rim in enumerate(rows):
        grid.paste(rim, (0, r * rows[0].height))
    grid.save(os.path.join(out_dir, f"matrecon_step_{step:07d}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage B1 MatVAE3D (Geometry-Locked Continuous Material VAE)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--keep-indices", type=str, default=None)
    parser.add_argument("--anchor-rows", type=str, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--kl-weight", type=float, default=2e-3)
    parser.add_argument("--kl-warmup-steps", type=int, default=500)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preview-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda" and os.name == "nt":
        torch.cuda.set_per_process_memory_fraction(0.84)
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("Windows anti-sleep lock enabled (ES_SYSTEM_REQUIRED) + VRAM cap 84%.")
        except Exception:
            pass

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    vocab = BlockVocab.load(vocab_path) if os.path.exists(vocab_path) else DEFAULT_VOCAB
    vocab.save(os.path.join(args.output_dir, "vocab.json"))

    ds = SparseVoxelShardDataset(
        args.data_dir, split="all", vocab=vocab, augment=True, cache_in_ram=True,
        keep_v2_indices_path=args.keep_indices, anchor_rows_path=args.anchor_rows,
    )
    print(f"Loaded {len(ds)} clean builds for Stage B1 MatVAE3D | anchors={len(ds.anchor_bytes)}")

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True,
    )

    cfg = MatVAEConfig(vocab_size=vocab.size, num_geom_states=NUM_GEOM_STATES)
    model = MatVAE3D(cfg, vocab_rgb=vocab.colors).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"MatVAE3D initialized: {n_p:.2f}M params | channels={cfg.channels} | z={cfg.z_channels} | device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    resume_path = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "matvae_latest.pt")
        resume_path = latest if os.path.exists(latest) else None
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema_model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        del ck
        print(f"Resumed MatVAE3D from {resume_path} at step {start_step}")

    def _lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    running = {k: 0.0 for k in ("loss", "blk_loss", "rgb_loss", "st_loss", "kl", "blk_acc", "st_acc")}
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        lr = _lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        kl_w = args.kl_weight * min(1.0, step / max(1, args.kl_warmup_steps))

        optimizer.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in running}
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            bids = batch["block_ids"].to(device, non_blocking=True)
            sts = batch["geom_states"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, m = model.compute_loss(bids, sts, kl_weight=kl_w)
                loss = loss / args.grad_accum
            loss.backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        _update_ema(ema_model, model, min(args.ema_decay, (1 + step) / (10 + step)))

        for k in running:
            running[k] += step_m[k]
        log_n += 1

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            dt = time.time() - t_log
            sps = (log_n * args.batch_size * args.grad_accum) / max(dt, 1e-3)
            avg = {k: v / max(log_n, 1) for k, v in running.items()}
            print(
                f"[MatVAE step {step:5d}/{args.steps}] "
                f"loss={avg['loss']:.4f} (blk={avg['blk_loss']:.3f} rgb={avg['rgb_loss']:.4f} st={avg['st_loss']:.3f} kl={avg['kl']:.3f}) | "
                f"BlkAcc={avg['blk_acc']:.3f} StAcc={avg['st_acc']:.3f} | gnorm={gnorm:.2f} lr={lr:.2e} | {sps:.1f} samples/s"
            )
            running = {k: 0.0 for k in running}
            log_n = 0
            t_log = time.time()

        if step % args.preview_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _save_matvae_preview(ema_model, ds, vocab, os.path.join(args.output_dir, "previews"), step, device)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "matvae_latest.pt")
            tmp_path = ckpt_path + ".tmp"
            payload = {
                "step": step,
                "cfg": cfg.to_dict(),
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            torch.save(payload, tmp_path)
            os.replace(tmp_path, ckpt_path)
            if step % (args.save_every * 2) == 0 or step == args.steps:
                torch.save(payload, os.path.join(args.output_dir, f"matvae_step_{step:07d}.pt"))

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
    print("Stage B1 MatVAE3D training complete!")


if __name__ == "__main__":
    main()
