"""
Ouranos 3.0 — Stage A1 Trainer: Pure 3D Geometry Occupancy VAE (GeoVAE3D: 64^3 -> 16^3 x 8).

Features:
  - Trains exclusively on clean V2 builds (with 8x dihedral symmetry).
  - Pure 1-bit binary occupancy target (no 534-class color chaos!) + strong KL (2e-3) + 3D Edge loss.
  - BF16 AMP on CUDA GPUs (Windows WDDM VRAM cap + anti-sleep lock).
  - Every 500 steps saves crisp white-model 4-anchor QA strips:
      [GT White-Model] | [GeoVAE Recon (clean)] | [GeoVAE Recon (+noise sigma=0.35)]
    plus real-time metrics: IoU, KL, z_std, spatial smoothness (corr_x, corr_y).
"""

from __future__ import annotations

import argparse
import copy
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
from mcvoxel.dataset import SparseVoxelShardDataset
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _find_clay_block_id(vocab: BlockVocab) -> int:
    """Pick a clean light architectural stone/quartz block ID for crisp clay white-model previews."""
    for cand in ("minecraft:smooth_quartz", "minecraft:quartz_block", "minecraft:calcite", "minecraft:white_concrete", "minecraft:stone"):
        idx = vocab.name_to_id.get(cand)
        if idx is not None and idx > 0:
            return int(idx)
    return 1


@torch.no_grad()
def _save_geo_preview(
    model: GeoVAE3D,
    anchor_blocks: torch.Tensor,
    vocab: BlockVocab,
    clay_id: int,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    n = min(4, anchor_blocks.shape[0])
    bids = anchor_blocks[:n].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        mu, _ = model.encode(bids)
        rec_clean = model.decode_occupancy(mu, threshold=0.5)
        # Measure robustness against DiT-level latent noise (sigma = 0.35 * std)
        z_std = mu.float().std().clamp_min(1e-4)
        gen = torch.Generator(device=device).manual_seed(42)
        noise = torch.randn(mu.shape, generator=gen, device=device, dtype=torch.float32) * (0.35 * z_std)
        rec_noisy = model.decode_occupancy((mu.float() + noise).to(mu.dtype), threshold=0.5)

    gt_occ = (bids > 0)
    iou_clean = ((rec_clean & gt_occ).sum().float() / (rec_clean | gt_occ).sum().float().clamp_min(1.0)).item()
    iou_noisy = ((rec_noisy & gt_occ).sum().float() / (rec_noisy | gt_occ).sum().float().clamp_min(1.0)).item()

    # Check spatial smoothness & air-cell constancy on anchors
    mf = mu.float()
    m0 = mf - mf.mean(dim=(2, 3, 4), keepdim=True)
    corr_x = ((m0[:, :, :-1] * m0[:, :, 1:]).mean() / (m0.pow(2).mean() + 1e-8)).item()
    corr_y = ((m0[:, :, :, :-1] * m0[:, :, :, 1:]).mean() / (m0.pow(2).mean() + 1e-8)).item()
    air_std = mf[0, :, :, 12:, :].std(dim=(1, 2, 3)).mean().item()
    print(
        f"  [GeoVAE QA @ step {step}] anchor_IoU(clean={iou_clean:.4f}, +0.35noise={iou_noisy:.4f}) | "
        f"z_std={z_std.item():.3f} | corr(x={corr_x:.3f}, y={corr_y:.3f}) | sky_air_std={air_std:.4f}"
    )

    # Render 3-row x N-col visual QA strip: Row0=GT clay, Row1=Clean Recon, Row2=+0.35 Noise Recon
    rows = []
    for row_label, occ_t in [("GT", gt_occ), ("Clean", rec_clean), ("+0.35n", rec_noisy)]:
        row_imgs = []
        for i in range(n):
            b_np = (occ_t[i].cpu().numpy().astype(np.uint16)) * np.uint16(clay_id)
            row_imgs.append(render_4view_preview(b_np, vocab, tile_size=144, title=f"s{step} {row_label} #{i}"))
            if row_label == "Clean" and i == 0:
                export_sponge_schem_v3(
                    b_np, np.zeros_like(b_np, dtype=np.uint8),
                    os.path.join(out_dir, f"georecon_step_{step:07d}.schem"),
                    vocab=vocab, postprocess=False,
                )
        row_strip = Image.new("RGB", (row_imgs[0].width * n, row_imgs[0].height))
        for i, im in enumerate(row_imgs):
            row_strip.paste(im, (i * row_imgs[0].width, 0))
        rows.append(row_strip)

    grid = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)))
    for r, rim in enumerate(rows):
        grid.paste(rim, (0, r * rows[0].height))
    grid.save(os.path.join(out_dir, f"georecon_step_{step:07d}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage A1 GeoVAE3D (64^3 binary occupancy -> 16^3 x 8)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--keep-v2-indices", type=str, default=None, help="Optional v2_keep_indices.npy to train only on filtered clean builds")
    parser.add_argument("--anchor-rows", type=str, default=None, help="Optional v2_anchor_rows_in_v1.npy for curated 4-anchor QA")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--kl-weight", type=float, default=2e-3)
    parser.add_argument("--kl-warmup-steps", type=int, default=1500)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--channel-mults", type=str, default="1,4,8", help="TRELLIS-style lean 64^3 -> wide 16^3 channels (e.g. 1,4,8 -> 32,128,256)")
    parser.add_argument("--z-channels", type=int, default=8)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preview-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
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
    clay_id = _find_clay_block_id(vocab)

    train_ds = SparseVoxelShardDataset(
        args.data_dir, vocab=vocab, augment=True, split="all", cache_in_ram=True,
        keep_v2_indices_path=args.keep_v2_indices, anchor_rows_path=args.anchor_rows,
    )
    anchor_batch = train_ds.get_anchor_dense_batch()
    if anchor_batch is None:
        anchor_blocks = torch.stack([train_ds[i]["block_ids"] for i in range(min(4, len(train_ds)))], dim=0)
    else:
        anchor_blocks = anchor_batch["block_ids"]
    print(f"Loaded {len(train_ds)} clean builds for Stage A1 GeoVAE3D | anchors={anchor_blocks.shape[0]} | clay_id={clay_id}")

    loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=args.workers if os.name != "nt" else min(args.workers, 2),
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch_size),
        persistent_workers=(args.workers > 0),
    )

    cm = tuple(int(x) for x in args.channel_mults.split(","))
    cfg = GeoVAEConfig(
        base_channels=args.base_channels,
        channel_mults=cm,
        z_channels=args.z_channels,
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    model = GeoVAE3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"GeoVAE3D initialized: {n_params:.2f}M params | z_shape=({cfg.z_channels}, 16, 16, 16) | "
        f"kl_weight={args.kl_weight:.1e} | device={device}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)

    start_step = 0
    resume_path = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "geovae_latest.pt")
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
        print(f"Resumed GeoVAE3D from {resume_path} at step {start_step}")

    def _lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    running = {k: 0.0 for k in ("loss", "bce", "dice", "edge", "kl", "iou", "z_std", "corr_x", "corr_y")}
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, mdict = model.compute_loss(bids, kl_weight=kl_w)
                (loss / args.grad_accum).backward()
            for k in step_m:
                step_m[k] += mdict[k] / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        decay = min(args.ema_decay, (1 + step) / (10 + step))
        _update_ema(ema_model, model, decay)

        for k in running:
            running[k] += step_m[k]
        log_n += 1

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            dt = time.time() - t_log
            sps = (log_n * args.batch_size * args.grad_accum) / max(dt, 1e-3)
            avg = {k: v / max(log_n, 1) for k, v in running.items()}
            print(
                f"[GeoVAE step {step:5d}/{args.steps}] "
                f"loss={avg['loss']:.4f} (bce={avg['bce']:.3f} dice={avg['dice']:.3f} kl={avg['kl']:.2f}) | "
                f"IoU={avg['iou']:.4f} | z_std={avg['z_std']:.3f} corr(x={avg['corr_x']:.2f},y={avg['corr_y']:.2f}) | "
                f"gnorm={gnorm:.2f} lr={lr:.2e} | {sps:.1f} samples/s"
            )
            running = {k: 0.0 for k in running}
            log_n = 0
            t_log = time.time()

        if step % args.preview_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _save_geo_preview(
                ema_model, anchor_blocks, vocab, clay_id,
                os.path.join(args.output_dir, "previews"), step, device,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "geovae_latest.pt")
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
            if step % (args.save_every * 4) == 0 or step == args.steps:
                torch.save(payload, os.path.join(args.output_dir, f"geovae_step_{step:07d}.pt"))

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
    print("Stage A1 GeoVAE3D training complete!")


if __name__ == "__main__":
    main()
