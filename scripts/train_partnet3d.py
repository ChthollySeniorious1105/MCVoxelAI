"""
Ouranos 3.5 — Trainer for 100% Native Self-Developed `Ouranos-PartNet3D` (8-Class Architectural Part Segmenter).

Trains a ~16.5M 3D Residual U-Net + 8^3 Global Self-Attention network directly on our ~4,500 intact
standalone buildings (`data/ouranos35_intact_64/partnet_dataset.npz`) with full 8x dihedral symmetry
augmentation (4x 90-deg rotations x 2x mirrors = 36,000+ intact 3D buildings!).

Key design choices:
  - Input: ONLY pure-geometry 8-channel features (`extract_geom_features(occ)`) — ZERO block/color leak!
  - Loss: Active solid-voxel Cross-Entropy with gentle inverse-frequency class balancing (capped 3.5x)
    so thin architectural pillars (5), windows (7), and foliage (8) are predicted with crisp precision!
  - Mandatory QA every 500 steps: evaluates per-class accuracy on held-out validation buildings AND renders
    [GT Blocks | Pred 8-Parts | Compiled MC Output] on our 4 real curated anchors (`#0..#3`)!
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.exporter import render_4view_preview, export_sponge_schem_v3
from mcvoxel.arch_parts import (
    NUM_ARCH_PARTS, PART_NAMES, extract_geom_features,
    compile_parts_to_mc, render_parts_preview, select_master_palette,
)
from mcvoxel.models.partnet3d import OuranosPartNet3D, PartNetConfig
from scripts.train_matdit import _load_anchor_gt_voxels


def extract_geom_features_torch(occ_b: torch.Tensor) -> torch.Tensor:
    """
    GPU-vectorized 8-channel pure-geometry extractor `[B, 8, X, Y, Z]` (100% identical to
    `mcvoxel.arch_parts.extract_geom_features`, runs in <1ms on GPU -> zero CPU bottleneck!).
    """
    occ = occ_b > 0  # [B, X, Y, Z] bool
    B, sx, sy, sz = occ.shape
    device = occ.device
    occ_f = occ.float()

    # Per-sample y_min / y_max along Y
    y_idx = torch.arange(sy, device=device, dtype=torch.float32).view(1, 1, sy, 1)
    y_any = occ.any(dim=(1, 3))  # [B, Y]
    y_min = torch.where(y_any, y_idx.view(1, sy), torch.full((1, sy), float(sy - 1), device=device)).min(dim=1).values
    y_max = torch.where(y_any, y_idx.view(1, sy), torch.zeros((1, sy), device=device)).max(dim=1).values
    y_min_v = y_min.view(B, 1, 1, 1)
    y_span_v = (y_max - y_min).clamp(min=1.0).view(B, 1, 1, 1)

    ch0 = occ_f
    ch1 = ((y_idx - y_min_v) / y_span_v).clamp(0.0, 1.0) * occ_f
    ch2 = ((y_idx - y_min_v) / 16.0).clamp(0.0, 1.0) * occ_f

    # sky_visible: NO solid voxel directly above at any y' > y
    above_any = torch.cummax(occ.flip(dims=[2]).int(), dim=2).values.flip(dims=[2]).bool()
    above_strict = torch.zeros_like(occ)
    above_strict[:, :, :-1, :] = above_any[:, :, 1:, :]
    ch3 = (occ & (~above_strict)).float()

    pad = F.pad(occ_f.unsqueeze(1), (1, 1, 1, 1, 1, 1), mode="constant", value=0.0).squeeze(1)
    n_xp = pad[:, 2:, 1:-1, 1:-1] > 0.5
    n_xm = pad[:, :-2, 1:-1, 1:-1] > 0.5
    n_yp = pad[:, 1:-1, 2:, 1:-1] > 0.5
    n_ym = pad[:, 1:-1, :-2, 1:-1] > 0.5
    n_zp = pad[:, 1:-1, 1:-1, 2:] > 0.5
    n_zm = pad[:, 1:-1, 1:-1, :-2] > 0.5

    ch4 = (occ & (~(n_xp & n_xm & n_yp & n_ym & n_zp & n_zm))).float()
    ch5 = (occ & n_yp).float()
    ch6 = (n_xp.float() + n_xm.float() + n_zp.float() + n_zm.float()) * 0.25 * occ_f
    col_sum = occ_f.sum(dim=2, keepdim=True)
    ch7 = (col_sum / y_span_v.clamp(min=8.0)).clamp(0.0, 1.0) * occ_f
    return torch.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7], dim=1)


def _sample_batch_gpu(parts_arr: np.ndarray, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-IPC direct RAM -> GPU sampling with full 8x dihedral symmetry augmentation!"""
    idxs = np.random.randint(0, len(parts_arr), size=batch_size)
    batch_np = parts_arr[idxs].copy()  # [B, 64, 64, 64] uint8
    y = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
    # Vectorized per-batch dihedral symmetry on GPU (random rotation + flip per sample!)
    rk = int(np.random.randint(0, 4))
    if rk > 0:
        y = torch.rot90(y, k=rk, dims=(1, 3))
    if np.random.random() < 0.5:
        y = torch.flip(y, dims=(1,))
    if np.random.random() < 0.5:
        y = torch.flip(y, dims=(3,))
    x = extract_geom_features_torch(y > 0)
    return x, y


def _update_ema(ema_m: torch.nn.Module, m: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema_m.parameters(), m.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def _save_partnet_qa(
    model: OuranosPartNet3D,
    val_parts: np.ndarray,
    gt_anchors: np.ndarray,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)

    # 1. Held-out validation solid-voxel accuracy & per-part accuracy (on up to 64 val buildings)
    n_val = min(64, len(val_parts))
    correct_cls = np.zeros(NUM_ARCH_PARTS, dtype=np.int64)
    total_cls = np.zeros(NUM_ARCH_PARTS, dtype=np.int64)
    for i in range(0, n_val, 8):
        chunk = val_parts[i:min(n_val, i + 8)]
        fs = np.stack([extract_geom_features(p > 0) for p in chunk], axis=0)
        xt = torch.from_numpy(fs).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(xt).float()
        logits[:, 0] = -1e4
        pred = logits.argmax(dim=1).cpu().numpy()
        for b in range(len(chunk)):
            occ = chunk[b] > 0
            gt_v = chunk[b][occ]
            pr_v = pred[b][occ]
            for c in range(1, NUM_ARCH_PARTS):
                mc = gt_v == c
                if mc.any():
                    total_cls[c] += int(mc.sum())
                    correct_cls[c] += int((pr_v[mc] == c).sum())

    overall_acc = float(correct_cls[1:].sum()) / max(int(total_cls[1:].sum()), 1) * 100.0
    per_cls = {
        PART_NAMES[c]: round(100.0 * float(correct_cls[c]) / max(int(total_cls[c]), 1), 1)
        for c in range(1, NUM_ARCH_PARTS) if total_cls[c] > 0
    }

    # 2. Visual QA on 4 real curated anchors (GT | Predicted 8-Parts | Compiled MC Build!)
    styles = ["european_redbrick", "gothic_cathedral", "gilded_artdeco", "sakura_castle"]
    r0, r1, r2 = [], [], []
    for i in range(len(gt_anchors)):
        occ = gt_anchors[i] > 0
        pred_p = model.predict_parts_sliding(occ, device=device)
        cb, cs, meta = compile_parts_to_mc(
            occ, pred_p, vocab=vocab, palette=select_master_palette(style_key=styles[i]),
            regularize=True, compile_stairs_slabs=True,
        )
        r0.append(render_4view_preview(gt_anchors[i], vocab, tile_size=144, title=f"GT #{i}"))
        r1.append(render_parts_preview(pred_p, tile_size=144, title=f"s{step} PredPart #{i}"))
        ub = meta["unique_blocks"]
        sc = meta["stairs_count"]
        r2.append(render_4view_preview(cb, vocab, tile_size=144, title=f"Compiled #{i} ({ub}b,{sc}st)"))
        if i == 1:
            export_sponge_schem_v3(cb, cs, os.path.join(out_dir, f"partnet_step_{step:06d}_gothic.schem"), vocab=vocab, postprocess=True)

    w, h = r0[0].width, r0[0].height
    grid = Image.new("RGB", (w * len(gt_anchors), h * 3))
    for i in range(len(gt_anchors)):
        grid.paste(r0[i], (i * w, 0))
        grid.paste(r1[i], (i * w, h))
        grid.paste(r2[i], (i * w, h * 2))
    grid.save(os.path.join(out_dir, f"partnet_step_{step:06d}.png"))
    return overall_acc, per_cls


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ouranos 3.5 Native PartNet3D")
    parser.add_argument("--data-npz", default=os.path.join(ROOT, "data", "ouranos35_intact_64", "partnet_dataset.npz"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "runs", "ouranos35_partnet"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--qa-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    qa_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(qa_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    vocab_p = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
    vocab = BlockVocab.load(vocab_p) if os.path.exists(vocab_p) else DEFAULT_VOCAB

    print(f"Loading PartNet dataset: {args.data_npz}...", flush=True)
    with np.load(args.data_npz) as z:
        parts_all = z["parts"]  # [N, 64, 64, 64] uint8
    N = len(parts_all)
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    n_val = max(64, int(N * 0.05))
    val_parts = parts_all[perm[:n_val]]
    trn_parts = parts_all[perm[n_val:]]
    print(f"Dataset split: train={len(trn_parts)}, val={len(val_parts)}", flush=True)

    # Compute gentle inverse-sqrt class weights on solid classes 1..8 (capped [0.6, 3.0])
    cls_counts = np.bincount(trn_parts[::4].reshape(-1), minlength=NUM_ARCH_PARTS).astype(np.float64)
    med = float(np.median(cls_counts[1:][cls_counts[1:] > 0]))
    cls_w = np.ones(NUM_ARCH_PARTS, dtype=np.float32)
    cls_w[0] = 0.0  # ignore air completely (masked in loss too!)
    for c in range(1, NUM_ARCH_PARTS):
        if cls_counts[c] > 0:
            cls_w[c] = float(np.clip(math.sqrt(med / cls_counts[c]), 0.65, 3.0))
    print("Class weights (1..8):", {PART_NAMES[c]: round(float(cls_w[c]), 2) for c in range(1, NUM_ARCH_PARTS)}, flush=True)
    cls_w_t = torch.from_numpy(cls_w).to(device)

    # Load 4 real curated anchors for visual QA tracking
    anc_pos = np.load(os.path.join(ROOT, "data", "geo_latents_v3", "geo_anchor_rows.npy")).astype(np.int64).tolist()[:4]
    keep_idx_p = os.path.join(ROOT, "data", "v2_patch", "v2_keep_indices.npy")
    gt_anchors, _ = _load_anchor_gt_voxels(
        os.path.join(ROOT, "data", "curated_stage2_shards"),
        keep_idx_p,
        anc_pos, vocab,
    )

    cfg = PartNetConfig(in_channels=8, num_classes=NUM_ARCH_PARTS, base_ch=48, attn_layers=3, attn_heads=8)
    model = OuranosPartNet3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"OuranosPartNet3D initialized: {n_params:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.99))

    t0 = time.time()
    loss_acc = 0.0
    step_cnt = 0
    best_acc = 0.0

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= args.warmup_steps:
            lr = args.lr * (step / float(args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1.0, float(args.steps - args.warmup_steps))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = _sample_batch_gpu(trn_parts, args.batch_size, device)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)  # [B, 9, 64, 64, 64]
            # Evaluate Cross-Entropy strictly on occupied building voxels (ignore air = 0!)
            loss = F.cross_entropy(logits, y, weight=cls_w_t, ignore_index=0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _update_ema(ema_model, model, decay=0.995 if step > 200 else 0.98)

        loss_acc += float(loss.item())
        step_cnt += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            sps = (step * args.batch_size) / max(dt, 1e-3)
            print(f"[PartNet step {step:5d}/{args.steps}] loss={loss_acc/step_cnt:.4f} lr={lr:.2e} ({sps:.1f} builds/s, {dt:.0f}s)", flush=True)
            loss_acc = 0.0
            step_cnt = 0

        if step % args.qa_every == 0 or step == args.steps:
            val_acc, per_cls = _save_partnet_qa(ema_model, val_parts, gt_anchors, vocab, qa_dir, step, device)
            print(f"  [QA @ step {step}] Val Solid Part Acc = {val_acc:.2f}% | per-class: {per_cls}", flush=True)
            if val_acc >= best_acc:
                best_acc = val_acc
                torch.save({
                    "step": step, "cfg": cfg.to_dict(), "val_acc": val_acc,
                    "model": model.state_dict(), "ema_model": ema_model.state_dict(),
                }, os.path.join(args.output_dir, "partnet_best.pt"))

        if step % args.save_every == 0 or step == args.steps:
            ckpt = {
                "step": step, "cfg": cfg.to_dict(),
                "model": model.state_dict(), "ema_model": ema_model.state_dict(),
            }
            torch.save(ckpt, os.path.join(args.output_dir, f"partnet_step_{step:06d}.pt"))
            torch.save(ckpt, os.path.join(args.output_dir, "partnet_latest.pt"))

    print(f"DONE! Best Val Part Acc = {best_acc:.2f}% -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
