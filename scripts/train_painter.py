"""
Ouranos 3.0 — Stage B Trainer: MaskGIT-3D Conditional Architectural Material Painter (VoxelPainter3D).

Reuses filtered V2 builds (from `curated_stage2_shards` + `v2_keep_indices.npy`)
aligned 1-to-1 with our pre-computed view-aligned DINOv2 (rotations 0 & 2) + Qwen2.5-VL bilingual SigLIP2!
Every 500 steps paints the 4 curated anchor white-models from scratch in 12 MaskGIT steps and saves:
  [GT Build] | [White-Model Input] | [Stage B Painted (Text+Img)] | [Stage B Painted (Text-Only)]!
"""

from __future__ import annotations

import argparse
import copy
import glob
import io
import math
import os
import sys
import tarfile
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB, NUM_GEOM_STATES
from mcvoxel.dataset import apply_dihedral_augment, inflate_sparse_to_dense
from mcvoxel.models.painter3d import VoxelPainter3D, PainterConfig
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


class AlignedPainterDataset(Dataset):
    """
    1-to-1 aligned dataset for Stage B VoxelPainter3D:
      - Base builds x 2 view-aligned rotations rot_k in {0, 2}
      - Exact view-aligned DINOv2 [37, 768] + Qwen2.5-VL bilingual SigLIP2 [768]
      - Cached compactly in RAM (~2.5 GB sparse bytes + ~2.7 GB fp16 dinos/siglips) for zero I/O bottleneck!
    """

    def __init__(
        self,
        data_dir: str,
        v1_latent_dir: str,
        keep_indices_path: str,
        siglips_patch_path: str,
        anchor_rows_path: Optional[str] = None,
        vocab: BlockVocab = DEFAULT_VOCAB,
    ):
        self.vocab = vocab
        keep = np.load(keep_indices_path).astype(np.int64)
        assert np.array_equal(keep[0::2] + 1, keep[1::2]) and np.all(keep[0::2] % 2 == 0)
        keep_base_set = set((keep[0::2] // 2).tolist())
        n_rows = len(keep)

        # Load exact aligned dinos & bilingual siglips
        v1_files = sorted(glob.glob(os.path.join(v1_latent_dir, "latents_*.npz")))
        self.dinos = np.concatenate([np.load(f)["dinos"] for f in v1_files], axis=0)[keep]
        self.siglips = np.load(siglips_patch_path)["siglips"]
        assert len(self.dinos) == n_rows and len(self.siglips) == n_rows

        # Stream curated_stage2_shards in exact deterministic order matching encode_latents.py
        self.base_bytes: List[bytes] = []
        tar_paths = sorted(glob.glob(os.path.join(data_dir, "*.tar")))
        base_idx = 0
        for tp in tar_paths:
            with tarfile.open(tp, "r") as tf:
                for m in tf.getmembers():
                    if not (m.isfile() and m.name.endswith(".npz")):
                        continue
                    cur = base_idx
                    base_idx += 1
                    if cur in keep_base_set:
                        fobj = tf.extractfile(m)
                        if fobj is not None:
                            self.base_bytes.append(fobj.read())
        assert len(self.base_bytes) * 2 == n_rows, f"Mismatch: {len(self.base_bytes)}*2 != {n_rows}"

        # Curated 4 anchor positions inside this 47,258-row table
        self.anchor_pos: List[int] = [0, 2, 4, 6]
        if anchor_rows_path and os.path.exists(anchor_rows_path):
            arows = np.load(anchor_rows_path).astype(np.int64)
            r2p = {int(r): i for i, r in enumerate(keep)}
            pos = [r2p[int(r)] for r in arows if int(r) in r2p]
            if pos:
                self.anchor_pos = pos

    def __len__(self) -> int:
        return len(self.base_bytes) * 2

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base_i = idx // 2
        rot_k = 0 if (idx % 2 == 0) else 2
        with np.load(io.BytesIO(self.base_bytes[base_i])) as z:
            coords = z["coords"].astype(np.int32)
            bids = np.clip(z["block_ids"].astype(np.int32), 0, self.vocab.size - 1)
            states = z["geom_states"].astype(np.uint8)
        c_aug, s_aug = apply_dihedral_augment(coords, states, rot_k, False)
        bg, sg = inflate_sparse_to_dense(c_aug, bids, s_aug)
        return {
            "block_ids": torch.from_numpy(bg),
            "geom_states": torch.from_numpy(sg),
            "siglip": torch.from_numpy(self.siglips[idx].astype(np.float32)),
            "dino": torch.from_numpy(self.dinos[idx].astype(np.float32)),
        }


@torch.no_grad()
def _save_painter_preview(
    model: VoxelPainter3D,
    ds: AlignedPainterDataset,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    items = [ds[p] for p in ds.anchor_pos[:4]]
    n = len(items)
    gt_b = torch.stack([it["block_ids"] for it in items], dim=0).to(device)
    sig = torch.stack([it["siglip"] for it in items], dim=0).to(device)
    din = torch.stack([it["dino"] for it in items], dim=0).to(device)
    occ = gt_b > 0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        # Quick 0.1s conditioning responsiveness probe at 100%-masked Step-1 regime
        mb_all = torch.where(occ, torch.full_like(gt_b, model.mask_block_id), torch.zeros_like(gt_b))
        ms_all = torch.where(occ, torch.full_like(gt_b, model.mask_state_id), torch.zeros_like(gt_b))
        r1 = torch.ones((n,), device=device)
        fu = model.forward_features(occ, mb_all, ms_all, r1, force_drop_cond=True)
        fc = model.forward_features(occ, mb_all, ms_all, r1, siglip=sig, dino=din)
        fs = model.forward_features(occ, mb_all, ms_all, r1, siglip=sig, dino=None)
        fd = model.forward_features(occ, mb_all, ms_all, r1, siglip=None, dino=din)
        lu = model.block_head(fu.permute(0, 2, 3, 4, 1)[occ])[:, 1:].float()
        lc = model.block_head(fc.permute(0, 2, 3, 4, 1)[occ])[:, 1:].float()
        ls = model.block_head(fs.permute(0, 2, 3, 4, 1)[occ])[:, 1:].float()
        ld = model.block_head(fd.permute(0, 2, 3, 4, 1)[occ])[:, 1:].float()
        dl_all = (lc - lu).pow(2).mean().sqrt().item()
        dl_txt = (ls - lu).pow(2).mean().sqrt().item()
        dl_din = (ld - lu).pow(2).mean().sqrt().item()

        pb_hyb, ps_hyb = model.paint(occ, steps=12, cfg_scale=2.0, temperature=0.35, top_k=6, siglip=sig, dino=din, seed=42)
        pb_txt, _ = model.paint(occ, steps=12, cfg_scale=2.0, temperature=0.35, top_k=6, siglip=sig, dino=None, seed=42)

    u_gt = [len(np.unique(gt_b[i].cpu().numpy())) for i in range(n)]
    u_hyb = [len(np.unique(pb_hyb[i].cpu().numpy())) for i in range(n)]
    u_txt = [len(np.unique(pb_txt[i].cpu().numpy())) for i in range(n)]
    print(f"  [Painter QA @ step {step}] ||l_all-l_u||={dl_all:.3f} ||l_txt-l_u||={dl_txt:.3f} ||l_dino-l_u||={dl_din:.3f} | uniq GT={u_gt} | Hybrid={u_hyb} | TextOnly={u_txt}")

    rows = []
    for label, tens in [("GT", gt_b), ("Paint(Txt+Img)", pb_hyb), ("Paint(TxtOnly)", pb_txt)]:
        r_imgs = []
        for i in range(n):
            b_np = tens[i].cpu().numpy().astype(np.uint16)
            r_imgs.append(render_4view_preview(b_np, vocab, tile_size=144, title=f"s{step} {label} #{i}"))
            if label == "Paint(Txt+Img)" and i == 0:
                export_sponge_schem_v3(
                    b_np, ps_hyb[i].cpu().numpy().astype(np.uint8),
                    os.path.join(out_dir, f"paint_step_{step:07d}.schem"),
                    vocab=vocab, postprocess=True,
                )
        strip = Image.new("RGB", (r_imgs[0].width * n, r_imgs[0].height))
        for i, im in enumerate(r_imgs):
            strip.paste(im, (i * r_imgs[0].width, 0))
        rows.append(strip)

    grid = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)))
    for r, rim in enumerate(rows):
        grid.paste(rim, (0, r * rows[0].height))
    grid.save(os.path.join(out_dir, f"paint_step_{step:07d}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage B VoxelPainter3D (MaskGIT-3D Material Painter)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--v1-latent-dir", required=True)
    parser.add_argument("--keep-indices", required=True)
    parser.add_argument("--siglips-patch", required=True)
    parser.add_argument("--anchor-rows", type=str, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--cross-lr-mult", type=float, default=2.5, help="LR multiplier on Cross-Attn & FiLM conditioning to wake colors fast")
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=400)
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

    ds = AlignedPainterDataset(
        args.data_dir, args.v1_latent_dir, args.keep_indices, args.siglips_patch,
        anchor_rows_path=args.anchor_rows, vocab=vocab,
    )
    print(f"Loaded {len(ds)} aligned multimodal builds for Stage B VoxelPainter3D | anchors={ds.anchor_pos}")

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True,
    )

    cfg = PainterConfig(vocab_size=vocab.size, num_geom_states=NUM_GEOM_STATES)
    model = VoxelPainter3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"VoxelPainter3D initialized: {n_p:.2f}M params | channels={cfg.channels} | device={device}")

    COND_KW = ("xattn", "cross_", "norm_cross", "siglip_", "dino_", "null_ctx", "text_seq_", "film")
    c_params, b_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(kw in name for kw in COND_KW):
            c_params.append(p)
        else:
            b_params.append(p)
    param_groups = [
        {"params": b_params, "lr": args.lr, "lr_mult": 1.0},
        {"params": c_params, "lr": args.lr * args.cross_lr_mult, "lr_mult": float(args.cross_lr_mult)},
    ]
    print(f"Painter optimizer split: conv={sum(p.numel() for p in b_params)/1e6:.1f}M (1.0x LR), xattn/film={sum(p.numel() for p in c_params)/1e6:.1f}M ({args.cross_lr_mult:.1f}x LR)")
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    resume_path = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "painter_latest.pt")
        resume_path = latest if os.path.exists(latest) else None
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        if len(ckpt["optimizer"]["param_groups"]) == len(optimizer.param_groups):
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            print("Note: Painter optimizer split changed -> fresh AdamW moments while preserving weights!")
        start_step = int(ckpt["step"])
        del ckpt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Resumed VoxelPainter3D from {resume_path} at step {start_step}")

    def _lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    running = {k: 0.0 for k in ("loss", "blk_loss", "st_loss", "blk_acc", "st_acc")}
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        lr = _lr_at(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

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
            sig = batch["siglip"].to(device, non_blocking=True)
            din = batch["dino"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, md = model.compute_loss(bids, sts, siglip=sig, dino=din)
                (loss / args.grad_accum).backward()
            for k in step_m:
                step_m[k] += md[k] / args.grad_accum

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
                f"[Painter step {step:5d}/{args.steps}] "
                f"loss={avg['loss']:.4f} (blk={avg['blk_loss']:.3f} st={avg['st_loss']:.3f}) | "
                f"BlkAcc={avg['blk_acc']:.3f} StAcc={avg['st_acc']:.3f} | gnorm={gnorm:.2f} lr={lr:.2e} | {sps:.1f} samples/s"
            )
            running = {k: 0.0 for k in running}
            log_n = 0
            t_log = time.time()

        if step % args.preview_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _save_painter_preview(ema_model, ds, vocab, os.path.join(args.output_dir, "previews"), step, device)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "painter_latest.pt")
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
            if step % (args.save_every * 5) == 0 or step == args.steps:
                torch.save(payload, os.path.join(args.output_dir, f"painter_step_{step:07d}.pt"))

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
    print("Stage B VoxelPainter3D training complete!")


if __name__ == "__main__":
    main()
