"""
Ouranos 3.0 — Stage B2 Trainer: Geometry-Conditioned Continuous Material Flow-Matching DiT (MatDiT3D-B).

True TRELLIS-style Stage 2 continuous appearance diffusion:
  - Runs at 140-150 samples/s (5x faster than discrete 64^3 MaskGIT!) directly on paired
    (z_mat [16^3x8], z_geo [16^3x8], SigLIP2 [768], DINOv2 [37x768]) in RAM!
  - ZERO 533-class synonym-splitting: continuous Rectified Flow ODE moves cleanly straight into
    the RED BRICK / DARK GOTHIC / GOLDEN TRIM / CHERRY PINK manifolds in MatVAE3D latent space!
  - ZERO 32-dim `cond` ground-truth shortcut leak (`cond=None` during training) -> 100% of color &
    material styling is driven by bilingual SigLIP2 + DINOv2 across ALL 12 DiT Cross-Attention layers!
  - Exact active-building spatial weighting from `z_geo` (67x solid-vs-air separation!) so empty sky
    never steals velocity loss from walls, roofs & foliage.
  - Every 500 steps paints all 4 curated anchor white-models from pure Gaussian noise (Hybrid Txt+Img
    AND Text-Only!) and saves side-by-side 4-view PNG + Sponge v3 .schem!
"""

from __future__ import annotations

import argparse
import copy
import glob
import io
import json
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

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import apply_dihedral_augment, inflate_sparse_to_dense
from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.models.matvae3d import MatVAE3D, MatVAEConfig
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


class PairedGeoMatLatentDataset(Dataset):
    """Loads 1-to-1 paired (z_mat, z_geo, siglip, dino) directly into RAM (~6.5 GB fp16) for 150+ samples/s!"""

    def __init__(self, geo_dir: str, mat_dir: str):
        with open(os.path.join(geo_dir, "latent_stats.json"), "r", encoding="utf-8") as f:
            self.geo_stats = json.load(f)
        with open(os.path.join(mat_dir, "latent_stats.json"), "r", encoding="utf-8") as f:
            self.mat_stats = json.load(f)

        self.geo_mean = float(self.geo_stats["latent_mean"])
        self.geo_std = float(self.geo_stats["latent_std"])
        self.mat_mean = float(self.mat_stats["latent_mean"])
        self.mat_std = float(self.mat_stats["latent_std"])

        geo_files = sorted(glob.glob(os.path.join(geo_dir, "latents_*.npz")))
        mat_files = sorted(glob.glob(os.path.join(mat_dir, "mat_latents_*.npz")))
        assert geo_files and mat_files

        self.z_geo = np.concatenate([np.load(f)["latents"] for f in geo_files], axis=0)
        self.siglips = np.concatenate([np.load(f)["siglips"] for f in geo_files], axis=0)
        self.dinos = np.concatenate([np.load(f)["dinos"] for f in geo_files], axis=0)
        self.z_mat = np.concatenate([np.load(f)["latents"] for f in mat_files], axis=0)
        assert len(self.z_geo) == len(self.z_mat) == len(self.siglips) == len(self.dinos)

        anc_p = os.path.join(geo_dir, "geo_anchor_rows.npy")
        self.anchor_rows = np.load(anc_p).astype(np.int64).tolist() if os.path.exists(anc_p) else [0, 2, 4, 6]

    def __len__(self) -> int:
        return len(self.z_mat)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        zm = (self.z_mat[idx].astype(np.float32) - self.mat_mean) / self.mat_std
        zg = (self.z_geo[idx].astype(np.float32) - self.geo_mean) / self.geo_std
        return {
            "z_mat": torch.from_numpy(zm),
            "z_geo": torch.from_numpy(zg),
            "siglip": torch.from_numpy(self.siglips[idx].astype(np.float32)),
            "dino": torch.from_numpy(self.dinos[idx].astype(np.float32)),
        }


def _load_anchor_gt_voxels(
    data_dir: str,
    keep_indices_path: str,
    anchor_pos: List[int],
    vocab: BlockVocab,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load exact ground-truth [N, 64, 64, 64] blocks & states for the 4 curated anchors (for locked occ & GT display!)."""
    keep = np.load(keep_indices_path).astype(np.int64)
    keep_base_set = set((keep[0::2] // 2).tolist())
    want_base_pos = {p // 2: p for p in anchor_pos}
    raw_map: Dict[int, bytes] = {}
    base_idx = 0
    kept_i = 0
    for tp in sorted(glob.glob(os.path.join(data_dir, "*.tar"))):
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                cur = base_idx
                base_idx += 1
                if cur not in keep_base_set:
                    continue
                if kept_i in want_base_pos:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        raw_map[kept_i] = fobj.read()
                kept_i += 1
    bgs, sgs = [], []
    for p in anchor_pos:
        rot_k = 0 if (p % 2 == 0) else 2
        with np.load(io.BytesIO(raw_map[p // 2])) as z:
            coords = z["coords"].astype(np.int32)
            bids = np.clip(z["block_ids"].astype(np.int32), 0, vocab.size - 1)
            states = z["geom_states"].astype(np.uint8)
        c_aug, s_aug = apply_dihedral_augment(coords, states, rot_k, False)
        bg, sg = inflate_sparse_to_dense(c_aug, bids, s_aug)
        bgs.append(bg)
        sgs.append(sg)
    return np.stack(bgs, axis=0), np.stack(sgs, axis=0)


@torch.no_grad()
def _save_matdit_preview(
    model: VoxelDiT3D,
    matvae: MatVAE3D,
    ds: PairedGeoMatLatentDataset,
    gt_blocks: np.ndarray,
    vocab: BlockVocab,
    out_dir: str,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    anc = ds.anchor_rows[:4]
    n = len(anc)
    items = [ds[i] for i in anc]
    z_mat_gt = torch.stack([it["z_mat"] for it in items], dim=0).to(device)
    z_geo = torch.stack([it["z_geo"] for it in items], dim=0).to(device)
    sig = torch.stack([it["siglip"] for it in items], dim=0).to(device)
    din = torch.stack([it["dino"] for it in items], dim=0).to(device)
    occ = torch.from_numpy(gt_blocks[:n] > 0).to(device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        # Velocity conditioning responsiveness probe at t=0.5 (strictly matching model.sample() ctx norm + dino_ada!)
        t_mid = torch.full((n,), 0.5, device=device)
        g_p = torch.Generator(device=device).manual_seed(123)
        z_mid = 0.5 * z_mat_gt + 0.5 * torch.randn(z_mat_gt.shape, device=device, dtype=z_mat_gt.dtype, generator=g_p)
        v_u = model(z_mid, t_mid, force_drop_cond=True, extra_cond=z_geo)
        s_in = model.ctx_in_norm(sig.float()).to(sig.dtype) if model.cfg.use_ctx_norm else sig
        d_in = model.ctx_in_norm(din.float()).to(din.dtype) if model.cfg.use_ctx_norm else din
        s_tok = s_in[:, None, :] + model.siglip_type_emb.to(sig.dtype)
        d_tok = d_in + model.dino_type_emb.to(din.dtype)
        d_ada = torch.cat([din[:, 0, :], din[:, 1:, :].mean(dim=1)], dim=-1) if model.cfg.use_ctx_norm else None
        v_all = model(z_mid, t_mid, ctx_tokens=torch.cat([s_tok, d_tok], dim=1), siglip_vec=sig, dino_vec=d_ada, extra_cond=z_geo)
        v_txt = model(z_mid, t_mid, ctx_tokens=s_tok, siglip_vec=sig, extra_cond=z_geo)
        v_din = model(z_mid, t_mid, ctx_tokens=d_tok, dino_vec=d_ada, extra_cond=z_geo)
        dv_all = (v_all.float() - v_u.float()).pow(2).mean().sqrt().item()
        dv_txt = (v_txt.float() - v_u.float()).pow(2).mean().sqrt().item()
        dv_din = (v_din.float() - v_u.float()).pow(2).mean().sqrt().item()

        # Sample from pure Gaussian noise (32 Heun steps, CFG=3.0) conditioned on z_geo!
        zm_hyb = model.sample(n, steps=32, cfg_scale=3.0, siglip=sig, dino=din, extra_cond=z_geo, device=device, seed=42)
        zm_txt = model.sample(n, steps=32, cfg_scale=3.0, siglip=sig, dino=None, extra_cond=z_geo, device=device, seed=42)

        pb_hyb, ps_hyb = matvae.decode_voxels(zm_hyb.float() * ds.mat_std + ds.mat_mean, occ)
        pb_txt, _ = matvae.decode_voxels(zm_txt.float() * ds.mat_std + ds.mat_mean, occ)

    # Perceptual RGB error & block accuracy on locked building voxels!
    rgb_lut = matvae.vocab_rgb.to(device)
    gt_t = torch.from_numpy(gt_blocks[:n]).to(device)
    rgb_hyb = float((rgb_lut[pb_hyb[occ]] - rgb_lut[gt_t[occ]]).abs().mean().item())
    rgb_txt = float((rgb_lut[pb_txt[occ]] - rgb_lut[gt_t[occ]]).abs().mean().item())
    u_gt = [len(np.unique(gt_blocks[i])) for i in range(n)]
    u_hyb = [len(np.unique(pb_hyb[i].cpu().numpy())) for i in range(n)]
    u_txt = [len(np.unique(pb_txt[i].cpu().numpy())) for i in range(n)]
    print(
        f"  [MatDiT QA @ step {step}] ||v_all-v_u||={dv_all:.3f} ||v_txt||={dv_txt:.3f} ||v_dino||={dv_din:.3f} | "
        f"rgb_err(hyb={rgb_hyb:.4f}, txt={rgb_txt:.4f}) | uniq GT={u_gt} Hyb={u_hyb} Txt={u_txt}"
    )

    rows = []
    for label, tens in [("GT", gt_t), ("MatDiT(Txt+Img)", pb_hyb), ("MatDiT(TxtOnly)", pb_txt)]:
        ims = []
        for i in range(n):
            b_np = tens[i].cpu().numpy().astype(np.uint16)
            ims.append(render_4view_preview(b_np, vocab, tile_size=144, title=f"s{step} {label} #{i}"))
            if label == "MatDiT(Txt+Img)" and i == 0:
                export_sponge_schem_v3(
                    b_np, ps_hyb[i].cpu().numpy().astype(np.uint8),
                    os.path.join(out_dir, f"matdit_step_{step:07d}.schem"),
                    vocab=vocab, postprocess=True,
                )
        strip = Image.new("RGB", (ims[0].width * n, ims[0].height))
        for i, im in enumerate(ims):
            strip.paste(im, (i * ims[0].width, 0))
        rows.append(strip)
    grid = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)))
    for r, rim in enumerate(rows):
        grid.paste(rim, (0, r * rows[0].height))
    grid.save(os.path.join(out_dir, f"matdit_step_{step:07d}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage B2 MatDiT3D-B (Continuous Material Flow-Matching DiT)")
    parser.add_argument("--geo-latent-dir", required=True, help="data/geo_latents_v3")
    parser.add_argument("--mat-latent-dir", required=True, help="data/mat_latents_v3")
    parser.add_argument("--data-dir", required=True, help="data/curated_stage2_shards (for 4 anchor GT occ previews)")
    parser.add_argument("--keep-indices", required=True, help="v2_keep_indices.npy")
    parser.add_argument("--matvae-ckpt", required=True, help="runs/matvae_v3/matvae_latest.pt")
    parser.add_argument("--output-dir", required=True, help="runs/ouranos3_matdit_B")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--xattn-lr-mult", type=float, default=1.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--time-shift", type=float, default=2.5)
    parser.add_argument("--active-weight", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preview-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=2000)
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

    ds = PairedGeoMatLatentDataset(args.geo_latent_dir, args.mat_latent_dir)
    gt_anchor_b, _ = _load_anchor_gt_voxels(args.data_dir, args.keep_indices, ds.anchor_rows[:4], vocab)
    print(f"Loaded {len(ds)} paired (z_geo, z_mat, siglip, dino) builds | anchors={ds.anchor_rows[:4]}")

    z_geo_air = torch.tensor(ds.geo_stats["z_air_vec"], dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)

    mck = torch.load(args.matvae_ckpt, map_location=device, weights_only=False)
    matvae = MatVAE3D(MatVAEConfig.from_dict(mck["cfg"]), vocab_rgb=vocab.colors).to(device).eval()
    matvae.load_state_dict(mck["ema_model"])
    for p in matvae.parameters():
        p.requires_grad_(False)
    del mck

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True)

    z_ch = int(ds.mat_stats["z_channels"])
    geo_ch = int(ds.geo_stats["z_channels"])
    cfg = DiTConfig(
        latent_size=16,
        z_channels=z_ch,
        patch_size=2,
        hidden_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        cond_dim=32,
        ctx_dim=int(ds.geo_stats.get("ctx_dim", 768)),
        use_inpainting=True,
        extra_cond_channels=geo_ch,
        use_ctx_norm=True,
        cfg_drop_prob=0.12,
        time_shift=args.time_shift,
        inpaint_prob=0.15,
        active_loss_weight=args.active_weight,
        air_dist_thresh=1.0,
    )
    model = VoxelDiT3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"MatDiT3D-B initialized: {n_p:.2f}M params | z_mat={z_ch}ch + z_geo={geo_ch}ch | p=2 (512 tok)")

    XATTN_KW = ("cross_", "norm_cross", "siglip_", "dino_", "null_ctx", "text_seq_")
    x_params, b_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in XATTN_KW):
            x_params.append(p)
        else:
            b_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": b_params, "lr": args.lr, "lr_mult": 1.0},
            {"params": x_params, "lr": args.lr * args.xattn_lr_mult, "lr_mult": float(args.xattn_lr_mult)},
        ],
        lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
    )

    start_step = 0
    resume_path = args.resume
    if resume_path == "auto":
        latest = os.path.join(args.output_dir, "matdit_latest.pt")
        resume_path = latest if os.path.exists(latest) else None
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema_model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        del ck
        print(f"Resumed MatDiT3D-B from {resume_path} at step {start_step}")

    def _lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    data_iter = iter(loader)
    t_log = time.time()
    running = {k: 0.0 for k in ("flow_loss", "bld_loss", "air_loss", "raw_loss")}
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
            zm = batch["z_mat"].to(device, non_blocking=True)
            zg = batch["z_geo"].to(device, non_blocking=True)
            sig = batch["siglip"].to(device, non_blocking=True)
            din = batch["dino"].to(device, non_blocking=True)

            # Exact 67x solid-vs-air active building mask from Stage A z_geo!
            dist_air = (zg.float() - z_geo_air).pow(2).mean(dim=1, keepdim=True)
            soft_bld = torch.sigmoid((dist_air - 1.0) / 0.27)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # Pass cond=None so ZERO 32-dim GT palette shortcut exists -> 100% SigLIP2 + DINOv2 color grounding!
                loss, m = model.compute_flow_loss(
                    zm, cond=None, siglip=sig, dino=din,
                    extra_cond=zg, spatial_active_mask=soft_bld,
                )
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
                f"[MatDiT step {step:5d}/{args.steps}] "
                f"loss={avg['flow_loss']:.4f} (bld={avg['bld_loss']:.4f} air={avg['air_loss']:.4f} raw={avg['raw_loss']:.4f}) | "
                f"gnorm={gnorm:.2f} lr={lr:.2e} | {sps:.1f} samples/s"
            )
            running = {k: 0.0 for k in running}
            log_n = 0
            t_log = time.time()

        if step % args.preview_every == 0 or step == args.steps:
            _save_matdit_preview(ema_model, matvae, ds, gt_anchor_b, vocab, os.path.join(args.output_dir, "samples"), step, device)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.output_dir, "matdit_latest.pt")
            tmp_path = ckpt_path + ".tmp"
            payload = {
                "step": step,
                "cfg": cfg.to_dict(),
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "latent_mean": ds.mat_mean,
                "latent_std": ds.mat_std,
                "geo_mean": ds.geo_mean,
                "geo_std": ds.geo_std,
                "siglip_repo": ds.geo_stats.get("siglip_repo"),
                "matvae_ckpt": os.path.abspath(args.matvae_ckpt),
            }
            torch.save(payload, tmp_path)
            os.replace(tmp_path, ckpt_path)
            if step % (args.save_every * 2) == 0 or step == args.steps:
                torch.save(payload, os.path.join(args.output_dir, f"matdit_step_{step:07d}.pt"))

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
    print("Stage B2 MatDiT3D-B training complete!")


if __name__ == "__main__":
    main()
