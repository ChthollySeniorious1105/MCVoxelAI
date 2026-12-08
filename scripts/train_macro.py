"""
Ouranos 4.0 — Phase 1 Level-1 Macro Blueprint DiT Trainer (`MacroBlueprintDiT2D`).

Trains on the extracted 64x64x8 giant-world architectural masterplans (`data/macro_blueprints/blueprints.npz`)
with full 8x dihedral symmetry (4 rotations x 2 flips) and bilingual SigLIP2 map-title/style conditioning!
Fast GPU training (800+ samples/s) saving 4-sample masterplan topo PNGs every 500 steps.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.models.macro_blueprint import MacroBlueprintDiT2D, MacroDiTConfig
from scripts.extract_macro_blueprints import render_macro_blueprint_rgb


class MacroBlueprintDataset(Dataset):
    def __init__(self, npz_path: str, siglips: Optional[np.ndarray] = None):
        z = np.load(npz_path, allow_pickle=True)
        self.maps = z["maps"].astype(np.float32)  # [N, 8, 64, 64]
        self.names = [str(x) for x in z["names"].tolist()]
        self.siglips = siglips.astype(np.float32) if siglips is not None else None
        # Normalize each channel cleanly to ~N(0, 1)
        self.mean = self.maps.mean(axis=(0, 2, 3), keepdims=True)
        self.std = np.maximum(self.maps.std(axis=(0, 2, 3), keepdims=True), 0.05)

    def __len__(self) -> int:
        return len(self.maps) * 8  # exact 8x dihedral symmetry!

    def __getitem__(self, idx: int):
        base = idx // 8
        aug = idx % 8
        rot_k = aug % 4
        flip = aug >= 4
        m = (self.maps[base] - self.mean[0]) / self.std[0]
        if flip:
            m = m[:, ::-1, :].copy()
        if rot_k:
            m = np.rot90(m, k=rot_k, axes=(1, 2)).copy()
        out = {"map": torch.from_numpy(m)}
        if self.siglips is not None:
            out["siglip"] = torch.from_numpy(self.siglips[base])
        return out


def _clean_map_caption(raw_name: str) -> str:
    stem = raw_name.split("::")[0]
    for ext in (".zip", ".litematic", ".schem", ".rar", ".7z"):
        stem = stem.replace(ext, "")
    stem = stem.replace("_", " ").replace("-", " ").strip()
    return f"Minecraft giant architectural masterplan world map: {stem}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Level-1 MacroBlueprintDiT2D on giant world masterplans")
    parser.add_argument("--blueprints", required=True, help="data/macro_blueprints/blueprints.npz")
    parser.add_argument("--output-dir", required=True, help="runs/ouranos4_macro")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--preview-every", type=int, default=500)
    parser.add_argument("--no-siglip", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    z = np.load(args.blueprints, allow_pickle=True)
    raw_names = [str(x) for x in z["names"].tolist()]
    sig_cache = os.path.join(os.path.dirname(args.blueprints), "macro_siglips.npy")
    siglips = None
    if not args.no_siglip:
        if os.path.exists(sig_cache) and len(np.load(sig_cache)) == len(raw_names):
            siglips = np.load(sig_cache)
        else:
            try:
                from mcvoxel.conditioner import MultimodalConditioner
                ce = MultimodalConditioner(device=device)
                caps = [_clean_map_caption(nm) for nm in raw_names]
                vecs = []
                for s0 in range(0, len(caps), 64):
                    vecs.append(ce.encode_siglip_text(caps[s0:s0 + 64]).cpu().numpy())
                siglips = np.concatenate(vecs, axis=0).astype(np.float16)
                np.save(sig_cache, siglips)
                del ce
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"Encoded {len(siglips)} bilingual SigLIP2 macro captions -> {sig_cache}")
            except Exception as e:
                print(f"SigLIP2 encoding skipped ({e}), training unconditional MacroBlueprintDiT2D.")

    ds = MacroBlueprintDataset(args.blueprints, siglips=siglips)
    loader = DataLoader(ds, batch_size=min(args.batch_size, max(4, len(ds))), shuffle=True, drop_last=True)

    cfg = MacroDiTConfig(map_size=64, in_channels=8, patch_size=2, hidden_dim=384, depth=8, num_heads=6, ctx_dim=768)
    model = MacroBlueprintDiT2D(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"MacroBlueprintDiT2D initialized: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params | samples={len(ds.maps)} (x8={len(ds)})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    data_iter = iter(loader)
    t0 = time.time()
    loss_acc = 0.0
    n_acc = 0

    for step in range(1, args.steps + 1):
        prog = step / max(1, args.steps)
        lr = 2e-5 + 0.5 * (args.lr - 2e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        x0 = batch["map"].to(device, non_blocking=True)
        sig = batch["siglip"].to(device, non_blocking=True) if "siglip" in batch else None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model.compute_loss(x0, siglip=sig)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.995, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.data.mul_(d).add_(p.data, alpha=1.0 - d)
        loss_acc += loss.item()
        n_acc += 1

        if step % 100 == 0 or step == 1 or step == args.steps:
            sps = (n_acc * loader.batch_size) / max(time.time() - t0, 1e-3)
            print(f"[MacroDiT step {step:4d}/{args.steps}] loss={loss_acc/n_acc:.4f} lr={lr:.2e} | {sps:.0f} samples/s")
            loss_acc, n_acc, t0 = 0.0, 0, time.time()

        if step % args.preview_every == 0 or step == args.steps:
            ema.eval()
            sig_anc = torch.from_numpy(siglips[:4].astype(np.float32)).to(device) if siglips is not None else None
            samp = ema.sample(4, steps=32, cfg_scale=3.0, siglip=sig_anc, device=device, seed=42).cpu().numpy()
            samp = samp * ds.std + ds.mean
            tile = 192
            strip = Image.new("RGB", (tile * 4, tile * 2), (12, 14, 18))
            for i in range(4):
                strip.paste(render_macro_blueprint_rgb(ds.maps[i], size=tile), (i * tile, 0))
                strip.paste(render_macro_blueprint_rgb(samp[i], size=tile), (i * tile, tile))
            strip.save(os.path.join(args.output_dir, f"macro_step_{step:05d}.png"))

    ckpt = {
        "step": args.steps,
        "cfg": cfg.to_dict(),
        "model": model.state_dict(),
        "ema_model": ema.state_dict(),
        "mean": ds.mean.tolist(),
        "std": ds.std.tolist(),
    }
    torch.save(ckpt, os.path.join(args.output_dir, "macro_latest.pt"))
    print(f"Saved Level-1 MacroBlueprintDiT2D -> {os.path.join(args.output_dir, 'macro_latest.pt')}")


if __name__ == "__main__":
    main()
