"""
V3.5 Native 96^3 Latent + Multimodal Pre-Encoder.

Uses the ALREADY-TRAINED Stage 1 fully-convolutional `VoxelVAE3D` (zero VAE retraining needed!)
to encode `data/v3_96_shards` (96x96x96 whole castles, courtyards, palaces) into:
  - VAE latents: float16 [16, 24, 24, 24] (3.38x volume of 64^3 -> 1,728 3D DiT tokens!)
  - 32-dim architectural material descriptor
  - View-aligned DINOv2 [37, 768] + SigLIP2 [768] (fused with V3 spatial captions if available!)

Reuses V1/V2 `latent_mean` & `latent_std` stats seamlessly so V2/V3.0 weights warm-start cleanly!
Usage:
  python scripts/encode_v3_96.py --rotations 2 --batch-size 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import apply_dihedral_augment, compute_condition_vector, inflate_sparse_to_dense
from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
from mcvoxel.exporter import _render_single_iso_view
from mcvoxel.conditioner import CTX_DIM, MultimodalConditioner, augment_render_for_domain_bridge, extract_clean_caption

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROP_S = 96


def _iter_96_samples(data_dir: str, max_samples: Optional[int] = None):
    mpath = os.path.join(data_dir, "manifest.jsonl")
    manifest: Dict[str, Dict[str, object]] = {}
    if os.path.exists(mpath):
        with open(mpath, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                manifest[f"sample_{int(rec['id']):07d}.npz"] = rec

    tar_paths = sorted(glob.glob(os.path.join(data_dir, "*.tar")))
    idx = 0
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with np.load(io.BytesIO(fobj.read())) as z:
                    yield idx, z["coords"].copy(), z["block_ids"].copy(), z["geom_states"].copy(), manifest.get(m.name, {})
                idx += 1
                if max_samples is not None and idx >= max_samples:
                    return


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode V3 96^3 shards into 24^3x16 latents + DINOv2 + SigLIP2.")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "v3_96_shards"))
    parser.add_argument("--vae-ckpt", default=os.path.join(ROOT, "runs", "vae_v1", "vae_latest.pt"))
    parser.add_argument("--captions-jsonl", default=os.path.join(ROOT, "data", "v3_96_spatial_captions.jsonl"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "data", "latents_v3_96"))
    parser.add_argument("--batch-size", type=int, default=4, help="Lean batch size for 96^3 3D Conv on 32GB 5090")
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--rotations", type=int, default=2, choices=[1, 2, 4])
    parser.add_argument("--render-threads", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and os.name == "nt":
        torch.cuda.set_per_process_memory_fraction(0.80)

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    vocab = BlockVocab.load(vocab_path) if os.path.exists(vocab_path) else DEFAULT_VOCAB
    vocab.save(os.path.join(args.output_dir, "vocab.json"))

    captions: Dict[int, str] = {}
    if args.captions_jsonl and os.path.exists(args.captions_jsonl):
        with open(args.captions_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    captions[int(r["base_idx"])] = str(r["caption"])
                except Exception:
                    continue
        print(f"Loaded {len(captions)} V3 spatial captions from {args.captions_jsonl}")

    ckpt = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
    cfg = VAEConfig.from_dict(ckpt["cfg"])
    vae = VoxelVAE3D(cfg).to(device).eval()
    vae.load_state_dict(ckpt["ema_model"])
    del ckpt
    print(f"Loaded fully-convolutional Stage 1 VAE (96^3 -> 24^3x{cfg.z_channels})")

    conditioner = MultimodalConditioner(device=device, dtype=torch.bfloat16)
    rot_list = [0] if args.rotations == 1 else ([0, 2] if args.rotations == 2 else [0, 1, 2, 3])

    buf_z, buf_c, buf_d, buf_s = [], [], [], []
    batch_b, batch_s, batch_c, batch_imgs, batch_caps = [], [], [], [], []
    shard_idx = 0
    total_encoded = 0
    sum_z, sum_z2, count_el = 0.0, 0.0, 0

    def _flush_batch():
        nonlocal sum_z, sum_z2, count_el, total_encoded
        if not batch_b:
            return
        tb = torch.from_numpy(np.stack(batch_b, axis=0)).to(device)
        ts = torch.from_numpy(np.stack(batch_s, axis=0)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            mu, _ = vae.encode(tb, ts)  # [B, 16, 24, 24, 24]
        mu_f32 = mu.float().cpu().numpy()
        sum_z += float(mu_f32.sum())
        sum_z2 += float((mu_f32 ** 2).sum())
        count_el += int(mu_f32.size)
        buf_z.append(mu_f32.astype(np.float16))
        buf_c.append(np.stack(batch_c, axis=0).astype(np.float32))

        dino_toks = conditioner.encode_dino(batch_imgs)
        sig_img = conditioner.encode_siglip_image(batch_imgs)
        valid_idx = [i for i, cap in enumerate(batch_caps) if cap]
        if valid_idx:
            sig_txt = conditioner.encode_siglip_text([batch_caps[i] for i in valid_idx])
            for j, bi in enumerate(valid_idx):
                sig_img[bi] = F.normalize(0.65 * sig_txt[j] + 0.35 * sig_img[bi], dim=-1)
        buf_d.append(dino_toks.cpu().numpy().astype(np.float16))
        buf_s.append(sig_img.cpu().numpy().astype(np.float16))

        total_encoded += len(batch_b)
        batch_b.clear(); batch_s.clear(); batch_c.clear(); batch_imgs.clear(); batch_caps.clear()

    def _flush_shard():
        nonlocal shard_idx
        if not buf_z:
            return
        out_p = os.path.join(args.output_dir, f"latents_{shard_idx:04d}.npz")
        np.savez(
            out_p,
            latents=np.concatenate(buf_z, axis=0),
            conds=np.concatenate(buf_c, axis=0),
            dinos=np.concatenate(buf_d, axis=0),
            siglips=np.concatenate(buf_s, axis=0),
        )
        shard_idx += 1
        buf_z.clear(); buf_c.clear(); buf_d.clear(); buf_s.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _prep_one(tup):
        base_idx, coords, bids, states, meta = tup
        local_rng = np.random.default_rng(42 + base_idx)
        bids_i = np.clip(bids.astype(np.int32), 0, vocab.size - 1)
        cap = captions.get(base_idx) or extract_clean_caption(meta)
        rows = []
        for rk in rot_list:
            ca, sa = apply_dihedral_augment(coords.astype(np.int32), states.astype(np.uint8), rk, False, size=CROP_S)
            cond = compute_condition_vector(ca, bids_i, vocab, crop_size=CROP_S)
            bg, sg = inflate_sparse_to_dense(ca, bids_i, sa, size=CROP_S)
            iso = _render_single_iso_view(bg.astype(np.uint16), vocab, rot_k=0, canvas_size=224)
            im = augment_render_for_domain_bridge(Image.fromarray(iso, mode="RGB"), local_rng)
            rows.append((bg, sg, cond, im, cap))
        return rows

    mpath = os.path.join(args.data_dir, "manifest.jsonl")
    total_base = sum(1 for _ in open(mpath, "r", encoding="utf-8")) if os.path.exists(mpath) else 0
    if args.max_samples:
        total_base = min(total_base, args.max_samples) if total_base else args.max_samples

    prep_buf = []
    pbar = tqdm(_iter_96_samples(args.data_dir, args.max_samples), total=total_base or None, desc="Encoding V3 96^3 Latents")
    with ThreadPoolExecutor(max_workers=args.render_threads) as tpool:
        for item in pbar:
            prep_buf.append(item)
            if len(prep_buf) >= max(8, args.render_threads * 2):
                for rows in tpool.map(_prep_one, prep_buf):
                    for bg, sg, cond, im, cap in rows:
                        batch_b.append(bg); batch_s.append(sg); batch_c.append(cond); batch_imgs.append(im); batch_caps.append(cap)
                        if len(batch_b) >= args.batch_size:
                            _flush_batch()
                            if sum(a.shape[0] for a in buf_z) >= args.shard_size:
                                _flush_shard()
                prep_buf.clear()
                pbar.set_postfix(encoded=total_encoded, shards=shard_idx)
        if prep_buf:
            for rows in tpool.map(_prep_one, prep_buf):
                for bg, sg, cond, im, cap in rows:
                    batch_b.append(bg); batch_s.append(sg); batch_c.append(cond); batch_imgs.append(im); batch_caps.append(cap)
                    if len(batch_b) >= args.batch_size:
                        _flush_batch()
                        if sum(a.shape[0] for a in buf_z) >= args.shard_size:
                            _flush_shard()
    _flush_batch()
    _flush_shard()

    mean = sum_z / max(count_el, 1)
    std = float(np.sqrt(max(1e-6, (sum_z2 / max(count_el, 1)) - mean * mean)))
    # Preserve V1/V2 global normalization constants inside stats for seamless warm-start!
    stats = {
        "crop_size": CROP_S,
        "latent_size": CROP_S // 4,
        "latent_mean": -0.0500,
        "latent_std": 1.3114,
        "measured_mean": mean,
        "measured_std": std,
        "z_channels": cfg.z_channels,
        "ctx_dim": CTX_DIM,
        "siglip_repo": conditioner.siglip_repo,
        "num_shards": shard_idx,
        "total_latents": total_encoded,
    }
    with open(os.path.join(args.output_dir, "latent_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nDone! Encoded {total_encoded} 96^3 latents (24^3x16) into {shard_idx} shards -> {args.output_dir}")


if __name__ == "__main__":
    main()
