"""
Unified Stage 1 -> Stage 2 Pre-Encoder:

In ONE single pass over `data/curated_stage2_shards`, encodes each 64^3 build (+ rotations) into:
  1. Stage 1 VoxelVAE3D latent:  float16 [16, 16, 16, 16]  (128 KB)
  2. 32-dim material descriptor: float32 [32]
  3. View-aligned DINOv2 tokens: float16 [37, 768]         (57 KB, exact angle match to rotation!)
  4. SigLIP2 joint semantic vec: float16 [768]             (1.5 KB, fuses visual + Chinese/English caption!)

Outputs compact `latents_XXXX.npz` shards + `latent_stats.json` ready to push straight to
Colab H100 80GB for ONE unified multimodal Stage 2 DiT-L pretraining run!
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import tarfile
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import (
    apply_dihedral_augment,
    compute_condition_vector,
    inflate_sparse_to_dense,
)
from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
from mcvoxel.exporter import _render_single_iso_view
from mcvoxel.conditioner import (
    CTX_DIM,
    MultimodalConditioner,
    augment_render_for_domain_bridge,
    extract_clean_caption,
)


def _iter_shard_samples(data_dir: str, max_samples: Optional[int] = None):
    """Stream (sample_name, coords, block_ids, geom_states, meta) across .tar shards in deterministic order."""
    mpath = os.path.join(data_dir, "manifest.jsonl")
    manifest: Dict[str, Dict[str, object]] = {}
    if os.path.exists(mpath):
        with open(mpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    manifest[f"sample_{int(rec['id']):07d}.npz"] = rec
                except Exception:
                    continue

    tar_paths = sorted(glob.glob(os.path.join(data_dir, "*.tar")))
    yielded = 0
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with np.load(io.BytesIO(fobj.read())) as z:
                    coords = z["coords"]
                    bids = z["block_ids"]
                    states = z["geom_states"]
                yield m.name, coords, bids, states, manifest.get(m.name, {})
                yielded += 1
                if max_samples is not None and yielded >= max_samples:
                    return


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode 64^3 dataset into VAE latents + DINOv2 + SigLIP2 features.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--vae-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--render-threads", type=int, default=8)
    parser.add_argument("--rotations", type=int, default=2, choices=[1, 2, 4],
                        help="View-aligned symmetry copies per build (2 = 78k samples ~14GB, 4 = 156k samples ~28GB)")
    parser.add_argument("--no-multimodal", action="store_true", help="Skip DINOv2/SigLIP2 extraction (latent-only)")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    vocab = BlockVocab.load(vocab_path) if os.path.exists(vocab_path) else DEFAULT_VOCAB
    vocab.save(os.path.join(args.output_dir, "vocab.json"))

    ckpt = torch.load(args.vae_ckpt, map_location=device, weights_only=False)
    cfg = VAEConfig.from_dict(ckpt["cfg"])
    vae = VoxelVAE3D(cfg).to(device).eval()
    vae.load_state_dict(ckpt["ema_model"])
    print(f"Loaded Stage 1 VAE from {args.vae_ckpt} (step={ckpt.get('step')})")

    conditioner: Optional[MultimodalConditioner] = None
    if not args.no_multimodal:
        print("Loading frozen DINOv2-base + SigLIP2-base encoders...")
        conditioner = MultimodalConditioner(device=device, dtype=torch.bfloat16)
        print(f"Loaded DINOv2-base + {conditioner.siglip_repo}!")

    # Count total samples for clean progress bar
    mpath = os.path.join(args.data_dir, "manifest.jsonl")
    total_base = sum(1 for _ in open(mpath, "r", encoding="utf-8")) if os.path.exists(mpath) else 0
    if args.max_samples:
        total_base = min(total_base, args.max_samples) if total_base else args.max_samples

    rot_list = [0] if args.rotations == 1 else ([0, 2] if args.rotations == 2 else [0, 1, 2, 3])
    rng = np.random.default_rng(42)

    buf_z, buf_c, buf_d, buf_s = [], [], [], []
    shard_idx = 0
    total_encoded = 0
    captioned_count = 0
    sum_z = 0.0
    sum_z2 = 0.0
    count_el = 0

    batch_b: List[np.ndarray] = []
    batch_s: List[np.ndarray] = []
    batch_c: List[np.ndarray] = []
    batch_imgs: List[Image.Image] = []
    batch_caps: List[Optional[str]] = []

    def _flush_batch():
        nonlocal sum_z, sum_z2, count_el, total_encoded, captioned_count
        if not batch_b:
            return
        tb = torch.from_numpy(np.stack(batch_b, axis=0)).to(device)
        ts = torch.from_numpy(np.stack(batch_s, axis=0)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            mu, _ = vae.encode(tb, ts)
        mu_f32 = mu.float().cpu().numpy()
        sum_z += float(mu_f32.sum())
        sum_z2 += float((mu_f32 ** 2).sum())
        count_el += int(mu_f32.size)
        buf_z.append(mu_f32.astype(np.float16))
        buf_c.append(np.stack(batch_c, axis=0).astype(np.float32))

        if conditioner is not None:
            dino_toks = conditioner.encode_dino(batch_imgs)           # [B, 37, 768]
            sig_img = conditioner.encode_siglip_image(batch_imgs)     # [B, 768]

            # Fuse real Chinese/English caption SigLIP text embedding when available!
            valid_idx = [i for i, cap in enumerate(batch_caps) if cap is not None]
            if valid_idx:
                valid_texts = [batch_caps[i] for i in valid_idx]
                sig_txt = conditioner.encode_siglip_text(valid_texts)
                # Blend 55% text + 45% image (stays tightly inside SigLIP joint cone!)
                for j, bi in enumerate(valid_idx):
                    sig_img[bi] = F.normalize(0.55 * sig_txt[j] + 0.45 * sig_img[bi], dim=-1)
                captioned_count += len(valid_idx)

            buf_d.append(dino_toks.cpu().numpy().astype(np.float16))
            buf_s.append(sig_img.cpu().numpy().astype(np.float16))

        total_encoded += len(batch_b)
        batch_b.clear()
        batch_s.clear()
        batch_c.clear()
        batch_imgs.clear()
        batch_caps.clear()

    def _flush_shard():
        nonlocal shard_idx
        if not buf_z:
            return
        payload = {
            "latents": np.concatenate(buf_z, axis=0),
            "conds": np.concatenate(buf_c, axis=0),
        }
        if buf_d:
            payload["dinos"] = np.concatenate(buf_d, axis=0)
        if buf_s:
            payload["siglips"] = np.concatenate(buf_s, axis=0)
        out_p = os.path.join(args.output_dir, f"latents_{shard_idx:04d}.npz")
        np.savez(out_p, **payload)
        shard_idx += 1
        buf_z.clear()
        buf_c.clear()
        buf_d.clear()
        buf_s.clear()

    pbar = tqdm(_iter_shard_samples(args.data_dir, args.max_samples), total=total_base or None, desc="Encoding multimodal latents")
    from concurrent.futures import ThreadPoolExecutor

    def _prep_one(item_tuple):
        coords, bids, states, meta, seed_val = item_tuple
        local_rng = np.random.default_rng(seed_val)
        bids_i = np.clip(bids.astype(np.int32), 0, vocab.size - 1)
        caption = extract_clean_caption(meta) if conditioner is not None else None
        out_rows = []
        for rot_k in rot_list:
            c_aug, s_aug = apply_dihedral_augment(coords.astype(np.int32), states.astype(np.uint8), rot_k, False)
            cond = compute_condition_vector(c_aug, bids_i, vocab)
            bg, sg = inflate_sparse_to_dense(c_aug, bids_i, s_aug)
            im = None
            if conditioner is not None:
                iso = _render_single_iso_view(bg.astype(np.uint16), vocab, rot_k=0, canvas_size=224)
                im = augment_render_for_domain_bridge(Image.fromarray(iso, mode="RGB"), local_rng)
            out_rows.append((bg, sg, cond, im, caption))
        return out_rows

    prep_buf = []
    idx_counter = 0
    with ThreadPoolExecutor(max_workers=args.render_threads) as tpool:
        for _, coords, bids, states, meta in pbar:
            prep_buf.append((coords, bids, states, meta, 42 + idx_counter))
            idx_counter += 1
            if len(prep_buf) >= max(8, args.render_threads * 2):
                for rows in tpool.map(_prep_one, prep_buf):
                    for bg, sg, cond, im, caption in rows:
                        batch_b.append(bg)
                        batch_s.append(sg)
                        batch_c.append(cond)
                        if conditioner is not None:
                            batch_imgs.append(im)
                            batch_caps.append(caption)
                        if len(batch_b) >= args.batch_size:
                            _flush_batch()
                            if sum(a.shape[0] for a in buf_z) >= args.shard_size:
                                _flush_shard()
                prep_buf.clear()
                pbar.set_postfix(encoded=total_encoded, shards=shard_idx, captioned=captioned_count)

        if prep_buf:
            for rows in tpool.map(_prep_one, prep_buf):
                for bg, sg, cond, im, caption in rows:
                    batch_b.append(bg)
                    batch_s.append(sg)
                    batch_c.append(cond)
                    if conditioner is not None:
                        batch_imgs.append(im)
                        batch_caps.append(caption)
                    if len(batch_b) >= args.batch_size:
                        _flush_batch()
                        if sum(a.shape[0] for a in buf_z) >= args.shard_size:
                            _flush_shard()
            prep_buf.clear()

    _flush_batch()
    _flush_shard()

    mean = sum_z / max(count_el, 1)
    var = max(1e-6, (sum_z2 / max(count_el, 1)) - mean * mean)
    std = float(np.sqrt(var))
    stats = {
        "latent_mean": mean,
        "latent_std": std,
        "z_channels": cfg.z_channels,
        "ctx_dim": CTX_DIM if conditioner is not None else 0,
        "siglip_repo": conditioner.siglip_repo if conditioner is not None else None,
        "num_shards": shard_idx,
        "total_latents": total_encoded,
        "captioned_latents": captioned_count,
        "vae_ckpt": os.path.abspath(args.vae_ckpt),
    }
    with open(os.path.join(args.output_dir, "latent_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"\nDone! Encoded {total_encoded} latents ({captioned_count} with text+image fused captions) "
        f"into {shard_idx} shards -> {args.output_dir} (mean={mean:.4f}, std={std:.4f}, ctx_dim={stats['ctx_dim']})"
    )


if __name__ == "__main__":
    main()
