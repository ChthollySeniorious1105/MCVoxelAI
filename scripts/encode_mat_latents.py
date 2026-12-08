"""
Ouranos 3.0 — Stage B1 -> B2 Fast Material Latent Pre-Encoder.

Encodes all kept V2 builds (base builds x rotations {0, 2}, 1-to-1 identical order
with `data/geo_latents_v3/`) through Stage B1 `MatVAE3D` into compact 16^3 x 8 fp16 continuous material
latents (`data/mat_latents_v3/`) so Stage B2 `MatDiT3D-B` trains at 150+ samples/s directly from RAM!
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import tarfile
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.dataset import apply_dihedral_augment, inflate_sparse_to_dense
from mcvoxel.models.matvae3d import MatVAE3D, MatVAEConfig


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Encode 47,258 clean builds into 16^3x8 MatVAE3D material latents.")
    parser.add_argument("--data-dir", required=True, help="data/curated_stage2_shards")
    parser.add_argument("--keep-indices", required=True, help="v2_keep_indices.npy")
    parser.add_argument("--matvae-ckpt", required=True, help="runs/matvae_v3/matvae_latest.pt")
    parser.add_argument("--output-dir", required=True, help="data/mat_latents_v3")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=4000)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    vocab = BlockVocab.load(vocab_path) if os.path.exists(vocab_path) else DEFAULT_VOCAB
    vocab.save(os.path.join(args.output_dir, "vocab.json"))

    keep = np.load(args.keep_indices).astype(np.int64)
    assert np.array_equal(keep[0::2] + 1, keep[1::2]) and np.all(keep[0::2] % 2 == 0)
    keep_base_set = set((keep[0::2] // 2).tolist())
    n_rows = len(keep)
    print(f"Encoding {len(keep_base_set)} base builds x 2 rotations = {n_rows} smooth 16^3x8 MatVAE latents...")

    ck = torch.load(args.matvae_ckpt, map_location=device, weights_only=False)
    cfg = MatVAEConfig.from_dict(ck["cfg"])
    matvae = MatVAE3D(cfg, vocab_rgb=vocab.colors).to(device).eval()
    matvae.load_state_dict(ck["ema_model"])
    print(f"Loaded MatVAE3D (step={ck.get('step')}, z_ch={cfg.z_channels})")

    tar_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.tar")))
    all_mat_z = np.empty((n_rows, cfg.z_channels, 16, 16, 16), dtype=np.float16)
    batch_b = []
    batch_s = []
    batch_pos = []
    sum_z = 0.0
    sum_z2 = 0.0
    count_el = 0

    def _flush():
        nonlocal sum_z, sum_z2, count_el
        if not batch_b:
            return
        tb = torch.from_numpy(np.stack(batch_b, axis=0)).to(device, non_blocking=True)
        ts = torch.from_numpy(np.stack(batch_s, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            mu, _ = matvae.encode(tb, ts)
        mu_f32 = mu.float().cpu().numpy()
        sum_z += float(mu_f32.sum())
        sum_z2 += float((mu_f32 ** 2).sum())
        count_el += int(mu_f32.size)
        for j, pos in enumerate(batch_pos):
            all_mat_z[pos] = mu_f32[j].astype(np.float16)
        batch_b.clear()
        batch_s.clear()
        batch_pos.clear()

    base_idx = 0
    out_pos = 0
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                cur = base_idx
                base_idx += 1
                if cur not in keep_base_set:
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                with np.load(io.BytesIO(fobj.read())) as z:
                    coords = z["coords"].astype(np.int32)
                    bids = np.clip(z["block_ids"].astype(np.int32), 0, vocab.size - 1)
                    states = z["geom_states"].astype(np.uint8)
                for rot_k in (0, 2):
                    c_aug, s_aug = apply_dihedral_augment(coords, states, rot_k, False)
                    bg, sg = inflate_sparse_to_dense(c_aug, bids, s_aug)
                    batch_b.append(bg)
                    batch_s.append(sg)
                    batch_pos.append(out_pos)
                    out_pos += 1
                    if len(batch_b) >= args.batch_size:
                        _flush()
                        if out_pos % 8000 == 0:
                            print(f"  Encoded {out_pos}/{n_rows} ({time.time() - t0:.1f}s)...")
    _flush()
    assert out_pos == n_rows, f"Expected {n_rows} rows, got {out_pos}"

    num_shards = 0
    for start in range(0, n_rows, args.shard_size):
        end = min(n_rows, start + args.shard_size)
        np.savez(
            os.path.join(args.output_dir, f"mat_latents_{num_shards:04d}.npz"),
            latents=all_mat_z[start:end],
        )
        num_shards += 1

    mean = sum_z / max(count_el, 1)
    std = float(np.sqrt(max(1e-6, (sum_z2 / max(count_el, 1)) - mean * mean)))

    zb0 = torch.zeros((1, 64, 64, 64), dtype=torch.long, device=device)
    mu_air, _ = matvae.encode(zb0, zb0)
    z_air_vec = ((mu_air.float() - mean) / std)[:, :, 2:-2, 2:-2, 2:-2].mean(dim=(2, 3, 4))[0].cpu().tolist()

    stats = {
        "latent_mean": mean,
        "latent_std": std,
        "z_channels": cfg.z_channels,
        "z_air_vec": z_air_vec,
        "num_shards": num_shards,
        "total_latents": n_rows,
        "matvae_ckpt": os.path.abspath(args.matvae_ckpt),
        "stage": "ouranos_3_stage_b_mat",
    }
    with open(os.path.join(args.output_dir, "latent_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"Done in {time.time() - t0:.1f}s! Saved {n_rows} smooth 16^3x{cfg.z_channels} MatVAE latents "
        f"into {num_shards} shards -> {args.output_dir} (mean={mean:.4f}, std={std:.4f})"
    )


if __name__ == "__main__":
    main()
