"""
Ouranos 3.0 — Fast Stage A GeoVAE3D Pre-Encoder.

Reuses our ALREADY-COMPUTED 1-to-1 aligned `conds`, `dinos` (from data/latents_v1),
and bilingual Qwen2.5-VL `siglips` (from v2_siglips_patch.npz) for all 47,258 kept V2 rows,
and replaces ONLY the 16-ch noisy V1 latents with crisp 8-ch smooth `GeoVAE3D` latents!
Output: `data/geo_latents_v3/` (~3.1 GB fp16 + conditions -> ready for `train_dit.py`!)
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
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Encode 47,258 clean V2 builds into smooth 16^3x8 GeoVAE3D latents.")
    parser.add_argument("--data-dir", required=True, help="data/curated_stage2_shards")
    parser.add_argument("--v1-latent-dir", required=True, help="data/latents_v1 (source of aligned conds & dinos)")
    parser.add_argument("--keep-indices", required=True, help="v2_keep_indices.npy (47,258 kept V1 row indices)")
    parser.add_argument("--siglips-patch", required=True, help="v2_siglips_patch.npz (47,258 bilingual VLM siglips)")
    parser.add_argument("--geovae-ckpt", required=True, help="runs/geovae_v3/geovae_latest.pt")
    parser.add_argument("--output-dir", required=True, help="data/geo_latents_v3")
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
    assert np.array_equal(keep[0::2] + 1, keep[1::2]) and np.all(keep[0::2] % 2 == 0), "keep_indices must be even/odd rotation pairs!"
    keep_base_set = set((keep[0::2] // 2).tolist())
    n_rows = len(keep)
    print(f"Encoding {len(keep_base_set)} base builds x 2 rotations = {n_rows} smooth 16^3x8 GeoVAE latents...")

    # Load aligned conds, dinos from v1-latent-dir (sliced by keep), and bilingual siglips from patch!
    v1_files = sorted(glob.glob(os.path.join(args.v1_latent_dir, "latents_*.npz")))
    with open(os.path.join(args.v1_latent_dir, "latent_stats.json"), "r", encoding="utf-8") as f:
        v1_stats = json.load(f)
    conds_all = np.concatenate([np.load(f)["conds"] for f in v1_files], axis=0)[keep]
    dinos_all = np.concatenate([np.load(f)["dinos"] for f in v1_files], axis=0)[keep]
    siglips_all = np.load(args.siglips_patch)["siglips"]
    assert len(siglips_all) == n_rows and len(conds_all) == n_rows and len(dinos_all) == n_rows

    ck = torch.load(args.geovae_ckpt, map_location=device, weights_only=False)
    cfg = GeoVAEConfig.from_dict(ck["cfg"])
    geovae = GeoVAE3D(cfg).to(device).eval()
    geovae.load_state_dict(ck["ema_model"])
    print(f"Loaded GeoVAE3D (step={ck.get('step')}, z_ch={cfg.z_channels})")

    # Stream curated_stage2_shards in exact deterministic order matching encode_latents.py!
    tar_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.tar")))
    all_geo_z = np.empty((n_rows, cfg.z_channels, 16, 16, 16), dtype=np.float16)
    batch_occ = []
    batch_pos = []
    sum_z = 0.0
    sum_z2 = 0.0
    count_el = 0

    def _flush():
        nonlocal sum_z, sum_z2, count_el
        if not batch_occ:
            return
        t_occ = torch.from_numpy(np.stack(batch_occ, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            mu, _ = geovae.encode(t_occ)
        mu_f32 = mu.float().cpu().numpy()
        sum_z += float(mu_f32.sum())
        sum_z2 += float((mu_f32 ** 2).sum())
        count_el += int(mu_f32.size)
        for j, pos in enumerate(batch_pos):
            all_geo_z[pos] = mu_f32[j].astype(np.float16)
        batch_occ.clear()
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
                    bg, _ = inflate_sparse_to_dense(c_aug, bids, s_aug)
                    batch_occ.append((bg > 0).astype(np.uint8))
                    batch_pos.append(out_pos)
                    out_pos += 1
                    if len(batch_occ) >= args.batch_size:
                        _flush()
                        if out_pos % 8000 == 0:
                            print(f"  Encoded {out_pos}/{n_rows} ({time.time() - t0:.1f}s)...")
    _flush()
    assert out_pos == n_rows, f"Expected {n_rows} rows, got {out_pos}"

    # Write compact aligned shards ready for LatentShardDataset (zero keep_indices needed!)
    num_shards = 0
    for start in range(0, n_rows, args.shard_size):
        end = min(n_rows, start + args.shard_size)
        out_p = os.path.join(args.output_dir, f"latents_{num_shards:04d}.npz")
        np.savez(
            out_p,
            latents=all_geo_z[start:end],
            conds=conds_all[start:end],
            dinos=dinos_all[start:end],
            siglips=siglips_all[start:end],
        )
        num_shards += 1

    mean = sum_z / max(count_el, 1)
    std = float(np.sqrt(max(1e-6, (sum_z2 / max(count_el, 1)) - mean * mean)))

    # Map curated V1 anchor rows directly to positions in this filtered geo_latents_v3 dataset!
    anc_v1_path = os.path.join(os.path.dirname(args.keep_indices), "v2_anchor_rows_in_v1.npy")
    if os.path.exists(anc_v1_path):
        anc_v1 = np.load(anc_v1_path).astype(np.int64)
        r2p = {int(r): i for i, r in enumerate(keep)}
        anc_v3 = np.array([r2p[int(r)] for r in anc_v1 if int(r) in r2p], dtype=np.int64)
        np.save(os.path.join(args.output_dir, "geo_anchor_rows.npy"), anc_v3)

    # Also compute & save exact normalized pure-air baseline vector [z_ch] from GeoVAE3D!
    zb0 = torch.zeros((1, 64, 64, 64), dtype=torch.long, device=device)
    mu_air, _ = geovae.encode(zb0)
    z_air_vec = ((mu_air.float() - mean) / std)[:, :, 2:-2, 2:-2, 2:-2].mean(dim=(2, 3, 4))[0].cpu().tolist()

    stats = {
        "latent_mean": mean,
        "latent_std": std,
        "z_channels": cfg.z_channels,
        "z_air_vec": z_air_vec,
        "ctx_dim": int(v1_stats.get("ctx_dim", 768)),
        "siglip_repo": v1_stats.get("siglip_repo"),
        "num_shards": num_shards,
        "total_latents": n_rows,
        "geovae_ckpt": os.path.abspath(args.geovae_ckpt),
        "stage": "ouranos_3_stage_a_geo",
    }
    with open(os.path.join(args.output_dir, "latent_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"Done in {time.time() - t0:.1f}s! Saved {n_rows} smooth 16^3x{cfg.z_channels} GeoVAE latents "
        f"into {num_shards} shards -> {args.output_dir} (mean={mean:.4f}, std={std:.4f})"
    )


if __name__ == "__main__":
    main()
