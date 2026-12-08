"""
High-throughput PyTorch Dataset for sharded 64^3 sparse Minecraft voxel archives (.tar / .npz).

Key features:
- Streams or caches ultra-compact sparse shards (coords[N,3], block_ids[N], geom_states[N]).
- Exact 8x dihedral symmetry augmentation (4 Y-rotations x 2 X-flips) that SIMULTANEOUSLY
  rotates/flips `geom_state` orientations via `ROT90_STATE_LUT` and `FLIPX_STATE_LUT`!
- Subtle horizontal jitter augmentation (+/- 4 blocks when margin allows).
- Built-in conditioning vector (architecture vs terrain, density, vertical span, top palette histogram)
  so the 3D Latent DiT can do both unconditional & style/palette-guided generation + 3D Outpainting!
"""

from __future__ import annotations

import glob
import io
import json
import os
import random
import tarfile
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from .vocab import BlockVocab, DEFAULT_VOCAB, ROT90_STATE_LUT, FLIPX_STATE_LUT

CROP_SIZE = 64


def inflate_sparse_to_dense(
    coords: np.ndarray,
    block_ids: np.ndarray,
    geom_states: np.ndarray,
    size: int = CROP_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inflate sparse (coords[N,3], block_ids[N], geom_states[N]) -> dense (size, size, size) arrays."""
    bg = np.zeros((size, size, size), dtype=np.int64)
    sg = np.zeros((size, size, size), dtype=np.int64)
    if coords.size > 0:
        xs = coords[:, 0].astype(np.intp)
        ys = coords[:, 1].astype(np.intp)
        zs = coords[:, 2].astype(np.intp)
        bg[xs, ys, zs] = block_ids.astype(np.int64)
        sg[xs, ys, zs] = geom_states.astype(np.int64)
    return bg, sg


def apply_dihedral_augment(
    coords: np.ndarray,
    geom_states: np.ndarray,
    rot_k: int,
    flip_x: bool,
    size: int = CROP_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply exact 8-way Minecraft symmetry transform in sparse coordinate space (O(N), blazing fast!).
    Rotations are clockwise around Y: (x, z) -> (S-1-z, x), matching ROT90_STATE_LUT.
    Flip X maps x -> S-1-x, matching FLIPX_STATE_LUT.
    """
    c = coords.copy()
    s = geom_states.copy()
    max_c = size - 1

    if flip_x:
        c[:, 0] = max_c - c[:, 0]
        s = FLIPX_STATE_LUT[s]

    for _ in range(rot_k % 4):
        x_old = c[:, 0].copy()
        z_old = c[:, 2].copy()
        c[:, 0] = max_c - z_old
        c[:, 2] = x_old
        s = ROT90_STATE_LUT[s]

    return c, s


def compute_condition_vector(
    coords: np.ndarray,
    block_ids: np.ndarray,
    vocab: BlockVocab = DEFAULT_VOCAB,
    crop_size: int = CROP_SIZE,
) -> np.ndarray:
    """
    Compute a compact 32-dim continuous conditioning descriptor for each S^3 build:
      [0]: occupied_ratio
      [1]: crafted_ratio
      [2]: vertical_span / S
      [3]: mean_y / S
      [4]: unique_blocks / 64
      [5..7]: mean RGB albedo (normalized 0..1) of crafted blocks (or all blocks)
      [8..10]: std RGB albedo (normalized 0..1)
      [11..31]: coarse material family distribution (21 semantic buckets: wood, stone, deepslate,
                brick, sandstone, quartz, glass, wool/concrete, foliage, water/ice, lighting, etc.)
    This allows controllable generation right out of Stage 2 pretraining!
    """
    cond = np.zeros(32, dtype=np.float32)
    n = len(block_ids)
    if n == 0:
        return cond

    S = float(crop_size)
    cond[0] = min(1.0, n / float(S ** 3))
    crafted = vocab.is_crafted[block_ids]
    cond[1] = float(crafted.mean())
    ys = coords[:, 1].astype(np.float32)
    cond[2] = float((ys.max() - ys.min() + 1.0) / S)
    cond[3] = float(ys.mean() / S)
    cond[4] = min(1.0, len(np.unique(block_ids)) / 64.0)

    sel = block_ids[crafted] if np.any(crafted) else block_ids
    rgbs = vocab.colors[sel].astype(np.float32) / 255.0
    cond[5:8] = rgbs.mean(axis=0)
    cond[8:11] = rgbs.std(axis=0)

    # Coarse 21-bucket material histogram (fast via cached vocab bucket map)
    bmap = _get_material_bucket_lut(vocab)
    buckets = bmap[block_ids]
    hist = np.bincount(buckets, minlength=21).astype(np.float32)
    cond[11:32] = hist / max(float(n), 1.0)
    return cond


_BUCKET_LUT_CACHE: Dict[int, np.ndarray] = {}


def _get_material_bucket_lut(vocab: BlockVocab) -> np.ndarray:
    key = id(vocab)
    if key in _BUCKET_LUT_CACHE:
        return _BUCKET_LUT_CACHE[key]
    lut = np.zeros(vocab.size, dtype=np.int32)
    for i, name in enumerate(vocab.id_to_name):
        if i == 0:
            lut[i] = 0
        elif "deepslate" in name or "blackstone" in name or "basalt" in name:
            lut[i] = 1
        elif "stone_brick" in name or "cobblestone" in name or "andesite" in name or "tuff" in name:
            lut[i] = 2
        elif "brick" in name or "terracotta" in name:
            lut[i] = 3
        elif "sandstone" in name or "sand" in name:
            lut[i] = 4
        elif "quartz" in name or "calcite" in name or "diorite" in name:
            lut[i] = 5
        elif "prismarine" in name or "copper" in name:
            lut[i] = 6
        elif "planks" in name or "log" in name or "wood" in name or "bamboo" in name:
            lut[i] = 7
        elif "stairs" in name:
            lut[i] = 8
        elif "slab" in name:
            lut[i] = 9
        elif "wall" in name or "fence" in name or "bars" in name or "chain" in name:
            lut[i] = 10
        elif "glass" in name:
            lut[i] = 11
        elif "concrete" in name or "wool" in name or "carpet" in name:
            lut[i] = 12
        elif "leaves" in name or "moss" in name or "grass" in name or "vine" in name:
            lut[i] = 13
        elif "dirt" in name or "mud" in name or "podzol" in name or "gravel" in name:
            lut[i] = 14
        elif "water" in name or "ice" in name or "snow" in name:
            lut[i] = 15
        elif "lantern" in name or "glow" in name or "torch" in name or "lamp" in name or "froglight" in name:
            lut[i] = 16
        elif "nether" in name or "obsidian" in name or "magma" in name or "lava" in name:
            lut[i] = 17
        elif "end_stone" in name or "purpur" in name or "amethyst" in name:
            lut[i] = 18
        elif "door" in name or "trapdoor" in name or "chest" in name or "bookshelf" in name or "barrel" in name:
            lut[i] = 19
        else:
            lut[i] = 20
    _BUCKET_LUT_CACHE[key] = lut
    return lut


class SparseVoxelShardDataset(Dataset):
    """
    Loads 64^3 sparse voxel samples from either:
      - A directory of .npz files, OR
      - A directory of WebDataset-style .tar shards (shard_0000.tar containing *.npz).

    For fast local training (128GB RAM / Colab High-RAM), optionally keeps compressed sparse
    byte payloads in RAM (100,000 samples ≈ ~2.5GB RAM!) for zero disk I/O bottleneck!
    """

    def __init__(
        self,
        data_dir: str,
        vocab: BlockVocab = DEFAULT_VOCAB,
        augment: bool = True,
        split: str = "train",
        val_ratio: float = 0.02,
        max_samples: Optional[int] = None,
        cache_in_ram: bool = True,
        seed: int = 42,
        keep_v2_indices_path: Optional[str] = None,
        anchor_rows_path: Optional[str] = None,
        rotations_in_v1: int = 2,
    ):
        self.vocab = vocab
        self.augment = augment
        self.cache_in_ram = cache_in_ram
        self.samples_bytes: List[bytes] = []
        self.sample_refs: List[Tuple[str, Optional[str]]] = []
        self.anchor_bytes: List[bytes] = []

        tar_paths = sorted(glob.glob(os.path.join(data_dir, "*.tar")))
        npz_paths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))

        # Optional V2 clean base-build filter (maps kept latent indices -> unique base build indices)
        keep_base_set = None
        if keep_v2_indices_path and os.path.exists(keep_v2_indices_path):
            k_arr = np.load(keep_v2_indices_path).astype(np.int64)
            keep_base_set = set((k_arr // max(1, int(rotations_in_v1))).tolist())

        anchor_base_order: List[int] = []
        anchor_map: Dict[int, bytes] = {}
        if anchor_rows_path and os.path.exists(anchor_rows_path):
            a_arr = np.load(anchor_rows_path).astype(np.int64)
            anchor_base_order = [int(r // max(1, int(rotations_in_v1))) for r in a_arr]
        anchor_base_set = set(anchor_base_order)

        entries: List[Tuple[str, Optional[str], Optional[bytes]]] = []
        base_idx = 0

        if tar_paths:
            for tp in tar_paths:
                with tarfile.open(tp, "r") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and m.name.endswith(".npz"):
                            cur_idx = base_idx
                            base_idx += 1
                            want_anchor = cur_idx in anchor_base_set
                            want_keep = (keep_base_set is None) or (cur_idx in keep_base_set)
                            if not want_keep and not want_anchor:
                                continue
                            raw_bytes = None
                            if cache_in_ram or want_anchor:
                                fobj = tf.extractfile(m)
                                if fobj is not None:
                                    raw_bytes = fobj.read()
                            if want_anchor and raw_bytes is not None:
                                anchor_map[cur_idx] = raw_bytes
                            if want_keep:
                                entries.append((tp, m.name, raw_bytes if cache_in_ram else None))
                            if keep_base_set is None and split != "val" and max_samples and len(entries) >= max_samples * 2:
                                break
                if keep_base_set is None and split != "val" and max_samples and len(entries) >= max_samples * 2:
                    break
        elif npz_paths:
            for p in npz_paths:
                cur_idx = base_idx
                base_idx += 1
                want_anchor = cur_idx in anchor_base_set
                want_keep = (keep_base_set is None) or (cur_idx in keep_base_set)
                if not want_keep and not want_anchor:
                    continue
                raw_bytes = None
                if cache_in_ram or want_anchor:
                    with open(p, "rb") as f:
                        raw_bytes = f.read()
                if want_anchor and raw_bytes is not None:
                    anchor_map[cur_idx] = raw_bytes
                if want_keep:
                    entries.append((p, None, raw_bytes if cache_in_ram else None))
                if keep_base_set is None and max_samples and len(entries) >= max_samples * 2:
                    break
        else:
            raise FileNotFoundError(f"No .tar shards or .npz files found in {data_dir}")

        for bi in anchor_base_order:
            if bi in anchor_map:
                self.anchor_bytes.append(anchor_map[bi])

        # Deterministic train/val split
        rng = random.Random(seed)
        rng.shuffle(entries)
        n_total = len(entries)
        n_val = max(1, int(n_total * val_ratio)) if n_total >= 10 else 0

        if split == "val":
            chosen = entries[:n_val] if n_val > 0 else entries[:1]
        elif split == "all":
            chosen = entries
        else:
            chosen = entries[n_val:]

        if max_samples is not None:
            chosen = chosen[:max_samples]

        for p, mname, raw in chosen:
            if cache_in_ram and raw is not None:
                self.samples_bytes.append(raw)
            else:
                self.sample_refs.append((p, mname))

    def get_anchor_dense_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        """Inflate curated anchor builds (unaugmented) into dense [N, 64, 64, 64] tensors."""
        if not self.anchor_bytes:
            return None
        bgs, sgs = [], []
        for raw in self.anchor_bytes:
            with np.load(io.BytesIO(raw)) as z:
                coords = z["coords"].astype(np.int32)
                bids = np.clip(z["block_ids"].astype(np.int32), 0, self.vocab.size - 1)
                states = z["geom_states"].astype(np.uint8)
            bg, sg = inflate_sparse_to_dense(coords, bids, states, CROP_SIZE)
            bgs.append(bg)
            sgs.append(sg)
        return {
            "block_ids": torch.from_numpy(np.stack(bgs, axis=0)),
            "geom_states": torch.from_numpy(np.stack(sgs, axis=0)),
        }

    def __len__(self) -> int:
        return len(self.samples_bytes) if self.cache_in_ram else len(self.sample_refs)

    def _load_sparse(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.cache_in_ram:
            raw = self.samples_bytes[idx]
            with np.load(io.BytesIO(raw)) as z:
                return z["coords"], z["block_ids"], z["geom_states"]
        path, mname = self.sample_refs[idx]
        if mname is None:
            with np.load(path) as z:
                return z["coords"], z["block_ids"], z["geom_states"]
        with tarfile.open(path, "r") as tf:
            fobj = tf.extractfile(mname)
            assert fobj is not None
            with np.load(io.BytesIO(fobj.read())) as z:
                return z["coords"], z["block_ids"], z["geom_states"]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        coords, bids, states = self._load_sparse(idx)
        coords = coords.astype(np.int32, copy=True)
        bids = np.clip(bids.astype(np.int32, copy=False), 0, self.vocab.size - 1)
        states = states.astype(np.uint8, copy=True)

        if self.augment and coords.size > 0:
            rot_k = random.randint(0, 3)
            flip_x = random.random() < 0.5
            coords, states = apply_dihedral_augment(coords, states, rot_k, flip_x, CROP_SIZE)

            # Random safe X/Z translation jitter (keeps all blocks strictly inside [0, 63])
            if random.random() < 0.5:
                min_x, max_x = int(coords[:, 0].min()), int(coords[:, 0].max())
                min_z, max_z = int(coords[:, 2].min()), int(coords[:, 2].max())
                dx_lo, dx_hi = max(-4, -min_x), min(4, (CROP_SIZE - 1) - max_x)
                dz_lo, dz_hi = max(-4, -min_z), min(4, (CROP_SIZE - 1) - max_z)
                if dx_lo <= dx_hi:
                    coords[:, 0] += random.randint(dx_lo, dx_hi)
                if dz_lo <= dz_hi:
                    coords[:, 2] += random.randint(dz_lo, dz_hi)

        cond = compute_condition_vector(coords, bids, self.vocab)
        bg, sg = inflate_sparse_to_dense(coords, bids, states, CROP_SIZE)

        return {
            "block_ids": torch.from_numpy(bg),       # int64 [64, 64, 64]
            "geom_states": torch.from_numpy(sg),     # int64 [64, 64, 64]
            "cond": torch.from_numpy(cond),          # float32 [32]
        }


class LatentShardDataset(Dataset):
    """
    Ultra-fast pre-encoded 16x16x16xC latent (+ optional DINOv2 37x768 & SigLIP2 768) dataset
    for Stage 2 Unified Multimodal 3D Flow-Matching DiT pretraining & V2 Delta-Patch fine-tuning.
    Loads directly into RAM (~14GB for 78,000 multimodal samples in fp16) for zero CPU/VAE overhead!
    """

    def __init__(
        self,
        latent_dir: str,
        split: str = "train",
        val_ratio: float = 0.02,
        seed: int = 42,
        keep_indices_path: Optional[str] = None,
        siglips_patch_path: Optional[str] = None,
        anchor_rows_path: Optional[str] = None,
        text_seq_path: Optional[str] = None,
    ):
        files = sorted(glob.glob(os.path.join(latent_dir, "latents_*.npz")))
        if not files:
            raise FileNotFoundError(f"No latents_*.npz files found in {latent_dir}")

        zs_list = []
        cond_list = []
        dino_list = []
        siglip_list = []
        has_dino = True
        has_siglip = True

        for f in files:
            with np.load(f) as d:
                zs_list.append(d["latents"])  # float16 [M, C, L, L, L] (L=16 for 64^3, L=24 for 96^3)
                cond_list.append(d["conds"])  # float32 [M, 32]
                if "dinos" in d:
                    dino_list.append(d["dinos"])      # float16 [M, 37, 768]
                else:
                    has_dino = False
                if "siglips" in d:
                    siglip_list.append(d["siglips"])  # float16 [M, 768]
                else:
                    has_siglip = False

        all_z = np.concatenate(zs_list, axis=0)
        all_c = np.concatenate(cond_list, axis=0)
        all_d = np.concatenate(dino_list, axis=0) if (has_dino and dino_list) else None
        all_s = np.concatenate(siglip_list, axis=0) if (has_siglip and siglip_list) else None

        # Optional V2/V3 Delta-Patch: filter out underground/vanilla-junk rows IN-PLACE!
        raw_keep = None
        if keep_indices_path and os.path.exists(keep_indices_path):
            raw_keep = np.load(keep_indices_path).astype(np.int64)
            all_z = all_z[raw_keep]
            all_c = all_c[raw_keep]
            if all_d is not None:
                all_d = all_d[raw_keep]
            if all_s is not None:
                all_s = all_s[raw_keep]

        # Optional V2 VLM-upgraded SigLIP2 semantic embeddings patch (aligned to filtered dataset!)
        if siglips_patch_path and os.path.exists(siglips_patch_path):
            with np.load(siglips_patch_path) as sp:
                patched_s = sp["siglips"]
            if len(patched_s) != len(all_z):
                raise ValueError(
                    f"siglips_patch length ({len(patched_s)}) != dataset length ({len(all_z)})"
                )
            all_s = patched_s

        # Optional V3 Multi-Token LLM Spatial Text Sequence store (memmap-friendly, shared across rotations!)
        # Expects directory or .npz with `text_seq` [N_base, L_txt, D_txt] fp16 and `text_mask` [N_base, L_txt] bool/uint8
        self.text_seq_store: Optional[np.ndarray] = None
        self.text_mask_store: Optional[np.ndarray] = None
        self.text_seq_dim: int = 0
        self.rot_divisor: int = 1
        if text_seq_path and os.path.exists(text_seq_path):
            if os.path.isdir(text_seq_path):
                self.text_seq_store = np.load(os.path.join(text_seq_path, "text_seq.npy"), mmap_mode="r")
                self.text_mask_store = np.load(os.path.join(text_seq_path, "text_mask.npy"), mmap_mode="r")
            else:
                tp = np.load(text_seq_path)
                self.text_seq_store = tp["text_seq"]
                self.text_mask_store = tp["text_mask"]
            self.text_seq_dim = int(self.text_seq_store.shape[-1])
            n_base_txt = len(self.text_seq_store)
            if len(all_z) == n_base_txt:
                self.rot_divisor = 1
            elif len(all_z) % n_base_txt == 0:
                self.rot_divisor = len(all_z) // n_base_txt
            else:
                raise ValueError(
                    f"text_seq_store rows ({n_base_txt}) must divide dataset length ({len(all_z)})"
                )

        # Optional fixed architectural/scenic preview anchors (using raw V1 row indices!)
        self.anchor_conds: Optional[np.ndarray] = None
        self.anchor_dinos: Optional[np.ndarray] = None
        self.anchor_siglips: Optional[np.ndarray] = None
        self.anchor_text_seqs: Optional[np.ndarray] = None
        self.anchor_text_masks: Optional[np.ndarray] = None
        if anchor_rows_path and os.path.exists(anchor_rows_path):
            arows = np.load(anchor_rows_path).astype(np.int64)
            if raw_keep is not None:
                row_to_pos = {int(r): i for i, r in enumerate(raw_keep)}
                apos = np.array([row_to_pos[int(r)] for r in arows if int(r) in row_to_pos], dtype=np.int64)
            else:
                apos = arows[arows < len(all_z)]
            if len(apos) > 0:
                self.anchor_conds = all_c[apos].copy()
                if all_d is not None:
                    self.anchor_dinos = all_d[apos].copy()
                if all_s is not None:
                    self.anchor_siglips = all_s[apos].copy()
                if self.text_seq_store is not None and self.text_mask_store is not None:
                    tpos = apos // self.rot_divisor
                    self.anchor_text_seqs = np.array(self.text_seq_store[tpos], dtype=np.float32)
                    self.anchor_text_masks = np.array(self.text_mask_store[tpos], dtype=bool)

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_z))
        n_val = max(1, int(len(all_z) * val_ratio)) if len(all_z) >= 10 else 0

        idx = perm[:n_val] if split == "val" else (perm if split == "all" else perm[n_val:])
        self.orig_indices = idx
        self.latents = all_z[idx]
        self.conds = all_c[idx]
        self.dinos = all_d[idx] if all_d is not None else None
        self.siglips = all_s[idx] if all_s is not None else None

    def get_anchor_dense_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        """Inflate curated anchor builds (unaugmented) into dense [N, 64, 64, 64] tensors."""
        if not self.anchor_bytes:
            return None
        bgs, sgs = [], []
        for raw in self.anchor_bytes:
            with np.load(io.BytesIO(raw)) as z:
                coords = z["coords"].astype(np.int32)
                bids = np.clip(z["block_ids"].astype(np.int32), 0, self.vocab.size - 1)
                states = z["geom_states"].astype(np.uint8)
            bg, sg = inflate_sparse_to_dense(coords, bids, states, CROP_SIZE)
            bgs.append(bg)
            sgs.append(sg)
        return {
            "block_ids": torch.from_numpy(np.stack(bgs, axis=0)),
            "geom_states": torch.from_numpy(np.stack(sgs, axis=0)),
        }

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "latent": torch.from_numpy(self.latents[idx].astype(np.float32)),
            "cond": torch.from_numpy(self.conds[idx].astype(np.float32)),
        }
        if self.dinos is not None:
            item["dino"] = torch.from_numpy(self.dinos[idx].astype(np.float32))
        if self.siglips is not None:
            item["siglip"] = torch.from_numpy(self.siglips[idx].astype(np.float32))
        if self.text_seq_store is not None and self.text_mask_store is not None:
            t_idx = int(self.orig_indices[idx]) // self.rot_divisor
            item["text_seq"] = torch.from_numpy(np.array(self.text_seq_store[t_idx], dtype=np.float32))
            item["text_mask"] = torch.from_numpy(np.array(self.text_mask_store[t_idx], dtype=bool))
        return item
