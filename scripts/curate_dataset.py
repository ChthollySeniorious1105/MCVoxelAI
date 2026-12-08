"""
Surgical Stage 2 Dataset Curation & 3D Content-Hash Deduplication Pipeline.

Combines extracted shard pools, filters out non-architectural saves (minigames, parkour, PvP,
heavy modpacks, and optional user-supplied exclusion lists), removes exact 3D voxel duplicates
via BLAKE2b hashing on normalized `(coords, block_ids)`, and writes a clean curated shard pool
ready for Stage 2 DiT pretraining.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from typing import Dict, List, Set, Tuple
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import DEFAULT_VOCAB
from scripts.extract_dataset import ShardWriter

# Optional user-extensible whitelist & generic non-architectural blacklist keywords
WHITELIST_SUBSTRINGS: Tuple[str, ...] = ()

# Generic non-architectural save types (minigames, parkour, PvP, skyblock, heavy modpacks)
BLACKLIST_SUBSTRINGS: Tuple[str, ...] = (
    "parkour",
    "bedwars",
    "skywars",
    "oneblock",
    "minigame",
    "minigames",
    "pvp",
    "kbffa",
    "duel",
    "bridging",
    "rankup",
    "mrpack",
    "跑酷",
    "起床战争",
    "空岛战争",
    "天坑",
    "极限生存",
    "粒子烟花",
    "三维分形",
    "火柴盒",
)


def is_blacklisted_source(
    source_str: str,
    extra_blacklist: Tuple[str, ...] = (),
    extra_whitelist: Tuple[str, ...] = (),
) -> bool:
    low = source_str.lower()
    wl = WHITELIST_SUBSTRINGS + extra_whitelist
    if any(w.lower() in low for w in wl):
        return False
    bl = BLACKLIST_SUBSTRINGS + extra_blacklist
    return any(b.lower() in low for b in bl)


def voxel_content_hash(coords: np.ndarray, block_ids: np.ndarray) -> bytes:
    """
    Translation-invariant exact 3D voxel content hash (16-byte BLAKE2b).
    Catches identical structures even if extracted from different archives, formats,
    or shifted slightly inside the 64^3 cube!
    """
    if coords.size == 0:
        return b"\x00" * 16
    c = coords.astype(np.int32)
    c = c - c.min(axis=0, keepdims=True)
    # Lexicographic sort by (x, y, z) -> canonical byte representation
    keys = (c[:, 0] << 12) | (c[:, 1] << 6) | c[:, 2]
    order = np.argsort(keys)
    h = hashlib.blake2b(digest_size=16)
    h.update(keys[order].astype(np.uint32).tobytes())
    h.update(block_ids[order].astype(np.uint16).tobytes())
    return h.digest()


def load_manifest_map(shard_dir: str) -> Dict[str, Dict[str, object]]:
    """Map 'sample_0000123.npz' -> manifest metadata record."""
    mpath = os.path.join(shard_dir, "manifest.jsonl")
    m: Dict[str, Dict[str, object]] = {}
    if not os.path.exists(mpath):
        return m
    with open(mpath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                sid = int(rec["id"])
                m[f"sample_{sid:07d}.npz"] = rec
            except Exception:
                continue
    return m


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Curate and 3D-deduplicate voxel shards for Stage 2 DiT.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            os.path.join(root, "data", "open_shards"),
            os.path.join(root, "data", "full_shards"),
        ],
        help="Input shard dirs in priority order",
    )
    parser.add_argument("--output", default=os.path.join(root, "data", "curated_stage2_shards"))
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--exclude-keywords", nargs="*", default=[], help="Additional source substring exclusions")
    parser.add_argument("--include-keywords", nargs="*", default=[], help="Additional source substring whitelist overrides")
    args = parser.parse_args()
    extra_bl = tuple(args.exclude_keywords)
    extra_wl = tuple(args.include_keywords)

    t0 = time.time()
    os.makedirs(args.output, exist_ok=True)
    DEFAULT_VOCAB.save(os.path.join(args.output, "vocab.json"))

    writer = ShardWriter(args.output, shard_size=args.shard_size)
    seen_hashes: Set[bytes] = set()

    dropped_blacklist = collections.Counter()
    dropped_dups = 0
    kept_by_pool = collections.Counter()

    for pool_dir in args.inputs:
        if not os.path.isdir(pool_dir):
            print(f"[SKIP] Missing dir: {pool_dir}")
            continue
        pool_name = os.path.basename(pool_dir.rstrip("\\/"))
        manifest_map = load_manifest_map(pool_dir)
        tar_files = sorted(glob.glob(os.path.join(pool_dir, "*.tar")))
        # Avoid double-reading merged shard_open inside full_shards
        if pool_name == "full_shards":
            tar_files = [t for t in tar_files if not os.path.basename(t).startswith("shard_open")]

        print(f"\nCurating pool: {pool_name} ({len(tar_files)} shards)...")
        for tp in tqdm(tar_files, desc=pool_name):
            with tarfile.open(tp, "r") as tf:
                for mem in tf.getmembers():
                    if not (mem.isfile() and mem.name.endswith(".npz")):
                        continue
                    meta = dict(manifest_map.get(mem.name, {"source": f"{pool_name}/{os.path.basename(tp)}::{mem.name}"}))
                    src = str(meta.get("source", ""))
                    src_top = src.split("::")[0]
                    if is_blacklisted_source(src, extra_blacklist=extra_bl, extra_whitelist=extra_wl):
                        dropped_blacklist[src_top] += 1
                        continue

                    fobj = tf.extractfile(mem)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    try:
                        with np.load(io.BytesIO(raw)) as z:
                            h = voxel_content_hash(z["coords"], z["block_ids"])
                    except Exception:
                        continue

                    if h in seen_hashes:
                        dropped_dups += 1
                        continue
                    seen_hashes.add(h)

                    meta["pool"] = pool_name
                    meta.pop("id", None)
                    meta.pop("shard", None)
                    writer.add(raw, meta)
                    kept_by_pool[pool_name] += 1

    writer.close()

    elapsed = time.time() - t0
    summary = {
        "total_curated_crops": writer.total,
        "total_shards": writer.shard_idx,
        "kept_by_pool": dict(kept_by_pool),
        "dropped_duplicates_3d": dropped_dups,
        "dropped_blacklist_total": sum(dropped_blacklist.values()),
        "dropped_blacklist_sources": dict(dropped_blacklist.most_common()),
        "elapsed_sec": round(elapsed, 2),
    }
    with open(os.path.join(args.output, "curation_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== CURATION COMPLETE in {elapsed:.1f}s ===")
    print(f"Total clean unique crops: {writer.total} ({writer.shard_idx} shards) -> {args.output}")
    print(f"Kept by pool: {dict(kept_by_pool)}")
    print(f"Dropped 3D exact duplicates: {dropped_dups}")
    print(f"Dropped survival/minigame/modpack crops: {sum(dropped_blacklist.values())} across {len(dropped_blacklist)} sources")


if __name__ == "__main__":
    main()
