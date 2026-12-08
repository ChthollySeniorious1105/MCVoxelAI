"""
Pure-CPU V3 Native 96^3 Whole-Building Dataset Extractor.

Extracts 96x96x96 architectural builds (whole castles, courtyards, palaces, cathedrals,
airships, sculpted trees, and top-capped surface scenic landmarks) from a user-supplied directory:
  1. Standalone .litematic / .schem / .schematic / .nbt files
  2. Minecraft world archives (.zip / .7z / .rar — both 1.12.2 legacy & 1.13–1.21.11 Anvil)

Built-in V2 surgical anti-underground & anti-vanilla filter + exact 3D BLAKE2b deduplication!
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Dict, List, Set, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import DEFAULT_VOCAB
from mcvoxel.parsers import (
    VoxelCrop,
    extract_crops_from_mca_bytes,
    parse_litematic_bytes,
    parse_schem_bytes,
    parse_legacy_schematic_bytes,
    parse_vanilla_nbt_bytes,
    slice_volume_to_crops,
)
from mcvoxel.dataset import inflate_sparse_to_dense
from mcvoxel.exporter import render_4view_preview
from scripts.extract_dataset import ShardWriter, _serialize_crop
from scripts.curate_dataset import is_blacklisted_source

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROP_S = 96

REDSTONE_SKIP_HINTS = ("红石机械", "刷铁机", "刷怪塔", "农场", "自动", "全自动", "分类机", "生电", "机器", "farm", "duper", "sorter")
SCENIC_WORLD_KEYWORDS = (
    "mountain", "valley", "volcano", "cherry", "sakura", "garden", "forest", "island",
    "雪山", "世界树", "火山", "深谷", "花海", "樱花", "园林", "瀑布",
)

# Precompute natural rock/soil & foliage masks for strict anti-underground filtering
_ROCK_NAMES = {
    "stone", "deepslate", "cobbled_deepslate", "granite", "diorite", "andesite",
    "tuff", "calcite", "dirt", "coarse_dirt", "rooted_dirt", "gravel", "sand",
    "red_sand", "sandstone", "red_sandstone", "bedrock", "netherrack", "basalt",
    "mud", "clay", "soul_sand", "soul_soil", "dripstone_block", "amethyst_block",
    "budding_amethyst", "amethyst_cluster", "grass_block", "podzol", "mycelium",
    "short_grass", "tall_grass",
}
_IS_ROCK = np.array([
    (n in _ROCK_NAMES or n.endswith("_ore")) for n in DEFAULT_VOCAB.id_to_name
], dtype=bool)
_IS_FOLIAGE = np.array([
    any(k in n for k in ("leaves", "_log", "_wood", "moss", "azalea", "vine", "flower", "tulip", "poppy", "rose", "cherry", "bamboo", "mushroom"))
    for n in DEFAULT_VOCAB.id_to_name
], dtype=bool)
_IS_SNOW_WATER = np.array([
    any(k in n for k in ("snow", "ice", "water")) for n in DEFAULT_VOCAB.id_to_name
], dtype=bool)


def _voxel_hash_96(coords: np.ndarray, block_ids: np.ndarray) -> bytes:
    if coords.size == 0:
        return b"\x00" * 16
    c = coords.astype(np.int32)
    c = c - c.min(axis=0, keepdims=True)
    # 7 bits per axis (0..127) fits 96^3 cleanly inside uint32!
    keys = (c[:, 0] << 14) | (c[:, 1] << 7) | c[:, 2]
    order = np.argsort(keys)
    h = hashlib.blake2b(digest_size=16)
    h.update(keys[order].astype(np.uint32).tobytes())
    h.update(block_ids[order].astype(np.uint16).tobytes())
    return h.digest()


def _passes_v3_quality(crop: VoxelCrop, is_blueprint: bool = False) -> Tuple[bool, bool, float]:
    """
    Returns (keep, is_pure_scenic, scenic_score).
    Eliminates underground rock/amethyst cubes and vanilla outer-rim filler right at extraction time!
    """
    bids = crop.block_ids
    coords = crop.coords
    n = int(len(bids))
    if n < 200:
        return False, False, 0.0
    occ = float(crop.meta.get("occ_ratio", n / float(CROP_S ** 3)))
    cr = float(crop.meta.get("crafted_ratio", 0.0))
    cc = int(crop.meta.get("crafted_count", 0))
    vspan = int(crop.meta.get("vertical_span", 0))
    uniq = int(crop.meta.get("unique_blocks", 0))

    if is_blueprint:
        if occ > 0.72 and cr < 0.20:
            return False, False, 0.0
        return True, False, 10.0

    # Sky exposure: fraction of (x, z) columns not solidly capped at y >= 92
    top_y = np.full((CROP_S, CROP_S), -1, dtype=np.int16)
    np.maximum.at(top_y, (coords[:, 0], coords[:, 2]), coords[:, 1].astype(np.int16))
    sky_open = float((top_y < (CROP_S - 4)).mean())
    rock_ratio = float(_IS_ROCK[bids].sum()) / float(n)
    foliage_cnt = int(_IS_FOLIAGE[bids].sum())
    sw_cnt = int(_IS_SNOW_WATER[bids].sum())

    if cr >= 0.16 and cc >= 600 and occ <= 0.62:
        if sky_open < 0.15 and occ > 0.52 and rock_ratio > 0.65:
            return False, False, 0.0
        return True, False, 8.0 + cr * 4.0

    if cc >= 3000 and cr >= 0.08 and occ <= 0.56 and sky_open >= 0.35:
        return True, False, 6.0 + cr * 4.0

    # Scenic surface landscape check
    src = str(crop.meta.get("source", ""))
    is_scenic_world = any(k in src for k in SCENIC_WORLD_KEYWORDS)
    if sky_open >= 0.40 and occ <= 0.48 and vspan >= 28 and uniq >= 8 and (is_scenic_world or foliage_cnt >= 3500):
        if not (rock_ratio > 0.88 and foliage_cnt < 1500 and sw_cnt < 3000):
            sc = (foliage_cnt / 8000.0) + (sw_cnt / 12000.0) + (vspan / 96.0) + (uniq / 30.0)
            return True, True, sc

    return False, False, 0.0


def _worker_schematic_file(args: Tuple[str, str, bool]) -> List[Tuple[bytes, dict, bytes, bool, float]]:
    fpath, src_name, is_bp = args
    ext = os.path.splitext(fpath)[1].lower()
    try:
        with open(fpath, "rb") as f:
            data = f.read()
    except Exception:
        return []
    return _parse_and_slice_bytes(data, ext, src_name, is_bp)


def _parse_and_slice_bytes(data: bytes, ext: str, src_name: str, is_bp: bool) -> List[Tuple[bytes, dict, bytes, bool, float]]:
    vols: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if ext == ".litematic":
        for rname, b, s in parse_litematic_bytes(data, DEFAULT_VOCAB):
            vols.append((f"{src_name}#{rname}", b, s))
    elif ext == ".schem":
        p = parse_schem_bytes(data, DEFAULT_VOCAB)
        if p is not None:
            vols.append((src_name, p[0], p[1]))
    elif ext == ".schematic":
        p = parse_legacy_schematic_bytes(data, DEFAULT_VOCAB)
        if p is not None:
            vols.append((src_name, p[0], p[1]))
    elif ext == ".nbt":
        p = parse_vanilla_nbt_bytes(data, DEFAULT_VOCAB)
        if p is not None:
            vols.append((src_name, p[0], p[1]))

    out = []
    for sname, bv, sv in vols:
        crops = slice_volume_to_crops(bv, sv, DEFAULT_VOCAB, sname, stride=72, max_crops=20, crop_size=CROP_S)
        for c in crops:
            ok, is_sc, score = _passes_v3_quality(c, is_blueprint=is_bp)
            if ok:
                out.append((_serialize_crop(c), c.meta, _voxel_hash_96(c.coords, c.block_ids), is_sc, score))
    return out


def _worker_mca_bytes(args: Tuple[bytes, str, int]) -> List[Tuple[bytes, dict, bytes, bool, float]]:
    mca_bytes, src_name, max_crops = args
    crops = extract_crops_from_mca_bytes(
        mca_bytes, DEFAULT_VOCAB, source_name=src_name,
        max_crops_per_mca=max_crops, chunk_stride=5, max_vertical_slices=4, crop_size=CROP_S,
    )
    out = []
    for c in crops:
        ok, is_sc, score = _passes_v3_quality(c, is_blueprint=False)
        if ok:
            out.append((_serialize_crop(c), c.meta, _voxel_hash_96(c.coords, c.block_ids), is_sc, score))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 96^3 whole-building voxel shards from schematics and world archives.")
    parser.add_argument("--input", required=True, help="Input directory containing .litematic/.schem/.schematic/.nbt files or .zip/.7z/.rar worlds")
    parser.add_argument("--output", default=os.path.join(ROOT, "data", "v3_96_shards"), help="Output shard directory")
    parser.add_argument("--workers", type=int, default=8, help="Number of CPU worker processes")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.output, exist_ok=True)
    DEFAULT_VOCAB.save(os.path.join(args.output, "vocab.json"))

    writer = ShardWriter(args.output, shard_size=500)
    seen_hashes: Set[bytes] = set()
    scenic_count_by_world = collections.Counter()
    kept_by_stage = collections.Counter()
    dropped_dups = 0
    MAX_SCENIC_PER_WORLD = 40

    def _accept(rows, stage_key: str, world_key: str = ""):
        nonlocal dropped_dups
        # Sort scenic candidates best-first inside this batch
        rows.sort(key=lambda x: x[4], reverse=True)
        for raw, meta, h, is_sc, _ in rows:
            if h in seen_hashes:
                dropped_dups += 1
                continue
            if is_sc:
                wk = world_key or str(meta.get("source", "")).split("::")[0]
                if scenic_count_by_world[wk] >= MAX_SCENIC_PER_WORLD:
                    continue
                scenic_count_by_world[wk] += 1
            seen_hashes.add(h)
            meta["pool"] = stage_key
            writer.add(raw, meta)
            kept_by_stage[stage_key] += 1

    all_entries = sorted(os.listdir(args.input))
    tar_bin = shutil.which("tar")

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        # ------------------------------------------------------------------
        # Stage 1: Standalone blueprint files directly in --input
        # ------------------------------------------------------------------
        bp_tasks = []
        for fn in all_entries:
            if is_blacklisted_source(fn) or any(k in fn.lower() for k in REDSTONE_SKIP_HINTS):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".litematic", ".schem", ".schematic", ".nbt"):
                bp_tasks.append((os.path.join(args.input, fn), fn, True))
        if bp_tasks:
            futs = [pool.submit(_worker_schematic_file, t) for t in bp_tasks]
            for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="96^3 Standalone BPs"):
                try:
                    _accept(fut.result(), "standalone_bp")
                except Exception:
                    pass

        # ------------------------------------------------------------------
        # Stage 2: Clean world archives (.zip / .7z / .rar — both 1.12.2 & 1.13–1.21.11!)
        # ------------------------------------------------------------------
        archives = []
        for fn in all_entries:
            if is_blacklisted_source(fn):
                continue
            low = fn.lower()
            if any(k in low for k in ("arenapvp", "pvp", "ffa", "dropper")):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in (".zip", ".7z", ".rar"):
                fp = os.path.join(args.input, fn)
                archives.append((os.path.getsize(fp), fn, fp, ext))

        # Sort smallest-first so progress streams smoothly; cap mega-maps at 45 densest regions
        archives.sort()
        print(f"\n[Stage 2] Extracting 96^3 whole builds from {len(archives)} world archives (1.12.2–1.21.11)...")

        for sz, fn, fp, ext in tqdm(archives, desc="96^3 World Archives"):
            mca_tasks: List[Tuple[bytes, str, int]] = []
            bp_bytes_tasks: List[Tuple[bytes, str, str, bool]] = []
            tmp_d = ""
            try:
                if ext == ".zip":
                    with zipfile.ZipFile(fp, "r") as zf:
                        infos = [inf for inf in zf.infolist() if not inf.is_dir() and inf.file_size >= 128]
                        mcas = [
                            inf for inf in infos
                            if inf.filename.endswith(".mca")
                            and "entities/" not in inf.filename.lower()
                            and "poi/" not in inf.filename.lower()
                            and inf.file_size >= 8192
                        ]
                        mcas.sort(key=lambda x: x.file_size, reverse=True)
                        for inf in mcas[:45]:
                            mca_tasks.append((zf.read(inf.filename), f"{fn}::{inf.filename}", 10))
                        for inf in infos:
                            e2 = os.path.splitext(inf.filename)[1].lower()
                            if e2 in (".litematic", ".schem", ".schematic", ".nbt") and inf.file_size <= 32_000_000:
                                bp_bytes_tasks.append((zf.read(inf.filename), e2, f"{fn}::{inf.filename}", True))
                else:
                    tmp_d = tempfile.mkdtemp(prefix="v3_arc_")
                    if ext == ".7z":
                        try:
                            import py7zr
                            with py7zr.SevenZipFile(fp, mode="r") as z7:
                                z7.extractall(path=tmp_d)
                        except Exception:
                            if tar_bin:
                                subprocess.run([tar_bin, "-xf", fp, "-C", tmp_d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                    elif tar_bin:
                        subprocess.run([tar_bin, "-xf", fp, "-C", tmp_d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

                    mcas_disk = []
                    for dp, _, fns in os.walk(tmp_d):
                        for f2 in fns:
                            full2 = os.path.join(dp, f2)
                            rel2 = os.path.relpath(full2, tmp_d).replace("\\", "/")
                            e2 = os.path.splitext(f2)[1].lower()
                            if e2 == ".mca" and "entities/" not in rel2.lower() and "poi/" not in rel2.lower():
                                fsz = os.path.getsize(full2)
                                if fsz >= 8192:
                                    mcas_disk.append((fsz, full2, rel2))
                            elif e2 in (".litematic", ".schem", ".schematic", ".nbt"):
                                if os.path.getsize(full2) <= 32_000_000:
                                    with open(full2, "rb") as rf:
                                        bp_bytes_tasks.append((rf.read(), e2, f"{fn}::{rel2}", True))
                    mcas_disk.sort(reverse=True)
                    for _, full2, rel2 in mcas_disk[:45]:
                        with open(full2, "rb") as rf:
                            mca_tasks.append((rf.read(), f"{fn}::{rel2}", 10))

                if mca_tasks:
                    futs = [pool.submit(_worker_mca_bytes, t) for t in mca_tasks]
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            _accept(fut.result(), "worlds_96", world_key=fn)
                        except Exception:
                            pass
                if bp_bytes_tasks:
                    for data, e2, sname, is_bp in bp_bytes_tasks:
                        try:
                            _accept(_parse_and_slice_bytes(data, e2, sname, is_bp), "archive_bp", world_key=fn)
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                if tmp_d and os.path.isdir(tmp_d):
                    shutil.rmtree(tmp_d, ignore_errors=True)

    writer.close()
    elapsed = time.time() - t0
    stats = {
        "crop_size": CROP_S,
        "total_clean_96_crops": writer.total,
        "total_shards": writer.shard_idx,
        "kept_by_stage": dict(kept_by_stage),
        "dropped_duplicates_3d": dropped_dups,
        "elapsed_sec": round(elapsed, 1),
    }
    with open(os.path.join(args.output, "v3_96_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n=== V3 96^3 EXTRACTION COMPLETE in {elapsed/60:.1f} min ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
