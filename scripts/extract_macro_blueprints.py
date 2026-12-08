"""
Ouranos 3.0 / 4.0 — Phase 1 Level-1 Macro Architectural Masterplan Extractor.

Scans world archives (.zip Anvil .mca regions) and large schematics (.litematic / .schem) inside
a user-supplied `--source-dir` on lightweight CPU workers and extracts clean
8-channel 64x64 2.5D Macro Architectural Masterplans (`512x512` or `1024x1024` footprints):
  ch 0: ground_y       (normalized terrain base elevation / 256)
  ch 1: peak_y         (normalized highest architectural/mountain peak / 256)
  ch 2: solid_density  (column fill massing fraction)
  ch 3: crafted_ratio  (man-made architecture density: palaces, citadels, streets, bridges)
  ch 4: water_ratio    (rivers, lakes, moats, canals)
  ch 5: foliage_ratio  (trees, cherry groves, parks, gardens)
  ch 6: surface_warmth ((R - B) / 255 in [-1, 1] of top exposed blocks)
  ch 7: surface_luma   ((R + G + B) / 765 in [0, 1] of top exposed blocks)

Output: `data/macro_blueprints/blueprints.npz` + visual masterplan contact sheet PNG!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import math
import os
import struct
import sys
import time
import zipfile
import zlib
import gzip
import io
from typing import Dict, List, Optional, Tuple
import numpy as np
import nbtlib
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.parsers import (
    _parse_chunk_sections,
    parse_litematic_bytes,
    parse_schem_bytes,
)

SKIP_SUBSTRINGS: Tuple[str, ...] = ("mrpack",)


def _build_semantic_luts(vocab: BlockVocab) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v = vocab.size
    is_water = np.zeros(v, dtype=bool)
    is_foliage = np.zeros(v, dtype=bool)
    warmth = np.zeros(v, dtype=np.float32)
    luma = np.zeros(v, dtype=np.float32)
    for i, name in enumerate(vocab.id_to_name):
        if i == 0:
            continue
        low = name.lower()
        if "water" in low or "ice" in low or "kelp" in low or "seagrass" in low:
            is_water[i] = True
        if "leaves" in low or "sapling" in low or "vine" in low or "moss" in low or "azalea" in low or "grass" in low and "block" not in low:
            is_foliage[i] = True
        r, g, b = vocab.colors[i].astype(np.float32) / 255.0
        warmth[i] = r - b
        luma[i] = (r + g + b) / 3.0
    return is_water, is_foliage, warmth, luma


_IS_WATER, _IS_FOLIAGE, _WARMTH, _LUMA = _build_semantic_luts(DEFAULT_VOCAB)


def _is_valid_region_mca(name: str) -> bool:
    low = name.lower().replace("\\", "/")
    if not low.endswith(".mca"):
        return False
    if "poi/" in low or "entities/" in low or "dim-1/" in low or "dim1/" in low:
        return False
    bn = os.path.basename(low)
    return bn.startswith("r.") and len(bn.split(".")) == 4


def _volume_to_macro64(
    block_vol: np.ndarray,
    vocab: BlockVocab = DEFAULT_VOCAB,
) -> Optional[np.ndarray]:
    """Downsample an arbitrary [X, Y, Z] schematic volume into an 8x64x64 2.5D architectural masterplan."""
    sx, sy, sz = block_vol.shape
    if sx < 48 or sz < 48 or sy < 6:
        return None
    occ = block_vol > 0
    if int(occ.sum()) < 2000:
        return None

    # Compute per-(x,z) column statistics vectorized in O(X*Y*Z)
    has_any = occ.any(axis=1)  # [X, Z]
    if float(has_any.mean()) < 0.06:
        return None

    # Top and bottom Y indices per column
    rev_occ = occ[:, ::-1, :]
    top_y = (sy - 1) - np.argmax(rev_occ, axis=1)
    top_y = np.where(has_any, top_y, 0).astype(np.float32)
    bot_y = np.argmax(occ, axis=1)
    bot_y = np.where(has_any, bot_y, 0).astype(np.float32)

    # Top exposed block ID per column
    xs_idx, zs_idx = np.meshgrid(np.arange(sx), np.arange(sz), indexing="ij")
    top_bid = np.where(has_any, block_vol[xs_idx, top_y.astype(np.intp), zs_idx], 0)

    col_solid = occ.sum(axis=1).astype(np.float32)  # [X, Z]
    crafted_cnt = vocab.is_crafted[block_vol].sum(axis=1).astype(np.float32)
    water_cnt = _IS_WATER[block_vol].sum(axis=1).astype(np.float32)
    foliage_cnt = _IS_FOLIAGE[block_vol].sum(axis=1).astype(np.float32)

    crafted_total = float(crafted_cnt.sum())
    if crafted_total < 400:
        return None

    # Pad to square centered footprint so aspect ratio is preserved cleanly
    side = max(sx, sz)
    plane = np.zeros((8, side, side), dtype=np.float32)
    ox = (side - sx) // 2
    oz = (side - sz) // 2
    denom = np.maximum(col_solid, 1.0)
    base_y0 = float(np.percentile(bot_y[has_any], 10)) if has_any.any() else 0.0

    plane[0, ox:ox + sx, oz:oz + sz] = np.clip((bot_y - base_y0) / 128.0, 0.0, 1.0) * has_any
    plane[1, ox:ox + sx, oz:oz + sz] = np.clip((top_y - base_y0) / 256.0, 0.0, 1.0) * has_any
    plane[2, ox:ox + sx, oz:oz + sz] = np.clip(col_solid / max(float(sy), 32.0), 0.0, 1.0)
    plane[3, ox:ox + sx, oz:oz + sz] = np.clip(crafted_cnt / denom, 0.0, 1.0)
    plane[4, ox:ox + sx, oz:oz + sz] = np.clip(water_cnt / denom, 0.0, 1.0)
    plane[5, ox:ox + sx, oz:oz + sz] = np.clip(foliage_cnt / denom, 0.0, 1.0)
    plane[6, ox:ox + sx, oz:oz + sz] = _WARMTH[top_bid]
    plane[7, ox:ox + sx, oz:oz + sz] = _LUMA[top_bid]

    # Bilinear/area downsample [8, side, side] -> [8, 64, 64]
    out = np.zeros((8, 64, 64), dtype=np.float32)
    for c in range(8):
        im = Image.fromarray(plane[c], mode="F").resize((64, 64), resample=Image.BILINEAR)
        out[c] = np.asarray(im, dtype=np.float32)
    return out


def _mca_region_to_macro64(raw: bytes, vocab: BlockVocab = DEFAULT_VOCAB) -> Optional[np.ndarray]:
    """
    Fast vectorized extraction of an 8x64x64 architectural masterplan from a full 512x512 Anvil .mca region!
    Each cell (gx, gz) in 64x64 corresponds to an 8x8-block architectural parcel (2x2 per 16x16 chunk).
    """
    if len(raw) < 8192:
        return None
    out = np.zeros((8, 64, 64), dtype=np.float32)
    valid_chunks = 0
    crafted_chunks = 0
    y_samples: List[float] = []

    for cz in range(32):
        for cx in range(32):
            idx = cx + cz * 32
            loc = struct.unpack(">I", raw[idx * 4:idx * 4 + 4])[0]
            offset = (loc >> 8) * 4096
            sec_cnt = loc & 0xFF
            if offset == 0 or sec_cnt == 0 or offset + 5 > len(raw):
                continue
            length = struct.unpack(">I", raw[offset:offset + 4])[0]
            ctype = raw[offset + 4]
            if length <= 1 or offset + 4 + length > len(raw):
                continue
            cdata = raw[offset + 5:offset + 4 + length]
            try:
                if ctype == 2:
                    nbt_raw = zlib.decompress(cdata)
                elif ctype == 1:
                    nbt_raw = gzip.decompress(cdata)
                else:
                    continue
                parsed = _parse_chunk_sections(nbt_raw, vocab)
            except Exception:
                continue
            if parsed is None:
                continue
            sections, crafted_cnt, _, _ = parsed
            if not sections:
                continue

            valid_chunks += 1
            if crafted_cnt >= 32:
                crafted_chunks += 1

            # Aggregate 4 sub-parcels (8x8 each) inside this 16x16 chunk -> 64x64 grid!
            s_keys = sorted(sections.keys())
            min_sy, max_sy = s_keys[0], s_keys[-1]
            # Build compact [16, H, 16] stack for this chunk
            h_sec = max_sy - min_sy + 1
            if h_sec > 32:
                # Focus around the top 32 sections (512 blocks)
                min_sy = max_sy - 31
                h_sec = 32
            vol = np.zeros((16, h_sec * 16, 16), dtype=np.uint16)
            for sy, (sb, _) in sections.items():
                if sy < min_sy or sy > max_sy:
                    continue
                ly = (sy - min_sy) * 16
                vol[:, ly:ly + 16, :] = sb

            occ = vol > 0
            H = vol.shape[1]
            for sub_x in (0, 1):
                for sub_z in (0, 1):
                    sub_v = vol[sub_x * 8:(sub_x + 1) * 8, :, sub_z * 8:(sub_z + 1) * 8]
                    sub_o = occ[sub_x * 8:(sub_x + 1) * 8, :, sub_z * 8:(sub_z + 1) * 8]
                    has = sub_o.any(axis=1)
                    if not has.any():
                        continue
                    top_l = (H - 1) - np.argmax(sub_o[:, ::-1, :], axis=1)
                    bot_l = np.argmax(sub_o, axis=1)
                    top_w = top_l[has].astype(np.float32) + min_sy * 16.0
                    bot_w = bot_l[has].astype(np.float32) + min_sy * 16.0
                    gx, gz = cx * 2 + sub_x, cz * 2 + sub_z
                    mean_top = float(top_w.mean())
                    mean_bot = float(bot_w.mean())
                    y_samples.append(mean_bot)

                    xs_i, zs_i = np.nonzero(has)
                    tbids = sub_v[xs_i, top_l[xs_i, zs_i], zs_i]
                    n_occ = float(sub_o.sum())
                    out[0, gx, gz] = mean_bot
                    out[1, gx, gz] = mean_top
                    out[2, gx, gz] = min(1.0, n_occ / (64.0 * 96.0))
                    out[3, gx, gz] = float(vocab.is_crafted[sub_v].sum()) / max(n_occ, 1.0)
                    out[4, gx, gz] = float(_IS_WATER[sub_v].sum()) / max(n_occ, 1.0)
                    out[5, gx, gz] = float(_IS_FOLIAGE[sub_v].sum()) / max(n_occ, 1.0)
                    out[6, gx, gz] = float(_WARMTH[tbids].mean())
                    out[7, gx, gz] = float(_LUMA[tbids].mean())

    if crafted_chunks < 6 or valid_chunks < 20 or not y_samples:
        return None

    # Normalize heights relative to world ground baseline (10th percentile) into [0, 1] over 256 blocks
    base_y = float(np.percentile(y_samples, 10))
    active = out[2] > 0
    out[0] = np.where(active, np.clip((out[0] - base_y) / 128.0, 0.0, 1.0), 0.0)
    out[1] = np.where(active, np.clip((out[1] - base_y) / 256.0, 0.0, 1.0), 0.0)
    return out


def _process_file(path: str) -> List[Tuple[np.ndarray, str, int]]:
    """Worker: extract macro 64x64x8 masterplans from a single .zip / .litematic / .schem file."""
    base = os.path.basename(path)
    low = base.lower()
    if any(s in low for s in SKIP_SUBSTRINGS):
        return []
    results: List[Tuple[np.ndarray, str, int]] = []
    ext = os.path.splitext(low)[1]
    try:
        if ext == ".litematic":
            with open(path, "rb") as f:
                regs = parse_litematic_bytes(f.read(), DEFAULT_VOCAB)
            for rname, bv, _ in regs:
                mp = _volume_to_macro64(bv)
                if mp is not None:
                    results.append((mp, f"{base}::{rname}", int(max(bv.shape[0], bv.shape[2]))))
        elif ext == ".schem":
            with open(path, "rb") as f:
                res = parse_schem_bytes(f.read(), DEFAULT_VOCAB)
            if res is not None:
                mp = _volume_to_macro64(res[0])
                if mp is not None:
                    results.append((mp, base, int(max(res[0].shape[0], res[0].shape[2]))))
        elif ext == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                mcas = [
                    inf for inf in zf.infolist()
                    if not inf.is_dir() and 16_384 <= inf.file_size <= 40 * 1024 * 1024 and _is_valid_region_mca(inf.filename)
                ]
                mcas.sort(key=lambda x: x.file_size, reverse=True)
                for inf in mcas[:6]:  # top 6 richest 512x512 regions per mega-world!
                    try:
                        mp = _mca_region_to_macro64(zf.read(inf))
                        if mp is not None:
                            results.append((mp, f"{base}::{os.path.basename(inf.filename)}", 512))
                    except Exception:
                        continue
    except Exception:
        pass
    return results


def render_macro_blueprint_rgb(mp: np.ndarray, size: int = 192) -> Image.Image:
    """Visualize an 8x64x64 Macro Architectural Masterplan as a crisp architectural topo-color map."""
    h_peak = np.clip(mp[1], 0.0, 1.0)
    crafted = np.clip(mp[3], 0.0, 1.0)
    water = np.clip(mp[4], 0.0, 1.0)
    foliage = np.clip(mp[5], 0.0, 1.0)
    warm = np.clip(mp[6], -1.0, 1.0)
    luma = np.clip(mp[7], 0.0, 1.0)

    # Architectural topo palette: water=deep blue, foliage=emerald, crafted=warm gold/coral shaded by height!
    r = np.clip(0.15 + 0.55 * luma + 0.35 * crafted + 0.25 * np.maximum(0, warm) - 0.35 * water - 0.20 * foliage, 0, 1)
    g = np.clip(0.15 + 0.50 * luma + 0.15 * h_peak + 0.35 * foliage - 0.10 * water, 0, 1)
    b = np.clip(0.18 + 0.45 * luma + 0.55 * water - 0.25 * np.maximum(0, warm) - 0.15 * foliage, 0, 1)
    # Height contour highlight
    shade = 0.55 + 0.65 * h_peak
    rgb = np.stack([r * shade, g * shade, b * shade], axis=-1)
    rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), resample=Image.NEAREST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 64x64x8 Macro Architectural Masterplans from giant maps")
    parser.add_argument("--source-dir", required=True, help="Directory containing .zip worlds or .litematic/.schem files")
    parser.add_argument("--output-dir", required=True, help="data/macro_blueprints")
    parser.add_argument("--workers", type=int, default=4, help="Keep <=4 while GPU trains to avoid I/O contention")
    parser.add_argument("--max-files", type=int, default=450)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    files = []
    for ext in ("*.zip", "*.litematic", "*.schem"):
        files.extend(glob.glob(os.path.join(args.source_dir, "**", ext), recursive=True))
    files = sorted(set(files))[:args.max_files]
    print(f"Scanning {len(files)} giant reference maps on {args.workers} CPU workers...")

    maps: List[np.ndarray] = []
    names: List[str] = []
    scales: List[int] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(_process_file, files), 1):
            for mp, nm, sc in res:
                maps.append(mp.astype(np.float16))
                names.append(nm)
                scales.append(sc)
            if i % 40 == 0 or i == len(files):
                print(f"  Scanned {i}/{len(files)} files -> {len(maps)} macro blueprints ({time.time() - t0:.1f}s)")

    if not maps:
        print("No valid macro blueprints found!")
        return

    arr = np.stack(maps, axis=0)  # [N, 8, 64, 64] fp16
    out_npz = os.path.join(args.output_dir, "blueprints.npz")
    np.savez_compressed(
        out_npz,
        maps=arr,
        names=np.array(names, dtype=object),
        scales=np.array(scales, dtype=np.int32),
    )

    # Save 4x4 visual contact sheet of extracted masterplans
    n_show = min(16, len(arr))
    tile = 160
    grid = Image.new("RGB", (tile * 4, tile * 4), (12, 14, 18))
    step_s = max(1, len(arr) // n_show)
    for k in range(n_show):
        im = render_macro_blueprint_rgb(arr[k * step_s].astype(np.float32), size=tile)
        r, c = divmod(k, 4)
        grid.paste(im, (c * tile, r * tile))
    grid.save(os.path.join(args.output_dir, "preview_grid.png"))
    print(f"Done in {time.time() - t0:.1f}s! Saved {len(arr)} macro 64x64x8 masterplans -> {out_npz}")


if __name__ == "__main__":
    main()
