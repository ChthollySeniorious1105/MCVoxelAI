"""
High-speed vectorized parsers for Minecraft world & schematic formats:
  - Java Edition Anvil .mca (1.13–1.21.11+, both padded & spanning bit-arrays)
  - Sponge Schematic .schem (v2 & v3)
  - Litematica .litematic
  - Vanilla Structure .nbt
  - Direct ZIP / 7Z streaming (no need to unpack 100GB of archives to disk!)

Includes an intelligent Architectural Hotspot Cropper for .mca region files so that
vanilla flat grass / ocean / solid underground stone are skipped in microseconds while
crafted buildings, towns, and sculpted landscapes are extracted cleanly centered into 64^3 cubes.
"""

from __future__ import annotations

import gzip
import io
import math
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Tuple
import numpy as np
import nbtlib

from .vocab import BlockVocab, DEFAULT_VOCAB, encode_geom_state, parse_block_string
from .legacy_lut import get_legacy_luts

CROP_SIZE = 64


@dataclass
class VoxelCrop:
    """Compact sparse representation of a 64x64x64 Minecraft crop."""
    coords: np.ndarray        # uint8 [N, 3] in (x, y, z) order, 0..63
    block_ids: np.ndarray     # uint16 [N]
    geom_states: np.ndarray   # uint8 [N]
    meta: Dict[str, object]


def dense_to_sparse_crop(
    block_grid: np.ndarray,
    state_grid: np.ndarray,
    vocab: BlockVocab,
    meta: Optional[Dict[str, object]] = None,
    min_occupied_ratio: float = 0.012,
    max_occupied_ratio: float = 0.80,
    min_crafted_blocks: int = 80,
    min_unique_blocks: int = 4,
    min_vertical_span: int = 4,
    crop_size: Optional[int] = None,
) -> Optional[VoxelCrop]:
    """Validate architectural quality of an (S, S, S) [x, y, z] cube (64^3 or 96^3) and convert to sparse."""
    S = int(crop_size) if crop_size is not None else int(block_grid.shape[0])
    assert block_grid.shape == (S, S, S)
    nz = block_grid > 0
    occ_count = int(nz.sum())
    total = S ** 3
    occ_ratio = occ_count / total
    if occ_ratio < min_occupied_ratio or occ_ratio > max_occupied_ratio:
        return None

    xs, ys, zs = np.nonzero(nz)
    v_span = int(ys.max() - ys.min()) + 1
    if v_span < min_vertical_span:
        return None

    bids = block_grid[xs, ys, zs].astype(np.uint16, copy=False)
    states = state_grid[xs, ys, zs].astype(np.uint8, copy=False)

    uniq = np.unique(bids)
    if len(uniq) < min_unique_blocks:
        return None

    crafted_mask = vocab.is_crafted[bids]
    crafted_count = int(crafted_mask.sum())
    crafted_ratio = crafted_count / max(occ_count, 1)

    # Accept either crafted architecture OR rich sculpted natural landscape (high vertical relief + diverse palette)
    is_arch = crafted_count >= min_crafted_blocks
    is_scenic_terrain = (v_span >= 18 and len(uniq) >= 8 and crafted_count >= 15)
    if not (is_arch or is_scenic_terrain):
        return None

    # Re-ground if the entire structure is floating high up inside the S^3 cube
    y_min = int(ys.min())
    if y_min > 4:
        ys = ys - y_min

    coords = np.stack([xs, ys, zs], axis=-1).astype(np.uint8)
    m = dict(meta or {})
    m.update({
        "crop_size": S,
        "occ_count": occ_count,
        "occ_ratio": round(occ_ratio, 4),
        "crafted_count": crafted_count,
        "crafted_ratio": round(crafted_ratio, 4),
        "unique_blocks": int(len(uniq)),
        "vertical_span": v_span,
        "category": "architecture" if crafted_ratio >= 0.08 or crafted_count >= 250 else "terrain_mixed",
    })
    return VoxelCrop(coords=coords, block_ids=bids, geom_states=states, meta=m)


def slice_volume_to_crops(
    block_vol: np.ndarray,
    state_vol: np.ndarray,
    vocab: BlockVocab,
    source_name: str,
    stride: int = 48,
    max_crops: int = 40,
    crop_size: int = CROP_SIZE,
) -> List[VoxelCrop]:
    """Convert an arbitrary (X, Y, Z) schematic volume into centered/tiled S^3 VoxelCrops."""
    S = int(crop_size)
    sx, sy, sz = block_vol.shape
    if sx == 0 or sy == 0 or sz == 0:
        return []

    crops: List[VoxelCrop] = []

    # Small/medium structure: center horizontally, ground at y=0
    if sx <= S and sy <= S and sz <= S:
        bg = np.zeros((S, S, S), dtype=np.uint16)
        sg = np.zeros((S, S, S), dtype=np.uint8)
        ox = (S - sx) // 2
        oz = (S - sz) // 2
        oy = 0
        bg[ox:ox + sx, oy:oy + sy, oz:oz + sz] = block_vol
        sg[ox:ox + sx, oy:oy + sy, oz:oz + sz] = state_vol
        c = dense_to_sparse_crop(
            bg, sg, vocab,
            meta={"source": source_name, "origin": [0, 0, 0], "orig_size": [sx, sy, sz]},
            min_occupied_ratio=0.002 if S >= 96 else 0.004,
            min_crafted_blocks=40,
            min_unique_blocks=3,
            min_vertical_span=4,
            crop_size=S,
        )
        if c is not None:
            crops.append(c)
        return crops

    # Large schematic: tile active regions with stride
    xs = list(range(0, max(1, sx - S + 1), stride))
    if sx > S and xs[-1] != sx - S:
        xs.append(sx - S)
    ys = list(range(0, max(1, sy - S + 1), stride))
    if sy > S and ys[-1] != sy - S:
        ys.append(sy - S)
    zs = list(range(0, max(1, sz - S + 1), stride))
    if sz > S and zs[-1] != sz - S:
        zs.append(sz - S)

    min_sub_blocks = 5000 if S >= 96 else 3000
    for x0 in xs:
        for z0 in zs:
            for y0 in ys:
                x1 = min(sx, x0 + S)
                y1 = min(sy, y0 + S)
                z1 = min(sz, z0 + S)
                sub_b = block_vol[x0:x1, y0:y1, z0:z1]
                if int((sub_b > 0).sum()) < min_sub_blocks:
                    continue
                bg = np.zeros((S, S, S), dtype=np.uint16)
                sg = np.zeros((S, S, S), dtype=np.uint8)
                dx, dy, dz = sub_b.shape
                ox = (S - dx) // 2 if sx < S else 0
                oz = (S - dz) // 2 if sz < S else 0
                bg[ox:ox + dx, 0:dy, oz:oz + dz] = sub_b
                sg[ox:ox + dx, 0:dy, oz:oz + dz] = state_vol[x0:x1, y0:y1, z0:z1]
                c = dense_to_sparse_crop(
                    bg, sg, vocab,
                    meta={"source": source_name, "origin": [x0, y0, z0]},
                    min_occupied_ratio=0.005 if S >= 96 else 0.012,
                    crop_size=S,
                )
                if c is not None:
                    crops.append(c)
                    if len(crops) >= max_crops:
                        return crops
    return crops


# ---------------------------------------------------------------------------
# 1. Bit-array unpackers (vectorized NumPy)
# ---------------------------------------------------------------------------

def _unpack_padded_longs(longs_raw, bits: int, count: int) -> np.ndarray:
    """Minecraft 1.16+ Anvil padded packing (values never cross 64-bit boundaries)."""
    arr = np.asarray(longs_raw, dtype=np.int64).view(np.uint64)
    vals_per_long = 64 // bits
    mask = np.uint64((1 << bits) - 1)
    shifts = np.arange(vals_per_long, dtype=np.uint64) * np.uint64(bits)
    out = ((arr[:, None] >> shifts[None, :]) & mask).reshape(-1)
    if out.size < count:
        pad = np.zeros(count - out.size, dtype=np.uint64)
        out = np.concatenate([out, pad])
    return out[:count].astype(np.int32, copy=False)


def _unpack_spanning_longs(longs_raw, bits: int, count: int) -> np.ndarray:
    """Minecraft 1.13-1.15 Anvil & Litematica spanning bit-packing."""
    arr = np.asarray(longs_raw, dtype=np.int64).view(np.uint64)
    if arr.size == 0:
        return np.zeros(count, dtype=np.int32)
    idx = np.arange(count, dtype=np.int64)
    start_bit = idx * bits
    long_idx = start_bit // 64
    bit_off = (start_bit % 64).astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)

    safe_idx = np.minimum(long_idx, arr.size - 1)
    low = arr[safe_idx] >> bit_off

    spans = (bit_off + np.uint64(bits)) > np.uint64(64)
    if np.any(spans):
        next_idx = np.minimum(long_idx[spans] + 1, arr.size - 1)
        high_shift = np.uint64(64) - bit_off[spans]
        low[spans] = low[spans] | (arr[next_idx] << high_shift)

    return (low & mask).astype(np.int32, copy=False)


def _decode_varints(buf: bytes, expected: int) -> np.ndarray:
    """Decode Sponge .schem varint BlockData into int32 array."""
    raw = np.frombuffer(buf, dtype=np.uint8)
    # Ultra-fast path: all palette indices < 128 (single-byte varints)
    if raw.size == expected and not np.any(raw & 0x80):
        return raw.astype(np.int32)
    out = np.empty(expected, dtype=np.int32)
    i = 0
    n = len(buf)
    pos = 0
    while i < expected and pos < n:
        val = 0
        shift = 0
        while pos < n:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        out[i] = val
        i += 1
    if i < expected:
        out[i:] = 0
    return out


# ---------------------------------------------------------------------------
# 2. Sponge .schem (v2 & v3) Parser
# ---------------------------------------------------------------------------

def parse_schem_bytes(
    data: bytes, vocab: BlockVocab = DEFAULT_VOCAB
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse Sponge v2 or v3 .schem bytes -> (block_ids[X,Y,Z], geom_states[X,Y,Z])."""
    try:
        if data[:2] == b"\x1f\x8b":
            raw = gzip.decompress(data)
        else:
            raw = data
        nbt = nbtlib.File.parse(io.BytesIO(raw))
    except Exception:
        return None

    # Sponge v3 nests under "Schematic"
    root = nbt.get("Schematic", nbt)
    if "Width" not in root or "Height" not in root or "Length" not in root:
        return None
    w = int(root["Width"])
    h = int(root["Height"])
    l = int(root["Length"])
    if w <= 0 or h <= 0 or l <= 0 or w * h * l > 64_000_000:
        return None

    if "Blocks" in root and isinstance(root["Blocks"], dict) and "Palette" in root["Blocks"]:
        # Sponge v3
        palette_nbt = root["Blocks"]["Palette"]
        block_data = bytes(root["Blocks"]["Data"])
    elif "Palette" in root and "BlockData" in root:
        # Sponge v2
        palette_nbt = root["Palette"]
        block_data = bytes(root["BlockData"])
    else:
        return None

    max_idx = max((int(v) for v in palette_nbt.values()), default=0)
    lut_bid = np.zeros(max_idx + 1, dtype=np.uint16)
    lut_state = np.zeros(max_idx + 1, dtype=np.uint8)
    for bstr, idx in palette_nbt.items():
        ii = int(idx)
        name, props = parse_block_string(str(bstr))
        bid = vocab.encode_name(name)
        lut_bid[ii] = bid
        if bid > 0:
            lut_state[ii] = encode_geom_state(vocab.decode_id(bid), props)

    indices = _decode_varints(block_data, w * h * l)
    np.clip(indices, 0, max_idx, out=indices)
    # Sponge order: (y * Length + z) * Width + x -> transpose to [x, y, z]
    grid_yzx = indices.reshape(h, l, w)
    bids = lut_bid[grid_yzx].transpose(2, 0, 1).copy()
    states = lut_state[grid_yzx].transpose(2, 0, 1).copy()
    return bids, states


# ---------------------------------------------------------------------------
# 3. Litematica .litematic Parser
# ---------------------------------------------------------------------------

def parse_litematic_bytes(
    data: bytes, vocab: BlockVocab = DEFAULT_VOCAB
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Parse .litematic bytes -> list of (region_name, block_ids[X,Y,Z], geom_states[X,Y,Z])."""
    results: List[Tuple[str, np.ndarray, np.ndarray]] = []
    try:
        raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        nbt = nbtlib.File.parse(io.BytesIO(raw))
    except Exception:
        return results

    regions = nbt.get("Regions")
    if not regions:
        return results

    for rname, reg in regions.items():
        try:
            sz = reg["Size"]
            w, h, l = abs(int(sz["x"])), abs(int(sz["y"])), abs(int(sz["z"]))
            if w == 0 or h == 0 or l == 0 or w * h * l > 64_000_000:
                continue
            palette = reg["BlockStatePalette"]
            lut_bid = np.zeros(len(palette), dtype=np.uint16)
            lut_state = np.zeros(len(palette), dtype=np.uint8)
            for i, entry in enumerate(palette):
                name = str(entry["Name"])
                props_nbt = entry.get("Properties", {})
                props = {str(k): str(v) for k, v in props_nbt.items()}
                bid = vocab.encode_name(name)
                lut_bid[i] = bid
                if bid > 0:
                    lut_state[i] = encode_geom_state(vocab.decode_id(bid), props)

            bits = max(2, (len(palette) - 1).bit_length())
            indices = _unpack_spanning_longs(reg["BlockStates"], bits, w * h * l)
            np.clip(indices, 0, len(palette) - 1, out=indices)
            grid_yzx = indices.reshape(h, l, w)
            bids = lut_bid[grid_yzx].transpose(2, 0, 1).copy()
            states = lut_state[grid_yzx].transpose(2, 0, 1).copy()
            results.append((str(rname), bids, states))
        except Exception:
            continue
    return results


# ---------------------------------------------------------------------------
# 4. Vanilla Structure .nbt Parser
# ---------------------------------------------------------------------------

def parse_vanilla_nbt_bytes(
    data: bytes, vocab: BlockVocab = DEFAULT_VOCAB
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse vanilla structure .nbt -> (block_ids[X,Y,Z], geom_states[X,Y,Z])."""
    try:
        raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        nbt = nbtlib.File.parse(io.BytesIO(raw))
    except Exception:
        return None
    if "size" not in nbt or "palette" not in nbt or "blocks" not in nbt:
        return None
    sx, sy, sz = [int(v) for v in nbt["size"]]
    if sx <= 0 or sy <= 0 or sz <= 0 or sx * sy * sz > 32_000_000:
        return None
    palette = nbt["palette"]
    lut_bid = np.zeros(len(palette), dtype=np.uint16)
    lut_state = np.zeros(len(palette), dtype=np.uint8)
    for i, entry in enumerate(palette):
        name = str(entry["Name"])
        props = {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
        bid = vocab.encode_name(name)
        lut_bid[i] = bid
        if bid > 0:
            lut_state[i] = encode_geom_state(vocab.decode_id(bid), props)

    bids = np.zeros((sx, sy, sz), dtype=np.uint16)
    states = np.zeros((sx, sy, sz), dtype=np.uint8)
    for blk in nbt["blocks"]:
        pos = blk["pos"]
        st = int(blk["state"])
        if 0 <= st < len(palette):
            x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
            if 0 <= x < sx and 0 <= y < sy and 0 <= z < sz:
                bids[x, y, z] = lut_bid[st]
                states[x, y, z] = lut_state[st]
    return bids, states


def parse_legacy_schematic_bytes(
    data: bytes, vocab: BlockVocab = DEFAULT_VOCAB
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse MCEdit legacy 1.12.2 .schematic bytes -> (block_ids[X,Y,Z], geom_states[X,Y,Z])."""
    try:
        raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        nbt = nbtlib.File.parse(io.BytesIO(raw))
    except Exception:
        return None
    if "Width" not in nbt or "Height" not in nbt or "Length" not in nbt or "Blocks" not in nbt or "Data" not in nbt:
        return None
    w, h, l = int(nbt["Width"]), int(nbt["Height"]), int(nbt["Length"])
    if w <= 0 or h <= 0 or l <= 0 or w * h * l > 64_000_000:
        return None
    blocks = np.frombuffer(bytes(np.asarray(nbt["Blocks"], dtype=np.int8).view(np.uint8)), dtype=np.uint8)
    meta = np.frombuffer(bytes(np.asarray(nbt["Data"], dtype=np.int8).view(np.uint8)), dtype=np.uint8) & 0x0F
    if blocks.size < w * h * l or meta.size < w * h * l:
        return None
    lut_bid, lut_state = get_legacy_luts(vocab)
    b_yzx = blocks[:w * h * l].reshape(h, l, w)
    m_yzx = meta[:w * h * l].reshape(h, l, w)
    bids = lut_bid[b_yzx, m_yzx].transpose(2, 0, 1).copy()
    states = lut_state[b_yzx, m_yzx].transpose(2, 0, 1).copy()
    return bids, states


# ---------------------------------------------------------------------------
# 5. Java Edition Anvil .mca Architectural Hotspot Cropper (1.7–1.21.11+)
# ---------------------------------------------------------------------------

def _parse_legacy_chunk_sections(
    nbt, vocab: BlockVocab
) -> Optional[Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], int, int, int]]:
    """Fast vectorized parser for Pre-1.13 (1.7–1.12.2) Anvil numeric Blocks+Data sections."""
    lvl = nbt.get("Level")
    if not lvl or "Sections" not in lvl:
        return None
    sec_list = lvl["Sections"]
    if not sec_list:
        return None

    lut_bid, lut_state = get_legacy_luts(vocab)
    sections: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    crafted_count = 0
    min_cy = 10_000
    max_cy = -10_000

    for sec in sec_list:
        if "Y" not in sec or "Blocks" not in sec or "Data" not in sec:
            continue
        sy = int(sec["Y"])
        raw_b = np.asarray(sec["Blocks"], dtype=np.int8).view(np.uint8)
        raw_d = np.asarray(sec["Data"], dtype=np.int8).view(np.uint8)
        if raw_b.size != 4096 or raw_d.size != 2048:
            continue
        if not np.any(raw_b):
            continue
        # Unpack 4-bit nibbles: low nibble = even indices, high nibble = odd indices
        meta = np.empty(4096, dtype=np.uint8)
        meta[0::2] = raw_d & 0x0F
        meta[1::2] = (raw_d >> 4) & 0x0F

        bids_yzx = lut_bid[raw_b, meta].reshape(16, 16, 16)
        if not np.any(bids_yzx):
            continue
        states_yzx = lut_state[raw_b, meta].reshape(16, 16, 16)
        sb = bids_yzx.transpose(2, 0, 1).copy()
        ss = states_yzx.transpose(2, 0, 1).copy()
        sections[sy] = (sb, ss)

        cmask = vocab.is_crafted[sb]
        c_cnt = int(cmask.sum())
        if c_cnt > 0:
            crafted_count += c_cnt
            _, cy_local, _ = np.nonzero(cmask)
            y_lo = sy * 16 + int(cy_local.min())
            y_hi = sy * 16 + int(cy_local.max())
            if y_lo < min_cy:
                min_cy = y_lo
            if y_hi > max_cy:
                max_cy = y_hi

    if not sections or crafted_count < 25:
        return None
    return sections, crafted_count, min_cy, max_cy


def _parse_chunk_sections(
    raw_chunk: bytes, vocab: BlockVocab
) -> Optional[Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], int, int, int]]:
    """
    Fast-parse a single Anvil chunk (1.7–1.21.11+).
    Returns (sections_dict{sy: (bids[16,16,16], states[16,16,16])}, crafted_count, min_cy, max_cy)
    or None if the chunk has no interesting architectural/crafted sections.
    """
    try:
        nbt = nbtlib.File.parse(io.BytesIO(raw_chunk))
    except Exception:
        return None

    data_ver = int(nbt.get("DataVersion", 0))
    if data_ver < 1451:
        # Pre-1.13 legacy numeric chunks (1.7–1.12.2) -> vectorized LUT decoder!
        return _parse_legacy_chunk_sections(nbt, vocab)
    padded = data_ver >= 2529  # 1.16+ uses padded bit-packing

    if "sections" in nbt:
        sec_list = nbt["sections"]
        is_modern = True
    elif "Level" in nbt and "Sections" in nbt["Level"]:
        sec_list = nbt["Level"]["Sections"]
        is_modern = False
    else:
        return None

    # Pass 1: inspect section palettes cheaply BEFORE unpacking bit-arrays
    parsed_palettes = []
    has_any_crafted = False
    total_unique_blocks = set()

    for sec in sec_list:
        if "Y" not in sec:
            continue
        sy = int(sec["Y"])
        if is_modern:
            bs = sec.get("block_states")
            if not bs or "palette" not in bs:
                continue
            pal = bs["palette"]
            data_arr = bs.get("data")
        else:
            if "Palette" not in sec:
                continue
            pal = sec["Palette"]
            data_arr = sec.get("BlockStates")

        if len(pal) == 0:
            continue
        # Fast-skip single-block air/stone/water/bedrock sections
        if len(pal) == 1:
            bname = str(pal[0]["Name"])
            bid = vocab.encode_name(bname)
            if bid == 0:
                continue
            props = {str(k): str(v) for k, v in pal[0].get("Properties", {}).items()}
            st = encode_geom_state(vocab.decode_id(bid), props)
            if vocab.is_crafted[bid]:
                has_any_crafted = True
            total_unique_blocks.add(bid)
            parsed_palettes.append((sy, np.array([bid], dtype=np.uint16), np.array([st], dtype=np.uint8), None))
            continue

        lut_bid = np.zeros(len(pal), dtype=np.uint16)
        lut_state = np.zeros(len(pal), dtype=np.uint8)
        sec_has_non_air = False
        for i, entry in enumerate(pal):
            bname = str(entry["Name"])
            bid = vocab.encode_name(bname)
            lut_bid[i] = bid
            if bid > 0:
                sec_has_non_air = True
                total_unique_blocks.add(bid)
                if vocab.is_crafted[bid]:
                    has_any_crafted = True
                props_nbt = entry.get("Properties")
                if props_nbt:
                    props = {str(k): str(v) for k, v in props_nbt.items()}
                    lut_state[i] = encode_geom_state(vocab.decode_id(bid), props)

        if sec_has_non_air:
            parsed_palettes.append((sy, lut_bid, lut_state, data_arr))

    # Skip chunks that have zero crafted blocks and low palette diversity
    if not has_any_crafted and len(total_unique_blocks) < 10:
        return None

    # Pass 2: unpack bit arrays for this interesting chunk
    sections: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    crafted_count = 0
    min_cy = 10_000
    max_cy = -10_000

    for sy, lut_bid, lut_state, data_arr in parsed_palettes:
        if len(lut_bid) == 1 or data_arr is None or len(data_arr) == 0:
            bid0 = int(lut_bid[0])
            if bid0 == 0:
                continue
            sb = np.full((16, 16, 16), bid0, dtype=np.uint16)
            ss = np.full((16, 16, 16), int(lut_state[0]), dtype=np.uint8)
        else:
            bits = max(4, (len(lut_bid) - 1).bit_length())
            # Double-check padded vs spanning via expected length
            vals_per_long = 64 // bits
            expected_padded = math.ceil(4096 / vals_per_long)
            if padded and len(data_arr) == expected_padded:
                idxs = _unpack_padded_longs(data_arr, bits, 4096)
            else:
                idxs = _unpack_spanning_longs(data_arr, bits, 4096)
            np.clip(idxs, 0, len(lut_bid) - 1, out=idxs)
            # Anvil order: (y * 16 + z) * 16 + x -> [x, y, z]
            grid_yzx = idxs.reshape(16, 16, 16)
            sb = lut_bid[grid_yzx].transpose(2, 0, 1).copy()
            ss = lut_state[grid_yzx].transpose(2, 0, 1).copy()

        sections[sy] = (sb, ss)
        cmask = vocab.is_crafted[sb]
        c_cnt = int(cmask.sum())
        if c_cnt > 0:
            crafted_count += c_cnt
            _, cy_local, _ = np.nonzero(cmask)
            y_lo = sy * 16 + int(cy_local.min())
            y_hi = sy * 16 + int(cy_local.max())
            if y_lo < min_cy:
                min_cy = y_lo
            if y_hi > max_cy:
                max_cy = y_hi

    if not sections:
        return None
    if min_cy > max_cy:
        # Scenic terrain fallback
        ys_sec = sorted(sections.keys())
        min_cy = ys_sec[-1] * 16 - 16
        max_cy = ys_sec[-1] * 16 + 15

    return sections, crafted_count, min_cy, max_cy


def extract_crops_from_mca_bytes(
    mca_bytes: bytes,
    vocab: BlockVocab = DEFAULT_VOCAB,
    source_name: str = "region.mca",
    max_crops_per_mca: int = 24,
    chunk_stride: int = 3,
    max_vertical_slices: int = 6,
    crop_size: int = CROP_SIZE,
) -> List[VoxelCrop]:
    """
    Stream-parse a single Anvil .mca region file in memory and extract up to `max_crops_per_mca`
    non-redundant SxSxS (64^3 or 96^3) architectural hotspot crops.
    """
    S = int(crop_size)
    assert S % 16 == 0 and 16 <= S <= 128
    cw = S // 16  # 4 chunks for 64^3, 6 chunks for 96^3
    if len(mca_bytes) < 8192:
        return []

    # Parse all interesting chunks inside this 32x32 chunk region
    chunks: Dict[Tuple[int, int], Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    chunk_scores = np.zeros((32, 32), dtype=np.int32)
    chunk_ymin = np.full((32, 32), 10_000, dtype=np.int32)
    chunk_ymax = np.full((32, 32), -10_000, dtype=np.int32)

    for idx in range(1024):
        loc = struct.unpack(">I", mca_bytes[idx * 4: idx * 4 + 4])[0]
        if loc == 0:
            continue
        sector_off = (loc >> 8) * 4096
        sector_cnt = loc & 0xFF
        if sector_cnt == 0 or sector_off + 5 > len(mca_bytes):
            continue
        length = struct.unpack(">I", mca_bytes[sector_off: sector_off + 4])[0]
        comp_type = mca_bytes[sector_off + 4]
        if length <= 1 or sector_off + 4 + length > len(mca_bytes):
            continue
        payload = mca_bytes[sector_off + 5: sector_off + 4 + length]
        try:
            if comp_type == 2:
                raw = zlib.decompress(payload)
            elif comp_type == 1:
                raw = gzip.decompress(payload)
            elif comp_type == 3:
                raw = payload
            else:
                continue
        except Exception:
            continue

        parsed = _parse_chunk_sections(raw, vocab)
        if parsed is None:
            continue
        sections, c_cnt, y_lo, y_hi = parsed
        cx = idx & 31
        cz = idx >> 5
        chunks[(cx, cz)] = sections
        chunk_scores[cx, cz] = max(c_cnt, 10)
        chunk_ymin[cx, cz] = y_lo
        chunk_ymax[cx, cz] = y_hi

    if not chunks:
        return []

    # Score candidate (cw x cw) chunk (S x S block) windows and pick highest-detail non-overlapping hotspots
    candidates: List[Tuple[int, int, int]] = []
    max_c0 = 32 - cw + 1
    min_score = 240 if S >= 96 else 120
    for x0 in range(0, max_c0):
        for z0 in range(0, max_c0):
            score = int(chunk_scores[x0:x0 + cw, z0:z0 + cw].sum())
            if score >= min_score:
                candidates.append((score, x0, z0))

    candidates.sort(key=lambda t: t[0], reverse=True)

    selected_windows: List[Tuple[int, int]] = []
    crops: List[VoxelCrop] = []

    for score, cx0, cz0 in candidates:
        if len(crops) >= max_crops_per_mca:
            break
        # Spatial NMS: avoid extracting near-duplicate overlapping windows
        too_close = False
        for sx0, sz0 in selected_windows:
            if abs(cx0 - sx0) < chunk_stride and abs(cz0 - sz0) < chunk_stride:
                too_close = True
                break
        if too_close:
            continue

        # Determine vertical architectural bounds across this cw x cw chunk footprint
        ys_lo = chunk_ymin[cx0:cx0 + cw, cz0:cz0 + cw]
        ys_hi = chunk_ymax[cx0:cx0 + cw, cz0:cz0 + cw]
        valid = ys_lo < 9000
        if not np.any(valid):
            continue
        # Ground building around 15th percentile of crafted Y minus 4 blocks of terrain skirt
        y_base = int(np.percentile(ys_lo[valid], 15)) - 4
        y_top = int(np.max(ys_hi[valid]))

        # Support height-limit expanded worlds (512 / 1024 / 1500 height!):
        # Slice multiple vertical tiers across tall mountains, spires, floating islands, & mega-towers.
        y_starts = [y_base]
        v_step = (S * 3) // 4  # 48 for 64^3, 72 for 96^3
        if y_top - y_base > S + 12:
            cur_y = y_base + v_step
            while cur_y < y_top - 12 and len(y_starts) < max_vertical_slices:
                y_starts.append(cur_y)
                cur_y += v_step

        added_here = False
        for y0 in y_starts:
            bg = np.zeros((S, S, S), dtype=np.uint16)
            sg = np.zeros((S, S, S), dtype=np.uint8)
            sec_y_lo = math.floor(y0 / 16)
            sec_y_hi = math.floor((y0 + S - 1) / 16)

            for dx in range(cw):
                for dz in range(cw):
                    c_secs = chunks.get((cx0 + dx, cz0 + dz))
                    if not c_secs:
                        continue
                    for sy in range(sec_y_lo, sec_y_hi + 1):
                        sec_pair = c_secs.get(sy)
                        if sec_pair is None:
                            continue
                        sb, ss = sec_pair
                        wy0 = sy * 16
                        wy1 = wy0 + 16
                        ov0 = max(y0, wy0)
                        ov1 = min(y0 + S, wy1)
                        if ov0 >= ov1:
                            continue
                        dst0 = ov0 - y0
                        dst1 = ov1 - y0
                        src0 = ov0 - wy0
                        src1 = ov1 - wy0
                        bg[dx * 16:(dx + 1) * 16, dst0:dst1, dz * 16:(dz + 1) * 16] = sb[:, src0:src1, :]
                        sg[dx * 16:(dx + 1) * 16, dst0:dst1, dz * 16:(dz + 1) * 16] = ss[:, src0:src1, :]

            crop = dense_to_sparse_crop(
                bg, sg, vocab,
                meta={"source": source_name, "chunk_origin": [cx0, cz0], "y_base": y0},
                min_occupied_ratio=0.006 if S >= 96 else 0.012,
                crop_size=S,
            )
            if crop is not None:
                crops.append(crop)
                added_here = True
                if len(crops) >= max_crops_per_mca:
                    break

        if added_here:
            selected_windows.append((cx0, cz0))

    return crops
