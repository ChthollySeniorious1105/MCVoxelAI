"""
Ouranos 4.0 — Direct Java Edition 1.21.11 Anvil (.mca) Streaming Megaworld Exporter.

Writes ANY generated (X, Y, Z) Minecraft world (from 64x64x64 up to 1024x256x1024!) directly into
a playable Java Edition 1.21.11 save folder (`region/r.x.z.mca` + `level.dat`) with:
  - Exact 1.21.11 Anvil DataVersion=4671 padded 64-bit long block-state packing
  - Full geometric state restoration (stair facings, slabs, logs, hanging lanterns, doors!)
  - Automatic flat bedrock + stone/dirt foundation sub-layer beneath y=0 so players never fall into void
  - Safe Creative-mode `level.dat` spawning the player directly overlooking the center landmark!
"""

from __future__ import annotations

import gzip
import io
import math
import os
import struct
import time
import zlib
from typing import Dict, List, Tuple
import numpy as np
import nbtlib
from nbtlib import Compound, List as NList, String, Int, Byte, Short, Long, Double, LongArray

from .vocab import BlockVocab, DEFAULT_VOCAB, decode_geom_state

DATA_VERSION_1_21_11 = 4671


def _pack_padded_longs(indices: np.ndarray, bits: int) -> np.ndarray:
    """Pack 4096 palette indices into Java 1.16-1.21.11 padded int64 array."""
    vals_per_long = 64 // bits
    n_longs = math.ceil(len(indices) / vals_per_long)
    out = np.zeros(n_longs, dtype=np.uint64)
    idx_u = indices.astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    for k in range(vals_per_long):
        sl = idx_u[k::vals_per_long]
        out[:len(sl)] |= (sl & mask) << np.uint64(k * bits)
    return out.view(np.int64)


def _block_nbt_entry(bid: int, st: int, vocab: BlockVocab) -> Compound:
    name = vocab.decode_id(int(bid))
    if not name.startswith("minecraft:"):
        name = f"minecraft:{name}"
    entry = Compound({"Name": String(name)})
    if bid > 0 and st > 0:
        props = decode_geom_state(name, int(st))
        if props:
            entry["Properties"] = Compound({k: String(str(v)) for k, v in props.items()})
    return entry


def _build_chunk_nbt(
    cx: int,
    cz: int,
    sub_b: np.ndarray,
    sub_s: np.ndarray,
    base_y: int,
    vocab: BlockVocab,
) -> bytes:
    """Serialize a 16xYx16 chunk slice into compressed Anvil NBT bytes."""
    sx, sy, sz = sub_b.shape
    # Pad chunk if world size isn't a multiple of 16
    if sx < 16 or sz < 16:
        pb = np.zeros((16, sy, 16), dtype=np.uint16)
        ps = np.zeros((16, sy, 16), dtype=np.uint8)
        pb[:sx, :, :sz] = sub_b
        ps[:sx, :, :sz] = sub_s
        sub_b, sub_s = pb, ps

    sections: List[Compound] = []
    # Base flat sub-foundation sections from y=-64 up to base_y (bedrock + deepslate/stone/dirt)
    min_sec = -4
    base_sec = base_y // 16
    max_sec = max(19, (base_y + sy + 15) // 16)

    for sec_y in range(min_sec, max_sec + 1):
        y0 = sec_y * 16
        y1 = y0 + 16
        # Check overlap with generated build [base_y, base_y + sy)
        ov0 = max(y0, base_y)
        ov1 = min(y1, base_y + sy)

        sec_b = np.zeros((16, 16, 16), dtype=np.uint16)
        sec_s = np.zeros((16, 16, 16), dtype=np.uint8)

        # Fill underground support strictly below base_y
        if y0 < base_y:
            u1 = min(16, base_y - y0)
            stone_id = vocab.name_to_id.get("stone", 1)
            dirt_id = vocab.name_to_id.get("dirt", stone_id)
            grass_id = vocab.name_to_id.get("grass_block", dirt_id)
            bedrock_id = vocab.name_to_id.get("bedrock", stone_id)
            sec_b[:, :u1, :] = stone_id
            if sec_y == -4:
                sec_b[:, 0, :] = bedrock_id
            if y0 + u1 == base_y and u1 >= 1:
                sec_b[:, u1 - 1, :] = grass_id
                if u1 >= 2:
                    sec_b[:, max(0, u1 - 4):u1 - 1, :] = dirt_id

        if ov0 < ov1:
            ly0, ly1 = ov0 - y0, ov1 - y0
            by0, by1 = ov0 - base_y, ov1 - base_y
            sec_b[:, ly0:ly1, :] = sub_b[:, by0:by1, :]
            sec_s[:, ly0:ly1, :] = sub_s[:, by0:by1, :]

        # Pack palette + padded longs in Anvil order: (y * 16 + z) * 16 + x
        keys = (sec_b.astype(np.uint32) << 8) | sec_s.astype(np.uint32)
        keys_yzx = keys.transpose(1, 2, 0).reshape(-1)  # 4096
        uniq, inv = np.unique(keys_yzx, return_inverse=True)

        palette = NList[Compound]([_block_nbt_entry(int(k >> 8), int(k & 0xFF), vocab) for k in uniq])
        bs = Compound({"palette": palette})
        if len(uniq) > 1:
            bits = max(4, (len(uniq) - 1).bit_length())
            bs["data"] = LongArray(_pack_padded_longs(inv, bits))

        biomes = Compound({"palette": NList[String]([String("minecraft:plains")])})
        sections.append(Compound({"Y": Byte(sec_y), "block_states": bs, "biomes": biomes}))

    chunk = Compound({
        "DataVersion": Int(DATA_VERSION_1_21_11),
        "xPos": Int(cx),
        "yPos": Int(min_sec),
        "zPos": Int(cz),
        "Status": String("minecraft:full"),
        "LastUpdate": Long(0),
        "InhabitedTime": Long(0),
        "sections": NList[Compound](sections),
        "block_entities": NList[Compound]([]),
        "isLightOn": Byte(0),
    })
    buf = io.BytesIO()
    nbtlib.File(chunk).write(buf, byteorder="big")
    return zlib.compress(buf.getvalue(), level=4)


def _write_level_dat(save_dir: str, world_name: str, spawn_x: int, spawn_y: int, spawn_z: int) -> None:
    now_ms = int(time.time() * 1000)
    data = Compound({
        "DataVersion": Int(DATA_VERSION_1_21_11),
        "version": Int(19133),
        "Version": Compound({"Id": Int(DATA_VERSION_1_21_11), "Name": String("1.21.11"), "Snapshot": Byte(0)}),
        "LevelName": String(world_name),
        "GameType": Int(1),  # Creative
        "allowCommands": Byte(1),
        "Difficulty": Byte(0),
        "DayTime": Long(6000),
        "Time": Long(6000),
        "LastPlayed": Long(now_ms),
        "SpawnX": Int(spawn_x),
        "SpawnY": Int(spawn_y),
        "SpawnZ": Int(spawn_z),
        "WorldGenSettings": Compound({
            "seed": Long(42),
            "generate_features": Byte(0),
            "bonus_chest": Byte(0),
            "dimensions": Compound({
                "minecraft:overworld": Compound({
                    "type": String("minecraft:overworld"),
                    "generator": Compound({
                        "type": String("minecraft:flat"),
                        "settings": Compound({
                            "biome": String("minecraft:plains"),
                            "layers": NList[Compound]([
                                Compound({"block": String("minecraft:bedrock"), "height": Int(1)}),
                                Compound({"block": String("minecraft:stone"), "height": Int(123)}),
                                Compound({"block": String("minecraft:dirt"), "height": Int(3)}),
                                Compound({"block": String("minecraft:grass_block"), "height": Int(1)}),
                            ]),
                            "structure_overrides": NList[String]([]),
                        }),
                    }),
                })
            }),
        }),
    })
    buf = io.BytesIO()
    nbtlib.File(Compound({"Data": data})).write(buf, byteorder="big")
    with gzip.open(os.path.join(save_dir, "level.dat"), "wb") as f:
        f.write(buf.getvalue())


def export_world_to_mca(
    block_ids: np.ndarray,
    geom_states: np.ndarray,
    save_dir: str,
    world_name: str = "Ouranos Megaworld",
    base_y: int = 64,
    vocab: BlockVocab = DEFAULT_VOCAB,
) -> Dict[str, int]:
    """Stream any (X, Y, Z) block/state world directly into playable Java 1.21.11 region/r.x.z.mca + level.dat."""
    os.makedirs(os.path.join(save_dir, "region"), exist_ok=True)
    sx, sy, sz = block_ids.shape
    n_cx = math.ceil(sx / 16)
    n_cz = math.ceil(sz / 16)

    # Group chunks by 32x32-chunk Anvil region (rx, rz)
    regions: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for cx in range(n_cx):
        for cz in range(n_cz):
            rx, rz = cx // 32, cz // 32
            regions.setdefault((rx, rz), []).append((cx, cz))

    total_chunks = 0
    for (rx, rz), chunk_list in regions.items():
        locations = bytearray(4096)
        timestamps = bytearray(4096)
        payloads = bytearray()
        cur_sector = 2  # sectors 0 & 1 are header tables
        now_s = int(time.time())

        for cx, cz in chunk_list:
            x0, x1 = cx * 16, min(sx, (cx + 1) * 16)
            z0, z1 = cz * 16, min(sz, (cz + 1) * 16)
            comp = _build_chunk_nbt(cx, cz, block_ids[x0:x1, :, z0:z1], geom_states[x0:x1, :, z0:z1], base_y, vocab)
            chunk_len = len(comp) + 1
            raw_pkt = struct.pack(">IB", chunk_len, 2) + comp
            pad_len = (-len(raw_pkt)) % 4096
            n_sec = (len(raw_pkt) + pad_len) // 4096
            payloads.extend(raw_pkt)
            payloads.extend(b"\x00" * pad_len)

            idx = (cx % 32) + (cz % 32) * 32
            loc_val = (cur_sector << 8) | (n_sec & 0xFF)
            struct.pack_into(">I", locations, idx * 4, loc_val)
            struct.pack_into(">I", timestamps, idx * 4, now_s)
            cur_sector += n_sec
            total_chunks += 1

        mca_path = os.path.join(save_dir, "region", f"r.{rx}.{rz}.mca")
        with open(mca_path, "wb") as f:
            f.write(locations)
            f.write(timestamps)
            f.write(payloads)

    # Spawn safely above center
    cx_mid, cz_mid = sx // 2, sz // 2
    col = np.nonzero(block_ids[cx_mid, :, cz_mid] > 0)[0]
    spawn_y = base_y + (int(col[-1]) + 8 if len(col) else 20)
    _write_level_dat(save_dir, world_name, cx_mid, spawn_y, cz_mid)
    return {
        "regions": len(regions),
        "chunks": total_chunks,
        "solid_blocks": int((block_ids > 0).sum()),
        "shape": [int(sx), int(sy), int(sz)],
    }
