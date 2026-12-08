"""
================================================================================
NOTICE / 重要声明 — UNVERIFIED RECONSTRUCTED FALLBACK (后补文件，未经实际验证)
================================================================================
由于原始外部依赖模块 `wonders_core` 的源文件已丢失，本文件 (`mcvoxel/wonders_core_compat.py`)
系根据 `mcvoxel/megaworld_dsl.py` 的调用接口及本项目自带的 `mcvoxel/mca_writer.py`
后补重构的可能修复/兼容替代实现。

WARNING:
  - 本文件为后补重构代码，**未经实际 Minecraft Java 客户端加载与完整端到端验证**。
  - 在导出高海拔扩展世界（Height-Unlocker Datapack + `.mca` 存档）后，请务必在测试存档中
    自行验证区块加载、方块朝向、群系及数据包兼容性；如遇问题请自行调整或替换为自有后端。
  - 如您拥有原版 `wonders_core`，可通过环境变量 `MCVOXEL_WONDERS_CORE_DIR` 或 `PYTHONPATH`
    加载原版模块以替代本兼容层。
================================================================================
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
import nbtlib
from nbtlib import Byte, Compound, Int, List as NList, Long, LongArray, String

from .mca_writer import DATA_VERSION_1_21_11, _pack_padded_longs
from .vocab import DEFAULT_VOCAB


# =============================================================================
# 2D Procedural Noise & Math Utilities (reconstructed for megaworld_dsl.py)
# =============================================================================

def smoothstep(
    edge0: float,
    edge1: float,
    x: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Standard Hermite smoothstep supporting both scalar floats and NumPy arrays."""
    denom = float(edge1) - float(edge0)
    if abs(denom) < 1e-12:
        if isinstance(x, np.ndarray):
            return (x >= edge1).astype(np.float32)
        return 1.0 if float(x) >= float(edge1) else 0.0
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    res = t * t * (3.0 - 2.0 * t)
    return res.astype(np.float32) if isinstance(res, np.ndarray) else float(res)


def _value_noise_2d(h: int, w: int, scale: float, seed: int) -> np.ndarray:
    """Fast vectorized 2D smooth value noise in [0, 1] with spatial wavelength `scale`."""
    sc = max(1.0, float(scale))
    gh = max(2, int(math.ceil(h / sc)) + 2)
    gw = max(2, int(math.ceil(w / sc)) + 2)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    grid = rng.random((gh, gw), dtype=np.float32)

    ys = np.arange(h, dtype=np.float32) / sc
    xs = np.arange(w, dtype=np.float32) / sc
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    fy = ys - y0
    fx = xs - x0
    # Quintic smoothstep interpolation for artifact-free ridges
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], (x0 + 1)[None, :]]
    g01 = grid[(y0 + 1)[:, None], x0[None, :]]
    g11 = grid[(y0 + 1)[:, None], (x0 + 1)[None, :]]

    top = g00 * (1.0 - ux[None, :]) + g10 * ux[None, :]
    bot = g01 * (1.0 - ux[None, :]) + g11 * ux[None, :]
    return (top * (1.0 - uy[:, None]) + bot * uy[:, None]).astype(np.float32)


def fbm_2d(
    h: int,
    w: int,
    octaves: Sequence[Tuple[float, float]],
    seed: int = 0,
) -> np.ndarray:
    """2D Fractal Brownian Motion normalized to [0, 1] over `(scale, weight)` octaves."""
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    for idx, (scale, weight) in enumerate(octaves):
        wt = float(weight)
        acc += wt * _value_noise_2d(h, w, float(scale), int(seed) + idx * 1013)
        w_sum += wt
    if w_sum > 0.0:
        acc /= w_sum
    return np.clip(acc, 0.0, 1.0)


def ridged_2d(
    h: int,
    w: int,
    octaves: Sequence[Tuple[float, float]],
    seed: int = 0,
) -> np.ndarray:
    """2D Ridged Multifractal noise normalized to [0, 1] over `(scale, weight)` octaves."""
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    for idx, (scale, weight) in enumerate(octaves):
        wt = float(weight)
        n = _value_noise_2d(h, w, float(scale), int(seed) + idx * 2027)
        ridge = 1.0 - np.abs(2.0 * n - 1.0)
        acc += wt * (ridge * ridge)
        w_sum += wt
    if w_sum > 0.0:
        acc /= w_sum
    return np.clip(acc, 0.0, 1.0)


# =============================================================================
# Block Palette & Blockstate NBT Helpers
# =============================================================================

class _BlockPalette:
    """Dynamic string-keyed Minecraft blockstate palette backing WonderCanvas."""

    def __init__(self) -> None:
        self.id_to_key: List[str] = ["minecraft:air"]
        self.key_to_id: Dict[str, int] = {"minecraft:air": 0}

    @staticmethod
    def normalize_key(spec: str) -> str:
        s = (spec or "minecraft:air").strip()
        if not s:
            return "minecraft:air"
        if "[" in s:
            name_part, prop_part = s.split("[", 1)
            name_part = name_part.strip().lower()
            if not name_part.startswith("minecraft:"):
                name_part = f"minecraft:{name_part}"
            return f"{name_part}[{prop_part}"
        low = s.lower()
        return low if low.startswith("minecraft:") else f"minecraft:{low}"

    def get_or_add(self, spec: str) -> int:
        key = self.normalize_key(spec)
        existing = self.key_to_id.get(key)
        if existing is not None:
            return existing
        idx = len(self.id_to_key)
        if idx >= 65535:
            raise OverflowError("WonderCanvas palette exceeded uint16 limit (65,535 states).")
        self.id_to_key.append(key)
        self.key_to_id[key] = idx
        return idx


def _parse_blockstate_nbt(spec: str) -> Compound:
    """Convert `'minecraft:oak_stairs[facing=north,half=bottom]'` into an Anvil palette Compound."""
    if "[" not in spec:
        return Compound({"Name": String(spec)})
    name, rest = spec.split("[", 1)
    prop_str = rest.rstrip("]").strip()
    entry = Compound({"Name": String(name)})
    if prop_str:
        props: Dict[str, Any] = {}
        for item in prop_str.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                props[k.strip()] = String(v.strip())
        if props:
            entry["Properties"] = Compound(props)
    return entry


# =============================================================================
# Reconstructed WonderCanvas (UNVERIFIED COMPATIBILITY SHIM)
# =============================================================================

class WonderCanvas:
    """
    Reconstructed compatibility drop-in for the lost external `wonders_core.WonderCanvas`.
    Stores block palette IDs in `grid[y - grid_y0, z - z0, x - x0]` (`uint16 [H, D, W]`).

    NOTE: This fallback has NOT been empirically verified in a live Minecraft client.
    """

    def __init__(
        self,
        w: int,
        d: int,
        x0: int = 0,
        z0: int = 0,
        min_y: int = -64,
        max_y: int = 1023,
        grid_y0: int = 0,
        grid_y1: Optional[int] = None,
        biome_list: Optional[List[str]] = None,
    ) -> None:
        self.w = int(w)
        self.d = int(d)
        self.x0 = int(x0)
        self.z0 = int(z0)
        self.min_y = int(min_y)
        self.max_y = int(max_y)
        self.world_h = (self.max_y - self.min_y) + 1
        self.grid_y0 = int(grid_y0)
        self.grid_y1 = int(max_y if grid_y1 is None else grid_y1)
        self.grid_h = (self.grid_y1 - self.grid_y0) + 1

        self.pal = _BlockPalette()
        self.grid = np.zeros((self.grid_h, self.d, self.w), dtype=np.uint16)

        self.biome_list: List[str] = list(biome_list) if biome_list else ["minecraft:plains"]
        self.biomes = np.zeros((max(1, self.d // 4), max(1, self.w // 4)), dtype=np.uint8)
        self.floating_regions: List[Dict[str, Any]] = []

    def bid(self, spec: str) -> int:
        return self.pal.get_or_add(spec)

    def mark_intentionally_floating(
        self,
        x0: int,
        y0: int,
        z0: int,
        x1: int,
        y1: int,
        z1: int,
        label: str = "",
    ) -> None:
        self.floating_regions.append({
            "bbox": [int(x0), int(y0), int(z0), int(x1), int(y1), int(z1)],
            "label": str(label),
        })

    def _build_height_datapack(
        self,
        dp_dir: Path,
        datapack_name: str,
        cloud_height: float,
        datapack_zip_out: Optional[Path] = None,
    ) -> None:
        """Generate a Java 1.21+ Overworld height-extension datapack (unverified in-game)."""
        dim_dir = dp_dir / "data" / "minecraft" / "dimension_type"
        dim_dir.mkdir(parents=True, exist_ok=True)

        # pack_format=61 (1.21.4+) with broad supported_formats range for 1.21.x
        pack_mcmeta = {
            "pack": {
                "pack_format": 61,
                "supported_formats": [48, 99],
                "description": f"{datapack_name} (min_y={self.min_y}, height={self.world_h}) [reconstructed compat]",
            }
        }
        overworld_dim = {
            "ultrawarm": False,
            "natural": True,
            "piglin_safe": False,
            "respawn_anchor_works": False,
            "bed_works": True,
            "has_raids": True,
            "has_skylight": True,
            "has_ceiling": False,
            "coordinate_scale": 1.0,
            "ambient_light": 0.0,
            "logical_height": self.world_h,
            "effects": "minecraft:overworld",
            "infiniburn": "#minecraft:infiniburn_overworld",
            "min_y": self.min_y,
            "height": self.world_h,
            "cloud_height": int(round(cloud_height)),
            "monster_spawn_light_level": {
                "type": "minecraft:uniform",
                "min_inclusive": 0,
                "max_inclusive": 7,
            },
            "monster_spawn_block_light_limit": 0,
        }
        (dp_dir / "pack.mcmeta").write_text(json.dumps(pack_mcmeta, indent=2), encoding="utf-8")
        (dim_dir / "overworld.json").write_text(json.dumps(overworld_dim, indent=2), encoding="utf-8")

        if datapack_zip_out is not None:
            zp = Path(datapack_zip_out)
            zp.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fp in sorted(dp_dir.rglob("*")):
                    if fp.is_file():
                        zf.write(fp, arcname=fp.relative_to(dp_dir).as_posix())

    def _serialize_chunk(
        self,
        cx: int,
        cz: int,
        nbt_palette_cache: List[Compound],
        id_bedrock: int,
        id_deepslate: int,
        id_stone: int,
    ) -> bytes:
        lx0 = cx * 16 - self.x0
        lz0 = cz * 16 - self.z0
        min_sec = self.min_y // 16
        max_sec = self.max_y // 16

        # Precompute 4x4 biome indices for this chunk column
        bx0 = max(0, min(self.biomes.shape[1] - 4, lx0 // 4))
        bz0 = max(0, min(self.biomes.shape[0] - 4, lz0 // 4))
        b_patch = self.biomes[bz0 : bz0 + 4, bx0 : bx0 + 4]
        if b_patch.shape != (4, 4):
            bp_pad = np.zeros((4, 4), dtype=np.uint8)
            bp_pad[: b_patch.shape[0], : b_patch.shape[1]] = b_patch
            b_patch = bp_pad
        # Broadcast [4, 4] -> 4x4x4 (y, z, x) biome cube
        b_cube = np.broadcast_to(b_patch[None, :, :], (4, 4, 4)).reshape(-1)
        b_uniq, b_inv = np.unique(b_cube, return_inverse=True)
        b_pal_list = NList[String]([
            String(self.biome_list[int(bi)] if int(bi) < len(self.biome_list) else "minecraft:plains")
            for bi in b_uniq
        ])
        biomes_nbt = Compound({"palette": b_pal_list})
        if len(b_uniq) > 1:
            b_bits = max(1, (len(b_uniq) - 1).bit_length())
            biomes_nbt["data"] = LongArray(_pack_padded_longs(b_inv, b_bits))

        sections: List[Compound] = []
        for sec_y in range(min_sec, max_sec + 1):
            wy0 = sec_y * 16
            wy1 = wy0 + 16
            sec = np.zeros((16, 16, 16), dtype=np.uint16)  # [y, z, x]

            # Sub-foundation below grid_y0 (bedrock at min_y, deepslate/stone up to grid_y0)
            if wy0 < self.grid_y0:
                u1 = min(16, self.grid_y0 - wy0)
                fill_id = id_deepslate if wy0 < 0 else id_stone
                sec[:u1, :, :] = fill_id
                if wy0 == self.min_y:
                    sec[0, :, :] = id_bedrock

            # Overlap with allocated grid [grid_y0, grid_y1]
            ov0 = max(wy0, self.grid_y0)
            ov1 = min(wy1, self.grid_y1 + 1)
            if ov0 < ov1:
                gy0 = ov0 - self.grid_y0
                gy1 = ov1 - self.grid_y0
                sy0 = ov0 - wy0
                sy1 = ov1 - wy0
                sub = self.grid[gy0:gy1, lz0 : lz0 + 16, lx0 : lx0 + 16]
                sh_y, sh_z, sh_x = sub.shape
                sec[sy0 : sy0 + sh_y, :sh_z, :sh_x] = sub

            flat = sec.reshape(-1)
            uniq, inv = np.unique(flat, return_inverse=True)
            pal_entries = NList[Compound]([nbt_palette_cache[int(pid)] for pid in uniq])
            bs = Compound({"palette": pal_entries})
            if len(uniq) > 1:
                bits = max(4, (len(uniq) - 1).bit_length())
                bs["data"] = LongArray(_pack_padded_longs(inv, bits))

            sections.append(Compound({
                "Y": Byte(sec_y),
                "block_states": bs,
                "biomes": biomes_nbt,
            }))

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

    def _write_level_dat(
        self,
        save_dir: Path,
        level_name: str,
        spawn: Tuple[int, int, int],
        datapack_name: str,
    ) -> None:
        now_ms = int(time.time() * 1000)
        sx, sy, sz = int(spawn[0]), int(spawn[1]), int(spawn[2])
        enabled_packs = ["vanilla"]
        if self.max_y > 319 or self.min_y < -64:
            enabled_packs.append(f"file/{datapack_name}")

        data = Compound({
            "DataVersion": Int(DATA_VERSION_1_21_11),
            "version": Int(19133),
            "Version": Compound({"Id": Int(DATA_VERSION_1_21_11), "Name": String("1.21.11"), "Snapshot": Byte(0)}),
            "LevelName": String(str(level_name)),
            "GameType": Int(1),  # Creative
            "allowCommands": Byte(1),
            "Difficulty": Byte(0),
            "DayTime": Long(6000),
            "Time": Long(6000),
            "LastPlayed": Long(now_ms),
            "SpawnX": Int(sx),
            "SpawnY": Int(sy),
            "SpawnZ": Int(sz),
            "DataPacks": Compound({
                "Enabled": NList[String]([String(p) for p in enabled_packs]),
                "Disabled": NList[String]([]),
            }),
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
        with gzip.open(save_dir / "level.dat", "wb") as f:
            f.write(buf.getvalue())

    def export_world(
        self,
        out_dir: Union[str, Path],
        level_name: str = "Ouranos World",
        spawn: Tuple[int, int, int] = (0, 80, 0),
        datapack_name: str = "ouranos_height_1088",
        datapack_zip_out: Optional[Union[str, Path]] = None,
        cloud_height: float = 384.0,
    ) -> Dict[str, Any]:
        """Export canvas to a Java 1.21.11 save folder + Height-Unlocker datapack (unverified compat)."""
        t0 = time.time()
        save_dir = Path(out_dir)
        region_dir = save_dir / "region"
        region_dir.mkdir(parents=True, exist_ok=True)

        # Ensure foundation block IDs exist in palette before freezing cache
        id_bedrock = self.bid("minecraft:bedrock")
        id_deepslate = self.bid("minecraft:deepslate")
        id_stone = self.bid("minecraft:stone")
        nbt_palette_cache = [_parse_blockstate_nbt(k) for k in self.pal.id_to_key]

        cx_start = self.x0 // 16
        cx_end = (self.x0 + self.w - 1) // 16
        cz_start = self.z0 // 16
        cz_end = (self.z0 + self.d - 1) // 16

        regions: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for cx in range(cx_start, cx_end + 1):
            for cz in range(cz_start, cz_end + 1):
                rx, rz = cx // 32, cz // 32
                regions.setdefault((rx, rz), []).append((cx, cz))

        total_chunks = 0
        now_s = int(time.time())
        for (rx, rz), chunk_list in regions.items():
            locations = bytearray(4096)
            timestamps = bytearray(4096)
            payloads = bytearray()
            cur_sector = 2

            for cx, cz in chunk_list:
                comp = self._serialize_chunk(cx, cz, nbt_palette_cache, id_bedrock, id_deepslate, id_stone)
                chunk_len = len(comp) + 1
                raw_pkt = struct.pack(">IB", chunk_len, 2) + comp
                pad_len = (-len(raw_pkt)) % 4096
                n_sec = (len(raw_pkt) + pad_len) // 4096
                if n_sec > 255:
                    raise ValueError(f"Chunk ({cx},{cz}) exceeded 1 MiB Anvil inline sector limit ({n_sec} sectors).")
                payloads.extend(raw_pkt)
                payloads.extend(b"\x00" * pad_len)

                idx = (cx % 32) + (cz % 32) * 32
                struct.pack_into(">I", locations, idx * 4, (cur_sector << 8) | (n_sec & 0xFF))
                struct.pack_into(">I", timestamps, idx * 4, now_s)
                cur_sector += n_sec
                total_chunks += 1

            with open(region_dir / f"r.{rx}.{rz}.mca", "wb") as f:
                f.write(locations)
                f.write(timestamps)
                f.write(payloads)

        dp_dir = save_dir / "datapacks" / datapack_name
        self._build_height_datapack(
            dp_dir,
            datapack_name=datapack_name,
            cloud_height=cloud_height,
            datapack_zip_out=Path(datapack_zip_out) if datapack_zip_out is not None else None,
        )
        self._write_level_dat(save_dir, level_name=level_name, spawn=spawn, datapack_name=datapack_name)

        return {
            "backend": "wonders_core_compat (reconstructed, unverified)",
            "regions": len(regions),
            "chunks": total_chunks,
            "palette_states": len(self.pal.id_to_key),
            "datapack_dir": str(dp_dir),
            "elapsed_sec": round(time.time() - t0, 2),
        }


# =============================================================================
# Satellite Map Renderer & World Archive Helper
# =============================================================================

def render_satellite_map(
    cv: WonderCanvas,
    out_path: Union[str, Path],
    labels: Optional[List[Tuple[int, int, str]]] = None,
    scale: int = 1,
) -> Path:
    """Render a shaded top-down satellite map PNG directly from a WonderCanvas."""
    g = cv.grid  # [H, D, W]
    H, D, W = g.shape

    # Build O(1) RGB lookup table from WonderCanvas palette -> DEFAULT_VOCAB colors
    rgb_lut = np.full((len(cv.pal.id_to_key) + 1, 3), 128, dtype=np.uint8)
    rgb_lut[0] = (20, 26, 36)
    for pid, key in enumerate(cv.pal.id_to_key):
        if pid == 0:
            continue
        base = key.split("[", 1)[0].replace("minecraft:", "").strip().lower()
        vid = DEFAULT_VOCAB.name_to_id.get(base)
        if vid is not None:
            rgb_lut[pid] = DEFAULT_VOCAB.colors[vid]

    occ = g > 0
    has_any = occ.any(axis=0)  # [D, W]
    top_y = (H - 1) - np.argmax(occ[::-1, :, :], axis=0)
    zz, xx = np.meshgrid(np.arange(D), np.arange(W), indexing="ij")
    top_pid = np.where(has_any, g[top_y, zz, xx], 0)

    rgb = rgb_lut[np.clip(top_pid, 0, len(rgb_lut) - 1)].astype(np.float32)
    # Subtle NW hill-shading + elevation lift
    dy_x = np.diff(top_y.astype(np.float32), axis=1, prepend=top_y[:, :1].astype(np.float32))
    dy_z = np.diff(top_y.astype(np.float32), axis=0, prepend=top_y[:1, :].astype(np.float32))
    shade = np.clip(0.88 + 0.03 * (dy_x + dy_z) + 0.14 * (top_y.astype(np.float32) / max(1, H - 1)), 0.55, 1.20)
    rgb = np.clip(rgb * shade[:, :, None], 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    sc = max(1, int(scale))
    if sc > 1:
        img = img.resize((W * sc, D * sc), resample=Image.NEAREST)

    if labels:
        draw = ImageDraw.Draw(img)
        for wx, wz, text in labels:
            px = int((int(wx) - cv.x0) * sc)
            pz = int((int(wz) - cv.z0) * sc)
            if 0 <= px < img.width and 0 <= pz < img.height:
                draw.ellipse((px - 4, pz - 4, px + 4, pz + 4), fill=(255, 220, 64), outline=(16, 16, 20))
                draw.text((px + 7, max(2, pz - 6)), str(text), fill=(255, 255, 255))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return out_p


def zip_save_folder(world_dir: Union[str, Path], zip_path: Union[str, Path]) -> float:
    """Zip a Minecraft world folder and return archive size in MB."""
    wdir = Path(world_dir)
    zpath = Path(zip_path)
    zpath.parent.mkdir(parents=True, exist_ok=True)
    root_name = wdir.name
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(wdir.rglob("*")):
            if fp.is_file():
                arc = f"{root_name}/{fp.relative_to(wdir).as_posix()}"
                zf.write(fp, arcname=arc)
    return zpath.stat().st_size / (1024.0 * 1024.0)
