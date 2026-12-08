"""
Sponge Schematic v3 (.schem) exporter, deterministic structural post-processor,
and fast pure-NumPy/PIL 4-view shaded isometric preview renderer.

Allows direct drag-and-drop into Minecraft Java 1.20–1.21.11 (WorldEdit / FAWE / Axiom)
and instant visual QA during dataset extraction & pretraining!
"""

from __future__ import annotations

import gzip
import io
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import nbtlib
from nbtlib import tag
from PIL import Image, ImageDraw
from scipy import ndimage

from .vocab import BlockVocab, DEFAULT_VOCAB, decode_geom_state


def _encode_varints(arr: np.ndarray) -> bytes:
    """Encode 1D integer array to Sponge varint bytes."""
    flat = np.asarray(arr, dtype=np.int32).ravel()
    if flat.size == 0:
        return b""
    if int(flat.max()) < 128:
        return flat.astype(np.uint8).tobytes()
    out = bytearray()
    for val in flat.tolist():
        v = val
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
    return bytes(out)


def postprocess_voxels(
    block_grid: np.ndarray,
    state_grid: np.ndarray,
    vocab: BlockVocab = DEFAULT_VOCAB,
    remove_tiny_floaters: bool = True,
    min_component_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic cleanup for generated 64^3 Minecraft voxels:
      1. Remove tiny isolated floating noise speckles (< min_component_size connected blocks).
      2. Enforce door upper/lower pair consistency.
      3. Clear geom_state on air blocks.
    """
    bg = block_grid.copy()
    sg = state_grid.copy()

    if remove_tiny_floaters:
        solid = bg > 0
        if np.any(solid):
            labeled, num = ndimage.label(solid)
            if num > 1:
                counts = np.bincount(labeled.ravel())
                # Keep largest component + any component >= min_component_size
                keep = counts >= min_component_size
                keep[0] = False
                largest = int(np.argmax(counts[1:])) + 1
                keep[largest] = True
                remove_mask = solid & (~keep[labeled])
                bg[remove_mask] = 0
                sg[remove_mask] = 0

    # Ensure air always has state 0
    sg[bg == 0] = 0

    # Fix unpaired doors: if a door block has no door above/below, convert to matching planks or remove upper orphan
    door_ids = {i for i, n in enumerate(vocab.id_to_name) if n.endswith("_door")}
    if door_ids:
        sx, sy, sz = bg.shape
        xs, ys, zs = np.nonzero(np.isin(bg, list(door_ids)))
        for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
            bid = int(bg[x, y, z])
            st = int(sg[x, y, z])
            is_upper = (23 <= st <= 26) or (7 <= st <= 10)
            if is_upper:
                if y == 0 or int(bg[x, y - 1, z]) != bid:
                    bg[x, y, z] = 0
                    sg[x, y, z] = 0
            else:
                if y + 1 < sy and int(bg[x, y + 1, z]) == 0:
                    bg[x, y + 1, z] = bid
                    # Match facing as upper half
                    if 19 <= st <= 22:
                        sg[x, y + 1, z] = st + 4
                    elif 1 <= st <= 4:
                        sg[x, y + 1, z] = 23 + (st - 1)
                    else:
                        sg[x, y + 1, z] = 23

    return bg, sg


def _auto_connect_props(
    bg: np.ndarray,
    x: int, y: int, z: int,
    bname: str,
    props: Dict[str, str],
) -> Dict[str, str]:
    """Compute neighbor-dependent connection properties for fences, walls, panes, iron_bars."""
    is_fence_or_pane = (
        bname.endswith("_fence")
        or bname.endswith("_pane")
        or bname == "iron_bars"
        or bname == "glass_pane"
    )
    is_wall = bname.endswith("_wall")
    if not (is_fence_or_pane or is_wall):
        return props

    sx, sy, sz = bg.shape
    out = dict(props)
    neighbors = {
        "north": (x, y, z - 1),
        "south": (x, y, z + 1),
        "east": (x + 1, y, z),
        "west": (x - 1, y, z),
    }
    if is_wall:
        has_above = (y + 1 < sy) and (bg[x, y + 1, z] > 0)
        connected = 0
        for d, (nx, ny, nz) in neighbors.items():
            if 0 <= nx < sx and 0 <= nz < sz and bg[nx, ny, nz] > 0:
                out[d] = "tall" if has_above else "low"
                connected += 1
            else:
                out[d] = "none"
        out["up"] = "true" if (connected != 2 or has_above) else "false"
    else:
        for d, (nx, ny, nz) in neighbors.items():
            if 0 <= nx < sx and 0 <= nz < sz and bg[nx, ny, nz] > 0:
                out[d] = "true"
            else:
                out[d] = "false"
    return out


def export_sponge_schem_v3(
    block_grid: np.ndarray,
    state_grid: np.ndarray,
    out_path: str,
    vocab: BlockVocab = DEFAULT_VOCAB,
    data_version: int = 4189,  # Minecraft 1.21.4+ / compatible up to 1.21.11
    postprocess: bool = True,
    trim_air: bool = True,
) -> str:
    """Export (X, Y, Z) block_id + geom_state grids to a valid Sponge Schematic v3 (.schem)."""
    if postprocess:
        bg, sg = postprocess_voxels(block_grid, state_grid, vocab)
    else:
        bg, sg = block_grid, state_grid

    if trim_air and np.any(bg > 0):
        xs, ys, zs = np.nonzero(bg > 0)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        z0, z1 = int(zs.min()), int(zs.max()) + 1
        bg = bg[x0:x1, y0:y1, z0:z1]
        sg = sg[x0:x1, y0:y1, z0:z1]

    sx, sy, sz = bg.shape
    palette: Dict[str, int] = {"minecraft:air": 0}
    data_yzx = np.zeros((sy, sz, sx), dtype=np.int32)

    # Build palette strings & fill data array (YZX order for Sponge v3)
    nz_x, nz_y, nz_z = np.nonzero(bg > 0)
    for x, y, z in zip(nz_x.tolist(), nz_y.tolist(), nz_z.tolist()):
        bid = int(bg[x, y, z])
        st = int(sg[x, y, z])
        bname = vocab.decode_id(bid)
        props = decode_geom_state(bname, st)
        props = _auto_connect_props(bg, x, y, z, bname, props)
        if props:
            pstr = ",".join(f"{k}={v}" for k, v in sorted(props.items()))
            full = f"minecraft:{bname}[{pstr}]"
        else:
            full = f"minecraft:{bname}"
        idx = palette.get(full)
        if idx is None:
            idx = len(palette)
            palette[full] = idx
        data_yzx[y, z, x] = idx

    pal_nbt = tag.Compound({k: tag.Int(v) for k, v in palette.items()})
    encoded_bytes = _encode_varints(data_yzx)
    # nbtlib ByteArray uses signed int8
    signed_bytes = np.frombuffer(encoded_bytes, dtype=np.int8)

    schematic = tag.Compound({
        "Version": tag.Int(3),
        "DataVersion": tag.Int(data_version),
        "Width": tag.Short(sx),
        "Height": tag.Short(sy),
        "Length": tag.Short(sz),
        "Offset": tag.IntArray([0, 0, 0]),
        "Metadata": tag.Compound({
            "Name": tag.String(os.path.splitext(os.path.basename(out_path))[0]),
            "Author": tag.String("MCVoxelAI"),
        }),
        "Blocks": tag.Compound({
            "Palette": pal_nbt,
            "Data": tag.ByteArray(signed_bytes),
            "BlockEntities": tag.List[tag.Compound]([]),
        }),
    })

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    nbt_file = nbtlib.File({"Schematic": schematic})
    buf = io.BytesIO()
    nbt_file.write(buf)
    with gzip.open(out_path, "wb", compresslevel=6) as f:
        f.write(buf.getvalue())
    return out_path


# ---------------------------------------------------------------------------
# Fast Pure-NumPy 4-View Shaded Isometric Preview Renderer
# ---------------------------------------------------------------------------

def _render_single_iso_view(
    block_grid: np.ndarray,
    vocab: BlockVocab,
    rot_k: int = 0,
    canvas_size: int = 256,
) -> np.ndarray:
    """
    Render a fast, depth-sorted, directional-lit + height-AO isometric view of a 64^3 cube.
    Uses vectorized Painter's algorithm over surface voxels only (~15ms per view!).
    """
    bg = np.rot90(block_grid, k=rot_k, axes=(0, 2))
    sx, sy, sz = bg.shape

    # Extract only surface voxels (any 6-neighbor is air or boundary)
    solid = bg > 0
    if not np.any(solid):
        return np.full((canvas_size, canvas_size, 3), 24, dtype=np.uint8)

    padded = np.pad(solid, 1, mode="constant", constant_values=False)
    exposed_top = solid & (~padded[1:-1, 2:, 1:-1])
    exposed_x = solid & (~padded[2:, 1:-1, 1:-1])
    exposed_z = solid & (~padded[1:-1, 1:-1, 2:])
    exposed_any = (
        exposed_top
        | exposed_x
        | exposed_z
        | (solid & (~padded[:-2, 1:-1, 1:-1]))
        | (solid & (~padded[1:-1, :-2, 1:-1]))
        | (solid & (~padded[1:-1, 1:-1, :-2]))
    )

    xs, ys, zs = np.nonzero(exposed_any)
    bids = bg[xs, ys, zs]

    # Painter's depth: back-to-front along viewing vector (+x, +y, +z)
    depth = xs.astype(np.int32) + zs.astype(np.int32) + ys.astype(np.int32) * 2
    order = np.argsort(depth)
    xs = xs[order]
    ys = ys[order]
    zs = zs[order]
    bids = bids[order]

    # Base albedo + simple directional shading & height ambient occlusion
    rgb = vocab.colors[bids].astype(np.float32)
    top_f = exposed_top[xs, ys, zs]
    x_f = exposed_x[xs, ys, zs]
    z_f = exposed_z[xs, ys, zs]

    shade = np.full(xs.shape, 0.72, dtype=np.float32)
    shade = np.where(z_f, 0.80, shade)
    shade = np.where(x_f, 0.90, shade)
    shade = np.where(top_f, 1.08, shade)
    # Subtle vertical ambient gradient (brighter higher up)
    height_boost = 0.82 + 0.24 * (ys.astype(np.float32) / max(sy - 1, 1))
    rgb = np.clip(rgb * (shade * height_boost)[:, None], 0, 255).astype(np.uint8)

    # Isometric projection to [canvas_size, canvas_size]
    # u = (x - z), v = (x + z)*0.5 - y*1.15
    scale = canvas_size / (sx * 2.15)
    u = ((xs - zs) * scale + canvas_size * 0.5).astype(np.int32)
    v = (((xs + zs) * 0.5 - ys * 1.15) * scale + canvas_size * 0.52).astype(np.int32)

    img = np.full((canvas_size, canvas_size, 3), 24, dtype=np.uint8)
    # Subtle sky gradient background
    grad = np.linspace(38, 18, canvas_size, dtype=np.uint8)[:, None, None]
    img[:, :, 0] = grad[:, :, 0]
    img[:, :, 1] = np.clip(grad[:, :, 0].astype(np.int32) + 6, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(grad[:, :, 0].astype(np.int32) + 18, 0, 255).astype(np.uint8)

    # Splat 2x2 or 3x3 pixel block stamps back-to-front
    r = max(1, int(round(scale * 0.75)))
    for dy_p in range(-r, r + 1):
        vy = v + dy_p
        m_y = (vy >= 0) & (vy < canvas_size)
        for dx_p in range(-r, r + 1):
            ux = u + dx_p
            m = m_y & (ux >= 0) & (ux < canvas_size)
            img[vy[m], ux[m]] = rgb[m]

    return img


def render_4view_preview(
    block_grid: np.ndarray,
    vocab: BlockVocab = DEFAULT_VOCAB,
    tile_size: int = 256,
    out_path: Optional[str] = None,
    title: Optional[str] = None,
) -> Image.Image:
    """Render a crisp 2x2 4-angle isometric preview PNG of a 64^3 Minecraft cube."""
    views = [_render_single_iso_view(block_grid, vocab, rot_k=k, canvas_size=tile_size) for k in range(4)]
    top = np.concatenate([views[0], views[1]], axis=1)
    bot = np.concatenate([views[2], views[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    im = Image.fromarray(grid, mode="RGB")
    if title:
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, tile_size * 2, 20], fill=(15, 18, 26))
        draw.text((6, 4), title[:80], fill=(235, 240, 250))
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        im.save(out_path)
    return im
