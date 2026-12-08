"""
Ouranos 3.0 Unified Commercial Inference Engine — All-in-One Minecraft 3D Architecture Pipeline:
  1. Text-to-MC           (--prompt "唐风红墙三层古塔配飞檐与庭院")
  2. Image/Sketch-to-MC   (--image concept_castle.png)
  3. Video-to-MC (#8)     (--video flyaround.mp4 -> 4-view sharp keyframes -> fused DINOv2)
  4. Web-RAG Reference (#7) (--web-search "北京故宫太和殿" or --osm-place "Forbidden City")
  5. 3D Mesh / White-Model 1-Click Painting (#3) (--mesh castle.obj --paint-only)
  6. Selective 3D Box Repaint (#2) (--init-schem house.schem --repaint-box 16,0,16,48,32,48)
  7. Seamless Sliding-Window Multi-Tile Outpainting (--tiles 2x2 / 3x3)
  8. Living-World Polish (#6) (ground pinhole repair, anti-mob ceiling lanterns, stair alignment)

Supports BOTH:
  - Ouranos 3.0 Two-Stage Decoupled Pipeline (Stage A GeoDiT3D + GeoVAE3D -> Stage B VoxelPainter3D)
  - Legacy Ouranos 1.0/2.0 Single-Stage Pipeline (VoxelDiT3D + VoxelVAE3D)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
from mcvoxel.models.matvae3d import MatVAE3D, MatVAEConfig
from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
from mcvoxel.models.painter3d import VoxelPainter3D, PainterConfig
from mcvoxel.parsers import parse_schem_bytes, parse_litematic_bytes, parse_legacy_schematic_bytes, CROP_SIZE
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview
from mcvoxel.postprocess import polish_living_world


def _load_schem_grid(schem_path: str, vocab: BlockVocab, target_size: int = CROP_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    with open(schem_path, "rb") as f:
        raw = f.read()
    ext = os.path.splitext(schem_path)[1].lower()
    if ext == ".litematic":
        regs = parse_litematic_bytes(raw, vocab)
        if not regs:
            raise ValueError(f"Failed to parse litematic: {schem_path}")
        bv, sv = regs[0][1], regs[0][2]
    elif ext == ".schematic":
        parsed = parse_legacy_schematic_bytes(raw, vocab)
        if parsed is None:
            raise ValueError(f"Failed to parse schematic: {schem_path}")
        bv, sv = parsed
    else:
        parsed = parse_schem_bytes(raw, vocab)
        if parsed is None:
            raise ValueError(f"Failed to parse schem: {schem_path}")
        bv, sv = parsed

    bg = np.zeros((target_size, target_size, target_size), dtype=np.int64)
    sg = np.zeros((target_size, target_size, target_size), dtype=np.int64)
    sx, sy, sz = [min(target_size, d) for d in bv.shape]
    ox = (target_size - sx) // 2
    oz = (target_size - sz) // 2
    bg[ox:ox + sx, 0:sy, oz:oz + sz] = bv[:sx, :sy, :sz]
    sg[ox:ox + sx, 0:sy, oz:oz + sz] = sv[:sx, :sy, :sz]
    return bg, sg


def _load_init_latent(
    schem_path: str,
    vae: torch.nn.Module,
    vocab: BlockVocab,
    latent_mean: float,
    latent_std: float,
    device: torch.device,
    target_size: int = CROP_SIZE,
) -> torch.Tensor:
    """Encode an existing .schem/.litematic mockup to normalized Stage 1/A1 latent."""
    bg, sg = _load_schem_grid(schem_path, vocab, target_size=target_size)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if isinstance(vae, GeoVAE3D):
            occ_t = torch.from_numpy((bg > 0).astype(np.float32)[None]).to(device)
            mu, _ = vae.encode(occ_t)
        else:
            mu, _ = vae.encode(torch.from_numpy(bg[None]).to(device), torch.from_numpy(sg[None]).to(device))
    return (mu.float() - latent_mean) / latent_std


@torch.no_grad()
def paint_sliding_window(
    painter: VoxelPainter3D,
    occ_np: np.ndarray,
    steps: int = 12,
    cfg_scale: float = 2.0,
    temperature: float = 0.35,
    top_k: int = 6,
    siglip: Optional[torch.Tensor] = None,
    dino: Optional[torch.Tensor] = None,
    text_seq: Optional[torch.Tensor] = None,
    text_mask: Optional[torch.Tensor] = None,
    seed: int = 42,
    init_blocks_np: Optional[np.ndarray] = None,
    init_states_np: Optional[np.ndarray] = None,
    repaint_mask_np: Optional[np.ndarray] = None,
    window: int = 64,
    overlap: int = 32,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-seam Stage B VoxelPainter3D inference for ANY 3D grid size (64^3 single build,
    96x64x96 / 128x64x128 multi-tile district, OR giant megaworld regions!).
    Already-painted overlap strips are passed via `init_blocks` and kept LOCKED while painting
    adjacent windows so material palettes & facade lines continue seamlessly across tile borders!
    """
    sx, sy, sz = occ_np.shape
    occ_bool = occ_np > 0

    # Fast single-window path (exact 64^3 or smaller -> pad cleanly to 64^3)
    if sx <= window and sy <= window and sz <= window:
        pad_occ = np.zeros((window, window, window), dtype=bool)
        pad_occ[:sx, :sy, :sz] = occ_bool
        occ_t = torch.from_numpy(pad_occ[None]).to(device)

        ib_t = is_t = rm_t = None
        if init_blocks_np is not None:
            pad_b = np.zeros((window, window, window), dtype=np.int64)
            pad_b[:sx, :sy, :sz] = init_blocks_np
            ib_t = torch.from_numpy(pad_b[None]).to(device)
            if init_states_np is not None:
                pad_s = np.zeros((window, window, window), dtype=np.int64)
                pad_s[:sx, :sy, :sz] = init_states_np
                is_t = torch.from_numpy(pad_s[None]).to(device)
        if repaint_mask_np is not None:
            pad_r = np.zeros((window, window, window), dtype=bool)
            pad_r[:sx, :sy, :sz] = repaint_mask_np > 0
            rm_t = torch.from_numpy(pad_r[None]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pb, ps = painter.paint(
                occ_t, steps=steps, cfg_scale=cfg_scale, temperature=temperature, top_k=top_k,
                siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask, seed=seed,
                init_blocks=ib_t, init_states=is_t, repaint_mask=rm_t,
            )
        return (
            pb[0, :sx, :sy, :sz].cpu().numpy().astype(np.uint16),
            ps[0, :sx, :sy, :sz].cpu().numpy().astype(np.uint8),
        )

    # Multi-window sliding-overlap zero-seam painter
    step = max(16, window - overlap)
    full_b = init_blocks_np.astype(np.int64).copy() if init_blocks_np is not None else np.zeros((sx, sy, sz), dtype=np.int64)
    full_s = init_states_np.astype(np.int64).copy() if init_states_np is not None else np.zeros((sx, sy, sz), dtype=np.int64)
    if init_blocks_np is not None and repaint_mask_np is not None:
        done_mask = occ_bool & (~(repaint_mask_np > 0))
    elif init_blocks_np is not None:
        done_mask = occ_bool & (full_b > 0)
    else:
        done_mask = np.zeros((sx, sy, sz), dtype=bool)

    def _starts(total: int) -> List[int]:
        if total <= window:
            return [0]
        pts = list(range(0, total - window + 1, step))
        if pts[-1] != total - window:
            pts.append(total - window)
        return pts

    xs_list, ys_list, zs_list = _starts(sx), _starts(sy), _starts(sz)
    win_idx = 0
    for x0 in xs_list:
        for y0 in ys_list:
            for z0 in zs_list:
                x1, y1, z1 = min(sx, x0 + window), min(sy, y0 + window), min(sz, z0 + window)
                sub_occ = occ_bool[x0:x1, y0:y1, z0:z1]
                sub_done = done_mask[x0:x1, y0:y1, z0:z1]
                sub_todo = sub_occ & (~sub_done)
                if not sub_todo.any():
                    continue  # Sparse air/done skipping!

                w_occ = np.zeros((window, window, window), dtype=bool)
                w_b = np.zeros((window, window, window), dtype=np.int64)
                w_s = np.zeros((window, window, window), dtype=np.int64)
                w_rm = np.zeros((window, window, window), dtype=bool)
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                w_occ[:dx, :dy, :dz] = sub_occ
                w_b[:dx, :dy, :dz] = np.where(sub_done, full_b[x0:x1, y0:y1, z0:z1], 0)
                w_s[:dx, :dy, :dz] = np.where(sub_done, full_s[x0:x1, y0:y1, z0:z1], 0)
                w_rm[:dx, :dy, :dz] = sub_todo

                has_init = bool(sub_done.any())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pb, ps = painter.paint(
                        torch.from_numpy(w_occ[None]).to(device),
                        steps=steps, cfg_scale=cfg_scale, temperature=temperature, top_k=top_k,
                        siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
                        seed=seed + win_idx * 37,
                        init_blocks=torch.from_numpy(w_b[None]).to(device) if has_init else None,
                        init_states=torch.from_numpy(w_s[None]).to(device) if has_init else None,
                        repaint_mask=torch.from_numpy(w_rm[None]).to(device) if has_init else None,
                    )
                pb_np = pb[0, :dx, :dy, :dz].cpu().numpy()
                ps_np = ps[0, :dx, :dy, :dz].cpu().numpy()
                full_b[x0:x1, y0:y1, z0:z1] = np.where(sub_todo, pb_np, full_b[x0:x1, y0:y1, z0:z1])
                full_s[x0:x1, y0:y1, z0:z1] = np.where(sub_todo, ps_np, full_s[x0:x1, y0:y1, z0:z1])
                done_mask[x0:x1, y0:y1, z0:z1] |= sub_todo
                win_idx += 1

    return full_b.astype(np.uint16), full_s.astype(np.uint8)


@torch.no_grad()
def paint_with_matdit_sliding(
    matdit: VoxelDiT3D,
    matvae: MatVAE3D,
    geovae: GeoVAE3D,
    occ_np: np.ndarray,
    mat_mean: float,
    mat_std: float,
    geo_mean: float,
    geo_std: float,
    steps: int = 32,
    cfg_scale: float = 3.0,
    siglip: Optional[torch.Tensor] = None,
    dino: Optional[torch.Tensor] = None,
    text_seq: Optional[torch.Tensor] = None,
    text_mask: Optional[torch.Tensor] = None,
    seed: int = 42,
    init_blocks_np: Optional[np.ndarray] = None,
    init_states_np: Optional[np.ndarray] = None,
    repaint_mask_np: Optional[np.ndarray] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    True TRELLIS Stage B2 Continuous Material Flow-Matching Painter (`MatDiT3D` + `MatVAE3D`).
    Paints ANY 3D binary occupancy white-model `occ_np` [X, Y, Z] (64^3 single build, 96x64x96,
    128x64x128, or megaworld tiles!) with zero synonym-splitting and zero sky confetti!
    Supports:
      - Seamless sliding-window latent outpainting (locks already-painted overlap in `z_ctx`!)
      - #2 Selective 3D Bounding-Box Repaint (`init_blocks_np` + `repaint_mask_np` locks outside voxels!)
    """
    L = matdit.cfg.latent_size  # 16
    W = L * 4                   # 64
    ov_lat = L // 2             # 8 (32 blocks)
    step_vox = (L - ov_lat) * 4 # 32 blocks
    sx, sy, sz = occ_np.shape
    occ_bool = occ_np > 0

    def _starts(total: int) -> List[int]:
        if total <= W:
            return [0]
        pts = list(range(0, total - W + 1, step_vox))
        if pts[-1] != total - W:
            pts.append(total - W)
        return pts

    full_b = init_blocks_np.astype(np.uint16).copy() if init_blocks_np is not None else np.zeros((sx, sy, sz), dtype=np.uint16)
    full_s = init_states_np.astype(np.uint8).copy() if init_states_np is not None else np.zeros((sx, sy, sz), dtype=np.uint8)
    if init_blocks_np is not None and repaint_mask_np is not None:
        done_mask = occ_bool & (~(repaint_mask_np > 0))
    elif init_blocks_np is not None:
        done_mask = occ_bool & (full_b > 0)
    else:
        done_mask = np.zeros((sx, sy, sz), dtype=bool)

    win_idx = 0
    for x0 in _starts(sx):
        for y0 in _starts(sy):
            for z0 in _starts(sz):
                x1, y1, z1 = min(sx, x0 + W), min(sy, y0 + W), min(sz, z0 + W)
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                sub_occ = occ_bool[x0:x1, y0:y1, z0:z1]
                sub_done = done_mask[x0:x1, y0:y1, z0:z1]
                sub_todo = sub_occ & (~sub_done)
                if not sub_todo.any():
                    continue

                w_occ = np.zeros((W, W, W), dtype=bool)
                w_occ[:dx, :dy, :dz] = sub_occ
                occ_t = torch.from_numpy(w_occ[None]).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_geo_raw, _ = geovae.encode(occ_t.float())
                    z_geo = (z_geo_raw.float() - geo_mean) / geo_std

                    inpaint_mask_lat = None
                    z_ctx_lat = None
                    if sub_done.any():
                        w_b = np.zeros((W, W, W), dtype=np.int64)
                        w_s = np.zeros((W, W, W), dtype=np.int64)
                        w_b[:dx, :dy, :dz] = np.where(sub_done, full_b[x0:x1, y0:y1, z0:z1], 0)
                        w_s[:dx, :dy, :dz] = np.where(sub_done, full_s[x0:x1, y0:y1, z0:z1], 0)
                        zm_init, _ = matvae.encode(torch.from_numpy(w_b[None]).to(device), torch.from_numpy(w_s[None]).to(device))
                        z_ctx_lat = ((zm_init.float() - mat_mean) / mat_std).to(dtype=torch.bfloat16)
                        w_done = np.zeros((W, W, W), dtype=np.float32)
                        w_done[:dx, :dy, :dz] = sub_done.astype(np.float32)
                        # Lock latent cells where >50% of voxels are already painted/locked
                        m_lat = torch.nn.functional.avg_pool3d(
                            torch.from_numpy(w_done[None, None]).to(device), kernel_size=4, stride=4
                        )
                        inpaint_mask_lat = (m_lat > 0.5).to(dtype=torch.bfloat16)

                    z_mat_norm = matdit.sample(
                        batch_size=1, steps=steps, cfg_scale=cfg_scale, cond=None,
                        inpaint_mask=inpaint_mask_lat, z_ctx=z_ctx_lat,
                        siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
                        extra_cond=z_geo, device=device, seed=seed + win_idx * 37,
                    )
                    pb, ps = matvae.decode_voxels(z_mat_norm.float() * mat_std + mat_mean, occ_t)

                pb_np = pb[0, :dx, :dy, :dz].cpu().numpy().astype(np.uint16)
                ps_np = ps[0, :dx, :dy, :dz].cpu().numpy().astype(np.uint8)
                full_b[x0:x1, y0:y1, z0:z1] = np.where(sub_todo, pb_np, full_b[x0:x1, y0:y1, z0:z1])
                full_s[x0:x1, y0:y1, z0:z1] = np.where(sub_todo, ps_np, full_s[x0:x1, y0:y1, z0:z1])
                done_mask[x0:x1, y0:y1, z0:z1] |= sub_todo
                win_idx += 1

    return full_b, full_s


@torch.no_grad()
def generate_ouranos3_world(
    geodit: Optional[VoxelDiT3D],
    geovae: Optional[GeoVAE3D],
    painter: Optional[VoxelPainter3D] = None,
    latent_mean: float = 0.0,
    latent_std: float = 1.0,
    matdit: Optional[VoxelDiT3D] = None,
    matvae: Optional[MatVAE3D] = None,
    mat_mean: float = 0.0,
    mat_std: float = 1.0,
    partnet: Optional[object] = None,
    style_palette: Optional[str] = None,
    mv_painter: Optional[object] = None,
    prompt_text: str = "",
    ref_images: Optional[List[Image.Image]] = None,
    mv_steps: int = 28,
    mv_cfg: float = 7.5,
    mv_cn_scale: float = 0.88,
    max_palette: int = 14,
    tiles_x: int = 1,
    tiles_z: int = 1,
    geo_steps: int = 40,
    geo_cfg: float = 3.5,
    paint_steps: int = 32,
    paint_cfg: float = 3.0,
    paint_temp: float = 0.35,
    paint_top_k: int = 6,
    siglip: Optional[torch.Tensor] = None,
    dino: Optional[torch.Tensor] = None,
    text_seq: Optional[torch.Tensor] = None,
    text_mask: Optional[torch.Tensor] = None,
    z_init: Optional[torch.Tensor] = None,
    strength: float = 1.0,
    white_model_occ: Optional[np.ndarray] = None,
    seed: int = 42,
    vocab: BlockVocab = DEFAULT_VOCAB,
    polish: bool = True,
    skirt_blend: bool = False,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Full Ouranos 3.0 Two-Stage Commercial Architecture Pipeline:
      Stage A: GeoDiT3D + GeoVAE3D -> razor-sharp 3D occupancy white-model (or direct `white_model_occ`)
      Stage B: MultiViewControlNetPainter (Option B SDXL ControlNet + OKLab K-Palette, PREFERRED!)
               OR fast 3D MatDiT3D + MatVAE3D / legacy VoxelPainter3D
      Stage C (#6): Living-World Post-Processing (ground pinhole repair, debris pruning, stairs, ceiling lanterns)
    """
    if white_model_occ is not None:
        full_occ = white_model_occ.astype(bool)
    else:
        L = geodit.cfg.latent_size
        vox_size = L * 4
        overlap_lat = L // 2
        step_lat = L - overlap_lat
        step_vox = step_lat * 4
        half_ov = (overlap_lat * 4) // 2

        total_lat_x = L + (tiles_x - 1) * step_lat
        total_lat_z = L + (tiles_z - 1) * step_lat
        z_canvas = torch.zeros((1, geodit.cfg.z_channels, total_lat_x, L, total_lat_z), device=device, dtype=torch.bfloat16)
        filled = torch.zeros((1, 1, total_lat_x, L, total_lat_z), device=device, dtype=torch.bfloat16)

        for tx in range(tiles_x):
            for tz in range(tiles_z):
                x0 = tx * step_lat
                z0 = tz * step_lat
                mask = filled[:, :, x0:x0 + L, :, z0:z0 + L].clone()
                z_ctx = z_canvas[:, :, x0:x0 + L, :, z0:z0 + L].clone()
                has_ctx = bool(mask.sum().item() > 0)
                use_init = z_init if (tx == 0 and tz == 0 and z_init is not None) else None
                use_str = strength if use_init is not None else 1.0

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_tile = geodit.sample(
                        batch_size=1, steps=geo_steps, cfg_scale=geo_cfg, cond=None,
                        inpaint_mask=mask if has_ctx else None,
                        z_ctx=z_ctx if has_ctx else None,
                        siglip=siglip, dino=dino if (tx == 0 and tz == 0) else None,
                        text_seq=text_seq, text_mask=text_mask,
                        z_init=use_init, strength=use_str,
                        device=device, seed=seed + tx * 100 + tz,
                    )
                z_canvas[:, :, x0:x0 + L, :, z0:z0 + L] = z_tile
                filled[:, :, x0:x0 + L, :, z0:z0 + L] = 1.0

        total_x = vox_size + (tiles_x - 1) * step_vox
        total_z = vox_size + (tiles_z - 1) * step_vox
        full_occ = np.zeros((total_x, vox_size, total_z), dtype=bool)
        for tx in range(tiles_x):
            for tz in range(tiles_z):
                x0 = tx * step_lat
                z0 = tz * step_lat
                z_tile = z_canvas[:, :, x0:x0 + L, :, z0:z0 + L].float() * latent_std + latent_mean
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    occ_tile = geovae.decode_occupancy(z_tile, threshold=0.5)[0].cpu().numpy()
                bx = tx * step_vox
                bz = tz * step_vox
                cx0 = half_ov if tx > 0 else 0
                cz0 = half_ov if tz > 0 else 0
                full_occ[bx + cx0:bx + vox_size, :, bz + cz0:bz + vox_size] = occ_tile[cx0:, :, cz0:]

    has_painter = (partnet is not None) or (mv_painter is not None) or (matdit is not None and matvae is not None and geovae is not None) or (painter is not None)
    if partnet is not None:
        from mcvoxel.arch_parts import compile_parts_to_mc, select_master_palette, design_palette_with_qwen
        parts_pred = partnet.predict_parts_sliding(full_occ, device=device)
        if style_palette and style_palette != "qwen_auto":
            pal = select_master_palette(prompt=prompt_text, style_key=style_palette)
        elif prompt_text or ref_images:
            pal = design_palette_with_qwen(prompt=prompt_text, ref_images=ref_images, vocab=vocab, device=str(device))
        else:
            pal = select_master_palette(prompt=prompt_text)
        full_b, full_s, _pn_meta = compile_parts_to_mc(
            full_occ, parts_pred, prompt=prompt_text, vocab=vocab, palette=pal,
            regularize=True, compile_stairs_slabs=True,
        )
    elif mv_painter is not None:
        full_b, full_s, _mv_meta = mv_painter.paint_white_model(
            full_occ, prompt=prompt_text, ref_images=ref_images, vocab=vocab,
            steps=mv_steps, cfg_scale=mv_cfg, controlnet_scale=mv_cn_scale,
            max_palette=max_palette, seed=seed, use_qwen_enrich=True,
        )
    elif matdit is not None and matvae is not None and geovae is not None:
        full_b, full_s = paint_with_matdit_sliding(
            matdit=matdit, matvae=matvae, geovae=geovae, occ_np=full_occ,
            mat_mean=mat_mean, mat_std=mat_std, geo_mean=latent_mean, geo_std=latent_std,
            steps=paint_steps, cfg_scale=paint_cfg,
            siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
            seed=seed, device=device,
        )
    elif painter is not None:
        full_b, full_s = paint_sliding_window(
            painter, full_occ, steps=paint_steps, cfg_scale=paint_cfg,
            temperature=paint_temp, top_k=paint_top_k,
            siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
            seed=seed, device=device,
        )
    else:
        white_id = vocab.name_to_id.get("quartz_block") or vocab.name_to_id.get("white_concrete") or 1
        full_b = np.where(full_occ, white_id, 0).astype(np.uint16)
        full_s = np.zeros_like(full_b, dtype=np.uint8)

    polish_stats: Dict[str, int] = {}
    if polish and has_painter:
        full_b, full_s, polish_stats = polish_living_world(
            full_b, full_s, vocab=vocab,
            enable_lighting=True, enable_ground_repair=True, enable_skirt_blend=skirt_blend,
        )
    return full_b, full_s, polish_stats


@torch.no_grad()
def generate_tiled_world(
    dit: VoxelDiT3D,
    vae: VoxelVAE3D,
    latent_mean: float,
    latent_std: float,
    tiles_x: int = 1,
    tiles_z: int = 1,
    steps: int = 40,
    cfg_scale: float = 3.5,
    siglip: Optional[torch.Tensor] = None,
    dino: Optional[torch.Tensor] = None,
    text_seq: Optional[torch.Tensor] = None,
    text_mask: Optional[torch.Tensor] = None,
    z_init: Optional[torch.Tensor] = None,
    strength: float = 1.0,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
):
    """Legacy single-stage Ouranos 1.0/2.0 generator (kept 100% backward compatible)."""
    L = dit.cfg.latent_size
    vox_size = L * 4
    overlap_lat = L // 2
    step_lat = L - overlap_lat
    step_vox = step_lat * 4
    half_ov = (overlap_lat * 4) // 2

    total_lat_x = L + (tiles_x - 1) * step_lat
    total_lat_z = L + (tiles_z - 1) * step_lat
    z_canvas = torch.zeros((1, dit.cfg.z_channels, total_lat_x, L, total_lat_z), device=device, dtype=torch.bfloat16)
    filled = torch.zeros((1, 1, total_lat_x, L, total_lat_z), device=device, dtype=torch.bfloat16)

    for tx in range(tiles_x):
        for tz in range(tiles_z):
            x0 = tx * step_lat
            z0 = tz * step_lat
            mask = filled[:, :, x0:x0 + L, :, z0:z0 + L].clone()
            z_ctx = z_canvas[:, :, x0:x0 + L, :, z0:z0 + L].clone()
            has_ctx = bool(mask.sum().item() > 0)
            use_init = z_init if (tx == 0 and tz == 0 and z_init is not None) else None
            use_str = strength if use_init is not None else 1.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z_tile = dit.sample(
                    batch_size=1, steps=steps, cfg_scale=cfg_scale, cond=None,
                    inpaint_mask=mask if has_ctx else None,
                    z_ctx=z_ctx if has_ctx else None,
                    siglip=siglip, dino=dino if (tx == 0 and tz == 0) else None,
                    text_seq=text_seq, text_mask=text_mask,
                    z_init=use_init, strength=use_str,
                    device=device, seed=seed + tx * 100 + tz,
                )
            z_canvas[:, :, x0:x0 + L, :, z0:z0 + L] = z_tile
            filled[:, :, x0:x0 + L, :, z0:z0 + L] = 1.0

    total_x = vox_size + (tiles_x - 1) * step_vox
    total_z = vox_size + (tiles_z - 1) * step_vox
    full_b = np.zeros((total_x, vox_size, total_z), dtype=np.uint16)
    full_s = np.zeros((total_x, vox_size, total_z), dtype=np.uint8)

    for tx in range(tiles_x):
        for tz in range(tiles_z):
            x0 = tx * step_lat
            z0 = tz * step_lat
            z_tile = z_canvas[:, :, x0:x0 + L, :, z0:z0 + L].float() * latent_std + latent_mean
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pb, ps = vae.decode_voxels(z_tile, occ_threshold=0.5)
            bx = tx * step_vox
            bz = tz * step_vox
            cx0 = half_ov if tx > 0 else 0
            cz0 = half_ov if tz > 0 else 0
            full_b[bx + cx0:bx + vox_size, :, bz + cz0:bz + vox_size] = pb[0, cx0:, :, cz0:].cpu().numpy().astype(np.uint16)
            full_s[bx + cx0:bx + vox_size, :, bz + cz0:bz + vox_size] = ps[0, cx0:, :, cz0:].cpu().numpy().astype(np.uint8)

    return full_b, full_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Ouranos 3.0 Unified Commercial Minecraft Architecture Generator")
    # Model checkpoints (supports Ouranos 3.0 two-stage OR legacy Ouranos 1/2 single-stage)
    parser.add_argument("--geovae-ckpt", type=str, default=None, help="Ouranos 3.0 Stage A1 GeoVAE3D checkpoint")
    parser.add_argument("--geodit-ckpt", type=str, default=None, help="Ouranos 3.0 Stage A2 GeoDiT3D checkpoint")
    parser.add_argument("--matvae-ckpt", type=str, default=None, help="Ouranos 3.0 Stage B1 MatVAE3D checkpoint")
    parser.add_argument("--matdit-ckpt", type=str, default=None, help="Ouranos 3.0 Stage B2 MatDiT3D checkpoint (preferred!)")
    parser.add_argument("--painter-ckpt", type=str, default=None, help="Legacy Stage B VoxelPainter3D checkpoint")
    parser.add_argument("--vae-ckpt", type=str, default=None, help="Legacy V1/V2 VoxelVAE3D checkpoint")
    parser.add_argument("--dit-ckpt", type=str, default=None, help="Legacy V1/V2 VoxelDiT3D checkpoint")
    parser.add_argument("--vocab", type=str, default=None)
    parser.add_argument("--out-dir", default="outputs")

    # Multimodal inputs
    parser.add_argument("--prompt", type=str, default=None, help="Chinese or English architectural prompt")
    parser.add_argument("--image", type=str, default=None, help="Reference photo / concept art / sketch")
    parser.add_argument("--video", type=str, default=None, help="#8 Video file (.mp4/.mov/.webm/.gif) -> 4-view fused DINOv2")
    parser.add_argument("--web-search", type=str, default=None, help="#7 Online Web-RAG real landmark query (e.g. 'Forbidden City Beijing')")
    parser.add_argument("--osm-place", type=str, default=None, help="#7 Real-world OpenStreetMap 2.5D city white-model")
    parser.add_argument("--mesh", type=str, default=None, help="#3 External 3D mesh (.obj/.glb/.stl) -> white-model -> Stage B paint")
    parser.add_argument("--init-schem", type=str, default=None, help="Rough .schem/.litematic for SDEdit, paint-only, or box repaint")
    parser.add_argument("--paint-only", action="store_true", help="Skip Stage A geometry and directly paint --init-schem/--mesh/--osm-place")
    parser.add_argument("--repaint-box", type=str, default=None, help="#2 Selective 3D region repaint box 'x0,y0,z0,x1,y1,z1'")

    # Sampling & polish controls
    parser.add_argument("--strength", type=float, default=0.60)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--tiles", type=str, default="1x1", help="1x1 (64^3), 2x2 (96x64x96), 3x3 (128x64x128)")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--cfg", type=float, default=3.5)
    parser.add_argument("--paint-steps", type=int, default=12)
    parser.add_argument("--paint-cfg", type=float, default=2.0)
    parser.add_argument("--paint-temp", type=float, default=0.35)
    parser.add_argument("--paint-topk", type=int, default=6)
    parser.add_argument("--painter-mode", type=str, default="auto", choices=["auto", "partnet", "mv", "matdit", "legacy"],
                        help="Stage B painter: auto/partnet (Ouranos 3.5 native 8-part compiler, best!), mv (SDXL), matdit")
    parser.add_argument("--partnet-ckpt", type=str, default=None, help="Ouranos 3.5 native PartNet3D checkpoint")
    parser.add_argument("--style-palette", type=str, default=None, help="Optional Master-Builder palette key (e.g. tang_imperial, gothic_cathedral)")
    parser.add_argument("--mv-steps", type=int, default=28)
    parser.add_argument("--mv-cfg", type=float, default=7.5)
    parser.add_argument("--mv-cn-scale", type=float, default=0.88)
    parser.add_argument("--max-palette", type=int, default=14)
    parser.add_argument("--no-polish", action="store_true", help="Disable #6 Living-World post-processing")
    parser.add_argument("--skirt-blend", action="store_true", help="Enable 360-deg terrain skirt blending")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = BlockVocab.load(args.vocab) if (args.vocab and os.path.exists(args.vocab)) else DEFAULT_VOCAB
    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve inputs from #7 Web-RAG, #8 Video, #3 Mesh, #7 OSM
    prompt_text = args.prompt or ""
    ref_images: List[Image.Image] = []
    if args.image:
        ref_images.append(Image.open(args.image).convert("RGB"))

    if args.web_search:
        from mcvoxel.web_rag import fetch_web_arch_reference, VerificationRequiredError
        try:
            rag = fetch_web_arch_reference(args.web_search, max_images=3, download_dir=os.path.join(args.out_dir, "web_rag"))
            print(f"[Web-RAG] Found {len(rag.image_paths)} reference photos for '{args.web_search}'")
            for p in rag.image_paths:
                ref_images.append(Image.open(p).convert("RGB"))
            if rag.summary and not prompt_text:
                prompt_text = f"{args.web_search}, {rag.summary[:220]}"
        except VerificationRequiredError as ve:
            print(f"[Web-RAG 需要人工验证] {ve}")
            return

    if args.video:
        from mcvoxel.video_to_arch import extract_sharp_multiview_keyframes
        vres = extract_sharp_multiview_keyframes(args.video, num_views=4, out_dir=os.path.join(args.out_dir, "video_views"))
        print(f"[Video-to-Arch] Extracted {len(vres.frames)} sharp views ({vres.duration_sec:.1f}s) -> {vres.contact_sheet_path}")
        ref_images.extend(vres.frames)

    white_occ: Optional[np.ndarray] = None
    if args.mesh:
        from mcvoxel.mesh_voxelize import voxelize_mesh_file
        white_occ = voxelize_mesh_file(args.mesh, grid_size=CROP_SIZE)
        print(f"[Mesh-to-MC] Voxelized {args.mesh} -> {int(white_occ.sum())} solid voxels")
    elif args.osm_place:
        from mcvoxel.web_rag import fetch_osm_city_white_model, VerificationRequiredError
        try:
            white_occ, osm_meta = fetch_osm_city_white_model(args.osm_place, grid_size=CROP_SIZE)
            print(f"[OSM-to-MC] Built 2.5D white-model for '{args.osm_place}' -> {int(white_occ.sum())} solid voxels ({osm_meta})")
        except VerificationRequiredError as ve:
            print(f"[OSM 需要人工验证] {ve}")
            return

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pn_default = os.path.join(root_dir, "runs", "ouranos35_partnet", "partnet_best.pt")
    partnet_ckpt = args.partnet_ckpt if (args.partnet_ckpt and os.path.exists(args.partnet_ckpt)) else (pn_default if os.path.exists(pn_default) else None)
    mv_root = os.path.join(root_dir, "models", "sdxl_mv_painter")
    mv_ready = os.path.isdir(os.path.join(mv_root, "sdxl-base-1.0")) and os.path.isdir(os.path.join(mv_root, "controlnet-depth-sdxl-1.0"))
    use_partnet = (args.painter_mode == "partnet") or (args.painter_mode == "auto" and partnet_ckpt is not None)
    use_mv_painter = (not use_partnet) and ((args.painter_mode == "mv") or (args.painter_mode == "auto" and mv_ready))
    is_ouranos3 = bool(args.geodit_ckpt or args.geovae_ckpt or args.matdit_ckpt or args.matvae_ckpt or args.painter_ckpt or use_partnet or use_mv_painter)

    # Encode multimodal conditioning (SigLIP2 + single/multi-view DINOv2)
    siglip_vec = None
    dino_toks = None
    text_seq = None
    text_mask = None
    if prompt_text or ref_images:
        from mcvoxel.conditioner import MultimodalConditioner
        from mcvoxel.video_to_arch import fuse_multiview_dino_embeddings
        siglip_repo = None
        if args.geodit_ckpt and os.path.exists(args.geodit_ckpt):
            siglip_repo = torch.load(args.geodit_ckpt, map_location="cpu", weights_only=False).get("siglip_repo")
        elif args.dit_ckpt and os.path.exists(args.dit_ckpt):
            siglip_repo = torch.load(args.dit_ckpt, map_location="cpu", weights_only=False).get("siglip_repo")
        cond_enc = MultimodalConditioner(device=device, siglip_repo=siglip_repo)
        if ref_images:
            if len(ref_images) == 1:
                dino_toks = cond_enc.encode_dino([ref_images[0]])
            else:
                d_list = [cond_enc.encode_dino([im])[0].cpu().numpy() for im in ref_images[:4]]
                fused = fuse_multiview_dino_embeddings(d_list)
                dino_toks = torch.from_numpy(fused[None]).to(device)
            if not prompt_text:
                siglip_vec = cond_enc.encode_siglip_image([ref_images[0]])
        if prompt_text:
            tv = cond_enc.encode_siglip_text([prompt_text])
            siglip_vec = torch.nn.functional.normalize(0.6 * tv + 0.4 * siglip_vec, dim=-1) if siglip_vec is not None else tv
        del cond_enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if is_ouranos3:
        geovae = None
        if args.geovae_ckpt and os.path.exists(args.geovae_ckpt):
            gvck = torch.load(args.geovae_ckpt, map_location="cpu", weights_only=False)
            geovae = GeoVAE3D(GeoVAEConfig.from_dict(gvck["cfg"])).to(device).eval()
            geovae.load_state_dict(gvck.get("ema_model", gvck["model"]))
            del gvck

        partnet = None
        if use_partnet and partnet_ckpt and os.path.exists(partnet_ckpt):
            from mcvoxel.models.partnet3d import OuranosPartNet3D, PartNetConfig
            pck = torch.load(partnet_ckpt, map_location="cpu", weights_only=False)
            partnet = OuranosPartNet3D(PartNetConfig.from_dict(pck["cfg"])).to(device).eval()
            partnet.load_state_dict(pck.get("ema_model", pck["model"]))
            del pck

        mv_painter = None
        if use_mv_painter:
            from mcvoxel.mv_painter import MultiViewControlNetPainter
            mv_painter = MultiViewControlNetPainter(model_root=mv_root, device=str(device))

        matvae = None
        if (not use_partnet) and (not use_mv_painter) and args.matvae_ckpt and os.path.exists(args.matvae_ckpt):
            mvck = torch.load(args.matvae_ckpt, map_location="cpu", weights_only=False)
            matvae = MatVAE3D(MatVAEConfig.from_dict(mvck["cfg"]), vocab_rgb=vocab.colors).to(device).eval()
            matvae.load_state_dict(mvck.get("ema_model", mvck["model"]))
            del mvck

        matdit = None
        mat_mean, mat_std, geo_mean_m, geo_std_m = 0.0, 1.0, 0.0, 1.0
        if (not use_partnet) and (not use_mv_painter) and args.matdit_ckpt and os.path.exists(args.matdit_ckpt):
            mdck = torch.load(args.matdit_ckpt, map_location="cpu", weights_only=False)
            matdit = VoxelDiT3D(DiTConfig.from_dict(mdck["cfg"])).to(device).eval()
            matdit.load_state_dict(mdck.get("ema_model", mdck["model"]))
            mat_mean = float(mdck.get("latent_mean", 0.0))
            mat_std = float(mdck.get("latent_std", 1.0))
            geo_mean_m = float(mdck.get("geo_mean", 0.0))
            geo_std_m = float(mdck.get("geo_std", 1.0))
            del mdck

        painter = None
        if (not use_partnet) and (not use_mv_painter) and matdit is None and args.painter_ckpt and os.path.exists(args.painter_ckpt):
            pck = torch.load(args.painter_ckpt, map_location="cpu", weights_only=False)
            painter = VoxelPainter3D(PainterConfig.from_dict(pck["cfg"])).to(device).eval()
            painter.load_state_dict(pck.get("ema_model", pck["model"]))
            del pck

        # Mode A: Selective 3D Box Repaint (#2) or Direct White-Model Paint-Only (#3 / #7)
        if args.repaint_box and args.init_schem:
            bg0, sg0 = _load_schem_grid(args.init_schem, vocab, CROP_SIZE)
            x0, y0, z0, x1, y1, z1 = [int(v) for v in args.repaint_box.split(",")]
            rmask = np.zeros_like(bg0, dtype=bool)
            rmask[x0:x1, y0:y1, z0:z1] = True
            if partnet is not None:
                from mcvoxel.arch_parts import compile_parts_to_mc, select_master_palette
                parts_pred = partnet.predict_parts_sliding(bg0 > 0, device=device)
                pal = select_master_palette(prompt=prompt_text, style_key=args.style_palette)
                bg, sg, _ = compile_parts_to_mc(
                    bg0 > 0, parts_pred, prompt=prompt_text, vocab=vocab, palette=pal,
                    init_blocks_np=bg0, init_states_np=sg0, repaint_mask_np=rmask,
                )
            elif mv_painter is not None:
                bg, sg, _ = mv_painter.paint_white_model(
                    bg0 > 0, prompt=prompt_text, ref_images=ref_images, vocab=vocab,
                    steps=args.mv_steps, cfg_scale=args.mv_cfg, controlnet_scale=args.mv_cn_scale,
                    max_palette=args.max_palette, seed=args.seed,
                    init_blocks_np=bg0, repaint_mask_np=rmask,
                )
            elif matdit is not None and matvae is not None and geovae is not None:
                bg, sg = paint_with_matdit_sliding(
                    matdit, matvae, geovae, bg0 > 0, mat_mean, mat_std, geo_mean_m, geo_std_m,
                    steps=max(20, args.paint_steps), cfg_scale=args.paint_cfg,
                    siglip=siglip_vec, dino=dino_toks, seed=args.seed,
                    init_blocks_np=bg0, init_states_np=sg0, repaint_mask_np=rmask, device=device,
                )
            else:
                assert painter is not None, "--repaint-box requires MV painter, --matdit-ckpt, or --painter-ckpt"
                bg, sg = paint_sliding_window(
                    painter, bg0 > 0, steps=args.paint_steps, cfg_scale=args.paint_cfg,
                    temperature=args.paint_temp, top_k=args.paint_topk,
                    siglip=siglip_vec, dino=dino_toks, seed=args.seed,
                    init_blocks_np=bg0, init_states_np=sg0, repaint_mask_np=rmask, device=device,
                )
            if not args.no_polish:
                bg, sg, stats = polish_living_world(bg, sg, vocab=vocab, enable_skirt_blend=args.skirt_blend)
                print("Polish stats:", stats)
            out_s = os.path.join(args.out_dir, f"repaint_seed{args.seed}.schem")
            out_p = os.path.join(args.out_dir, f"repaint_seed{args.seed}.png")
            export_sponge_schem_v3(bg, sg, out_s, vocab=vocab, postprocess=True)
            render_4view_preview(bg, vocab, tile_size=256, out_path=out_p, title=f"Repaint seed {args.seed}")
            print(f"Saved {out_s} & {out_p}")
            return

        if args.paint_only or white_occ is not None:
            if white_occ is None:
                assert args.init_schem, "Provide --init-schem, --mesh, or --osm-place for --paint-only"
                bg0, _ = _load_schem_grid(args.init_schem, vocab, CROP_SIZE)
                white_occ = bg0 > 0
            for i in range(args.count):
                s = args.seed + i * 1000
                bg, sg, stats = generate_ouranos3_world(
                    geodit=None, geovae=geovae, painter=painter, latent_mean=geo_mean_m, latent_std=geo_std_m,
                    matdit=matdit, matvae=matvae, mat_mean=mat_mean, mat_std=mat_std,
                    partnet=partnet, style_palette=args.style_palette,
                    mv_painter=mv_painter, prompt_text=prompt_text, ref_images=ref_images,
                    mv_steps=args.mv_steps, mv_cfg=args.mv_cfg, mv_cn_scale=args.mv_cn_scale, max_palette=args.max_palette,
                    paint_steps=max(24, args.paint_steps) if matdit is not None else args.paint_steps,
                    paint_cfg=args.paint_cfg, paint_temp=args.paint_temp, paint_top_k=args.paint_topk,
                    siglip=siglip_vec, dino=dino_toks, white_model_occ=white_occ,
                    seed=s, vocab=vocab, polish=(not args.no_polish), skirt_blend=args.skirt_blend, device=device,
                )
                out_s = os.path.join(args.out_dir, f"painted_{i:03d}_seed{s}.schem")
                out_p = os.path.join(args.out_dir, f"painted_{i:03d}_seed{s}.png")
                export_sponge_schem_v3(bg, sg, out_s, vocab=vocab, postprocess=True)
                render_4view_preview(bg, vocab, tile_size=256, out_path=out_p, title=f"Paint #{i} seed {s}")
                print(f"Saved {out_s} & {out_p} | solid={int((bg>0).sum())} | uniq={len(np.unique(bg[bg>0]))} | polish={stats}")
            return

        # Mode B: Full End-to-End Ouranos 3.0 (Stage A GeoDiT3D + GeoVAE3D -> Stage B MV-ControlNet/MatDiT -> #6 Polish)
        assert geovae is not None and args.geodit_ckpt, "Full Ouranos 3.0 requires --geovae-ckpt and --geodit-ckpt"
        gdck = torch.load(args.geodit_ckpt, map_location="cpu", weights_only=False)
        geodit = VoxelDiT3D(DiTConfig.from_dict(gdck["cfg"])).to(device).eval()
        geodit.load_state_dict(gdck.get("ema_model", gdck["model"]))
        lmean, lstd = float(gdck["latent_mean"]), float(gdck["latent_std"])
        qwen_max_len = int(gdck.get("qwen_text_max_len", 48))
        del gdck

        # Ouranos 4.0: automatically encode Qwen2.5-3B 2048-dim multi-token spatial text sequence!
        if geodit.cfg.text_seq_dim > 0 and prompt_text:
            from mcvoxel.qwen_text import encode_qwen_text_seq
            text_seq, text_mask = encode_qwen_text_seq([prompt_text], max_len=qwen_max_len, device=str(device))

        z_init = _load_init_latent(args.init_schem, geovae, vocab, lmean, lstd, device) if args.init_schem else None
        tx, tz = [int(x) for x in args.tiles.lower().split("x")]
        for i in range(args.count):
            s = args.seed + i * 1000
            bg, sg, stats = generate_ouranos3_world(
                geodit=geodit, geovae=geovae, painter=painter, latent_mean=lmean, latent_std=lstd,
                matdit=matdit, matvae=matvae, mat_mean=mat_mean, mat_std=mat_std,
                partnet=partnet, style_palette=args.style_palette,
                mv_painter=mv_painter, prompt_text=prompt_text, ref_images=ref_images,
                mv_steps=args.mv_steps, mv_cfg=args.mv_cfg, mv_cn_scale=args.mv_cn_scale, max_palette=args.max_palette,
                tiles_x=tx, tiles_z=tz, geo_steps=args.steps, geo_cfg=args.cfg,
                paint_steps=max(24, args.paint_steps) if matdit is not None else args.paint_steps,
                paint_cfg=args.paint_cfg, paint_temp=args.paint_temp, paint_top_k=args.paint_topk,
                siglip=siglip_vec, dino=dino_toks, text_seq=text_seq, text_mask=text_mask,
                z_init=z_init, strength=args.strength, seed=s, vocab=vocab,
                polish=(not args.no_polish), skirt_blend=args.skirt_blend, device=device,
            )
            out_s = os.path.join(args.out_dir, f"ouranos3_{i:03d}_seed{s}.schem")
            out_p = os.path.join(args.out_dir, f"ouranos3_{i:03d}_seed{s}.png")
            export_sponge_schem_v3(bg, sg, out_s, vocab=vocab, postprocess=True)
            render_4view_preview(bg, vocab, tile_size=256, out_path=out_p, title=f"Ouranos 3.0 #{i} seed {s}")
            print(f"Saved {out_s} & {out_p} | solid={int((bg>0).sum())} | uniq={len(np.unique(bg[bg>0]))} | polish={stats}")
        return

    # Legacy Ouranos 1.0/2.0 Single-Stage Pipeline
    assert args.vae_ckpt and args.dit_ckpt, "Legacy mode requires --vae-ckpt and --dit-ckpt"
    vckpt = torch.load(args.vae_ckpt, map_location=device, weights_only=False)
    vae = VoxelVAE3D(VAEConfig.from_dict(vckpt["cfg"])).to(device).eval()
    vae.load_state_dict(vckpt["ema_model"])

    dckpt = torch.load(args.dit_ckpt, map_location=device, weights_only=False)
    dit_cfg = DiTConfig.from_dict(dckpt["cfg"])
    dit = VoxelDiT3D(dit_cfg).to(device).eval()
    dit.load_state_dict(dckpt.get("ema_model", dckpt["model"]))
    lmean, lstd = float(dckpt["latent_mean"]), float(dckpt["latent_std"])

    z_init = _load_init_latent(args.init_schem, vae, vocab, lmean, lstd, device) if args.init_schem else None
    tx, tz = [int(x) for x in args.tiles.lower().split("x")]
    for i in range(args.count):
        s = args.seed + i * 1000
        bg, sg = generate_tiled_world(
            dit, vae, lmean, lstd, tx, tz, args.steps, args.cfg,
            siglip=siglip_vec, dino=dino_toks, text_seq=text_seq, text_mask=text_mask,
            z_init=z_init, strength=args.strength, seed=s, device=device,
        )
        schem_p = os.path.join(args.out_dir, f"gen_{i:03d}_seed{s}.schem")
        png_p = os.path.join(args.out_dir, f"gen_{i:03d}_seed{s}.png")
        export_sponge_schem_v3(bg, sg, schem_p, vocab=vocab, postprocess=True)
        render_4view_preview(bg, vocab, tile_size=256, out_path=png_p, title=prompt_text[:32] or f"#{i}")
        print(f"Saved {schem_p} & {png_p} (solid blocks: {int((bg > 0).sum())})")


if __name__ == "__main__":
    main()
