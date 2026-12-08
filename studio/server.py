"""
Artismix — Local Commercial 3D Minecraft Architecture Studio powered by Ouranos (1.0 / 2.0 / 3.0).

Zero external web dependencies (pure Python stdlib ThreadingHTTPServer + Three.js WebGL 3D viewer).
Features:
  - 0 MB GPU VRAM 3D Inspector: browse & rotate any .schem / .litematic / .obj / .glb / .stl
    with surface-culled InstancedMesh rendering, Y-axis interior slicing, 3D repaint box overlay & palette.
  - Lazy-loaded Ouranos 3.0 Two-Stage Engine (GeoDiT3D + GeoVAE3D -> VoxelPainter3D + #6 Living-World Polish):
      1. Chinese/English Text-to-MC (SigLIP2 + optional Qwen2.5-3B spatial)
      2. Photo / Concept Art / Sketch-to-MC (DINOv2)
      3. #8 Video-to-MC (.mp4/.mov/.webm/.gif -> 4-view sharp keyframes -> fused DINOv2)
      4. #7 Online Web-RAG landmark lookup (with polite user CAPTCHA handoff) & OSM real-city 2.5D blueprint
      5. #3 External 3D Mesh (.obj/.glb/.stl) & white-model .schem 1-click Stage B painting
      6. #2 3D Bounding-Box selective region repaint (locks outside voxels!)
      7. #6 Living-World Post-Processing (ground pinhole repair, debris prune, stair align, interior lanterns)
      8. Seamless 1x1 / 2x2 / 3x3 Large-World Outpainting -> 1-click Sponge v3 .schem download
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcvoxel.vocab import BlockVocab, DEFAULT_VOCAB
from mcvoxel.parsers import parse_schem_bytes, parse_litematic_bytes, parse_legacy_schematic_bytes
from mcvoxel.exporter import export_sponge_schem_v3, render_4view_preview
from mcvoxel.postprocess import polish_living_world

STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(ROOT, "runs")
OUT_DIR = os.path.join(ROOT, "studio_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

VOCAB_PATH = os.path.join(ROOT, "data", "curated_stage2_shards", "vocab.json")
VOCAB = BlockVocab.load(VOCAB_PATH) if os.path.exists(VOCAB_PATH) else DEFAULT_VOCAB

# Lazy GPU model cache (stays completely empty = 0 MB VRAM during 3D .schem browsing!)
_GEN_LOCK = threading.Lock()
_LOADED_MODELS: Dict[str, Any] = {
    "dit_path": None,
    "vae": None,
    "geovae": None,
    "geovae_path": None,
    "matvae": None,
    "matvae_path": None,
    "matdit": None,
    "matdit_path": None,
    "mat_mean": 0.0,
    "mat_std": 1.0,
    "mat_geo_mean": 0.0,
    "mat_geo_std": 1.0,
    "painter": None,
    "painter_path": None,
    "partnet": None,
    "partnet_path": None,
    "mv_painter": None,
    "dit": None,
    "lmean": -0.05,
    "lstd": 1.3114,
    "siglip_repo": None,
    "cond_enc": None,
}

MV_PAINTER_ROOT = os.path.join(ROOT, "models", "sdxl_mv_painter")


def _find_partnet_ckpt() -> Optional[str]:
    return _find_latest_file([
        os.path.join(RUNS_DIR, "ouranos35_partnet", "partnet_best.pt"),
        os.path.join(RUNS_DIR, "ouranos35_partnet", "partnet_latest.pt"),
        os.path.join(RUNS_DIR, "**", "partnet_*.pt"),
    ])


def _has_mv_painter() -> bool:
    return (
        os.path.isdir(os.path.join(MV_PAINTER_ROOT, "sdxl-base-1.0"))
        and os.path.isdir(os.path.join(MV_PAINTER_ROOT, "controlnet-depth-sdxl-1.0"))
    )


def _find_latest_file(patterns: List[str]) -> Optional[str]:
    found: List[str] = []
    for pat in patterns:
        found.extend(glob.glob(pat, recursive=True))
    found = [p for p in found if os.path.isfile(p)]
    if not found:
        return None
    found.sort(key=os.path.getmtime, reverse=True)
    return os.path.abspath(found[0])


def _find_geovae_ckpt() -> Optional[str]:
    return _find_latest_file([
        os.path.join(RUNS_DIR, "geovae_v3", "geovae_step_*.pt"),
        os.path.join(RUNS_DIR, "geovae_v3", "geovae_latest.pt"),
        os.path.join(RUNS_DIR, "**", "geovae_*.pt"),
    ])


def _find_matvae_ckpt() -> Optional[str]:
    return _find_latest_file([
        os.path.join(RUNS_DIR, "matvae_v3", "matvae_step_*.pt"),
        os.path.join(RUNS_DIR, "matvae_v3", "matvae_latest.pt"),
        os.path.join(RUNS_DIR, "**", "matvae_*.pt"),
    ])


def _find_matdit_ckpt() -> Optional[str]:
    return _find_latest_file([
        os.path.join(RUNS_DIR, "ouranos3_matdit_B", "matdit_step_*.pt"),
        os.path.join(RUNS_DIR, "ouranos3_matdit_B", "matdit_latest.pt"),
        os.path.join(RUNS_DIR, "**", "matdit_*.pt"),
    ])


def _find_painter_ckpt() -> Optional[str]:
    # Prefer highest permanent step checkpoint or latest
    cands = glob.glob(os.path.join(RUNS_DIR, "ouranos3_painter", "painter_*.pt"))
    if not cands:
        cands = glob.glob(os.path.join(RUNS_DIR, "**", "painter_*.pt"), recursive=True)
    cands = [p for p in cands if os.path.isfile(p)]
    if not cands:
        return None
    cands.sort(key=os.path.getmtime, reverse=True)
    return os.path.abspath(cands[0])


def _surface_voxels_payload(block_grid: np.ndarray, max_voxels: int = 120_000) -> Dict[str, Any]:
    """Extract ONLY surface-exposed voxels (6-neighbor culling) for silky 60 FPS WebGL rendering."""
    bg = block_grid.astype(np.uint16, copy=False)
    occ = bg > 0
    total_solid = int(occ.sum())
    sx, sy, sz = [int(d) for d in bg.shape]
    if total_solid == 0:
        return {"shape": [sx, sy, sz], "total_solid": 0, "surface_count": 0, "top_blocks": [], "voxels": []}

    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    exposed = occ & ~(
        padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    xs, ys, zs = np.nonzero(exposed)
    bids = bg[xs, ys, zs]

    all_vals, all_cnts = np.unique(bg[occ], return_counts=True)
    order = np.argsort(-all_cnts)[:10]
    top_blocks = [
        {
            "name": VOCAB.decode_id(int(v)),
            "count": int(c),
            "pct": round(100.0 * int(c) / total_solid, 1),
            "rgb": [int(x) for x in VOCAB.colors[int(v)]],
        }
        for v, c in zip(all_vals[order], all_cnts[order])
    ]

    n_surf = len(xs)
    if n_surf > max_voxels:
        step = max(1, n_surf // max_voxels)
        xs, ys, zs, bids = xs[::step], ys[::step], zs[::step], bids[::step]
        n_surf = len(xs)

    rgbs = VOCAB.colors[bids]
    packed = np.empty((n_surf, 6), dtype=np.int32)
    packed[:, 0] = xs
    packed[:, 1] = ys
    packed[:, 2] = zs
    packed[:, 3:6] = rgbs
    return {
        "shape": [sx, sy, sz],
        "total_solid": total_solid,
        "surface_count": n_surf,
        "unique_blocks": int(len(all_vals)),
        "top_blocks": top_blocks,
        "voxels": packed.reshape(-1).tolist(),
    }


def _parse_any_schematic_or_mesh(raw: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".obj", ".glb", ".gltf", ".stl", ".ply"):
        from mcvoxel.mesh_voxelize import voxelize_mesh_file
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(raw)
            tmp_p = tf.name
        try:
            occ = voxelize_mesh_file(tmp_p, grid_size=64)
        finally:
            try:
                os.remove(tmp_p)
            except Exception:
                pass
        white_id = VOCAB.name_to_id.get("quartz_block") or VOCAB.name_to_id.get("white_concrete") or 1
        bv = np.where(occ, white_id, 0).astype(np.uint16)
        sv = np.zeros_like(bv, dtype=np.uint8)
        return bv, sv
    if ext == ".litematic":
        regs = parse_litematic_bytes(raw, VOCAB)
        if not regs:
            raise ValueError("无法解析 .litematic 文件")
        return regs[0][1], regs[0][2]
    if ext == ".schematic":
        res = parse_legacy_schematic_bytes(raw, VOCAB)
        if res is None:
            raise ValueError("无法解析旧版 .schematic 文件")
        return res
    res = parse_schem_bytes(raw, VOCAB)
    if res is None:
        raise ValueError("无法解析 Sponge .schem 文件")
    return res


def _format_ouranos_model(rel: str) -> Tuple[str, str, int, bool]:
    """Map raw checkpoint path to clean Ouranos branding: (display_name, tag, sort_priority, is_two_stage)."""
    low = rel.lower()
    fname = os.path.basename(rel)
    step_str = ""
    if "step_" in fname:
        try:
            step_num = int(fname.split("step_")[1].split(".")[0])
            step_str = f" · Step {step_num:,}"
        except Exception:
            pass
    elif "step8000" in fname:
        step_str = " · Step 6,000"
    elif "latest" in fname:
        step_str = " · Latest"

    if "ouranos4_creative" in low or "creative_geodit" in low:
        return f"Ouranos 4.0{step_str}", "64³ · Qwen Creative", -2, True
    if "ouranos35_geodit" in low or "geodit_intact" in low:
        return f"Ouranos 3.5{step_str}", "64³ · Intact Native", -1, True
    if "ouranos3_geodit" in low or "geodit" in low:
        return f"Ouranos 3.0{step_str}", "64³ · 2-Stage Geo+Paint", 0, True
    if "v3_96" in low or "ouranos_3" in low or "multimodal_v3" in low:
        return f"Ouranos 3.0 Pro{step_str}", "96³ · Spatial LLM", 0, False
    if "multimodal_v2" in low or "ouranos_2" in low or "_v2" in low:
        return f"Ouranos 2.0{step_str}", "64³ · Bilingual", 2, False
    if "dit_v1" in low or "multimodal_v1" in low or "ouranos_1" in low:
        return f"Ouranos 1.0{step_str}", "64³ · Base", 3, False
    return f"Dev · {fname}", "Internal", 9, False


def _list_checkpoints() -> List[Dict[str, Any]]:
    cands = sorted(
        glob.glob(os.path.join(RUNS_DIR, "**", "dit_*.pt"), recursive=True)
        + glob.glob(os.path.join(RUNS_DIR, "dit_*.pt")),
        key=os.path.getmtime,
        reverse=True,
    )
    seen = set()
    items = []
    for p in cands:
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        rel = os.path.relpath(ap, ROOT).replace("\\", "/")
        if "smoke_dit" in rel.lower():
            continue
        name, tag, prio, two_stage = _format_ouranos_model(rel)
        items.append({
            "path": ap,
            "name": name,
            "tag": tag,
            "label": f"{name} ({tag})",
            "rel": rel,
            "prio": prio,
            "two_stage": two_stage,
            "size_gb": round(os.path.getsize(ap) / (1024 ** 3), 2),
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(ap))),
        })
    items.sort(key=lambda x: (x["prio"], -os.path.getmtime(x["path"])))
    return items


def _format_gallery_item(rel: str) -> Tuple[str, str]:
    low = rel.lower()
    fn = os.path.basename(rel)
    step_label = fn.replace(".schem", "")
    if "step_" in step_label:
        try:
            n = int(step_label.split("step_")[1].split("_")[0])
            step_label = f"Step {n:,}"
        except Exception:
            pass
    if low.startswith("showcase/archdsl_96/"):
        return "ArchDSL 96³ 成品", fn.replace(".schem", "")
    if low.startswith("showcase/archsynth_64/"):
        return "ArchSynth 64³ 原型", fn.replace(".schem", "")
    if low.startswith("studio_outputs/"):
        return "Artismix 生成", fn.replace(".schem", "")
    if "ouranos4_" in low:
        return "Ouranos 4.0 创意", fn.replace(".schem", "")
    if "ouranos35_" in low:
        return "Ouranos 3.5 原生", fn.replace(".schem", "")
    if "mv_painter_qa" in low:
        return "Ouranos 3.0 精绘", fn.replace(".schem", "")
    if "e2e_showcase" in low:
        return "Ouranos 3.0 展厅", fn.replace(".schem", "")
    if "ouranos3_matdit" in low:
        return "Ouranos 3.0 流匹配上色", step_label
    if "ouranos3_painter" in low:
        return "Ouranos 3.0 上色", step_label
    if "ouranos3_geodit" in low:
        return "Ouranos 3.0 白模", step_label
    if "v3" in low or "ouranos_3" in low:
        return "Ouranos 3.0", step_label
    if "multimodal_v2" in low or "ouranos_2" in low:
        return "Ouranos 2.0", step_label
    if "multimodal_v1" in low or "ouranos_1" in low:
        return "Ouranos 1.0", step_label
    if "vae_v1" in low:
        return "VAE 重建", step_label
    return "本地样本", fn.replace(".schem", "")


def _list_gallery_schems() -> List[Dict[str, Any]]:
    pats = [
        os.path.join(ROOT, "showcase", "**", "*.schem"),
        os.path.join(OUT_DIR, "*.schem"),
        os.path.join(RUNS_DIR, "**", "*.schem"),
    ]
    files = []
    for pat in pats:
        files.extend(glob.glob(pat, recursive=True))
    files = sorted(set(os.path.abspath(p) for p in files), key=os.path.getmtime, reverse=True)
    out = []
    for p in files[:70]:
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        if "smoke_" in rel.lower():
            continue
        group, title = _format_gallery_item(rel)
        out.append({
            "path": p,
            "group": group,
            "title": title,
            "label": f"{group} · {title}",
            "size_kb": round(os.path.getsize(p) / 1024.0, 1),
            "mtime": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
        })
    return out


def _get_gpu_status() -> Dict[str, Any]:
    import subprocess
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return {
                "name": parts[0],
                "used_mb": int(float(parts[1])),
                "free_mb": int(float(parts[2])),
                "total_mb": int(float(parts[3])),
                "util_pct": int(float(parts[4])),
                "temp_c": int(float(parts[5])),
                "training_busy": int(float(parts[1])) > 18000,
            }
    except Exception:
        pass
    return {"name": "CPU Only", "used_mb": 0, "free_mb": 0, "total_mb": 0, "util_pct": 0, "temp_c": 0, "training_busy": False}


def _fit_to_64(bv: np.ndarray, sv: np.ndarray, S: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    bg0 = np.zeros((S, S, S), dtype=np.int64)
    sg0 = np.zeros((S, S, S), dtype=np.int64)
    sx, sy, sz = [min(S, d) for d in bv.shape]
    ox, oz = (S - sx) // 2, (S - sz) // 2
    bg0[ox:ox + sx, 0:sy, oz:oz + sz] = bv[:sx, :sy, :sz]
    sg0[ox:ox + sx, 0:sy, oz:oz + sz] = sv[:sx, :sy, :sz]
    return bg0, sg0


def _run_generation(req: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from mcvoxel.models.vae3d import VoxelVAE3D, VAEConfig
    from mcvoxel.models.geovae3d import GeoVAE3D, GeoVAEConfig
    from mcvoxel.models.matvae3d import MatVAE3D, MatVAEConfig
    from mcvoxel.models.dit3d import VoxelDiT3D, DiTConfig
    from mcvoxel.models.painter3d import VoxelPainter3D, PainterConfig
    from mcvoxel.conditioner import MultimodalConditioner
    from mcvoxel.video_to_arch import extract_sharp_multiview_keyframes, fuse_multiview_dino_embeddings
    from scripts.generate import generate_ouranos3_world, generate_tiled_world, paint_sliding_window, paint_with_matdit_sliding

    gpu = _get_gpu_status()
    if gpu.get("training_busy") and not req.get("force_gpu", False):
        raise RuntimeError(
            f"检测到本地显卡正在高负载训练中（已用显存 {gpu['used_mb']/1024:.1f} GB / {gpu['total_mb']/1024:.1f} GB）。"
            "为保护当前训练不降速/不 OOM，请等训练完成后再点 AI 生成（3D 预览本地 .schem 无需显存，随时可用！）。"
        )

    dit_path = req.get("dit_ckpt")
    if not dit_path or not os.path.exists(dit_path):
        ckpts = _list_checkpoints()
        if not ckpts:
            raise FileNotFoundError("未找到任何模型权重文件（runs/**/dit_*.pt）")
        dit_path = ckpts[0]["path"]

    prompt = (req.get("prompt") or "").strip()
    image_b64 = req.get("image_b64")
    video_b64 = req.get("video_b64")
    video_name = req.get("video_name") or "tour.mp4"
    init_schem_b64 = req.get("init_schem_b64")
    init_schem_name = req.get("init_schem_name") or "mockup.schem"
    current_schem_path = req.get("current_schem_path")
    paint_only = bool(req.get("paint_only", False))
    repaint_box = req.get("repaint_box")  # optional [x0, y0, z0, x1, y1, z1]
    use_web_search = bool(req.get("web_search", False))
    osm_place = (req.get("osm_place") or "").strip()
    use_polish = bool(req.get("polish", True))
    skirt_blend = bool(req.get("skirt_blend", False))
    painter_mode = (req.get("painter_mode") or "auto").strip().lower()
    style_palette = (req.get("style_palette") or "").strip() or None
    max_palette = max(6, min(24, int(req.get("max_palette", 14))))

    strength = float(req.get("strength", 0.6))
    steps = max(10, min(80, int(req.get("steps", 40))))
    cfg_scale = float(req.get("cfg", 3.5))
    paint_steps = max(4, min(24, int(req.get("paint_steps", 12))))
    paint_cfg = float(req.get("paint_cfg", 2.0))
    seed = int(req.get("seed", int(time.time()) % 100000))
    tiles = str(req.get("tiles", "1x1"))
    tx, tz = [max(1, min(3, int(x))) for x in tiles.lower().split("x")]

    # Pre-fetch #7 Web-RAG & #8 Video keyframes (pure CPU before touching GPU lock)
    ref_images: List[Image.Image] = []
    web_meta: Dict[str, Any] = {}
    if image_b64:
        raw_img = base64.b64decode(image_b64.split(",")[-1])
        ref_images.append(Image.open(io.BytesIO(raw_img)).convert("RGB"))

    if video_b64:
        raw_vid = base64.b64decode(video_b64.split(",")[-1])
        ext = os.path.splitext(video_name)[1].lower() or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(raw_vid)
            tmp_vid = tf.name
        try:
            vres = extract_sharp_multiview_keyframes(tmp_vid, num_views=4)
            ref_images.extend(vres.frames)
            web_meta["video_views"] = len(vres.frames)
            web_meta["video_duration_sec"] = round(vres.duration_sec, 1)
        finally:
            try:
                os.remove(tmp_vid)
            except Exception:
                pass

    if use_web_search and prompt:
        from mcvoxel.web_rag import fetch_web_arch_reference, VerificationRequiredError
        try:
            rag = fetch_web_arch_reference(prompt, max_images=3, download_dir=os.path.join(OUT_DIR, "web_rag_cache"))
            for p in rag.image_paths:
                ref_images.append(Image.open(p).convert("RGB"))
            web_meta["web_images"] = len(rag.image_paths)
            web_meta["web_summary"] = (rag.summary or "")[:180]
            if rag.summary:
                prompt = f"{prompt}。{rag.summary[:160]}"
        except VerificationRequiredError as ve:
            return {
                "verification_required": True,
                "verification_url": getattr(ve, "url", ""),
                "error": f"目标网站触发人机验证，请你在浏览器完成验证后再重试：{ve}",
            }

    osm_occ = None
    if osm_place:
        from mcvoxel.web_rag import fetch_osm_city_white_model, VerificationRequiredError
        try:
            osm_occ, osm_meta = fetch_osm_city_white_model(osm_place, grid_size=64)
            web_meta["osm_place"] = osm_meta
        except VerificationRequiredError as ve:
            return {
                "verification_required": True,
                "verification_url": getattr(ve, "url", ""),
                "error": f"地图服务触发人机验证，请完成验证后重试：{ve}",
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with _GEN_LOCK:
        # Load DiT checkpoint & determine whether it is Ouranos 3.0 Two-Stage (z_channels==8) or Legacy
        if _LOADED_MODELS["dit_path"] != dit_path:
            _LOADED_MODELS["dit"] = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            dckpt = torch.load(dit_path, map_location="cpu", weights_only=False)
            dcfg = DiTConfig.from_dict(dckpt["cfg"])
            dit = VoxelDiT3D(dcfg).to(device).eval()
            dit.load_state_dict(dckpt.get("ema_model", dckpt["model"]))
            _LOADED_MODELS["dit"] = dit
            _LOADED_MODELS["dit_path"] = dit_path
            _LOADED_MODELS["lmean"] = float(dckpt["latent_mean"])
            _LOADED_MODELS["lstd"] = float(dckpt["latent_std"])
            _LOADED_MODELS["siglip_repo"] = dckpt.get("siglip_repo")
            del dckpt

        dit = _LOADED_MODELS["dit"]
        is_two_stage = (dit.cfg.z_channels == 8) or ("geodit" in dit_path.lower())

        # Encode multimodal conditioning
        siglip_vec = None
        dino_toks = None
        text_seq = None
        text_mask = None
        if (prompt or ref_images) and dit.cfg.ctx_dim > 0:
            if _LOADED_MODELS["cond_enc"] is None:
                _LOADED_MODELS["cond_enc"] = MultimodalConditioner(
                    device=device, siglip_repo=_LOADED_MODELS["siglip_repo"]
                )
            ce = _LOADED_MODELS["cond_enc"]
            if ref_images:
                if len(ref_images) == 1:
                    dino_toks = ce.encode_dino([ref_images[0]])
                else:
                    d_list = [ce.encode_dino([im])[0].cpu().numpy() for im in ref_images[:4]]
                    fused = fuse_multiview_dino_embeddings(d_list)
                    dino_toks = torch.from_numpy(fused[None]).to(device)
                if not prompt:
                    siglip_vec = ce.encode_siglip_image([ref_images[0]])
            if prompt:
                tv = ce.encode_siglip_text([prompt])
                siglip_vec = torch.nn.functional.normalize(0.6 * tv + 0.4 * siglip_vec, dim=-1) if siglip_vec is not None else tv
        # Ouranos 4.0: encode multi-token Qwen2.5-3B 2048-dim spatial text sequence when supported by model!
        if dit.cfg.text_seq_dim > 0 and prompt:
            from mcvoxel.qwen_text import encode_qwen_text_seq
            text_seq, text_mask = encode_qwen_text_seq([prompt], max_len=48, device=str(device))

        t0 = time.time()
        polish_stats: Dict[str, int] = {}

        if is_two_stage or paint_only or repaint_box or osm_occ is not None:
            # Resolve Stage B painter: Ouranos 3.5 Native PartNet3D (default/recommended!) vs MV-SDXL vs MatDiT3D
            partnet_p = _find_partnet_ckpt()
            use_partnet = (painter_mode == "partnet") or (painter_mode == "auto" and partnet_p is not None)
            use_mv = (not use_partnet) and ((painter_mode == "mv") or (painter_mode == "auto" and _has_mv_painter()))
            geovae_p = _find_geovae_ckpt()
            if geovae_p and _LOADED_MODELS["geovae_path"] != geovae_p:
                gvck = torch.load(geovae_p, map_location="cpu", weights_only=False)
                gv = GeoVAE3D(GeoVAEConfig.from_dict(gvck["cfg"])).to(device).eval()
                gv.load_state_dict(gvck.get("ema_model", gvck["model"]))
                _LOADED_MODELS["geovae"] = gv
                _LOADED_MODELS["geovae_path"] = geovae_p
                del gvck

            partnet = None
            if use_partnet and partnet_p:
                from mcvoxel.models.partnet3d import OuranosPartNet3D, PartNetConfig
                if _LOADED_MODELS["partnet_path"] != partnet_p:
                    pck = torch.load(partnet_p, map_location="cpu", weights_only=False)
                    pn = OuranosPartNet3D(PartNetConfig.from_dict(pck["cfg"])).to(device).eval()
                    pn.load_state_dict(pck.get("ema_model", pck["model"]))
                    _LOADED_MODELS["partnet"] = pn
                    _LOADED_MODELS["partnet_path"] = partnet_p
                    del pck
                partnet = _LOADED_MODELS["partnet"]

            mv_painter = None
            if use_mv:
                from mcvoxel.mv_painter import MultiViewControlNetPainter
                if _LOADED_MODELS["mv_painter"] is None:
                    _LOADED_MODELS["mv_painter"] = MultiViewControlNetPainter(model_root=MV_PAINTER_ROOT, device=str(device))
                mv_painter = _LOADED_MODELS["mv_painter"]
            elif not use_partnet:
                matvae_p = _find_matvae_ckpt()
                matdit_p = _find_matdit_ckpt()
                painter_p = _find_painter_ckpt()
                if matvae_p and matdit_p:
                    if _LOADED_MODELS["matvae_path"] != matvae_p:
                        mvck = torch.load(matvae_p, map_location="cpu", weights_only=False)
                        mv = MatVAE3D(MatVAEConfig.from_dict(mvck["cfg"]), vocab_rgb=VOCAB.colors).to(device).eval()
                        mv.load_state_dict(mvck.get("ema_model", mvck["model"]))
                        _LOADED_MODELS["matvae"] = mv
                        _LOADED_MODELS["matvae_path"] = matvae_p
                        del mvck
                    if _LOADED_MODELS["matdit_path"] != matdit_p:
                        mdck = torch.load(matdit_p, map_location="cpu", weights_only=False)
                        md = VoxelDiT3D(DiTConfig.from_dict(mdck["cfg"])).to(device).eval()
                        md.load_state_dict(mdck.get("ema_model", mdck["model"]))
                        _LOADED_MODELS["matdit"] = md
                        _LOADED_MODELS["matdit_path"] = matdit_p
                        _LOADED_MODELS["mat_mean"] = float(mdck.get("latent_mean", 0.0))
                        _LOADED_MODELS["mat_std"] = float(mdck.get("latent_std", 1.0))
                        _LOADED_MODELS["mat_geo_mean"] = float(mdck.get("geo_mean", 0.0))
                        _LOADED_MODELS["mat_geo_std"] = float(mdck.get("geo_std", 1.0))
                        del mdck
                elif painter_p and _LOADED_MODELS["painter_path"] != painter_p:
                    pck = torch.load(painter_p, map_location="cpu", weights_only=False)
                    pm = VoxelPainter3D(PainterConfig.from_dict(pck["cfg"])).to(device).eval()
                    pm.load_state_dict(pck.get("ema_model", pck["model"]))
                    _LOADED_MODELS["painter"] = pm
                    _LOADED_MODELS["painter_path"] = painter_p
                    del pck

            geovae = _LOADED_MODELS["geovae"]
            matvae = _LOADED_MODELS["matvae"]
            matdit = _LOADED_MODELS["matdit"]
            painter = _LOADED_MODELS["painter"]
            use_matdit = (not use_partnet) and (not use_mv) and (matdit is not None and matvae is not None and geovae is not None)
            web_meta["painter_engine"] = (
                ("Ouranos-4.0-Native-PartNet+Qwen" if dit.cfg.text_seq_dim > 0 else "Ouranos-3.5-Native-PartNet") if use_partnet else
                ("Ouranos-MV-SDXL-ControlNet" if use_mv else ("Ouranos-MatDiT3D" if use_matdit else "Legacy"))
            )

            # #2 Selective 3D Bounding-Box Repaint
            if repaint_box and (use_partnet or use_mv or use_matdit or painter is not None):
                if init_schem_b64:
                    bv, sv = _parse_any_schematic_or_mesh(base64.b64decode(init_schem_b64.split(",")[-1]), init_schem_name)
                elif current_schem_path and os.path.exists(current_schem_path):
                    with open(current_schem_path, "rb") as f:
                        bv, sv = _parse_any_schematic_or_mesh(f.read(), current_schem_path)
                else:
                    raise ValueError("局部 3D 重绘需要先打开或上传一个建筑模型")
                x0, y0, z0, x1, y1, z1 = [int(v) for v in repaint_box]
                rmask = np.zeros_like(bv, dtype=bool)
                rmask[max(0, x0):min(bv.shape[0], x1), max(0, y0):min(bv.shape[1], y1), max(0, z0):min(bv.shape[2], z1)] = True
                if use_partnet and partnet is not None:
                    from mcvoxel.arch_parts import compile_parts_to_mc, select_master_palette, design_palette_with_qwen
                    parts_pred = partnet.predict_parts_sliding(bv > 0, device=device)
                    if style_palette and style_palette != "qwen_auto":
                        pal = select_master_palette(prompt=prompt, style_key=style_palette)
                    elif prompt or ref_images:
                        pal = design_palette_with_qwen(prompt=prompt, ref_images=ref_images, vocab=VOCAB, device=str(device))
                    else:
                        pal = select_master_palette(prompt=prompt)
                    bg, sg, _ = compile_parts_to_mc(
                        bv > 0, parts_pred, prompt=prompt, vocab=VOCAB, palette=pal,
                        init_blocks_np=bv, init_states_np=sv, repaint_mask_np=rmask,
                    )
                elif use_mv:
                    bg, sg, _ = mv_painter.paint_white_model(
                        bv > 0, prompt=prompt, ref_images=ref_images, vocab=VOCAB,
                        steps=28, cfg_scale=7.5, controlnet_scale=0.88, max_palette=max_palette,
                        seed=seed, init_blocks_np=bv, repaint_mask_np=rmask,
                    )
                elif use_matdit:
                    bg, sg = paint_with_matdit_sliding(
                        matdit, matvae, geovae, bv > 0,
                        _LOADED_MODELS["mat_mean"], _LOADED_MODELS["mat_std"],
                        _LOADED_MODELS["mat_geo_mean"], _LOADED_MODELS["mat_geo_std"],
                        steps=max(24, paint_steps), cfg_scale=max(2.5, paint_cfg),
                        siglip=siglip_vec, dino=dino_toks, seed=seed,
                        init_blocks_np=bv, init_states_np=sv, repaint_mask_np=rmask, device=device,
                    )
                else:
                    bg, sg = paint_sliding_window(
                        painter, bv > 0, steps=paint_steps, cfg_scale=paint_cfg, temperature=0.35, top_k=6,
                        siglip=siglip_vec, dino=dino_toks, seed=seed,
                        init_blocks_np=bv, init_states_np=sv, repaint_mask_np=rmask, device=device,
                    )
                if use_polish:
                    bg, sg, polish_stats = polish_living_world(bg, sg, vocab=VOCAB, enable_skirt_blend=skirt_blend)
            # #3 / #7 White-Model / 3D Mesh / OSM 1-Click Paint-Only
            elif paint_only or osm_occ is not None:
                if not use_partnet and not use_mv and not use_matdit and painter is None:
                    raise FileNotFoundError("未找到 Stage B 上色权重（runs/ouranos35_partnet 或 models/sdxl_mv_painter）")
                if osm_occ is not None:
                    white_occ = osm_occ
                elif init_schem_b64:
                    bv, _ = _parse_any_schematic_or_mesh(base64.b64decode(init_schem_b64.split(",")[-1]), init_schem_name)
                    bg0, _ = _fit_to_64(bv, np.zeros_like(bv), 64)
                    white_occ = bg0 > 0
                elif current_schem_path and os.path.exists(current_schem_path):
                    with open(current_schem_path, "rb") as f:
                        bv, _ = _parse_any_schematic_or_mesh(f.read(), current_schem_path)
                    white_occ = bv > 0
                else:
                    raise ValueError("仅上色模式需要上传 .schem / .obj / .glb 或先打开本地模型")
                bg, sg, polish_stats = generate_ouranos3_world(
                    geodit=None, geovae=geovae, painter=None if (use_partnet or use_mv or use_matdit) else painter,
                    latent_mean=_LOADED_MODELS["mat_geo_mean"], latent_std=_LOADED_MODELS["mat_geo_std"],
                    matdit=matdit if use_matdit else None, matvae=matvae if use_matdit else None,
                    mat_mean=_LOADED_MODELS["mat_mean"], mat_std=_LOADED_MODELS["mat_std"],
                    partnet=partnet if use_partnet else None, style_palette=style_palette,
                    mv_painter=mv_painter if use_mv else None, prompt_text=prompt, ref_images=ref_images,
                    max_palette=max_palette,
                    paint_steps=32 if use_matdit else paint_steps, paint_cfg=3.0 if use_matdit else paint_cfg,
                    siglip=siglip_vec, dino=dino_toks, white_model_occ=white_occ,
                    seed=seed, vocab=VOCAB, polish=use_polish, skirt_blend=skirt_blend, device=device,
                )
            else:
                if geovae is None:
                    raise FileNotFoundError("缺少 Stage A1 GeoVAE3D 权重（runs/geovae_v3/geovae_*.pt）")
                z_init = None
                if init_schem_b64:
                    bv, sv = _parse_any_schematic_or_mesh(base64.b64decode(init_schem_b64.split(",")[-1]), init_schem_name)
                    bg0, _ = _fit_to_64(bv, sv, dit.cfg.latent_size * 4)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        mu, _ = geovae.encode(torch.from_numpy((bg0 > 0).astype(np.float32)[None]).to(device))
                    z_init = (mu.float() - _LOADED_MODELS["lmean"]) / _LOADED_MODELS["lstd"]

                bg, sg, polish_stats = generate_ouranos3_world(
                    geodit=dit, geovae=geovae, painter=None if (use_partnet or use_mv or use_matdit) else painter,
                    latent_mean=_LOADED_MODELS["lmean"], latent_std=_LOADED_MODELS["lstd"],
                    matdit=matdit if use_matdit else None, matvae=matvae if use_matdit else None,
                    mat_mean=_LOADED_MODELS["mat_mean"], mat_std=_LOADED_MODELS["mat_std"],
                    partnet=partnet if use_partnet else None, style_palette=style_palette,
                    mv_painter=mv_painter if use_mv else None, prompt_text=prompt, ref_images=ref_images,
                    max_palette=max_palette,
                    tiles_x=tx, tiles_z=tz, geo_steps=steps, geo_cfg=cfg_scale,
                    paint_steps=32 if use_matdit else paint_steps, paint_cfg=3.0 if use_matdit else paint_cfg,
                    siglip=siglip_vec, dino=dino_toks, text_seq=text_seq, text_mask=text_mask,
                    z_init=z_init, strength=strength, seed=seed, vocab=VOCAB,
                    polish=use_polish, skirt_blend=skirt_blend, device=device,
                )
        else:
            # Legacy Ouranos 1.0/2.0 Single-Stage Pipeline
            vae_path = os.path.join(ROOT, "runs", "vae_v1", "vae_latest.pt")
            if not os.path.exists(vae_path):
                raise FileNotFoundError(f"缺少 Stage 1 VAE 权重: {vae_path}")
            if _LOADED_MODELS["vae"] is None:
                vckpt = torch.load(vae_path, map_location="cpu", weights_only=False)
                vae = VoxelVAE3D(VAEConfig.from_dict(vckpt["cfg"])).to(device).eval()
                vae.load_state_dict(vckpt["ema_model"])
                _LOADED_MODELS["vae"] = vae
                del vckpt
            vae = _LOADED_MODELS["vae"]
            z_init = None
            if init_schem_b64:
                bv, sv = _parse_any_schematic_or_mesh(base64.b64decode(init_schem_b64.split(",")[-1]), init_schem_name)
                bg0, sg0 = _fit_to_64(bv, sv, dit.cfg.latent_size * 4)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    mu, _ = vae.encode(torch.from_numpy(bg0[None]).to(device), torch.from_numpy(sg0[None]).to(device))
                z_init = (mu.float() - _LOADED_MODELS["lmean"]) / _LOADED_MODELS["lstd"]

            bg, sg = generate_tiled_world(
                dit, vae, _LOADED_MODELS["lmean"], _LOADED_MODELS["lstd"],
                tiles_x=tx, tiles_z=tz, steps=steps, cfg_scale=cfg_scale,
                siglip=siglip_vec, dino=dino_toks, text_seq=text_seq, text_mask=text_mask,
                z_init=z_init, strength=strength, seed=seed, device=device,
            )
            if use_polish:
                bg, sg, polish_stats = polish_living_world(bg, sg, vocab=VOCAB, enable_skirt_blend=skirt_blend)

        elapsed = time.time() - t0
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ver_slug = "ouranos4" if dit.cfg.text_seq_dim > 0 else ("ouranos35" if "ouranos35" in dit_path.lower() else "ouranos3")
        ver_disp = "Ouranos 4.0" if dit.cfg.text_seq_dim > 0 else ("Ouranos 3.5" if "ouranos35" in dit_path.lower() else "Ouranos 3.0")
        fname = f"artismix_{ver_slug}_{stamp}_s{seed}.schem"
        out_schem = os.path.join(OUT_DIR, fname)
        out_png = os.path.join(OUT_DIR, f"artismix_{ver_slug}_{stamp}_s{seed}.png")
        export_sponge_schem_v3(bg, sg, out_schem, vocab=VOCAB, postprocess=True)
        render_4view_preview(bg, VOCAB, tile_size=256, out_path=out_png, title=f"Artismix {ver_disp} (seed {seed})")

        payload = _surface_voxels_payload(bg)
        payload["download_url"] = f"/api/download?path={urllib.parse.quote(out_schem)}"
        payload["path"] = out_schem
        payload["filename"] = fname
        payload["elapsed_sec"] = round(elapsed, 2)
        payload["seed"] = seed
        payload["polish_stats"] = polish_stats
        payload["meta"] = web_meta
        return payload


_ALLOWED_READ_EXTS = {
    ".schem", ".litematic", ".schematic", ".obj", ".glb", ".gltf", ".stl", ".ply", ".png", ".json",
}


def _resolve_safe_asset_path(raw_path: str) -> Optional[str]:
    """Restrict /api/inspect and /api/download strictly to approved workspace output directories."""
    if not raw_path:
        return None
    cand = os.path.realpath(raw_path)
    if not os.path.isfile(cand):
        return None
    if os.path.splitext(cand)[1].lower() not in _ALLOWED_READ_EXTS:
        return None
    allowed_roots = (
        os.path.realpath(os.path.join(ROOT, "showcase")),
        os.path.realpath(OUT_DIR),
        os.path.realpath(RUNS_DIR),
    )
    for base in allowed_roots:
        try:
            if os.path.commonpath([base, cand]) == base:
                return cand
        except ValueError:
            continue
    return None


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html_path = os.path.join(STUDIO_DIR, "index.html")
            with open(html_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/status":
            self._send_json({
                "gpu": _get_gpu_status(),
                "checkpoints": _list_checkpoints(),
                "gallery": _list_gallery_schems(),
                "partnet_ready": _find_partnet_ckpt() is not None,
                "mv_painter_ready": _has_mv_painter(),
                "painter_ready": (_find_partnet_ckpt() is not None) or _has_mv_painter() or (_find_matdit_ckpt() is not None),
                "geovae_ready": _find_geovae_ckpt() is not None,
            })
            return

        if parsed.path == "/api/inspect":
            qs = urllib.parse.parse_qs(parsed.query)
            p = _resolve_safe_asset_path(qs.get("path", [""])[0])
            if not p:
                self._send_json({"error": "File not found or access denied"}, 404)
                return
            try:
                with open(p, "rb") as f:
                    bv, _ = _parse_any_schematic_or_mesh(f.read(), p)
                payload = _surface_voxels_payload(bv)
                payload["filename"] = os.path.basename(p)
                payload["path"] = p
                payload["download_url"] = f"/api/download?path={urllib.parse.quote(p)}"
                self._send_json(payload)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        if parsed.path == "/api/download":
            qs = urllib.parse.parse_qs(parsed.query)
            p = _resolve_safe_asset_path(qs.get("path", [""])[0])
            if not p:
                self.send_error(404)
                return
            safe_name = os.path.basename(p).replace('"', "_")
            with open(p, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        clen = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, 400)
            return

        if parsed.path == "/api/upload_inspect":
            try:
                b64 = body.get("file_b64", "")
                fname = body.get("filename", "upload.schem")
                raw_s = base64.b64decode(b64.split(",")[-1])
                bv, _ = _parse_any_schematic_or_mesh(raw_s, fname)
                payload = _surface_voxels_payload(bv)
                payload["filename"] = fname
                self._send_json(payload)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        if parsed.path == "/api/generate":
            try:
                res = _run_generation(body)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Artismix 3D Studio Server (Ouranos 3.0 Engine)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Artismix (Ouranos 3.0 Engine) running at http://{args.host}:{args.port} (0 MB GPU until Generate clicked!)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
