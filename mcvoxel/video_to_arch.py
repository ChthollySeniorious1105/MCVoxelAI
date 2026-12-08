"""
Ouranos 3.0 (#8): Video-to-Minecraft Architecture Engine.

Extracts sharp, multi-angle architectural keyframes from user videos (.mp4/.mov/.webm/.mkv/.gif)
using native ffmpeg (or OpenCV / PIL fallback) + Laplacian sharpness scoring + greedy visual-angle
diversity selection, then fuses multi-view DINOv2 representations and builds a 2x2 contact sheet
for local Qwen2.5-VL structural prompt enrichment -> Ouranos 3.0 Stage A + Stage B generation!
"""

from __future__ import annotations

import glob
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import laplace


@dataclass
class VideoKeyframesResult:
    frames: List[Image.Image]
    frame_paths: List[str]
    sharpness_scores: List[float]
    contact_sheet_path: Optional[str] = None
    duration_sec: float = 0.0
    total_candidates: int = 0
    backend: str = "ffmpeg"


def _compute_sharpness(img: Image.Image) -> float:
    """Variance of 2D discrete Laplacian on grayscale luminance (higher = sharper, less motion blur)."""
    gray = np.asarray(img.convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    lap = laplace(gray)
    return float(np.var(lap) * 1e4)


def _compute_view_signature(img: Image.Image) -> np.ndarray:
    """Compact L2-normalized 16x16 RGB + spatial-gradient signature for multi-angle diversity."""
    arr = np.asarray(img.convert("RGB").resize((16, 16), Image.BILINEAR), dtype=np.float32) / 255.0
    flat = arr.reshape(-1)
    flat = flat - flat.mean()
    n = float(np.linalg.norm(flat))
    return flat / max(n, 1e-6)


def _probe_duration_ffprobe(video_path: str) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        out = subprocess.check_output(
            [
                ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", video_path,
            ],
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).decode("utf-8", errors="ignore").strip()
        return max(0.0, float(out))
    except Exception:
        return 0.0


def _extract_candidates_ffmpeg(
    video_path: str,
    tmp_dir: str,
    max_candidates: int = 24,
    max_edge: int = 512,
) -> Tuple[List[Image.Image], float]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")
    duration = _probe_duration_ffprobe(video_path)
    fps = max(0.25, min(4.0, float(max_candidates) / max(duration, 2.0))) if duration > 0 else 1.5
    pattern = os.path.join(tmp_dir, "cand_%04d.jpg")
    vf = f"fps={fps:.4f},scale='min({max_edge},iw)':'min({max_edge},ih)':force_original_aspect_ratio=decrease"
    cmd = [
        ffmpeg, "-y", "-v", "error", "-i", video_path,
        "-vf", vf, "-frames:v", str(max_candidates), "-q:v", "3", pattern,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60)
    files = sorted(glob.glob(os.path.join(tmp_dir, "cand_*.jpg")))
    frames = []
    for fp in files:
        with Image.open(fp) as im:
            frames.append(ImageOps.exif_transpose(im).convert("RGB"))
    return frames, duration


def _extract_candidates_gif_pil(video_path: str, max_candidates: int = 24) -> Tuple[List[Image.Image], float]:
    frames: List[Image.Image] = []
    with Image.open(video_path) as im:
        n_frames = getattr(im, "n_frames", 1)
        idxs = np.linspace(0, max(0, n_frames - 1), min(max_candidates, max(1, n_frames))).astype(int)
        for idx in sorted(set(int(i) for i in idxs)):
            im.seek(idx)
            frames.append(im.convert("RGB").copy())
    return frames, 0.0


def _select_diverse_sharp_frames(
    candidates: List[Image.Image],
    num_views: int = 4,
) -> Tuple[List[int], List[float]]:
    """
    Pick `num_views` keyframes balancing:
      1. Top sharpness (avoids motion-blurred pans)
      2. High visual angle diversity (prefers distinct Front/Side/Back views over near-duplicate frames)
    """
    n = len(candidates)
    if n == 0:
        return [], []
    scores = [_compute_sharpness(im) for im in candidates]
    if n <= num_views:
        return list(range(n)), scores

    sigs = [_compute_view_signature(im) for im in candidates]
    # Normalize sharpness to [0.25, 1.0] so sharp frames strongly dominate blurry ones
    s_arr = np.array(scores, dtype=np.float32)
    s_norm = (s_arr - s_arr.min()) / max(float(s_arr.max() - s_arr.min()), 1e-6)
    s_weight = 0.35 + 0.65 * s_norm

    # Drop bottom 25% blurriest frames if we have plenty of candidates
    pool = list(range(n))
    if n >= num_views * 2:
        thresh = float(np.percentile(s_arr, 25))
        sharp_pool = [i for i in pool if scores[i] >= thresh]
        if len(sharp_pool) >= num_views:
            pool = sharp_pool

    # Anchor #0 = sharpest overall hero view
    best0 = max(pool, key=lambda i: scores[i])
    selected = [best0]

    # Greedily add frames maximizing (min_cosine_distance_to_selected * sharpness_weight * temporal_spread)
    while len(selected) < num_views:
        best_idx = None
        best_val = -1.0
        for i in pool:
            if i in selected:
                continue
            min_cos_dist = min(1.0 - float(np.dot(sigs[i], sigs[j])) for j in selected)
            min_time_dist = min(abs(i - j) / max(n - 1, 1) for j in selected)
            val = (0.72 * min_cos_dist + 0.28 * min_time_dist) * float(s_weight[i])
            if val > best_val:
                best_val = val
                best_idx = i
        if best_idx is None:
            break
        selected.append(best_idx)

    # Sort selected indices by sharpness descending so index 0 is always the clearest hero view
    selected.sort(key=lambda i: -scores[i])
    return selected, [scores[i] for i in selected]


def make_contact_sheet(frames: List[Image.Image], tile_size: int = 384) -> Image.Image:
    """Compose up to 4 multi-view keyframes into a crisp 2x2 architectural reference sheet."""
    if not frames:
        return Image.new("RGB", (tile_size, tile_size), (18, 18, 22))
    n = len(frames)
    cols = 1 if n == 1 else 2
    rows = int(math.ceil(n / cols))
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), (14, 14, 18))
    for i, im in enumerate(frames[:4]):
        r, c = divmod(i, cols)
        tile = ImageOps.fit(im.convert("RGB"), (tile_size, tile_size), method=Image.LANCZOS)
        canvas.paste(tile, (c * tile_size, r * tile_size))
    return canvas


def extract_sharp_multiview_keyframes(
    video_path: str,
    num_views: int = 4,
    max_candidates: int = 24,
    out_dir: Optional[str] = None,
) -> VideoKeyframesResult:
    """
    Extract `num_views` sharp, multi-angle keyframes from a video file (.mp4/.mov/.webm/.mkv/.gif).
    Saves JPEG keyframes + 2x2 contact sheet into `out_dir` (or temp dir if omitted).
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ext = os.path.splitext(video_path)[1].lower()
    save_dir = out_dir or tempfile.mkdtemp(prefix="ouranos_video_")
    os.makedirs(save_dir, exist_ok=True)
    backend = "ffmpeg"

    with tempfile.TemporaryDirectory(prefix="ouranos_vid_cand_") as tmp_dir:
        if ext in (".gif", ".webp"):
            candidates, duration = _extract_candidates_gif_pil(video_path, max_candidates=max_candidates)
            backend = "pil"
        else:
            try:
                candidates, duration = _extract_candidates_ffmpeg(video_path, tmp_dir, max_candidates=max_candidates)
            except Exception as e_ff:
                # Fallback to cv2 if installed
                try:
                    import cv2  # type: ignore
                    cap = cv2.VideoCapture(video_path)
                    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                    fps_v = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
                    duration = total_f / max(fps_v, 1e-3)
                    idxs = np.linspace(0, max(0, total_f - 1), min(max_candidates, total_f)).astype(int)
                    candidates = []
                    for idx in idxs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            candidates.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    cap.release()
                    backend = "cv2"
                except Exception:
                    raise RuntimeError(f"Failed to decode video via ffmpeg ({e_ff}) and cv2 is not installed.")

    if not candidates:
        raise RuntimeError(f"No readable frames extracted from video: {video_path}")

    sel_idx, sel_scores = _select_diverse_sharp_frames(candidates, num_views=num_views)
    sel_frames = [candidates[i] for i in sel_idx]
    frame_paths: List[str] = []
    for k, im in enumerate(sel_frames):
        fp = os.path.join(save_dir, f"view_{k:02d}.jpg")
        im.save(fp, quality=92)
        frame_paths.append(fp)

    sheet = make_contact_sheet(sel_frames, tile_size=384)
    sheet_path = os.path.join(save_dir, "multiview_contact_sheet.jpg")
    sheet.save(sheet_path, quality=92)

    return VideoKeyframesResult(
        frames=sel_frames,
        frame_paths=frame_paths,
        sharpness_scores=sel_scores,
        contact_sheet_path=sheet_path,
        duration_sec=duration,
        total_candidates=len(candidates),
        backend=backend,
    )


def fuse_multiview_dino_embeddings(
    view_embeddings: List[np.ndarray],
    hero_weight: float = 0.55,
) -> np.ndarray:
    """
    Fuse `V` view-level DINOv2 embeddings `[257, 768]` into a single clean `[257, 768]` conditioning tensor:
      - Global CLS token `[0]`: L2-normalized mean across ALL angles (captures 360° silhouette & colors).
      - Spatial patch grid `[1:257]`: hero-anchored blend (`hero_weight` on sharpest hero view +
        `1 - hero_weight` across auxiliary angles) so spatial alignment stays sharp without ghosting!
    """
    if not view_embeddings:
        raise ValueError("view_embeddings cannot be empty")
    arrs = [np.asarray(v, dtype=np.float32) for v in view_embeddings]
    if len(arrs) == 1:
        return arrs[0]

    v_stack = np.stack(arrs, axis=0)  # [V, 257, 768]
    V = v_stack.shape[0]
    weights = np.full((V,), (1.0 - hero_weight) / max(V - 1, 1), dtype=np.float32)
    weights[0] = hero_weight

    # CLS token: uniform 360-deg average across all views -> L2-normalized
    cls_mean = v_stack[:, 0, :].mean(axis=0, keepdims=True)
    cls_norm = cls_mean / np.clip(np.linalg.norm(cls_mean, axis=-1, keepdims=True), 1e-6, None)

    # Spatial patches: hero-weighted blend -> per-token L2-normalized (matches training DINOv2 unit norm!)
    patches = np.tensordot(weights, v_stack[:, 1:, :], axes=(0, 0))  # [256, 768]
    p_norm = patches / np.clip(np.linalg.norm(patches, axis=-1, keepdims=True), 1e-6, None)

    return np.concatenate([cls_norm, p_norm], axis=0).astype(np.float32)
