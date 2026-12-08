"""
Unified Apache-2.0 Multimodal Conditioning Encoders for MCVoxelAI Stage 2 DiT:
  - Eyes (Image/Sketch-to-MC): `facebook/dinov2-base` -> [B, 37, 768] (1 CLS + 6x6 spatial patch pool)
  - Ears (Chinese/English Text-to-MC & Semantic Alignment): `google/siglip2-base-patch16-224`
    (with graceful fallback to `google/siglip-base-patch16-224`) -> [B, 768] joint image-text vector.

Both encoders share hidden_dim = 768, are completely frozen during DiT pretraining, and require
< 1.5 GB VRAM in BF16!
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_REPO = "facebook/dinov2-base"
SIGLIP_CANDIDATES = [
    "google/siglip2-base-patch16-224",
    "google/siglip-base-patch16-224",
]
DINO_SPATIAL_GRID = 6                         # 6x6 = 36 spatial patches + 1 CLS = 37 tokens
NUM_DINO_TOKENS = 1 + DINO_SPATIAL_GRID ** 2  # 37
CTX_DIM = 768


def augment_render_for_domain_bridge(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    Light domain-bridge augmentation on isometric renders so DINOv2 features generalize
    cleanly from MC renders to real photos, concept art, and hand-drawn sketches.
    """
    r = float(rng.random())
    out = img
    if r < 0.35:
        # Subtle photo/lighting variation
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.85, 1.15)))
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.85, 1.25)))
        out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.75, 1.25)))
    elif r < 0.50:
        # Mild painterly/softened look (bridges voxel edges -> smooth 3D art/photos)
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.6, 1.2))))
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(1.05, 1.25)))
    return out


def extract_clean_caption(meta: Dict[str, object]) -> Optional[str]:
    """
    Extract a clean Chinese/English architectural caption from manifest metadata when meaningful
    (e.g. from taxonomy-organized schematics or descriptively named world archives).
    Returns None if the filename has no descriptive semantic content.
    """
    src = str(meta.get("source", ""))
    if not src:
        return None

    # Strip region/technical suffixes
    clean = src.split("#")[0]
    if "::" in clean:
        top, inner = clean.split("::", 1)
        clean = top if inner.lower().endswith(".mca") else inner
    clean = os.path.splitext(clean)[0]

    # Split path components and strip generic container/version/hash noise
    parts = [p.strip() for p in clean.replace("\\", "/").split("/") if p.strip()]
    kept: List[str] = []
    skip_tokens = {
        "unnamed", "world", "region", "saves", "schematics", "blueprints",
        "minecraftmaps", "maps", "builds", "data", "architecture", "建筑",
    }
    for p in parts:
        pl = p.lower()
        if pl in skip_tokens or pl.startswith("r."):
            continue
        # Clean version tags & bracket prefixes
        s = re.sub(r"\[[^\]]*\]", "", p)
        s = re.sub(r"^[a-z]\s*(?=[\u4e00-\u9fff])", "", s)
        s = re.sub(r"^1\.\d+(?:\.\d+)?\s*", "", s)
        s = re.sub(r"^[0-9a-f]{8,16}[_-]", "", s, flags=re.I)
        s = re.sub(r"（[^）]*mod[^）]*）|\([^)]*mod[^)]*\)", "", s, flags=re.I)
        s = s.replace("%20", " ").replace("_", " ").strip(" -~.,")
        if len(s) >= 2 and not s.isdigit():
            kept.append(s)

    if not kept:
        return None
    # Keep last 3 most specific taxonomy levels
    desc = ", ".join(dict.fromkeys(kept[-3:]))
    if len(desc) < 2:
        return None
    cat = "Minecraft建筑" if meta.get("category") == "architecture" else "Minecraft地貌场景"
    return f"{cat}: {desc}"


class MultimodalConditioner(nn.Module):
    """Frozen DINOv2-base + SigLIP2-base encoder wrapper for offline feature extraction & live inference."""

    def __init__(
        self,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype: torch.dtype = torch.bfloat16,
        siglip_repo: Optional[str] = None,
    ):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32

        # 1. DINOv2-base (Eyes)
        self.dino_proc = AutoImageProcessor.from_pretrained(DINO_REPO)
        self.dino = AutoModel.from_pretrained(DINO_REPO).to(device=device, dtype=self.dtype).eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)

        # 2. SigLIP2-base (Ears + Semantic Bridge)
        chosen = None
        candidates = [siglip_repo] if siglip_repo else SIGLIP_CANDIDATES
        last_err = None
        for repo in candidates:
            try:
                self.siglip_tok = AutoTokenizer.from_pretrained(repo)
                self.siglip_proc = AutoImageProcessor.from_pretrained(repo)
                self.siglip = AutoModel.from_pretrained(repo).to(device=device, dtype=self.dtype).eval()
                chosen = repo
                break
            except Exception as e:
                last_err = e
        if chosen is None:
            raise RuntimeError(f"Failed to load any SigLIP model: {last_err}")
        self.siglip_repo = chosen
        for p in self.siglip.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_dino(self, images: List[Image.Image]) -> torch.Tensor:
        """Return [B, 37, 768] float32 (1 CLS + 6x6 pooled spatial patches, L2-normalized per token)."""
        inp = self.dino_proc(images=images, return_tensors="pt")
        pv = inp["pixel_values"].to(device=self.device, dtype=self.dtype)
        out = self.dino(pixel_values=pv).last_hidden_state  # [B, 1 + 256, 768]
        cls_tok = out[:, :1, :]                              # [B, 1, 768]
        patches = out[:, 1:, :]                              # [B, N_p, 768]
        B, Np, D = patches.shape
        g = int(round(Np ** 0.5))
        spatial = patches[:, :g * g, :].transpose(1, 2).reshape(B, D, g, g)
        pooled = F.adaptive_avg_pool2d(spatial, (DINO_SPATIAL_GRID, DINO_SPATIAL_GRID))
        pooled = pooled.flatten(2).transpose(1, 2)           # [B, 36, 768]
        tokens = torch.cat([cls_tok, pooled], dim=1).float() # [B, 37, 768]
        return F.normalize(tokens, dim=-1)

    @torch.no_grad()
    def encode_siglip_image(self, images: List[Image.Image]) -> torch.Tensor:
        """Return [B, 768] L2-normalized float32 SigLIP joint visual-semantic embedding."""
        inp = self.siglip_proc(images=images, return_tensors="pt")
        pv = inp["pixel_values"].to(device=self.device, dtype=self.dtype)
        feats = self.siglip.get_image_features(pixel_values=pv)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def encode_siglip_text(self, texts: List[str]) -> torch.Tensor:
        """Return [B, 768] L2-normalized float32 SigLIP multilingual text embedding."""
        # SigLIP2 expects lowercase / max_length=64 padding="max_length"
        inp = self.siglip_tok(
            texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
        )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        feats = self.siglip.get_text_features(**inp)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return F.normalize(feats.float(), dim=-1)
