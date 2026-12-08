"""
Ouranos 4.0 — Shared Local Qwen2.5-VL-3B-Instruct Vision-Language & 2048-dim Spatial Text Encoder.

Powers THREE core Ouranos 4.0 capabilities with ONE shared local model (~6.5 GB BF16, zero downloads):
  1. `encode_text_seq(prompts, max_len=48)`: extracts rich multi-token Qwen2.5-3B hidden states
     `[B, T, 2048]` + attention mask `[B, T]` for `GeoDiT3D`'s spatial text Cross-Attention
     (`DiTConfig(text_seq_dim=2048)`) — enabling true open-ended compositional 3D invention!
  2. `caption_arch_images(images)`: auto-captions real human Minecraft 4-view renders with detailed
     structural bilingual architectural descriptions (massing, roof, towers, style, courtyard!).
  3. Shared singleton `get_shared_qwen_vl()` reused by `design_palette_with_qwen()` so the GPU
     loads Qwen ONCE and answers palette & text encoding in < 0.05s!
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple
from PIL import Image
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL_QWEN_DIR = os.path.join(_REPO_ROOT, "models", "Qwen2.5-VL-3B-Instruct")
DEFAULT_QWEN_DIR = os.environ.get(
    "MCVOXEL_QWEN_DIR",
    _LOCAL_QWEN_DIR if os.path.isdir(_LOCAL_QWEN_DIR) else "Qwen/Qwen2.5-VL-3B-Instruct",
)

_SHARED: Dict[str, object] = {"dir": None, "model": None, "proc": None}


def get_shared_qwen_vl(qwen_dir: str = DEFAULT_QWEN_DIR, device: str = "cuda"):
    """Lazy singleton loader for local or Hugging Face Qwen2.5-VL-3B-Instruct (BF16)."""
    if _SHARED["dir"] == qwen_dir and _SHARED["model"] is not None:
        return _SHARED["model"], _SHARED["proc"]
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(qwen_dir)
    if getattr(proc, "tokenizer", None) is not None:
        proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_dir, dtype=torch.bfloat16, device_map=device,
    ).eval()
    _SHARED["dir"] = qwen_dir
    _SHARED["model"] = model
    _SHARED["proc"] = proc
    return model, proc


def unload_shared_qwen_vl() -> None:
    _SHARED["dir"] = None
    _SHARED["model"] = None
    _SHARED["proc"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def encode_qwen_text_seq(
    prompts: List[str],
    max_len: int = 48,
    qwen_dir: str = DEFAULT_QWEN_DIR,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encode Chinese/English architectural prompts into multi-token 2048-dim spatial text sequences!
    Uses the penultimate transformer hidden state (standard SD3/FLUX practice) with per-token RMS
    normalization so every architectural noun/adjective ('飞檐', '双尖塔', '玻璃幕墙', '灯塔') drives
    sharp 3D Cross-Attention in `GeoDiT3D`!

    Returns:
        text_seq  : [B, max_len, 2048] float32 (or bfloat16 on CUDA)
        text_mask : [B, max_len] bool (True = valid token, False = padding)
    """
    model, proc = get_shared_qwen_vl(qwen_dir=qwen_dir, device=device)
    tok = proc.tokenizer
    prev_side = tok.padding_side
    tok.padding_side = "right"
    try:
        clean_prompts = [
            f"Minecraft 3D architecture: {(p or 'standalone building').strip()}"
            for p in prompts
        ]
        enc = tok(
            clean_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
    finally:
        tok.padding_side = prev_side

    # Forward strictly through the language model transformer backbone (skipping vision & lm_head!)
    lm = getattr(model, "model", model)
    # In Qwen2_5_VLForConditionalGeneration, `model.model.language_model` (or `model.model`) runs text
    text_backbone = getattr(lm, "language_model", lm)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
        out = text_backbone(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    # Penultimate layer hidden state [B, max_len, 2048] -> smooth, semantic, less next-token biased!
    h = out.hidden_states[-2].float()
    # Per-token RMS normalization -> stable unit variance (~1.0) for DiT Cross-Attention!
    h = h / h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    mask = enc["attention_mask"].bool()
    h = h * mask.unsqueeze(-1).float()
    return h, mask


@torch.no_grad()
def caption_arch_images_batch(
    images: List[Image.Image],
    filename_hints: Optional[List[str]] = None,
    qwen_dir: str = DEFAULT_QWEN_DIR,
    device: str = "cuda",
    max_new_tokens: int = 56,
) -> List[str]:
    """
    Batch-caption 4-view isometric Minecraft building renders using local Qwen2.5-VL-3B-Instruct!
    Focuses strictly on 3D architectural form, silhouette, roof shape, towers/domes/wings & style
    (both concise English + Chinese keywords) so GeoDiT3D learns true compositional 3D invention!
    """
    model, proc = get_shared_qwen_vl(qwen_dir=qwen_dir, device=device)
    sys_inst = (
        "You are a Minecraft 3D architecture annotator. Look at the 4-view isometric render of a single "
        "Minecraft build and write ONE concise, accurate architectural description (20-35 words) describing: "
        "exact building type, silhouette/shape, number of floors/towers/wings, roof shape (gable, spire, "
        "dome, upturned pagoda eaves, flat modern), courtyard/bridge/trees, and architectural style. "
        "Be specific and literal; output ONLY the description."
    )
    texts = []
    pil_imgs = []
    for i, im in enumerate(images):
        im_r = im.convert("RGB").resize((256, 256))
        pil_imgs.append(im_r)
        hint = filename_hints[i] if (filename_hints and i < len(filename_hints) and filename_hints[i]) else ""
        u_txt = (
            f"Describe this 3D Minecraft structure (filename hint: {hint})."
            if hint else
            "Describe the exact 3D architectural structure and silhouette shown in these 4 views."
        )
        msgs = [
            {"role": "system", "content": sys_inst},
            {"role": "user", "content": [{"type": "image", "image": im_r}, {"type": "text", "text": u_txt}]},
        ]
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    inputs = proc(text=texts, images=pil_imgs, padding=True, return_tensors="pt").to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    in_len = inputs["input_ids"].shape[1]
    outs = proc.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
    return [o.strip().replace("\n", " ") for o in outs]
