"""
Ouranos-ArchDSL BYOK Dual-Role Decoupled Planner + Critic Engine (`mcvoxel/arch_llm.py`).

Distributable, 100% pure-CPU (ZERO PyTorch hard dependency!), strictly official direct API (NO reverse proxy):
  1. Dual-Role Decoupled BYOK Config (`OnlineLLMConfig`):
       - Planner (Architecture Blueprint Author): supports DeepSeek (with JSON Mode + <think> stripping),
         DashScope Qwen, SiliconFlow, Google Gemini, OpenAI, OpenRouter, local Ollama, or custom OpenAI-compat.
       - Critic (Visual / Structural Self-Repair Inspector): cleanly decoupled from Planner!
           * "same_llm"      : Same multimodal Planner endpoint inspects the 4-view render directly
           * "separate_vlm"  : Dual-Key mix (e.g. DeepSeek-V3/R1 writes blueprint + cheap Gemini Flash / Qwen-VL inspects!)
           * "local_qwen_vl" : Optional local Qwen2.5-VL-3B on GPU (lazy-loaded only if chosen!)
           * "audit_only"    : Pure-CPU zero-VLM structural code-audit self-repair (works on any thin laptop!)
           * "off"           : Single-pass instant generation
  2. Automatic 1x Silent Retry on malformed JSON or empty/invalid blueprint.
  3. Supports BOTH `96³` single-building `Ouranos-ArchDSL` AND `1024³` Height-1088/2048 Mega-Worlds,
     plus conversational editing, 1-click connectivity testing, and direct AI Agent blueprint control!
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from .vocab import BlockVocab, DEFAULT_VOCAB
from .arch_dsl import ARCH_DSL_SPEC_PROMPT, compile_arch_dsl
from .exporter import render_4view_preview


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "studio_llm_config.json")

# Official 1-click presets for Planner & Critic (strictly official endpoints, zero reverse proxy!)
LLM_PRESETS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "label": "DeepSeek-V3 官方 (性价比极高)",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "vision_capable": False,
        "json_mode": True,
    },
    "deepseek_r1": {
        "label": "DeepSeek-R1 深度推理 (自动剥离思考)",
        "provider": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-reasoner",
        "vision_capable": False,
        "json_mode": False,
    },
    "qwen_cloud": {
        "label": "通义千问 DashScope (qwen-max)",
        "provider": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-max",
        "vision_capable": False,
        "json_mode": True,
    },
    "qwen_vl_cloud": {
        "label": "通义千问 Qwen-VL-Max (多模态视觉)",
        "provider": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-vl-max",
        "vision_capable": True,
        "json_mode": False,
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow (DeepSeek-V3)",
        "provider": "openai",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "deepseek-ai/DeepSeek-V3",
        "vision_capable": False,
        "json_mode": True,
    },
    "gemini": {
        "label": "Google Gemini 2.5 Pro (原生多模态)",
        "provider": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-pro",
        "vision_capable": True,
        "json_mode": True,
    },
    "gemini_flash": {
        "label": "Google Gemini 2.5 Flash (高速多模态 Critic)",
        "provider": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-flash",
        "vision_capable": True,
        "json_mode": True,
    },
    "openai": {
        "label": "OpenAI (GPT-4o 多模态)",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "vision_capable": True,
        "json_mode": True,
    },
    "openrouter": {
        "label": "OpenRouter (官方多模型聚合)",
        "provider": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
        "vision_capable": True,
        "json_mode": False,
    },
    "ollama": {
        "label": "本地 Ollama (免 Key · 127.0.0.1:11434)",
        "provider": "openai",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5-coder:14b",
        "vision_capable": False,
        "json_mode": True,
    },
    "custom": {
        "label": "自定义官方 OpenAI 兼容端点",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "vision_capable": True,
        "json_mode": False,
    },
}


@dataclass
class OnlineLLMConfig:
    # ── Role 1: Planner (Blueprint Author) ──
    provider: str = "openai"          # "openai" (OpenAI-compat) | "gemini" (native Gemini REST)
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    vision_capable: bool = False
    json_mode: bool = True

    # ── Role 2: Critic (4-View Visual / Structural Self-Repair Inspector) ──
    # "auto" | "same_llm" | "separate_vlm" | "local_qwen_vl" | "audit_only" | "off"
    critic_mode: str = "auto"
    critic_provider: str = "gemini"
    critic_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    critic_api_key: str = ""
    critic_model: str = "gemini-2.5-flash"

    max_critique_rounds: int = 1      # 0..3 automatic visual/audit self-repair rounds
    temperature: float = 0.45
    timeout_sec: int = 120

    def _mask(self, k: str) -> str:
        if not k:
            return ""
        return (k[:4] + "****" + k[-4:]) if len(k) >= 10 else "****"

    def to_dict(self, mask_key: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        if mask_key:
            d["api_key_masked"] = self._mask(d.get("api_key", ""))
            d["has_api_key"] = bool(d.get("api_key"))
            d["api_key"] = ""
            d["critic_api_key_masked"] = self._mask(d.get("critic_api_key", ""))
            d["has_critic_api_key"] = bool(d.get("critic_api_key"))
            d["critic_api_key"] = ""
        return d

    def as_critic_endpoint(self) -> "OnlineLLMConfig":
        """Build an OnlineLLMConfig targeting the separate VLM Critic endpoint."""
        return OnlineLLMConfig(
            provider=self.critic_provider,
            base_url=self.critic_base_url,
            api_key=self.critic_api_key or self.api_key,
            model=self.critic_model,
            vision_capable=True,
            json_mode=True,
            temperature=0.2,
            timeout_sec=self.timeout_sec,
        )

    @classmethod
    def load(cls, path: str = CONFIG_PATH) -> "OnlineLLMConfig":
        cfg = cls()
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for k in cfg.__dataclass_fields__:
                    if k in raw and raw[k] is not None:
                        setattr(cfg, k, raw[k])
            except Exception:
                pass
        if not cfg.api_key:
            for env_k, prov, burl, mod, vis, jm in [
                ("OURANOS_LLM_API_KEY", cfg.provider, cfg.base_url, cfg.model, cfg.vision_capable, cfg.json_mode),
                ("DEEPSEEK_API_KEY", "openai", "https://api.deepseek.com/v1", "deepseek-chat", False, True),
                ("GEMINI_API_KEY", "gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-pro", True, True),
                ("OPENAI_API_KEY", "openai", "https://api.openai.com/v1", "gpt-4o", True, True),
                ("DASHSCOPE_API_KEY", "openai", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-max", False, True),
            ]:
                val = os.environ.get(env_k, "").strip()
                if val:
                    cfg.api_key = val
                    if env_k != "OURANOS_LLM_API_KEY":
                        cfg.provider, cfg.base_url, cfg.model, cfg.vision_capable, cfg.json_mode = prov, burl, mod, vis, jm
                    else:
                        if os.environ.get("OURANOS_LLM_BASE_URL"):
                            cfg.base_url = os.environ["OURANOS_LLM_BASE_URL"].strip()
                        if os.environ.get("OURANOS_LLM_MODEL"):
                            cfg.model = os.environ["OURANOS_LLM_MODEL"].strip()
                    break
        return cfg

    def save(self, path: str = CONFIG_PATH) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


def _pil_to_b64_png(im: Image.Image, max_side: int = 768) -> str:
    img = im.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extract a JSON object from LLM output (strips <think>...</think> & markdown fences)."""
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        txt = m_fence.group(1).strip()
    else:
        i0 = txt.find("{")
        i1 = txt.rfind("}")
        if i0 != -1 and i1 != -1 and i1 > i0:
            txt = txt[i0 : i1 + 1]
    txt = re.sub(r",\s*([}\]])", r"\1", txt)
    return json.loads(txt)


def call_online_llm(
    cfg: OnlineLLMConfig,
    system_prompt: str,
    user_text: str,
    images: Optional[List[Image.Image]] = None,
    max_tokens: int = 4096,
    force_json: Optional[bool] = None,
) -> str:
    """Universal HTTP call to official OpenAI-compatible OR native Google Gemini API (pure stdlib urllib)."""
    is_local = ("127.0.0.1" in cfg.base_url) or ("localhost" in cfg.base_url)
    if not cfg.api_key and not is_local:
        raise RuntimeError(
            "尚未配置官方 LLM API Key！请在 Artismix「BYOK 大脑设置」填入您自己的官方 API Key（如 DeepSeek / 通义千问 / Gemini / OpenAI），"
            "或在反重力对话框直接让主代理操控 Ouranos。"
        )

    is_gemini = (cfg.provider.lower() == "gemini") or ("generativelanguage.googleapis.com" in cfg.base_url.lower())
    send_imgs = images if (images and (cfg.vision_capable or is_gemini)) else None
    use_json = cfg.json_mode if force_json is None else force_json
    is_reasoner = ("reasoner" in cfg.model.lower()) or ("o1" in cfg.model.lower()) or ("r1" in cfg.model.lower())

    if is_gemini:
        base = cfg.base_url.rstrip("/")
        model_id = cfg.model.replace("models/", "")
        url = f"{base}/models/{model_id}:generateContent?key={cfg.api_key}"
        parts: List[Dict[str, Any]] = []
        if send_imgs:
            for im in send_imgs:
                parts.append({"inline_data": {"mime_type": "image/png", "data": _pil_to_b64_png(im)}})
        parts.append({"text": user_text})
        gen_cfg: Dict[str, Any] = {"temperature": float(cfg.temperature), "maxOutputTokens": int(max_tokens)}
        if use_json:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        headers = {"Content-Type": "application/json"}
    else:
        base = cfg.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        if send_imgs:
            content: Any = [{"type": "text", "text": user_text}]
            for im in send_imgs:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_pil_to_b64_png(im)}"},
                })
        else:
            content = user_text
        payload = {
            "model": cfg.model,
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        if not is_reasoner:
            payload["temperature"] = float(cfg.temperature)
            if use_json and not send_imgs:
                payload["response_format"] = {"type": "json_object"}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key or 'ollama'}",
            "User-Agent": "Artismix-Ouranos-ArchDSL/1.0",
        }

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=int(cfg.timeout_sec)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_txt = ""
        try:
            err_txt = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        # If response_format json_object rejected by a provider, transparently retry once without it!
        if e.code == 400 and (not is_gemini) and "response_format" in payload:
            payload.pop("response_format", None)
            req2 = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req2, timeout=int(cfg.timeout_sec)) as resp2:
                body = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"官方 LLM 接口 HTTP {e.code} 错误: {err_txt}") from e
    except Exception as e:
        raise RuntimeError(f"官方 LLM 连接失败 ({url}): {e}") from e

    if is_gemini:
        cands = body.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Gemini 返回空结果: {str(body)[:300]}")
        parts_out = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts_out if isinstance(p, dict))
    choices = body.get("choices", [])
    if not choices:
        raise RuntimeError(f"LLM 返回空结果: {str(body)[:300]}")
    return str(choices[0].get("message", {}).get("content", ""))


def test_llm_connection(cfg: OnlineLLMConfig, role: str = "planner") -> Dict[str, Any]:
    """1-click connectivity & JSON compliance ping for Planner or separate VLM Critic."""
    target = cfg.as_critic_endpoint() if role == "critic" else cfg
    t0 = time.time()
    raw = call_online_llm(
        target,
        'Output ONLY valid JSON: {"status":"ok","role":"' + role + '"}',
        "Ping connectivity check. Respond with JSON.",
        max_tokens=64,
        force_json=False,
    )
    dt = round(time.time() - t0, 2)
    return {"ok": True, "role": role, "model": target.model, "latency_s": dt, "sample": raw[:120]}


def _run_local_vlm_critic(preview_img: Image.Image, prompt: str, audit: Dict[str, Any], device: str = "cuda") -> Dict[str, Any]:
    """Optional GPU-only local Qwen2.5-VL-3B Critic (lazy-imported so pure-CPU builds never need PyTorch!)."""
    import torch
    from .qwen_text import get_shared_qwen_vl

    model, proc = get_shared_qwen_vl(device=device)
    im = preview_img.convert("RGB")
    im.thumbnail((576, 576), Image.Resampling.LANCZOS)
    sys_txt = (
        "You are a ruthless Minecraft Architectural Visual Critic. Inspect the 4-view isometric render "
        "against the user prompt and structural telemetry. Output ONLY JSON: "
        '{"score": 1-10, "verdict": "PASS"|"REVISE", "issues": [...], "fixes": [...]}'
    )
    usr_txt = f"User prompt: {prompt}\nStructural audit: {json.dumps(audit, ensure_ascii=False)}"
    msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": usr_txt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[im], return_tensors="pt").to(device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
    raw = proc.batch_decode(gen_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    try:
        return extract_json_object(raw)
    except Exception:
        return {"score": 7.5, "verdict": "REVISE", "issues": [raw[:200]], "fixes": ["Refine alignment & silhouette"]}


def _run_online_vlm_critic(vlm_cfg: OnlineLLMConfig, preview_img: Image.Image, prompt: str, audit: Dict[str, Any]) -> Dict[str, Any]:
    sys_txt = (
        "You are a Master Minecraft Architectural Visual Critic. Inspect the 4-view isometric render "
        "against the user prompt and structural audit JSON. Output ONLY valid JSON:\n"
        '{"score": 1-10, "verdict": "PASS"|"REVISE", "issues": ["exact defect 1"], "fixes": ["exact ArchDSL fix 1"]}\n'
        "Check: (1) All user-requested features visible? (2) Roofs sealed tightly on walls? "
        "(3) Zero floating gaps/disconnected trunks/clipped edges? (4) Dramatic silhouette & harmonious colors?"
    )
    usr_txt = f"Request: {prompt}\nStructural audit: {json.dumps(audit, ensure_ascii=False)}"
    raw = call_online_llm(vlm_cfg, sys_txt, usr_txt, images=[preview_img], max_tokens=1024)
    return extract_json_object(raw)


def _run_pure_cpu_audit_critic(audit: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    """Zero-GPU, zero-VLM deterministic structural self-check (ideal for pure-CPU laptops + DeepSeek!)."""
    issues = list(audit.get("warnings", []))
    fixes = []
    if audit.get("total_solid", 0) < 3000:
        issues.append("Structure is sparse/small (<3,000 blocks).")
        fixes.append("Add layered wings, plinth terrace, courtyard wall, paths, and organic trees.")
    if audit.get("ops_executed", 0) < 6:
        issues.append("Too few architectural primitives (<6 ops); silhouette may feel simple.")
        fixes.append("Compose 10-18 coordinated ops (plinth + main hall + side wing/tower + roofs + landscaping).")
    if audit.get("tiny_floaters", 0) > 4:
        issues.append(f"Detected {audit['tiny_floaters']} tiny disconnected floating fragments.")
        fixes.append("Ensure all buildings/towers/trees sit on y='auto_ground' or exact parent top_y.")
    if audit.get("clipped_voxels", 0) > 20:
        fixes.append("Shrink footprint or recenter away from canvas edges with 8+ block margin.")
    passed = len(issues) == 0
    return {
        "score": 9.0 if passed else max(4.0, 8.0 - 1.2 * len(issues)),
        "verdict": "PASS" if passed else "REVISE",
        "issues": issues,
        "fixes": fixes,
    }


def _plan_json_with_retry(
    cfg: OnlineLLMConfig,
    system_prompt: str,
    user_prompt: str,
    images: Optional[List[Image.Image]] = None,
) -> Dict[str, Any]:
    """Call Planner LLM with silent 1x auto-retry if JSON parsing fails."""
    last_err = None
    cur_prompt = user_prompt
    for attempt in range(2):
        raw = call_online_llm(cfg, system_prompt, cur_prompt, images=images, max_tokens=4096)
        try:
            bp = extract_json_object(raw)
            if isinstance(bp, dict) and isinstance(bp.get("ops"), list) and len(bp["ops"]) > 0:
                return bp
            raise ValueError("JSON missing non-empty 'ops' array")
        except Exception as e:
            last_err = e
            cur_prompt = (
                f"{user_prompt}\n\n[AUTO-RETRY] Your previous reply failed JSON validation ({e}). "
                "Output ONLY one strict valid JSON object with keys 'title', 'size', 'palette', 'ops' — zero markdown, zero prose."
            )
    raise RuntimeError(f"蓝图 JSON 生成失败（已自动重试 1 次）: {last_err}")


def generate_with_arch_dsl(
    prompt: str,
    cfg: Optional[OnlineLLMConfig] = None,
    ref_images: Optional[List[Image.Image]] = None,
    canvas_size: Tuple[int, int, int] = (96, 96, 96),
    blueprint_override: Optional[Dict[str, Any]] = None,
    vocab: BlockVocab = DEFAULT_VOCAB,
    seed: int = 2026,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Full Ouranos-ArchDSL closed-loop pipeline (BYOK Dual-Role Decoupled OR Direct Agent Control):
      1. Planner generates JSON blueprint (with 1x silent JSON auto-retry!).
      2. Pure-CPU compiler generates exact MC 1.21.11 `(bg, sg)` + deterministic structural audit.
      3. Decoupled Critic (`same_llm` / `separate_vlm` / `local_qwen_vl` / `audit_only`) inspects
         4-view render & audit -> triggers Planner self-repair if needed!
    """
    cfg = cfg or OnlineLLMConfig.load()
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    if blueprint_override is not None:
        bp = dict(blueprint_override)
        bp.setdefault("size", list(canvas_size))
        history.append({"round": 0, "stage": "agent_direct_blueprint", "elapsed_s": 0.0})
    else:
        usr_prompt = (
            f"Design a breathtaking, complete Minecraft 1.21.11 architectural scene inside canvas size {list(canvas_size)} "
            f"(center cx={canvas_size[0]//2}, cz={canvas_size[2]//2}) for this request:\n\n"
            f"「{prompt}」\n\n"
            "Use exact vertical alignment (`roof.y = hall.y + hall.h`, or `y: 'auto_ground'` on terrain), "
            "asymmetric multi-volume composition (10-22 rich ops), and authentic restrained materials. "
            "Output ONLY the JSON object."
        )
        bp = _plan_json_with_retry(cfg, ARCH_DSL_SPEC_PROMPT, usr_prompt, images=ref_images)
        bp.setdefault("size", list(canvas_size))
        history.append({"round": 0, "stage": "llm_plan", "model": cfg.model, "elapsed_s": round(time.time() - t0, 2)})

    bg, sg, audit = compile_arch_dsl(bp, vocab=vocab, seed=seed)

    # Resolve decoupled Critic strategy
    cm = (cfg.critic_mode or "auto").lower()
    if cm == "auto":
        if cfg.vision_capable or cfg.provider.lower() == "gemini":
            resolved_critic = "same_llm"
        elif cfg.critic_api_key:
            resolved_critic = "separate_vlm"
        elif os.path.isdir(os.path.join(ROOT_DIR, "models", "Qwen2.5-VL-3B-Instruct")):
            resolved_critic = "local_qwen_vl"
        else:
            resolved_critic = "audit_only"
    else:
        resolved_critic = cm

    rounds = int(cfg.max_critique_rounds) if (blueprint_override is None and resolved_critic != "off") else 0
    for r in range(1, rounds + 1):
        preview = None
        try:
            if resolved_critic == "audit_only":
                crit = _run_pure_cpu_audit_critic(audit, prompt)
                critic_src = "cpu:structural_audit"
            elif resolved_critic == "same_llm":
                preview = render_4view_preview(bg, vocab, tile_size=224, title=f"Round {r-1}")
                crit = _run_online_vlm_critic(cfg, preview, prompt, audit)
                critic_src = f"online:{cfg.model}"
            elif resolved_critic == "separate_vlm":
                preview = render_4view_preview(bg, vocab, tile_size=224, title=f"Round {r-1}")
                vlm_cfg = cfg.as_critic_endpoint()
                crit = _run_online_vlm_critic(vlm_cfg, preview, prompt, audit)
                critic_src = f"separate_vlm:{vlm_cfg.model}"
            elif resolved_critic == "local_qwen_vl":
                preview = render_4view_preview(bg, vocab, tile_size=224, title=f"Round {r-1}")
                crit = _run_local_vlm_critic(preview, prompt, audit, device=device)
                critic_src = "local:Qwen2.5-VL-3B"
            else:
                break
        except Exception as e:
            history.append({"round": r, "stage": "critic_fallback_audit", "error": str(e)})
            crit = _run_pure_cpu_audit_critic(audit, prompt)
            critic_src = "cpu:structural_audit"

        score = float(crit.get("score", 7.0))
        has_warns = len(audit.get("warnings", [])) > 0
        history.append({"round": r, "stage": "visual_critique", "critic": critic_src, "score": score, "critique": crit})
        if score >= 8.5 and not has_warns and str(crit.get("verdict", "")).upper() == "PASS":
            break

        revise_prompt = (
            f"Original request: 「{prompt}」\n\n"
            f"Previous Ouranos-ArchDSL blueprint:\n{json.dumps(bp, ensure_ascii=False)}\n\n"
            f"Structural audit:\n{json.dumps(audit, ensure_ascii=False)}\n\n"
            f"Critic feedback ({critic_src}, score {score}/10):\n{json.dumps(crit, ensure_ascii=False)}\n\n"
            "Fix EVERY listed defect cleanly (exact y-alignment, zero gaps/floaters/clipping, dramatic silhouette, "
            "harmonious palette). Output ONLY the improved complete JSON blueprint."
        )
        t_rev = time.time()
        send_prev = [preview] if (preview is not None and (cfg.vision_capable or cfg.provider.lower() == "gemini")) else None
        bp2 = _plan_json_with_retry(cfg, ARCH_DSL_SPEC_PROMPT, revise_prompt, images=send_prev)
        bg2, sg2, audit2 = compile_arch_dsl(bp2, vocab=vocab, seed=seed)
        if audit2.get("total_solid", 0) >= 800:
            bp, bg, sg, audit = bp2, bg2, sg2, audit2
            history.append({"round": r, "stage": "llm_revised", "elapsed_s": round(time.time() - t_rev, 2), "solid": audit["total_solid"]})

    return bg, sg, bp, audit, history


MEGAWORLD_DSL_SPEC_PROMPT = """You are **Ouranos-MegaWorld 1024³**, a Master Minecraft Java 1.21.11 World Architect (Height-Unlocker Y=-64..1023).
Output ONLY a valid JSON blueprint (no markdown, no prose) for a breathtaking 1024x1024x1024 world:
{
  "title": "World Title",
  "size": [1024, 1024, 1024],
  "spawn": [0, 88, 220],
  "ops": [
    {"op": "macro_terrain", "profile": "alpine_peaks|archipelago|floating_realm|canyon_mesa|flat_imperial", "base_y": 64, "water_y": 64, "peak_height": 260, "snow_y": 195, "center_plaza_r": 70, "center_plaza_y": 72},
    {"op": "mega_sky_island", "cx": 0, "cz": 0, "top_y": 360, "rx": 110, "rz": 100, "depth": 130, "crystals": true},
    {"op": "mega_spire", "cx": 0, "cz": 0, "y": 360, "h": 340, "r_bottom": 30, "r_top": 3.5, "wall": "smooth_quartz", "pillar": "quartz_pillar", "trim": "gold_block", "roof": "prismarine_bricks", "window": "cyan_stained_glass", "glow": "sea_lantern", "ribs": 8, "twist": 0.3},
    {"op": "mega_bridge", "x1": -140, "y1": 290, "z1": 70, "x2": -60, "y2": 360, "z2": 20, "width": 11, "arch_span": 36, "grounded_piers": false, "wall": "smooth_quartz", "deck": "quartz_bricks", "trim": "gold_block"},
    {"op": "mega_waterfall", "x": 0, "y_top": 358, "y_bot": 64, "z": 95, "width": 8, "facing": "south"},
    {"op": "stamp_arch_dsl", "label": "HeroPalace", "wx": 0, "wy": "auto_ground", "wz": 0, "ground_skirt": true, "blueprint": { ... any valid Ouranos-ArchDSL 80³ blueprint ... }},
    {"op": "district_cluster", "cx": 0, "cz": 0, "r_min": 85, "r_max": 280, "count": 40, "style": "timber_frame|chinese|classic|victorian|cyberpunk", "roof_kind": "roof_gable|roof_hip|roof_pagoda", "wall": "calcite", "roof": "deepslate_tiles", "pillar": "spruce_log"},
    {"op": "forest_scatter", "cx": 0, "cz": 0, "r_min": 55, "r_max": 420, "count": 320, "kind": "spruce|cherry|oak|fantasy"}
  ]
}
Coords x, z are in [-460..460], y in [4..980] (height-unlocked up to Y=1023!). Always start with `macro_terrain`, then sky islands/monuments/bridges/waterfalls, then 1-4 `stamp_arch_dsl` landmarks, then `district_cluster` & `forest_scatter`.
"""


def generate_megaworld_with_llm(
    prompt: str,
    out_dir: str,
    world_name: str,
    cfg: Optional[OnlineLLMConfig] = None,
    blueprint_override: Optional[Dict[str, Any]] = None,
    vocab: BlockVocab = DEFAULT_VOCAB,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Plan (or directly accept) a 1024x1024x1024 Height-Unlocker world blueprint & compile in one click!"""
    from .megaworld_dsl import generate_megaworld_1024

    cfg = cfg or OnlineLLMConfig.load()
    if blueprint_override is not None:
        bp = dict(blueprint_override)
    else:
        usr = f"Create a jaw-dropping 1024x1024x1024 Height-1024 Minecraft 1.21.11 world for: 「{prompt}」. Output ONLY JSON."
        bp = _plan_json_with_retry(cfg, MEGAWORLD_DSL_SPEC_PROMPT, usr)
    bp.setdefault("size", [1024, 1024, 1024])
    return generate_megaworld_1024(bp, out_dir=out_dir, world_name=world_name, vocab=vocab, export_mca=True, export_zip=True, seed=seed)


def edit_arch_dsl_blueprint(
    current_blueprint: Dict[str, Any],
    edit_instruction: str,
    cfg: Optional[OnlineLLMConfig] = None,
    vocab: BlockVocab = DEFAULT_VOCAB,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Conversational iterative editing of an existing Ouranos-ArchDSL blueprint."""
    cfg = cfg or OnlineLLMConfig.load()
    bg_old, _, _ = compile_arch_dsl(current_blueprint, vocab=vocab, seed=seed)
    prev_img = render_4view_preview(bg_old, vocab, tile_size=224, title="Current Build") if (bg_old > 0).any() else None
    usr_prompt = (
        f"Current Ouranos-ArchDSL JSON blueprint:\n{json.dumps(current_blueprint, ensure_ascii=False)}\n\n"
        f"User modification instruction:\n「{edit_instruction}」\n\n"
        "Apply the requested changes cleanly while preserving everything else they liked "
        "(keep exact y-alignment for resized/raised structures!). Output ONLY the updated complete JSON blueprint."
    )
    imgs = [prev_img] if (prev_img is not None and (cfg.vision_capable or cfg.provider.lower() == "gemini")) else None
    bp_new = _plan_json_with_retry(cfg, ARCH_DSL_SPEC_PROMPT, usr_prompt, images=imgs)
    bg, sg, audit = compile_arch_dsl(bp_new, vocab=vocab, seed=seed)
    return bg, sg, bp_new, audit
