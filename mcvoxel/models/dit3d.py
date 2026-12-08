"""
Stage 2: 3D Latent Rectified-Flow Diffusion Transformer (VoxelDiT3D).

Operates on Stage 1 VAE latents of shape [B, 16, 16, 16, 16]:
  - Native 3D Inpainting / Outpainting conditioning (concatenates known context + mask -> 33 ch).
  - Patch size 2x2x2 -> 8x8x8 = 512 spatial 3D tokens (blazing fast FlashAttention!).
  - Exact 3D Axial Rotary Positional Embeddings (3D RoPE) for X, Y (gravity), Z awareness.
  - AdaLN-Zero modulation by Rectified-Flow timestep t + 32-dim style/palette descriptor (CFG enabled).
  - Extensible Cross-Attention hook ready for DINOv2 image tokens / SigLIP text tokens in Phase 2!
  - Heun 2nd-order / Euler ODE sampler with Classifier-Free Guidance (CFG) & seamless Outpainting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, fields
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


@dataclass
class DiTConfig:
    z_channels: int = 16
    latent_size: int = 16       # 16 (64^3) or 24 (96^3) from Stage 1 fully-conv VAE
    patch_size: int = 2         # 16/2=8 -> 512 tokens; 24/2=12 -> 1,728 tokens
    hidden_dim: int = 768       # S=512 (~45M), B=768 (~135M), L=1024 (~548M w/ cross-attn)
    depth: int = 16
    num_heads: int = 12
    mlp_ratio: float = 4.0
    cond_dim: int = 32          # 32-dim continuous architectural/material descriptor
    use_inpainting: bool = True # Enables seamless large-world outpainting & terrain-to-building!
    ctx_dim: int = 0            # 768 for DINOv2 image + SigLIP2 / LLM text cross-attn
    text_seq_dim: int = 0       # V3: e.g. 2048 for Qwen2.5-3B multi-token spatial text Cross-Attn
    grad_checkpoint: bool = False  # V3: enables 96^3 (1,728 tokens) within 24-32GB GPU VRAM
    cfg_drop_prob: float = 0.12    # Synchronized joint unconditional CFG drop rate
    time_shift: float = 1.0        # SD3/FLUX/TRELLIS 3D resolution time shift (3.0 for 64^3/96^3!)
    inpaint_prob: float = 0.15     # Fraction of batches with lateral/floor inpaint context
    active_loss_weight: float = 5.0  # Upweight building+silhouette cells vs empty sky air
    air_dist_thresh: float = 0.55    # Latent L2 distance threshold separating building vs air (0.55 V1 VAE; 1.0 GeoVAE3D)
    extra_cond_channels: int = 0     # Optional dense spatial conditioning channels (e.g. 8ch z_geo for Stage B2 MatDiT3D or macro blueprint!)
    use_ctx_norm: bool = False       # LayerNorm(768) 28x boost + dino_to_ada + non-zero 0.02 xattn init (critical for Stage B2 MatDiT3D!)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "DiTConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


def _build_3d_rope_freqs(grid_size: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build exact 3D axial RoPE cos/sin tables for a (G, G, G) 3D token grid.
    Splits `head_dim` into 3 even pairs for X, Y, Z axes.
    Returns (cos, sin) each of shape [G^3, head_dim].
    """
    assert head_dim % 2 == 0
    # Split head_dim into 3 even axis dims summing to head_dim
    d_base = (head_dim // 6) * 2
    d_x = d_base
    d_y = d_base
    d_z = head_dim - d_x - d_y

    def _axis_angles(dim: int, coords_1d: torch.Tensor) -> torch.Tensor:
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        ang = torch.outer(coords_1d.float(), freqs)  # [N, dim/2]
        return torch.repeat_interleave(ang, 2, dim=-1)  # [N, dim]

    g = torch.arange(grid_size)
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    ang_x = _axis_angles(d_x, gx.reshape(-1))
    ang_y = _axis_angles(d_y, gy.reshape(-1))
    ang_z = _axis_angles(d_z, gz.reshape(-1))
    angles = torch.cat([ang_x, ang_y, ang_z], dim=-1)  # [G^3, head_dim]
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to q or k of shape [B, heads, N, head_dim]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack([-x_odd, x_even], dim=-1).flatten(-2)
    return x * cos[None, None, :, :] + x_rot * sin[None, None, :, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0, 1], scale to [0, 1000] for crisp sinusoidal bands
        t_scaled = t * 1000.0
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_scaled[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(emb)


class DiTBlock3D(nn.Module):
    """Transformer block with 3D RoPE, QK-Norm (for BF16 stability), AdaLN-Zero, and optional Cross-Attn."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, ctx_dim: int = 0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.has_cross = ctx_dim > 0
        if self.has_cross:
            self.norm_cross = nn.LayerNorm(hidden_dim, eps=1e-6)
            self.cross_q = nn.Linear(hidden_dim, hidden_dim)
            self.cross_kv = nn.Linear(ctx_dim, hidden_dim * 2)
            self.cross_q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.cross_k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.cross_proj = nn.Linear(hidden_dim, hidden_dim)
            nn.init.zeros_(self.cross_proj.weight)
            nn.init.zeros_(self.cross_proj.bias)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )

        # AdaLN-Zero: produces (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)

        # 1. Self-Attention with 3D RoPE + QK-Norm
        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        B, N, D = h.shape
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(F.rms_norm(q, (self.head_dim,), self.q_norm.weight.to(q.dtype), 1e-6), rope_cos, rope_sin)
        k = _apply_rope(F.rms_norm(k, (self.head_dim,), self.k_norm.weight.to(k.dtype), 1e-6), rope_cos, rope_sin)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + gate_msa[:, None, :] * self.proj(attn_out)

        # 2. Optional Cross-Attention (DINOv2 image + SigLIP2 text/semantic conditioning)
        if self.has_cross and ctx_tokens is not None:
            hq = self.cross_q(self.norm_cross(x)).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.cross_kv(ctx_tokens).view(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            hq = F.rms_norm(hq, (self.head_dim,), self.cross_q_norm.weight.to(hq.dtype), 1e-6)
            ck = F.rms_norm(kv[0], (self.head_dim,), self.cross_k_norm.weight.to(kv[0].dtype), 1e-6)
            cout = F.scaled_dot_product_attention(hq, ck, kv[1], attn_mask=ctx_attn_mask)
            cout = cout.transpose(1, 2).contiguous().view(B, N, D)
            x = x + self.cross_proj(cout)

        # 3. Feedforward MLP
        h = self.norm2(x) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.mlp(h)
        return x


class FinalLayer3D(nn.Module):
    def __init__(self, hidden_dim: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, (patch_size ** 3) * out_channels, bias=True)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        x = self.norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return self.linear(x)


class VoxelDiT3D(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.latent_size % cfg.patch_size == 0
        self.grid_size = cfg.latent_size // cfg.patch_size
        self.num_tokens = self.grid_size ** 3

        in_ch = (cfg.z_channels * 2 + 1 if cfg.use_inpainting else cfg.z_channels) + int(cfg.extra_cond_channels)
        self.patch_embed = nn.Conv3d(
            in_ch, cfg.hidden_dim, kernel_size=cfg.patch_size, stride=cfg.patch_size
        )

        self.t_embedder = TimestepEmbedder(cfg.hidden_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.cond_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.null_cond = nn.Parameter(torch.zeros(1, cfg.hidden_dim))

        # Modality tokens for unified DINOv2 (Image-to-MC) + SigLIP2 (Text-to-MC) Cross-Attention
        if cfg.ctx_dim > 0:
            self.null_ctx_token = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * (0.1 if cfg.use_ctx_norm else 0.02))
            self.siglip_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * (0.1 if cfg.use_ctx_norm else 0.02))
            self.dino_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * (0.1 if cfg.use_ctx_norm else 0.02))
            if cfg.use_ctx_norm:
                # Boosts unit-L2 siglip/dino (per-dim rms=0.036 -> 1.0, 28x stronger gradients!) & adds DINOv2 AdaLN!
                self.ctx_in_norm = nn.LayerNorm(cfg.ctx_dim, eps=1e-6)
                self.siglip_to_ada = nn.Sequential(
                    nn.LayerNorm(cfg.ctx_dim, eps=1e-6),
                    nn.Linear(cfg.ctx_dim, cfg.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                )
                self.dino_to_ada = nn.Sequential(
                    nn.LayerNorm(cfg.ctx_dim * 2, eps=1e-6),
                    nn.Linear(cfg.ctx_dim * 2, cfg.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                )
                nn.init.normal_(self.siglip_to_ada[-1].weight, std=0.02)
                nn.init.zeros_(self.siglip_to_ada[-1].bias)
                nn.init.normal_(self.dino_to_ada[-1].weight, std=0.02)
                nn.init.zeros_(self.dino_to_ada[-1].bias)
            else:
                self.siglip_to_ada = nn.Sequential(
                    nn.Linear(cfg.ctx_dim, cfg.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                )
                nn.init.zeros_(self.siglip_to_ada[-1].weight)
                nn.init.zeros_(self.siglip_to_ada[-1].bias)

            # V3: Multi-token LLM spatial text sequence projector (e.g. Qwen2.5-3B [B, L_txt, 2048] -> ctx_dim)
            if cfg.text_seq_dim > 0:
                self.text_seq_norm = nn.RMSNorm(cfg.text_seq_dim, eps=1e-6)
                self.text_seq_proj = nn.Linear(cfg.text_seq_dim, cfg.ctx_dim, bias=True)
                nn.init.normal_(self.text_seq_proj.weight, std=0.02)
                nn.init.zeros_(self.text_seq_proj.bias)
                self.text_seq_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * 0.02)

        # Precompute 3D RoPE buffers (non-persistent -> seamless 64^3 -> 96^3 / 128^3 transfer!)
        head_dim = cfg.hidden_dim // cfg.num_heads
        cos, sin = _build_3d_rope_freqs(self.grid_size, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._rope_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        self.blocks = nn.ModuleList([
            DiTBlock3D(cfg.hidden_dim, cfg.num_heads, cfg.mlp_ratio, ctx_dim=cfg.ctx_dim)
            for _ in range(cfg.depth)
        ])
        if cfg.use_ctx_norm:
            for blk in self.blocks:
                if blk.has_cross:
                    nn.init.normal_(blk.cross_proj.weight, std=0.02)
        self.final_layer = FinalLayer3D(cfg.hidden_dim, cfg.patch_size, cfg.z_channels)

    def load_pretrained_compat(self, state_dict: Dict[str, torch.Tensor]) -> Tuple[List[str], List[str]]:
        """
        Safely load V1/V2 weights into V3 (e.g. 64^3 -> 96^3 and/or adding text_seq_proj).
        Verifies all core backbone weights match while allowing new V3 text_seq layers to initialize fresh.
        """
        incompatible = self.load_state_dict(state_dict, strict=False)
        allowed_missing = {"text_seq_norm.weight", "text_seq_proj.weight", "text_seq_proj.bias", "text_seq_type_emb"}
        bad_missing = [k for k in incompatible.missing_keys if k not in allowed_missing]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing backbone weights during warm-start: {bad_missing}")
        return list(incompatible.missing_keys), list(incompatible.unexpected_keys)

    def _get_rope(self, grid_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if grid_size == self.grid_size:
            return self.rope_cos.to(device=device, dtype=dtype), self.rope_sin.to(device=device, dtype=dtype)
        if grid_size not in self._rope_cache:
            head_dim = self.cfg.hidden_dim // self.cfg.num_heads
            self._rope_cache[grid_size] = _build_3d_rope_freqs(grid_size, head_dim)
        c, s = self._rope_cache[grid_size]
        return c.to(device=device, dtype=dtype), s.to(device=device, dtype=dtype)

    def _unpatchify(self, x: torch.Tensor, grid_size: Optional[int] = None) -> torch.Tensor:
        """[B, G^3, p^3 * C] -> [B, C, L, L, L]."""
        B = x.shape[0]
        G = int(grid_size) if grid_size is not None else self.grid_size
        p = self.cfg.patch_size
        C = self.cfg.z_channels
        x = x.view(B, G, G, G, C, p, p, p)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(B, C, G * p, G * p, G * p)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        inpaint_mask: Optional[torch.Tensor] = None,
        z_ctx: Optional[torch.Tensor] = None,
        ctx_tokens: Optional[torch.Tensor] = None,
        ctx_valid_mask: Optional[torch.Tensor] = None,
        siglip_vec: Optional[torch.Tensor] = None,
        siglip_valid_mask: Optional[torch.Tensor] = None,
        dino_vec: Optional[torch.Tensor] = None,
        dino_valid_mask: Optional[torch.Tensor] = None,
        cond_drop_mask: Optional[torch.Tensor] = None,
        force_drop_cond: bool = False,
        extra_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict Rectified-Flow velocity v = eps - z_0.
        Supports unified multimodal conditioning:
          - cond [B, 32]: architectural material/density vector
          - extra_cond [B, extra_cond_channels, L, L, L]: clean spatial guide (e.g. z_geo for Stage B2 MatDiT3D!)
          - siglip_vec [B, ctx_dim]: SigLIP2 multilingual text/semantic vector (also injected into AdaLN!)
          - ctx_tokens [B, L_ctx, ctx_dim]: concatenated [siglip(1), dino(37)] context tokens
          - ctx_valid_mask [B, L_ctx] bool: True where token is active
        """
        B = z_t.shape[0]

        if self.cfg.use_inpainting:
            if inpaint_mask is None:
                inpaint_mask = torch.zeros((B, 1, *z_t.shape[2:]), device=z_t.device, dtype=z_t.dtype)
            if z_ctx is None:
                z_ctx = torch.zeros_like(z_t)
            x_in = torch.cat([z_t, inpaint_mask, z_ctx], dim=1)
        else:
            x_in = z_t

        if int(self.cfg.extra_cond_channels) > 0:
            if extra_cond is None:
                ec = torch.zeros((B, int(self.cfg.extra_cond_channels), *z_t.shape[2:]), device=z_t.device, dtype=z_t.dtype)
            else:
                ec = extra_cond.to(device=z_t.device, dtype=z_t.dtype)
            x_in = torch.cat([x_in, ec], dim=1)

        tokens = self.patch_embed(x_in)  # [B, D, G, G, G]
        cur_grid = int(tokens.shape[2])
        tokens = tokens.flatten(2).transpose(1, 2)  # [B, G^3, D]

        c = self.t_embedder(t)
        if cond is None or force_drop_cond:
            c = c + self.null_cond.expand(B, -1)
        else:
            c_emb = self.cond_mlp(cond.to(c.dtype))
            if cond_drop_mask is not None:
                c_emb = torch.where(cond_drop_mask.bool()[:, None], self.null_cond.expand(B, -1), c_emb)
            elif self.training and self.cfg.cfg_drop_prob > 0:
                drop = torch.rand(B, 1, device=z_t.device) < self.cfg.cfg_drop_prob
                c_emb = torch.where(drop, self.null_cond.expand(B, -1), c_emb)
            c = c + c_emb

        ctx_attn_mask = None
        if self.cfg.ctx_dim > 0:
            if force_drop_cond or ctx_tokens is None:
                ctx_tokens = self.null_ctx_token.expand(B, 1, -1).to(tokens.dtype)
                ctx_attn_mask = None
            else:
                ctx_tokens = ctx_tokens.to(tokens.dtype)
                # Prepend learnable null anchor token so fully-dropped samples still have valid softmax target
                null_tok = self.null_ctx_token.expand(B, 1, -1).to(tokens.dtype)
                ctx_tokens = torch.cat([null_tok, ctx_tokens], dim=1)  # [B, 1 + L_ctx, ctx_dim]
                if ctx_valid_mask is not None:
                    always_on = torch.ones((B, 1), dtype=torch.bool, device=z_t.device)
                    full_valid = torch.cat([always_on, ctx_valid_mask.bool()], dim=1)  # [B, 1 + L_ctx]
                    ctx_attn_mask = full_valid[:, None, None, :]  # broadcast [B, 1, 1, 1+L_ctx]
                if siglip_vec is not None and not force_drop_cond:
                    s_ada = self.siglip_to_ada(siglip_vec.to(c.dtype))
                    if siglip_valid_mask is not None:
                        s_ada = s_ada * siglip_valid_mask.to(c.dtype)[:, None]
                    c = c + s_ada
                if self.cfg.use_ctx_norm and dino_vec is not None and not force_drop_cond:
                    d_ada = self.dino_to_ada(dino_vec.to(c.dtype))
                    if dino_valid_mask is not None:
                        d_ada = d_ada * dino_valid_mask.to(c.dtype)[:, None]
                    c = c + d_ada

        cos, sin = self._get_rope(cur_grid, tokens.device, tokens.dtype)
        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                tokens = grad_ckpt(
                    blk, tokens, c, cos, sin, ctx_tokens, ctx_attn_mask, use_reentrant=False
                )
            else:
                tokens = blk(tokens, c, cos, sin, ctx_tokens=ctx_tokens, ctx_attn_mask=ctx_attn_mask)

        out = self.final_layer(tokens, c)
        return self._unpatchify(out, grid_size=cur_grid)

    def project_text_seq(self, text_seq: torch.Tensor) -> torch.Tensor:
        """Project V3 LLM hidden sequence [B, L_txt, text_seq_dim] -> [B, L_txt, ctx_dim]."""
        h = F.rms_norm(
            text_seq, (self.cfg.text_seq_dim,), self.text_seq_norm.weight.to(text_seq.dtype), 1e-6
        )
        return self.text_seq_proj(h.to(self.text_seq_proj.weight.dtype)) + self.text_seq_type_emb.to(h.dtype)

    def build_training_multimodal_ctx(
        self,
        siglip: Optional[torch.Tensor],
        dino: Optional[torch.Tensor],
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
    ]:
        """
        Synchronized joint CFG + multimodal dropout (fixes the 2.25% unconditional bug!):
          - 12% (cfg_drop_prob): FULL UNCONDITIONAL (cond + siglip + dino + text_seq ALL dropped together!)
          - 32%: Hybrid (Image DINOv2 + Text SigLIP2/LLM-seq; cond dropped 50% so cross-attn leads!)
          - 32%: Text-only (SigLIP2 + LLM-seq; cond dropped 65% for crisp pure Text-to-MC!)
          - 24%: Image-only (DINOv2 only; cond dropped 65% for crisp pure Photo/Sketch-to-MC!)
        """
        has_tseq = (text_seq is not None and self.cfg.text_seq_dim > 0)
        drop_p = float(self.cfg.cfg_drop_prob)
        if self.cfg.ctx_dim == 0 or (siglip is None and dino is None and not has_tseq):
            dev = device if device is not None else torch.device("cpu")
            cond_drop = torch.rand(batch_size, device=dev) < drop_p
            return None, None, None, None, cond_drop
        ref = siglip if siglip is not None else (dino if dino is not None else text_seq)
        dev = ref.device
        dtype = ref.dtype
        B = ref.shape[0]

        r = torch.rand(B, device=dev)
        rem = max(1e-4, 1.0 - drop_p)
        t_hyb = drop_p + rem * (32.0 / 88.0)
        t_txt = drop_p + rem * (64.0 / 88.0)

        is_uncond = r < drop_p
        is_hybrid = (r >= drop_p) & (r < t_hyb)
        is_text = (r >= t_hyb) & (r < t_txt)
        is_img = r >= t_txt

        has_any_text = (siglip is not None) or has_tseq
        has_any_img = (dino is not None)
        if has_any_text and has_any_img:
            keep_text = is_hybrid | is_text
            keep_dino = is_hybrid | is_img
        elif has_any_text:
            keep_text = ~is_uncond
            keep_dino = torch.zeros(B, dtype=torch.bool, device=dev)
        else:
            keep_text = torch.zeros(B, dtype=torch.bool, device=dev)
            keep_dino = ~is_uncond
        rc = torch.rand(B, device=dev)
        cond_drop = is_uncond | (is_hybrid & (rc < 0.50)) | ((is_text | is_img) & (rc < 0.65))

        parts = []
        masks = []
        siglip_for_ada = None
        dino_for_ada = None

        if siglip is not None:
            s_in = self.ctx_in_norm(siglip.float()).to(dtype) if self.cfg.use_ctx_norm else siglip
            s_tok = s_in[:, None, :] + self.siglip_type_emb.to(dtype)
            s_tok = torch.where(keep_text[:, None, None], s_tok, torch.zeros_like(s_tok))
            parts.append(s_tok)
            masks.append(keep_text[:, None])
            siglip_for_ada = torch.where(keep_text[:, None], siglip, torch.zeros_like(siglip))

        if has_tseq:
            t_proj = self.project_text_seq(text_seq).to(dtype)  # [B, L_txt, ctx_dim]
            if self.cfg.use_ctx_norm:
                t_proj = self.ctx_in_norm(t_proj.float()).to(dtype)
            t_proj = torch.where(keep_text[:, None, None], t_proj, torch.zeros_like(t_proj))
            parts.append(t_proj)
            if text_mask is not None:
                t_valid = text_mask.bool() & keep_text[:, None]
            else:
                t_valid = keep_text[:, None].expand(B, t_proj.shape[1])
            masks.append(t_valid)
            # If siglip isn't provided, use masked mean of projected text tokens for AdaLN
            if siglip_for_ada is None:
                denom = t_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                pooled = (t_proj.float() * t_valid[:, :, None].float()).sum(dim=1) / denom
                siglip_for_ada = pooled.to(dtype)

        if dino is not None:
            d_in = self.ctx_in_norm(dino.float()).to(dtype) if self.cfg.use_ctx_norm else dino
            d_tok = d_in + self.dino_type_emb.to(dtype)
            d_tok = torch.where(keep_dino[:, None, None], d_tok, torch.zeros_like(d_tok))
            parts.append(d_tok)
            masks.append(keep_dino[:, None].expand(B, dino.shape[1]))
            if self.cfg.use_ctx_norm:
                d_cls = dino[:, 0, :]
                d_pat = dino[:, 1:, :].mean(dim=1) if dino.shape[1] > 1 else d_cls
                d_pool = torch.cat([d_cls, d_pat], dim=-1)
                dino_for_ada = torch.where(keep_dino[:, None], d_pool, torch.zeros_like(d_pool))

        ctx_tokens = torch.cat(parts, dim=1)
        ctx_valid_mask = torch.cat(masks, dim=1)
        self._last_dino_ada = (dino_for_ada, keep_dino)
        return ctx_tokens, ctx_valid_mask, siglip_for_ada, keep_text, cond_drop

    @staticmethod
    def sample_inpaint_masks(
        B: int,
        L: int,
        device: torch.device,
        dtype: torch.dtype,
        inpaint_prob: float = 0.15,
    ) -> torch.Tensor:
        """
        Mixed multi-task mask sampling for native 3D Generation + Outpainting + Terrain-to-Building:
          - (1 - inpaint_prob) [default 85%]: pure from-noise generation (forces cross-attn to build!)
          - (2/3 * inpaint_prob) [10%]: lateral half-space outpainting (seamless large-world stitching)
          - (1/3 * inpaint_prob) [5%]: bottom-floor conditioning (terrain-to-building)
        """
        masks = torch.zeros((B, 1, L, L, L), device=device, dtype=dtype)
        p_gen = max(0.0, 1.0 - float(inpaint_prob))
        p_lat = p_gen + float(inpaint_prob) * (2.0 / 3.0)
        r = torch.rand(B, device=device)
        for i in range(B):
            ri = r[i].item()
            if ri < p_gen:
                continue
            elif ri < p_lat:
                side = int(torch.randint(0, 4, (1,)).item())
                k = int(torch.randint(L // 4, L // 2 + 1, (1,)).item())
                if side == 0:
                    masks[i, 0, :k, :, :] = 1.0
                elif side == 1:
                    masks[i, 0, L - k:, :, :] = 1.0
                elif side == 2:
                    masks[i, 0, :, :, :k] = 1.0
                else:
                    masks[i, 0, :, :, L - k:] = 1.0
            else:
                yh = int(torch.randint(2, max(3, L // 4 + 1), (1,)).item())
                masks[i, 0, :, :yh, :] = 1.0
        return masks

    def compute_flow_loss(
        self,
        z_0: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        z_air_vec: Optional[torch.Tensor] = None,
        extra_cond: Optional[torch.Tensor] = None,
        spatial_active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Rectified Flow training step with:
          - SD3/FLUX/TRELLIS resolution-dependent time-shift (`cfg.time_shift`, e.g. 2.5-3.0 for 3D!)
          - Synchronized joint CFG dropout + zero-bias-leak AdaLN mask
          - Active-building weighted loss (from `spatial_active_mask` or `z_air_vec`) + split metrics!
        """
        B = z_0.shape[0]
        device = z_0.device
        L_cur = int(z_0.shape[-1])

        # Logit-normal + SD3/FLUX/TRELLIS high-dim time shift -> concentrates gradients on structure-forming t in [0.75, 1.0]
        u = torch.randn(B, device=device)
        t_lin = torch.sigmoid(u)
        s = float(self.cfg.time_shift)
        t = (s * t_lin) / (1.0 + (s - 1.0) * t_lin) if s != 1.0 else t_lin
        t = t.clamp(1e-4, 1.0 - 1e-4)

        eps = torch.randn_like(z_0)
        t_view = t.view(B, 1, 1, 1, 1)
        z_t = (1.0 - t_view) * z_0 + t_view * eps
        v_target = eps - z_0

        if self.cfg.use_inpainting:
            mask = self.sample_inpaint_masks(B, L_cur, device, z_0.dtype, inpaint_prob=self.cfg.inpaint_prob)
            z_ctx = z_0 * mask
            # Keep known context clean inside z_t for crisp boundary continuity
            z_t_in = z_0 * mask + z_t * (1.0 - mask)
        else:
            mask = None
            z_ctx = None
            z_t_in = z_t

        self._last_dino_ada = (None, None)
        ctx_tokens, ctx_valid_mask, siglip_ada, siglip_valid, cond_drop = self.build_training_multimodal_ctx(
            siglip, dino, text_seq=text_seq, text_mask=text_mask, batch_size=B, device=device,
        )
        dino_ada, dino_valid = self._last_dino_ada

        v_pred = self.forward(
            z_t_in, t, cond=cond, inpaint_mask=mask, z_ctx=z_ctx,
            ctx_tokens=ctx_tokens, ctx_valid_mask=ctx_valid_mask,
            siglip_vec=siglip_ada, siglip_valid_mask=siglip_valid,
            dino_vec=dino_ada, dino_valid_mask=dino_valid,
            cond_drop_mask=cond_drop, extra_cond=extra_cond,
        )

        sq_err = (v_pred.float() - v_target.float()).pow(2)  # [B, C, L, L, L]
        gen_mask = (1.0 - mask.float()) if mask is not None else torch.ones((B, 1, L_cur, L_cur, L_cur), device=device)

        if spatial_active_mask is not None and float(self.cfg.active_loss_weight) > 1.0:
            soft_bld = spatial_active_mask.to(device=device, dtype=torch.float32)
            w_spatial = (1.0 + (float(self.cfg.active_loss_weight) - 1.0) * soft_bld) * gen_mask
            loss = (sq_err * w_spatial).sum() / (w_spatial.sum().clamp_min(1.0) * sq_err.shape[1])
            with torch.no_grad():
                raw_loss = (sq_err * gen_mask).sum() / (gen_mask.sum().clamp_min(1.0) * sq_err.shape[1])
                bm = (soft_bld > 0.5).float() * gen_mask
                am = (soft_bld <= 0.5).float() * gen_mask
                bld_loss = (sq_err * bm).sum() / (bm.sum().clamp_min(1.0) * sq_err.shape[1])
                air_loss = (sq_err * am).sum() / (am.sum().clamp_min(1.0) * sq_err.shape[1])
            return loss, {
                "flow_loss": loss.item(),
                "raw_loss": raw_loss.item(),
                "bld_loss": bld_loss.item(),
                "air_loss": air_loss.item(),
            }

        if z_air_vec is not None and float(self.cfg.active_loss_weight) > 1.0:
            air_ref = z_air_vec.to(device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            dist_air = (z_0.float() - air_ref).pow(2).mean(dim=1, keepdim=True)  # [B, 1, L, L, L]
            th = float(self.cfg.air_dist_thresh)
            soft_bld = torch.sigmoid((dist_air - th) / max(0.10, th * 0.27))
            w_spatial = (1.0 + (float(self.cfg.active_loss_weight) - 1.0) * soft_bld) * gen_mask
            loss = (sq_err * w_spatial).sum() / (w_spatial.sum().clamp_min(1.0) * sq_err.shape[1])

            with torch.no_grad():
                raw_loss = (sq_err * gen_mask).sum() / (gen_mask.sum().clamp_min(1.0) * sq_err.shape[1])
                bm = (dist_air > th * 1.1).float() * gen_mask
                am = (dist_air <= th * 1.1).float() * gen_mask
                bld_loss = (sq_err * bm).sum() / (bm.sum().clamp_min(1.0) * sq_err.shape[1])
                air_loss = (sq_err * am).sum() / (am.sum().clamp_min(1.0) * sq_err.shape[1])
            return loss, {
                "flow_loss": loss.item(),
                "raw_loss": raw_loss.item(),
                "bld_loss": bld_loss.item(),
                "air_loss": air_loss.item(),
            }

        loss = (sq_err * gen_mask).sum() / (gen_mask.sum().clamp_min(1.0) * sq_err.shape[1])
        return loss, {
            "flow_loss": loss.item(),
            "raw_loss": loss.item(),
            "bld_loss": loss.item(),
            "air_loss": loss.item(),
        }

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        steps: int = 40,
        cfg_scale: float = 3.0,
        cond: Optional[torch.Tensor] = None,
        inpaint_mask: Optional[torch.Tensor] = None,
        z_ctx: Optional[torch.Tensor] = None,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        z_init: Optional[torch.Tensor] = None,
        strength: float = 1.0,
        latent_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
        extra_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Heun 2nd-order Rectified Flow ODE sampler with Classifier-Free Guidance.
        Supports:
          - Pure generation (strength=1.0) at 64^3 (L=16) or 96^3 (L=24)!
          - Text-to-MC (SigLIP2 [B, 768] and/or V3 Qwen2.5-3B multi-token sequence [B, L_txt, 2048]!)
          - Image/Sketch-to-MC (pass dino [B, 37, 768], optionally + text)
          - 3D SDEdit refinement (pass z_init + strength in (0, 1))
          - 3D Inpainting / Outpainting (pass inpaint_mask + z_ctx)
        """
        if device is None:
            device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        L = int(latent_size) if latent_size is not None else self.cfg.latent_size
        noise = torch.randn((batch_size, self.cfg.z_channels, L, L, L), generator=gen, device=device, dtype=dtype)
        t_start = float(min(1.0, max(0.05, strength)))
        if z_init is not None and t_start < 1.0:
            z = (1.0 - t_start) * z_init.to(device=device, dtype=dtype) + t_start * noise
        else:
            z = noise
            t_start = 1.0

        # Assemble inference multimodal context tokens
        ctx_tokens = None
        ctx_valid_mask = None
        siglip_ada = None
        dino_ada = None
        has_tseq = (text_seq is not None and self.cfg.text_seq_dim > 0)
        if self.cfg.ctx_dim > 0 and (siglip is not None or dino is not None or has_tseq):
            parts = []
            masks = []
            if siglip is not None:
                s = siglip.to(device=device, dtype=dtype)
                s_in = self.ctx_in_norm(s.float()).to(dtype) if self.cfg.use_ctx_norm else s
                parts.append(s_in[:, None, :] + self.siglip_type_emb.to(dtype))
                masks.append(torch.ones((batch_size, 1), dtype=torch.bool, device=device))
                siglip_ada = s
            if has_tseq:
                ts_proj = self.project_text_seq(text_seq.to(device=device, dtype=dtype)).to(dtype)
                if self.cfg.use_ctx_norm:
                    ts_proj = self.ctx_in_norm(ts_proj.float()).to(dtype)
                parts.append(ts_proj)
                if text_mask is not None:
                    tm = text_mask.to(device=device).bool()
                else:
                    tm = torch.ones((batch_size, ts_proj.shape[1]), dtype=torch.bool, device=device)
                masks.append(tm)
                if siglip_ada is None:
                    denom = tm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                    siglip_ada = ((ts_proj.float() * tm[:, :, None].float()).sum(dim=1) / denom).to(dtype)
            if dino is not None:
                d = dino.to(device=device, dtype=dtype)
                d_in = self.ctx_in_norm(d.float()).to(dtype) if self.cfg.use_ctx_norm else d
                parts.append(d_in + self.dino_type_emb.to(dtype))
                masks.append(torch.ones((batch_size, d.shape[1]), dtype=torch.bool, device=device))
                if self.cfg.use_ctx_norm:
                    d_cls = d[:, 0, :]
                    d_pat = d[:, 1:, :].mean(dim=1) if d.shape[1] > 1 else d_cls
                    dino_ada = torch.cat([d_cls, d_pat], dim=-1)
            ctx_tokens = torch.cat(parts, dim=1)
            ctx_valid_mask = torch.cat(masks, dim=1)

        has_any_cond = (cond is not None) or (ctx_tokens is not None)
        s_shift = float(self.cfg.time_shift)
        if s_shift != 1.0:
            u_start = t_start / max(1e-6, s_shift - (s_shift - 1.0) * t_start)
            ts_lin = torch.linspace(u_start, 0.0, steps + 1, device=device)
            ts = (s_shift * ts_lin) / (1.0 + (s_shift - 1.0) * ts_lin)
        else:
            ts = torch.linspace(t_start, 0.0, steps + 1, device=device)

        def _vel(z_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((batch_size,), t_scalar, device=device, dtype=torch.float32)
            z_in = z_ctx * inpaint_mask + z_cur * (1.0 - inpaint_mask) if (inpaint_mask is not None and z_ctx is not None) else z_cur
            if has_any_cond and cfg_scale != 1.0:
                v_c = self.forward(
                    z_in, t_vec, cond=cond, inpaint_mask=inpaint_mask, z_ctx=z_ctx,
                    ctx_tokens=ctx_tokens, ctx_valid_mask=ctx_valid_mask, siglip_vec=siglip_ada,
                    dino_vec=dino_ada, extra_cond=extra_cond,
                )
                v_u = self.forward(
                    z_in, t_vec, cond=None, inpaint_mask=inpaint_mask, z_ctx=z_ctx,
                    ctx_tokens=None, force_drop_cond=True, extra_cond=extra_cond,
                )
                return v_u + cfg_scale * (v_c - v_u)
            return self.forward(
                z_in, t_vec, cond=cond, inpaint_mask=inpaint_mask, z_ctx=z_ctx,
                ctx_tokens=ctx_tokens, ctx_valid_mask=ctx_valid_mask, siglip_vec=siglip_ada,
                dino_vec=dino_ada, extra_cond=extra_cond,
            )

        for i in range(steps):
            t_cur = float(ts[i].item())
            t_nxt = float(ts[i + 1].item())
            dt = t_nxt - t_cur

            v1 = _vel(z, t_cur)
            z_euler = z + dt * v1
            if i < steps - 1:
                v2 = _vel(z_euler, t_nxt)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_euler

            if inpaint_mask is not None and z_ctx is not None:
                z = z_ctx * inpaint_mask + z * (1.0 - inpaint_mask)

        return z
