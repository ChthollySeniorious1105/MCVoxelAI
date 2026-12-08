"""
Ouranos 3.0 — Stage B: MaskGIT-3D Conditional Architectural Material Painter (VoxelPainter3D).

Given a LOCKED, razor-sharp 3D binary geometry white-model `occ` [B, S, S, S] (from Stage A
GeoDiT3D + GeoVAE3D, OR any user-uploaded rough white-model .schem in Artismix Studio!)
and multimodal conditioning (SigLIP2 Chinese/English text, DINOv2 reference photo, optional Qwen2.5-3B tokens):

  - NEVER alters geometry (`occ == 0` stays pure air; `occ == 1` gets painted — ZERO floating confetti!).
  - Full-resolution 64^3 (and native 96^3 fully-conv!) 3D ResUNet with:
      * Lean 64^3 (32 ch) -> 32^3 (128 ch) -> 16^3 (256 ch, Cross-Attn) -> 8^3 (384 ch, 3D RoPE Transformer + Cross-Attn)
      * Skip connections preserve 1-block crisp wall/window/roof edges
      * 8^3 global Transformer guarantees building-wide cohesive palette (left wing matches right wing!)
      * Vertical norm_y coordinate gives instant gravity awareness (foundation -> walls -> eaves -> roof!)
  - Iterative 12-step Cosine MaskGIT-3D Discrete Diffusion ONLY on `occ == 1` voxels:
      * Eliminates deterministic mode-averaging -> produces crisp, hand-built 15-35 block palettes
      * Supports clean Classifier-Free Guidance (CFG) directly on block logits
      * Final 1-pass state-consistency refinement ensures stairs, slabs, logs & doors face cleanly!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit3d import _build_3d_rope_freqs, _apply_rope, TimestepEmbedder, DiTBlock3D


@dataclass
class PainterConfig:
    vocab_size: int = 534
    num_geom_states: int = 48
    block_emb_dim: int = 24
    state_emb_dim: int = 8
    channels: Tuple[int, ...] = (32, 128, 256, 384)  # 64^3 -> 32^3 -> 16^3 -> 8^3
    num_bottleneck_blocks: int = 2
    num_heads: int = 8
    ctx_dim: int = 768
    text_seq_dim: int = 0
    cfg_drop_prob: float = 0.12
    grad_checkpoint: bool = False

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["channels"] = list(d["channels"])
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "PainterConfig":
        dd = dict(d)
        if "channels" in dd:
            dd["channels"] = tuple(dd["channels"])
        return cls(**dd)


class AdaResBlock3D(nn.Module):
    """3D ResBlock modulated by global style/step conditioning vector c via FiLM (scale + shift)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_ch * 2))
        nn.init.normal_(self.film[-1].weight, std=0.01)
        nn.init.zeros_(self.film[-1].bias)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(c).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SpatialCrossAttn3D(nn.Module):
    """Lightweight FlashAttention Cross-Attention at 16^3 injecting SigLIP2 / DINOv2 / LLM semantics."""

    def __init__(self, channels: int, ctx_dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(ctx_dim, channels * 2)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(channels, channels)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        ctx_tokens: torch.Tensor,
        ctx_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, X, Y, Z = x.shape
        N = X * Y * Z
        h = self.norm(x).view(B, C, N).transpose(1, 2)  # [B, N, C]
        hq = self.q(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(ctx_tokens).view(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        hq = F.rms_norm(hq, (self.head_dim,), self.q_norm.weight.to(hq.dtype), 1e-6)
        ck = F.rms_norm(kv[0], (self.head_dim,), self.k_norm.weight.to(kv[0].dtype), 1e-6)
        out = F.scaled_dot_product_attention(hq, ck, kv[1], attn_mask=ctx_attn_mask)
        out = self.proj(out.transpose(1, 2).contiguous().view(B, N, C))
        return x + out.transpose(1, 2).view(B, C, X, Y, Z)


class VoxelPainter3D(nn.Module):
    """Ouranos 3.0 Stage B: Full-resolution 3D MaskGIT Conditional Material & Orientation Painter."""

    def __init__(self, cfg: PainterConfig):
        super().__init__()
        self.cfg = cfg
        self.mask_block_id = cfg.vocab_size
        self.mask_state_id = cfg.num_geom_states

        self.block_emb = nn.Embedding(cfg.vocab_size + 1, cfg.block_emb_dim)
        self.state_emb = nn.Embedding(cfg.num_geom_states + 1, cfg.state_emb_dim)
        nn.init.normal_(self.block_emb.weight, std=0.1)
        nn.init.normal_(self.state_emb.weight, std=0.1)
        in_ch = cfg.block_emb_dim + cfg.state_emb_dim + 3  # + occ, is_masked_solid, norm_y

        c0, c1, c2, c3 = cfg.channels
        cond_dim = c3

        # Global conditioning: mask_ratio + LayerNorm-boosted SigLIP2 & DINOv2 -> ALL 12 FiLM layers (64^3..8^3)!
        # Without LayerNorm, unit-L2 siglip/dino have per-dim rms=0.036 (28x starved gradients!)
        self.ratio_embed = TimestepEmbedder(cond_dim)
        self.ctx_in_norm = nn.LayerNorm(cfg.ctx_dim, eps=1e-6)
        self.null_ctx_token = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * 0.1)
        self.siglip_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * 0.1)
        self.dino_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * 0.1)
        self.siglip_to_cond = nn.Sequential(
            nn.LayerNorm(cfg.ctx_dim, eps=1e-6),
            nn.Linear(cfg.ctx_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.dino_to_cond = nn.Sequential(
            nn.LayerNorm(cfg.ctx_dim * 2, eps=1e-6),
            nn.Linear(cfg.ctx_dim * 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        nn.init.normal_(self.siglip_to_cond[-1].weight, std=0.02)
        nn.init.zeros_(self.siglip_to_cond[-1].bias)
        nn.init.normal_(self.dino_to_cond[-1].weight, std=0.02)
        nn.init.zeros_(self.dino_to_cond[-1].bias)

        if cfg.text_seq_dim > 0:
            self.text_seq_norm = nn.RMSNorm(cfg.text_seq_dim, eps=1e-6)
            self.text_seq_proj = nn.Linear(cfg.text_seq_dim, cfg.ctx_dim, bias=True)
            nn.init.normal_(self.text_seq_proj.weight, std=0.02)
            nn.init.zeros_(self.text_seq_proj.bias)
            self.text_seq_type_emb = nn.Parameter(torch.randn(1, 1, cfg.ctx_dim) * 0.02)

        # ----- 3D Encoder -----
        self.enc_in = nn.Conv3d(in_ch, c0, kernel_size=3, padding=1)
        self.enc0a = AdaResBlock3D(c0, c0, cond_dim)
        self.enc0b = AdaResBlock3D(c0, c0, cond_dim)

        self.down1 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1)
        self.enc1a = AdaResBlock3D(c1, c1, cond_dim)
        self.enc1b = AdaResBlock3D(c1, c1, cond_dim)

        self.down2 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2a = AdaResBlock3D(c2, c2, cond_dim)
        self.enc2_xattn = SpatialCrossAttn3D(c2, cfg.ctx_dim, num_heads=cfg.num_heads)
        self.enc2b = AdaResBlock3D(c2, c2, cond_dim)

        self.down3 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1)

        # ----- 8^3 Global Palette-Coherence 3D RoPE Transformer Bottleneck -----
        self.mid_blocks = nn.ModuleList([
            DiTBlock3D(c3, cfg.num_heads, mlp_ratio=4.0, ctx_dim=cfg.ctx_dim)
            for _ in range(cfg.num_bottleneck_blocks)
        ])
        self._rope_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        # ----- 3D Decoder with Crisp Skip Connections -----
        self.up2 = nn.Conv3d(c3, c2, kernel_size=3, padding=1)
        self.dec2a = AdaResBlock3D(c2 * 2, c2, cond_dim)
        self.dec2_xattn = SpatialCrossAttn3D(c2, cfg.ctx_dim, num_heads=cfg.num_heads)
        self.dec2b = AdaResBlock3D(c2, c2, cond_dim)

        self.up1 = nn.Conv3d(c2, c1, kernel_size=3, padding=1)
        self.dec1a = AdaResBlock3D(c1 * 2, c1, cond_dim)
        self.dec1b = AdaResBlock3D(c1, c1, cond_dim)

        self.up0 = nn.Conv3d(c1, c0, kernel_size=3, padding=1)
        self.dec0a = AdaResBlock3D(c0 * 2, c0, cond_dim)
        self.dec0b = AdaResBlock3D(c0, c0, cond_dim)

        self.out_norm = nn.GroupNorm(min(32, c0), c0)
        # Applied ONLY via sparse gathering on solid (`occ == 1`) voxels!
        self.block_head = nn.Linear(c0, cfg.vocab_size)
        self.state_head = nn.Linear(c0, cfg.num_geom_states)

    def _get_rope(self, g: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if g not in self._rope_cache:
            head_dim = self.cfg.channels[3] // self.cfg.num_heads
            self._rope_cache[g] = _build_3d_rope_freqs(g, head_dim)
        c, s = self._rope_cache[g]
        return c.to(device=device, dtype=dtype), s.to(device=device, dtype=dtype)

    def _prep_ctx(
        self,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        keep_text: Optional[torch.Tensor] = None,
        keep_dino: Optional[torch.Tensor] = None,
        force_drop_cond: bool = False,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        null_tok = self.null_ctx_token.expand(B, 1, -1).to(device=device, dtype=dtype)
        has_tseq = (text_seq is not None and self.cfg.text_seq_dim > 0)
        if force_drop_cond or (siglip is None and dino is None and not has_tseq):
            return null_tok, None, None, None, None, None

        parts = [null_tok]
        masks = [torch.ones((B, 1), dtype=torch.bool, device=device)]
        kt = keep_text.bool() if keep_text is not None else torch.ones((B,), dtype=torch.bool, device=device)
        kd = keep_dino.bool() if keep_dino is not None else torch.ones((B,), dtype=torch.bool, device=device)

        siglip_ada = None
        if siglip is not None:
            s = siglip.to(device=device, dtype=dtype)
            s_n = self.ctx_in_norm(s.float()).to(dtype)
            st = torch.where(kt[:, None, None], s_n[:, None, :] + self.siglip_type_emb.to(dtype), torch.zeros_like(s_n[:, None, :]))
            parts.append(st)
            masks.append(kt[:, None])
            siglip_ada = torch.where(kt[:, None], s, torch.zeros_like(s))

        if has_tseq:
            h = F.rms_norm(text_seq.to(device=device), (self.cfg.text_seq_dim,), self.text_seq_norm.weight.to(text_seq.dtype), 1e-6)
            tp = self.ctx_in_norm(self.text_seq_proj(h.to(self.text_seq_proj.weight.dtype)).float()).to(dtype) + self.text_seq_type_emb.to(dtype)
            tp = torch.where(kt[:, None, None], tp, torch.zeros_like(tp))
            parts.append(tp)
            tm = (text_mask.to(device=device).bool() & kt[:, None]) if text_mask is not None else kt[:, None].expand(B, tp.shape[1])
            masks.append(tm)
            if siglip_ada is None:
                denom = tm.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                siglip_ada = ((tp.float() * tm[:, :, None].float()).sum(dim=1) / denom).to(dtype)

        dino_ada = None
        if dino is not None:
            d = dino.to(device=device, dtype=dtype)
            d_n = self.ctx_in_norm(d.float()).to(dtype)  # boosts rms 0.036 -> 1.0 (28x!)
            dt = torch.where(kd[:, None, None], d_n + self.dino_type_emb.to(dtype), torch.zeros_like(d_n))
            parts.append(dt)
            masks.append(kd[:, None].expand(B, d.shape[1]))
            # Pool CLS token + spatial patch mean directly into global FiLM so 64^3 walls/roofs see reference colors!
            d_cls = d[:, 0, :]
            d_patch = d[:, 1:, :].mean(dim=1) if d.shape[1] > 1 else d_cls
            d_pool = torch.cat([d_cls, d_patch], dim=-1)  # [B, 2 * ctx_dim]
            dino_ada = torch.where(kd[:, None], d_pool, torch.zeros_like(d_pool))

        ctx_tokens = torch.cat(parts, dim=1)
        full_valid = torch.cat(masks, dim=1)
        ctx_attn_mask = full_valid[:, None, None, :]
        return ctx_tokens, ctx_attn_mask, siglip_ada, kt, dino_ada, kd

    def forward_features(
        self,
        occ: torch.Tensor,
        masked_blocks: torch.Tensor,
        masked_states: torch.Tensor,
        mask_ratio: torch.Tensor,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        keep_text: Optional[torch.Tensor] = None,
        keep_dino: Optional[torch.Tensor] = None,
        force_drop_cond: bool = False,
    ) -> torch.Tensor:
        """Forward 3D ResUNet + 8^3 RoPE Transformer -> dense feature map [B, c0, X, Y, Z]."""
        B, X, Y, Z = occ.shape
        device = occ.device
        eb = self.block_emb(masked_blocks)   # [B, X, Y, Z, Db]
        es = self.state_emb(masked_states)   # [B, X, Y, Z, Ds]
        dtype = eb.dtype

        occ_f = occ.to(dtype).unsqueeze(-1)
        is_m = ((masked_blocks == self.mask_block_id) & (occ > 0)).to(dtype).unsqueeze(-1)
        y_lin = torch.linspace(0.0, 1.0, Y, device=device, dtype=dtype).view(1, 1, Y, 1, 1).expand(B, X, Y, Z, 1)

        x = torch.cat([eb, es, occ_f, is_m, y_lin], dim=-1).permute(0, 4, 1, 2, 3).contiguous()

        c = self.ratio_embed(mask_ratio.to(device=device))
        ctx_tokens, ctx_attn_mask, siglip_ada, kt, dino_ada, kd = self._prep_ctx(
            B, device, c.dtype, siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
            keep_text=keep_text, keep_dino=keep_dino, force_drop_cond=force_drop_cond,
        )
        if siglip_ada is not None and not force_drop_cond:
            s_c = self.siglip_to_cond(siglip_ada.to(c.dtype))
            if kt is not None:
                s_c = s_c * kt.to(c.dtype)[:, None]
            c = c + s_c
        if dino_ada is not None and not force_drop_cond:
            d_c = self.dino_to_cond(dino_ada.to(c.dtype))
            if kd is not None:
                d_c = d_c * kd.to(c.dtype)[:, None]
            c = c + d_c

        # Encoder
        h0 = self.enc0b(self.enc0a(self.enc_in(x), c), c)
        h1 = self.enc1b(self.enc1a(self.down1(h0), c), c)
        h2 = self.enc2a(self.down2(h1), c)
        h2 = self.enc2_xattn(h2, ctx_tokens.to(h2.dtype), ctx_attn_mask)
        h2 = self.enc2b(h2, c)
        h3 = self.down3(h2)

        # 8^3 Global 3D RoPE Transformer Bottleneck
        g = int(h3.shape[2])
        cos, sin = self._get_rope(g, device, h3.dtype)
        tok = h3.flatten(2).transpose(1, 2)  # [B, g^3, c3]
        for blk in self.mid_blocks:
            tok = blk(tok, c.to(tok.dtype), cos, sin, ctx_tokens=ctx_tokens.to(tok.dtype), ctx_attn_mask=ctx_attn_mask)
        h3 = tok.transpose(1, 2).contiguous().view(B, -1, g, g, g)

        # Decoder with crisp skip connections
        d2 = self.up2(F.interpolate(h3, scale_factor=2.0, mode="nearest"))
        d2 = self.dec2a(torch.cat([d2, h2], dim=1), c)
        d2 = self.dec2_xattn(d2, ctx_tokens.to(d2.dtype), ctx_attn_mask)
        d2 = self.dec2b(d2, c)

        d1 = self.up1(F.interpolate(d2, scale_factor=2.0, mode="nearest"))
        d1 = self.dec1b(self.dec1a(torch.cat([d1, h1], dim=1), c), c)

        d0 = self.up0(F.interpolate(d1, scale_factor=2.0, mode="nearest"))
        d0 = self.dec0b(self.dec0a(torch.cat([d0, h0], dim=1), c), c)

        return F.silu(self.out_norm(d0))

    def compute_loss(
        self,
        block_ids: torch.Tensor,
        geom_states: torch.Tensor,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        state_weight: float = 0.6,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Cosine MaskGIT-3D training loss strictly on masked solid (`occ == 1`) voxels."""
        B = block_ids.shape[0]
        device = block_ids.device
        occ = block_ids > 0  # [B, X, Y, Z] bool

        # High-masking schedule (prevents 3D Conv neighbor-copying shortcut & forces Cross-Attn wakeup!):
        #   - 60% FULL 100% masked (exact Step-1 inference: ZERO neighbor blocks -> MUST read text/image!)
        #   - 40% heavy-to-light mask skewed high: 1 - u^2 in [0.15, 0.99] (teaches coherent Steps 2..12 fill)
        u = torch.rand(B, device=device)
        mask_ratio = (1.0 - u.pow(2)).clamp(0.15, 0.99)
        mask_ratio = torch.where(torch.rand(B, device=device) < 0.60, torch.ones_like(mask_ratio), mask_ratio)

        rand_vox = torch.rand(block_ids.shape, device=device)
        paint_mask = occ & (rand_vox < mask_ratio[:, None, None, None])
        # Guarantee at least some masked solid voxels if sample has solids
        masked_blocks = torch.where(paint_mask, torch.full_like(block_ids, self.mask_block_id), block_ids)
        masked_states = torch.where(paint_mask, torch.full_like(geom_states, self.mask_state_id), geom_states)

        # Visible 6-neighbor surface mask: gives 3.0x loss weight to outer facades, roofs, windows & foliage
        # so buried underground/wall-core stone/dirt (60-80% of solid voxels) never drown out architectural color!
        occ_pad = F.pad(occ.unsqueeze(1).float(), (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
        n6 = (
            occ_pad[:, 0, :-2, 1:-1, 1:-1] + occ_pad[:, 0, 2:, 1:-1, 1:-1]
            + occ_pad[:, 0, 1:-1, :-2, 1:-1] + occ_pad[:, 0, 1:-1, 2:, 1:-1]
            + occ_pad[:, 0, 1:-1, 1:-1, :-2] + occ_pad[:, 0, 1:-1, 1:-1, 2:]
        )
        vox_weight = torch.where(n6 < 5.5, occ.new_tensor(3.0, dtype=torch.float32), occ.new_tensor(1.0, dtype=torch.float32))

        # Synchronized CFG + modality split: 12% full uncond, 44% text-only, 22% image-only, 22% hybrid
        r = torch.rand(B, device=device)
        dp = float(self.cfg.cfg_drop_prob)
        rem = max(1e-4, 1.0 - dp)
        keep_text = (r >= dp) & (r < dp + rem * 0.75)
        keep_dino = r >= dp + rem * 0.50

        feat = self.forward_features(
            occ, masked_blocks, masked_states, mask_ratio,
            siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
            keep_text=keep_text, keep_dino=keep_dino,
        )

        if not paint_mask.any():
            zero = feat.sum() * 0.0
            return zero, {"loss": 0.0, "blk_loss": 0.0, "st_loss": 0.0, "blk_acc": 0.0, "st_acc": 0.0}

        # Chunked sparse gathering strictly on masked solid voxels (zero air compute!)
        sel_feat = feat.permute(0, 2, 3, 4, 1)[paint_mask]  # [N_m, c0]
        tgt_b = block_ids[paint_mask]
        tgt_s = geom_states[paint_mask]
        sel_w = vox_weight[paint_mask]

        n_m = sel_feat.shape[0]
        chunk_sz = 65536
        lb_sum = feat.new_tensor(0.0, dtype=torch.float32)
        w_sum = feat.new_tensor(0.0, dtype=torch.float32)
        ls_all_sum = feat.new_tensor(0.0, dtype=torch.float32)
        ls_nz_sum = feat.new_tensor(0.0, dtype=torch.float32)
        nz_cnt = 0
        b_ok = 0
        s_ok = 0

        for start in range(0, n_m, chunk_sz):
            end = min(start + chunk_sz, n_m)
            cf = sel_feat[start:end]
            cb = tgt_b[start:end]
            cs = tgt_s[start:end]
            cw = sel_w[start:end]
            bl = self.block_head(cf).float()
            bl_solid = bl[:, 1:]  # exclude air class 0 cleanly (no -1e4 + label_smoothing collision!)
            cb_solid = (cb - 1).clamp_min(0)
            sl = self.state_head(cf).float()

            lb_vec = F.cross_entropy(bl_solid, cb_solid, label_smoothing=0.02, reduction="none")
            ls_vec = F.cross_entropy(sl, cs, reduction="none")
            lb_sum = lb_sum + (lb_vec * cw).sum()
            ls_all_sum = ls_all_sum + (ls_vec * cw).sum()
            w_sum = w_sum + cw.sum()

            nzm = cs > 0
            if nzm.any():
                c_nz = int(nzm.sum().item())
                nz_cnt += c_nz
                ls_nz_sum = ls_nz_sum + F.cross_entropy(sl[nzm], cs[nzm], reduction="sum")
                with torch.no_grad():
                    s_ok += int((sl[nzm].argmax(dim=-1) == cs[nzm]).sum().item())
            with torch.no_grad():
                b_ok += int((bl_solid.argmax(dim=-1) == cb_solid).sum().item())

        denom_w = w_sum.clamp_min(1.0)
        loss_blk = lb_sum / denom_w
        loss_st_all = ls_all_sum / denom_w
        # Normalized weight sum=1.0 + denominator floor prevents gnorm explosions on low-stair batches
        loss_st = (0.50 * loss_st_all + 0.50 * (ls_nz_sum / max(nz_cnt, 1024))) if nz_cnt > 0 else loss_st_all
        total = loss_blk + state_weight * loss_st

        return total, {
            "loss": total.item(),
            "blk_loss": loss_blk.item(),
            "st_loss": loss_st.item(),
            "blk_acc": b_ok / max(n_m, 1),
            "st_acc": s_ok / max(nz_cnt, 1),
        }

    @torch.no_grad()
    def paint(
        self,
        occ: torch.Tensor,
        steps: int = 12,
        cfg_scale: float = 2.0,
        temperature: float = 0.35,
        top_k: int = 6,
        siglip: Optional[torch.Tensor] = None,
        dino: Optional[torch.Tensor] = None,
        text_seq: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        init_blocks: Optional[torch.Tensor] = None,
        init_states: Optional[torch.Tensor] = None,
        repaint_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Iterative Cosine MaskGIT-3D Painting on a locked binary geometry white-model `occ` [B, X, Y, Z].
        Uses log-probability CFG + top-k truncation + low annealed temperature to eliminate discrete
        confetti and guarantee cohesive architectural palettes.
        Optionally accepts `init_blocks` / `init_states` + `repaint_mask` [B, X, Y, Z] bool for:
          - #2 Selective 3D region repaint (locks everything outside `repaint_mask`)
          - Phase 1 sliding-window zero-seam megaworld coloring (locks already-painted overlap)
        """
        device = occ.device
        occ_b = occ > 0
        B = occ_b.shape[0]
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        if init_blocks is not None:
            cur_blocks = torch.where(occ_b, init_blocks.to(device=device, dtype=torch.long), torch.zeros_like(occ_b, dtype=torch.long))
            if init_states is not None:
                cur_states = torch.where(occ_b, init_states.to(device=device, dtype=torch.long), torch.zeros_like(occ_b, dtype=torch.long))
            else:
                cur_states = torch.zeros_like(cur_blocks)
            if repaint_mask is not None:
                rm_init = occ_b & repaint_mask.to(device=device, dtype=torch.bool)
                cur_blocks = torch.where(rm_init, torch.full_like(cur_blocks, self.mask_block_id), cur_blocks)
                cur_states = torch.where(rm_init, torch.full_like(cur_states, self.mask_state_id), cur_states)
            else:
                # Repaint any voxel still marked mask_block_id or 0 inside occ_b
                rm_init = occ_b & ((cur_blocks == self.mask_block_id) | (cur_blocks == 0))
                cur_blocks = torch.where(rm_init, torch.full_like(cur_blocks, self.mask_block_id), cur_blocks)
                cur_states = torch.where(rm_init, torch.full_like(cur_states, self.mask_state_id), cur_states)
        else:
            cur_blocks = torch.where(occ_b, torch.full_like(occ_b, self.mask_block_id, dtype=torch.long), torch.zeros_like(occ_b, dtype=torch.long))
            cur_states = torch.where(occ_b, torch.full_like(occ_b, self.mask_state_id, dtype=torch.long), torch.zeros_like(occ_b, dtype=torch.long))

        init_rem_counts = (occ_b & (cur_blocks == self.mask_block_id)).flatten(1).sum(dim=1).clamp_min(1)
        has_cond = (siglip is not None) or (dino is not None) or (text_seq is not None and self.cfg.text_seq_dim > 0)

        for step_i in range(steps):
            rem_mask = occ_b & (cur_blocks == self.mask_block_id)
            if not rem_mask.any():
                break

            # Current masked fraction over total solid voxels (matches training mask_ratio distribution)
            n_solid = occ_b.flatten(1).sum(dim=1).clamp_min(1).float()
            n_rem = rem_mask.flatten(1).sum(dim=1).float()
            ratio = (n_rem / n_solid).clamp(0.0, 1.0)

            feat_c = self.forward_features(
                occ_b, cur_blocks, cur_states, ratio,
                siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
                force_drop_cond=False,
            )
            if has_cond and cfg_scale != 1.0:
                feat_u = self.forward_features(
                    occ_b, cur_blocks, cur_states, ratio, force_drop_cond=True,
                )
            else:
                feat_u = None

            # Target remaining masked fraction of initially-masked voxels (cosine schedule -> 0 at final step)
            target_frac = math.cos(((step_i + 1) / steps) * (math.pi * 0.5)) if step_i < steps - 1 else 0.0
            cur_temp = max(0.05, temperature * (1.0 - step_i / max(1, steps)))

            for b in range(B):
                rm = rem_mask[b]
                n_r = int(rm.sum().item())
                if n_r == 0:
                    continue
                n_target_pool = int(init_rem_counts[b].item())
                target_rem = int(round(n_target_pool * target_frac))
                k_commit = n_r if (step_i == steps - 1) else max(1, n_r - target_rem)
                k_commit = min(k_commit, n_r)

                fc = feat_c[b].permute(1, 2, 3, 0)[rm]  # [n_r, c0]
                bl_c = self.block_head(fc).float()[:, 1:]  # strictly solid classes [1..V-1]
                sl_c = self.state_head(fc).float()

                # Proper log-probability CFG (never raw-logit CFG, which amplifies rare tail classes!)
                lpc = F.log_softmax(bl_c, dim=-1)
                if feat_u is not None:
                    fu = feat_u[b].permute(1, 2, 3, 0)[rm]
                    bl_u = self.block_head(fu).float()[:, 1:]
                    lpu = F.log_softmax(bl_u, dim=-1)
                    guided_lp = lpu + cfg_scale * (lpc - lpu)
                    # Restrict CFG to top plausible conditional classes so rare blocks can never spike
                    if top_k > 0 and bl_c.shape[-1] > top_k:
                        pool_k = min(bl_c.shape[-1], max(top_k * 2, 12))
                        cand_vals, cand_idx = torch.topk(lpc, k=pool_k, dim=-1)
                        mask_plaus = torch.full_like(guided_lp, -1e9)
                        mask_plaus.scatter_(1, cand_idx, guided_lp.gather(1, cand_idx))
                        guided_lp = mask_plaus
                    sl_u = self.state_head(fu).float()
                    sl = F.log_softmax(sl_u, dim=-1) + cfg_scale * (F.log_softmax(sl_c, dim=-1) - F.log_softmax(sl_u, dim=-1))
                else:
                    guided_lp = lpc
                    sl = sl_c

                # Top-k truncation + low annealed temperature eliminates discrete rainbow confetti
                if step_i == steps - 1 or cur_temp <= 0.06:
                    sampled_solid = guided_lp.argmax(dim=-1)
                else:
                    if top_k > 0 and guided_lp.shape[-1] > top_k:
                        tk_vals, tk_idx = torch.topk(guided_lp, k=top_k, dim=-1)
                        tk_probs = F.softmax(tk_vals / cur_temp, dim=-1)
                        pick = torch.multinomial(tk_probs, 1, generator=gen)
                        sampled_solid = tk_idx.gather(1, pick).squeeze(-1)
                    else:
                        probs = F.softmax(guided_lp / cur_temp, dim=-1)
                        sampled_solid = torch.multinomial(probs, 1, generator=gen).squeeze(-1)

                sampled_b = sampled_solid + 1  # shift back to 1-indexed vocab IDs
                sampled_s = sl.argmax(dim=-1)

                # Confidence = normalized log-prob of chosen block + spatially balanced Gumbel jitter
                # (1.0x Gumbel prevents high-confidence ground grass_block from committing solo on Step 1 and flood-filling walls!)
                norm_lp = F.log_softmax(guided_lp, dim=-1).gather(1, sampled_solid[:, None]).squeeze(-1)
                if step_i < steps - 1:
                    u_g = torch.rand(n_r, device=device, generator=gen).clamp(1e-6, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u_g))
                    g_scale = 1.0 * (1.0 - step_i / max(1, steps))
                    conf = norm_lp + g_scale * gumbel
                    top_idx = torch.topk(conf, k=k_commit, largest=True).indices
                else:
                    top_idx = torch.arange(n_r, device=device)

                rm_coords = torch.nonzero(rm, as_tuple=False)[top_idx]
                cur_blocks[b, rm_coords[:, 0], rm_coords[:, 1], rm_coords[:, 2]] = sampled_b[top_idx]
                cur_states[b, rm_coords[:, 0], rm_coords[:, 1], rm_coords[:, 2]] = sampled_s[top_idx]

        # Final 1-pass state-consistency refinement seeing 100% locked block_ids (crisp stairs/slabs/logs!)
        refine_mask = occ_b if repaint_mask is None else (occ_b & repaint_mask.to(device=device, dtype=torch.bool))
        zero_ratio = torch.zeros(B, device=device)
        feat_final = self.forward_features(
            occ_b, cur_blocks, torch.where(refine_mask, torch.full_like(cur_states, self.mask_state_id), cur_states),
            zero_ratio, siglip=siglip, dino=dino, text_seq=text_seq, text_mask=text_mask,
        )
        for b in range(B):
            sm = refine_mask[b]
            if sm.any():
                sf = feat_final[b].permute(1, 2, 3, 0)[sm]
                cur_states[b][sm] = self.state_head(sf).argmax(dim=-1)

        return cur_blocks, cur_states
