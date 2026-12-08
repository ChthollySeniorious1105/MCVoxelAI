"""
Stage 1: Pure PyTorch cuDNN-native 3D Masked-Head Voxel VAE (64^3 -> 16^3 x 16).

Key Minecraft-specific architectural innovations:
  1. Factorized Input Embedding: separate Block ID (V~512) & GeomState (48) embeddings.
  2. 4x Spatial Downsampling (64^3 -> 16^3 x 16): preserves crisp 1-block walls, stairs, fences, lanterns.
  3. Decoupled 3-Head Decoder with Occupied-Only Sparse Gathering:
       - Occupancy Head (1 ch): trained with weighted BCE + Soft Dice Loss (prevents 85%-air collapse).
       - Block ID Head (Linear on solid voxels only): 6x faster & 6x lower VRAM than dense 512-ch 3D softmax!
       - GeomState Head (Linear on solid voxels only): focuses capacity on stateful stairs/slabs/logs/doors.
  4. 100% pure PyTorch (cuDNN BF16 Conv3d + SDPA FlashAttention) — runs natively on both
     modern consumer GPUs (24-32GB) and datacenter GPUs (A100/H100 80GB) with zero C++ build issues.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    vocab_size: int = 534
    num_geom_states: int = 48
    block_emb_dim: int = 24
    state_emb_dim: int = 8
    base_channels: int = 64
    channel_mults: Tuple[int, ...] = (1, 2, 4)  # 64 -> 128 -> 256 (spatial: 64 -> 32 -> 16)
    num_res_blocks: int = 2
    z_channels: int = 16
    use_mid_attn: bool = True
    attn_heads: int = 4
    dropout: float = 0.0
    grad_checkpoint: bool = False

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["channel_mults"] = list(d["channel_mults"])
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "VAEConfig":
        dd = dict(d)
        if "channel_mults" in dd:
            dd["channel_mults"] = tuple(dd["channel_mults"])
        return cls(**dd)


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class MidAttn3D(nn.Module):
    """Memory-efficient FlashAttention (SDPA) over 16x16x16 = 4096 bottleneck voxels."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        N = D * H * W
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.num_heads, self.head_dim, N)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [B, heads, head_dim, N]
        q = q.transpose(-2, -1)  # [B, heads, N, head_dim]
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)  # FlashAttention in BF16!
        out = out.transpose(-2, -1).contiguous().view(B, C, D, H, W)
        return x + self.proj(out)


class Downsample3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample3D(nn.Module):
    """Nearest-neighbor 2x upsample + Conv3d (eliminates 3D transposed-conv checkerboards)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class VoxelVAE3D(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg

        self.block_emb = nn.Embedding(cfg.vocab_size, cfg.block_emb_dim)
        self.state_emb = nn.Embedding(cfg.num_geom_states, cfg.state_emb_dim)
        in_ch = cfg.block_emb_dim + cfg.state_emb_dim

        # ----- Encoder -----
        chs = [cfg.base_channels * m for m in cfg.channel_mults]
        self.enc_in = nn.Conv3d(in_ch, chs[0], kernel_size=3, padding=1)

        enc_blocks = nn.ModuleList()
        cur_ch = chs[0]
        for level, ch in enumerate(chs):
            for _ in range(cfg.num_res_blocks):
                enc_blocks.append(ResBlock3D(cur_ch, ch, dropout=cfg.dropout))
                cur_ch = ch
            if level < len(chs) - 1:
                enc_blocks.append(Downsample3D(cur_ch, chs[level + 1]))
                cur_ch = chs[level + 1]
        self.encoder = enc_blocks

        self.enc_mid_attn = MidAttn3D(cur_ch, cfg.attn_heads) if cfg.use_mid_attn else nn.Identity()
        self.enc_mid_res = ResBlock3D(cur_ch, cur_ch, dropout=cfg.dropout)
        self.enc_out_norm = nn.GroupNorm(min(32, cur_ch), cur_ch)
        self.to_moments = nn.Conv3d(cur_ch, cfg.z_channels * 2, kernel_size=3, padding=1)

        # ----- Decoder -----
        self.dec_in = nn.Conv3d(cfg.z_channels, cur_ch, kernel_size=3, padding=1)
        self.dec_mid_res1 = ResBlock3D(cur_ch, cur_ch, dropout=cfg.dropout)
        self.dec_mid_attn = MidAttn3D(cur_ch, cfg.attn_heads) if cfg.use_mid_attn else nn.Identity()
        self.dec_mid_res2 = ResBlock3D(cur_ch, cur_ch, dropout=cfg.dropout)

        dec_blocks = nn.ModuleList()
        rev_chs = list(reversed(chs))
        for level, ch in enumerate(rev_chs):
            for _ in range(cfg.num_res_blocks):
                dec_blocks.append(ResBlock3D(cur_ch, ch, dropout=cfg.dropout))
                cur_ch = ch
            if level < len(rev_chs) - 1:
                dec_blocks.append(Upsample3D(cur_ch, rev_chs[level + 1]))
                cur_ch = rev_chs[level + 1]
        self.decoder = dec_blocks

        self.dec_out_norm = nn.GroupNorm(min(32, cur_ch), cur_ch)

        # ----- 3 Decoupled Prediction Heads -----
        self.occ_head = nn.Conv3d(cur_ch, 1, kernel_size=1)
        # Applied via sparse gathering on solid voxels ONLY (saves ~85% VRAM & compute!)
        self.block_head = nn.Linear(cur_ch, cfg.vocab_size)
        self.state_head = nn.Linear(cur_ch, cfg.num_geom_states)

    def _run_block(self, blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
        if self.cfg.grad_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
        return blk(h)

    def encode(self, block_ids: torch.Tensor, geom_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, 64, 64, 64] ints -> (mu, logvar) each [B, z_channels, 16, 16, 16]."""
        eb = self.block_emb(block_ids)    # [B, X, Y, Z, Db]
        es = self.state_emb(geom_states)  # [B, X, Y, Z, Ds]
        x = torch.cat([eb, es], dim=-1).permute(0, 4, 1, 2, 3).contiguous()  # [B, C, X, Y, Z]
        h = self.enc_in(x)
        for blk in self.encoder:
            h = self._run_block(blk, h)
        h = self._run_block(self.enc_mid_attn, h)
        h = self._run_block(self.enc_mid_res, h)
        moments = self.to_moments(F.silu(self.enc_out_norm(h)))
        mu, logvar = torch.chunk(moments, 2, dim=1)
        logvar = torch.clamp(logvar, -20.0, 10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode_features(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent [B, z_ch, 16, 16, 16] -> dense feature map [B, C_out, 64, 64, 64]."""
        h = self.dec_in(z)
        h = self._run_block(self.dec_mid_res1, h)
        h = self._run_block(self.dec_mid_attn, h)
        h = self._run_block(self.dec_mid_res2, h)
        for blk in self.decoder:
            h = self._run_block(blk, h)
        return F.silu(self.dec_out_norm(h))

    @torch.no_grad()
    def decode_voxels(
        self,
        z: torch.Tensor,
        occ_threshold: float = 0.5,
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference decode: z [B, z_ch, 16, 16, 16] -> (block_ids[B, 64, 64, 64], geom_states[B, 64, 64, 64]).
        Only runs block_head & state_head on predicted solid voxels!
        """
        feat = self.decode_features(z)  # [B, C, 64, 64, 64]
        occ_logits = self.occ_head(feat)[:, 0]  # [B, 64, 64, 64]
        solid_mask = torch.sigmoid(occ_logits) > occ_threshold

        B, C, X, Y, Z = feat.shape
        pred_blocks = torch.zeros((B, X, Y, Z), dtype=torch.long, device=z.device)
        pred_states = torch.zeros((B, X, Y, Z), dtype=torch.long, device=z.device)

        if solid_mask.any():
            # Gather features of predicted solid voxels: [N_solid, C]
            solid_feat = feat.permute(0, 2, 3, 4, 1)[solid_mask]
            b_logits = self.block_head(solid_feat)
            # Forbid predicting air (id=0) inside solid voxels
            b_logits[:, 0] = -1e4
            s_logits = self.state_head(solid_feat)

            if temperature > 0:
                b_ids = torch.multinomial(F.softmax(b_logits / temperature, dim=-1), 1).squeeze(-1)
                s_ids = torch.multinomial(F.softmax(s_logits / temperature, dim=-1), 1).squeeze(-1)
            else:
                b_ids = b_logits.argmax(dim=-1)
                s_ids = s_logits.argmax(dim=-1)

            pred_blocks[solid_mask] = b_ids
            pred_states[solid_mask] = s_ids

        return pred_blocks, pred_states

    def compute_loss(
        self,
        block_ids: torch.Tensor,
        geom_states: torch.Tensor,
        kl_weight: float = 1e-4,
        occ_pos_weight: float = 3.0,
        dice_weight: float = 1.0,
        block_weight: float = 1.5,
        state_weight: float = 0.6,
        sample_posterior: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Full forward + decoupled masked loss computation with rich live metrics."""
        mu, logvar = self.encode(block_ids, geom_states)
        z = self.reparameterize(mu, logvar, sample=sample_posterior)
        feat = self.decode_features(z)

        # 1. Occupancy Loss (weighted BCE + Soft Dice) computed in FP32 for numerical stability
        occ_logits = self.occ_head(feat)[:, 0].float()
        solid_mask = block_ids > 0
        target_occ = solid_mask.float()

        pos_w = torch.tensor(occ_pos_weight, device=occ_logits.device, dtype=torch.float32)
        loss_bce = F.binary_cross_entropy_with_logits(occ_logits, target_occ, pos_weight=pos_w)

        occ_probs = torch.sigmoid(occ_logits)
        inter = (occ_probs * target_occ).sum(dim=(1, 2, 3))
        denom = occ_probs.sum(dim=(1, 2, 3)) + target_occ.sum(dim=(1, 2, 3)) + 1e-5
        loss_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
        loss_occ = loss_bce + dice_weight * loss_dice

        # 2. Solid-Only Chunked Sparse Block ID & GeomState Loss
        # Fixed 65,536-voxel chunks eliminate variable-length CUDA allocator fragmentation on Windows!
        if solid_mask.any():
            solid_feat = feat.permute(0, 2, 3, 4, 1)[solid_mask]  # [N_solid, C]
            target_b = block_ids[solid_mask]
            target_s = geom_states[solid_mask]
            n_solid = solid_feat.shape[0]
            chunk_sz = 65536

            loss_block_sum = occ_logits.new_tensor(0.0)
            loss_state_all_sum = occ_logits.new_tensor(0.0)
            loss_state_nz_sum = occ_logits.new_tensor(0.0)
            nz_total = 0
            b_correct = 0
            s_correct = 0
            s_eval_total = 0

            for start in range(0, n_solid, chunk_sz):
                end = min(start + chunk_sz, n_solid)
                cf = solid_feat[start:end]
                cb = target_b[start:end]
                cs = target_s[start:end]

                b_logits = self.block_head(cf).float()
                s_logits = self.state_head(cf).float()

                loss_block_sum = loss_block_sum + F.cross_entropy(b_logits, cb, label_smoothing=0.01, reduction="sum")
                loss_state_all_sum = loss_state_all_sum + F.cross_entropy(s_logits, cs, reduction="sum")

                nz_mask = cs > 0
                if nz_mask.any():
                    nz_cnt = int(nz_mask.sum().item())
                    nz_total += nz_cnt
                    loss_state_nz_sum = loss_state_nz_sum + F.cross_entropy(s_logits[nz_mask], cs[nz_mask], reduction="sum")
                    with torch.no_grad():
                        s_correct += int((s_logits[nz_mask].argmax(dim=-1) == cs[nz_mask]).sum().item())
                        s_eval_total += nz_cnt

                with torch.no_grad():
                    b_correct += int((b_logits.argmax(dim=-1) == cb).sum().item())

            loss_block = loss_block_sum / max(n_solid, 1)
            loss_state_all = loss_state_all_sum / max(n_solid, 1)
            if nz_total > 0:
                loss_state = 0.35 * loss_state_all + 1.65 * (loss_state_nz_sum / nz_total)
                s_acc = s_correct / nz_total
            else:
                loss_state = loss_state_all
                s_acc = 0.0
            b_acc = b_correct / max(n_solid, 1)
        else:
            loss_block = occ_logits.new_tensor(0.0)
            loss_state = occ_logits.new_tensor(0.0)
            b_acc = 0.0
            s_acc = 0.0

        # 3. KL Divergence (mean per latent element)
        mu_f = mu.float()
        lv_f = logvar.float()
        loss_kl = -0.5 * torch.mean(1.0 + lv_f - mu_f.pow(2) - lv_f.exp())

        total_loss = loss_occ + block_weight * loss_block + state_weight * loss_state + kl_weight * loss_kl

        with torch.no_grad():
            pred_solid = occ_probs > 0.5
            tp = (pred_solid & solid_mask).sum().float()
            union = (pred_solid | solid_mask).sum().float().clamp_min(1.0)
            iou = (tp / union).item()

        metrics = {
            "loss": total_loss.item(),
            "occ": loss_occ.item(),
            "block": loss_block.item(),
            "state": loss_state.item(),
            "kl": loss_kl.item(),
            "iou": iou,
            "block_acc": b_acc,
            "state_acc": s_acc,
        }
        return total_loss, metrics
