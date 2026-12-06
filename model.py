"""Lightweight transformer for 32x32 RGB -> 64x64 RGB super-resolution.

All 64 input patches are embedded into one sequence and processed jointly by
self-attention.  The model predicts all 64 output patches in a single forward
pass (no autoregression) and reconstructs the 64x64 image by folding the output
tokens back into their original spatial positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from patches import patchify, unpatchify


@dataclass
class SRConfig:
    lr_size: int = 32
    hr_size: int = 64
    patch_size: int = 4
    dim: int = 256
    depth: int = 6
    heads: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.0
    channels: int = 3

    @property
    def grid(self) -> int:
        return self.lr_size // self.patch_size

    @property
    def in_dim(self) -> int:
        return self.patch_size * self.patch_size * self.channels

    @property
    def out_patch(self) -> int:
        return self.hr_size // self.grid

    @property
    def out_dim(self) -> int:
        return self.out_patch * self.out_patch * self.channels


class Attention(nn.Module):
    """Multi-head self-attention with a fused scaled-dot-product kernel."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # PyTorch >= 2.0 dispatches to the fastest backend available (MPS/CPU).
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    """Pre-norm transformer block: x + Attn(LN(x)), x + MLP(LN(x))."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ffn_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerSR(nn.Module):
    """Patch embedding -> position embedding -> encoder -> linear head -> fold."""

    def __init__(self, cfg: SRConfig):
        super().__init__()
        self.cfg = cfg
        g = cfg.grid
        self.patch_embed = nn.Linear(cfg.in_dim, cfg.dim)
        # Learnable 2-D grid: one vector per (row, col) patch location.
        self.pos_embed = nn.Parameter(torch.zeros(1, g * g, cfg.dim))
        self.blocks = nn.ModuleList(
            [Block(cfg.dim, cfg.heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.out_dim)
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, 32, 32) in [0, 1] -> (B, 3, 64, 64) in [0, 1]."""
        cfg = self.cfg
        if images.ndim != 4 or images.shape[1] != cfg.channels:
            raise ValueError(f"expected (B, {cfg.channels}, H, W), got {tuple(images.shape)}")
        if images.shape[2] != cfg.lr_size or images.shape[3] != cfg.lr_size:
            raise ValueError(
                f"expected {cfg.lr_size}x{cfg.lr_size} input, got "
                f"{images.shape[2]}x{images.shape[3]}"
            )
        tokens = patchify(images, cfg.patch_size)  # (B, 64, 48)
        x = self.patch_embed(tokens) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = torch.sigmoid(self.head(x))  # (B, 64, 192) in [0, 1]
        return unpatchify(
            x, cfg.grid, cfg.grid, cfg.out_patch, cfg.channels
        ).clamp(0.0, 1.0)


def build_model(model_cfg: dict) -> TransformerSR:
    cfg = SRConfig(
        lr_size=int(model_cfg.get("lr_size", 32)),
        hr_size=int(model_cfg.get("hr_size", 64)),
        patch_size=int(model_cfg.get("patch_size", 4)),
        dim=int(model_cfg.get("dim", 256)),
        depth=int(model_cfg.get("depth", 6)),
        heads=int(model_cfg.get("heads", 4)),
        ffn_dim=int(model_cfg.get("ffn_dim", 1024)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        channels=int(model_cfg.get("channels", 3)),
    )
    return TransformerSR(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: TransformerSR) -> dict[str, int]:
    """Exact trainable parameter count per architectural component."""
    total = count_parameters(model)
    pos = model.pos_embed.numel()
    patch = sum(p.numel() for p in model.patch_embed.parameters())
    blocks = sum(p.numel() for p in model.blocks.parameters())
    norm = sum(p.numel() for p in model.norm.parameters())
    head = sum(p.numel() for p in model.head.parameters())
    breakdown = {
        "patch_embedding": patch,
        "position_embedding": pos,
        "transformer_blocks": blocks,
        "final_layer_norm": norm,
        "output_projection": head,
        "total": total,
    }
    assert patch + pos + blocks + norm + head == total
    return breakdown


def per_layer_breakdown(model: TransformerSR) -> list[dict[str, int]]:
    rows = []
    for i, block in enumerate(model.blocks):
        attn = sum(p.numel() for p in block.attn.parameters())
        mlp = sum(p.numel() for p in block.mlp.parameters())
        norms = sum(p.numel() for p in block.norm1.parameters()) + sum(
            p.numel() for p in block.norm2.parameters()
        )
        rows.append(
            {
                "layer": i + 1,
                "attention_qkv": block.attn.qkv.weight.numel() + block.attn.qkv.bias.numel(),
                "attention_proj": block.attn.proj.weight.numel() + block.attn.proj.bias.numel(),
                "mlp": mlp,
                "layer_norms": norms,
                "total": attn + mlp + norms,
            }
        )
    return rows


def model_size_bytes(model: nn.Module) -> int:
    """Size of the state_dict as a .pt file payload (parameters only)."""
    import io

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()
