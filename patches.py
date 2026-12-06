"""Patch splitting and merging for the 32x32 -> 64x64 transformer.

Layout contract
---------------
An RGB image is stored as ``(B, 3, H, W)`` and each ``p x p`` patch is
flattened in row-major ``(p, p, 3)`` order (h, then w, then channel).  Tokens
are ordered row-major over the patch grid: token ``t = row * grid + col``.

For the main task:

* input  ``32 x 32`` -> ``grid = 8 x 8`` -> 64 tokens of ``4*4*3 = 48`` dims
* output ``64 x 64`` -> ``grid = 8 x 8`` -> 64 tokens of ``8*8*3 = 192`` dims

The two grids are identical, so input token ``t`` and output token ``t``
describe the same spatial location.
"""

from __future__ import annotations

import torch


def patchify(images: torch.Tensor, patch_size: int = 4) -> torch.Tensor:
    """(B, C, H, W) -> (B, (H/p)*(W/p), p*p*C), row-major tokens and pixels."""
    if images.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(images.shape)}")
    b, c, h, w = images.shape
    p = int(patch_size)
    if p <= 0 or h % p or w % p:
        raise ValueError(f"image {h}x{w} is not divisible by patch size {p}")
    gh, gw = h // p, w // p
    # (B, C, gh, p, gw, p) -> (B, gh, gw, p, p, C) -> (B, gh*gw, p*p*C)
    tokens = images.reshape(b, c, gh, p, gw, p)
    tokens = tokens.permute(0, 2, 4, 3, 5, 1).contiguous()
    return tokens.reshape(b, gh * gw, p * p * c)


def unpatchify(
    tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
    patch_size: int,
    channels: int = 3,
) -> torch.Tensor:
    """(B, grid_h*grid_w, p*p*C) -> (B, C, grid_h*p, grid_w*p)."""
    if tokens.ndim != 3:
        raise ValueError(f"expected (B, N, D), got {tuple(tokens.shape)}")
    b, n, d = tokens.shape
    p = int(patch_size)
    c = int(channels)
    if n != grid_h * grid_w:
        raise ValueError(f"token count {n} != grid {grid_h}x{grid_w}")
    if d != p * p * c:
        raise ValueError(f"token dim {d} != {p}*{p}*{c}")
    x = tokens.reshape(b, grid_h, grid_w, p, p, c)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    return x.reshape(b, c, grid_h * p, grid_w * p)
