"""Independent tests for patch splitting/merging, spatial correspondence, and
the one-shot transformer forward pass.

Run with:  ../.venv313/bin/python tests/test_patches.py
No dataset or checkpoint is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import build_model, count_parameters, parameter_breakdown  # noqa: E402
from patches import patchify, unpatchify  # noqa: E402


def test_split_merge_roundtrip() -> None:
    torch.manual_seed(0)
    for size, patch in ((32, 4), (64, 8)):
        img = torch.rand(3, 3, size, size)
        tokens = patchify(img, patch)
        grid = size // patch
        assert tokens.shape == (3, grid * grid, patch * patch * 3), tokens.shape
        rec = unpatchify(tokens, grid, grid, patch, 3)
        assert rec.shape == img.shape
        assert torch.equal(rec, img), "split/merge is not lossless"
    print("ok  split/merge roundtrip is bit-exact")


def test_token_order_and_spatial_mapping() -> None:
    """Token t must own the patch at row t//8, column t%8."""
    grid, patch = 8, 8
    tokens = torch.zeros(1, grid * grid, patch * patch * 3)
    for t in range(grid * grid):
        tokens[0, t] = float(t + 1)
    img = unpatchify(tokens, grid, grid, patch, 3)
    assert img.shape == (1, 3, 64, 64)
    for t in range(grid * grid):
        r, c = divmod(t, grid)
        block = img[0, :, r * patch : (r + 1) * patch, c * patch : (c + 1) * patch]
        assert torch.allclose(block, torch.full_like(block, float(t + 1))), (
            f"token {t} landed in the wrong spatial block"
        )
    print("ok  token order maps to the correct 8x8 spatial block")


def test_patch_flatten_order() -> None:
    """Each patch must flatten as row-major (h, w, channel)."""
    patch = 4
    img = torch.zeros(1, 3, 32, 32)
    # Encode coordinates in a distinctive pattern in the top-left patch.
    for c in range(3):
        for h in range(patch):
            for w in range(patch):
                img[0, c, h, w] = 100 * c + 10 * h + w
    tokens = patchify(img, patch)
    expected = []
    for h in range(patch):
        for w in range(patch):
            for c in range(3):
                expected.append(100 * c + 10 * h + w)
    assert tokens[0, 0].tolist() == expected, (tokens[0, 0].tolist(), expected)
    print("ok  patch vector order is (h, w, channel)")


def test_input_output_grid_alignment() -> None:
    """A 32x32 image with 4x4 patches and a 64x64 image with 8x8 patches share
    the same 8x8 grid, so token t has the same spatial footprint in both."""
    lr = torch.zeros(1, 3, 32, 32)
    lr[0, :, 8:12, 16:20] = 1.0  # row block 2, column block 4
    lr_tokens = patchify(lr, 4)
    active_lr = (lr_tokens[0].abs().sum(dim=1) > 0).nonzero().flatten().tolist()
    assert active_lr == [2 * 8 + 4], active_lr
    hr_tokens = torch.zeros(1, 64, 8 * 8 * 3)
    hr_tokens[0, 2 * 8 + 4] = 1.0
    hr = unpatchify(hr_tokens, 8, 8, 8, 3)
    assert hr[0, :, 16:24, 32:40].min() == 1.0
    assert hr[0].sum() == 3 * 8 * 8
    print("ok  input/output token t share the same spatial location")


def test_model_forward_one_shot() -> None:
    torch.manual_seed(0)
    model = build_model({})
    model.eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 3, 64, 64), y.shape
    assert y.min() >= 0.0 and y.max() <= 1.0
    n = count_parameters(model)
    assert n == 4_817_344, n
    breakdown = parameter_breakdown(model)
    assert breakdown["total"] == n
    print(f"ok  one-shot forward: {tuple(x.shape)} -> {tuple(y.shape)}, {n:,} params")

    # A change in one input patch should influence several output patches,
    # demonstrating that all tokens exchange information through attention.
    x2 = x.clone()
    x2[0, :, 0:4, 0:4] = 1.0 - x2[0, :, 0:4, 0:4]
    with torch.no_grad():
        y2 = model(x2)
    delta = (y2 - y).abs().sum(dim=1)[0].reshape(8, 8, 8, 8)
    changed_blocks = 0
    for t in range(64):
        r, c = divmod(t, 8)
        if delta[r, c].max() > 1e-6:
            changed_blocks += 1
    assert changed_blocks > 1, changed_blocks
    print(f"ok  one changed input patch affects {changed_blocks}/64 output patches")


def test_invalid_shapes() -> None:
    try:
        patchify(torch.rand(1, 3, 30, 30), 4)
    except ValueError:
        pass
    else:
        raise AssertionError("non-divisible image should fail")
    try:
        unpatchify(torch.rand(1, 63, 192), 8, 8, 8, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong token count should fail")
    print("ok  invalid shapes are rejected")


def main() -> None:
    test_split_merge_roundtrip()
    test_token_order_and_spatial_mapping()
    test_patch_flatten_order()
    test_input_output_grid_alignment()
    test_model_forward_one_shot()
    test_invalid_shapes()
    print("\nALL PATCH / MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
