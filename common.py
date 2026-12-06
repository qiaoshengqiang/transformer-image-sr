"""Shared helpers: paths, config, device selection, tensor transforms, checkpoints.

This module and ``model.py`` / ``patches.py`` are the only dependencies of the
standalone inference script; they never read training data or optimizer state.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import TransformerSR, build_model, count_parameters

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.json"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_project_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_DIR / p


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def human_bytes(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


def format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {sec:.0f}s"


def flat_to_image(flat: torch.Tensor, size: int = 32) -> torch.Tensor:
    """(B, size*size*3) row-major RGB uint8/float -> (B, 3, size, size)."""
    c = 3
    return flat.view(-1, size, size, c).permute(0, 3, 1, 2)


def image_to_flat(img: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) -> (B, H*W*3) row-major RGB."""
    return img.permute(0, 2, 3, 1).reshape(img.shape[0], -1)


def bicubic_upsample(lr: torch.Tensor, scale: int = 2) -> torch.Tensor:
    """Bicubic baseline. lr: (B, 3, H, W) in [0,1] -> (B, 3, 2H, 2W)."""
    out = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
    return out.clamp(0.0, 1.0)


@torch.inference_mode()
def predict_batches(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Run a uint8 (N, 32, 32, 3) or float tensor through the model; CPU float out."""
    model.eval()
    outputs = []
    n = len(x)
    for start in range(0, n, batch_size):
        batch = x[start : start + batch_size]
        if batch.dtype == torch.uint8:
            batch = batch.float().div_(255.0)
        batch = batch.permute(0, 3, 1, 2).to(device)
        outputs.append(model(batch).float().cpu())
    if not outputs:
        return torch.empty(0, 3, 64, 64)
    return torch.cat(outputs, dim=0)


def load_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | None = None,
) -> tuple[TransformerSR, dict]:
    """Rebuild the model from a checkpoint and load its weights only."""
    checkpoint_path = Path(checkpoint_path)
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config")
    if model_cfg is None:
        raise KeyError(f"{checkpoint_path} has no model_config")
    model = build_model(model_cfg)
    state = ckpt["model_state"]
    # Accept checkpoints saved through torch.compile (keys prefixed _orig_mod.).
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ckpt


def sha256_file(path: Path | str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.time()

    def reset(self) -> None:
        self.t0 = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0
