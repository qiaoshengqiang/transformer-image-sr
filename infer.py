"""Standalone inference: 32x32 RGB image -> 64x64 RGB image.

Only ``common.py``, ``model.py``, ``patches.py`` and the checkpoint are needed;
the script never reads the training split, optimizer state or training logs.

Examples
--------
    ../.venv313/bin/python infer.py --input my_32x32.png --output restored_64x64.png
    ../.venv313/bin/python infer.py --input photo.jpg --resize --output restored.png
    ../.venv313/bin/python infer.py --demo --demo-index 7
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (
    PROJECT_DIR,
    bicubic_upsample,
    human_bytes,
    load_checkpoint,
    load_config,
    pick_device,
    resolve_project_path,
)
from metrics import compute_metrics, summarize


def load_input(path: Path, resize: bool) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if img.size != (32, 32):
        if not resize:
            raise SystemExit(
                f"input is {img.size[0]}x{img.size[1]}, expected 32x32; "
                "pass --resize to area-downsample it to 32x32 first"
            )
        print(f"[infer] resizing {img.size} -> (32, 32) with area/BOX interpolation")
        img = img.resize((32, 32), Image.Resampling.BOX)
    return img


def restore(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    arr = np.asarray(image, dtype=np.float32) / 255.0  # (32,32,3)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        y = model(x)
    if device.type == "mps":
        torch.mps.synchronize()
    ms = (time.time() - t0) * 1000.0
    out = y[0].float().cpu().numpy().transpose(1, 2, 0)
    return np.clip(out, 0.0, 1.0), ms


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)).save(path)


def evaluate_pair(pred: np.ndarray, gt: np.ndarray, lr: np.ndarray) -> dict:
    m = compute_metrics(pred[None], gt[None])
    b = compute_metrics(
        bicubic_upsample(
            torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float()
        ).numpy().transpose(0, 2, 3, 1),
        gt[None],
    )
    return {
        "model": {k: m[k] for k in ("mae", "mse", "psnr", "psnr_global", "ssim")},
        "bicubic": {k: b[k] for k in ("mae", "mse", "psnr", "psnr_global", "ssim")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default=None, help="32x32 RGB image")
    parser.add_argument("--output", type=str, default="restored_64x64.png")
    parser.add_argument("--checkpoint", default=str(PROJECT_DIR / "checkpoints" / "best_model.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resize", action="store_true", help="area-downsample non-32x32 input")
    parser.add_argument("--check", type=str, default=None,
                        help="optional ground-truth 64x64 image for metrics")
    parser.add_argument("--demo", action="store_true", help="use a test-split pair")
    parser.add_argument("--demo-index", type=int, default=0)
    parser.add_argument("--save-intermediates", action="store_true",
                        help="with --demo, also save LR/bicubic/GT PNGs")
    args = parser.parse_args()

    if not args.demo and not args.input:
        parser.error("provide --input PATH or use --demo")

    cfg = load_config()
    device = pick_device(args.device)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = resolve_project_path(str(ckpt_path))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    model, ckpt = load_checkpoint(ckpt_path, device)
    n_params = int(ckpt.get("param_count", sum(p.numel() for p in model.parameters())))
    print(
        f"[infer] checkpoint={ckpt_path.name} epoch={ckpt.get('epoch')} "
        f"params={n_params:,} size={human_bytes(ckpt_path.stat().st_size)} device={device}"
    )

    gt = None
    source = ""
    if args.demo:
        npz_path = resolve_project_path(cfg["data"]["output_npz"])
        data = np.load(npz_path)
        idx = int(args.demo_index) % len(data["X_test"])
        lr = data["X_test"][idx].reshape(32, 32, 3).astype(np.uint8)
        gt = data["Y_test"][idx].reshape(64, 64, 3).astype(np.float32) / 255.0
        image = Image.fromarray(lr)
        source = str(data["source_id_test"][idx])
        print(f"[infer] demo test index={idx} source_id={source}")
    else:
        image = load_input(Path(args.input), args.resize)
        if args.check:
            gt = np.asarray(Image.open(args.check).convert("RGB"), dtype=np.float32) / 255.0
            if gt.shape != (64, 64, 3):
                raise SystemExit(f"ground truth is {gt.shape[:2]}, expected (64, 64)")

    pred, latency_ms = restore(model, image, device)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    save_png(pred, out_path)
    print(f"[infer] saved {out_path} ({pred.shape[1]}x{pred.shape[0]}) in {latency_ms:.2f} ms")

    if args.demo:
        samples = PROJECT_DIR / "results" / "samples"
        tag = f"demo_{args.demo_index:05d}"
        save_png(np.asarray(image, dtype=np.float32) / 255.0, samples / f"{tag}_lr32.png")
        save_png(
            np.repeat(np.repeat(np.asarray(image, dtype=np.float32) / 255.0, 2, axis=0), 2, axis=1),
            samples / f"{tag}_lr32_nearest64.png",
        )
        save_png(
            bicubic_upsample(
                torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
                .permute(2, 0, 1).unsqueeze(0)
            )[0].numpy().transpose(1, 2, 0),
            samples / f"{tag}_bicubic64.png",
        )
        save_png(pred, samples / f"{tag}_pred64.png")
        if gt is not None:
            save_png(gt, samples / f"{tag}_gt64.png")
        print(f"[infer] intermediates saved under {samples}")

    if gt is not None:
        lr_arr = np.asarray(image, dtype=np.float32) / 255.0
        scores = evaluate_pair(pred, gt, lr_arr)
        print("[infer] transformer: " + summarize(scores["model"]))
        print("[infer] bicubic:     " + summarize(scores["bicubic"]))


if __name__ == "__main__":
    main()
