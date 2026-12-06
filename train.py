"""Train the lightweight patch transformer on paired 32x32 -> 64x64 data.

- MSE (default) or L1 pixel loss
- AdamW + linear warmup + cosine decay
- random horizontal flips (paired)
- best checkpoint by validation loss, plus a resumable last checkpoint
- per-epoch loss / PSNR / learning rate / time / memory / CPU-use log
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import (
    PROJECT_DIR,
    ensure_dir,
    format_seconds,
    human_bytes,
    load_config,
    pick_device,
    resolve_project_path,
    set_seed,
)
from model import build_model, count_parameters


def cpu_percent(before: resource.struct_rusage, wall: float) -> float:
    """Process CPU utilisation over a wall-clock interval (100% = one core)."""
    used = (
        (resource.getrusage(resource.RUSAGE_SELF).ru_utime - before.ru_utime)
        + (resource.getrusage(resource.RUSAGE_SELF).ru_stime - before.ru_stime)
    )
    return 100.0 * used / max(wall, 1e-9)


def rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mps_memory() -> dict:
    if not torch.backends.mps.is_available():
        return {}
    return {
        "mps_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "mps_driver_bytes": int(torch.mps.driver_allocated_memory()),
    }


def make_lr(epoch: int, total_epochs: int, base_lr: float, min_lr: float, warmup: int) -> float:
    """1-based epoch -> learning rate (linear warmup, cosine decay)."""
    if warmup > 0 and epoch <= warmup:
        return base_lr * epoch / warmup
    progress = (epoch - warmup) / max(1, total_epochs - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def to_batch(
    x_u8: torch.Tensor, y_u8: torch.Tensor, idx: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat uint8 CPU tensors -> float CHW tensors in [0,1] on the target device."""
    xb = x_u8[idx].to(device, non_blocking=True).view(-1, 32, 32, 3)
    yb = y_u8[idx].to(device, non_blocking=True).view(-1, 64, 64, 3)
    xb = xb.permute(0, 3, 1, 2).float().div_(255.0)
    yb = yb.permute(0, 3, 1, 2).float().div_(255.0)
    return xb, yb


@torch.inference_mode()
def validate(
    model: nn.Module,
    x_u8: torch.Tensor,
    y_u8: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
    max_images: int | None = None,
) -> tuple[float, float]:
    """Mean loss and PSNR (dB) over a fixed validation subset."""
    model.eval()
    n = len(x_u8) if max_images is None else min(len(x_u8), max_images)
    total_loss = 0.0
    total_sq = 0.0
    total_pixels = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx = torch.arange(start, end)
        xb, yb = to_batch(x_u8, y_u8, idx, device)
        pred = model(xb)
        loss = criterion(pred, yb)
        total_loss += float(loss.item()) * (end - start)
        total_sq += float(((pred - yb) ** 2).sum().item())
        total_pixels += (end - start) * 3 * 64 * 64
    model.train()
    mse = total_sq / max(total_pixels, 1)
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return total_loss / max(n, 1), psnr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_DIR / "config.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--loss", choices=["mse", "l1"], default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="limit steps/epoch (smoke tests)")
    parser.add_argument("--step-sleep", type=float, default=None,
                        help="seconds to sleep between optimizer steps (reduce machine load)")
    parser.add_argument("--nice", type=int, default=None, help="process nice level (0-20)")
    parser.add_argument("--tag", default="", help="suffix for log/checkpoint names")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = dict(cfg["train"])
    for key, value in (
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("learning_rate", args.lr),
        ("loss", args.loss),
        ("device", args.device),
    ):
        if value is not None:
            tcfg[key] = value
    if args.no_compile:
        tcfg["compile"] = False
    if args.step_sleep is not None:
        tcfg["step_sleep_seconds"] = args.step_sleep
    if args.nice is not None:
        tcfg["nice"] = args.nice

    nice_level = int(tcfg.get("nice", 0))
    if nice_level > 0:
        try:
            os.nice(nice_level)
            print(f"[train] process nice level set to {os.nice(0)} (lower CPU priority)")
        except OSError as exc:
            print(f"[train] could not set nice level: {exc}")

    seed = int(tcfg["seed"])
    set_seed(seed)
    device = pick_device(tcfg["device"])
    print(f"[train] device={device}  seed={seed}  torch={torch.__version__}")

    data_cfg = cfg["data"]
    npz_path = resolve_project_path(data_cfg["output_npz"])
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path} not found; run generate_data.py first")
    t_load = time.time()
    data = np.load(npz_path)
    x_train = torch.from_numpy(data["X_train"])
    y_train = torch.from_numpy(data["Y_train"])
    x_val = torch.from_numpy(data["X_val"])
    y_val = torch.from_numpy(data["Y_val"])
    print(
        f"[train] train={tuple(x_train.shape)} val={tuple(x_val.shape)} "
        f"loaded in {format_seconds(time.time() - t_load)}"
    )
    if len(x_train) != int(data_cfg["train_size"]):
        raise ValueError("train split size does not match config")

    model = build_model(cfg["model"]).to(device)
    n_params = count_parameters(model)
    print(f"[train] parameters={n_params:,}")

    criterion: nn.Module = nn.L1Loss() if str(tcfg["loss"]).lower() == "l1" else nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )

    ckpt_dir = ensure_dir(PROJECT_DIR / "checkpoints")
    results_dir = ensure_dir(PROJECT_DIR / "results")
    suffix = f"_{args.tag}" if args.tag else ""
    last_path = ckpt_dir / f"last_model{suffix}.pt"
    best_path = ckpt_dir / f"best_model{suffix}.pt"
    log_path = results_dir / f"train_log{suffix}.json"

    history: list[dict] = []
    start_epoch = 1
    best_val = float("inf")
    best_epoch = 0
    best_val_psnr = 0.0
    total_train_seconds = 0.0

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume requested but {last_path} does not exist")
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt["best_val_loss"])
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_val_psnr = float(ckpt.get("best_val_psnr", 0.0))
        history = list(ckpt.get("history", []))
        total_train_seconds = float(ckpt.get("total_train_seconds", 0.0))
        print(f"[train] resumed at epoch {start_epoch}, best val={best_val:.6f}")
    else:
        if log_path.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            log_path.rename(results_dir / f"train_log.{stamp}{suffix}.json")

    config_record = {
        "model": cfg["model"],
        "train": tcfg,
        "param_count": n_params,
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_npz": str(npz_path.relative_to(PROJECT_DIR)),
        "train_images": int(len(x_train)),
        "val_images": int(len(x_val)),
        "val_subset_used_per_epoch": int(tcfg["val_subset"]),
    }
    with open(results_dir / f"train_config{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(config_record, f, ensure_ascii=False, indent=2)

    raw_model = model  # keep a handle for saving / eager evaluation
    if tcfg.get("compile") and device.type in ("mps", "cuda"):
        print("[train] torch.compile enabled")
        model = torch.compile(raw_model)

    def save_payload(epoch: int, val_loss: float, val_psnr: float, include_opt: bool) -> dict:
        payload = {
            "model_state": raw_model.state_dict(),
            "model_config": cfg["model"],
            "train_config": tcfg,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "best_val_psnr": best_val_psnr,
            "val_loss": val_loss,
            "val_psnr": val_psnr,
            "history": history,
            "param_count": n_params,
            "device": str(device),
            "torch_version": torch.__version__,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_train_seconds": total_train_seconds,
            "data_npz": str(npz_path.relative_to(PROJECT_DIR)),
        }
        if include_opt:
            payload["optimizer_state"] = optimizer.state_dict()
        return payload

    batch_size = int(tcfg["batch_size"])
    eval_batch = int(cfg["eval"]["batch_size"])
    epochs = int(tcfg["epochs"])
    steps_per_epoch = len(x_train) // batch_size
    print(
        f"[train] epochs={epochs} batch={batch_size} steps/epoch={steps_per_epoch} "
        f"loss={tcfg['loss']} lr={tcfg['learning_rate']} wd={tcfg['weight_decay']}"
    )

    run_t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        lr = make_lr(
            epoch,
            epochs,
            float(tcfg["learning_rate"]),
            float(tcfg["min_learning_rate"]),
            int(tcfg["warmup_epochs"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        epoch_t0 = time.time()
        cpu_t0 = resource.getrusage(resource.RUSAGE_SELF)
        perm = torch.randperm(len(x_train))
        running = torch.zeros((), device=device)
        seen = 0
        model.train()
        steps_this_epoch = steps_per_epoch
        if args.max_steps is not None:
            steps_this_epoch = min(steps_this_epoch, int(args.max_steps))
        for step, start in enumerate(range(0, steps_this_epoch * batch_size, batch_size), 1):
            idx = perm[start : start + batch_size]
            xb, yb = to_batch(x_train, y_train, idx, device)
            if tcfg.get("random_flip", True):
                flip = torch.rand(len(xb), device=device) < 0.5
                mask = flip.view(-1, 1, 1, 1)
                xb = torch.where(mask, xb.flip(3), xb)
                yb = torch.where(mask, yb.flip(3), yb)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            if float(tcfg["grad_clip"]) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            optimizer.step()
            running += loss.detach() * len(xb)
            seen += len(xb)
            step_sleep = float(tcfg.get("step_sleep_seconds", 0.0))
            if step_sleep > 0:
                # Deliberate idle gap: keeps the GPU duty cycle moderate so the
                # machine stays responsive while training runs in the background.
                time.sleep(step_sleep)
            if step % 100 == 0 or step == steps_this_epoch:
                # .item() synchronises the MPS queue; do it once per 100 steps.
                print(
                    f"  epoch {epoch:02d} step {step:4d}/{steps_this_epoch} "
                    f"loss={float(running.item()) / seen:.6f} lr={lr:.2e}",
                    flush=True,
                )
        train_seconds = time.time() - epoch_t0
        train_loss = float(running.item()) / max(seen, 1)

        val_t0 = time.time()
        val_loss, val_psnr = validate(
            raw_model,
            x_val,
            y_val,
            criterion,
            device,
            eval_batch,
            max_images=int(tcfg["val_subset"]),
        )
        val_seconds = time.time() - val_t0
        epoch_seconds = time.time() - epoch_t0
        total_train_seconds += train_seconds
        mem = mps_memory()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_psnr": val_psnr,
            "learning_rate": lr,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "images_per_second": seen / max(train_seconds, 1e-9),
            "cpu_percent": cpu_percent(cpu_t0, epoch_seconds),
            "rss_bytes": rss_bytes(),
            "device": str(device),
            **mem,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        history.append(row)
        improved = val_loss < best_val - 1e-9
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_val_psnr = val_psnr
            torch.save(save_payload(epoch, val_loss, val_psnr, include_opt=False), best_path)
            print(
                f"[train] new best epoch {epoch}: val={val_loss:.6f} "
                f"PSNR={val_psnr:.3f} dB -> {best_path.name}"
            )
        torch.save(save_payload(epoch, val_loss, val_psnr, include_opt=True), last_path)

        log = {
            "model_config": cfg["model"],
            "train_config": tcfg,
            "param_count": n_params,
            "device": str(device),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "best_val_psnr": best_val_psnr,
            "total_train_seconds": total_train_seconds,
            "history": history,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

        print(
            f"[epoch {epoch:02d}/{epochs}] train={train_loss:.6f} val={val_loss:.6f} "
            f"valPSNR={val_psnr:.3f}dB lr={lr:.2e} "
            f"time={format_seconds(epoch_seconds)} ({seen / max(train_seconds, 1e-9):.0f} img/s) "
            f"cpu={row['cpu_percent']:.0f}% "
            + (f"mps={mem['mps_driver_bytes'] / 1e9:.2f}GB" if mem else "")
        )

    print(
        f"[train] done in {format_seconds(time.time() - run_t0)}; "
        f"best epoch={best_epoch} val_loss={best_val:.6f} PSNR={best_val_psnr:.3f} dB"
    )
    print(f"[train] best checkpoint: {best_path} ({human_bytes(best_path.stat().st_size)})")


if __name__ == "__main__":
    main()
