"""Evaluate the trained transformer on the untouched 10,000-image test split.

Produces:
- overall and per-class MAE / MSE / PSNR / SSIM for the transformer and a
  bicubic 2x baseline;
- per-image metrics CSV, uint8 prediction archive, and analysis JSON;
- qualitative grids (random / best / worst / wins / losses), per-class delta,
  PSNR scatter, delta histogram and the training curve;
- inference timing (batched throughput and single-image latency);
- a model card.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (
    PROJECT_DIR,
    bicubic_upsample,
    ensure_dir,
    format_seconds,
    human_bytes,
    load_checkpoint,
    load_config,
    pick_device,
    resolve_project_path,
    sha256_file,
)
from metrics import compute_metrics, summarize

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})


def load_class_names() -> list[dict]:
    path = PROJECT_DIR / "data" / "class_names.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_uint8(images: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(images * 255.0), 0, 255).astype(np.uint8)


def make_grid(
    lr: np.ndarray,
    bicubic: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    rows: list[dict],
    out_path: Path,
    suptitle: str,
) -> None:
    """4-column qualitative comparison; lr is displayed with 2x nearest."""
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(7.0, 1.8 * n + 0.6))
    if n == 1:
        axes = np.asarray([axes])
    columns = ["LR 32x32 (x2 nearest)", "Bicubic 64x64", "Transformer 64x64", "Ground truth 64x64"]
    for r, row in enumerate(rows):
        idx = row["index"]
        lr_up = np.repeat(np.repeat(lr[idx], 2, axis=0), 2, axis=1)
        for c, img in enumerate([lr_up, bicubic[idx], pred[idx], gt[idx]]):
            ax = axes[r, c]
            ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(columns[c], fontsize=8)
        axes[r, 0].set_ylabel(
            f"#{idx}\n{row['class']}\n{row['model_psnr']:.2f}/{row['baseline_psnr']:.2f} dB",
            fontsize=6.5,
        )
    fig.suptitle(suptitle, fontsize=10, y=0.999)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_curve(log_path: Path, out_path: Path) -> None:
    if not log_path.exists():
        return
    with open(log_path, "r", encoding="utf-8") as f:
        log = json.load(f)
    history = log.get("history", [])
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    train = [h["train_loss"] for h in history]
    val = [h["val_loss"] for h in history]
    psnr = [h["val_psnr"] for h in history]
    lr = [h["learning_rate"] for h in history]
    best_epoch = int(log.get("best_epoch", 0))
    loss_name = str(log.get("train_config", {}).get("loss", "mse")).upper()

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    axes[0].plot(epochs, train, label=f"train {loss_name}", linewidth=1.5)
    axes[0].plot(epochs, val, label=f"val {loss_name}", linewidth=1.5)
    axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (log)")
    axes[0].set_title("Training / validation loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].plot(epochs, psnr, color="tab:green", linewidth=1.6)
    axes[1].axvline(best_epoch, color="gray", linestyle="--", linewidth=0.8,
                    label=f"best epoch {best_epoch}")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Validation PSNR (2k subset)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    axes[2].plot(epochs, lr, color="tab:red", linewidth=1.5)
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("learning rate")
    axes[2].set_title("Learning rate schedule")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_class_delta(per_class: dict[int, dict], out_path: Path, top_k: int = 12) -> None:
    rows = [r for r in per_class.values() if r["count"] > 0]
    rows.sort(key=lambda r: r["delta_psnr"])
    chosen = rows[:top_k] + rows[-top_k:]
    names = [f"{r['name']} ({r['label']})" for r in chosen]
    deltas = [r["delta_psnr"] for r in chosen]
    colors = ["tab:red" if d < 0 else "tab:green" for d in deltas]
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    ax.barh(range(len(chosen)), deltas, color=colors, alpha=0.85)
    ax.set_yticks(range(len(chosen)), names, fontsize=6.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("mean per-image PSNR difference: transformer - bicubic (dB)")
    ax.set_title(f"Per-class delta PSNR (worst {top_k} / best {top_k} of 200 classes)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_scatter(model_psnr: np.ndarray, base_psnr: np.ndarray, out_path: Path) -> None:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(model_psnr), size=min(3000, len(model_psnr)), replace=False)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.scatter(base_psnr[idx], model_psnr[idx], s=4, alpha=0.25, edgecolors="none")
    lo = float(min(base_psnr.min(), model_psnr.min()))
    hi = float(max(base_psnr.max(), model_psnr.max()))
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8, linestyle="--", label="y = x")
    ax.set_xlabel("bicubic PSNR (dB)")
    ax.set_ylabel("transformer PSNR (dB)")
    ax.set_title("Per-image PSNR: transformer vs bicubic")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_delta_hist(delta: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.hist(delta, bins=80, color="tab:blue", alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(float(delta.mean()), color="tab:red", linewidth=1.0,
               label=f"mean {delta.mean():+.3f} dB")
    ax.set_xlabel("transformer - bicubic PSNR (dB)")
    ax.set_ylabel("images")
    ax.set_title("Per-image PSNR difference distribution")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def texture_quartiles(gt: np.ndarray, model_psnr: np.ndarray, base_psnr: np.ndarray) -> list[dict]:
    """Group images by mean absolute gradient of the ground truth."""
    grad = np.abs(np.diff(gt, axis=1)).mean(axis=(1, 2, 3)) + np.abs(
        np.diff(gt, axis=2)
    ).mean(axis=(1, 2, 3))
    order = np.argsort(grad)
    chunks = np.array_split(order, 4)
    labels = ["Q1 smoothest", "Q2", "Q3", "Q4 most textured"]
    out = []
    for name, idx in zip(labels, chunks):
        out.append(
            {
                "group": name,
                "count": int(len(idx)),
                "mean_gradient": float(grad[idx].mean()),
                "model_psnr": float(model_psnr[idx].mean()),
                "bicubic_psnr": float(base_psnr[idx].mean()),
                "delta_psnr": float((model_psnr[idx] - base_psnr[idx]).mean()),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_DIR / "config.json"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N images")
    args = parser.parse_args()

    cfg = load_config(args.config)
    npz_path = resolve_project_path(cfg["data"]["output_npz"])
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path} not found; run generate_data.py first")

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else PROJECT_DIR / "checkpoints" / "best_model.pt"
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found; run train.py first")

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(ckpt_path, device)
    n_params = int(ckpt.get("param_count", sum(p.numel() for p in model.parameters())))
    print(
        f"[eval] checkpoint={ckpt_path.name} epoch={ckpt.get('epoch')} "
        f"params={n_params:,} device={device}"
    )

    data = np.load(npz_path)
    X = data[f"X_{args.split}"]
    Y = data[f"Y_{args.split}"]
    labels = data[f"label_{args.split}"]
    source_ids = data[f"source_id_{args.split}"]
    if args.limit:
        X, Y, labels, source_ids = X[: args.limit], Y[: args.limit], labels[: args.limit], source_ids[: args.limit]
    n = len(X)
    print(f"[eval] split={args.split} images={n:,}")

    class_names = load_class_names()
    names = [r["name"] for r in class_names] if class_names else [str(i) for i in range(200)]

    batch_size = int(cfg["eval"]["batch_size"])
    pred_u8 = np.empty((n, 64, 64, 3), dtype=np.uint8)
    base_u8 = np.empty((n, 64, 64, 3), dtype=np.uint8)
    per_model = {"mae": [], "mse": [], "psnr": [], "ssim": []}
    per_base = {"mae": [], "mse": [], "psnr": [], "ssim": []}

    infer_seconds = 0.0
    if device.type == "mps":
        torch.mps.synchronize()
    t_all = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = (
            torch.from_numpy(X[start:end].reshape(-1, 32, 32, 3))
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
        )
        y = Y[start:end].reshape(-1, 64, 64, 3).astype(np.float32) / 255.0
        xb = x.to(device)
        t0 = time.time()
        with torch.inference_mode():
            pred = model(xb).float().cpu()
        if device.type == "mps":
            torch.mps.synchronize()
        infer_seconds += time.time() - t0
        baseline = bicubic_upsample(x)  # CPU is fine and keeps GPU free
        pred_np = pred.numpy().transpose(0, 2, 3, 1)
        base_np = baseline.numpy().transpose(0, 2, 3, 1)
        pred_u8[start:end] = to_uint8(pred_np)
        base_u8[start:end] = to_uint8(base_np)
        mm = compute_metrics(pred_np, y)
        mb = compute_metrics(base_np, y)
        for key in per_model:
            per_model[key].append(mm[f"per_image_{key}"])
            per_base[key].append(mb[f"per_image_{key}"])
        if (start // batch_size) % 10 == 0:
            print(f"  {end:5d}/{n} images ...", flush=True)
    wall_seconds = time.time() - t_all
    for key in per_model:
        per_model[key] = np.concatenate(per_model[key])
        per_base[key] = np.concatenate(per_base[key])

    def aggregate(per: dict) -> dict:
        mse = float(np.mean(per["mse"]))
        return {
            "mae": float(np.mean(per["mae"])),
            "mse": mse,
            "psnr": float(np.mean(per["psnr"])),
            "psnr_global": float(10.0 * np.log10(1.0 / max(mse, 1e-12))),
            "ssim": float(np.mean(per["ssim"])),
        }

    model_metrics = aggregate(per_model)
    base_metrics = aggregate(per_base)
    print("[eval] transformer: " + summarize(model_metrics))
    print("[eval] bicubic:     " + summarize(base_metrics))

    delta_psnr = per_model["psnr"] - per_base["psnr"]
    delta_ssim = per_model["ssim"] - per_base["ssim"]
    win_psnr = float((delta_psnr > 0).mean())
    win_ssim = float((delta_ssim > 0).mean())

    # Per-class statistics (all 200 classes present in the official valid set).
    per_class: dict[int, dict] = {}
    for label in range(200):
        mask = labels == label
        if not mask.any():
            continue
        per_class[int(label)] = {
            "label": int(label),
            "name": names[label] if label < len(names) else str(label),
            "count": int(mask.sum()),
            "model": {k: float(per_model[k][mask].mean()) for k in ("mae", "mse", "psnr", "ssim")},
            "bicubic": {k: float(per_base[k][mask].mean()) for k in ("mae", "mse", "psnr", "ssim")},
            "delta_psnr": float(delta_psnr[mask].mean()),
            "delta_ssim": float(delta_ssim[mask].mean()),
        }

    # Visual rows
    rng = np.random.default_rng(int(cfg["eval"]["seed"]))
    groups = {
        "random": rng.choice(n, size=min(8, n), replace=False),
        "best": np.argsort(per_model["psnr"])[-8:][::-1],
        "worst": np.argsort(per_model["psnr"])[:8],
        "model_wins": np.argsort(delta_psnr)[-8:][::-1],
        "baseline_wins": np.argsort(delta_psnr)[:8],
    }

    def rows_for(indices: np.ndarray) -> list[dict]:
        rows = []
        for i in indices:
            label = int(labels[i])
            rows.append(
                {
                    "index": int(i),
                    "source_id": str(source_ids[i]),
                    "label": label,
                    "class": names[label] if label < len(names) else str(label),
                    "model_psnr": float(per_model["psnr"][i]),
                    "baseline_psnr": float(per_base["psnr"][i]),
                    "model_ssim": float(per_model["ssim"][i]),
                    "baseline_ssim": float(per_base["ssim"][i]),
                }
            )
        return rows

    lr_images = X.reshape(-1, 32, 32, 3).astype(np.float32) / 255.0
    gt_images = Y.reshape(-1, 64, 64, 3).astype(np.float32) / 255.0
    pred_f = pred_u8.astype(np.float32) / 255.0
    base_f = base_u8.astype(np.float32) / 255.0

    results_dir = ensure_dir(PROJECT_DIR / "results")
    figures_dir = ensure_dir(results_dir / "figures")
    samples_dir = ensure_dir(results_dir / "samples")

    # Per-image CSV
    csv_path = results_dir / f"{args.split}_per_image_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "source_id",
                "label",
                "class",
                "model_mae",
                "model_mse",
                "model_psnr",
                "model_ssim",
                "bicubic_mae",
                "bicubic_mse",
                "bicubic_psnr",
                "bicubic_ssim",
                "delta_psnr",
                "delta_ssim",
            ]
        )
        for i in range(n):
            label = int(labels[i])
            writer.writerow(
                [
                    i,
                    str(source_ids[i]),
                    label,
                    names[label] if label < len(names) else str(label),
                    f"{per_model['mae'][i]:.8f}",
                    f"{per_model['mse'][i]:.8f}",
                    f"{per_model['psnr'][i]:.6f}",
                    f"{per_model['ssim'][i]:.6f}",
                    f"{per_base['mae'][i]:.8f}",
                    f"{per_base['mse'][i]:.8f}",
                    f"{per_base['psnr'][i]:.6f}",
                    f"{per_base['ssim'][i]:.6f}",
                    f"{delta_psnr[i]:.6f}",
                    f"{delta_ssim[i]:.6f}",
                ]
            )

    predictions_path = results_dir / f"{args.split}_predictions.npz"
    np.savez(
        predictions_path,
        pred_u8=pred_u8,
        bicubic_u8=base_u8,
        label=labels,
        source_id=source_ids,
    )

    # Figures
    for name, indices in groups.items():
        title = {
            "random": "Random test examples",
            "best": "Best transformer PSNR",
            "worst": "Worst transformer PSNR",
            "model_wins": "Largest gain over bicubic",
            "baseline_wins": "Largest gap to bicubic",
        }[name]
        make_grid(
            lr_images, base_f, pred_f, gt_images,
            rows_for(indices),
            figures_dir / f"test_{name}.png",
            title,
        )
    plot_training_curve(results_dir / "train_log.json", figures_dir / "training_curve.png")
    plot_class_delta(per_class, figures_dir / "per_class_delta.png")
    plot_scatter(per_model["psnr"], per_base["psnr"], figures_dir / "psnr_scatter.png")
    plot_delta_hist(delta_psnr, figures_dir / "delta_hist.png")

    # Single-image latency (batch = 1, MPS) and batched throughput.
    latency = {}
    if device.type == "mps":
        torch.mps.synchronize()
    sample = (
        torch.from_numpy(X[:1].reshape(-1, 32, 32, 3))
        .permute(0, 3, 1, 2)
        .float()
        .div_(255.0)
        .to(device)
    )
    with torch.inference_mode():
        for _ in range(10):
            model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        repeats = 50
        for _ in range(repeats):
            model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        latency["single_image_ms"] = (time.time() - t0) / repeats * 1000.0
    latency["batched_ms_per_image"] = infer_seconds / n * 1000.0
    latency["batched_images_per_second"] = n / max(infer_seconds, 1e-9)
    latency["evaluation_wall_seconds"] = wall_seconds
    latency["batch_size"] = batch_size
    latency["device"] = str(device)

    quartiles = texture_quartiles(gt_images, per_model["psnr"], per_base["psnr"])

    def grad_energy(images: np.ndarray, limit: int = 2000) -> float:
        sub = images[:limit]
        return float(
            np.abs(np.diff(sub, axis=1)).mean() + np.abs(np.diff(sub, axis=2)).mean()
        )

    sharpness = {
        "measured_on_images": int(min(2000, n)),
        "gt_mean_abs_gradient": grad_energy(gt_images),
        "model_mean_abs_gradient": grad_energy(pred_f),
        "bicubic_mean_abs_gradient": grad_energy(base_f),
    }
    sharpness["model_over_gt"] = (
        sharpness["model_mean_abs_gradient"] / sharpness["gt_mean_abs_gradient"]
    )
    sharpness["bicubic_over_gt"] = (
        sharpness["bicubic_mean_abs_gradient"] / sharpness["gt_mean_abs_gradient"]
    )
    color_stats = {
        "gt_mean_rgb": [float(v) for v in gt_images.mean(axis=(0, 1, 2))],
        "model_mean_rgb": [float(v) for v in pred_f.mean(axis=(0, 1, 2))],
        "bicubic_mean_rgb": [float(v) for v in base_f.mean(axis=(0, 1, 2))],
    }

    top_classes = sorted(per_class.values(), key=lambda r: r["model"]["psnr"], reverse=True)[:10]
    bottom_classes = sorted(per_class.values(), key=lambda r: r["model"]["psnr"])[:10]
    best_delta = sorted(per_class.values(), key=lambda r: r["delta_psnr"], reverse=True)[:10]
    worst_delta = sorted(per_class.values(), key=lambda r: r["delta_psnr"])[:10]

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "num_images": n,
        "checkpoint": {
            "path": str(ckpt_path.relative_to(PROJECT_DIR)) if ckpt_path.is_relative_to(PROJECT_DIR) else str(ckpt_path),
            "file_size_bytes": int(ckpt_path.stat().st_size),
            "file_size_human": human_bytes(ckpt_path.stat().st_size),
            "sha256": sha256_file(ckpt_path),
            "epoch": int(ckpt.get("epoch", 0)),
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "best_val_loss": float(ckpt.get("best_val_loss", float("nan"))),
            "param_count": n_params,
        },
        "model": model_metrics,
        "bicubic": base_metrics,
        "delta": {
            "psnr": model_metrics["psnr"] - base_metrics["psnr"],
            "ssim": model_metrics["ssim"] - base_metrics["ssim"],
            "mae": model_metrics["mae"] - base_metrics["mae"],
            "mse": model_metrics["mse"] - base_metrics["mse"],
            "per_image_psnr_mean": float(delta_psnr.mean()),
            "per_image_psnr_median": float(np.median(delta_psnr)),
            "per_image_psnr_std": float(delta_psnr.std()),
        },
        "win_rates": {
            "psnr": win_psnr,
            "ssim": win_ssim,
            "psnr_images": int((delta_psnr > 0).sum()),
            "ssim_images": int((delta_ssim > 0).sum()),
        },
        "timing": latency,
        "texture_quartiles": quartiles,
        "sharpness": sharpness,
        "color_stats": color_stats,
        "per_class": {str(k): v for k, v in per_class.items()},
        "classes_best_absolute_psnr": [
            {"label": r["label"], "name": r["name"], "psnr": r["model"]["psnr"],
             "bicubic_psnr": r["bicubic"]["psnr"], "delta_psnr": r["delta_psnr"]}
            for r in top_classes
        ],
        "classes_worst_absolute_psnr": [
            {"label": r["label"], "name": r["name"], "psnr": r["model"]["psnr"],
             "bicubic_psnr": r["bicubic"]["psnr"], "delta_psnr": r["delta_psnr"]}
            for r in bottom_classes
        ],
        "classes_best_delta": [
            {"label": r["label"], "name": r["name"], "psnr": r["model"]["psnr"],
             "bicubic_psnr": r["bicubic"]["psnr"], "delta_psnr": r["delta_psnr"]}
            for r in best_delta
        ],
        "classes_worst_delta": [
            {"label": r["label"], "name": r["name"], "psnr": r["model"]["psnr"],
             "bicubic_psnr": r["bicubic"]["psnr"], "delta_psnr": r["delta_psnr"]}
            for r in worst_delta
        ],
        "groups": {name: rows_for(indices) for name, indices in groups.items()},
        "environment": {
            "device": str(device),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "artifacts": {
            "per_image_csv": str(csv_path.relative_to(PROJECT_DIR)),
            "predictions": str(predictions_path.relative_to(PROJECT_DIR)),
            "figures_dir": str(figures_dir.relative_to(PROJECT_DIR)),
        },
    }
    metrics_path = results_dir / f"{args.split}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    model_card = {
        "name": "PatchTransformer-SR 32->64 (lightweight)",
        "version": "stage2-v1",
        "architecture": "patch embedding -> learnable 2D position -> 6-layer pre-LN transformer encoder -> linear patch head -> sigmoid",
        "input": "32x32 RGB, [0,1], 64 tokens of 4x4 patches (48-D)",
        "output": "64x64 RGB, [0,1], 64 tokens of 8x8 patches (192-D), one-shot prediction",
        "parameters": n_params,
        "checkpoint": summary["checkpoint"],
        "training_data": "Tiny ImageNet, 90k train / 10k val (from official train), 10k official valid test",
        "metrics": {
            "test_model": model_metrics,
            "test_bicubic": base_metrics,
            "win_rate_psnr": win_psnr,
            "win_rate_ssim": win_ssim,
        },
        "timing": latency,
        "limitations": [
            "Trained only on 64x64 Tiny ImageNet photographs; domain shift on faces, text, screenshots and large images is untested.",
            "Supervision is pixel MSE; no perceptual/adversarial loss, so output tends to be smooth.",
            "The model is a pure patch transformer without convolution or residual-to-bicubic skip connections.",
            "64x64 is a low resolution; conclusions may not transfer to 2x/4x SR at 256px+.",
        ],
        "license_note": "Research/educational use only; Tiny ImageNet is derived from ImageNet and is not cleared for commercial use.",
    }
    with open(results_dir / "model_card.json", "w", encoding="utf-8") as f:
        json.dump(model_card, f, ensure_ascii=False, indent=2)

    print("[eval] timing: " + json.dumps(latency))
    print("[eval] wrote " + str(metrics_path))
    print("[eval] wrote " + str(predictions_path))
    print(f"[eval] total wall time {format_seconds(wall_seconds)}")


if __name__ == "__main__":
    main()
