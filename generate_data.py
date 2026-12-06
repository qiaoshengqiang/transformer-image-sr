"""Build paired 32x32 -> 64x64 data from native 64x64 Tiny ImageNet images.

Why not CIFAR-10?
-----------------
The stage-1 experiment used CIFAR-10, whose images are natively 32x32.  This
stage needs genuine 64x64 high-resolution labels; upscaling CIFAR-10 would make
the "HR" target a resampled copy of the input and invalidate the experiment.
Tiny ImageNet provides real photographs at a native 64x64 resolution, so it is
used here while keeping the stage-1 conventions (area downsampling, RGB
[0,1] normalization, split-before-derive, provenance index).

Pipeline
--------
1. verify the two parquet shards are present (download_data.py);
2. split the 100,000 official train images into 90,000 train / 10,000 val;
3. keep the official 10,000 valid images as the untouched test split;
4. downsample every 64x64 image to 32x32 with exact 2x2 area averaging;
5. store uint8 LR (3072-D) / HR (12288-D) pairs plus labels and source ids;
6. write a dataset index with provenance, split mapping and checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from common import (
    PROJECT_DIR,
    ensure_dir,
    format_seconds,
    load_config,
    resolve_project_path,
    set_seed,
)

TRAIN_PARQUET = "train-00000-of-00001-1359597a978bc4fa.parquet"
VALID_PARQUET = "valid-00000-of-00001-70d52db3c749a935.parquet"


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def detect_columns(path: Path) -> tuple[str, str]:
    schema = pq.read_schema(path)
    names = list(schema.names)
    image_col = next((n for n in names if n in ("image", "img")), None)
    label_col = next((n for n in names if n in ("label", "labels")), None)
    if image_col is None:
        raise KeyError(f"no image column in {names}")
    if label_col is None:
        raise KeyError(f"no label column in {names}")
    return image_col, label_col


def read_split(path: Path, hr_size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decode a parquet shard into (N,hr,hr,3) uint8 and int64 labels."""
    image_col, label_col = detect_columns(path)
    table = pq.read_table(path, columns=[image_col, label_col])
    images = table.column(image_col).to_pylist()
    labels = np.asarray(table.column(label_col).to_numpy(), dtype=np.int64)
    n = len(images)
    out = np.empty((n, hr_size, hr_size, 3), dtype=np.uint8)
    resized = 0
    for i, record in enumerate(images):
        payload = record["bytes"] if isinstance(record, dict) else record
        if payload is None:
            raise ValueError(f"missing image bytes at row {i} of {path}")
        with Image.open(io.BytesIO(payload)) as img:
            rgb = img.convert("RGB")
            if rgb.size != (hr_size, hr_size):
                rgb = rgb.resize((hr_size, hr_size), Image.LANCZOS)
                resized += 1
            out[i] = np.asarray(rgb, dtype=np.uint8)
    info = {"rows": n, "resized_to_hr_size": resized, "image_column": image_col}
    return out, labels, info


def downsample_area(images_hr: np.ndarray, factor: int = 2) -> np.ndarray:
    """Exact area downsampling by an integer factor, rounded to uint8."""
    n, h, w, c = images_hr.shape
    if h % factor or w % factor:
        raise ValueError(f"{h}x{w} is not divisible by factor {factor}")
    blocks = images_hr.reshape(n, h // factor, factor, w // factor, factor, c)
    means = blocks.astype(np.float32).mean(axis=(2, 4))
    return np.floor(means + 0.5).astype(np.uint8)


def describe_split(name: str, images: np.ndarray, labels: np.ndarray) -> dict:
    counts = np.bincount(labels, minlength=int(labels.max()) + 1)
    print(f"[data] {name:5s}: {len(images):6d} images, shape {images.shape[1:]}")
    print(
        f"       labels: {len(counts)} classes, min={counts.min()}, "
        f"max={counts.max()}, mean={counts.mean():.1f}"
    )
    return {
        "num_images": int(len(images)),
        "shape": list(images.shape[1:]),
        "num_classes": int(len(counts)),
        "min_class_count": int(counts.min()),
        "max_class_count": int(counts.max()),
    }


def save_preview(hr: np.ndarray, lr: np.ndarray, out_path: Path, n: int = 6) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lr_up = np.repeat(np.repeat(lr[:n], 2, axis=1), 2, axis=2)
    fig, axes = plt.subplots(n, 3, figsize=(5.1, 1.7 * n))
    for i in range(n):
        axes[i, 0].imshow(lr_up[i], interpolation="nearest")
        axes[i, 1].imshow(hr[i], interpolation="nearest")
        axes[i, 2].imshow(hr[i], interpolation="nearest")
        axes[i, 0].set_ylabel(f"#{i}", fontsize=7)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("LR 32x32 (nearest)", fontsize=8)
    axes[0, 1].set_title("HR 64x64 (native)", fontsize=8)
    axes[0, 2].set_title("HR (bicubic view)", fontsize=8)
    fig.suptitle("Dataset pairs: exact 2x2 area downsample from native 64x64", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_DIR / "config.json"))
    parser.add_argument("--force", action="store_true", help="regenerate existing npz")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    raw_dir = resolve_project_path(dcfg["raw_dir"])
    train_pq = raw_dir / "train" / TRAIN_PARQUET
    valid_pq = raw_dir / "valid" / VALID_PARQUET
    for p in (train_pq, valid_pq):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run download_data.py first")

    out_path = resolve_project_path(dcfg["output_npz"])
    index_path = resolve_project_path(dcfg["index_json"])
    if out_path.exists() and not args.force:
        print(f"[data] {out_path} already exists, use --force to regenerate")
        return

    hr_size = int(dcfg["hr_size"])
    lr_size = int(dcfg["lr_size"])
    factor = hr_size // lr_size
    if hr_size != lr_size * factor:
        raise ValueError("hr_size must be an integer multiple of lr_size")

    t0 = time.time()
    print("[data] decoding Tiny ImageNet parquet shards ...")
    train_images, train_labels, train_info = read_split(train_pq, hr_size)
    valid_images, valid_labels, valid_info = read_split(valid_pq, hr_size)
    print(f"[data] decoded train={train_images.shape} valid={valid_images.shape}")
    if len(train_images) != 100_000 or len(valid_images) != 10_000:
        raise ValueError(
            f"unexpected counts train={len(train_images)} valid={len(valid_images)}"
        )

    seed = int(dcfg["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_images))
    n_train = int(dcfg["train_size"])
    n_val = int(dcfg["val_size"])
    if n_train + n_val != len(train_images):
        raise ValueError("train_size + val_size must equal 100,000 official train images")
    if len(valid_images) != int(dcfg["test_size"]):
        raise ValueError(f"expected test_size={dcfg['test_size']}, got {len(valid_images)}")

    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    test_idx = np.arange(len(valid_images), dtype=np.int64)
    if set(train_idx) & set(val_idx):
        raise AssertionError("train/val index overlap")

    split_hr = {
        "train": train_images[train_idx],
        "val": train_images[val_idx],
        "test": valid_images,
    }
    split_labels = {
        "train": train_labels[train_idx],
        "val": train_labels[val_idx],
        "test": valid_labels,
    }
    split_source_index = {"train": train_idx, "val": val_idx, "test": test_idx}
    split_ids = {
        "train": [f"train:{i:06d}" for i in train_idx],
        "val": [f"train:{i:06d}" for i in val_idx],
        "test": [f"valid:{i:06d}" for i in test_idx],
    }

    arrays: dict[str, np.ndarray] = {}
    split_records = []
    for split in ("train", "val", "test"):
        hr = split_hr[split]
        lr = downsample_area(hr, factor=factor)
        arrays[f"X_{split}"] = lr.reshape(len(lr), -1)
        arrays[f"Y_{split}"] = hr.reshape(len(hr), -1)
        arrays[f"label_{split}"] = split_labels[split].astype(np.uint8)
        arrays[f"source_index_{split}"] = split_source_index[split].astype(np.int64)
        arrays[f"source_id_{split}"] = np.asarray(split_ids[split])
        rec = describe_split(split, hr, split_labels[split])
        rec["source"] = "official train" if split != "test" else "official valid"
        rec["input_shape"] = [lr_size, lr_size, 3]
        rec["input_dim"] = int(lr_size * lr_size * 3)
        rec["target_dim"] = int(hr_size * hr_size * 3)
        split_records.append(rec)

    # ---- integrity checks -------------------------------------------------
    print("[data] running integrity checks ...")
    for split in ("train", "val", "test"):
        x = arrays[f"X_{split}"].reshape(-1, lr_size, lr_size, 3)
        y = arrays[f"Y_{split}"].reshape(-1, hr_size, hr_size, 3)
        redo = downsample_area(y, factor=factor)
        if not np.array_equal(x, redo):
            raise AssertionError(f"{split}: stored LR does not match area downsample")
        if x.dtype != np.uint8 or y.dtype != np.uint8:
            raise AssertionError("pixel arrays must be uint8")
    assert len(np.unique(train_idx)) == len(train_idx)
    assert len(set(train_idx) | set(val_idx)) == 100_000
    assert not set(train_idx) & set(val_idx)

    # Compare exact block mean with PIL's BOX filter on a few samples.
    pil_diffs = []
    for i in range(min(100, len(valid_images))):
        pil = np.asarray(
            Image.fromarray(valid_images[i]).resize(
                (lr_size, lr_size), Image.Resampling.BOX
            ),
            dtype=np.int16,
        )
        exact = arrays["X_test"].reshape(-1, lr_size, lr_size, 3)[i].astype(np.int16)
        pil_diffs.append(int(np.abs(pil - exact).max()))
    pil_diff_max = max(pil_diffs)

    # ---- write ------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[data] writing {out_path} ...")
    np.savez(out_path, **arrays)
    npz_size = out_path.stat().st_size
    npz_sha = sha256sum(out_path)
    print(f"[data] npz: {npz_size / 1e9:.2f} GB, sha256={npz_sha}")

    preview_path = PROJECT_DIR / "results" / "figures" / "data_pairs.png"
    save_preview(split_hr["test"].astype(np.float32) / 255.0,
                 arrays["X_test"].reshape(-1, lr_size, lr_size, 3)[:6].astype(np.float32) / 255.0,
                 preview_path)

    index = {
        "dataset": "Tiny ImageNet",
        "purpose": "paired 32x32 RGB input -> native 64x64 RGB target for transformer SR",
        "source": {
            "name": "Tiny ImageNet (cs231n version, derived from ImageNet-1k)",
            "dataset_url": "https://huggingface.co/datasets/zh-plus/tiny-imagenet",
            "mirror_used": "https://hf-mirror.com/datasets/zh-plus/tiny-imagenet",
            "original_homepage": "https://cs231n.stanford.edu/tiny-imagenet-200.zip",
            "native_resolution": "64x64 RGB JPEG",
            "counts": {"train": 100000, "valid": 10000, "classes": 200},
            "license_note": (
                "Tiny ImageNet images are derived from ImageNet. ImageNet terms permit "
                "research and non-commercial use; review the ImageNet license before any "
                "commercial deployment. This project uses the data for research only."
            ),
            "citation": (
                "Le, Y. and Yang, X. Tiny ImageNet Visual Recognition Challenge; "
                "Deng, J. et al. ImageNet: A Large-Scale Hierarchical Image Database, CVPR 2009."
            ),
            "why_not_cifar10": (
                "CIFAR-10 images are natively 32x32. Using them for a 32->64 task would "
                "require inventing 64x64 'ground truth' by upsampling, which is not a real "
                "high-resolution label. The stage-1 CIFAR-10 data was inspected and rejected "
                "for this reason; Tiny ImageNet supplies native 64x64 photographs."
            ),
            "files": {
                TRAIN_PARQUET: {
                    "size_bytes": train_pq.stat().st_size,
                    "sha256": sha256sum(train_pq),
                    "split": "official train",
                },
                VALID_PARQUET: {
                    "size_bytes": valid_pq.stat().st_size,
                    "sha256": sha256sum(valid_pq),
                    "split": "official valid",
                },
            },
            "decode_info": {"train": train_info, "valid": valid_info},
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_policy": (
            "Permutation of the 100,000 official train images with numpy default_rng(seed=42): "
            "first 90,000 -> train, last 10,000 -> val. The official 10,000-image valid split is "
            "used unchanged as test. Splits are assigned before downsampling, so no original "
            "image crosses splits."
        ),
        "downsample": {
            "method": "area interpolation (exact 2x2 block mean, rounded to uint8)",
            "input_size": hr_size,
            "output_size": lr_size,
            "factor": factor,
            "pil_box_max_abs_diff_on_100_test_images": pil_diff_max,
        },
        "normalization": "uint8 pixels are divided by 255 at training/evaluation/inference",
        "npz": {
            "path": str(out_path.relative_to(PROJECT_DIR)),
            "size_bytes": npz_size,
            "sha256": npz_sha,
            "keys": {
                "X_{split}": "uint8 (N, 3072), 32x32 RGB row-major input",
                "Y_{split}": "uint8 (N, 12288), 64x64 RGB row-major target",
                "label_{split}": "uint8 (N,), Tiny ImageNet class id 0..199",
                "source_index_{split}": "int64 (N,), row in the original split",
                "source_id_{split}": "str (N,), stable id such as train:000123 / valid:000045",
            },
        },
        "splits": split_records,
        "checks": {
            "train_val_disjoint": True,
            "lr_equals_exact_area_downsample": True,
            "dtype_uint8": True,
            "test_from_official_valid": True,
            "all_images_native_64x64": (
                train_info["resized_to_hr_size"] == 0
                and valid_info["resized_to_hr_size"] == 0
            ),
        },
        "preview_figure": str(preview_path.relative_to(PROJECT_DIR)),
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print(f"[data] wrote {index_path}")
    print(f"[data] done in {format_seconds(time.time() - t0)}")


if __name__ == "__main__":
    main()
