"""Download the Tiny ImageNet parquet shards from the HuggingFace mirror.

Tiny ImageNet is a real-image dataset whose images are distributed at a native
64x64 RGB resolution (100,000 train / 10,000 valid images).  It is used here
because the existing CIFAR-10 resource is natively 32x32 and therefore cannot
provide genuine 64x64 high-resolution labels for this stage.

Downloads are split into 8 MiB ranged chunks and fetched in parallel, because a
single connection to the mirror is slow on this network.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://hf-mirror.com/datasets/zh-plus/tiny-imagenet/resolve/main"
FILES = {
    "train-00000-of-00001-1359597a978bc4fa.parquet": {
        "size": 146_480_414,
        "split": "train",
    },
    "valid-00000-of-00001-70d52db3c749a935.parquet": {
        "size": 14_587_497,
        "split": "valid",
    },
}
CHUNK = 8 * 1024 * 1024


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_chunk(url: str, start: int, end: int, dest: Path, retries: int = 6) -> None:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
                expected = end - start + 1
                written = 0
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
                    written += len(block)
            if written != expected:
                raise IOError(f"short read: {written} != {expected}")
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries} for {dest.name}: {exc}", file=sys.stderr)
            time.sleep(min(2 * attempt, 10))


def download(name: str, meta: dict, out_dir: Path) -> None:
    out = out_dir / meta["split"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == meta["size"]:
        print(f"[hf] {name} already present ({meta['size']} bytes)")
        return
    url = f"{BASE}/data/{name}"
    n_chunks = (meta["size"] + CHUNK - 1) // CHUNK
    tmp = out_dir / "chunks" / name
    tmp.mkdir(parents=True, exist_ok=True)
    print(f"[hf] {name}: {meta['size'] / 1e6:.1f} MB, {n_chunks} chunks")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for i in range(n_chunks):
            start = i * CHUNK
            end = min(start + CHUNK - 1, meta["size"] - 1)
            part = tmp / f"{i:04d}"
            if part.exists() and part.stat().st_size == end - start + 1:
                continue
            futures.append(pool.submit(fetch_chunk, url, start, end, part))
        for future in as_completed(futures):
            future.result()

    with open(out, "wb") as f:
        for i in range(n_chunks):
            part = tmp / f"{i:04d}"
            with open(part, "rb") as pf:
                while block := pf.read(1 << 20):
                    f.write(block)
    size = out.stat().st_size
    if size != meta["size"]:
        raise RuntimeError(f"{name}: size mismatch ({size} != {meta['size']})")
    digest = sha256sum(out)
    print(f"[hf] {name}: ok, sha256={digest}, {time.time() - t0:.1f}s")
    for part in tmp.glob("*"):
        part.unlink()
    tmp.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/tiny-imagenet")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, meta in FILES.items():
        download(name, meta, out_dir)


if __name__ == "__main__":
    main()
