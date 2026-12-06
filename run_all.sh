#!/usr/bin/env bash
# End-to-end reproduction of the stage-2 transformer SR experiment.
# Usage: PY=../.venv313/bin/python ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-../.venv313/bin/python}"

echo "== 1/6 download native 64x64 Tiny ImageNet =="
"$PY" download_data.py

echo "== 2/6 build paired 32->64 data =="
"$PY" generate_data.py

echo "== 3/6 patch / model tests =="
"$PY" tests/test_patches.py

echo "== 4/6 parameter budget =="
"$PY" count_params.py

echo "== 5/6 train =="
"$PY" train.py

echo "== 6/6 evaluate + figures =="
"$PY" evaluate.py

echo "done. see results/test_metrics.json and docs/experiment_report.md"
