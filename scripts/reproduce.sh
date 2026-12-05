#!/usr/bin/env bash
# Reproduce the study.
#
#   scripts/reproduce.sh --analysis   # CPU: verify the snapshot, rebuild the notebook
#   scripts/reproduce.sh --eval       # GPU: fit baselines and score every method
#   scripts/reproduce.sh --train      # GPU-hours: both adaptation modes from scratch
#   scripts/reproduce.sh --all        # analysis + eval (no training)
#
# The stored JSONL already contains the published results, so --analysis is
# enough to check every number in README.md without a GPU.

set -euo pipefail

cd "$(dirname "$0")/.."

MODE="${1:---analysis}"

python scripts/prepare_data.py --check

if [[ "${MODE}" == "--analysis" || "${MODE}" == "--all" ]]; then
    python -m pytest -q
    python scripts/build_notebook.py
fi

if [[ "${MODE}" == "--eval" || "${MODE}" == "--all" ]]; then
    python models/baselines.py --fit
    python eval/evaluate.py --tags echo ngram dictionary
    python eval/evaluate.py --tags pilot-lora pilot-full
fi

if [[ "${MODE}" == "--train" ]]; then
    python models/train_lora.py --mode lora
    python models/train_full.py --mode full
fi

echo "done: ${MODE}"
