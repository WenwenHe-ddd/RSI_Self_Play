#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD"
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export MPLCONFIGDIR=/tmp/rzero-path-mpl
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "GPU is in use." >&2
    exit 1
fi
.venv/bin/python -u rzero_path_seed43/train.py
.venv/bin/python -u rzero_path_seed43/eval_gsm8k.py
.venv/bin/python -u rzero_path_seed43/plot_gsm8k.py
.venv/bin/python -u rzero_path_seed43/observe.py
.venv/bin/python -u rzero_path_seed43/plot_comparison.py
