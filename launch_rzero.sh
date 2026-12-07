#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.runtime-cache"
export VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export TOKENIZERS_PARALLELISM=false
.venv/bin/python -u run_rzero.py
.venv/bin/python summarize_rzero.py
