#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=6 XDG_CACHE_HOME="$PWD/.runtime-cache"
export VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm" TOKENIZERS_PARALLELISM=false
exec .venv/bin/python -u run_full_rzero.py "$@"
