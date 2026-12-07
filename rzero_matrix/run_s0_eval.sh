#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD" MPLBACKEND=Agg
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
exec 9>rzero_matrix/s0_eval.lock
flock -n 9
.venv/bin/python -u rzero_matrix/score_s0.py >> rzero_matrix/score_s0.log 2>&1
.venv/bin/python -u rzero_matrix/plot_ciao_with_s0.py >> rzero_matrix/score_s0.log 2>&1
touch rzero_matrix/s0_eval_complete
