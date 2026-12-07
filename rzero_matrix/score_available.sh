#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
while systemctl --user is-active --quiet rzero-matrix-pipeline; do
    sleep 20
done
[[ ! -f rzero_matrix/experiment_complete ]] || exit 0
exec 9>rzero_matrix/pipeline.lock
flock 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD"
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
exec .venv/bin/python -u rzero_matrix/score_eval.py --available >> rzero_matrix/score_available.log 2>&1
