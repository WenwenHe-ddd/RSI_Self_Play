#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
while [[ -r /proc/6280/stat ]] && [[ "$(awk '{print $3}' /proc/6280/stat)" != Z ]]; do
    sleep 10
done
for round in 2 3 4 5; do
    grep -q '"stage": "round_total"' "solver_init_branch/round$round/metrics.jsonl"
done
PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 \
    .venv/bin/python -u solver_init_branch/eval_gsm8k.py
.venv/bin/python solver_init_branch/compare.py
