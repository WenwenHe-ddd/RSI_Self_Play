#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
for round in 2 3 4 5; do
    if [[ -f round$round/metrics.jsonl ]] && grep -q '"stage": "round_total"' "round$round/metrics.jsonl"; then
        continue
    fi
    .venv/bin/python -u run_rzero.py --round "$round" > "round$round.log" 2>&1
done
