#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
for branch in challenger solver; do
    output="challenger_init_ab/$branch"
    if [[ -f "$output/metrics.jsonl" ]] && grep -q '"stage": "round_total"' "$output/metrics.jsonl"; then
        continue
    fi
    .venv/bin/python -u run_rzero.py --round 6 --challenger-init "$branch" --output "$output" > "$output.log" 2>&1
done
