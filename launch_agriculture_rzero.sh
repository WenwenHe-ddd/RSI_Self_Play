#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"

run_dir=${1:-agriculture_rzero}
mkdir -p -- "$run_dir"
exec 9> "$run_dir/.train.lock"
flock -n 9
for round in 1 2 3 4 5; do
    round_dir="$run_dir/round$round"
    metrics="$round_dir/metrics.jsonl"
    if [[ -f $metrics ]] && /usr/bin/grep -Fq '"stage": "round_total"' "$metrics"; then
        continue
    fi
    args=(--task agriculture --round "$round" --output "$round_dir")
    if (( round > 1 )); then
        args+=(--previous-dir "$run_dir/round$((round - 1))")
    fi
    if [[ -d $round_dir ]]; then
        args+=(--resume-solver)
    fi
    .venv/bin/python -u run_rzero.py "${args[@]}" >> "$run_dir/round$round.log" 2>&1
done
