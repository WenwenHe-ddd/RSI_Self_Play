#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export PYTHONPATH="$PWD"
root=rzero_matrix
exec 9>"$root/pipeline.lock"
flock -n 9
for round in 1 2 3 4 5; do
    directory="$root/round$round"
    if [[ -f $directory/metrics.jsonl ]] && /usr/bin/grep -Fq '"stage": "round_total"' "$directory/metrics.jsonl"; then
        continue
    fi
    args=(--round "$round" --output "$directory")
    if (( round > 1 )); then
        args+=(--previous-dir "$root/round$((round - 1))")
    fi
    if [[ -f $directory/solver_1/solver/adapter_model.safetensors ]]; then
        args+=(--resume-solver)
    fi
    echo "Training round $round ${args[*]}"
    .venv/bin/python -u run_rzero.py "${args[@]}" >> "$directory.log" 2>&1
done
touch "$root/training_complete"
if [[ ! -f $root/round5/holdout_screened.json ]]; then
    .venv/bin/python -u "$root/prepare_eval.py" >> "$root/prepare_eval.log" 2>&1
fi
if [[ -f $root/round1/holdout_luna_final.json && ! -f $root/round1/holdout_luna_scored.json ]]; then
    .venv/bin/python -u "$root/score_eval.py" --available >> "$root/score_luna.log" 2>&1
fi
.venv/bin/python -u "$root/with_openai_key.py" >> "$root/label_luna.log" 2>&1
.venv/bin/python -u "$root/score_eval.py" >> "$root/score_luna.log" 2>&1
.venv/bin/python -u "$root/analyze.py" >> "$root/analyze_luna.log" 2>&1
touch "$root/luna_experiment_complete"
