#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
gpus=${#devices[@]}
root=${1:?Pass an output directory}
shift
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9
for round in {1..5}; do
    output="$root/round$round"
    previous=()
    if ((round > 1)); then
        previous=(--previous-dir "$root/round$((round - 1))")
    fi
    if [[ -f "$output/metrics.jsonl" ]] && rg -q '"stage": "round_total"' "$output/metrics.jsonl"; then
        continue
    fi
    resume=()
    if [[ -f "$output/candidate_baseline_votes.jsonl" && ! -d "$output/solver_1" ]] &&
        [[ " $* " == *" --experience-labels "* || " $* " == *" --review-memory "* || " $* " == *" --round-review "* ]]; then
        resume=(--resume-experience)
    fi
    .venv/bin/python -u run_rzero.py --round "$round" --output "$output" \
        --candidates 500 --gpus "$gpus" "${previous[@]}" "${resume[@]}" "$@" 2>&1 | tee -a "$root/round$round.log"
done
.venv/bin/python -u eval_gsm8k_loops.py --experiment "$root" --full --gpus "$gpus" 2>&1 | tee -a "$root/eval.log"
