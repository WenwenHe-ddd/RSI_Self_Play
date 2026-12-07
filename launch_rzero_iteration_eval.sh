#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
out=rzero500_4gpu/crossplay/training_eval
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -u crossplay_local.py solve-training \
        --shard "$gpu" --shards 4 >> "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 ))
.venv/bin/python plot_rzero_iterations.py
