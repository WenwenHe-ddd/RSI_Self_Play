#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
out=rzero500_4gpu/crossplay
exec 9>"$out/local.lock"
flock -n 9

pids=()
wait_workers() {
    local status=0 pid
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    pids=()
    return "$status"
}
for gpu in 0 1 2; do
    challenger=$((gpu + 3))
    CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -u crossplay_local.py screen \
        --challengers "$challenger" >> "$out/screen_C$challenger.log" 2>&1 &
    pids+=("$!")
done
wait_workers

for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -u crossplay_local.py solve \
        --shard "$gpu" --shards 4 >> "$out/solve_gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
wait_workers
touch "$out/local.complete"
