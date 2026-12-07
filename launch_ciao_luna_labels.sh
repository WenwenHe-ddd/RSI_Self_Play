#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
root=ciao_luna_labels
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9
for round in {1..5}; do
    if [[ ! -s "$root/round$round/ciao.json" ]]; then
        .venv/bin/python -u ciao_luna_labels.py --round "$round" 2>&1 | tee -a "$root/round$round.log"
    fi
done
.venv/bin/python -c 'from ciao_luna_labels import render; render()'
