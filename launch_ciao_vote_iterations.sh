#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
root=ciao_vote_ab
test -s "$root/ciao.pdf"
exec 9>"$root/run.lock"
flock -n 9
for round in {2..5}; do
    if [[ ! -s "$root/round$round/ciao.pdf" ]]; then
        .venv/bin/python -u ciao_vote_ab.py --round "$round" 2>&1 | tee -a "$root/round$round.log"
    fi
    .venv/bin/python plot_ciao_vote_iterations.py
done
