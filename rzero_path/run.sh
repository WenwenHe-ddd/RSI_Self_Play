#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD"
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
(
    flock 9
    for round in 1 2 3 4 5; do
        grep -Fq '"stage": "round_total"' "agriculture_rzero/round$round/metrics.jsonl"
    done
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
        echo "GPU is still in use after agriculture completed." >&2
        exit 1
    fi
    .venv/bin/python -u rzero_path/train.py
    .venv/bin/python -u rzero_path/observe.py
    MPLCONFIGDIR=/tmp/rzero-path-mpl .venv/bin/python rzero_path/plot.py
) 9< agriculture_rzero/.train.lock
