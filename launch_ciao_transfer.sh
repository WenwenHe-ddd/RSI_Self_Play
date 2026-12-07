#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p ciao_transfer
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export XDG_CACHE_HOME="$PWD/.runtime-cache" VLLM_CACHE_ROOT="$PWD/.runtime-cache/vllm"
flock -n ciao_transfer/run.lock .venv/bin/python -u - "${1:?Pass the authorized dotenv path}" <<'PY' 2>&1 | tee -a ciao_transfer/run.log
import os
import sys
from dotenv import dotenv_values
key = dotenv_values(sys.argv[1]).get("OPENAI_API_KEY")
if not key:
    raise SystemExit("OPENAI_API_KEY missing from authorized env file")
os.environ["OPENAI_API_KEY"] = key
os.execv(".venv/bin/python", [".venv/bin/python", "-u", "ciao_transfer.py"])
PY
