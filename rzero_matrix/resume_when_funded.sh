#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=rzero_matrix
while systemctl --user is-active --quiet rzero-matrix-pipeline ||
      systemctl --user is-active --quiet rzero-matrix-score-available; do
    sleep 20
done
while [[ ! -f "$root/experiment_complete" ]]; do
    if .venv/bin/python "$root/with_openai_key.py" --check-credit >> "$root/quota_recheck.log" 2>&1; then
        exec /usr/bin/bash "$root/run_pipeline.sh"
    fi
    sleep 600
done
