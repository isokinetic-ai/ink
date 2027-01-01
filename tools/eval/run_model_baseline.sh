#!/bin/bash
# Run each target separately on the same four-slot, suffix-only server configuration.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?Pass a new output directory for this model}
if [ -e "$out" ]; then echo "Output exists: $out" >&2; exit 2; fi
for seed in 42 43; do
    python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
        --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
        --detect-repeats --tasks-dir eval_runs/neo_redirect/tasks/runtime \
        --temperature 0.6 --top-p 0.95 --min-p 0.02 --python --native-files \
        --out "$out/files$seed"
done
