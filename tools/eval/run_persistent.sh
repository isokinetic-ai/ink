#!/bin/bash
# Run against a local server started with the k4 target and matching v3 drafter.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-eval_runs/neo_persistent}
if [ -e "$out" ] && [ "${2:-}" != "--bash-only" ]; then
    echo "Choose a fresh output directory. $out already exists." >&2
    exit 2
fi
run_arm() {
    local arm=$1 seed=$2
    shift 2
    if [ -e "$out/$arm$seed" ]; then
        echo "Refusing to append to $out/$arm$seed" >&2
        exit 2
    fi
    python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
        --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
        --detect-repeats --tasks-dir eval_runs/neo_redirect/tasks/runtime \
        --temperature 0.6 --top-p 0.95 --min-p 0.02 "$@" --out "$out/$arm$seed"
}
if [ "${2:-}" != "--bash-only" ]; then
    run_arm python 42 --python
    run_arm files 42 --python --native-files
    run_arm files 43 --python --native-files
    run_arm python 43 --python
fi
for seed in 42 43; do
    run_arm bash "$seed" --bash-image docker.io/library/python:3.12-slim --eval-timeout 10
done
python3 tools/eval/compare_persistent.py "$out"
