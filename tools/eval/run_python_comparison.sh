#!/bin/bash
# Run against a local server started with the k4 target and matching v3 drafter.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-eval_runs/neo_python}
if [ -e "$out" ]; then
    echo "Choose a fresh output directory. $out already exists." >&2
    exit 2
fi
run_arm() {
    local arm=$1 seed=$2
    shift 2
    python3 tools/eval/run_eval.py --suite automation --server http://127.0.0.1:18972 \
        --ctx 16384 --workers 4 --max-turns 12 --max-tokens 768 --seed "$seed" \
        --detect-repeats --tasks-dir eval_runs/neo_redirect/tasks/runtime \
        --temperature 0.6 --top-p 0.95 --min-p 0.02 "$@" --out "$out/$arm$seed"
}
run_arm bridge 42 --python-ink
run_arm separate 42 --python --native-files
run_arm js 42 --native-files --system-prompt-file Sources/InkHarness/neo_prompt.txt
run_arm js 43 --native-files --system-prompt-file Sources/InkHarness/neo_prompt.txt
run_arm separate 43 --python --native-files
run_arm bridge 43 --python-ink
python3 tools/eval/compare_python.py "$out"
