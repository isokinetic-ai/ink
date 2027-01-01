# Runs the 50 agent tasks per seed against one model and prints passes, tokens and failed requests.
#   zsh tools/xor_trellis/tasks.sh NAME MODEL.gguf OUT_DIR ["42 43 44"] [PORT]
# INK_SIDECAR picks another packed file for the same GGUF, INK_RAM_MB the memory limit.
set -u; cd ${0:A:h}/../..; name=$1; model=$2; out=$3; seeds=${4:-42 43 44}; port=${5:-18995}; mkdir -p $out
sets=(runtime dev compare holdout audit train1 train2 train3); bin=${INK_BIN_DIR:-.build/release}; at=http://127.0.0.1:$port
curl -s -m 1 $at/health >/dev/null && { echo "port $port is taken"; exit 1; }
INK_PROFILE_READONLY=1 $bin/ink-server $model --port $port --ctx 16384 --slots 3 --suffix --dense s2 > $out/server.log 2>&1 & server=$!; trap 'kill $server 2>/dev/null' EXIT
ok=; for i in {1..300}; do curl -sf -m 1 $at/health >/dev/null && { ok=1; break; }; kill -0 $server 2>/dev/null || break; sleep .2; done
[[ -n $ok ]] || { echo "$name: the server did not start"; tail -3 $out/server.log; exit 1; }
runs=(); for s in ${=seeds}; do ( for t in $sets; do python3 tools/eval/run_eval.py --ink-bin $bin/ink --suite automation --server $at --ctx 16384 --workers 1 --max-turns 12 --max-tokens 768 --seed $s --detect-repeats --tasks-dir eval_runs/neo_redirect/tasks/$t --temperature 0.6 --top-p 0.95 --min-p 0.02 --python --native-files --out $out/$t.$s > $out/$t.$s.log 2>&1; done ) & runs+=$!; done; wait $runs
cat $out/*.[0-9]*.log > $out/all.txt; tried=$(( $(grep -c '\[PASS' $out/all.txt) + $(grep -c '\[FAIL' $out/all.txt) ))
echo "$name: $(grep -c '\[PASS' $out/all.txt) of $tried passed, $(grep -o '[0-9]* generated' $out/server.log | awk '{s+=$1} END {print s}') tokens, $(grep -c 'request failed' $out/server.log) failed requests"
