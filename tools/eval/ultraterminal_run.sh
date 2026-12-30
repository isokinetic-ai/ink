#!/bin/zsh -l
# run.sh NAME WORKERS ROLLOUTS EXTRA...   UltraTerminal with the Python tool and the 1-bit model that the Neo runs.
# run.sh NAME WORKERS screen EXTRA...     look for tasks that sometimes pass, see screen.py; touch NAME/pause to pause
# Safe to run again with the same NAME: finished tries are kept (--resume). INK_MODEL=FILE.gguf tries another model; use another NAME for it. INK_SERVER_ARGS="--dense q4" adds options.
n=$1; w=$2; r=$3; shift 3; me=${0:A}; again=("$n" "$w" "$r" "$@")
R=~/Sources/ink; T=~/ink-runs/ultraterminal; O=$T/$n; M=${INK_MODEL:-models/Inkling-2-Mini-Full-X100-k4.gguf}; mkdir -p $O; cd $R; p=18190
if curl -sf -m 1 http://127.0.0.1:$p/health >/dev/null; then echo "port $p is in use"; exit 1; fi
# Always build both. An old server once ran a whole baseline.
{ swift build -c release --product ink-server && make ink-python } > $O/build.log 2>&1 || { echo "build failed"; exit 1; }
{ git log -1 --format='%h %s'; git status --short -uno; shasum -a 256 .build/release/ink .build/release/ink-server; ls -lL $M* } > $O/commit.txt
INK_PF=fast INK_PROFILE_READONLY=1 .build/release/ink-server $M --port $p --ctx 32768 --slots $w --suffix ${=INK_SERVER_ARGS} >> $O/server.log 2>&1 & sp=$!
trap 'kill $sp 2>/dev/null' EXIT
for i in $(seq 600); do curl -sf -m 1 http://127.0.0.1:$p/health >/dev/null && break; kill -0 $sp || exit 1; sleep .5; done
kill -0 $sp || { echo "the server is not ours"; exit 1; }
python3 - $p <<'P' || { echo "the server ignores reasoning_budget"; exit 1; }
import json,sys,urllib.request
b={"messages":[{"role":"user","content":"Think step by step for a long time about tiling a 3x12 board with dominoes and one hole."}],"max_tokens":300,"reasoning_effort":"low","reasoning_budget":20}
r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=170)
sys.exit(0 if json.load(r)["usage"].get("thoughts_closed") else 1)
P
caffeinate -is -w $$ &
date +"start %F %T"
# Tries share the server, so slow replies say nothing about a try's history: trim it only when the context is full.
export INK_TRIM_SLOW=0
# In real use a person decides when to stop, so these limits only end a try that is stuck. The 1-bit model also writes more.
set -- --ink-bin $R/.build/release/ink --python --native-files --commands --server http://127.0.0.1:$p --ctx 32768 --workers $w --max-turns 500 \
  --max-tokens 16384 --eval-timeout 600 --episode-timeout 14400 --seed 100 --temperature 0.6 --top-p 0.95 --min-p 0.02 "$@"
if [ $r = screen ]; then
  rm -f $O/pause
  python3.11 tools/eval/screen.py $O --tasks-dir $T/screen-tasks "$@"
else
  python3.11 tools/eval/run_eval.py --suite harbor --tasks-dir $T/tasks --rollouts $r --out $O --resume "$@"
fi
x=$?
if [ $r = screen ] && [ $x = 3 ] && [ ${INK_RESTARTS:-0} -lt 10 ]; then   # the server died
  echo "restarting the server"; kill $sp 2>/dev/null; wait $sp; sleep 20; INK_RESTARTS=$((${INK_RESTARTS:-0} + 1)) exec $me "${again[@]}"
fi
echo "exit $x"; date +"end %F %T"; exit $x
