# Heals experts overnight: retrains the 2-bit dense weights around them, from where the last night stopped, then packs a
# model file for the engine and runs the agent tasks on it. Nothing in use is replaced. Needs about 75 GB of memory.
#
#   zsh tools/xor_trellis/heal_night.sh [FORMAT HOURS]...      default: q10 4.5 q125 4.5. HOURS counts training only: scoring adds
#                                                              about 5 minutes per 200 steps and the tasks about 15.
#   nohup zsh tools/xor_trellis/heal_night.sh q10 8 > /dev/null &   leaves it running; it keeps the Mac awake
#
# Progress and results: eval_runs/xor_trellis/heal.log. To stop it: kill $(cat eval_runs/xor_trellis/heal.pid). The last scored
# checkpoint stays, and the next night resumes from it. LR and EVERY (steps between scores) can be set in the environment.
set -u; cd ${0:A:h}/../..; D=eval_runs/xor_trellis; T=training_data/dense_2bit; M=models/Inkling-2-Mini-Full
PY=${PY:-/opt/homebrew/Cellar/omlx/0.8.2/libexec/bin/python3.11}; LR=${LR:-0.004}; EVERY=${EVERY:-200}
(( $# )) || set -- q10 4.5 q125 4.5
say() { print -r -- "$(date '+%b %d %H:%M') $*" | tee -a $D/heal.log; }
die() { say "stopped: $*"; exit 1; }
typeset -A gguf; gguf=(q10 X100 q125 X125)
(( $# % 2 == 0 )) || die "give pairs of FORMAT HOURS"
for f h in "$@"; do [[ -n ${gguf[$f]:-} ]] || die "unknown format $f (q10 or q125)"; [[ $h =~ '^[0-9]+([.][0-9]+)?$' ]] || die "bad hours $h"; done
[[ -f $D/heal.pid ]] && kill -0 $(<$D/heal.pid) 2>/dev/null && die "already running"
ps -axo ucomm=,args= | awk '$1 ~ /^[Pp]ython/ && /train_dense_2bit.py train/ {f=1} END {exit !f}' && die "another training run is active"
for f in training_data/recheck/{train,test}.npz $T/traces_2500_768_1.npz $M-TQ15-k4.gguf; do [[ -f $f ]] || die "$f is missing"; done
swift build -c release > $D/heal_build.log 2>&1 || die "the engine does not build, see $D/heal_build.log"
print $$ > $D/heal.pid; caffeinate -ims -w $$ & job=; trap 'rm -f $D/heal.pid; exit' EXIT; trap '[[ -n $job ]] && kill $job 2>/dev/null; say "stopped by a signal"; exit 1' TERM INT HUP
run() { "$@" & job=$!; wait $job; local r=$?; job=; return $r; }   # in the background, so a signal gets through
for fmt hours in "$@"; do
  last=0; for f in $T/night<->_$fmt.safetensors(N); do n=${${f:t}#night}; n=${n%%_*}; (( n > last )) && last=$n; done
  from=$T/night${last}_$fmt.safetensors; (( last )) || { from=$T/night_$fmt.safetensors; last=1; }; [[ -f $from ]] || from=$T/heal_q10.safetensors; [[ -f $from ]] || die "no weights to start $fmt from"
  name=night$((last+1))_$fmt; log=$D/$name.log; say "$name: $hours hours from ${from:t}"
  run $PY -u tools/train_dense_2bit.py train --name $name --experts "$D/experts_$fmt+c" --traces 2500 --resume $from --recovery training_data/recheck/train.npz --recovery-test training_data/recheck/test.npz \
    --share 0.3 --hours $hours --order-seed $((last+1)) --eval-every $EVERY --lr $LR --scale-lr 0.0002 > $log 2>&1 || say "$name: training ended early, see $log"
  [[ -f $T/$name.safetensors ]] || { say "$name: nothing was saved"; continue; }
  grep -E '^(start|step [0-9]+ ) .*KL' $log | sed -n '1p;$p' | while read -r l; do say "$name: $l"; done
  run $PY -u tools/train_dense_2bit.py export --name $name >> $log 2>&1 || { say "$name: export failed, see $log"; continue; }
  # the packed experts never change, only the dense weights around them
  [[ -f "$D/experts_$fmt+c.inkq" ]] || run $PY -u tools/xor_trellis/quality.py score $fmt+c --pack --dense=dense_2bit/$name.s2w >> $log 2>&1
  model=$M-${gguf[$fmt]}-k4.gguf; [[ -f $model ]] || cp -c $M-TQ15-k4.gguf $model
  run .build/release/ink-tool pack $model --out $model.$name.inkx --dense s2 --dense-weights $T/$name.s2w --experts "$D/experts_$fmt+c.inkq" >> $log 2>&1 || { say "$name: packing failed, see $log"; continue; }
  export INK_SIDECAR=$model.$name.inkx
  run $PY tools/xor_trellis/engine_kl.py $model 2>&1 | while read -r l; do say "$name, in the engine: $l"; done
  run zsh tools/xor_trellis/tasks.sh $name $model $D/tasks_$name 2>&1 | while read -r l; do say "$l"; done
  unset INK_SIDECAR; rm -f $T/${name}_<->.safetensors(N); say "$name: done. To use it: mv $model.$name.inkx $model.inkx"
done
say "all done"
