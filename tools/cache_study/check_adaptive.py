"""Run from the repo root after swift build -c release on a Metal host."""
import os
import re
import subprocess
from pathlib import Path

out=Path('eval_runs/depth_gate')
out.mkdir(parents=True,exist_ok=True)
prompt='1,101,204,1003,122,77,812,822,320,1340,1025,228'
def run(name,gate,spec=False,k4=False):
    model='Full-TQ15-k4' if k4 else 'AD-IQ2_M'
    env=dict(os.environ,INK_NO_PROFILE='1',INK_SYNC_PREFILL='1',INK_GATE_LOG='1',
             INK_CACHE_POLICY='blend32',INK_CACHE_MB='1337',INK_TAIL_SKIP=gate,INK_EARLY_READS='0')
    args=['.build/release/ink-tool','generate',f'models/Inkling-2-Mini-{model}.gguf',
          '--tokens',','.join([prompt]*4),'--n','128','--ctx','512']
    if spec:
        args+=['--suffix','--spec','4']
    result=subprocess.run(args,env=env,capture_output=True)
    log=result.stderr.decode()
    (out/(name+'.log')).write_text(log)
    result.check_returncode()
    assert 'blend32' in log and 'generated ' in log
    if gate=='adaptive':
        visits,cold,drops,debt=map(int,re.search(r'adaptive visits=(\d+) cold8=(\d+) skipped=(\d+) debt=(-?\d+)',log).groups())
        assert abs(debt)<=10 and drops<=2*visits
        if k4:
            assert visits==cold==drops==0
        else:
            assert visits>=cold>0 and drops>0
    print(name,log.splitlines()[-2:],flush=True)
    return result.stdout

run('off','off')
assert run('adaptive','adaptive')==run('repeat','adaptive')
run('suffix','adaptive',spec=True)
run('k4','adaptive',k4=True)
