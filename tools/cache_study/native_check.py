"""Local engine A/B. Uses the same deterministic prompt, no profile reads or writes."""
import os
import subprocess
from pathlib import Path
import sys
from transformers import AutoTokenizer

out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
tok=AutoTokenizer.from_pretrained(str(Path.home()/'.omlx/models/mlx-community/Inkling-2-Mini-oQ4e-mtp'))
prompt=tok.apply_chat_template([{'role':'user','content':'Summarize the following project and suggest three ways to test it.\n'+Path('README.md').read_text()[:1200]}],tokenize=False,add_generation_prompt=True)
ids=tok.encode(prompt,add_special_tokens=False)
model='models/Inkling-2-Mini-AD-IQ2_M.gguf'
for policy in ['arc','blend32']:
    with (out/(policy+'.log')).open('w') as log:
        run=subprocess.run(['.build/release/ink-tool','generate',model,'--tokens',','.join(map(str,ids)),'--n','128','--ctx','2048'],
            stdout=subprocess.PIPE,stderr=log,check=True,env={**os.environ,'INK_CACHE_POLICY':policy,'INK_NO_PROFILE':'1',
            'INK_CACHE_MB':'1337','INK_TAIL_SKIP':'off'})
    (out/(policy+'.tokens')).write_bytes(run.stdout)
    print(policy,(out/(policy+'.log')).read_text()[-550:],flush=True)
assert (out/'arc.tokens').read_bytes()==(out/'blend32.tokens').read_bytes()
