"""Run one predictor replay per complete held-out session, with restart support."""
import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('exe',type=Path)
parser.add_argument('--watch',action='store_true',help='wait for long_routes.py to finish')
parser.add_argument('--jobs',type=int,default=3)
args = parser.parse_args()
exe = args.exe.resolve()
sha = hashlib.sha256()
for f in (exe,Path('forest.txt'),Path('reuse.bin')):
    sha.update(f.read_bytes())
out = Path('runs')/sha.hexdigest()[:16]
out.mkdir(parents=True,exist_ok=True)
print(out,flush=True)


def run(path):
    name = path.with_suffix('.bin')
    dst = out/(name.stem+'.csv')
    if dst.exists() and dst.stat().st_mtime>name.stat().st_mtime:
        return
    data = subprocess.check_output([exe,'test','reuse.bin',name],env=dict(os.environ,INK_FOREST='forest.txt'))
    tmp = dst.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(dst)


with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
    while True:
        finished = not args.watch or "{'dev':" in Path('../long.log').read_text()
        paths = sorted(p for group in ['coding','commons','chat'] for p in Path('.').glob(group+'-*.json'))
        list(pool.map(run,paths))
        if finished:
            break
        time.sleep(2)
with open('holdout.csv','wb') as dst:
    for i,path in enumerate(paths):
        lines = (out/(path.stem+'.csv')).read_bytes().splitlines(keepends=True)
        dst.writelines(lines[1 if i else 0:])
