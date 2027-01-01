"""Compare elastic blend32 with both endpoints and the same mean slot budget."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

root, out, exe = Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
window=int(sys.argv[4]) if len(sys.argv)>4 else 128
out.mkdir(parents=True,exist_ok=True)


def run(groups,mode,name,**env):
    paths=[p for group in groups for p in sorted(root.glob(group+'-*.bin'))]
    dst=out/(name+'.csv')
    with dst.open('wb') as f:
        subprocess.run([exe,mode,*paths],stdout=f,env={**os.environ,**env},check=True)
    x=np.loadtxt(dst,delimiter=',',usecols=(2,3,4,5),skiprows=1)
    assert x.shape==(len(paths)*(4096//window),4)
    return x.reshape(len(paths),4096//window,4)


train=run(['dev'],'static','dev_blocks')
lo,hi=np.percentile(train[:,:,0]/window,[55,75])
print('shrink, grow',lo,hi)
groups=['coding','commons','chat']
x=run(groups,'adapt','elastic',GROW=str(hi),SHRINK=str(lo))
slots=round(x[:,:,3].mean())
fixed=run(groups,'fixed','fixed',SLOTS=str(slots))
small,large,live,cap=x.transpose(2,0,1)
# High-pressure threshold based only on development savings.
cut=np.percentile(train[:,:,0]-train[:,:,1],75)
high=(small-large)>cut
grow=cap==1199
print('mean slots',slots,'expanded fraction',grow.mean(),'mean changes/session',np.count_nonzero(np.diff(cap))/len(x))
print('high benefit base rate',high.mean(),'precision',high[grow].mean(),'recall',grow[high].mean())
for label,m in [('2 GiB',small),('2.5 GiB',large),('adaptive',live),('equal mean fixed',fixed[:,:,2])]:
    print(label,'MB/token',m.mean()*1.617/window)
print('fraction of available saving',(small-live).sum()/(small-large).sum())
print('correlation of previous miss rate with next benefit',np.corrcoef(small[:,:-1].ravel(),(small-large)[:,1:].ravel())[0,1])

y=run(groups,'smooth','smooth',CENTER=str(train[:,:,0].mean()/window))
avg=round(y[:,:,3].mean())
z=run(groups,'fixed','matched',SLOTS=str(avg))
print('smooth mean slots',avg,'changes/session',np.count_nonzero(np.diff(y[:,:,3]))/len(y))
for label,data in [('smooth',y),('matched',z)]:
    mb=data[:,:,2]*(1.617/window)
    print(label,'mean, p95 MB/token',mb.mean(),np.percentile(mb,95))
