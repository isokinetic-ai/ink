"""KL of the engine's own logits to the unquantized model, on the texts quality.py scores. Prefix of each text only.

  engine_kl.py MODEL.gguf [--texts 6] [--len 500] [--by decode|batch|prompt|ane] [--dense s2]

decode: one token at a time. batch: four tokens in a pass, as when guesses are checked. prompt: GPU passes of 512. ane: the same with the Neural Engine's share of dense and expert work, which
only the Neo turns on by itself.
"""
import os,sys,subprocess,re,tempfile,pathlib,collections,numpy as np
a=sys.argv; opt=lambda n,d:int(a[a.index(n)+1]) if n in a else d; by=a[a.index('--by')+1] if '--by' in a else 'decode'; dense=a[a.index('--dense')+1] if '--dense' in a else 's2'; N,LEN=opt('--texts',6),opt('--len',500)
env=os.environ|({} if by in('decode','batch') else {'INK_PREFILL_CHUNK':'512'})|({'INK_ANE_STATIC':'dense','INK_ANE_MOE':'36','INK_ANE_MIN_L':'64','INK_ANE_LOG':'1'} if by=='ane' else {'INK_ANE':'0','INK_ANE_STATIC':'0'}); flags=[] if by=='decode' else ['--batch','4'] if by=='batch' else ['--prefill']; share=[0,0]
z=dict(np.load('eval_runs/xor_trellis/sets.npz')); A=np.cumsum([0,*z['l']]); B=np.cumsum([0,*(z['l']-1)]); r=collections.defaultdict(list); left=collections.Counter()
with tempfile.TemporaryDirectory() as d:
    for i in range(len(z['l'])):
        n=str(z['n'][i])
        if left[n]>=N or n not in('code','harness'): continue
        left[n]+=1; s=z['s'][A[i]:A[i+1]]; w=z['k'][B[i]:B[i+1]]; at=np.nonzero(w)[0]; end=len(w) if len(w)<LEN else max(LEN,min(len(w),int(at[0])+LEN//2)); end=min(end,1400)
        f=pathlib.Path(d)/'l.f32'; p=subprocess.run(['.build/release/ink-tool','eval',a[1],'--dense',dense,'--ctx','4096','--tokens',','.join(map(str,s[:end])),'--dump',str(f),*flags],check=True,capture_output=True,text=True,env=env)
        for m_ in re.finditer(r'assignments (\d+)/(\d+) on ANE',p.stderr): share[0]+=int(m_[1]); share[1]+=int(m_[2])
        x=np.memmap(f,np.float32,'r').reshape(end,-1); j,v,w=z['j'][B[i]:B[i]+end],z['v'][B[i]:B[i]+end],w[:end]
        for t in np.nonzero(w)[0]: q=x[t].astype(np.float64); m=q.max(); q=q[j[t]]-m-np.log(np.exp(q-m).sum()); r[n].append((np.exp(v[t])*(v[t]-q)).sum())
        del x
if by=='ane' and not share[0]: sys.exit('the Neural Engine was not used')
print(pathlib.Path(a[1]).name,by+(f' ({100*share[0]/share[1]:.0f}% of expert work)' if by=='ane' else '')+':',' | '.join(f'{n} {np.mean(x):.4f} ({len(x)} tokens)' for n,x in r.items()))
