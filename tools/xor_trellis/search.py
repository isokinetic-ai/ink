"""Evolve XOR codes on Gaussian blocks: search.py K V P STATES_LOG2 SECONDS [plain]   (plain: top planes are stored streams)"""
import sys,time,json,numpy as np,mlx.core as mx
sys.path.insert(0,'tools/xor_trellis'); from codec import *
K,V,P,nu=map(int,sys.argv[1:5]); secs=float(sys.argv[5]); plain='plain' in sys.argv
mem=[nu//K+(i<nu%K) for i in range(K)]; pr=structure(K,mem); r=np.random.default_rng(nu*100+K*10+V+P); C=96; full=(1<<(nu+K))-1
def score(M,per,seed):
    x=mx.random.normal((per,128),key=mx.random.key(seed)); X=mx.tile(x,(len(M),1)); q,_=encode(X,K,V,pr,mx.array(outputs(K,V,P,nu,M)),per); e=((X-q)**2).reshape(len(M),-1).mean(1); return -10*np.log10(np.array(e)/float((x*x).mean()))
def fix(M):
    if plain:
        for v in range(V): M[:,v*P]=1<<v
    return M
pool=fix(r.integers(1,full+1,(C,V*P)).astype(np.uint32)); ps=score(pool,48,0); t=time.time(); n=C; g=0
while time.time()-t<secs:
    g+=1; fresh=time.time()-t<secs*.3
    if fresh: M=r.integers(1,full+1,(C,V*P)).astype(np.uint32)
    else:
        a=pool[r.integers(0,24,C)].copy(); 
        for i in range(C):
            for _ in range(r.integers(1,4)): a[i,r.integers(0,V*P)]^=1<<r.integers(0,nu+K)
        M=np.maximum(a,1)
    M=fix(M); q=score(M,48,0); n+=C; pool=np.concatenate([pool,M]); ps=np.concatenate([ps,q]); _,u=np.unique(pool,axis=0,return_index=True); pool,ps=pool[u],ps[u]; o=np.argsort(-ps)[:C]; pool,ps=pool[o],ps[o]
    if g%50==0: ps=score(pool,192,g)   # guard against luck
f=score(pool[:32],2048,99991); o=np.argsort(-f); M=pool[o[0]]
print(json.dumps(dict(K=K,V=V,P=P,mem=mem,masks=[int(x) for x in M],db=round(float(f[o[0]]),3),plain=plain,tried=n)),flush=True)
