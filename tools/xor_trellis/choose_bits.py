"""Bits for every expert under a memory limit: 0 (removed), 1, 1.25, 1.6, 2 or 4.

  choose_bits.py IMPORTANCE.npz OUT.json [--cache MB] [--formats 0,q10,q125,tq15,x20,q4] [--ms LIMIT]

An expert's bits cost memory while it is loaded and a read whenever it comes back, so the price of a byte differs per expert: the rare ones cost
reads, the busy ones memory. On saved routes, a cache that keeps an expert for G tokens after its last use holds a known share of each expert and
misses a known number of times. An expert's damage is its share of the 1-bit model's loss (importance.py), scaled by how much of that loss each
format leaves when all experts use it (LEFT, measured with quality.py). Removing is only allowed for the experts listed in --free, which were tested
as a group: estimates of removals one at a time were far too low, since several of a token's experts can be missing at once. The best choice
for a limit on time is then the cheapest format per expert at one exchange rate between damage and time. Tuned on the profile traces, reported on
the test traces. Time a token on the Neo: 18.2 ms + unpacking and multiplying (US, measured there) + 0.58 ms per MB read, fitted to its speeds with uniform
1, 1.25 and 1.6-bit experts.
"""
import sys,json,argparse,pathlib,numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('importance'); ap.add_argument('out'); ap.add_argument('--cache',type=float,default=1600); ap.add_argument('--formats',default='0,q10,q125,x15p3,x20'); ap.add_argument('--free',help='mix file whose removed experts may be removed'); ap.add_argument('--ms',type=float,default=0); A=ap.parse_args()
BITS={'0':0,'q10':1.065,'q125':1.315,'x15p2':1.565,'x15p3':1.565,'tq15':1.627,'x20':2.065,'q4':4.5}   # stored
# of the loss at 1 bit, by kind of text, with the original dense weights (quality.py)
LEFT={k:dict(zip(('chat','general','code','agent'),v)) for k,v in {'0':[0]*4,'q10':[1]*4,'q125':[.66,.66,.28,.39],'x15p2':[.34,.36,.19,.20],'x15p3':[.27,.33,.06,.10],'tq15':[.34,.18,.45,.26],'x20':[.11,.04,.01,.01],'q4':[0]*4}.items()}
US={'0':0,'q10':128,'q125':145,'x15p2':157,'x15p3':165,'tq15':192,'x20':204,'q4':340}   # one visit, four experts, on the Neo
F=A.formats.split(','); TU=np.array([US[f]/4000 for f in F]); MB=np.array([BITS[f]*3*2304*1152/8e6 for f in F])
z=np.load(A.importance); us=z['use'].reshape(len(z['use']),3072); kd,tok=z['kind'],z['tokens']; K=range(len(z['kinds'])); sh=z['share'].reshape(-1,3072).astype(float)
mean=np.array([z['total'][kd==k].mean() for k in K]); sh/=mean[kd][:,None]   # every kind of text counts the same
free=np.zeros(3072,bool) if not A.free else (lambda q:(np.array(q['pick'])==q['formats'].index('0')).ravel())(json.load(open(A.free)))
def damage(rows,_=None):   # [kind, format, expert], all at 1 bit = 1. Half an expert's share, half its use: this predicted the measured loss of four mixes within .03, shares alone were up to .10 too low
    o=[]
    for k in K:
        r=rows[kd[rows]==k]; u=us[r].mean(0); x=np.maximum(sh[r].mean(0),0); x=.5*x/x.sum()+.5*u/u.sum()
        o.append(np.stack([x*LEFT[i][str(z['kinds'][k])]+(np.where(free,0,1e3) if i=='0' else 0) for i in F]))
    return np.stack(o)
w=np.ones(len(K)); value=lambda kl:kl.mean(0).T
every=np.arange(len(kd)); A1,A2=every[every//4%2==0],every[every//4%2==1]; kl=damage(every); D=value(kl); Dh=value(damage(A1)); kl2=damage(A2)
ids=np.load('training_data/expert_routing/ids.npz'); sch=ids['sched'][:,0]; r4=np.load('training_data/expert_prefetch/r4_val.npz'); a=np.cumsum([0,*r4['n']])
def traces(p):
    n=[k for k in ids.files if k[0]==p and k[1:].isdigit()]; o=[(str(ids[p+'dom'][int(k[1:])]),ids[k][:,:,:4],ids[p+'g'+k[1:]]) for k in n]
    c=slice(0,a[30]) if p=='p' else slice(a[30],a[60]); return o+[('chat',r4['ids'][c],np.ones(c.stop-c.start,bool))]
GAPS=np.unique(np.concatenate([[0],np.geomspace(.02,4000,120)]))
def profile(tr):   # per gap and expert: share of the time in memory, reads per written token
    occ,mis,T,N=np.zeros((len(GAPS),3072)),np.zeros((len(GAPS),3072)),0,0
    for _,x,g in tr:
        n=len(x); key=(sch[None,:,None]*128+x.astype(int)).reshape(-1); t=(np.arange(n*48)/48).repeat(4); wr=np.repeat(g,48*4); o=np.lexsort((t,key)); k,s,wr=key[o],t[o],wr[o]; same=np.r_[k[1:]==k[:-1],False]; nx=np.where(same,np.r_[s[1:],0],n); gap=nx-s
        back=np.r_[False,same[:-1]]; pg=np.r_[0,gap[:-1]]
        for i,G in enumerate(GAPS): occ[i]+=np.bincount(k,np.minimum(gap,G),3072); m=back&wr&(pg>G); mis[i]+=np.bincount(k[m],minlength=3072)
        T+=n; N+=g.sum()
    return occ/T,mis/max(1,N)
def at(p,mb):   # LRU with these sizes: (gap, MB read a token, experts read a token, reads saved per extra MB of memory)
    occ,mis=p; c=occ@mb; r=mis@mb; i=min(int(np.searchsorted(c,A.cache)),len(GAPS)-1); 
    if c[-1]<=A.cache: return len(GAPS)-1,r[-1],mis[-1].sum(),0.
    q=(A.cache-c[i-1])/(c[i]-c[i-1]); lo,hi=max(0,i-4),min(len(GAPS)-1,i+3); return i,r[i-1]+q*(r[i]-r[i-1]),(mis[i-1]+q*(mis[i]-mis[i-1])).sum(),(r[lo]-r[hi])/(c[hi]-c[lo])
def lru(tr,mb):   # the real thing, to check the estimate
    import collections
    size=mb.tolist(); tot=n=0
    for _,x,g in tr:
        c=collections.OrderedDict(); used=0; seen=set()
        for row,wr in zip((sch[None,:,None]*128+x.astype(int)).tolist(),g.tolist()):
            n+=wr
            for v in row:
                for k in v:
                    if k in c: c.move_to_end(k)
                    else:
                        c[k]=1; used+=size[k]
                        if wr and k in seen: tot+=size[k]
                        seen.add(k)
                        while used>A.cache: q,_=c.popitem(last=False); used-=size[q]
    return tot/n
P,Q=traces('p'),traces('t'); C=pathlib.Path('eval_runs/xor_trellis/reuse.npz')   # the profiles take 25 s
if not C.exists(): (o,m),(u,v)=profile(P),profile(Q); np.savez(C,o=o,m=m,u=u,v=v)
c=np.load(C); pp,pq=(c['o'],c['m']),(c['u'],c['v']); ms=lambda pick,r,p=pq:18.2+(p[1][0]*TU[pick]).sum()+.58*r
def show(name,pick,check=False):
    mb=MB[pick]; _,r,m,_=at(pq,mb); d=(kl[:,pick,np.arange(3072)]*w[:,None]).sum(1); cnt=' '.join(f'{x}:{(pick==i).sum()}' for i,x in enumerate(F)); print(f'{name:10s} damage {d.mean():.3f} '+'/'.join(f'{x:.2f}' for x in d)+f' | {mb.sum():.0f} MB, {m:.1f} reads, {r:.1f} MB a token, {1000/ms(pick,r):.1f} tok/s'+(f' (LRU {lru(Q,mb):.1f} MB)' if check else '')+f' | {cnt}',flush=True); return ms(pick,r)
print('kinds',[str(k) for k in z['kinds']],len(kd),'windows | all at 1 bit = 1')
for i,x in enumerate(F):
    if x!='0': show('all '+x,np.full(3072,i),x in('q10','tq15'))
def choose(rate,D):   # damage worth one ms a token
    pick=np.full(3072,F.index('q10'))
    for n in range(40):
        i,_,_,save=at(pp,MB[pick]); price=.58*rate*(pp[1][i]+save*pp[0][i]); new=np.argmin(D+price[:,None]*MB[None]+rate*pp[1][0][:,None]*TU[None],1)
        if (new==pick).all(): break
        k=np.random.default_rng(n).random(3072)<.5; pick=np.where(k,new,pick)
    return pick
for rate in np.geomspace(.001,.1,7):
    p=choose(rate,D); show(f'{rate:.4f}',p); h=choose(rate,Dh); d=(kl2[:,h,np.arange(3072)]*w[:,None]).sum(1); print(f'           chosen on one half: damage {d.mean():.3f} on the other, {1000/ms(h,at(pq,MB[h])[1]):.1f} tok/s')
if A.ms:   # the lowest price of time that keeps to the limit
    lo,hi,best=1e-4,1.,None
    for _ in range(14):
        x=(lo*hi)**.5; p=choose(x,D)
        if ms(p,at(pq,MB[p])[1])<=A.ms: hi,best=x,p
        else: lo=x
    if best is None: raise SystemExit('no mix is that fast')
    json.dump(dict(formats=F,pick=best.reshape(24,128).tolist()),open(A.out,'w')); show('chosen',best,True)
