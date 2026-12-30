"""Train unrestricted per-expert rows and biases with soft top-k distillation."""
import ctypes as ct
import time
import numpy as np
from core_profile import train_rows,out
import mlx.core as mx

ptr=ct.c_void_p
lib=ct.CDLL('/tmp/ink-core.dylib')
lib.replay.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ptr]
lib.replay.restype=None
caps=[534,867,1199]

def collect(layers):
    xs=[];hs=[]
    count=np.zeros(3072)
    error=np.zeros(3072)
    miss=np.zeros((3,3072),np.int64)
    for row in train_rows():
        with np.load(out/('profile-'+row['name']+'.npz')) as r:
            e,p,x,err=r['e'],r['p'],r['x'],r['err']
        ids=(e+layers[None,:,None]*128).reshape(-1)
        count+=np.bincount(ids,minlength=3072)
        error+=np.bincount(ids,weights=err.ravel(),minlength=3072)
        h=np.empty((3,len(x),48,128),np.uint8)
        for i,c in enumerate(caps):
            lib.replay(c,len(x),e.ctypes.data,p.ctypes.data,h[i].ctypes.data,miss[i].ctypes.data)
        xs.append(x)
        hs.append(h)
    # Prefer low total output disturbance per byte avoided, with shrinkage for rare experts.
    uncertainty=(error+32*error.sum()/count.sum())/(count+32)
    cost=(uncertainty*(count+32))/(miss/miss.sum(1,keepdims=True)).mean(0).clip(1e-10)
    order=np.argsort(cost)
    rank=np.argsort(order).reshape(24,128)
    print('coverage',int((count>0).sum()),'activations',int(count.sum()),'error percentiles',
          np.percentile(uncertainty,[5,50,95]))
    for n in [96,384,768]:
        print(n,'read share',miss[:,order[:n]].sum(1)/miss.sum(1),'error share',error[order[:n]].sum()/error.sum())
    np.savez(out/'sensitivity.npz',count=count,error=error,miss=miss,rank=rank,distortion=uncertainty)
    return np.concatenate(xs),np.concatenate(hs,axis=1),rank,uncertainty.reshape(24,128)

def fit(x,h,original,bias,low,importance,rng):
    # All 128 x 2304 entries train independently. Extra columns are bias,
    # current-residency gain and the slope of that gain across memory budgets.
    n=len(x)
    x=mx.array(x)
    h=mx.array(h)
    W=mx.array(original)
    b=mx.array(bias)
    size=mx.array(np.where(low,11/13,1).astype(np.float32))
    protect=mx.array(np.clip(importance/.07,.5,2).astype(np.float32))
    t=mx.zeros((128,2307))
    lr=mx.array(np.r_[np.full(2304,1.5e-6),2e-5,6e-5,2e-5].astype(np.float32))
    def loss(t,x,hot,cap):
        ref=x@W.T
        base=mx.sigmoid(ref)+b
        sorted_key=mx.sort(base,axis=1)
        border=.5*(sorted_key[:,-8:-7]+sorted_key[:,-9:-8])
        soft=mx.sigmoid((base-border)/.012)
        z=x@t[:,:2304].T
        y=mx.sigmoid(ref+z)+b+t[:,2304]+hot*(t[:,2305]+cap*t[:,2306])
        proposal=mx.sigmoid((y-border)/.012)
        # Soft inclusion approximation, preserving total expected membership.
        proposal=proposal*soft.sum(-1,keepdims=True)/(proposal.sum(-1,keepdims=True)+1e-8)
        locality=((proposal-soft)*(1-hot)*size).sum(-1)
        distortion=((proposal-soft)**2*protect).sum(-1)
        return (distortion+.32*locality+2*(z*z).mean(-1)+40*((y-base)**2).sum(-1)).mean()
    grad=mx.value_and_grad(loss)
    m=0.;v=0.
    for i in range(1,385):
        idx=mx.array(rng.integers(n,size=512,dtype=np.int32))
        c=mx.array(rng.integers(3,size=512,dtype=np.int32))
        l,g=grad(t,x[idx].astype(mx.float32),h[c,idx].astype(mx.float32),c[:,None].astype(mx.float32)-1)
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        t=t-lr*(1-.8*i/384)*(m/(1-.9**i))/(mx.sqrt(v/(1-.999**i))+1e-8)
        mx.eval(t,m,v,l)
    a=np.asarray(t)
    assert np.isfinite(a).all() and np.count_nonzero(a[:,:2304])>290000
    return a,float(l)

if __name__=='__main__':
    mx.set_cache_limit(1024**3)
    orig=np.load(out/'original.npz')
    layers=orig['layers'].astype(np.int32)
    x,h,rank,imp=collect(layers)
    rng=np.random.default_rng(1907)
    params=[]
    start=time.monotonic()
    for i in range(24):
        visits=np.where(layers==i)[0]
        xx=x[:,visits].reshape(-1,2304)
        hh=h[:,:,visits].reshape(3,-1,128)
        t,l=fit(xx,hh,orig['w'][i],orig['bias'][i],rank[i]<384,imp[i],rng)
        params.append(t)
        print(i,'n',len(xx),'loss',l,'rms',np.sqrt(np.mean(t[:,:2304]**2)),'hit',t[:,2305].mean(),'elapsed',time.monotonic()-start)
    a=np.stack(params)
    np.savez(out/'trained.npz',delta=a,w=orig['w']+a[:,:,:2304],bias=orig['bias']+a[:,:,2304],rank=rank)
