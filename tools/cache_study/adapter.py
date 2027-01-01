"""Isolated cache-aware tail gate. Frozen Inkling, no RL or production export."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from long_routes import Model, coding, external, digest, encode


def sessions(args,model,groups):
    wanted={}
    for group,count in groups.items():
        for i in range(count):
            path=args.root/'long'/f'{group}-{i:03d}.json'
            meta=json.loads(path.read_text())
            wanted[meta['session']]=(path,meta)
    for source in (coding,external):
        for _,_,sid,seq in source(args.root):
            item=wanted.pop(digest(sid),None)
            if item is None:
                continue
            path,meta=item
            ids,modes=encode(model,seq,4096)
            assert hashlib.sha256(ids.tobytes()).hexdigest()==meta['tokens']
            cold=np.frombuffer(subprocess.check_output([args.exe,'mask',path.with_suffix('.bin')]),np.uint8)
            yield path.stem,ids,np.asarray(modes),cold.reshape(-1,48,2)
            if not wanted:
                return
    assert not wanted


class Student(Model):
    def _route(self,layer,mlp):
        base=super()._route(layer,mlp)
        mx=self.mx

        def route(x):
            ids,w=base(x)
            v=self.visit
            self.visit+=1
            assert self.visit_layers[v]==layer
            norm=w/mlp.route_scale
            if self.policy.get('collect'):
                ix=self.policy['ix']
                z,idx,p=x[ix],ids[ix],norm[ix]
                # Local distortion caused by renormalizing after a single drop.
                full=mlp.experts(z,idx,p).astype(mx.float32)
                err=[]
                for j in (6,7):
                    tail=mlp.experts(z,idx[:,j:j+1],p[:,j:j+1]).astype(mx.float32)
                    delta=(tail-full*p[:,j:j+1])/(1-p[:,j:j+1])
                    err.append(mx.sum(delta*delta,-1)/(mx.sum(full*full,-1)+1e-9))
                self.rows.append(mx.concatenate([p,mx.stack(err,1)],1))
            elif 'cold' in self.policy:
                cold=self.policy['cold'][:,v,:]
                if 'theta' in self.policy:
                    theta=self.policy['theta']
                    # Per-visit logits plus per-rank intercept and confidence.
                    score=theta[v]+theta[48:50]+theta[50]*(norm[:,6:]*8-1)+theta[51]*(norm[:,:1]*8-1)
                    drop=cold*(score>self.policy['threshold'])
                else:
                    drop=cold
                self.dropped.append(drop)
                w=mx.concatenate([w[:,:6],w[:,6:]*(1-drop)],1)
                w=w/w.sum(-1,keepdims=True)*mlp.route_scale
            return ids,w
        return route


def collect(args):
    model=Student()
    mx=model.mx
    for name,ids,modes,cold in sessions(args,model,{'dev':20}):
        dst=args.out/(name+'.npz')
        if dst.exists():
            continue
        ix=np.linspace(0,len(ids)-1,256,dtype=np.int32)
        model.rows=[]
        model.visit=0
        model.policy={'top_k':8,'collect':True,'ix':mx.array(ix)}
        h=model.model.model(mx.array(ids[None]))
        data=mx.stack(model.rows,axis=1)
        mx.eval(h,data)
        x=np.asarray(data)
        assert x.shape==(256,48,10) and np.isfinite(x).all()
        np.savez(dst,x=x,cold=cold[ix])
        print(name,x[:,:,8:].mean(),flush=True)
        model.rows=[]
        del data,h
        mx.clear_cache()


def train(args):
    # Expected single-drop distortion + price per cold read retained. Optimize
    # only 52 routing parameters. Frozen weights and activations stay off disk.
    rows=[]
    for i in range(20):
        with np.load(args.out/f'dev-{i:03d}.npz') as data:
            x=data['x']
            t,v,r=np.nonzero(data['cold'])
            rows.append(np.stack([v,r,8*x[t,v,6+r]-1,8*x[t,v,0]-1,x[t,v,8+r]],1))
    data=np.concatenate(rows)
    theta=np.zeros(52)
    rng=np.random.default_rng(713)
    price=.02
    avg=var=0
    for step in range(1,1001):
        v,r,tail,head,err=data[rng.integers(len(data),size=1024)].T
        v,r=v.astype(int),r.astype(int)
        score=theta[v]+theta[48+r]+theta[50]*tail+theta[51]*head
        prob=1/(1+np.exp(-score))
        g=(err-price)*prob*(1-prob)/len(v)
        grad=np.r_[np.bincount(v,g,minlength=48),np.bincount(r,g,minlength=2),g@tail,g@head]
        grad+=.00001*theta
        avg=.9*avg+.1*grad
        var=.999*var+.001*grad**2
        theta-=.03*(avg/(1-.9**step))/(np.sqrt(var/(1-.999**step))+1e-8)
    v,r,tail,head,err=data.T
    score=theta[v.astype(int)]+theta[48+r.astype(int)]+theta[50]*tail+theta[51]*head
    cut=np.median(score)
    print('cold training examples',len(score),'median cutoff',cut,'theta',theta)
    for name,drop in [('rank8',r==1),('adapter',score>cut)]:
        print(name,'skip fraction',drop.mean(),'mean distortion per candidate',(err*drop).mean())
    np.savez(args.out/'gate.npz',theta=theta.astype(np.float32),cut=cut,price=price)


def evaluate(args):
    model=Student()
    mx=model.mx
    fit=np.load(args.out/'gate.npz')
    theta=mx.array(fit['theta'])
    print('session,policy,positions,agree,kl_sum,cold,skipped,tokens',flush=True)
    groups={'coding':4,'commons':4,'chat':4}
    for name,ids,modes,cold in sessions(args,model,groups):
        n=next(k for k in [1024,2048,3072,4096] if modes[1:k].sum()>=64)
        ids=ids[:n]
        ix=np.flatnonzero(modes[1:n])
        mask=np.zeros(n,int)
        mask[ix[np.linspace(0,len(ix)-1,min(128,len(ix)),dtype=int)]]=1
        model.visit=0
        ref=model.log_probs(ids,mask,{'top_k':8}).astype(mx.float32)
        mx.eval(ref)
        flags=mx.array(cold[:n].astype(np.float32))
        for label,p in [('rank8',{'cold':flags*mx.array([0.,1.])}),
                        ('adapter',{'cold':flags,'theta':theta,'threshold':float(fit['cut'])}),
                        ('both',{'cold':flags})]:
            model.visit=0
            model.dropped=[]
            lp=model.log_probs(ids,mask,{'top_k':8,**p}).astype(mx.float32)
            assert model.visit==48
            kl=mx.sum(mx.where(mx.isfinite(ref),mx.exp(ref)*(ref-lp),0.))
            agree=mx.sum(mx.argmax(ref,-1)==mx.argmax(lp,-1))
            skipped=mx.sum(mx.stack(model.dropped,1))
            mx.eval(kl,agree,skipped)
            assert np.isfinite(float(kl))
            print(name,label,mask.sum(),int(agree),float(kl),cold[:n].sum(),int(skipped),n,sep=',',flush=True)
            model.dropped=[]
            mx.clear_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['collect','train','evaluate'])
    p.add_argument('--root',type=Path,default=Path('eval_runs/routes_public'))
    p.add_argument('--out',type=Path,default=Path('eval_runs/cache_adapter'))
    p.add_argument('--exe',default='/tmp/ink-budget')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    {'collect':collect,'train':train,'evaluate':evaluate}[args.command](args)
