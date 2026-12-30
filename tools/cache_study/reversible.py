"""Prefix-selected preferred set with confidence escape and structural fallback."""
from joint_model import mx,np
from pathlib import Path
dest=Path('eval_runs/reversible')
dest.mkdir(exist_ok=True,parents=True)
prefix=64
layers=np.r_[0:6,np.tile(np.arange(6,18),3),18:24]

def markers(tok):
    tags=['message_model','message_user','message_system','message_tool','end_message',
          'content_invoke_tool_json','content_text','content_thinking','content_xml','content_model_end_sampling']
    ids=[tok.encode('<|'+tag+'|>',add_special_tokens=False) for tag in tags]
    assert all(len(e)==1 for e in ids)
    return np.array(ids).ravel()

def count(routes):
    return np.bincount((routes+128*layers[None,:,None]).ravel(),minlength=3072)

def preferred(freq,prior,cap):
    s=.90*freq/freq.sum()+.10*prior/prior.sum()
    chosen=np.zeros((24,128),bool)
    np.put_along_axis(chosen,np.argsort(-s.reshape(24,128),axis=1)[:,:4],True,axis=1)
    flat=chosen.ravel()
    flat[np.argsort(-np.where(flat,-1,s))[:cap-96]]=True
    assert flat.sum()==cap and chosen.sum(1).min()>=4
    return chosen

class Carve:
    def adjust(self,l,key,hot):
        # Cold outsiders can always win by exceeding the margin.
        return key-self.margin*(1-self.keep[l])*(1-hot)
    def training(self,routes,prior,cap,protected,penalty):
        self.keep=mx.array(preferred(count(routes[:prefix]),prior,cap).astype(np.float32))[:,None,:]
        self.margin=mx.array((penalty*((np.arange(len(routes))>=prefix)&~protected)).astype(np.float32)[:,None])

class Online(Carve):
    def __init__(self,m,capacities,enable):
        self.tags=markers(m.tok)
        self.caps=np.asarray(capacities)
        self.enabled=np.asarray(enable,bool)
        self.prior=np.load(dest/'prior.npy')
        self.freq=np.zeros((len(self.caps),3072),np.int32)
        self.keep=mx.zeros((24,len(self.caps),128))
        self.t=0
        self.escapes=np.zeros(len(self.caps),int)
        self.protected=np.zeros(len(self.caps),int)
    def before(self,tokens):
        if self.t==prefix:
            self.mask=np.stack([preferred(f,self.prior,int(c)) if c else np.ones((24,128),bool)
                                for f,c in zip(self.freq,self.caps)])
            self.keep=mx.array(self.mask.transpose(1,0,2).astype(np.float32))
        self.active=self.enabled & (self.t>=prefix) & ~np.isin(tokens,self.tags)
        self.protected+=(self.t>=prefix)&self.enabled&~self.active
        self.margin=mx.array((.045*self.active).astype(np.float32)[:,None])
    def observe(self,l,v,ids):
        if self.t<prefix:
            np.add.at(self.freq,(np.arange(len(ids))[:,None],128*l+ids),1)
        else:
            self.escapes+=self.active*(~np.take_along_axis(self.mask[:,l],ids,axis=1)).sum(1)
        if v==47:self.t+=1
