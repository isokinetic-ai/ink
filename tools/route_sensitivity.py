"""Teacher-forced logit sensitivity to a frozen rank mask. No training or live cache."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from long_routes import Model, coding, external, digest, encode


class MaskedModel(Model):
    def _route(self, layer, mlp):
        parent = super()._route(layer, mlp)

        def route(x):
            ids, weights = parent(x)
            if 'keep' in self.policy:
                assert self.visit_layers[self.visit] == layer
                weights = weights*self.policy['keep'][:,self.visit,:]
                weights = weights/weights.sum(-1,keepdims=True)*mlp.route_scale
                self.visit += 1
            return ids, weights
        return route


def main(root, exe):
    model = MaskedModel()
    mx = model.mx
    print('session,policy,positions,agree,kl_sum',flush=True)
    for source, groups in [(coding,['coding']),(external,['commons','chat'])]:
        wanted = {}
        for group in groups:
            for path in sorted((root/'long').glob(group+'-*.json')):
                if sum(p.stem.startswith(group) for p in wanted.values())>=4:
                    break
                modes=np.fromfile(path.with_suffix('.bin'),np.uint8).reshape(-1,385)[:,0]
                if modes[1:].sum()>=64:
                    wanted[json.loads(path.read_text())['session']]=path
        for domain,repo,sid,seq in source(root):
            path = wanted.pop(digest(sid),None)
            if not path:
                continue
            ids,modes=encode(model,seq,4096)
            data=np.fromfile(path.with_suffix('.bin'),np.uint8).reshape(-1,385)
            assert np.array_equal(modes,data[:,0])
            assert hashlib.sha256(ids.tobytes()).hexdigest()==json.loads(path.read_text())['tokens']
            length=next(n for n in (1024,2048,3072,4096) if sum(modes[1:n])>=64)
            ids,modes=ids[:length],modes[:length]
            keep=np.frombuffer(subprocess.check_output([exe,'mask','-',path.with_suffix('.bin')]),np.uint8)
            keep=keep.reshape(-1,48,8)[:length]
            positions=np.flatnonzero(modes[1:])
            subset=np.zeros(len(ids),int)
            subset[positions[np.linspace(0,len(positions)-1,min(128,len(positions)),dtype=int)]]=1
            ref=model.log_probs(ids,subset,{'top_k':8}).astype(mx.float32)
            mx.eval(ref)
            for label,policy in [('cold6',{'top_k':8,'keep':mx.array(keep)}),('top6',{'top_k':6})]:
                model.visit=0
                lp=model.log_probs(ids,subset,policy).astype(mx.float32)
                if label=='cold6':
                    assert model.visit==48
                agree=mx.sum(mx.argmax(ref,-1)==mx.argmax(lp,-1))
                # Masked vocabulary entries have log probability -inf in both models.
                kl=mx.sum(mx.where(mx.isfinite(ref),mx.exp(ref)*(ref-lp),0.0))
                mx.eval(agree,kl)
                assert np.isfinite(float(kl))
                print(path.stem,label,subset.sum(),int(agree),float(kl),sep=',',flush=True)
                mx.clear_cache()
            if not wanted:
                break


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
