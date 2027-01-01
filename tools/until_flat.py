"""When to stop healing: decided by scores on texts it never trains on, not by a number of steps.

Each check gives a KL divergence for every held-out text, by kind. Kinds count the same, as relative changes. A check is better if it beats the
best one by more than min_gain and by more than the noise between texts. After `patience` checks without one, training returns to the best
weights with a third of the learning rate. When that has happened `cuts` times and still nothing improves, it stops. The result is always the
best check, not the last.
"""
import math

class UntilFlat:
    def __init__(s, patience=3, cuts=2, min_gain=.005): s.patience,s.cuts,s.min_gain=patience,cuts,min_gain; s.best=None; s.lr=1.; s.bad=s.n=s.at=0; s.done=0
    def compare(s, new):   # mean relative change against the best check, and its standard error, both from the same texts
        ch=se=0
        for k,b in s.best.items():
            m=sum(b)/len(b); d=[(x-y)/m for x,y in zip(new[k],b)]; a=sum(d)/len(d); ch+=a; se+=sum((x-a)**2 for x in d)/max(1,len(d)-1)/len(d)
        return ch/len(s.best),math.sqrt(se)/len(s.best)
    def check(s, scores):   # {kind: [KL of each text]} -> 'best', 'wait', 'cut' (go back to the best, learn slower) or 'stop'
        s.n+=1
        if s.best is None: s.best=scores; s.at=s.n; s.note='first check'; return 'best'
        ch,se=s.compare(scores); s.note=f'{100*ch:+.2f}% ± {100*se:.2f} against check {s.at}'
        if ch<-max(s.min_gain,se): s.best=scores; s.at=s.n; s.bad=0; return 'best'
        s.bad+=1
        if s.bad<s.patience: return 'wait'
        if s.done==s.cuts: return 'stop'
        s.done+=1; s.bad=0; s.lr/=3; return 'cut'
