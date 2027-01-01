import math,random,unittest
from until_flat import UntilFlat

def run(curve, noise=.01, texts=30, most=200, **kw):   # curve(t, slow) -> KL level; slow is the learning rate factor
    r=random.Random(1); hard={k:[r.uniform(.5,2) for _ in range(texts)] for k in 'abcd'}; u=UntilFlat(**kw); t=0
    for n in range(1,most):
        level=curve(t,u.lr); d=u.check({k:[h*level*(1+r.gauss(0,noise)) for h in v] for k,v in hard.items()})
        if d=='stop': return n,u
        t+=1
    return None,u

class Test(unittest.TestCase):
    def test_keeps_going_while_it_improves(self):
        n,u=run(lambda t,lr:.5+.5*math.exp(-t/20)); self.assertGreater(n,45); self.assertLess(n,140); self.assertGreater(u.at,30)
    def test_stops_when_flat(self):
        n,u=run(lambda t,lr:.5); self.assertEqual(n,10)   # 1 + 3 checks, twice slower, 3 each
    def test_returns_to_the_best_when_it_gets_worse(self):
        n,u=run(lambda t,lr:1-.05*t if t<=5 else .75+.05*(t-5)); self.assertEqual(u.at,6); self.assertIsNotNone(n)
    def test_a_slower_rate_can_help(self):
        n,u=run(lambda t,lr:max(.8,1-.05*t) if lr==1 else max(.6,.8-.01*(t-7))); self.assertGreater(u.at,12)
    def test_one_kind_cannot_hide_the_others(self):
        u=UntilFlat(); u.check({'big':[10.]*20,'code':[.1]*20}); self.assertEqual(u.check({'big':[9.9]*20,'code':[.12]*20}),'wait')
if __name__=='__main__': unittest.main()
