import unittest
import numpy as np
from match_output import allocate,audit
from output_report import matched


class BudgetTests(unittest.TestCase):
    def test_quota(self):
        rng=np.random.default_rng(12)
        cold=rng.random((16,48,2))<.35
        cold[0]=False
        cold[1]=True
        weights=rng.random(cold.shape)
        gate=allocate(cold,weights,rng.normal(size=8),1.,.5)
        np.testing.assert_array_equal(gate.sum((1,2)),cold[:,:,1].sum(1))
        self.assertFalse((gate & ~cold).any())
        baseline=allocate(cold,weights,np.zeros(8),0.,1.)
        np.testing.assert_array_equal(baseline[:,:,1],cold[:,:,1])
        self.assertFalse(baseline[:,:,0].any())

    def test_audit(self):
        # Same eight ranks per physical layer, three revisits of the loop.
        routes=np.tile(np.arange(8),(2,48,1))
        mask=np.zeros((2,48,2),bool)
        self.assertEqual(audit(routes,mask),(24*8,0))
        mask[:,:,1]=True
        self.assertEqual(audit(routes,mask),(24*7,0))
        mask[0]=False
        self.assertEqual(audit(routes,mask),(24*8,48))

    def test_match(self):
        rows=np.zeros((2,4,6))
        rows[:,:,4]=[[100,98,106,90],[100,102,110,94]]
        rows[:,:,1]=[[1,2,6,0],[1,2,0,6]]
        mix,f=matched(rows)
        np.testing.assert_allclose(f,[.25,.25])
        np.testing.assert_allclose(mix[:,1],[3,3])
        np.testing.assert_allclose(mix[:,4],100)


if __name__=='__main__':
    unittest.main()
