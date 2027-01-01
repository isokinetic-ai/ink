"""Independent baseline and causality checks for compiled route tools."""
import csv
import random
import subprocess
import tempfile
import unittest
from pathlib import Path


class PredictorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        for name in ['route_oracle','route_predict']:
            subprocess.run(['c++','-O2','-std=c++17',Path(__file__).with_name(name+'.cpp'),
                            '-o',cls.d/name],check=True)
        rng=random.Random(713)
        def trace(n):
            return b''.join(bytes([1]+sum([rng.sample(range(128),8) for _ in range(48)],[])) for _ in range(n))
        cls.first=cls.d/'first.bin'
        cls.whole=cls.d/'whole.bin'
        cls.first.write_bytes(trace(96))
        suffix=bytearray(trace(20))
        suffix[::385]=bytes(20)
        cls.whole.write_bytes(cls.first.read_bytes()+suffix)
        cls.table=cls.d/'table'
        cls.command('route_predict','fit',cls.table,cls.whole)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def command(cls,name,*args):
        return subprocess.check_output([cls.d/name,*args])

    def test_prefix(self):
        def mask(path):
            return self.command('route_predict','mask','-',path)
        x=mask(self.first)
        self.assertEqual(len(x),96*384)
        self.assertEqual(x,mask(self.whole)[:len(x)])
        self.assertGreater(x.count(0),0)
        self.assertTrue(all(v for i,v in enumerate(x) if i%8<6))

    def test_future_suffix_does_not_change_online_misses(self):
        def online(path):
            output=self.command('route_predict','test',self.table,path)
            return {(row['gib'],row['policy']):(row['am'],row['skips'],row['tail'])
                    for row in csv.DictReader(output.decode().splitlines()) if row['policy']!='oracle'}
        self.assertEqual(online(self.first),online(self.whole))

    def test_replay(self):
        ref={r['gib']:r for r in csv.DictReader(self.command('route_oracle',self.first).decode().splitlines())}
        rows=list(csv.DictReader(self.command('route_predict','test',self.table,self.first).decode().splitlines()))
        self.assertEqual(len(rows),45)
        for row in rows:
            policy=row['policy']
            base=ref[row['gib']]
            if policy in ['lru','oracle']:
                self.assertEqual(row['misses'],base[policy])
            if not policy.startswith('cold'):
                self.assertGreaterEqual(int(row['misses']),int(base['oracle']))
                self.assertEqual(int(row['skips']),0)
            if policy=='cold6' and row['gib']=='2.0':
                mask=self.command('route_predict','mask','-',self.first)
                self.assertEqual(int(row['skips']),mask.count(0))
            self.assertEqual(row['misses'],row['am'])


if __name__=='__main__':
    unittest.main()
