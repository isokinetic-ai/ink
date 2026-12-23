import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class ClusterTests(unittest.TestCase):
    def test_cache_matches_explicit_eviction(self):
        from cluster_replay import simulator
        rng = np.random.default_rng(2)
        phases = rng.integers(0, 3, size=100, dtype=np.uint8)
        x = rng.integers(0, 12, size=(100, 4), dtype=np.uint16)
        hot = rng.integers(0, 2, size=(3, 12), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            sim = simulator(tmp)
            for capacity in (1, 6, 12):
                for bonus in (0, 3, 12):
                    expected = [0]*3
                    cache = {}
                    for i, key in enumerate(x.ravel()):
                        phase = phases[i//4]
                        if key in cache:
                            expected[phase] += 1
                        elif len(cache) == capacity:
                            del cache[min(cache, key=cache.get)]
                        warm = int(hot[phase, key])
                        cache[key] = (i + warm*bonus, warm)
                    hits = np.zeros(3, dtype=np.int64)
                    sim(100, 4, 12, capacity, bonus, x.ctypes.data, phases.ctypes.data,
                        hot.ctypes.data, hits.ctypes.data)
                    self.assertEqual(expected, hits.tolist())

    def test_all_variants_are_excluded(self):
        from cluster_replay import profiles
        def row(family, n):
            return (family, "code", "swift", None, None, np.full((6, 2), n))
        rows = [row("a", 1), row("a", 2), row("b", 4)]
        for profile in profiles(rows, rows[0])[1:]:
            self.assertIn(profile[0,0], (4, 24))
