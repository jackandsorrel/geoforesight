import json
import os
import tempfile
import unittest

import numpy as np

from geoforesight.cache_dataset import VggtCache, load_episode, save_episode


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.suite = "libero_test"
        self.key = "TASK__demo_0"
        self.suite_dir = os.path.join(self.tmp.name, self.suite)
        os.makedirs(self.suite_dir)
        rng = np.random.default_rng(7)
        self.F = rng.normal(size=(12, 2, 2, 2, 2048)).astype(np.float32)
        self.P = rng.normal(size=(12, 2, 2, 2, 3)).astype(np.float32)
        meta = {"suite": self.suite, "key": self.key, "num_frames": 12, "grid": 2}
        save_episode(os.path.join(self.suite_dir, self.key), self.F, self.P, meta, dtype="int8")
        with open(os.path.join(self.suite_dir, "index.json"), "w") as f:
            json.dump({self.key: {"file": self.key, "num_frames": 12}}, f)
        with open(os.path.join(self.suite_dir, "rlds_index.json"), "w") as f:
            json.dump({"train": [self.key]}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_int8_roundtrip_and_mmap(self):
        loaded, points, meta = load_episode(os.path.join(self.suite_dir, self.key))
        self.assertEqual(loaded.shape, self.F.shape)
        self.assertEqual(meta["dtype"], "int8")
        self.assertLess(np.max(np.abs(loaded - self.F)), 0.05)
        np.testing.assert_allclose(points, self.P, atol=1e-3)

        cache = VggtCache(self.tmp.name)
        self.assertEqual(cache.key_from_rlds(self.suite, 0), self.key)
        out = cache.get(self.suite, self.key, t=9, horizon=8, change_weighting=False)
        np.testing.assert_array_equal(out["valid"], np.array([1, 1, 0, 0, 0, 0, 0, 0], np.float32))
        np.testing.assert_allclose(out["F_future"][:2], loaded[10:12], atol=1e-6)
        np.testing.assert_array_equal(out["F_future"][2:], 0)
        np.testing.assert_array_equal(out["w"], 1)

    def test_bad_rlds_index_raises(self):
        cache = VggtCache(self.tmp.name)
        with self.assertRaises(IndexError):
            cache.key_from_rlds(self.suite, 1)


if __name__ == "__main__":
    unittest.main()
