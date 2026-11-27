import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "fixtures" / "windows.json"
        cls.data = json.loads(source.read_text(encoding="utf-8"))

    def test_cross_model_identity_and_partition_coverage(self):
        catalog = self.data["catalog"]
        stable = catalog["stable"]
        self.assertEqual(sorted(v for values in self.data["partitions"].values() for v in values), stable)
        self.assertEqual(len(set(catalog["draft_ids"])), len(stable))
        self.assertNotEqual(stable, catalog["draft_ids"])

    def test_interleaved_retries_same_parent_and_distinct_support(self):
        windows = self.data["windows"]
        self.assertEqual(windows["w-a"]["parent"], windows["w-b"]["parent"])
        self.assertEqual(windows["w-a"]["request"], windows["w-b"]["request"])
        self.assertEqual(self.data["deliveries"].count(["w-a", "calm"]), 2)
        self.assertEqual(len({job["request"] for job in windows.values()}), 2)
        for job in windows.values():
            for part, width in self.data["partitions"].items():
                self.assertEqual(np.asarray(job["scores"][part]).shape, (len(job["tokens"]) + 1, len(width)))
            for row in job["proposal"]:
                if "p" in row:
                    self.assertAlmostEqual(sum(row["p"]), 1.0, places=12)
                    self.assertTrue(set(row["ids"]) <= set(self.data["catalog"]["draft_ids"]))
        self.assertEqual(windows["x-a"]["tokens"][0], self.data["catalog"]["draft_ids"][-1])

    def test_pressure_descriptor_and_random_word_endpoints(self):
        load = self.data["load"]
        self.assertEqual(load["vocabulary"] % load["part_width"], 0)
        full = load["requests"] * (load["positions"] + 1) * load["vocabulary"] * np.dtype("float32").itemsize
        self.assertGreater(full, load["workspace_bytes"])
        words = np.asarray(self.data["words"]["line-7"], dtype=np.uint64)
        self.assertEqual(int(words.max()), 2 ** 32 - 1)
        self.assertEqual(words.min(), 0)
