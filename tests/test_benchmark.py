"""Exercise the actual traces, including rejection of corrupted benchmark data."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import verify
import lane_check


class ArchivedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = TemporaryDirectory()
        cls.bundle = Path(cls.work.name) / "copy"
        shutil.copytree(verify.ARCHIVE, cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_metrics(self):
        result = verify.verify(self.bundle, archive=True)
        self.assertEqual(result["matching_decode_positions"], 1436)
        self.assertEqual(result["cap_MiB"], 12287)
        self.assertEqual(result["vramlift_peak_MiB"] - result["stock_peak_MiB"], 364)
        self.assertGreater(result["min_reduction_pct"], 50)
        self.assertAlmostEqual(result["decode_speedup"], 1.93849858, places=7)
        self.assertAlmostEqual(result["prefill_plus_decode_speedup"], 1.43808285, places=7)

    def expect_rejection(self, name, mutate, what):
        path = self.bundle / "combo28" / name
        old = path.read_bytes()
        try:
            path.write_bytes(mutate(old))
            with self.assertRaisesRegex(ValueError, what):
                verify.verify(self.bundle, archive=True)
        finally:
            path.write_bytes(old)

    def test_first_token_matters_even_if_excluded_from_speed(self):
        def alter(raw):
            record = json.loads(raw)
            record["gen_ids"][0] += 1
            return json.dumps(record).encode()
        self.expect_rejection("sky.gen.json", alter, "trajectories differ")

    def test_cap(self):
        def alter(raw):
            record = json.loads(raw)
            record["nvml"]["guard"]["cap_MiB"] = 15360
            return json.dumps(record).encode()
        self.expect_rejection("run.json", alter, "VRAM cap")

    def test_trace_line(self):
        def alter(raw):
            rows = raw.splitlines(keepends=True)
            values = rows[500].split(b",")
            values[6] = str(int(values[6]) + 64).encode()
            rows[500] = b",".join(values)
            return b"".join(rows)
        self.expect_rejection("read.csv", alter, "Read-set mismatch")

    def test_missing_step(self):
        self.expect_rejection("read.csv", lambda b: b"".join(b.splitlines(keepends=True)[:-17]),
                              "Incomplete weight trace")

    def test_lane_order(self):
        for blocks in range(1, 79):
            lane_check.validate(blocks, (0, 1, 2, 3, 6652, 6653, 6654, 6655,
                                         19964, 19965, 19966, 19967))


if __name__ == "__main__":
    unittest.main()
