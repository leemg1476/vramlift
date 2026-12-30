"""Offline checks for the Qwen4 artifacts and the single-request comparison."""
import csv
import hashlib
import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "qwen4"


def module(name):
    spec = importlib.util.spec_from_file_location("qwen4_" + name, CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


samples = module("samples")
compare = module("compare")
install = module("install")


class Qwen4Panels(unittest.TestCase):
    def test_shard_identity_and_coverage(self):
        self.check_manifest(samples.MANIFEST, 241270784)
        self.check_manifest(samples.IQ4_XS, 207880192)
        self.assertIn("UD-IQ4_XS", samples.IQ4_XS["shard"])
        self.assertEqual({(x["gate"]["format"], x["up"]["format"], x["down"]["format"])
                          for x in samples.IQ4_XS["layers"]}, {("IQ4_XS", "IQ4_XS", "Q4_K")})

    def check_manifest(self, manifest, expected):
        self.assertEqual(manifest["repository"], "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(manifest["revision"], "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda")
        self.assertEqual([x["layer"] for x in manifest["layers"]], list(range(40)))
        self.assertEqual(sum(x["experts"] for x in manifest["layers"]), 122)
        intervals = []
        for layer in manifest["layers"]:
            self.assertEqual(layer["first_expert"], 0)
            for role in ("gate", "up", "down"):
                panel = layer[role]
                block = {"IQ4_XS": 136, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}[panel["format"]]
                self.assertEqual(panel["bytes"], 4096 * block * layer["experts"])
                self.assertRegex(panel["sha256"], r"^[a-f0-9]{64}$")
                intervals.append((panel["offset"], panel["offset"] + panel["bytes"]))
        intervals.sort()
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])))
        self.assertEqual(sum(b-a for a, b in intervals), expected)

    def test_local_range_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shard = root / "shard"
            shard.write_bytes(b"0123456789")
            info = dict(layer=4, up=dict(offset=3, bytes=4, sha256=hashlib.sha256(b"3456").hexdigest()))
            self.assertEqual(samples.extract(root, info, "up", shard), 4)
            (root / "04_up.bin").write_bytes(b"3457")
            with self.assertRaises(ValueError):
                samples.extract(root, info, "up")

    def test_real_panel_totals(self):
        self.check_totals(samples.MANIFEST, "host.csv", {
            "gu_bytes": 149422080, "packed_bytes": 145898177,
            "literal_rows": 916, "short_headers": 122680,
            "trial0_zero_columns": 13811, "trial0_column_bytes": 74906112, "down_bytes": 91848704})
        self.check_totals(samples.IQ4_XS, "host-iq4-xs-msvc.csv", {
            "gu_bytes": 135921664, "packed_bytes": 134921291,
            "literal_rows": 7945, "short_headers": 116695,
            "trial0_zero_columns": 13764, "trial0_column_bytes": 59863040, "down_bytes": 71958528})

    def check_totals(self, manifest, name, counts):
        path = ROOT / "results" / "qwen4-35b-a3b" / name
        with path.open(encoding="ascii", newline="") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 40)
        for row, src in zip(data, manifest["layers"]):
            self.assertEqual(int(row["layer"]), src["layer"])
            self.assertEqual(row["gate_up"], src["gate"]["format"])
            self.assertEqual(row["gate_up"], src["up"]["format"])
            self.assertEqual(row["down"], src["down"]["format"])
            self.assertEqual(int(row["experts"]), src["experts"])
            self.assertEqual(int(row["gu_bytes"]), src["gate"]["bytes"] + src["up"]["bytes"])
            self.assertEqual(int(row["down_bytes"]), src["down"]["bytes"])
            self.assertEqual(int(row["gu_equal"]), 4 * src["experts"] * 1024)
            self.assertEqual(int(row["down_equal"]), 4 * src["experts"] * 2048)
            self.assertLess(int(row["packed_bytes"]), int(row["gu_bytes"]))
        for key, count in dict(counts, gu_equal=499712, down_equal=999424).items():
            self.assertEqual(sum(int(r[key]) for r in data), count)

    def test_installation_anchors(self):
        diff = (CODE / "strata.patch").read_text(encoding="utf-8")
        paths = re.findall(r"^\+\+\+ b/engine/(.+)$", diff, re.M)
        self.assertEqual(set(paths), set(install.INPUTS))
        for name in install.SOURCES + install.HEADERS:
            self.assertTrue((CODE / name).is_file())
        self.assertEqual(diff.count("d.vl_cache->prepare("), 2)
        for name in ("copy_ff", "try_down"):
            self.assertEqual(diff.count(f"::vramlift::q4::{name}("), 2)


class Qwen4Comparison(unittest.TestCase):
    stdout = "output  : 7 3 9\nwindow sizes   T1:3 T2:0 (min draft probability 0.10)\n" \
             "decode                   3 tokens in 150.0 ms  ->  20.00 tok/s\n"
    stats = "vramlift-account: jobs=8 gu=1000 down=700\n"
    tier = "vramlift: candidates=8 admission_reads=200 gu_hits=3 gu_checks=1 " \
           "gu_avoided=500 down_extra=-20 failed=0\n"

    def test_matched_slots_and_lengths(self):
        log = "strata generate: expert cache 4096 slots, 6.50 GiB of VRAM; policy is\n"
        a = compare.parse_run(self.stdout, log + self.stats, patched=False)
        self.assertEqual(compare.require_matched([a, a, a], 3, 4096), 4096)
        for other in (dict(a, primary_slots=4080), dict(a, ids=[1]), {"ids": a["ids"]}):
            with self.assertRaises(ValueError):
                compare.require_matched([a, a, other], 3, None)
        with self.assertRaises(ValueError):
            compare.require_matched([a, a, a], 3, 4080)

    def test_accounting(self):
        base = compare.parse_run(self.stdout, self.stats, patched=False)
        self.assertEqual(base["cpu_expert_logical_bytes"], 1700)
        data = compare.parse_run(self.stdout, self.stats + self.tier, patched=True)
        self.assertEqual(data["ids"], [7, 3, 9])
        self.assertEqual(data["tok_s"], 20)
        self.assertEqual(data["cpu_expert_logical_bytes"], 1380)

    def test_same_prefix_uses_argmax_differences(self):
        out = self.stdout + "follow    1 of 3 emitted tokens differ from the argmax\n"
        s = self.tier.replace("gu_checks=1", "gu_checks=3").replace("gu_avoided=500", "gu_avoided=0")
        data = compare.parse_run(out, self.stats + s, patched=True, follow=True)
        self.assertEqual(data["match_count"], 2)
        with self.assertRaises(ValueError):
            compare.parse_run(out, self.stats + self.tier, patched=True, follow=True)

    def test_no_silent_fallback_or_speculation(self):
        for bad in ("", self.tier.replace("failed=0", "failed=1"),
                    self.tier.replace("gu_hits=3", "gu_hits=0")):
            with self.assertRaises(ValueError):
                compare.parse_run(self.stdout, bad, patched=True)
        for bad in (self.stdout.replace("T2:0", "T2:2"), self.stdout.replace("T1:3", "T1:2"),
                    self.stdout.replace("3 tokens", "4 tokens")):
            with self.assertRaises(ValueError):
                compare.parse_run(bad, self.tier, patched=True)


if __name__ == "__main__":
    unittest.main()
