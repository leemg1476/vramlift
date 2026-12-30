"""Offline checks for the Qwen4 artifacts and the single-request comparison."""
import csv
import hashlib
import importlib.util
import json
import re
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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

    def test_repeatable_placement_across_all_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            opt = SimpleNamespace(output=root, stock=root / "stock", engine=root / "patched",
                                  trunk=root / "trunk", ple=root / "ple", pack=root / "pack",
                                  profile=root / "profile", tokens=root / "prompt", slots=4096,
                                  reserve_mib=1024, max_new=3, context=2048, prefill=128,
                                  workers=5, repeatable=True, direct=True, gpu_down=False, mib=128, after=3,
                                  control=True, timeout=90, equal_iq4_budget=False)
            history = []

            def simulate(cmd, *, env, stdout, stderr, **unused):
                name = Path(stdout.name).parent.name
                history.append(name)
                base = name.startswith("baseline")
                self.assertEqual(Path(cmd[0]), opt.stock if base else opt.engine)
                self.assertEqual(cmd[cmd.index("--pcie-frac")+1], "0")
                for key, expected in [("REPEATABLE", "1"), ("ADAPT_OVERLAP", "0"),
                                      ("PREFILL_CPU_SHARE", "0"), ("SPEC_FIXED", "1")]:
                    self.assertEqual(env["STRATA_" + key], expected)
                self.assertEqual(env.get("VRAMLIFT_QWEN4_MIB"), None if base else "128")
                self.assertEqual(env.get("VRAMLIFT_QWEN4_DIRECT"), None if base else "1")
                self.assertEqual(env.get("VRAMLIFT_QWEN4_GPU_DOWN"), None if base else "0")
                out = self.stdout
                text = "strata: repeatable mode ON (STRATA_REPEATABLE=1): CPU\n"
                text += "strata generate: expert cache 4096 slots, 6.50 GiB\n" + self.stats
                if not base:
                    text += "vramlift: q4_lite gpu_mib=128 graph=1 direct=1\n" + self.tier
                if name == "same_prefix":
                    self.assertEqual(Path(cmd[cmd.index("--spec-follow")+1]).read_text(), "7,3,9")
                    out += "follow    0 of 3 emitted tokens differ from the argmax\n"
                    text = text.replace("gu_checks=1", "gu_checks=3").replace("gu_avoided=500", "gu_avoided=0")
                elif name == "baseline_repeat":
                    out = out.replace("7 3 9", "7 4 9")
                stdout.write(out.encode())
                stderr.write(text.encode())
                return SimpleNamespace(returncode=0)

            with mock.patch.object(compare.subprocess, "run", side_effect=simulate), \
                    mock.patch.dict(compare.os.environ, {"VRAMLIFT_QWEN4_MIB": "256"}), \
                    mock.patch("builtins.print"):
                compare.benchmark(opt, None)
            self.assertEqual(history, ["baseline", "candidate", "same_prefix", "baseline_repeat"])
            report = json.loads((root / "comparison.json").read_text())
            self.assertTrue(report["repeatable_requested"])
            self.assertFalse(report["baseline_sequence_equal"])
            self.assertEqual(report["same_prefix_match"], 1.0)
            self.assertEqual(report["decode_speed_ratio"], 1.0)

    def test_equal_budget_replays_the_larger_cache_reference(self):
        self.assertEqual(compare.budget_slots(4096, 416), 4352)
        self.assertEqual(compare.budget_slots(3104, 2028), 4352)
        for bad in ((None, 416), (4096, 128), (10240, 13), (4096, 0)):
            with self.assertRaises(ValueError):
                compare.budget_slots(*bad)
        args = SimpleNamespace(slots=4096, mib=416, max_new=3, control=True)
        native = dict(ids=[2, 3, 4], primary_slots=4352, tok_s=30, cpu_expert_logical_bytes=400)
        candidate = dict(ids=[2, 3, 5], primary_slots=4096, tok_s=33, cpu_expert_logical_bytes=300,
                         cpu_expert_jobs=10, cpu_expert_gu_bytes=11141120, cpu_expert_down_bytes=5898240)
        audit = dict(ids=[2, 3, 4], primary_slots=4096, match_count=2)
        with mock.patch.object(compare, "run", side_effect=[native, audit, native]) as run, \
                mock.patch("builtins.print"):
            report = compare.compare_budget(args, candidate)
        self.assertEqual(run.call_args_list, [
            mock.call(args, "budget_baseline", slots=4352),
            mock.call(args, "budget_same_prefix", [2, 3, 4]),
            mock.call(args, "budget_repeat", slots=4352),
        ])
        self.assertEqual(report["expert_budget_bytes"], 7072 * 1048576)
        self.assertFalse(report["greedy_sequence_equal"])
        self.assertTrue(report["baseline_sequence_equal"])
        self.assertEqual(report["same_prefix_match"], 2 / 3)
        self.assertEqual(report["cpu_expert_read_reduction"], 0.25)
        self.assertAlmostEqual(report["decode_speed_ratio"], 1.1)
        with self.assertRaises(ValueError):
            compare.compare_budget(args, dict(candidate, cpu_expert_down_bytes=1))
        for bad in (dict(audit, ids=candidate["ids"]), dict(audit, primary_slots=4352)):
            with mock.patch.object(compare, "run", side_effect=[native, bad]), self.assertRaises(ValueError):
                compare.compare_budget(args, candidate)

    def test_desktop_results_recalculate(self):
        path = ROOT / "results" / "qwen4-35b-a3b"
        check = runpy.run_path(str(path / "verify.py"))["measure"]
        with (path / "rtx3060.csv").open(encoding="ascii", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 4)
        for row in rows:
            self.assertGreater(check(row)["speed_ratio"], 0)
        first = check(rows[0])
        self.assertAlmostEqual(first["baseline_tok_s"], 41.07, places=2)
        self.assertAlmostEqual(first["candidate_tok_s"], 32.64, places=2)
        self.assertAlmostEqual(first["same_prefix_pct"], 91.40625)
        with self.assertRaises(ValueError):
            check(dict(rows[0], gu_avoided="123"))
        with self.assertRaises(ValueError):
            check(dict(rows[0], matches="129"))
        with self.assertRaises(ValueError):
            check(dict(rows[0], sequence_equal="yes"))

    def test_desktop_export_and_pooled_metrics(self):
        v = runpy.run_path(str(ROOT / "results" / "qwen4-35b-a3b" / "verify.py"))
        header = v["DESKTOP_HEADER"]
        self.assertIn('string Columns = "' + v["R4_HEADER"] + '"', (CODE / "windows/Result.cs").read_text(encoding="utf-8"))
        raw = ("1 128 4096 128 3 1 3092.2 3468.7 25108 25108 5645 120 6157697024 "
               "133693440 0 5645 128 1 133693440 133693440 3053.7 1")
        row, = v["desktop_rows"]([header, raw])
        self.assertEqual((row["prompt"], row["method"], row["control_equal"]), ("sky", "direct", "yes"))
        self.assertAlmostEqual(v["measure"](row)["read_saving_pct"], 14.08055661)
        other, = v["desktop_rows"]([header, raw.replace("3053.7 1", "- -")])
        self.assertEqual(other["control_ms"], "")
        self.assertEqual(other["control_equal"], "")
        other.update(prompt="travel", baseline_ms="4000", candidate_ms="3000",
                     baseline_jobs="23000", candidate_jobs="23000", matches="127", sequence_equal="no")
        stats = v["summarize"]([row, other])
        self.assertAlmostEqual(stats["speed_ratio"], 7092.2 / 6468.7)
        self.assertAlmostEqual(stats["same_prefix_pct"], 25500 / 256)
        expected = 200 * (6157697024 - 133693440) / ((25108 + 23000) * 1703936)
        self.assertAlmostEqual(stats["read_saving_pct"], expected)
        for bad in ([], [header], ["bad", raw], [header, raw[:-2]], [header, raw + " 9"],
                    [header, raw.replace("1 128", "5 128", 1)], [header, raw[:-1] + "2"]):
            with self.assertRaises(ValueError):
                v["desktop_rows"](bad)
        for fields in (dict(raw_bytes="0"), dict(payload_bytes="1"), dict(control_ms="nan"),
                       dict(baseline_ms="inf"), dict(admission_reads="133693441"),
                       dict(gu_avoided="-1114112"), dict(candidate_jobs="25109")):
            with self.assertRaises(ValueError):
                v["measure"](dict(row, **fields))
        for series in ([], [row, dict(row, tier_mib="416")], [row, dict(row, method="packed")]):
            with self.assertRaises(ValueError):
                v["summarize"](series)

    def test_equal_budget_exports_keep_accuracy_separate(self):
        path = ROOT / "results" / "qwen4-35b-a3b"
        verify = runpy.run_path(str(path / "verify.py"))
        with (path / "rtx3060.csv").open(encoding="ascii", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["tier_mib"] == "416" and r["tokens"] == "256"]
        self.assertEqual([r["prompt"] for r in rows], ["sky", "travel", "code", "coins"])
        stats = verify["summarize"](rows)
        self.assertAlmostEqual(stats["same_prefix_pct"], 100)
        self.assertAlmostEqual(stats["speed_ratio"], 24873.0 / 22460.3)
        self.assertAlmostEqual(stats["read_saving_pct"], 28.09558834)
        # A synthetic larger baseline in reverse order tests pooling without
        # requiring matching greedy paths across two distinct cache layouts.
        base = [dict(r, primary_slots="4352", baseline_ms="6000", baseline_jobs="48000",
                     candidate_jobs="48000", control_ms="6100") for r in reversed(rows)]
        compare_exports = verify["equal_budget"]
        cross = compare_exports(base, rows)
        self.assertNotIn("same_prefix_pct", cross)
        self.assertEqual(cross["expert_budget_mib"], 7072)
        self.assertAlmostEqual(cross["speed_ratio"], 24000 / 22460.3)
        self.assertAlmostEqual(cross["repeated_baseline_ratio"], 24400 / 22460.3)
        self.assertAlmostEqual(cross["faster_baseline_ratio"], 24000 / 22460.3)
        alt = [dict(base[0], control_ms="5600")] + base[1:]
        self.assertAlmostEqual(compare_exports(alt, rows)["faster_baseline_ratio"], 23600 / 22460.3)
        self.assertAlmostEqual(cross["read_saving_pct"], 100 * (1 - 247819796480 / (4*48000*1703936)))
        base[0]["control_equal"] = "no"
        self.assertNotIn("repeated_baseline_ratio", compare_exports(base, rows))
        self.assertNotIn("faster_baseline_ratio", compare_exports(base, rows))
        for invalid in ([], base[:3], base[:3]+base[:1], [dict(r, primary_slots="4351") for r in base],
                        [dict(r, tokens="255", matches="255") for r in base],
                        [dict(r, prompt="custom") for r in base]):
            with self.assertRaises(ValueError):
                compare_exports(invalid, rows)

    def test_full_panel_accounting(self):
        gu, down, slot = compare.IQ4_GU, compare.IQ4_DOWN, compare.IQ4_SLOT
        log = (f"vramlift-account: jobs=8 gu={8*gu} down={8*down}\n"
               f"vramlift-full: admitted=2 down_bytes={2*down} fallback=1\n"
               f"vramlift: candidates=8 admitted=2 gu_raw={2*gu} gu_payload={2*gu} admission_reads={2*slot} "
               f"gu_hits=3 gu_checks=1 gu_avoided={2*gu} down_rows=4096 down_checked_rows=2048 "
               f"down_extra=-{down} failed=0\n")
        result = compare.parse_run(self.stdout, log, patched=True)
        self.assertEqual(result["gpu_down"], dict(admitted_bytes=2*down, fallback_jobs=1, used_jobs=2))
        self.assertEqual(result["cpu_expert_logical_bytes"], 8*slot + down)
        loans = (log + "strata generate: expert cache 4352 slots, 6.90 GiB\n"
                 "vramlift-bind: slots=4352 mapped=3000 limit=1792\n"
                 "vramlift-shared: routes=960 native=952 spills=11 fetched=11 installed=2 "
                 "mapped=3000 staging_reads=6815744\n")
        shared = compare.parse_run(self.stdout, loans, patched=True)
        self.assertEqual(shared["host_expert_logical_bytes"], 23*slot+down)
        for bad in (loans.replace("fetched=11", "fetched=12"), loans.replace("6815744", "1"),
                    loans.replace("native=952", "native=953"), loans.replace("limit=1792", "limit=1"),
                    loans.replace("vramlift-bind:", "missing:")):
            with self.assertRaises(ValueError):
                compare.parse_run(self.stdout, bad, patched=True)
        for bad in (log.replace("fallback=1", "fallback=0"), log.replace("down_extra=-", "down_extra="),
                    log.replace("checked_rows=2048", "checked_rows=2047"), log.replace("admitted=2", "admitted=4")):
            with self.assertRaises(ValueError):
                compare.parse_run(self.stdout, bad, patched=True)
        out = self.stdout.replace("7 3 9", "7 248046 9") + "follow    1 of 3 emitted tokens differ from the argmax\n"
        audit = (log.replace("gu_checks=1", "gu_checks=3").replace(f"gu_avoided={2*gu}", "gu_avoided=0")
                 .replace("checked_rows=2048", "checked_rows=4096").replace(f"down_extra=-{down}", "down_extra=0"))
        trace = audit + "vramlift-diff: position=3\n"
        data = compare.parse_run(out, trace, patched=True, follow=True)
        self.assertEqual((data["first_diff"], data["first_end"]), (3, 2))
        self.assertEqual((data["through_end_tokens"], data["through_end_matches"]), (2, 2))
        for bad in (audit, trace.replace("position=3", "position=4"),
                    trace.replace("checked_rows=4096", "checked_rows=2048")):
            with self.assertRaises(ValueError):
                compare.parse_run(out, bad, patched=True, follow=True)

    def test_desktop_r5_slot_sharing(self):
        v = runpy.run_path(str(ROOT / "results" / "qwen4-35b-a3b" / "verify.py"))
        line = ("1 3 4352 2912 3 3 150.0 125.0 8 8 3 2 2228224 3407872 -589824 3 3 1 "
                "2228224 2228224 153.0 1 4352 4096 2048 1 4096 1 2 2 0 2 11 2 3000 6815744 11")
        row, = v["desktop_rows"]([v["R5_HEADER"], line])
        self.assertEqual(row["method"], "shared")
        metrics = v["summarize"]([row, row])
        self.assertEqual(metrics["same_prefix_pct"], 100)
        self.assertAlmostEqual(metrics["cache_hits_pct"], 37.5)
        self.assertAlmostEqual(metrics["down_fallback_pct"], 100/3)
        self.assertAlmostEqual(metrics["spill_mib_per_token"], 11*1.625/3)
        self.assertAlmostEqual(metrics["weight_h2d_mib_per_token"], 13*1.625/3)
        self.assertAlmostEqual(metrics["admission_mib_per_token"], 2*1.625/3)
        parts = ("cpu_compute", "admission", "staging", "spill")
        self.assertAlmostEqual(sum(metrics[k+"_mib_per_token"] for k in parts),
                               metrics["candidate_mib_per_token"])
        self.assertAlmostEqual(metrics["staging_mib_per_token"], 4*1.625/3)
        self.assertAlmostEqual(metrics["read_saving_before_staging_pct"]-metrics["read_saving_pct"], 50)
        self.assertAlmostEqual(metrics["read_saving_without_restores_pct"]-metrics["read_saving_pct"],
                               100*11/8)
        self.assertAlmostEqual(metrics["common_read_allowance_mib_per_token"],
                               metrics["baseline_mib_per_token"] - 2*metrics["candidate_mib_per_token"])
        suite = [dict(row, prompt=name) for name in v["PROMPTS"][1:]]
        self.assertEqual(v["check_shared_suite"](suite)["same_prefix_pct"], 100)
        for bad in (suite[:-1], suite[::-1], [suite[0], *suite[:-1]],
                    [*suite[:3], dict(suite[3], control_ms="", control_equal="")],
                    [*suite[:3], dict(suite[3], after="4")]):
            with self.assertRaises(ValueError):
                v["check_shared_suite"](bad)
        # Only one installed slot cannot yield four hits in three tokens.
        with self.assertRaises(ValueError):
            v["measure"](dict(row, installed="1", stage_reads="3407872", hits="4", audit_checks="4",
                              down_rows="6144", audit_down="6144", down_extra="-1179648"))
        for name, value in dict(spills="12", audit_spills="13", installed="3", mapped="4353",
                                stage_reads="0", ref_slots="3104", tier_mib="2", audit_checks="2").items():
            with self.assertRaises(ValueError):
                v["measure"](dict(row, **{name: value}))

    def test_r5b_published_measurements(self):
        folder = ROOT / "results" / "qwen4-35b-a3b"
        v = runpy.run_path(str(folder / "verify.py"))
        with (folder / "rtx3060-r5b.txt").open(encoding="ascii") as source:
            rows = v["desktop_rows"](source)
        pooled = v["check_shared_suite"](rows)
        self.assertEqual(pooled["same_prefix_pct"], 100)
        self.assertEqual(pooled["through_end_matches"], 1963)
        self.assertEqual(sum(int(r["tokens"]) for r in rows), 2048)
        self.assertEqual(sum(int(r["spills"]) for r in rows), 37756)
        self.assertEqual(sum(int(r["fallback"]) for r in rows), 28)
        self.assertEqual(round(pooled["read_saving_pct"], 2), 62.98)
        self.assertEqual(round((pooled["speed_ratio"]-1)*100, 2), 11.91)
        self.assertEqual(round((pooled["faster_baseline_ratio"]-1)*100, 2), 9.70)
        for row in rows:
            self.assertEqual(row["control_equal"], "yes")
            self.assertEqual(row["sequence_equal"], "yes")
            self.assertEqual(row["ref_slots"], "4352")
            self.assertEqual(row["primary_slots"], row["ref_slots"])
            # Reconstruct from misses and actual CPU rechecks, independently
            # of the net down delta used in weight_bytes.
            miss = int(row["candidate_jobs"]) - int(row["hits"])
            gu = int(row["hits"]) - int(row["gu_avoided"]) // v["GU"]
            down = int(row["fallback"]) + int(row["down_checks"]) // 2048
            copies = int(row["admitted"]) + 2*int(row["installed"]) + int(row["spills"])
            expected = (miss+copies)*v["EXPERT"] + gu*v["GU"] + down*v["DOWN"]
            self.assertEqual(v["weight_bytes"](row)[1], expected)

    def test_r4_published_measurements(self):
        folder = ROOT / "results" / "qwen4-35b-a3b"
        v = runpy.run_path(str(folder / "verify.py"))
        with (folder / "rtx3060-r4.txt").open(encoding="ascii") as source:
            rows = v["desktop_rows"](source)
        v["check_pairs"](rows)
        self.assertEqual([r["prompt"] for r in rows[::2]], ["sky", "travel", "code", "coins"])
        for group, agree, percent, staged, gain in (
                (rows[::2], 2048, 58.14, 55.98, 25.33),
                (rows[1::2], 1955, 49.39, 46.78, 12.73)):
            summary = v["summarize"](group)
            self.assertEqual(summary["same_prefix_pct"], agree*100/2048)
            self.assertEqual(round(summary["read_saving_pct"], 2), percent)
            self.assertEqual(round(summary["read_saving_with_staging_pct"], 2), staged)
            self.assertEqual(round((summary["speed_ratio"]-1)*100, 2), gain)
        self.assertEqual(sum(int(r["fallback"]) for r in rows[::2]), 31387)
        self.assertEqual(sum(int(r["hits"]) for r in rows[::2]), 290160)

    def test_desktop_r4_pair(self):
        v = runpy.run_path(str(ROOT / "results" / "qwen4-35b-a3b" / "verify.py"))
        def parse(line):
            row, = v["desktop_rows"]([v["R4_HEADER"], line])
            return row
        raw = ("1 3 3104 2028 3 2 150.0 125.0 8 8 3 2 2228224 3407872 -589824 3 3 1 "
               "2228224 2228224 153.0 1 3104 4096 2048 1 4096 1 2 2 0 2")
        cross = raw.replace("8 8 3", "7 8 3").replace("153.0 1 3104", "- - 4352")
        a, b = parse(raw), parse(cross)
        self.assertEqual(a["method"], "full")
        self.assertEqual(v["measure"](a)["through_end_pct"], 100)
        self.assertEqual(v["measure"](b)["speed_ratio"], 1.2)
        metrics = v["summarize"]([a, a])
        self.assertAlmostEqual(metrics["staging_bound_mib_per_token"], 6.5/3)
        self.assertAlmostEqual(metrics["candidate_with_staging_mib_per_token"],
                               metrics["candidate_mib_per_token"] + 6.5/3)
        self.assertAlmostEqual(metrics["read_saving_with_staging_pct"],
                               metrics["read_saving_pct"] - 50)
        self.assertAlmostEqual(metrics["common_read_allowance_mib_per_token"],
                               metrics["baseline_mib_per_token"] - 2*metrics["candidate_with_staging_mib_per_token"])
        changed = dict(b, matches="2", first_diff="3", sequence_equal="no")
        self.assertAlmostEqual(v["measure"](changed)["same_prefix_pct"], 200/3)
        self.assertEqual(v["measure"](changed)["through_end_pct"], 100)
        v["check_pairs"]([a, changed])
        for bad in ([], [a], [a, a], [b, a], [a, dict(b, candidate_ms="100.0")],
                    [a, dict(b, prompt="travel")], [a, dict(b, build="r3")]):
            with self.assertRaises(ValueError):
                v["check_pairs"](bad)
        with self.assertRaises(ValueError):
            v["summarize"]([a, b])
        for name, value in dict(ref_slots="4300", test_end="1", audit_down="4097", down_extra="0",
                                admission_reads="2228224", first_diff="3", fallback="0", live_matches="3").items():
            with self.assertRaises(ValueError):
                v["measure"](dict(b, **{name: value}))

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
                    self.stats + self.tier.replace("gu_checks=1", "gu_checks=0"),
                    self.stats + self.tier.replace("candidates=8", "candidates=5"),
                    self.tier.replace("gu_hits=3", "gu_hits=0")):
            with self.assertRaises(ValueError):
                compare.parse_run(self.stdout, bad, patched=True)
        for bad in (self.stdout.replace("T2:0", "T2:2"), self.stdout.replace("T1:3", "T1:2"),
                    self.stdout.replace("T2:0", "T1:3"),
                    self.stdout.replace("3 tokens", "4 tokens")):
            with self.assertRaises(ValueError):
                compare.parse_run(bad, self.tier, patched=True)


if __name__ == "__main__":
    unittest.main()
