# SPDX-License-Identifier: MIT
"""One greedy prompt, a matched baseline and an independent same-prefix check."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def parse_run(stdout, stderr, *, patched, follow=False):
    ids = re.search(r"^output\s*:\s*([0-9 \t]+)$", stdout, re.M)
    timing = re.search(r"^decode\s+(\d+) tokens in ([0-9.]+) ms", stdout, re.M)
    hist = re.search(r"^window sizes\s+(.+)$", stdout, re.M)
    if not (ids and timing and hist):
        raise ValueError("missing token IDs, timing or window histogram")
    tokens = list(map(int, ids[1].split()))
    ms = float(timing[2])
    if len(tokens) != int(timing[1]) or not tokens or ms <= 0:
        raise ValueError("invalid decode count or time")
    widths = {int(k): int(v) for k, v in re.findall(r"T(\d+):(\d+)", hist[1]) if int(v)}
    if widths != {1: len(tokens)}:
        raise ValueError(f"expected one single-token window per output, got {widths}")
    result = dict(ids=tokens, decode_ms=ms, tok_s=1000 * len(tokens) / ms, windows=widths)
    primary = re.search(r"^strata generate: expert cache (\d+) slots,", stderr, re.M)
    if primary:
        result["primary_slots"] = int(primary[1])
    counters = re.findall(r"^vramlift: (candidates=\d+.*)$", stderr, re.M)
    if patched:
        if len(counters) != 1:
            raise ValueError("missing VRAMLift counters, check runtime settings")
        stats = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", counters[0])}
        if stats["failed"] or not stats["gu_hits"]:
            raise ValueError("VRAMLift failed or had no hits, inspect stderr")
        result["vramlift"] = stats
    elif counters:
        raise ValueError("the baseline unexpectedly used VRAMLift")
    account = re.search(r"^vramlift-account: jobs=(\d+) gu=(\d+) down=(\d+)", stderr, re.M)
    if account:
        jobs, gu, down = map(int, account.groups())
        if not jobs:
            raise ValueError("no CPU-routed expert work recorded")
        total = gu + down
        if patched:
            total += stats["admission_reads"] - stats["gu_avoided"] + stats["down_extra"]
        if total < 0:
            raise ValueError("invalid routed byte counts")
        result.update(cpu_expert_jobs=jobs, cpu_expert_logical_bytes=total)
    if follow:
        m = re.search(r"^follow\s+(\d+) of (\d+) emitted tokens differ from the argmax", stdout, re.M)
        if not m or int(m[2]) != len(tokens) or int(m[1]) > len(tokens):
            raise ValueError("incomplete same-prefix check")
        if result["vramlift"]["gu_checks"] != result["vramlift"]["gu_hits"]:
            raise ValueError("some promoted projections were not checked")
        result["match_count"] = len(tokens) - int(m[1])
    return result


def run(args, name, reference=None):
    folder = args.output / name
    folder.mkdir()
    exe = args.stock if name == "baseline" and args.stock else args.engine
    cmd = [str(exe.resolve()), "--pack", str(args.pack), "--native", str(args.trunk),
           "--native-dense-gguf", str(args.trunk), "--ple-gguf", str(args.ple),
           "--expert-profile", str(args.profile), "--expert-cache", str(args.slots or "auto"),
           "--vram-reserve-mib", str(args.reserve_mib), "--prefill", str(args.prefill),
           "--max-context", str(args.context), "--kv", "fp16", "--greedy",
           "--tokens-file", str(args.tokens), "--max-new", str(args.max_new),
           "--spec", "2", "--suffix-draft", "0", "--lookup-chain", "0",
           "--lookup-max-t", "0", "--spec-min-p", "0.1", "--adapt-every", "0"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("VRAMLIFT_QWEN4_")}
    env["STRATA_Q4_OPT"] = "1"
    env["VRAMLIFT_QWEN4_ACCOUNT"] = "1"
    if args.workers:
        cmd += ["--pool-workers", str(args.workers)]
    if name != "baseline":
        env.update(VRAMLIFT_QWEN4_DIRECT=str(int(args.direct)),
                   VRAMLIFT_QWEN4_MIB=str(args.mib), VRAMLIFT_QWEN4_AFTER=str(args.after),
                   VRAMLIFT_QWEN4_CHECK=str(int(reference is not None)))
    if reference is not None:
        path = folder / "reference.ids"
        path.write_text(",".join(map(str, reference)), encoding="ascii")
        cmd += ["--spec-follow", str(path)]
    print(f"Running {name}", flush=True)
    out, err = folder / "stdout.log", folder / "stderr.log"
    with out.open("wb") as stdout, err.open("wb") as stderr:
        p = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=False, timeout=args.timeout)
    if p.returncode:
        raise RuntimeError(f"{name} returned {p.returncode}, inspect {err}")
    return parse_run(out.read_text(errors="replace"), err.read_text(errors="replace"),
                     patched=name != "baseline", follow=reference is not None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["engine", "pack", "trunk", "ple", "profile", "tokens", "output"]:
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--stock", type=Path, help="optional separate unpatched strata executable")
    for flag, default in [("max-new", 128), ("context", 4096), ("prefill", 512),
                          ("reserve-mib", 512), ("mib", 128), ("after", 3)]:
        p.add_argument("--" + flag, type=int, default=default)
    p.add_argument("--slots", type=int, help="number of primary expert slots in every run")
    p.add_argument("--workers", type=int, help="number of CPU pool workers, excluding the host thread")
    p.add_argument("--direct", action="store_true", help="use literal IQ4_XS panels for a codec ablation")
    p.add_argument("--timeout", type=int, default=900, help="maximum seconds per run including model load")
    p.add_argument("--t4-12g", action="store_true", help="reserve excess VRAM on an isolated 15,360 MiB T4")
    args = p.parse_args()
    if args.slots is not None and not 1 <= args.slots <= 10240:
        p.error("primary slots must be between 1 and 10240")
    if args.timeout < 1 or (args.workers is not None and not 1 <= args.workers <= 64):
        p.error("invalid timeout or CPU pool size")
    if (not 2 <= args.mib <= 16384 or args.after < 1 or args.max_new < 1 or
            args.reserve_mib < 0 or args.prefill < 1 or args.context <= args.max_new):
        p.error("invalid budget, threshold or context size")
    args.output.mkdir(parents=True)
    guard = None
    if args.t4_12g:
        if not __debug__:
            p.error("the T4 guard requires Python assertions")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
        import guard12
        guard = guard12.start()
    try:
        benchmark(args, guard[2] if guard else None)
    finally:
        if guard:
            guard12.check(guard[0].cudaFree(guard[1]))


def require_matched(runs, count, slots):
    if any(len(r["ids"]) != count for r in runs):
        raise ValueError("expected the same fixed number of tokens in all arms")
    actual = [r.get("primary_slots") for r in runs]
    if None in actual or len(set(actual)) != 1 or (slots and actual[0] != slots):
        raise ValueError(f"primary cache sizes {actual} differ or missing. Retry with a fixed --slots budget.")
    return actual[0]


def benchmark(args, cap):
    baseline = run(args, "baseline")
    candidate = run(args, "candidate")
    checked = run(args, "same_prefix", baseline["ids"])
    slots = require_matched([baseline, candidate, checked], args.max_new, args.slots)
    if checked["ids"] != baseline["ids"]:
        raise ValueError("the engine did not follow the reference continuation")
    n = len(baseline["ids"])
    report = {
        "baseline": baseline, "candidate": candidate, "same_prefix": checked,
        "baseline_executable": "separate" if args.stock else "same binary with tier disabled",
        "primary_slots": slots, "workers": args.workers, "direct_iq4": args.direct,
        "guard": cap, "tier_mib": args.mib, "after": args.after, "reserve_mib": args.reserve_mib,
        "same_prefix_match": checked["match_count"] / n,
        "greedy_sequence_equal": candidate["ids"] == baseline["ids"],
        "decode_speed_ratio": candidate["tok_s"] / baseline["tok_s"],
    }
    key = "cpu_expert_logical_bytes"
    if key in baseline and key in candidate and baseline[key] > 0:
        base_rate = baseline[key] / len(baseline["ids"])
        new_rate = candidate[key] / len(candidate["ids"])
        report["cpu_expert_read_reduction"] = 1 - new_rate / base_rate
        print(f"CPU expert logical bytes/token {base_rate:.0f} -> {new_rate:.0f}")
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Same-prefix argmax matches {checked['match_count']}/{n}")
    print(f"Greedy sequence identical {report['greedy_sequence_equal']}")
    print(f"Decode ratio {report['decode_speed_ratio']:.3f}x")
    print("Counters cover CPU-routed experts only. No full-model RAM reduction is inferred.")


if __name__ == "__main__":
    main()
