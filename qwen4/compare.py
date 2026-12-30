# SPDX-License-Identifier: MIT
"""One greedy prompt, a matched baseline and an independent same-prefix check."""
import argparse
import json
import math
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
    if len(tokens) != int(timing[1]) or not tokens or not (0 < ms < math.inf):
        raise ValueError("invalid decode count or time")
    pairs = [(int(k), int(v)) for k, v in re.findall(r"T(\d+):(\d+)", hist[1]) if int(v)]
    if len(pairs) != 1:
        raise ValueError("expected just one nonempty histogram bucket")
    widths = dict(pairs)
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
        if (stats["failed"] or not 0 < stats["gu_checks"] <= stats["gu_hits"] <= stats["candidates"]
                or min(stats["gu_avoided"], stats["admission_reads"]) < 0):
            raise ValueError("VRAMLift failed or had no hits, inspect stderr")
        result["vramlift"] = stats
    elif counters:
        raise ValueError("the baseline unexpectedly used VRAMLift")
    account = re.search(r"^vramlift-account: jobs=(\d+) gu=(\d+) down=(\d+)", stderr, re.M)
    if account:
        jobs, gu, down = map(int, account.groups())
        if not jobs or min(gu, down) <= 0 or (patched and stats["candidates"] != jobs):
            raise ValueError("missing or inconsistent CPU expert counters")
        total = gu + down
        if patched:
            total += stats["admission_reads"] - stats["gu_avoided"] + stats["down_extra"]
        if total < 0:
            raise ValueError("invalid routed byte counts")
        result.update(cpu_expert_jobs=jobs, cpu_expert_logical_bytes=total,
                      cpu_expert_gu_bytes=gu, cpu_expert_down_bytes=down)
    elif patched:
        raise ValueError("candidate is missing CPU expert accounting")
    full = re.findall(r"^vramlift-full: admitted=(\d+) down_bytes=(\d+) fallback=(\d+)$", stderr, re.M)
    if full:
        if not patched or len(full) != 1:
            raise ValueError("unexpected GPU down log")
        admitted, down, fallback = map(int, full[0])
        used, checked = stats["down_rows"], stats["down_checked_rows"]
        if (admitted != stats["admitted"] or down != admitted * IQ4_DOWN
                or not 0 < admitted <= jobs or stats["gu_raw"] != stats["gu_payload"]
                or stats["gu_raw"] != admitted * IQ4_GU or stats["admission_reads"] != admitted * IQ4_SLOT
                or stats["gu_avoided"] != (stats["gu_hits"] - stats["gu_checks"]) * IQ4_GU
                or gu != jobs * IQ4_GU or result["cpu_expert_down_bytes"] != jobs * IQ4_DOWN
                or fallback > stats["gu_hits"] or used != (stats["gu_hits"] - fallback) * 2048
                or not 0 <= checked <= used or checked % 2048 or (follow and checked != used)
                or stats["down_extra"] != (checked - used) * (IQ4_DOWN // 2048)):
            raise ValueError("inconsistent GPU down counters")
        result["gpu_down"] = dict(admitted_bytes=down, fallback_jobs=fallback, used_jobs=used // 2048)
    if "vramlift-shared:" in stderr or "vramlift-bind:" in stderr:
        bindings = re.findall(r"^vramlift-bind: slots=(\d+) mapped=(\d+) limit=(\d+)$", stderr, re.M)
        sharing = re.findall(r"^vramlift-shared: routes=(\d+) native=(\d+) spills=(\d+) fetched=(\d+) "
                             r"installed=(\d+) mapped=(\d+) staging_reads=(\d+)$", stderr, re.M)
        if not full or len(sharing) != 1 or len(bindings) != 1 or not primary:
            raise ValueError("missing shared-slot counters")
        slots, eligible, capacity = map(int, bindings[0])
        routes, native, spills, fetched, installed, mapped, stage = map(int, sharing[0])
        if (routes != len(tokens)*320 or native+jobs != routes or spills != fetched or spills > native
                or slots != result["primary_slots"] or mapped != eligible or not 0 < mapped <= slots
                or not 0 < installed <= admitted <= capacity <= mapped or stage != 2*installed*IQ4_SLOT):
            raise ValueError("invalid shared-slot traffic")
        result["shared_slots"] = dict(spills=spills, installed=installed, staging_reads=stage,
                                      mapped=mapped, capacity=capacity, original_fetch_bytes=spills*IQ4_SLOT)
        result["host_expert_logical_bytes"] = result["cpu_expert_logical_bytes"] + spills*IQ4_SLOT + stage
    if follow:
        m = re.search(r"^follow\s+(\d+) of (\d+) emitted tokens differ from the argmax", stdout, re.M)
        if not m or int(m[2]) != len(tokens) or int(m[1]) > len(tokens):
            raise ValueError("incomplete same-prefix check")
        if not patched or stats["gu_checks"] != stats["gu_hits"] or stats["gu_avoided"] != 0:
            raise ValueError("some promoted projections were not checked")
        result["match_count"] = len(tokens) - int(m[1])
        diff = list(map(int, re.findall(r"^vramlift-diff: position=(\d+)$", stderr, re.M)))
        if diff or full:
            if len(diff) != int(m[1]) or diff != sorted(set(diff)) or any(i < 1 or i > len(tokens) for i in diff):
                raise ValueError("inconsistent mismatch positions")
        if diff or int(m[1]) == 0:
            end = next((i for i, token in enumerate(tokens, 1) if token in (248044, 248046)), 0)
            count = end or len(tokens)
            result.update(first_diff=diff[0] if diff else 0, first_end=end,
                          through_end_tokens=count, through_end_matches=count-sum(i <= count for i in diff))
    return result


# One IQ4_XS gate/up pair and one Q4_K down projection in the 40-layer pack.
IQ4_GU = 2 * 512 * 8 * 136
IQ4_DOWN = 2048 * 2 * 144
IQ4_SLOT = IQ4_GU + IQ4_DOWN


def budget_slots(slots, mib):
    """Convert the secondary arena to an exact number of whole IQ4_XS experts."""
    if slots is None or slots < 1 or mib < 2:
        raise ValueError("equal budget requires --slots and a positive arena")
    extra, remainder = divmod(mib * (1 << 20), IQ4_SLOT)
    if remainder or slots + extra > 40 * 256:
        raise ValueError("use a multiple of 13 MiB that fits in the 10,240-expert model")
    return slots + extra


def compare_budget(args, candidate):
    """Recheck against the larger-cache reference even if its greedy trace changes."""
    larger = budget_slots(args.slots, args.mib)
    jobs = candidate["cpu_expert_jobs"]
    if (candidate["cpu_expert_gu_bytes"], candidate["cpu_expert_down_bytes"]) != (
            jobs * IQ4_GU, jobs * IQ4_DOWN):
        raise ValueError("equal budget requires the UD-IQ4_XS gate/up and Q4_K down format")
    base = run(args, "budget_baseline", slots=larger)
    require_matched([base], args.max_new, larger)
    audit = run(args, "budget_same_prefix", base["ids"])
    require_matched([candidate, audit], args.max_new, args.slots)
    if audit["ids"] != base["ids"]:
        raise ValueError("the engine did not follow the larger cache's continuation")
    result = {
        "baseline": base, "same_prefix": audit,
        "expert_budget_bytes": larger * IQ4_SLOT,
        "same_prefix_match": audit["match_count"] / args.max_new,
        "greedy_sequence_equal": candidate["ids"] == base["ids"],
        "decode_speed_ratio": candidate["tok_s"] / base["tok_s"],
    }
    if args.control:
        repeat = run(args, "budget_repeat", slots=larger)
        require_matched([base, repeat], args.max_new, larger)
        result["baseline_repeat"] = repeat
        result["baseline_sequence_equal"] = base["ids"] == repeat["ids"]
    key = "cpu_expert_logical_bytes"
    if base.get(key, 0) > 0:
        result["cpu_expert_read_reduction"] = 1 - candidate[key] / base[key]
    print(f"Equal expert budget, Strata {larger} slots, "
          f"same-prefix {audit['match_count']}/{args.max_new}, "
          f"decode {result['decode_speed_ratio']:.3f}x")
    return result


def run(args, name, reference=None, *, slots=None):
    folder = args.output / name
    folder.mkdir()
    base = name in ("baseline", "baseline_repeat", "budget_baseline", "budget_repeat")
    exe = args.stock if base and args.stock else args.engine
    cmd = [str(exe.resolve()), "--pack", str(args.pack), "--native", str(args.trunk),
           "--native-dense-gguf", str(args.trunk), "--ple-gguf", str(args.ple),
           "--expert-profile", str(args.profile), "--expert-cache", str(slots or args.slots or "auto"),
           "--vram-reserve-mib", str(args.reserve_mib), "--prefill", str(args.prefill),
           "--max-context", str(args.context), "--kv", "fp16", "--greedy",
           "--tokens-file", str(args.tokens), "--max-new", str(args.max_new),
           "--spec", "2", "--suffix-draft", "0", "--lookup-chain", "0",
           "--lookup-max-t", "0", "--spec-min-p", "0.1", "--adapt-every", "0"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("VRAMLIFT_QWEN4_")}
    env["STRATA_Q4_OPT"] = "1"
    if args.repeatable:
        env.update(STRATA_REPEATABLE="1", STRATA_PREFILL_CPU_SHARE="0",
                   STRATA_SPEC_FIXED="1", STRATA_ADAPT_OVERLAP="0")
        cmd += ["--pcie-frac", "0"]
    share = getattr(args, "shared_slots", False)
    if share:
        env.update(STRATA_VERIFY_DEVICE_HITS="1", STRATA_ARENA_RELEASE="0")
    env["VRAMLIFT_QWEN4_ACCOUNT"] = "1"
    if args.workers:
        cmd += ["--pool-workers", str(args.workers)]
    if not base:
        env.update(VRAMLIFT_QWEN4_DIRECT=str(int(args.direct)),
                   VRAMLIFT_QWEN4_GPU_DOWN=str(int(args.gpu_down)),
                   VRAMLIFT_QWEN4_SHARE=str(int(share)),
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
    stderr = err.read_text(errors="replace")
    if args.repeatable and "strata: repeatable mode ON (STRATA_REPEATABLE=1)" not in stderr:
        raise ValueError("Strata did not enable repeatable placement")
    data = parse_run(out.read_text(errors="replace"), stderr,
                     patched=not base, follow=reference is not None)
    if not args.stock and "cpu_expert_jobs" not in data:
        raise ValueError("instrumented Strata is missing CPU expert accounting")
    if not base:
        mode = re.search(r"^vramlift: q4_lite .* graph=(\d+) direct=(\d+)$", stderr, re.M)
        if ("shared_slots" in data) != share:
            raise ValueError("slot sharing does not match the requested mode")
        if share and data["shared_slots"]["capacity"]*IQ4_SLOT > args.mib * (1 << 20):
            raise ValueError("shared-slot limit exceeded")
        if ("gpu_down" in data) != args.gpu_down:
            raise ValueError("GPU down mode does not match the requested mode")
        if not mode or mode.groups() != ("1", str(int(args.direct))):
            raise ValueError("expected the CUDA graph and the requested panel mode")
    return data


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
    p.add_argument("--repeatable", action="store_true", help="pin CPU misses and disable the timing-driven prefill split")
    p.add_argument("--control", action="store_true", help="repeat baseline in a fresh process after the audit")
    p.add_argument("--direct", action="store_true", help="keep literal IQ4_XS panels for comparison")
    p.add_argument("--gpu-down", action="store_true",
                   help="also cache Q4_K down and validate Q8_K hidden activations (IQ4_XS, implies --direct)")
    p.add_argument("--shared-slots", action="store_true",
                   help="reuse low-use primary slots, keeping the same arithmetic assignment (IQ4_XS)")
    p.add_argument("--equal-iq4-budget", action="store_true",
                   help="also compare to Strata with the same expert cache bytes (IQ4_XS only)")
    p.add_argument("--timeout", type=int, default=900, help="maximum seconds per run including model load")
    p.add_argument("--t4-12g", action="store_true", help="reserve excess VRAM on an isolated 15,360 MiB T4")
    args = p.parse_args()
    if args.shared_slots:
        if args.equal_iq4_budget or not args.slots or args.mib * (1 << 20) > args.slots * IQ4_SLOT:
            p.error("--shared-slots requires fixed --slots and --mib within them. Omit --equal-iq4-budget.")
        args.gpu_down = args.repeatable = True
    if args.gpu_down:
        args.direct = True
    if args.slots is not None and not 1 <= args.slots <= 10240:
        p.error("primary slots must be between 1 and 10240")
    if args.timeout < 1 or (args.workers is not None and not 1 <= args.workers <= 64):
        p.error("invalid timeout or CPU pool size")
    if (not 2 <= args.mib <= 16384 or args.after < 1 or args.max_new < 1 or
            args.reserve_mib < 0 or args.prefill < 1 or args.context <= args.max_new):
        p.error("invalid budget, threshold or context size")
    if args.equal_iq4_budget:
        try:
            budget_slots(args.slots, args.mib)
        except ValueError as error:
            p.error(str(error))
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
    report["shared_slots_requested"] = getattr(args, "shared_slots", False)
    report["repeatable_requested"] = args.repeatable
    report["gpu_down_requested"] = getattr(args, "gpu_down", False)
    if args.control:
        again = run(args, "baseline_repeat")
        require_matched([baseline, again], args.max_new, args.slots)
        report["baseline_repeat"] = again
        report["baseline_sequence_equal"] = baseline["ids"] == again["ids"]
        print(f"Baseline repeat identical {report['baseline_sequence_equal']}")
    key = "cpu_expert_logical_bytes"
    if key in baseline and key in candidate and baseline[key] > 0:
        base_rate = baseline[key] / len(baseline["ids"])
        new_rate = candidate[key] / len(candidate["ids"])
        report["cpu_expert_read_reduction"] = 1 - new_rate / base_rate
        print(f"CPU expert logical bytes/token {base_rate:.0f} -> {new_rate:.0f}")
        if report["shared_slots_requested"]:
            host = candidate["host_expert_logical_bytes"] / len(candidate["ids"])
            report["host_expert_read_reduction"] = 1 - host / base_rate
            print(f"Including restored experts and staging bytes/token {base_rate:.0f} -> {host:.0f}")
    if args.equal_iq4_budget:
        report["equal_iq4_budget"] = compare_budget(args, candidate)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Same-prefix argmax matches {checked['match_count']}/{n}")
    print(f"Greedy sequence identical {report['greedy_sequence_equal']}")
    print(f"Decode ratio {report['decode_speed_ratio']:.3f}x")
    print("Counters cover routed experts. No full-model RAM reduction is inferred.")


if __name__ == "__main__":
    main()
