# SPDX-License-Identifier: MIT
"""Check the desktop counters and recompute per-run and pooled decode metrics."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

MIB = 1 << 20
GU = 2 * 512 * 8 * 136      # IQ4_XS
DOWN = 2048 * 2 * 144       # Q4_K
EXPERT = GU + DOWN
DESKTOP_HEADER = (
    "case tokens slots tier after direct base_ms test_ms base_jobs test_jobs hits admitted "
    "avoided copied down checks matches seq raw payload repeat_ms repeat_seq"
)
FIELDS = (
    "prompt tokens primary_slots tier_mib after method baseline_ms candidate_ms "
    "baseline_jobs candidate_jobs hits admitted gu_avoided admission_reads down_extra "
    "audit_checks matches sequence_equal raw_bytes payload_bytes control_ms control_equal"
).split()
PROMPTS = ("custom", "sky", "travel", "code", "coins")


def desktop_rows(lines):
    """Read measurements.txt made by the r3 Windows app. No token IDs are needed."""
    lines = iter(lines)
    if next(lines, "").strip().split() != DESKTOP_HEADER.split():
        raise ValueError("unexpected desktop columns")
    result = []
    for n, line in enumerate(lines, 2):
        parts = line.split()
        if len(parts) != len(FIELDS):
            raise ValueError(f"line {n}: expected {len(FIELDS)} fields")
        row = dict(zip(FIELDS, parts), build="r3")
        case = int(row["prompt"])
        if not 0 <= case < len(PROMPTS) or row["method"] not in {"0", "1"}:
            raise ValueError(f"line {n}: unknown prompt or method")
        row["prompt"] = PROMPTS[case]
        row["method"] = "direct" if row["method"] == "1" else "packed"
        if row["control_ms"] == row["control_equal"] == "-":
            row["control_ms"] = row["control_equal"] = ""
        for name in ("sequence_equal", "control_equal"):
            if name == "control_equal" and row[name] == "":
                continue
            if row[name] not in {"0", "1"}:
                raise ValueError(f"line {n}: invalid {name}")
            row[name] = "yes" if row[name] == "1" else "no"
        result.append(row)
    if not result:
        raise ValueError("no desktop measurements")
    return result


def measure(row):
    n = int(row["tokens"])
    jobs = int(row["baseline_jobs"])
    candidate_jobs = int(row["candidate_jobs"])
    hits = int(row["hits"])
    admissions = int(row["admitted"])
    skipped = int(row["gu_avoided"])
    overhead = int(row["admission_reads"])
    down_delta = int(row["down_extra"])
    ms_base = float(row["baseline_ms"])
    ms_tier = float(row["candidate_ms"])
    matches = int(row["matches"])
    if not (0 < n <= 1024 and 0 <= matches <= n and 0 < jobs <= n*40*8 and 0 < candidate_jobs <= n*40*8):
        raise ValueError("invalid token or job counters")
    if row["method"] not in {"direct", "packed"} or row["prompt"] not in PROMPTS:
        raise ValueError("unknown method or prompt")
    if not (0 < int(row["primary_slots"]) <= 40 * 256 and 2 <= int(row["tier_mib"]) <= 2048
            and 0 < int(row["after"]) <= 100):
        raise ValueError("invalid cache settings")
    if not (0 < hits <= candidate_jobs and 0 < int(row["audit_checks"]) <= n*40*8):
        raise ValueError("no verified GPU hits")
    if skipped < 0 or skipped % GU or not (0 < hits - skipped//GU <= admissions):
        raise ValueError("invalid number of first-use checks")
    if admissions > min(40 * 256, candidate_jobs) or down_delta < -candidate_jobs * DOWN:
        raise ValueError("out-of-range admission or down counters")
    if overhead % math.gcd(GU, DOWN) or overhead < admissions * GU or ms_base <= 0 or ms_tier <= 0:
        raise ValueError("invalid admission or timing counters")
    if row["sequence_equal"] not in {"yes", "no"} or row["build"] not in {"r2", "r3"}:
        raise ValueError("unknown sequence flag or build")
    if not (math.isfinite(ms_base) and math.isfinite(ms_tier)):
        raise ValueError("non-finite time")
    if row["build"] == "r3":
        raw, stored = int(row["raw_bytes"]), int(row["payload_bytes"])
        if raw != admissions * GU or not 0 < stored < int(row["tier_mib"]) * MIB:
            raise ValueError("unexpected panel size")
        if row["method"] == "direct" and raw != stored:
            raise ValueError("unexpected size change in direct mode")
        if row["control_ms"]:
            if not 0 < float(row["control_ms"]) < math.inf or row["control_equal"] not in {"yes", "no"}:
                raise ValueError("invalid baseline control")
        elif row["control_equal"]:
            raise ValueError("missing control time")
    if row["sequence_equal"] == "yes" and jobs != candidate_jobs:
        raise ValueError("different expert routing counts on an identical trace")
    native, candidate = weight_bytes(row)
    if candidate < 0:
        raise ValueError("negative weight count")
    return metrics(n, matches, ms_base, ms_tier, native, candidate)


def weight_bytes(row):
    base = int(row["baseline_jobs"]) * EXPERT
    test = (int(row["candidate_jobs"]) * EXPERT - int(row["gu_avoided"])
            + int(row["admission_reads"]) + int(row["down_extra"]))
    return base, test


def metrics(n, matches, ms_base, ms_tier, native, candidate):
    return {
        "baseline_tok_s": n * 1000 / ms_base,
        "candidate_tok_s": n * 1000 / ms_tier,
        "speed_ratio": ms_base / ms_tier,
        "baseline_mib_per_token": native / (MIB * n),
        "candidate_mib_per_token": candidate / (MIB * n),
        "read_saving_pct": 100 * (1 - candidate / native),
        "same_prefix_pct": 100 * matches / n,
    }


def summarize(rows):
    """Pool only comparable runs. Sum time, byte and token counts before division."""
    rows = list(rows)
    if not rows or len({configuration(row) for row in rows}) != 1:
        raise ValueError("expected one nonempty, uniform configuration")
    for row in rows:
        measure(row)
    n = sum(int(row["tokens"]) for row in rows)
    matches = sum(int(row["matches"]) for row in rows)
    a_ms = math.fsum(float(row["baseline_ms"]) for row in rows)
    b_ms = math.fsum(float(row["candidate_ms"]) for row in rows)
    base, test = zip(*(weight_bytes(row) for row in rows))
    return metrics(n, matches, a_ms, b_ms, sum(base), sum(test))


def configuration(row):
    return tuple(row[key] for key in ("build", "method", "primary_slots", "tier_mib", "after", "tokens"))


def equal_budget(reference, candidate):
    """Compare independent desktop runs. Their generated contexts can differ."""
    reference, candidate = list(reference), list(candidate)
    summarize(reference)
    summarize(candidate)
    a, b = reference[0], candidate[0]
    if a["build"] != "r3" or b["build"] != "r3" or a["tokens"] != b["tokens"]:
        raise ValueError("expected r3 suites with the same token limit")
    prompts = {r["prompt"] for r in reference}
    if ("custom" in prompts or len(prompts) != len(reference) or len(prompts) != len(candidate)
            or prompts != {r["prompt"] for r in candidate}):
        raise ValueError("expected the same unique built-in questions in both suites")
    budget = int(a["primary_slots"]) * EXPERT
    if budget != int(b["primary_slots"]) * EXPERT + int(b["tier_mib"]) * MIB:
        raise ValueError("expert cache budgets differ")
    n = len(reference) * int(a["tokens"])
    ref_ms = math.fsum(float(r["baseline_ms"]) for r in reference)
    cand_ms = math.fsum(float(r["candidate_ms"]) for r in candidate)
    ref_bytes = sum(weight_bytes(r)[0] for r in reference)
    cand_bytes = sum(weight_bytes(r)[1] for r in candidate)
    result = dict(
        expert_budget_mib=budget / MIB,
        baseline_tok_s=n*1000/ref_ms, candidate_tok_s=n*1000/cand_ms,
        speed_ratio=ref_ms/cand_ms,
        baseline_mib_per_token=ref_bytes/(n*MIB), candidate_mib_per_token=cand_bytes/(n*MIB),
        read_saving_pct=100*(1-cand_bytes/ref_bytes),
    )
    if all(r["control_equal"] == "yes" for r in reference):
        result["repeated_baseline_ratio"] = math.fsum(float(r["control_ms"]) for r in reference) / cand_ms
    return result


def budget_pairs(groups):
    found = False
    for (build, _, slots, _, _, n), baseline in groups.items():
        if build != "r3":
            continue
        for (version, method, primary, tier, after, length), test in groups.items():
            if version != build or n != length or (int(slots)-int(primary))*EXPERT != int(tier)*MIB:
                continue
            result = equal_budget(baseline, test)
            found = True
            print(f"Budget: Strata {slots} vs {method} {primary}+{tier} MiB after={after} tokens={n}")
            print("  Independent traces, no cross-slot agreement score.")
            print(" ", " ".join(f"{k}={v:.4f}" for k, v in result.items()))
    if not found:
        raise ValueError("no matching r3 budgets and token limits")


def display(data, compare_budget=False):
    grouped = defaultdict(list)
    for row in data:
        grouped[configuration(row)].append(row)
    if not grouped:
        raise ValueError("no measurements")
    for (build, method, slots, tier, after, tokens), series in grouped.items():
        print(f"{build} {method} slots={slots} tier_mib={tier} after={after} tokens={tokens}")
        for row in series:
            result = measure(row)
            print(" ", row["prompt"], " ".join(f"{k}={v:.4f}" for k, v in result.items()),
                  f'sequence={row["sequence_equal"]} control={row["control_equal"] or "-"}')
        if len(series) > 1:
            print("  pooled", " ".join(f"{k}={v:.4f}" for k, v in summarize(series).items()))
    if compare_budget:
        budget_pairs(grouped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", nargs="*", type=Path, help="r3 measurements.txt files")
    parser.add_argument("--compare-budget", action="store_true",
                        help="also compare matching expert budgets across desktop suites")
    args = parser.parse_args()
    if args.measurements:
        data = []
        for path in args.measurements:
            with path.open(encoding="utf-8-sig", newline="") as f:
                data.extend(desktop_rows(f))
    else:
        with Path(__file__).with_name("rtx3060.csv").open(encoding="utf-8", newline="") as f:
            data = list(csv.DictReader(f))
    display(data, args.compare_budget)
