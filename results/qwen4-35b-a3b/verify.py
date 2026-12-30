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
EXTRA = ("ref_slots down_rows down_checks fallback audit_down audit_fallback "
         "ref_end test_end first_diff live_matches").split()
R4_HEADER = DESKTOP_HEADER + " " + " ".join(EXTRA)
LOAN = "spills installed mapped stage_reads audit_spills".split()
R5_HEADER = R4_HEADER + " " + " ".join(LOAN)


def desktop_rows(lines):
    """Read measurements.txt made by the r3, r4 or r5 Windows app. No token IDs are needed."""
    lines = iter(lines)
    header = next(lines, "").strip().split()
    r5 = header == R5_HEADER.split()
    r4 = r5 or header == R4_HEADER.split()
    if not r4 and header != DESKTOP_HEADER.split():
        raise ValueError("unexpected desktop columns")
    result = []
    fields = FIELDS + EXTRA if r4 else FIELDS
    methods = {"0": "packed", "1": "direct"}
    if r4:
        methods["2"] = "full"
    if r5:
        methods = {"3": "shared"}
        fields += LOAN
    for n, line in enumerate(lines, 2):
        parts = line.split()
        if len(parts) != len(fields):
            raise ValueError(f"line {n}: expected {len(fields)} fields")
        row = dict(zip(fields, parts), build="r5" if r5 else "r4" if r4 else "r3")
        case = int(row["prompt"])
        if not 0 <= case < len(PROMPTS) or row["method"] not in methods:
            raise ValueError(f"line {n}: unknown prompt or method")
        row["prompt"] = PROMPTS[case]
        row["method"] = methods[row["method"]]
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


def validate_r4(row):
    n = int(row["tokens"])
    base = int(row["ref_slots"])
    primary = int(row["primary_slots"])
    tier = int(row["tier_mib"]) * MIB
    if not 0 < base <= 10240 or base != primary and (base - primary)*EXPERT != tier:
        raise ValueError("unmatched expert cache budget")
    if base != primary and row["control_ms"]:
        raise ValueError("a repeated small reference cannot validate the larger reference")
    end, other, first, live = (int(row[k]) for k in ("ref_end", "test_end", "first_diff", "live_matches"))
    count = end or n
    total = int(row["matches"])
    if (not all(0 <= x <= n for x in (end, other, first)) or not 0 <= live <= count
            or not 0 <= total-live <= n-count or (first == 0) != (total == n)
            or (first > 0 and (first > total+1 or (first <= count) != (live < count)))
            or (row["sequence_equal"] == "yes" and end != other)):
        raise ValueError("inconsistent first difference or end-token counters")
    hits, audit = int(row["hits"]), int(row["audit_checks"])
    used, checked, fallback, audited, missed = (int(row[k]) for k in EXTRA[1:6])
    if row["method"] not in ("full", "shared"):
        if fallback or missed or checked < 0 or not 0 <= checked <= used or audited < 0:
            raise ValueError("unexpected CPU down counters")
        return
    admitted = int(row["admitted"])
    if (not 0 <= fallback <= hits or not 0 <= missed <= audit
            or used != (hits - fallback)*2048 or audited != (audit - missed)*2048
            or not 0 <= checked <= min(used, admitted*2048) or checked % 2048
            or (used > 0 and not checked) or int(row["down_extra"]) != (checked-used)*288
            or int(row["admission_reads"]) != admitted*EXPERT or admitted*EXPERT > tier
            or (row["method"] == "full" and admitted*EXPERT == tier)):
        raise ValueError("inconsistent Q4_K down usage, checks or source reads")
    if row["method"] == "shared":
        spills, installed, mapped, stage, audit_spills = (int(row[k]) for k in LOAN)
        gu_checks = hits - int(row["gu_avoided"])//GU
        if (primary != base or tier > base*EXPERT or not admitted <= mapped <= base
                or gu_checks > installed or checked > installed*2048
                or not 0 < installed <= admitted or stage != 2*installed*EXPERT
                or hits > installed*n or admitted > 40*256-primary
                or not 0 <= spills <= 320*n-int(row["candidate_jobs"])
                or not 0 <= audit_spills <= 320*n-audit
                or (row["sequence_equal"] == "yes" and first == 0 and
                    (spills != audit_spills or hits != audit or missed != fallback))):
            raise ValueError("inconsistent slot sharing or copy counts")


def add_end_metrics(data, rows):
    if rows[0]["build"] in ("r4", "r5"):
        n = sum(int(r["ref_end"]) or int(r["tokens"]) for r in rows)
        matches = sum(int(r["live_matches"]) for r in rows)
        data.update(through_end_tokens=n, through_end_matches=matches, through_end_pct=100*matches/n)
        if rows[0]["method"] == "shared":
            count = sum(int(r["tokens"]) for r in rows)
            spills = sum(int(r["spills"]) for r in rows)
            staging = sum(int(r["stage_reads"]) for r in rows)
            baseline, candidate = map(sum, zip(*(weight_bytes(r) for r in rows)))
            jobs = sum(int(r["candidate_jobs"]) for r in rows)
            hits = sum(int(r["hits"]) for r in rows)
            fallback = sum(int(r["fallback"]) for r in rows)
            admitted = sum(int(r["admission_reads"]) for r in rows)
            installed = sum(int(r["installed"]) for r in rows)
            scale = count * MIB
            # Only spill and upload payloads cross the bus. The host buffer
            # copy is another logical read, not an additional PCIe transfer.
            data.update(cache_hits_pct=100*hits/jobs,
                        down_fallback_pct=100*fallback/hits,
                        cpu_compute_mib_per_token=(candidate-admitted-staging-spills*EXPERT)/scale,
                        admission_mib_per_token=admitted/scale,
                        spill_mib_per_token=spills*EXPERT/scale,
                        staging_mib_per_token=staging/scale,
                        weight_h2d_mib_per_token=(spills+installed)*EXPERT/scale,
                        read_saving_before_staging_pct=100*(1-(candidate-staging)/baseline),
                        # A counterfactual ceiling for this exact trace. The
                        # restore operations cannot be skipped in a real run.
                        read_saving_without_restores_pct=100*(1-(candidate-spills*EXPERT)/baseline),
                        common_read_allowance_mib_per_token=(baseline-2*candidate)/(count*MIB))
        if rows[0]["method"] == "full":
            # The original admission copy is already counted. Also charge
            # the read into pinned staging and the PCIe DMA source read.
            # A panel published on the last token might never be uploaded.
            extra = 2 * sum(int(r["admission_reads"]) for r in rows)
            baseline, candidate = map(sum, zip(*(weight_bytes(r) for r in rows)))
            tokens = sum(int(r["tokens"]) for r in rows)
            cost = candidate + extra
            data.update(staging_bound_mib_per_token=extra / (tokens*MIB),
                        candidate_with_staging_mib_per_token=cost / (tokens*MIB),
                        read_saving_with_staging_pct=100*(1-cost/baseline),
                        common_read_allowance_mib_per_token=(baseline-2*cost) / (tokens*MIB))
    return data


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
    r4 = row["build"] in ("r4", "r5")
    methods = {"direct", "packed", "full"} if r4 else {"direct", "packed"}
    if row["build"] == "r5":
        methods = {"shared"}
    if row["method"] not in methods or row["prompt"] not in PROMPTS:
        raise ValueError("unknown method or prompt")
    if not (0 < int(row["primary_slots"]) <= 40 * 256 and 2 <= int(row["tier_mib"]) <= (6144 if r4 else 2048)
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
    if row["sequence_equal"] not in {"yes", "no"} or row["build"] not in {"r2", "r3", "r4", "r5"}:
        raise ValueError("unknown sequence flag or build")
    if not (math.isfinite(ms_base) and math.isfinite(ms_tier)):
        raise ValueError("non-finite time")
    if r4:
        validate_r4(row)
    if row["build"] in ("r3", "r4", "r5"):
        raw, stored = int(row["raw_bytes"]), int(row["payload_bytes"])
        if raw != admissions * GU or not 0 < stored < int(row["tier_mib"]) * MIB:
            raise ValueError("unexpected panel size")
        if row["method"] in ("direct", "full", "shared") and raw != stored:
            raise ValueError("unexpected size change in direct mode")
        if row["control_ms"]:
            if not 0 < float(row["control_ms"]) < math.inf or row["control_equal"] not in {"yes", "no"}:
                raise ValueError("invalid baseline control")
        elif row["control_equal"]:
            raise ValueError("missing control time")
    same_slots = row.get("ref_slots", row["primary_slots"]) == row["primary_slots"]
    if same_slots and row["sequence_equal"] == "yes" and jobs != candidate_jobs:
        raise ValueError("different expert routing counts on an identical trace")
    native, candidate = weight_bytes(row)
    if candidate < 0:
        raise ValueError("negative weight count")
    return add_end_metrics(metrics(n, matches, ms_base, ms_tier, native, candidate), [row])


def weight_bytes(row):
    base = int(row["baseline_jobs"]) * EXPERT
    test = (int(row["candidate_jobs"]) * EXPERT - int(row["gu_avoided"])
            + int(row["admission_reads"]) + int(row["down_extra"]))
    if row["build"] == "r5":
        test += int(row["spills"])*EXPERT + int(row["stage_reads"])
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
    result = add_end_metrics(metrics(n, matches, a_ms, b_ms, sum(base), sum(test)), rows)
    result.update(timing_controls(rows, b_ms))
    return result


def timing_controls(reference, candidate_ms):
    """Sensitivity to timing variance. Neither control replaces the first run."""
    if not all(r["control_equal"] == "yes" for r in reference):
        return {}
    controls = [float(r["control_ms"]) for r in reference]
    best = [min(float(r["baseline_ms"]), t) for r, t in zip(reference, controls)]
    return dict(repeated_baseline_ratio=math.fsum(controls) / candidate_ms,
                faster_baseline_ratio=math.fsum(best) / candidate_ms)


def configuration(row):
    key = ("build", "method", "primary_slots", "tier_mib", "after", "tokens")
    return tuple(row[k] for k in key) + (row.get("ref_slots", row["primary_slots"]),)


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
    result.update(timing_controls(reference, cand_ms))
    return result


def budget_pairs(groups):
    found = False
    for (build, _, slots, _, _, n, _), baseline in groups.items():
        if build != "r3":
            continue
        for (version, method, primary, tier, after, length, _), test in groups.items():
            if version != build or n != length or (int(slots)-int(primary))*EXPERT != int(tier)*MIB:
                continue
            result = equal_budget(baseline, test)
            found = True
            print(f"Budget: Strata {slots} vs {method} {primary}+{tier} MiB after={after} tokens={n}")
            print("  Independent traces, no cross-slot agreement score.")
            print(" ", " ".join(f"{k}={v:.4f}" for k, v in result.items()))
    if not found:
        raise ValueError("no matching r3 budgets and token limits")


def check_pairs(rows):
    """Validate adjacent fixed-slot and matched-budget comparisons from one desktop run."""
    rows = list(rows)
    if not rows or len(rows) % 2:
        raise ValueError("expected both references for each r4 question")
    shared = ("prompt tokens primary_slots tier_mib after method candidate_ms candidate_jobs "
              "hits admitted gu_avoided admission_reads down_extra raw_bytes payload_bytes "
              "down_rows down_checks fallback test_end").split()
    for fixed, matched in zip(rows[::2], rows[1::2]):
        if fixed["build"] != "r4" or matched["build"] != "r4":
            raise ValueError("paired comparisons require the r4 desktop columns")
        for row in (fixed, matched):
            measure(row)
        if (fixed["ref_slots"] != fixed["primary_slots"]
                or matched["ref_slots"] == matched["primary_slots"]):
            raise ValueError("expected fixed slots followed by budget-matched Strata")
        for name in shared:
            if fixed[name] != matched[name]:
                raise ValueError(f"different free-running candidate: {name}")


def check_shared_suite(rows):
    """Verify one complete four-case desktop export including repeated controls."""
    rows = list(rows)
    if [r["prompt"] for r in rows] != list(PROMPTS[1:]):
        raise ValueError("expected each built-in prompt once in desktop order")
    if any(r["method"] != "shared" or not r["control_ms"] for r in rows):
        raise ValueError("missing shared mode or repeat control")
    return summarize(rows)


def display(data, compare_budget=False):
    grouped = defaultdict(list)
    for row in data:
        grouped[configuration(row)].append(row)
    if not grouped:
        raise ValueError("no measurements")
    for (build, method, slots, tier, after, tokens, ref), series in grouped.items():
        print(f"{build} {method} reference={ref} slots={slots} tier_mib={tier} after={after} tokens={tokens}")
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
    parser.add_argument("measurements", nargs="*", type=Path, help="r3, r4 or r5 series measurements.txt files")
    parser.add_argument("--compare-budget", action="store_true",
                        help="also compare matching expert budgets across desktop suites")
    parser.add_argument("--paired", action="store_true",
                        help="check paired r4 reference rows for a shared free-running candidate")
    parser.add_argument("--shared-suite", action="store_true",
                        help="require all four shared-slot questions and their repeated controls")
    args = parser.parse_args()
    if args.shared_suite and (len(args.measurements) != 1 or args.paired or args.compare_budget):
        parser.error("--shared-suite expects one shared-slot measurements.txt file")
    if args.paired and not args.measurements:
        parser.error("--paired expects r4 measurements.txt files")
    if args.measurements:
        data = []
        for path in args.measurements:
            with path.open(encoding="utf-8-sig", newline="") as f:
                records = desktop_rows(f)
                if args.paired:
                    check_pairs(records)
                if args.shared_suite:
                    check_shared_suite(records)
                data.extend(records)
    else:
        with Path(__file__).with_name("rtx3060.csv").open(encoding="utf-8", newline="") as f:
            data = list(csv.DictReader(f))
    display(data, args.compare_budget)
