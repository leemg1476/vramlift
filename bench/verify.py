"""Recompute the single-request T4 comparison from raw Strata jobs and weight traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
ARCHIVE = HERE.parent / "results/t4-12g"
HIDDEN = 6656
BLOCK = 256
GROUPS = 6 + 16 * 78
EMBED = (HIDDEN // BLOCK) * 144
BASE = 3 * GROUPS * HIDDEN * 144 + EMBED
FLAGS = "--model muse.gguf --ctx 512 --parallel 1 --suffix 0 --kv fp16 --kv-swa fp16 --prefill-chunk 128".split()
PATCH_ENV = {"STRATA_COMBO": "3", "STRATA_MOVE": "850", "STRATA_CODEC": "2", "STRATA_CHECK": "0"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def suite(which):
    jobs = list(read(INPUTS / "jobs.json").values())
    cal = list(read(INPUTS / "cal.json").values())
    require(len(jobs) == 28 and len(cal) == 8, "Unexpected input set")
    count = {"first": 2, "eight": 8, "all": 28}[which]
    return [dict(cal[0], id="warm", gen=17)] + jobs[:count]


def load_run(folder, patched):
    meta = read(folder / "run.json")
    args, env = meta["args"], meta["env"]
    log = (folder / "log").read_text(encoding="utf8")
    require(meta["status"] == 0 and meta["teacher"] is None and meta["loops"] == 1, "Invalid run")
    require(args[1:-4] == FLAGS and args[-4::2] == ["--jobs", "--jobs-out"], "Unexpected engine flags")
    require(env["GLIMMER_VRAM_GIB"] == "12", "Wrong planner cap")
    expected = PATCH_ENV if patched else {}
    require({k: v for k, v in env.items() if k not in ("GLIMMER_VRAM_GIB", "STRATA_TRACE")} == expected,
            "Unexpected patch configuration")
    require(all(s in log for s in ("1254 groups", "17 layers split", "arch=turing", "draft=0", "suffix=0",
                                   "parallel=1", "cpu_ffn=17/1254", "failed=0 nan=0")), "Unexpected engine log")
    if patched:
        require("moved_gu=850" in log and "verified_bad=0" in log, "Packing verification failed")
    require("Tesla T4" in meta["gpu_start"], "Unexpected device")
    stats = meta["nvml"]
    guard = stats["guard"]
    cap = guard["cap_MiB"]
    require(12276 <= cap <= 12288 and guard["after"][0] - guard["after"][1] == cap,
            "Physical VRAM cap mismatch")
    with (folder / "resource.csv").open(encoding="utf8") as f:
        samples = list(csv.DictReader(f))
    require(len(samples) == stats["samples"] > 0, "Incomplete GPU trace")
    peak = max(int(r["process_MiB"]) for r in samples)
    require(0 < peak <= stats["peak_process_MiB"] < peak + 1 and stats["peak_process_MiB"] <= cap,
            "GPU peak mismatch")
    tasks = [json.loads(s) for s in (folder / "jobs.jsonl").read_text().splitlines()]
    require(tasks == suite(meta["which"]), "Unexpected prompts or generation limits")
    outputs = []
    for job in tasks:
        key = job["id"]
        out = read(folder / f"{key}.gen.json")
        require(job["tf"] == 0 and job["cont_ids"] == [] and out["id"] == key, f"Invalid job {key}")
        require(not out["nan"] and out["drafts_offered"] == out["drafts_accepted"] == 0,
                f"Non-greedy or invalid output for {key}")
        require(1 < len(out["gen_ids"]) == out["rounds"] <= job["gen"], f"Invalid length for {key}")
        require(all(math.isfinite(out[k]) and out[k] > 0 for k in ("pp_tok_s", "decode_tok_s")),
                f"Invalid rates for {key}")
        outputs.append(out)
    return meta, tasks, outputs


def weight_trace(path, steps):
    """One 64 B cache line per active column and 128 output rows, plus all 5 B block headers."""
    totals = [EMBED] * steps
    layers = [0] * 52
    with path.open(encoding="utf8") as f:
        rows = csv.reader(f)
        require(next(rows) == "step,layer,host_width,gpu_rows,x_active,mid_active,gu_bytes,down_bytes,total_bytes".split(","),
                "Unexpected trace columns")
        count = 0
        for row in rows:
            step, layer, width, moved, nx, na, gu, down, total = map(int, row)
            require(step < steps and (step, layer) == (count // 17, 35 + count % 17), "Trace order mismatch")
            require(width == (1536 if layer == 35 else 19968), "Unexpected host width")
            require(moved == min(width, BLOCK * max(0, 850 - 78 * (51 - layer))), "Wrong GPU split")
            require(0 <= nx <= HIDDEN and 0 <= na <= width, "Invalid active count")
            gu_bytes = (width - moved) * (nx + 2 * (HIDDEN // BLOCK) * 5)
            down_bytes = HIDDEN * na // 2 + HIDDEN * (width // BLOCK) * 5
            require((gu, down, total) == (gu_bytes, down_bytes, gu_bytes + down_bytes),
                    f"Read-set mismatch at step {step}, layer {layer}")
            totals[step] += total
            count += 1
            if step >= 16:
                layers[layer] += total
    require(count == steps * 17, "Incomplete weight trace")
    return totals, layers


def verify(root, archive=False):
    run0, tasks, stock = load_run(root / "stock28", False)
    run1, other, patch = load_run(root / "combo28", True)
    require(tasks == other, "Inputs differ")
    require(run0["exe"] != run1["exe"] and run0["time"] < run0["end"] <= run1["time"] < run1["end"],
            "Executables or timing do not define a sequential A/B pair")
    require(run0["nvml"]["guard"] == run1["nvml"]["guard"], "Different physical caps")
    # The first token is selected by prefill. Require identical free runs before comparing later positions.
    for a, b in zip(stock, patch):
        require(a["gen_ids"] == b["gen_ids"], f"Generated trajectories differ for {a['id']}")
    lengths = [len(r["gen_ids"]) - 1 for r in stock]
    require(lengths[0] == 16, "Unexpected warm-up length")
    totals, layers = weight_trace(root / "combo28/read.csv", sum(lengths))
    measured = totals[lengths[0]:]
    seconds = [sum(n / r["decode_tok_s"] for n, r in zip(lengths[1:], run[1:])) for run in (stock, patch)]
    prefill = [sum(len(t["prompt_ids"]) / r["pp_tok_s"] for t, r in zip(tasks[1:], run[1:]))
               for run in (stock, patch)]
    n = len(measured)
    report = {
        "questions": len(stock) - 1,
        "matching_decode_positions": n,
        "decode_positions": n,
        "faster_questions": sum(b["decode_tok_s"] > a["decode_tok_s"] for a, b in zip(stock[1:], patch[1:])),
        "stock_tok_s": n / seconds[0],
        "vramlift_tok_s": n / seconds[1],
        "decode_speedup": seconds[0] / seconds[1],
        "prefill_plus_decode_speedup": (prefill[0] + seconds[0]) / (prefill[1] + seconds[1]),
        "stock_host_B_per_token": BASE,
        "vramlift_host_B_per_token": sum(measured) / n,
        "host_weight_reduction_pct": 100 * (1 - sum(measured) / (n * BASE)),
        "min_reduction_pct": 100 * (1 - max(measured) / BASE),
        "cap_MiB": run0["nvml"]["guard"]["cap_MiB"],
        "stock_peak_MiB": run0["nvml"]["peak_process_MiB"],
        "vramlift_peak_MiB": run1["nvml"]["peak_process_MiB"],
    }
    if archive:
        require(report["questions"] == report["faster_questions"] == 28 and n == 1436, "Incomplete benchmark")
        require(round(report["host_weight_reduction_pct"], 2) == 52.49, "Unexpected read reduction")
        require(round(report["decode_speedup"], 2) == 1.94, "Unexpected speedup")
        with (root / "questions.csv").open(encoding="utf-8-sig") as f:
            summary = list(csv.DictReader(f))
        require(len(summary) == 28, "Missing per-question results")
        offset = 0
        for q, a, b, length in zip(summary, stock[1:], patch[1:], lengths[1:]):
            digest = hashlib.sha256(json.dumps(a["gen_ids"], separators=(",", ":")).encode()).hexdigest()
            require(q["id"] == a["id"] and q["hash_ids"] == digest, "Token digest mismatch")
            require(int(q["decodes"]) == int(q["matched_decodes"]) == length, "Decode length mismatch")
            require((float(q["stock_tok_s"]), float(q["patch_tok_s"])) == (a["decode_tok_s"], b["decode_tok_s"]),
                    "Reported rates differ")
            require(math.isclose(float(q["variant_B"]), sum(measured[offset:offset+length]) / length),
                    "Reported weight bytes differ")
            offset += length
        with (root / "layers.csv").open(encoding="utf-8-sig") as f:
            placement = list(csv.DictReader(f))
        require(len(placement) == 52 and sum(int(r["moved_gate_up"]) for r in placement) == 850,
                "Invalid 52-layer placement")
        for i, row in enumerate(placement):
            require(int(row["layer"]) == i + 1 and math.isclose(float(row["host_new_B"]), layers[i] / n),
                    f"Placement mismatch for layer {i + 1}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=ARCHIVE)
    root = parser.parse_args().run_dir.resolve()
    print(json.dumps(verify(root, root == ARCHIVE.resolve()), indent=2))
