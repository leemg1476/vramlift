"""Build both Strata variants and compare them on an otherwise idle Colab T4."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from urllib.request import urlopen

from prepare import HERE, ROOT, GLIMMER, prepare, install
from verify import INPUTS, FLAGS, PATCH_ENV, read, require, suite, verify

MODEL = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
REPO = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
SHA = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_file(local):
    dest = Path("muse.gguf")
    if local:
        dest.symlink_to(local)
    else:
        print(f"Downloading {MODEL} (15.69 GB)", flush=True)
        tmp = Path("muse.part")
        with urlopen(f"{REPO}/resolve/{REV}/{MODEL}", timeout=180) as stream, tmp.open("xb") as out:
            shutil.copyfileobj(stream, out, length=4 << 20)
        tmp.rename(dest)
    require(dest.stat().st_size == 15686273440 and sha256(dest) == SHA, "Unexpected model file")
    print("Verified GGUF", SHA, flush=True)


def command(log, argv, stdin=None):
    print("+", *argv, flush=True)
    with Path(log).open("w") as out:
        result = sp.run(argv, stdin=stdin, stdout=out, stderr=sp.STDOUT)
    if result.returncode:
        raise RuntimeError(f"See {log}\n{Path(log).read_text(errors='replace')[-1500:]}")


def build(exe):
    command(exe + "-configure.log", ["cmake", "-S", str(Path("src") / GLIMMER), "-B", "build",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF"])
    command(exe + "-build.log", ["cmake", "--build", "build", "--target", "strata-glimmer", "-j2"])
    shutil.copy2("build/strata-glimmer", exe)


def check_model_and_kernels():
    import prompt_check
    prompt_check.test("muse.gguf", True)
    meta = read(INPUTS / "head.json")
    with Path("meta.in").open("w") as f:
        for t in meta["rec"]:
            if t["type"] == 12:
                print(t["name"], meta["base"] + t["offset"], math.prod(t["shape"]) // 256, file=f)
    command("inspect-build.log", ["g++", "-O3", str(HERE / "inspect_meta.cpp"), "-o", "inspect"])
    with Path("meta.in").open() as f:
        command("inspect.log", ["./inspect"], f)
    require("ALL 108802304 bad 0 signs 0 zeros 0" in Path("inspect.log").read_text(), "Unsupported packing")
    includes = ["-I" + str(ROOT / "src"), "-I" + str(Path("src") / GLIMMER)]
    command("host-build.log", ["g++", "-std=c++20", "-O3", "-I/usr/local/cuda/include", *includes,
            "-mavx2", "-mf16c", "-mfma", "-ffp-contract=off", "-ffunction-sections", "-Wl,--gc-sections",
            str(HERE / "test_host.cpp"), "-o", "testhost"])
    command("testhost.log", ["./testhost"])
    command("gpu-build.log", ["nvcc", "-arch=sm_75", "-std=c++20", "-O3", *includes,
            str(HERE / "test_gpu.cu"), "-o", "testgpu"])
    command("test_gpu.log", ["./testgpu"])


def device():
    fields = "name,memory.total,memory.free,memory.used,temperature.gpu,clocks.sm,power.draw,driver_version"
    return sp.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader"], text=True).strip()


@contextmanager
def guarded_gpu():
    with Path("guard.log").open("w") as log:
        child = sp.Popen([sys.executable, "-u", str(HERE / "guard12.py")], stdout=log, stderr=sp.STDOUT)
        try:
            for _ in range(60):
                if child.poll() is not None:
                    raise RuntimeError(Path("guard.log").read_text())
                if Path("guard12.json").is_file():
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("GPU reservation timed out")
            print("GPU reservation", read(Path("guard12.json"))["cap_MiB"], "MiB usable before driver reserve")
            yield
        finally:
            Path("guard12.release").touch()
            try:
                child.wait(timeout=20)
            except sp.TimeoutExpired:
                child.terminate()
                child.wait(timeout=10)


def launch(name, exe, which, patched):
    from cap_watch import watch
    folder = Path(name)
    folder.mkdir()
    tasks = suite(which)
    jobs = folder / "jobs.jsonl"
    jobs.write_text("".join(json.dumps(t, separators=(",", ":")) + "\n" for t in tasks))
    args = ["./" + exe, *FLAGS, "--jobs", str(jobs), "--jobs-out", str(folder)]
    options = dict(PATCH_ENV) if patched else {}
    options.update(GLIMMER_VRAM_GIB="12", STRATA_TRACE=str(folder / "read.csv"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GLIMMER_", "STRATA_"))}
    info = dict(args=args, env=options, gpu_start=device(), exe=sha256(Path(exe)), which=which,
                loops=1, teacher=None, time=time.time())
    print("Starting", name, len(tasks) - 1, "measured prompts", flush=True)
    with (folder / "log").open("w") as log:
        proc = sp.Popen(["stdbuf", "-oL", "-eL", *args], env={**env, **options}, stdout=log, stderr=sp.STDOUT)
        try:
            watch(proc, folder, info)
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
    info.update(status=proc.returncode, end=time.time(), gpu_end=device())
    (folder / "run.json").write_text(json.dumps(info, indent=2))
    proc_code = proc.returncode
    if proc_code:
        raise RuntimeError(f"Engine exited with {proc_code}. See {folder / 'log'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New, dedicated work directory")
    p.add_argument("--upstream", type=Path, help="Use a local pinned Strata checkout")
    p.add_argument("--suite", choices=["first", "eight", "all"], default="first")
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", type=Path, help="Path to the pinned Q4_K GGUF")
    model.add_argument("--download", action="store_true", help="Download a public 15.69 GB GGUF")
    opts = p.parse_args()
    require(__debug__ and sys.version_info >= (3, 11), "Use Python 3.11+ without -O")
    require(sys.platform == "linux", "This experiment targets Linux x86-64 with CUDA")
    gpu = device()
    require("\n" not in gpu and "Tesla T4" in gpu, "Use a single idle Tesla T4")
    import pynvml  # Ensure the monitor is installed before downloading the model.
    local = opts.model.resolve(strict=True) if opts.model else None
    upstream = opts.upstream.resolve(strict=True) if opts.upstream else None
    path = opts.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    os.chdir(path)
    for name in ("questions.json", "jobs.json", "calibration-questions.json", "cal.json"):
        shutil.copyfile(INPUTS / name, name)
    prepare(Path("src"), upstream)
    model_file(local)
    build("stock")
    install(Path("src"))
    build("combo1")
    with guarded_gpu():
        check_model_and_kernels()
        launch("stock28", "stock", opts.suite, False)
        launch("combo28", "combo1", opts.suite, True)
    report = verify(path)
    (path / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Run directory", path)


if __name__ == "__main__":
    main()
