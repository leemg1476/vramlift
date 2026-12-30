# SPDX-License-Identifier: MIT
"""Build and test the Windows x64 desktop client from a patched Strata tree."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = [
    "STRATA_GEOMETRY=q4_lite", "STRATA_ENABLE_CUDA=ON", "STRATA_NATIVE_EXPERTS=ON",
    "STRATA_OWN_CPU_QUANT=ON", "STRATA_BUILD_TESTS=OFF", "STRATA_BUILD_INKLING=OFF",
    "STRATA_BUILD_INKLING2=OFF", "CMAKE_BUILD_TYPE=Release"
]
TARGETS = ["vramlift_native", "vramlift_host", "vramlift_cuda", "vramlift_pool"]


def run(*args):
    subprocess.run(list(map(str, args)), check=True)


def managed(dest, temp, gguf, model_root):
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    base = [csc, "/nologo", "/platform:x64", "/optimize+", "/codepage:65001"]
    run(*base, "/target:winexe", f"/out:{dest / 'VRAMLift.exe'}",
        f"/win32manifest:{HERE / 'app.manifest'}", "/r:System.Windows.Forms.dll",
        "/r:System.Drawing.dll", *sorted(HERE.glob("*.cs")))
    test = temp / "Check.exe"
    run(*base, "/target:exe", f"/out:{test}", HERE / "Model.cs", HERE / "Tokenizer.cs",
        HERE / "Result.cs", HERE / "tests/Check.cs")
    run(test, *([gguf] if gguf else []), *([model_root] if model_root else []))


def runtime(dest, source, cuda, crt):
    licenses = dest / "licenses"
    licenses.mkdir()
    for origin, name in [(source, "Strata"), (ROOT, "VRAMLift"), (cuda, "CUDA")]:
        shutil.copyfile(origin / "LICENSE", licenses / (name + ".txt"))
    for library in ("zstd-dec", "ggml", "strata-ggml", "stb", "sfnx"):
        shutil.copyfile(source / "engine/third_party" / library / "LICENSE", licenses / (library + ".txt"))
    for dll in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
        shutil.copyfile(cuda / "bin" / dll, dest / dll)
    if crt:
        for dll in ("msvcp140", "msvcp140_1", "msvcp140_2", "msvcp140_atomic_wait", "vcruntime140",
                    "vcruntime140_1", "vcruntime140_threads", "concrt140"):
            name = dll + ".dll"
            if (crt / name).is_file():
                shutil.copyfile(crt / name, dest / name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Strata root after qwen4/install.py")
    p.add_argument("build", type=Path, help="Ninja build directory")
    p.add_argument("output", type=Path, help="new directory for the desktop app")
    p.add_argument("--arch", type=int, default=86, help="CUDA compute capability, e.g. 86 for RTX 3060")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--gguf", type=Path, help="also verify the tokenizer against a local IQ4_XS first shard")
    p.add_argument("--model-root", type=Path, help="also check a prepared models/ and packs/ pair")
    p.add_argument("--crt", type=Path, help="optional x64 Microsoft.VC*.CRT app-local redistributable directory")
    p.add_argument("--cuda", type=Path, default=os.environ.get("CUDA_PATH"), help="CUDA 12.x root")
    args = p.parse_args()
    if os.name != "nt" or not args.cuda or args.jobs < 1 or args.output.exists():
        p.error("Use a Windows x64 developer prompt with CUDA 12, a positive job count and a fresh destination.")
    if args.model_root and not args.gguf:
        p.error("--model-root requires --gguf")
    run("cmake", "-S", args.source / "engine", "-B", args.build, "-G", "Ninja",
        *["-D" + item for item in FLAGS], f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}",
        f"-DCUDAToolkit_ROOT={args.cuda}")
    run("cmake", "--build", args.build, "--parallel", args.jobs, "--target", *TARGETS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        temp = Path(stage)
        dest = temp / "desktop"
        dest.mkdir()
        managed(dest, temp, args.gguf, args.model_root)
        shutil.copyfile(args.build / "VRAMLift.Native.dll", dest / "VRAMLift.Native.dll")
        runtime(dest, args.source, args.cuda, args.crt)
        shutil.copyfile(HERE / "QUICKSTART.ko.txt", dest / "QUICKSTART.ko.txt")
        dest.rename(args.output)
    print(f"Ready: {args.output / 'VRAMLift.exe'}")


if __name__ == "__main__":
    main()
