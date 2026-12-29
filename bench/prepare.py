"""Prepare the pinned subset of Strata and install the VRAMLift source overlay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVISION = "464a7bde8c67caf98a65a971fa8bc9856720941c"
ARCHIVE = f"https://codeload.github.com/Niko1221/Strata/tar.gz/{REVISION}"
MANIFEST = json.loads((HERE / "inputs/src_manifest.json").read_bytes())
GLIMMER = Path("engine/src/glimmer")
KERNELS = ("combo.cu", "combo.hpp", "combo_data.hpp", "combo_host.cpp", "lossless.cuh")


def write_checked(root, rel, blob):
    if hashlib.sha256(blob).hexdigest() != MANIFEST["files"][rel]:
        raise ValueError(f"Unexpected Strata content in {rel}")
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        out.write(blob)


def prepare(target, upstream=None):
    """Create an isolated source tree. Only files in the pinned manifest are copied."""
    if MANIFEST["commit"] != REVISION or len(MANIFEST["files"]) != 60:
        raise ValueError("Unexpected source manifest")
    wanted = set(MANIFEST["files"])
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in wanted):
        raise ValueError("Invalid source path")
    target.mkdir(parents=True, exist_ok=False)
    if upstream is not None:
        for rel in sorted(wanted):
            write_checked(target, rel, (upstream / rel).read_bytes())
        return

    print(f"Fetching Strata {REVISION}", flush=True)
    with urlopen(ARCHIVE, timeout=90) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for item in archive:
            rel = item.name.partition("/")[2]
            if rel not in wanted:
                continue
            if not item.isfile() or item.size > 10_000_000:
                raise ValueError(f"Unexpected archive entry for {rel}")
            write_checked(target, rel, archive.extractfile(item).read())
            wanted.remove(rel)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Missing Strata files {sorted(wanted)}")


def install(target):
    """Patch only the isolated tree. Preserve the original checkout and original binary."""
    for rel, expected in MANIFEST["files"].items():
        if hashlib.sha256((target / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected a pristine copy of {rel}")
    if any((target / GLIMMER / k).exists() for k in KERNELS):
        raise FileExistsError("VRAMLift sources already present")
    patch = ROOT / "patches/strata.patch"
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(target.resolve().parent))
    for args in (["--check"], []):
        subprocess.run(["git", "apply", "--no-index", *args, str(patch)],
                       cwd=target, env=env, check=True)
    for name in KERNELS:
        shutil.copyfile(ROOT / "src" / name, target / GLIMMER / name)
    if b"experiment.setup" not in (target / GLIMMER / "glimmer_engine.cu").read_bytes():
        raise RuntimeError("Strata patch did not apply")
    if b"combo_host.cpp" not in (target / GLIMMER / "CMakeLists.txt").read_bytes():
        raise RuntimeError("Build integration missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New source directory")
    parser.add_argument("--upstream", type=Path, help="Local Strata checkout at the pinned revision")
    args = parser.parse_args()
    prepare(args.output, args.upstream)
    install(args.output)
    print("Patched sources ready in", args.output / GLIMMER)
