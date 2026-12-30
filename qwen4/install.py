# SPDX-License-Identifier: MIT
"""Apply the Qwen4 extension to a dedicated Strata source tree."""
import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "464a7bde8c67caf98a65a971fa8bc9856720941c"
INPUTS = {
    "CMakeLists.txt": "8177ba7b2ff657b4285cd86acaa919ce57815f95bbce50fa8ab8a572618d20f4",
    "include/strata/kernels/cpu/pool.hpp": "d230dcc68048421505d8efa09e32ceea6a7eafdd3272d299290d850ba992d152",
    "include/strata/core/expert_source.hpp": "cea736b356b683ec3d3615321f113590c52588dec17ba9e5226ffcf40b169abb",
    "src/kernels/cpu/pool.cpp": "8cfc787f54d9fab0bd4d984cf0c7bde9c7444e6e9e5b1d7dc9da05efd78f6bd0",
    "src/core/verify.cpp": "9893629705e73a3516e6a2fece0cdec3ce6ca4aa407bbb8f74361abdfb7404b9",
    "src/core/expert_source.cpp": "cc0f71fa03dc22844533a91b31e6b20ebe97aa0b3d7f4a9787d3daa5fe9397f9",
    "src/program/generate.cpp": "c8f2e465f72cfd75a405b4aa752df497fb9344544092dc044c2ae31f6a43ab18",
}
HEADERS = "job.hpp loan.hpp dot.cuh pack.hpp device.hpp graph.hpp graph_check.hpp device.cuh down.hpp cache.hpp hook.hpp".split()
SOURCES = "cache.cpp device.cu down.cpp strata.cmake parity.cpp integration.cpp windows.cpp".split()


def preflight(root):
    for name, digest in INPUTS.items():
        data = (root / "engine" / name).read_text(encoding="utf-8")
        if hashlib.sha256(data.encode()).hexdigest() != digest:
            raise ValueError(f"{name} differs from Strata {REV}. Use a fresh checkout.")


def install(root, check=False):
    preflight(root)
    additions = {}
    for folder, names in [("include/strata/vramlift_q4", HEADERS), ("src/vramlift_q4", SOURCES)]:
        for name in names:
            path = root / "engine" / folder / name
            if path.exists():
                raise FileExistsError(path)
            additions[path] = (HERE / name).read_bytes()
    patch = HERE / "strata.patch"
    subprocess.run(["git", "apply", "--check", patch], cwd=root, check=True)
    if not check:
        subprocess.run(["git", "apply", patch], cwd=root, check=True)
        for path, data in additions.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    print(f"VRAMLift Qwen4 {'preflight OK' if check else 'installed'} on Strata {REV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strata", type=Path)
    parser.add_argument("--check", action="store_true", help="validate without editing")
    args = parser.parse_args()
    install(args.strata.resolve(), args.check)
