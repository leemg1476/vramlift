# SPDX-License-Identifier: MIT
"""Fetch or validate the small, pinned subset consumed by parity.cpp."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("samples.json").read_bytes())
URL = "https://huggingface.co/{repository}/resolve/{revision}/{shard}".format(**MANIFEST)


def validate(data, info):
    if len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"failed sample verification at offset {info['offset']}")


def from_http(info):
    start = info["offset"]
    end = start + info["bytes"] - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    request = urllib.request.Request(URL, headers=headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                partial = response.headers.get("Content-Range", "")
                if response.status != 206 or not partial.startswith(f"bytes {start}-{end}/"):
                    raise ValueError("server did not honor the requested range")
                return response.read(info["bytes"] + 1)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def extract(root, layer, name, gguf=None, download=False):
    info = layer[name]
    path = root / f"{layer['layer']:02d}_{name}.bin"
    if path.is_file():
        validate(path.read_bytes(), info)
        return info["bytes"]
    if gguf:
        with gguf.open("rb") as f:
            f.seek(info["offset"])
            data = f.read(info["bytes"])
    elif download:
        data = from_http(info)
    else:
        raise FileNotFoundError(f"{path} missing. Specify --gguf or --download.")
    validate(data, info)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        f.write(data)
        temp = Path(f.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--gguf", type=Path, help="path to shard 00001")
    source.add_argument("--download", action="store_true", help="HTTP ranges from Hugging Face")
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        work = [pool.submit(extract, args.directory, layer, name, args.gguf, args.download)
                for layer in MANIFEST["layers"] for name in ("gate", "up", "down")]
        total = sum(task.result() for task in work)
    print(f"{len(work)} ranges verified, {total:,} bytes")


if __name__ == "__main__":
    main()
