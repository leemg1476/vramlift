# Reproducing the T4 comparison

The initial release covers the completed 850-group run. The [two runs](../results/t4-12g) used identical prompt IDs, sampling settings and memory limits on a single Colab Tesla T4. The result measures the Strata jobs runner with one request at a time.

## Check the existing evidence

Run these commands from the repository root with Python 3.11 or newer.

```bash
python bench/verify.py
python -m unittest discover -s tests -v
```

The verifier checks each generated sequence, reconstructs each host read count and compares both with the published tables. A token divergence stops the comparison because the two trajectories would then have different prefixes. The negative tests change copies in a temporary directory.

| Data | Contents |
|---|---|
| [Questions](../bench/inputs/questions.json) and [jobs](../bench/inputs/jobs.json) | 28 evaluation prompts and token IDs. The maximum decode length appears alongside each prompt. |
| [Stock](../results/t4-12g/stock28) and [patched](../results/t4-12g/combo28) | Engine logs, job inputs, output IDs, per-job rates, binary hashes, flags and GPU memory samples. |
| [Weight trace](../results/t4-12g/combo28/read.csv) | Host width, rows moved, active column counts and gate/up/down byte counts. Each step spans 17 host slices. |
| [Checks](../results/t4-12g/checks) | Host kernel checks, CUDA round trips and Q4_K coefficient checks. |
| [Layers](../results/t4-12g/layers.csv) | All 52 layers with 1-based numbering. The raw engine trace uses 0-based numbering. |

## Repeat on hardware

The [Colab notebook](../notebooks/VRAMLift.ipynb) starts with CPU verification. The GPU portion requires one idle Tesla T4 with 15,360 MiB, a Linux x86-64 CPU with AVX2 and F16C, Python 3.11+, Git, a C++20 compiler, CMake 3.24+, NVIDIA drivers and a CUDA toolkit with SM 7.5 support. The recorded run used CUDA 13.0, two virtual CPUs and one Strata CPU worker. Reserve at least 20 GB of free disk space and allow time for compilation and model transfer. Colab GPU availability varies.

```bash
python -m pip install nvidia-ml-py
python bench/run.py --suite all --download --output work/full
python bench/verify.py work/full
```

Use `--suite first` for the first two evaluation requests or `--suite eight` for the first eight. The full suite takes about an hour of engine time on the recorded T4, plus the download, source verification, kernel checks and builds. Each invocation requires a new output directory. Both run subdirectories retain the historical names `stock28` and `combo28`. The `which` field in `run.json` and the actual job count identify the selected suite.

To reuse a local model, replace `--download` with `--model /absolute/path/to/model.gguf`. The runner checks the SHA-256 digest and rejects a different model. It can also read an existing checkout via `--upstream /path/to/Strata`. It copies and verifies the required files in the new work directory.

| Input | Pinned value |
|---|---|
| [Strata](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c) | `464a7bde8c67caf98a65a971fa8bc9856720941c` |
| [Model revision](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | `916bf4e6737f6e99751310a7d4c569f21da516aa` |
| GGUF | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| SHA-256 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Execution | Greedy, `--parallel 1 --suffix 0 --ctx 512 --prefill-chunk 128 --kv fp16 --kv-swa fp16`, no draft model |

### Build just the patched engine

```bash
python bench/prepare.py work/strata
cmake -S work/strata/engine/src/glimmer -B work/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build work/build --target strata-glimmer -j2
```

The [integration patch](../patches/strata.patch) changes two upstream files. The preparation step also copies the five files in [src](../src). The patch defaults to the stock path. The benchmark sets `STRATA_COMBO=3`, `STRATA_MOVE=850`, `STRATA_CODEC=2` and `STRATA_CHECK=0` on the patched binary. The `STRATA_TRACE` file records the logical host reads. To repeat the capped comparison use the runner, which starts and releases the separate VRAM reservation.

## What the numbers mean

**Memory.** Both binaries used `GLIMMER_VRAM_GIB=12`. A separate CUDA process physically occupied 3,073 MiB, leaving 12,287 MiB before driver reservations and 11,840 MiB available at startup. NVML sampled process usage roughly every 250 ms. The patch used an extra 364 MiB at its sampled peak. The original CPU weights stay available for prefill, so host memory usage can increase. The T4 cap does not reproduce RTX 3060 compute speed, bandwidth or cache behavior.

**Weight bytes.** There are 1,254 host FFN groups, each 256 elements wide. Each original block holds 128 bytes of codes and 16 bytes of metadata. The baseline touches `3 × 1254 × 6656 × 144 + 3744 = 3,605,745,312` host weight bytes per token, including one host-mapped embedding row. VRAMLift counts the original 4-bit codes for active columns and all 5-byte headers for the remaining host blocks.

| Component | Reduction in host weight MB/token | Share of baseline |
|---|---:|---:|
| Gate/up groups reassigned to GPU | 1,629.389 | 45.189% |
| Compact metadata on the remaining CPU blocks | 150.971 | 4.187% |
| Exact zero columns in gate/up | 14.177 | 0.393% |
| Exact zero columns in down | 98.218 | 2.724% |

One MB is 1,000,000 bytes. One MiB is 1,048,576 bytes. These are logical weight bytes. GPU decompression traffic, KV, activations and prefill are outside this count. Physical DRAM traffic was unavailable in this VM. The breakdown attributes bytes only. The full GPU experiment changed the CPU kernel and the placement together, so their individual contributions to wall time remain open.

**Timing and agreement.** Stock ran first and the patched engine ran second. One 16-step warm-up was excluded from each run. The first generated token of every prompt came from prefill. We compared it for trajectory integrity, then excluded it from decode throughput. The reported rate divides total decode steps by the sum of each job's decode steps divided by its engine-reported rate. The comparison covers 1,436 positions on 28 prompts in one run per engine. Agreement measures the original model's token choices. There is no external factual-accuracy evaluation.

**Scope.** This prototype targets the specific 52-layer Muse checkpoint and the Strata split observed at 12 GiB. The kernel rejects coefficients it cannot represent. Other GGUF layouts, longer contexts, other CPU worker counts, concurrent serving and other GPUs require separate measurements.
