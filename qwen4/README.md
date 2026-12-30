# VRAMLift for Qwen4-35B-A3B

[한국어](README.ko.md) · [Open the projection check in Colab](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/Qwen4.ipynb) · [Per-layer results](../results/qwen4-35b-a3b/host.csv)

This experimental port targets the [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) text trunk, the [Unsloth UD-Q4_K_M shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M), [UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ4_XS) and the main [Strata `q4_lite` engine](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md). It keeps the router, eight selected experts, shared expert, quantizers and model dimensions unchanged.

**Validation status**

For each format, host tests passed on 122 experts across all 40 trunk layers. The CUDA kernels compiled for SM 7.5 and SM 8.6. The [RTX 3060 experiments](../results/qwen4-35b-a3b/RTX3060.md) cover UD-IQ4_XS text generation, next-token comparisons and logical CPU expert reads. Full-model DRAM traffic and UD-Q4_K_M hardware performance remain unmeasured. The T4 numbers in the project overview apply to Muse-Glimmer.

[RTX 3060, r5b](../results/qwen4-35b-a3b/RTX3060-r5b.md) shared 4,352 primary slots while keeping the original expert assignment. Across four 512-token requests without speculative decoding, **2,048/2,048** next-token choices matched. Pooled decoding went from **42.40 to 47.45 tokens/s (+11.91%)**. Logical host reads for routed experts fell **62.98%**, including reloads and staging. Speed improved on three of four prompts. Whole-model DRAM traffic remains unmeasured. [Earlier r4 comparison](../results/qwen4-35b-a3b/RTX3060-r4.md).

## Windows and UD-IQ4_XS

The [Windows x64 desktop client](windows/README.md) opens a prepared UD-IQ4_XS installation and compares single-turn text generation with the tier off, on and checked. The [Korean quick start](windows/QUICKSTART.ko.txt) describes model selection and the local logs. This client requires the 40-layer trunk and corresponding native pack.

All 40 UD-IQ4_XS trunk layers use IQ4_XS gate/up and Q4_K down. [The sample manifest](samples-iq4-xs.json) pins 120 ranges totaling 207,880,192 bytes. In the [MSVC host run](../results/qwen4-35b-a3b/host-iq4-xs-msvc.csv), the sampled gate/up payload fell from 135,921,664 to 134,921,291 bytes **(0.74%)**. The forced column path addressed 59,863,040 logical down bytes versus 71,958,528 for the first synthetic input. Actual live selection depends on sparsity. These figures do not establish whole-model traffic savings or a speedup.

Pass `--iq4-xs` to `samples.py` and after the sample directory to `vramlift_host`, `vramlift_cuda` and `vramlift_pool` to use this variant. Use different sample directories for the two variants.

## Keep primary arithmetic with shared storage

For an experimental single-request test, pass the same paths as in the full-model example below with these options.

```text
--shared-slots --slots 4352 --mib 2912 --control --workers 5 --max-new 512 --after 3 --context 2048 --prefill 128 --reserve-mib 1024
```

This implies `--repeatable --gpu-down --direct` and replaces the separate
`--equal-iq4-budget` comparison. Both arms have the same 4,352 native slots.
The cap allows at most 1,792 of those slots to hold CPU-routed panels. The
GPU keeps a small directory and scratch space. Whole-process memory can differ.

The opt-in `VRAMLIFT_QWEN4_SHARE=1` path has three constraints.

1. Use the native IQ4_XS/Q4_K RAM arena, a fixed expert profile, one CUDA GPU
   and single-token decode after prefill. Both arms enable
   `STRATA_VERIFY_DEVICE_HITS=1` and `STRATA_ARENA_RELEASE=0`. No cross-request
   reuse, elastic residency, route dropping or speculative decoding is supported.
2. Keep Strata's primary assignment. Among slots with a mapped, pinned backup,
   reuse the least visited. The [host selector](loan.hpp) sees prior routes only.
   An admission changes GPU storage between tokens. It leaves the original model
   files, host blobs, native residency table and selected experts intact.
   Each loan lasts until the one-shot process exits.
3. When a displaced GPU expert is requested, [fetch its original bytes](device.cu)
   into the verifier's existing staging space before the native grouped operation.
   This can cost throughput. Cross-check CPU route counts against the number of GPU
   transfers. Count these reads and two extra staging reads per installed panel in
   `host_expert_logical_bytes`. The CPU-only field omits them.

To test the selection policy independently, run
`c++ -O2 -std=c++17 tests/loan_stress.cpp -o loan_stress` and `./loan_stress` from
the repository root. The test uses synthetic routes. Its transfer counts are not
performance measurements.

In shared mode the GPU recomputes the largest-magnitude SiLU product
in each 256-element Q8_K block using a double-precision exponential rounded
to float. The CPU compares the quantized block before accepting GPU down.
If the blocks differ, the original CPU down kernel runs.

The Qwen4 desktop version also checks the copy kernel on synthetic blobs before
loading the model. See [Windows usage](windows/README.md) for the r4 split and
r5 sharing controls. The [r4 data](../results/qwen4-35b-a3b/RTX3060-r4.md)
describe the separate arena.

## What changes during decoding

1. Strata handles its normal full-expert GPU hits. [The patch](strata.patch) intercepts eligible single-token CPU jobs after routing. It leaves multi-token work and unsupported formats on the original path.
2. [The tier](cache.cpp) counts CPU misses by layer and expert. In compressed mode, after the third visit a bounded background worker packs the original gate and up rows and verifies the codes. It copies the source before Strata can recycle a temporary blob. Entries stay until the arena fills or the model closes.
3. [The codec](pack.hpp) preserves every original coefficient and code. It packs the high bytes of FP16 scales when their range permits, uses two context tables and eight byte-oriented rANS streams per row, and keeps an uncompressed row if coding would increase its size. The row directory is included in the reported payload.
4. [The verifier graph](device.cu) builds Q8_K from the activation and computes the resident gate/up rows before Strata signals the CPU. New panels are transferred between token windows. The callback only reads host memory and validates the key, offset and quantized activation. [CUDA](device.cuh) consumes the resident rows and one Q8_K vector. Groups of eight lanes reproduce Strata's AVX2 partial sums, signed-byte behavior, FMA order and reduction tree. The host applies SiLU and multiplication. Strata then quantizes the hidden vector as usual.
5. The first promoted result for each expert is checked against the CPU. A mismatch restores native work and disables the tier. With `VRAMLIFT_QWEN4_CHECK=1` every promoted result is checked.
6. With GPU down off, the CPU observes the actual quantized hidden vector. Only a sufficiently sparse observation requests a [column-oriented copy](down.cpp) on a later hit. The AVX2 kernel skips exactly zero columns and handles the original Q4_K, Q5_K and Q6_K bias terms. Dense inputs use Strata's native down kernel. The first use of the column kernel is checked too.
7. For UD-IQ4_XS, `--gpu-down` keeps the original IQ4_XS gate/up and Q4_K down weights together. The GPU computes a second SiLU product, Q8_K hidden vector and down output. The CPU compares its quantized hidden state with the GPU copy before accepting the result. A difference sends the job to the CPU down kernel. The first accepted down result per expert and all accepted results in the replay are checked against the native computation.

In the [Windows benchmark](windows/README.md), the first pair holds the primary slot count fixed. VRAMLift allocates additional VRAM. The optional second comparison gives Strata the corresponding number of whole expert slots and replays that reference independently. Compare both scores. A change in primary placements can change the greedy result even when secondary computations agree with the CPU.

The GPU reservation comes **before** `--expert-cache auto`. The normal full-expert cache may shrink. The extra tier leaves the primary cache's layout intact. Its value depends on reuse, transfer time and displaced full-expert hits. Packing an expert can cost more than it saves on a short prompt. The engine needs a nonzero tier budget to activate VRAMLift.

## Inspect the UD-Q4_K_M evidence

[The sample manifest](samples.json) pins the first shard, byte ranges, formats and SHA-256 digests. Layers 0, 7, 8, 19, 31, 32 and 39 use the first eight experts each. Each remaining layer uses the first two. These are fixed samples, not a trace of actual router choices.

| Layers | Gate/up | Down | Experts | Original gate/up | Packed gate/up | Reduction |
|---|---|---|---:|---:|---:|---:|
| 0–7 | IQ4_XS | Q5_K | 28 | 31,195,136 B | 30,900,830 B | 0.94% |
| 8–31 | Q4_K | Q5_K | 66 | 77,856,768 B | 75,621,446 B | 2.87% |
| 32–39 | Q5_K | Q6_K | 28 | 40,370,176 B | 39,375,901 B | 2.46% |
| **Total** | | | **122** | **149,422,080 B** | **145,898,177 B** | **2.36%** |

[The parity test](parity.cpp) reassembles the GGUF bytes and compares each FP32 output with the pinned Strata AVX2 dot kernels. It uses four synthetic inputs per layer, including alternating signs and an all-zero vector. Host simulation matched **499,712/499,712 gate/up** and **999,424/999,424 down** outputs bit for bit. Each down input comes from the computed gate/up values through SiLU and Strata's Q8_K quantizer.

The table measures gate/up **storage**. It excludes the fixed arena workspace and per-entry alignment. For the first synthetic input alone, the forced column path addressed 74,906,112 logical down bytes versus 91,848,704 native bytes. This calculation charges the column metadata once per full expert. It excludes repeat reads of boundary tiles, packing, GPU traffic and all other model weights. The live scheduler can select the dense kernel instead. No DRAM bus counters were measured.

## Reproduce on a CPU

Use Bash, Git, Python 3.11+, GCC 13+ and an x86-64 host with AVX2, FMA and F16C. Run the commands from the VRAMLift checkout. Keep a fresh Strata tree for this port. The Muse patch is a separate build.

```bash
mkdir -p work
git init -q work/Strata-q4
git -C work/Strata-q4 fetch --depth 1 https://github.com/Niko1221/Strata.git \
  464a7bde8c67caf98a65a971fa8bc9856720941c
git -C work/Strata-q4 checkout --detach FETCH_HEAD
python qwen4/samples.py work/q4-samples --download
E=work/Strata-q4/engine
g++ -std=c++20 -O3 -mavx2 -mf16c -mfma -ffp-contract=fast -I"$E/include" \
  qwen4/parity.cpp qwen4/down.cpp \
  "$E"/src/quant/{isa,act_ref,dot_generic,x86/act_avx2,x86/dot_avx2}.cpp \
  -o work/q4-host
work/q4-host work/q4-samples > work/q4-host.csv
diff -u results/qwen4-35b-a3b/host.csv work/q4-host.csv
```

The downloader requests 120 ranges totaling 241,270,784 bytes. With a local first shard, replace `--download` with `--gguf /path/to/first.gguf`. Omit both flags to recheck existing files. No model weights are included here.

## Build the patched engine and CUDA checks

Use Linux x86-64, CMake 3.24+, Ninja and the CUDA toolkit with cuBLAS. The local build used GCC 13.3 and CUDA 12.8. Use `75` for T4 or `86` for RTX 3060. The installer verifies all seven patched source files before writing. It expects the pinned checkout from the previous section.

```bash
python qwen4/install.py work/Strata-q4 --check
python qwen4/install.py work/Strata-q4
cmake -S work/Strata-q4/engine -B work/q4-build -G Ninja \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_BUILD_INKLING2=OFF -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build work/q4-build --target vramlift_host vramlift_pool vramlift_cuda -j 2
STRATA_POOL_DEP=0 work/q4-build/vramlift_pool work/q4-samples
STRATA_POOL_DEP=1 work/q4-build/vramlift_pool work/q4-samples
work/q4-build/vramlift_host work/q4-samples > work/q4-host.csv
work/q4-build/vramlift_cuda work/q4-samples > work/q4-cuda.csv
diff -u work/q4-host.csv work/q4-cuda.csv
cmake --build work/q4-build --target strata -j 2
```

`vramlift_pool` runs the real CPU pool with a simulated device. It exercises both schedulers, synchronous and asynchronous admission, contiguous and mapped weights, one-window publication delay and an intentional mismatch. A single `failed=1` line at the end of each fault-injection test is expected. `vramlift_cuda` requires a real GPU. It first replays captured graphs with synthetic IQ4_XS inputs. It checks packed and literal rows against AVX2 and validates misses before admission and after a routing change. It then uses a 16 MiB test arena for the selected sample weights and fails if CUDA initialization or a comparison fails.

## Run a full-model comparison

Use both pinned GGUF shards. Follow [Strata's model preparation notes](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md) and install NumPy for its converters. The following example assumes both shards are in `work/model`. Supply a text file of valid comma- or whitespace-separated Qwen4 token IDs at `work/prompt.ids`.

```bash
tools=work/Strata-q4/terminal/tools
prefix=work/model/Qwen4-35B-A3B-UD-Q4_K_M
python "$tools/qwen4_split_gguf.py" --gguf "$prefix-00001-of-00002.gguf" --out work/trunk.gguf
python "$tools/iq_pack.py" --gguf work/trunk.gguf --out work/pack --compat-bf16
python "$tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 --out work/profile.bin
python qwen4/compare.py --engine work/q4-build/strata --pack work/pack \
  --trunk work/trunk.gguf --ple "$prefix-00002-of-00002.gguf" \
  --profile work/profile.bin --tokens work/prompt.ids --output work/q4-run \
  --max-new 128 --mib 128 --after 3 --slots 3072
```

[The comparison runner](compare.py) uses the same executable with the tier off, then on. Supply `--stock /path/to/stock/strata` to use a separate upstream binary. It also runs a checked `--spec-follow` continuation to compare argmax decisions at **identical prefixes**. The forced sequence is excluded from speed measurements. Strata requires a window capacity of at least two for this native pack. The runner uses `--spec 2` with draft models absent, suffix and chain lookup disabled, and `STRATA_Q4_OPT=1`. It rejects an output histogram with any window wider than one token, a failed tier, missing counters or zero hits.

Set `--slots` to a primary cache size that fits alongside the model, KV cache, graph and secondary tier on your GPU. The runner rejects unequal or missing primary slot counts and unequal output lengths. Without `--slots` it requests automatic sizing, which can produce different counts. `--workers` pins the CPU pool size. `--direct` skips compression on IQ4_XS panels for comparison. `--timeout` limits each process in seconds, including model loading.

On an idle 15,360 MiB T4 only, add `--t4-12g` to hold the existing [12 GiB reservation](../bench/guard12.py) across all runs. A real 12 GiB card needs no extra guard. `--mib` sets the tier size within available memory. It does not cap total process VRAM.

`comparison.json` includes free-running IDs, per-run decode timing, exact sequence equality, the same-prefix match fraction, and tier counters. Local logs include prompt IDs. Use a fresh output directory inside `work/`. A single run is sensitive to cold starts and cache warm-up.

Use `--repeatable` to apply the desktop placement policy. Strata uses `STRATA_REPEATABLE=1`, `--pcie-frac 0`, a fixed window policy, no adaptive overlap and no CPU prefill share. Full-expert cache hits stay on the GPU and misses use the CPU. This keeps the arithmetic split independent of wall-clock timing. Use `--control` to repeat the baseline in another process after the reference replay. Check `baseline_sequence_equal` before attributing a difference to the extra tier. The extra control is excluded from the speed ratio.

For a second reference on UD-IQ4_XS, add `--equal-iq4-budget`. Use `--slots` and a `--mib` value divisible by 13. For example, `--slots 4096 --mib 416 --direct --repeatable --control --equal-iq4-budget` gives the second Strata reference 4,352 full experts. Both sides then budget 7,072 MiB for the expert cache. CUDA workspaces and total process residency can still differ. Different primary slot counts can change CPU/GPU arithmetic, so this mode runs a new same-prefix check using the second reference. The `equal_iq4_budget` section in `comparison.json` holds this separate result. Windows r4 includes this option as well. The desktop defaults correspond to `--slots 3104 --mib 2028 --gpu-down --repeatable --equal-iq4-budget --after 3 --control --workers 5 --max-new 512 --context 2048 --prefill 128 --reserve-mib 1024`. A CLI control also repeats the larger baseline. The desktop control repeats only the original baseline.

### Runtime controls

| Variable | Default | Effect |
|---|---:|---|
| `VRAMLIFT_QWEN4_MIB` | 0 | Device budget in MiB including scratch, minimum 2 when enabled |
| `VRAMLIFT_QWEN4_DOWN_MIB` | Half the device budget | Limit for persistent CPU down panels, 0 disables them |
| `VRAMLIFT_QWEN4_DIRECT` | 0 | Set to 1 to keep IQ4_XS values in four-row tiles with DP4A and no entropy coding. Other formats still use the codec |
| `VRAMLIFT_QWEN4_GPU_DOWN` | 0 | Enable Q4_K down in the graph with IQ4_XS direct mode. The tier budget includes both projections and down |
| `VRAMLIFT_QWEN4_AFTER` | 3 | CPU visits before a promotion request |
| `VRAMLIFT_QWEN4_MAX_ACTIVE` | 64 | Maximum nonzero Q8_K columns out of 512 for the sparse CPU path |
| `VRAMLIFT_QWEN4_CHECK` | 0 | Set to 1 to recheck all promoted work against native CPU rows |
| `VRAMLIFT_QWEN4_SYNC` | 0 | Set to 1 to pack on the dispatch thread during diagnostics |
| `VRAMLIFT_QWEN4_ACCOUNT` | 0 | Enable logical CPU expert counters for both comparison arms |

The CPU weight estimate sums eligible routed gate, up and down bytes. It adds the source bytes copied for admission and the signed change in down reads, including validation and repeated boundary tiles. It subtracts only promoted gate/up reads that avoided native recomputation. The estimate excludes CPU scratch traffic, prefetch, page faults, primary-cache fills, transfers, dense and shared layers, and non-expert weights. A separate stock executable lacks these counters, so the runner omits the byte comparison in that case.

[MIT license](../LICENSE) · [Strata notice](../third_party/Strata-LICENSE). The model publisher's terms apply to the weights.
