# VRAMLift for Windows x64

[한국어 사용 안내](QUICKSTART.ko.txt) · [Qwen4 internals](../README.md) · [CPU parity, 40 layers](../../results/qwen4-35b-a3b/host-iq4-xs-msvc.csv)

The desktop client runs a single Qwen4-35B-A3B text request on an existing Strata UD-IQ4_XS installation. It reads the 40-layer trunk, PLE table, native pack and expert profile in place. It leaves the installed Strata program and the weights alone. The application has no model download step, server or network client.

## Sharing the primary slots (r5b, experimental)

See the [r5b RTX 3060 measurements and transfer accounting](../../results/qwen4-35b-a3b/RTX3060-r5b.md).

Select **기본 슬롯 공유 · 실험** to keep the same primary residency mask, profile and
native compute assignment in both arms. The limit (2,912 MiB by default)
caps reuse of the 4,352 primary slots. It does not reserve another expert arena. The CUDA cache allocation for the directory,
input, outputs, lookup tables, addresses and transfer counter is 209,928 bytes
(0.20 MiB). This excludes the CUDA context, module loading, graph nodes, allocator
rounding and mapped host buffers. The startup probe temporarily allocates
eight staging slots before loading the model.
The desktop sets `STRATA_VERIFY_DEVICE_HITS=1` and `STRATA_ARENA_RELEASE=0`
in both arms. This is an explicit, fixed-placement baseline.

This mode is limited to one-shot, single-GPU, single-token decode after prefill
using contiguous IQ4_XS/Q4_K experts in Strata's RAM arena. Low-use native slots
with mapped, pinned backing are eligible. If the router later selects a displaced
native expert, the graph copies the untouched host blob to an idle Strata staging
slot, then uses the original grouped GPU operation. A dedicated startup test checks
two such transfers and six untouched slots. A failure invalidates the run.

The measurement table appends `spills installed mapped stage_reads audit_spills`.
The reported weight count includes one full expert per spill and two extra reads
per installed panel (temporary buffer and pinned DMA source). A miss on the last
token can be admitted but never installed. Validation cross-checks the GPU transfer
counter against the host's count from all 320 expert IDs per token. Run the normal
verification command without `--paired`. For r4's two references select
**원본 · gate/up/down** with **3,104 + 2,028 MiB** and enable budget comparison.

## Build

Use an x64 MSVC developer prompt on Windows 10/11, Git, Python 3.11+, .NET Framework 4.8, CMake 3.24+, Ninja and CUDA 12.x with cuBLAS. The tested build used MSVC 19.39, CUDA 12.8, CMake 3.31 and compute capability 8.6. Keep the source tree for compiling separate from the folder containing the weights. From the VRAMLift checkout in PowerShell, run

```powershell
git init -q work/Strata-q4
git -C work/Strata-q4 fetch --depth 1 https://github.com/Niko1221/Strata.git 464a7bde8c67caf98a65a971fa8bc9856720941c
git -C work/Strata-q4 checkout --detach FETCH_HEAD
python qwen4/install.py work/Strata-q4
python qwen4/windows/build.py work/Strata-q4 work/build-q4 work/desktop --arch 86
```

`build.py` compiles the native DLL and three parity tools. It builds the .NET client with the Framework compiler, checks the log parser and stages an app folder with the CUDA runtime and notices. Use a fresh destination each time. If needed, set `--cuda` to the CUDA 12 toolkit root and `--crt` to the x64 Microsoft.VC*.CRT redistributable folder. Otherwise install the x64 Visual C++ runtime on the target. For a local tokenizer test, add `--gguf` and the path to the original UD-IQ4_XS shard 1. Supply `--model-root` as well to check a prepared model directory.

## Select the model

Open `VRAMLift.exe` in the fully extracted folder. The default root is `C:\AI\Strata` on a system with Windows on C. The **Strata 폴더** button selects a different root containing both `models` and `packs`. This is the expected layout, with example names.

```text
models/
  qwen4-35b-a3b/
    trunk40-UD-IQ4_XS.gguf
    Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
    expert-profile-40x256.bin
packs/
  qwen4-35b-a3b-ud-iq4_xs/
    dense.bin
    index.txt
    native_experts.txt
```

The reader checks all 120 expert descriptors, the 40 × 256 STRP header and the PLE tensor. A differently named shard 2 must contain the compatible `per_layer_token_embd.weight` table. Prefer the matching IQ4_XS shard when available. If the trunk omits tokenizer metadata, keep the original IQ4_XS first shard beside it. The standalone application supports one user turn with reasoning disabled. The Compact `.strata` container and unprepared raw shards are outside this client’s scope.

## Run and compare

- **VRAMLift로 답변 생성** generates a reply and stops at the end of the turn.
- **Strata와 비교** starts a fresh process for each pass. The first disables the extra cache, the second enables it and the third follows the first run's token IDs while rechecking every promoted projection. The first two determine the speed ratio. The **Strata 반복 대조** option defaults to on and repeats the baseline as a fourth pass to check repeatability.
- Each pass uses greedy decoding, FP16 KV, 2,048 context positions, a prefill chunk of 128 and one token per decode window. The benchmark continues to its fixed token limit even past an end marker. Only the first reply is displayed.
- All passes use Strata repeatable mode. Nonresident experts go to the CPU. The timing-driven prefill split and adaptive window selection are disabled. **같은 가중치 용량의 Strata도 비교** adds a separate reference and replay. For every 13 MiB of secondary memory, the extra reference gets eight more primary slots. The VRAMLift free run is shared by both comparisons. Its time and generated sequence are counted once per comparison.
- **기본 질문 4개 순차 비교** uses the four examples in independent processes and ignores the question box. Case IDs 1–4 cover a science explanation, a travel plan, Python and a coin puzzle. Case 0 denotes a custom prompt. There are 24 passes with all options enabled. The first case folder contains `measurements.txt` with one line per finished comparison. A row with `ref_slots == slots` is the fixed-placement comparison. A larger `ref_slots` marks a separate reference with the same expert weight budget. `seq` compares free-running IDs. `repeat_seq` also requires equal CPU job counts between the two baseline runs. A dash means the control was disabled or belongs to the other reference.
- The same-prefix score compares the next-token argmax at each reference position. The free-running sequence check is separate. Missing counters, failed projection checks, zero hits and multi-token windows invalidate a comparison. The first mismatch (`first_diff`) and end positions (`ref_end`, `test_end`) are one-based, with zero for no event. `live_matches` counts matches through the reference's first end token, inclusive, or all generated positions if there is none. Timing and bytes always cover the full requested length.
- In a fixed split, CPU expert MiB/token counts logical source reads for eligible experts, including copies and validation reads. It excludes the primary cache's transfers, other weights and hardware effects. Equal expert budgets may give different total VRAM allocations.
- Each run writes settings, token IDs and diagnostics to a fresh `runs` subfolder. Token IDs can reveal the original conversation. Keep these files private.

The fixed split presets divide 7,072 MiB between two caches. For the r4 run use 3,104 primary slots plus 2,028 MiB, five CPU workers and a host thread, a 1,024 MiB reserve, and 512 tokens. The experimental r5b desktop build opens in shared mode. Choose **캐시 배정** to change the split or edit the fields independently. Reduce slots if preflight fails. When comparing a second reference, choose a multiple of 13 MiB. If a machine is short on VRAM, lower the combined budget.

The **원본 · gate/up/down** mode uses four-row IQ4_XS tiles and Q4_K down. It recomputes the Q8_K hidden state on the CPU before accepting a down result. `fallback` counts cases that needed CPU down. The audited replay has its own counter. The **원본 · gate/up** mode leaves down to the CPU. **무손실 압축 · gate/up** uses the lossless row codec. To reproduce the r3 direct test, use the middle option, 4,096 slots, 416 MiB and 256 tokens.

Each enabled run first checks 4,096 synthetic IQ4_XS outputs and two cache misses on the GPU. Full panels also require 8,192 bitwise-equal Q4_K down outputs against AVX2. During decoding, the gate/up kernels are part of Strata's captured graph. A CPU worker never launches or waits for CUDA from inside the layer callback. If the last log line does not change for 300 seconds at startup or 90 seconds after graph capture, the parent stops the isolated run and reports its final lines.

The native module exposes a typed in-process call for a single generation. The desktop application starts another copy of itself for each arm so that all CUDA allocations and process-wide Strata state are released between runs. This also lets **중지** stop only that run.

See the [RTX 3060 measurements and caveats](../../results/qwen4-35b-a3b/RTX3060.md) before choosing a mode.

To recalculate the exported counters locally, run `python results/qwen4-35b-a3b/verify.py "path/to/measurements.txt"` from the checkout. The script accepts multiple exports and groups results by build, method, both slot counts, tier size, threshold and token limit. Keep worker counts, model and hardware identical across exports you pool. The text export does not contain these details. A local export can include fewer than the expected number of rows if a suite was interrupted.

For a shared-slot export with controls, use `--shared-suite` with one file.
This checks the four built-in cases in order and requires repeat timings.
Check the printed `control` and `sequence` flags separately. The r5 family
shares a file format. Record the executable version alongside the table.
The compute, admission, staging and spill terms add up to the candidate
logical read count. The H2D payload is a subset of those bytes.

For an r4 run with both references, add `--paired`. This checks each adjacent pair for the same free-running candidate, validates the extra reference's budget and rejects an incomplete pair. It cannot detect a missing pair of rows at the end. For the entire four-question suite, expect eight rows in order, two per case. The pooled `faster_baseline_ratio` divides the sum of the shorter Strata times for each question by the sum of the VRAMLift times. This sensitivity check requires every repeated baseline to agree on tokens and CPU work. It does not add any VRAMLift timings.

## Additional checks

Use the following commands with an existing local first shard. The last test requires a matching NVIDIA GPU. Pool tests inject faulty results to exercise the fallback. The full-panel tests also use a perturbed intermediate activation.

```powershell
python qwen4/samples.py work/iq-samples --iq4-xs --gguf $env:QWEN4_FIRST_SHARD
.\work\build-q4\vramlift_host.exe work/iq-samples --iq4-xs
$env:STRATA_POOL_DEP = '0'
.\work\build-q4\vramlift_pool.exe work/iq-samples --iq4-xs
$env:STRATA_POOL_DEP = '1'
.\work\build-q4\vramlift_pool.exe work/iq-samples --iq4-xs
Remove-Item Env:STRATA_POOL_DEP
.\work\build-q4\vramlift_cuda.exe work/iq-samples --iq4-xs
```
