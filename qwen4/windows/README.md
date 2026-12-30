# VRAMLift for Windows x64

[한국어 사용 안내](QUICKSTART.ko.txt) · [Qwen4 internals](../README.md) · [CPU parity, 40 layers](../../results/qwen4-35b-a3b/host-iq4-xs-msvc.csv)

The desktop client runs a single Qwen4-35B-A3B text request on an existing Strata UD-IQ4_XS installation. It reads the 40-layer trunk, PLE table, native pack and expert profile in place. It leaves the installed Strata program and the weights alone. The application has no model download step, server or network client.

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
- The desktop pins Strata repeatable mode for all passes. It disables the CPU prefill share, adaptive overlap and timing-based window selection, sends nonresident misses to the CPU and holds primary slots fixed. Check the repeated baseline before interpreting the token agreement.
- **기본 질문 4개 순차 비교** processes the four built-in examples one by one, using independent processes. It ignores the question box. The first output folder contains `measurements.txt` with one row per completed case. Cases 1–4 cover a science explanation, a travel plan, Python and a coin puzzle. Case 0 denotes a custom prompt. `seq` tests exact generated token equality. `repeat_seq` also requires equal CPU job counts between the two baseline runs. A dash means the control was disabled.
- The same-prefix score compares the next-token argmax at each reference position. The free-running sequence check is separate. Missing counters, failed projection checks, zero hits and multi-token windows invalidate a comparison.
- CPU expert MiB/token counts logical source reads for eligible experts plus admission and down-panel adjustments. It excludes the primary cache’s transfers, other weights and hardware effects. All runs use the same primary slot count. The second and third allocate an additional VRAM tier within the device limit. This comparison does not give the baseline that extra space as full-expert slots.
- Each run writes settings, token IDs and diagnostics to a fresh `runs` subfolder. Token IDs can reveal the original conversation. Keep these files private.

The defaults use 4,096 primary slots, 128 MiB of extra gate/up memory, five CPU workers plus the host thread, and a 1,024 MiB reserve. Reduce the primary slot count if the memory preflight fails. The reserve participates in preflight and does not auto-resize the primary cache. The **IQ4_XS 원본 캐시** checkbox reorders the original IQ4_XS codes and scales in place on upload. Four adjacent rows share a tile. Each lane fetches its eight selectors in one aligned 16-byte load per block and uses DP4A. The byte count stays constant. The default uses lossless row compression.

Each enabled run first checks 4,096 synthetic IQ4_XS outputs and two cache misses on the GPU. During decoding, the gate/up kernels are part of Strata's captured graph. A CPU worker never launches or waits for CUDA from inside the layer callback. If the last log line does not change for 300 seconds at startup or 90 seconds after graph capture, the parent stops the isolated run and reports its final lines.

The native module exposes a typed in-process call for a single generation. The desktop application starts another copy of itself for each arm so that all CUDA allocations and process-wide Strata state are released between runs. This also lets **중지** stop only that run.

See the [RTX 3060 measurements and caveats](../../results/qwen4-35b-a3b/RTX3060.md) before choosing a mode.

To recalculate the exported counters locally, run `python results/qwen4-35b-a3b/verify.py "path/to/measurements.txt"` from the checkout. The script accepts multiple exports and groups results by build, method, slot count, tier size, threshold and token limit. Keep worker counts, model and hardware identical across exports you pool. The text export does not contain these details. A local export can include fewer than four rows if a suite was interrupted.

## Additional checks

Use the following commands with an existing local first shard. The last test requires a matching NVIDIA GPU. Each of the two pool tests injects one fault to check the native fallback.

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
