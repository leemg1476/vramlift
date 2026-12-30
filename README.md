# VRAMLift

**More weights in VRAM. Fewer reads from RAM.**

[한국어](README.ko.md) · [Reproduce the benchmark](docs/benchmark.md) · [Muse in Colab](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/VRAMLift.ipynb)

## Choose a model

| Model | Integration | Evidence |
|---|---|---|
| [Muse-Glimmer 1.5 30B](docs/benchmark.md) | Strata Glimmer | Full 28-prompt comparison on a 12 GiB capped T4 |
| [Qwen4-35B-A3B](qwen4/README.md) | Strata `q4_lite`, UD-Q4_K_M + UD-IQ4_XS | Per format, 40 layers, 122 experts, 1,499,136 bit-exact CPU outputs. [RTX 3060 test with UD-IQ4_XS](results/qwen4-35b-a3b/RTX3060.md) |

The [Qwen4 port](qwen4/) can share primary expert slots or use a separate cache. It preserves the model's original quantized values. Sampled gate/up storage fell **2.36%** for UD-Q4_K_M and **0.74%** for UD-IQ4_XS. [Windows desktop client](qwen4/windows/). [Open the Qwen4 CUDA check in Colab](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/Qwen4.ipynb).

[RTX 3060, r5b](results/qwen4-35b-a3b/RTX3060-r5b.md) shared 4,352 primary slots while keeping the original expert assignment. Across four 512-token requests without speculative decoding, **2,048/2,048** next-token choices matched. Pooled decoding went from **42.40 to 47.45 tokens/s (+11.91%)**. Logical host reads for routed experts fell **62.98%**, including reloads and staging. Speed improved on three of four prompts. Whole-model DRAM traffic remains unmeasured. [Earlier r4 comparison](results/qwen4-35b-a3b/RTX3060-r4.md).

## Muse-Glimmer 1.5 30B

VRAMLift is an experimental patch for [Strata Glimmer](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer). It losslessly packs the GPU's existing Q4_K weights, uses the space to move more feed-forward work to the GPU, and skips CPU weight columns whose quantized input is exactly zero.

On one **Tesla T4 capped at 12 GiB**, VRAMLift decoded **1.94× faster** than the unmodified engine. Both generated the same token sequence on all 28 prompts. The benchmark used Muse-Glimmer 1.5 30B INT4, one request at a time and no speculative decoding.

| Metric | Strata | VRAMLift |
|---|---:|---:|
| Decode throughput | 1.170 tok/s | **2.267 tok/s** |
| Decode time for 1,436 positions | 1,227.87 s | **633.42 s** |
| Logical host weight reads per token | 3,605.75 MB | **1,712.99 MB** |
| Peak sampled process VRAM | 11,364 MiB | 11,728 MiB |
| Minimum free GPU memory | 473.8 MiB | 109.8 MiB |

The **52.49% reduction** counts the host weight bytes addressed by decoding. Physical DRAM bus traffic was unavailable. Both runs used the same cap, and the patch used 364 MiB more peak VRAM. Including prefill, throughput improved **1.44×**. These numbers describe this model, device and prompt set.

[Per-prompt results](results/t4-12g/questions.csv) · [All 52 layers](results/t4-12g/layers.csv) · [Original run](results/t4-12g/stock28) · [Patched run](results/t4-12g/combo28)

## Verify the results on a CPU

Python 3.11+ and its standard library are enough. The verifier checks the generated IDs, GPU memory samples, timings and weight counters included in this repository.

```bash
git clone https://github.com/leemg1476/vramlift.git
cd vramlift
python bench/verify.py
python -m unittest discover -s tests
```

## How the Muse patch works

1. [Pack GPU weights](src/lossless.cuh). The model has repeated Q4_K coefficients. A reversible codec saves 1,285.7 MiB across the original GPU feed-forward matrices. The loader checks the representation and verifies reconstruction.
2. [Move gate and up projections](src/combo.cu). Of the 1,254 groups originally assigned to the CPU, 850 now compute their gate and up projections on the GPU. The GPU reproduces the CPU's Q8_K input arithmetic. The CPU still applies the activation, requantizes and computes the host down projection.
3. [Read fewer CPU columns](src/combo_host.cpp). A compact header uses 5 bytes per block instead of 16. Each active column reads one aligned 64-byte line per 128 output rows. A zero in the original quantized input lets the kernel skip that line.

The implementation retains the 52-layer architecture and the original quantized weight values. It requires the coefficient pattern found in the [tested GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The CUDA code targets SM 7.5 and the CPU path needs AVX2 and F16C. Other GGUF variants and GPUs need separate validation.

## Run on a T4

Use a fresh Linux x86-64 environment with an idle Tesla T4, CUDA, CMake, Git and a C++20 compiler. This command downloads a **15.69 GB** model and runs two prompts. The [benchmark guide](docs/benchmark.md) covers the full run, a local model file and manual builds.

```bash
python -m pip install nvidia-ml-py
python bench/run.py --suite first --download --output work/smoke
```

## License

VRAMLift is released under the [MIT License](LICENSE).

The patch is independent of upstream Strata. The repository includes the [Strata MIT notice](third_party/Strata-LICENSE). The model weights remain with their publisher.
