// SPDX-License-Identifier: MIT
// The desktop client loads this module once per run, in an isolated copy of
// itself. Call Strata in process. No shell, command line or server is involved.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

int vl_strata_generate(int argc, char** argv);

namespace {
std::string utf8(const wchar_t* src) {
    if (!src || !*src) throw std::invalid_argument("empty model path");
    const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, src, -1,
                                       nullptr, 0, nullptr, nullptr);
    if (n <= 1) throw std::invalid_argument("invalid model path");
    std::string s(n, '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, src, -1,
                             s.data(), n, nullptr, nullptr))
        throw std::invalid_argument("invalid path encoding");
    s.pop_back();
    return s;
}
void setting(const char* key, int value) {
    if (_putenv_s(key, std::to_string(value).c_str()))
        throw std::runtime_error("cannot set engine options");
}
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace

// mode 0=reference, 1=accelerated, 2=same-prefix audit, 3=interactive.
// The caller supplies a new working directory with prompt.ids and, for
// mode 2 only, reference.ids. All output stays in this working directory.
extern "C" __declspec(dllexport) int __cdecl vl_generate(
        const wchar_t* pack, const wchar_t* trunk, const wchar_t* ple,
        const wchar_t* profile, int mode, int tokens, int workers,
        int reserve_mib, int tier_mib, int after) {
    if (mode < 0 || mode > 3 || tokens < 1 || tokens > 1024 ||
        workers < 1 || workers > 64 || reserve_mib < 512 || reserve_mib > 4096 ||
        tier_mib < 2 || tier_mib > 2048 || after < 1 || after > 100) return 10;
    FILE* log = nullptr;
    if (freopen_s(&log, "stderr.log", "wbx", stderr) ||
        freopen_s(&log, "stdout.log", "wbx", stdout)) return 11;
    try {
        cudaDeviceProp gpu{};
        check(cudaSetDevice(0));
        check(cudaGetDeviceProperties(&gpu, 0));
        size_t free_vram = 0, total_vram = 0;
        check(cudaMemGetInfo(&free_vram, &total_vram));
        std::fprintf(stderr, "GPU: %s (sm_%d%d) free %zu / %zu MiB\n",
                     gpu.name, gpu.major, gpu.minor, free_vram >> 20, total_vram >> 20);
        if (free_vram < (size_t(reserve_mib + tier_mib + 2048) << 20))
            throw std::runtime_error("Insufficient free VRAM");
        setting("STRATA_Q4_OPT", 1);
        setting("VRAMLIFT_QWEN4_ACCOUNT", 1);
        setting("VRAMLIFT_QWEN4_MIB", mode == 0 ? 0 : tier_mib);
        setting("VRAMLIFT_QWEN4_AFTER", after);
        setting("VRAMLIFT_QWEN4_CHECK", mode == 2);
        std::vector<std::string> args = {
            "VRAMLift", "--pack", utf8(pack), "--native", utf8(trunk),
            "--native-dense-gguf", utf8(trunk), "--ple-gguf", utf8(ple),
            "--expert-profile", utf8(profile), "--expert-cache", "auto",
            "--vram-reserve-mib", std::to_string(reserve_mib),
            "--pool-workers", std::to_string(workers), "--prefill", "128",
            "--max-context", "2048", "--kv", "fp16", "--greedy",
            "--tokens-file", "prompt.ids", "--max-new", std::to_string(tokens),
            "--spec", "2", "--suffix-draft", "0", "--lookup-chain", "0",
            "--lookup-max-t", "0", "--spec-min-p", "0.1", "--adapt-every", "0"
        };
        if (mode == 2) args.insert(args.end(), {"--spec-follow", "reference.ids"});
        if (mode == 3) args.emplace_back("--stop-eos");
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        return vl_strata_generate(int(args.size()), argv.data());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VRAMLift: %s\n", e.what());
        return 12;
    }
}
