// SPDX-License-Identifier: MIT
#pragma once
#include "down.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include <cstdio>

namespace vramlift::q4 {
namespace cpu = strata::kernels::cpu;

// Both the two-phase pool and the dependency scheduler call these helpers.
// No worker writes outside its original [begin, end) row range.
inline bool copy_ff(const cpu::ExpertJobMulti& job, float* ff, int begin, int end) {
    if (!job.vl.ff || job.nt != 1) return false;
    std::memcpy(ff+begin, job.vl.ff+begin, (end-begin)*sizeof(float));
    return true;
}

// CUDA and the host math library can round expf differently. The CPU has
// already quantized its own SiLU product. Only reuse a GPU down result
// computed from identical Q8_K blocks, including the scale and group sums.
inline bool same_hidden(const Q8* gpu, const void* native) {
    if (!gpu || !native) return false;
    for (int i = 0; i < hidden/256; ++i) {
        // The sums of an all-zero block are unspecified by the CPU encoder.
        const size_t n = gpu[i].d == 0 ? offsetof(Q8,sums) : sizeof(Q8);
        if (std::memcmp(gpu+i, static_cast<const Byte*>(native)+i*sizeof(Q8), n)) return false;
    }
    return true;
}

inline bool try_down(const cpu::ExpertJobMulti& job, const cpu::NativeFmt& fmt,
                     const void* const* hq, cpu::NativeArithmetic arithmetic, int begin, int end) {
    const Job& vl = job.vl;
    if (job.nt != 1 || !vl.counters || vl.counters->failed.load()) return false;
    int active = hidden;
    if (vl.gpu_down) {
        if (fmt.gu_type != IQ4 || fmt.d_type != Q4 || !same_hidden(vl.gpu_hidden,hq[0])) {
            if (!begin) ++vl.counters->gpu_down_fallback;
            return false;
        }
        std::memcpy(job.out[0]+begin, vl.gpu_down+begin, (end-begin)*sizeof(float));
    } else {
        if (!vl.down && (!vl.request_down || begin != 0)) return false;
        Q8 x[hidden/256];
        std::memcpy(x, hq[0], sizeof(x));
        active = Down::nonzero(x);
        if (active > vl.max_active) return false;
        if (!vl.down) {
            // Learn sparsity from the CPU's already-quantized activation.
            vl.request_down->store(true);
            return false;
        }
        vl.down->run(x, job.out[0], begin, end);
    }
    if (vl.check) {
        float reference[width];
        float* out[] = {reference};
        if (arithmetic == cpu::NativeArithmetic::WindowInvariant)
            cpu::native_down_rows_invariant(fmt, job.blob, hq, 1, out, begin, end);
        else
            cpu::native_down_rows(fmt, job.blob, hq, 1, out, begin, end);
        const auto n = (end-begin)*sizeof(float);
        if (std::memcmp(reference+begin, job.out[0]+begin, n)) {
            std::memcpy(job.out[0]+begin, reference+begin, n);
            if (!vl.counters->failed.exchange(true))
                std::fprintf(stderr, "vramlift: down mismatch, reverting to Strata\n");
        }
        if (begin == 0 && vl.down_checked) vl.down_checked->store(true);
        vl.counters->down_checks += end-begin;
    }
    // Count a boundary tile again when two workers both evaluate it.
    const int tiles = (end+31)/32 - begin/32;
    const int64_t packed = vl.gpu_down ? 0 : int64_t(vl.down->logical_bytes(active)/(width/32))*tiles;
    const int64_t original = int64_t(end-begin)*fmt.d_row;
    vl.counters->down_extra_bytes += packed - (vl.check ? 0 : original);
    vl.counters->down_rows += end-begin;
    vl.counters->down_skipped_columns += uint64_t(hidden-active)*(end-begin);
    return true;
}
} // namespace vramlift::q4
