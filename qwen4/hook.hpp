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

inline bool try_down(const cpu::ExpertJobMulti& job, const cpu::NativeFmt& fmt,
                     const void* const* hq, cpu::NativeArithmetic arithmetic, int begin, int end) {
    const Job& vl = job.vl;
    if (job.nt != 1 || (!vl.down && (!vl.request_down || begin != 0)) ||
        vl.counters->failed.load()) return false;
    Q8 x[hidden/256];
    std::memcpy(x, hq[0], sizeof(x));
    int active = Down::nonzero(x);
    if (active > vl.max_active) return false;
    if (!vl.down) {
        // Learn sparsity from the CPU's already-quantized activation. The next
        // hit can copy this expert's down panel while the job still owns it.
        vl.request_down->store(true);
        return false;
    }
    vl.down->run(x, job.out[0], begin, end);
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
    const int64_t packed = int64_t(vl.down->logical_bytes(active)/(width/32))*tiles;
    const int64_t original = int64_t(end-begin)*fmt.d_row;
    vl.counters->down_extra_bytes += packed - (vl.check ? 0 : original);
    vl.counters->down_rows += end-begin;
    vl.counters->down_skipped_columns += uint64_t(hidden-active)*(end-begin);
    return true;
}
} // namespace vramlift::q4
