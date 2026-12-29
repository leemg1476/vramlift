// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"

namespace vramlift::q4 {
constexpr int threads = 128;
struct Batch {
    const Byte* panels[8];
    const Q8* input;
    float* result;
    const Table* table;
};

// One layer, one activation vector, up to eight CPU-routed experts.
// The table is read cooperatively. The last dimension is always a full warp.
template<int Type>
__device__ __forceinline__ void compute(Batch job) {
    __shared__ Table lookup;
    for (int i = int(threadIdx.x); i < 512; i += threads)
        lookup.entry[i] = job.table->entry[i];
    __syncthreads();
    const int e = int(blockIdx.y);
    const int r = (int(blockIdx.x)*threads + int(threadIdx.x)) / 8;
    const int lane = int(threadIdx.x) & 7;
    Partial v = lane_dot<Type>(job.panels[e], r, lane, job.input, lookup);
    #pragma unroll
    for (int d = 4; d; d /= 2) {
        v.sum = __fadd_rn(v.sum, __shfl_down_sync(0xffffffff, v.sum, d, 8));
        if (Type == Q4 && d < 4)
            v.bias = __fadd_rn(v.bias, __shfl_down_sync(0xffffffff, v.bias, d, 8));
    }
    if (!lane) job.result[e*rows + r] = Type == IQ4 ? v.sum : __fadd_rn(v.sum, v.bias);
}
extern "C" __global__ void vramlift_iq4xs(Batch batch) { compute<IQ4>(batch); }
extern "C" __global__ void vramlift_q4k(Batch batch) { compute<Q4>(batch); }
extern "C" __global__ void vramlift_q5k(Batch batch) { compute<Q5>(batch); }
} // namespace vramlift::q4
