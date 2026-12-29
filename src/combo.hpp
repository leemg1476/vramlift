// Experimental Muse-Glimmer Q4_K path for a single T4. Off unless STRATA_COMBO is set.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "glimmer_cpu_ffn.hpp"
namespace strata::glimmer {
class GlimmerModelData;
struct GlimmerLayerWeights;
namespace combo {
struct Plan;
struct State {
    Plan* p = nullptr;
    bool enabled = false, check = false;
    bool packed[52]{}, cpu[52]{}, direct[52]{};
    void setup(GlimmerModelData&,int slots);
    void ready();
    void decode(int l, void* xq, void* aq, float* out, cudaStream_t stream);
    void expand(int l, const GlimmerLayerWeights& orig, GlimmerLayerWeights& tmp, cudaStream_t stream);
    void verify_gpu(int l, const float* out, cudaStream_t stream);
    void before(int l, CpuFfnSliceParams& a, cudaStream_t stream);
    void worker(int l, CpuFfnSliceParams& a, int wid, int nw);
    void after(int l, CpuFfnSliceParams& a);
    void finish();
    ~State();
};
}}
