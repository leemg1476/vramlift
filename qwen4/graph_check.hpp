// SPDX-License-Identifier: MIT
#pragma once
#include "device.hpp"
#include "graph.hpp"
#include "pack.hpp"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <stdexcept>

// Match the upstream AVX2 ABI, including MSVC's decorated __restrict names.
namespace strata::quant::avx2 {
void quantize_q8_K_avx2(const float* __restrict, void* __restrict, int64_t);
void dot_q4_K_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void dot_iq4_xs_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
}

namespace vramlift::q4 {
// Exercise a real captured graph and the mapped frames before spending time
// loading weights. This uses only generated matrices, never the user's model.
inline void graph_check(bool direct, bool full = false) {
    if (full && !direct) throw std::invalid_argument("full panel format");
    using namespace strata::quant::avx2;
    struct Resources {
        cudaStream_t stream{};
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        float* x{};
        int32_t* ids{};
        ~Resources() {
            if (stream) cudaStreamSynchronize(stream);
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (stream) cudaStreamDestroy(stream);
            if (ids) cudaFree(ids);
            if (x) cudaFree(x);
        }
    };
    auto check = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    };
    auto device = make_device(4u<<20);
    if (full) device->enable_full();
    if (!device->attach()) throw std::runtime_error("missing graph backend");
    Resources r;
    check(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
    check(cudaMalloc(reinterpret_cast<void**>(&r.x),width*sizeof(float)));
    check(cudaMalloc(reinterpret_cast<void**>(&r.ids),8*sizeof(int32_t)));
    constexpr int layer = 19, expert = 37, key = 256*layer + expert;
    constexpr size_t offset = 64, row_bytes = blocks*136;
    std::vector<Byte> weights(rows*row_bytes);
    UInt seed = 731;
    for (auto& b : weights) {
        seed = seed*1664525u + 1013904223u;
        b = Byte(seed >> 24);
    }
    for (size_t i = 0; i < weights.size(); i += 136) {
        weights[i+1] = Byte(0x0c + (weights[i+1]&3)); // small, finite scales
        // Mix highly compressible rows and rows with uniform symbols.
        if ((i/row_bytes)%2 == 0) std::memset(weights.data()+i+8,0x77,128);
    }
    std::vector<Byte> bytes;
    if (direct) bytes = weights;
    else bytes = pack<IQ4>(weights.data(),weights.data()+hidden*row_bytes,Model(IQ4)).bytes;
    std::vector<Byte> down;
    if (full) {
        down.resize(direct_down_bytes);
        for (auto& b : down) {
            seed = seed*1664525u + 1013904223u;
            b = Byte(seed >> 24);
        }
        for (size_t i = 0; i < down.size(); i += 144) {
            down[i+1] = Byte(0x0c + (down[i+1]&3));
            down[i+3] = Byte(0x0c + (down[i+3]&3));
        }
        bytes.insert(bytes.end(),down.begin(),down.end());
    }
    check(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
    graph_layer(layer,r.x,r.ids,r.stream);
    check(cudaStreamEndCapture(r.stream,&r.graph));
    check(cudaGraphInstantiate(&r.exec,r.graph,0));
    alignas(64) float values[width];
    alignas(64) Q8 q[blocks]{};
    int tested = 0, down_tested = 0;
    for (int t = 0; t < 6; ++t) {
        int32_t ids[] = {3,4,8,11,12,15,22,25};
        if (t != 4) ids[(t*3+2)%8] = expert;
        if (t == 1) device->publish(key,IQ4,offset,std::move(bytes),direct);
        for (int i = 0; i < width; ++i) {
            seed = seed*1664525u + 1013904223u;
            values[i] = (int(seed>>16)-32768)/32768.f;
            if (t == 2) values[i] = 0.f;
            if (t == 3 && i%256 < 2) values[i] = (i%2) ? -2.f : 2.f;
        }
        quantize_q8_K_avx2(values,q,width);
        graph_begin(1);
        check(cudaMemcpyAsync(r.ids,ids,sizeof(ids),cudaMemcpyHostToDevice,r.stream));
        check(cudaMemcpyAsync(r.x,values,sizeof(values),cudaMemcpyHostToDevice,r.stream));
        check(cudaGraphLaunch(r.exec,r.stream));
        check(cudaStreamSynchronize(r.stream));
        const float* actual = device->lookup(key,IQ4,offset,q);
        if (t == 0 || t == 4) {
            if (actual) throw std::runtime_error("stale graph result");
            continue;
        }
        if (!actual) throw std::runtime_error("missing graph result");
        for (int i = 0; i < rows; ++i) {
            float ref = 0;
            dot_iq4_xs_q8_K_opt(width,&ref,weights.data()+i*row_bytes,q);
            if (std::memcmp(&ref,actual+i,sizeof(float))) {
                std::fprintf(stderr,"vramlift-test: sample=%d row=%d host=%.9g device=%.9g\n",t,i,ref,actual[i]);
                throw std::runtime_error("IQ4_XS CUDA graph self-test failed");
            }
            ++tested;
        }
        if (full) {
            const auto y = device->lookup_down(key,offset,actual);
            if (!y.values || !y.quant || device->lookup_down(key,offset+16,actual).values)
                throw std::runtime_error("invalid graph down mapping");
            for (int i = 0; i < width; ++i) {
                float ref = 0;
                dot_q4_K_q8_K_opt(hidden,&ref,down.data()+i*288,y.quant);
                if (std::memcmp(&ref,y.values+i,sizeof(float)))
                    throw std::runtime_error("Q4_K CUDA down self-test failed");
                ++down_tested;
            }
        }
    }
    if (full) std::fprintf(stderr,"vramlift-test: GPU down vs AVX2 PASS rows=%d\n",down_tested);
    std::fprintf(stderr,"vramlift-test: GPU vs AVX2 PASS rows=%d misses=2 direct=%d\n",tested,int(direct));
}
} // namespace vramlift::q4
