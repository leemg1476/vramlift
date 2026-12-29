// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include "device.hpp"
#include "device.cuh"
#include "pack.hpp"
#include <stdexcept>

namespace vramlift::q4 {
namespace {
void require(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

constexpr size_t input_size = blocks*sizeof(Q8);
constexpr size_t output_size = 8*rows*sizeof(float);
constexpr size_t upload_size = rows*(4 + blocks*176);
constexpr size_t reserved = (input_size + output_size + 3*sizeof(Table) + 255) & ~size_t(255);

struct CudaDevice final : Device {
    int device = 0;
    cudaStream_t stream = nullptr;
    Byte* arena = nullptr;
    Byte* stage = nullptr;
    size_t usable = 0;
    Table* tables = nullptr;
    Q8* input = nullptr;
    float* output = nullptr;

    void init(size_t bytes) {
        if (bytes < reserved + upload_size) throw std::invalid_argument("arena too small");
        require(cudaGetDevice(&device));
        int least = 0, highest = 0;
        require(cudaDeviceGetStreamPriorityRange(&least, &highest));
        require(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, highest));
        // Allocate before Strata sizes its normal cache. No device allocations,
        // pageable transfers or default-stream waits during the layer callback.
        require(cudaMalloc(reinterpret_cast<void**>(&arena), bytes));
        require(cudaMallocHost(reinterpret_cast<void**>(&stage), output_size + input_size + upload_size));
        usable = bytes - reserved;
        tables = reinterpret_cast<Table*>(arena + usable);
        input = reinterpret_cast<Q8*>(tables + 3);
        output = reinterpret_cast<float*>(reinterpret_cast<Byte*>(input) + input_size);
        const Table h[] = {Model(IQ4).decode, Model(Q4).decode, Model(Q5).decode};
        require(cudaMemcpy(tables, h, sizeof(h), cudaMemcpyHostToDevice));
        // Resolve modules before entering the graph/host handshake.
        cudaFuncAttributes a{};
        require(cudaFuncGetAttributes(&a, vramlift_iq4xs));
        require(cudaFuncGetAttributes(&a, vramlift_q4k));
        require(cudaFuncGetAttributes(&a, vramlift_q5k));
    }

    size_t capacity() const override { return usable; }

    void check_device() const {
        int current;
        require(cudaGetDevice(&current));
        if (current != device) throw std::runtime_error("CUDA device changed");
    }

    void upload(size_t offset, const Byte* data, size_t length) override {
        if (length > upload_size || offset > usable || length > usable-offset)
            throw std::out_of_range("panel upload outside arena");
        check_device();
        Byte* pinned = stage + output_size + input_size;
        std::memcpy(pinned, data, length);
        require(cudaMemcpyAsync(arena + offset, pinned, length, cudaMemcpyHostToDevice, stream));
        require(cudaStreamSynchronize(stream));
    }

    const float* evaluate(int type, const size_t* offsets, int count, const void* x) override {
        check_device();
        if (count < 1 || count > 8 || (type != IQ4 && type != Q4 && type != Q5))
            throw std::invalid_argument("invalid GPU batch");
        Batch batch{};
        for (int i = 0; i < count; ++i) {
            if (offsets[i] >= usable) throw std::out_of_range("bad arena offset");
            batch.panels[i] = arena + offsets[i];
        }
        batch.input = input;
        batch.result = output;
        batch.table = tables + (type == IQ4 ? 0 : type == Q4 ? 1 : 2);
        std::memcpy(stage + output_size, x, input_size);
        require(cudaMemcpyAsync(input, stage + output_size, input_size, cudaMemcpyHostToDevice, stream));
        dim3 grid(rows*8/threads, count);
        if (type == IQ4) vramlift_iq4xs<<<grid,threads,0,stream>>>(batch);
        else if (type == Q4) vramlift_q4k<<<grid,threads,0,stream>>>(batch);
        else vramlift_q5k<<<grid,threads,0,stream>>>(batch);
        require(cudaGetLastError());
        require(cudaMemcpyAsync(stage, output, count*rows*sizeof(float), cudaMemcpyDeviceToHost, stream));
        require(cudaStreamSynchronize(stream));
        return reinterpret_cast<const float*>(stage);
    }

    ~CudaDevice() override {
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        if (stream) cudaStreamDestroy(stream);
        if (stage) cudaFreeHost(stage);
        if (arena) cudaFree(arena);
        if (previous != device) cudaSetDevice(previous);
    }
};
} // namespace

std::unique_ptr<Device> make_device(size_t bytes) {
    auto dev = std::make_unique<CudaDevice>();
    dev->init(bytes);
    return dev;
}
} // namespace vramlift::q4
