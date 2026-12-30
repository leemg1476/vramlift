// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vramlift::q4 {
// The host simulator for tests implements this same interface. Only the CUDA
// implementation is linked into Strata. Offsets are byte offsets into one arena.
constexpr size_t direct_gu_bytes = rows*blocks*136;
constexpr size_t direct_down_bytes = width*(hidden/256)*144;
constexpr size_t full_bytes = direct_gu_bytes + direct_down_bytes;
struct DownResult {
    const Q8* quant = nullptr;
    const float* values = nullptr;
};

struct Device {
    virtual ~Device() = default;
    // Standalone parity executables use upload/evaluate. Production CUDA
    // instead registers nodes in the verifier's graph. In that case publish
    // only takes ownership of a host buffer and lookup only reads host data.
    virtual void enable_full() { throw std::logic_error("full panels require the CUDA graph"); }
    virtual DownResult lookup_down(int, size_t, const float*) const { return {}; }
    virtual bool attach() { return false; }
    virtual void publish(int, int, size_t offset, std::vector<Byte>&& bytes, bool) {
        upload(offset, bytes.data(), bytes.size());
    }
    virtual const float* lookup(int, int, size_t, const void*) const { return nullptr; }
    virtual size_t capacity() const = 0;
    virtual void upload(size_t offset, const Byte* data, size_t length) = 0;
    virtual const float* evaluate(int type, const size_t* offsets, int count, const void* x) = 0;
};
std::unique_ptr<Device> make_device(size_t bytes, bool share = false);
} // namespace vramlift::q4
