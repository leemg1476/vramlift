// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"
#include <cstddef>
#include <memory>
#include <vector>

namespace vramlift::q4 {
// The host simulator for tests implements this same interface. Only the CUDA
// implementation is linked into Strata. Offsets are byte offsets into one arena.
struct Device {
    virtual ~Device() = default;
    // Standalone parity executables use upload/evaluate. Production CUDA
    // instead registers nodes in the verifier's graph. In that case publish
    // only takes ownership of a host buffer and lookup only reads host data.
    virtual bool attach() { return false; }
    virtual void publish(int, int, size_t offset, std::vector<Byte>&& bytes, bool) {
        upload(offset, bytes.data(), bytes.size());
    }
    virtual const float* lookup(int, int, size_t, const void*) const { return nullptr; }
    virtual size_t capacity() const = 0;
    virtual void upload(size_t offset, const Byte* data, size_t length) = 0;
    virtual const float* evaluate(int type, const size_t* offsets, int count, const void* x) = 0;
};
std::unique_ptr<Device> make_device(size_t bytes);
} // namespace vramlift::q4
