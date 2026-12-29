// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"
#include <cstddef>
#include <memory>

namespace vramlift::q4 {
// The host simulator for tests implements this same interface. Only the CUDA
// implementation is linked into Strata. Offsets are byte offsets into one arena.
struct Device {
    virtual ~Device() = default;
    virtual size_t capacity() const = 0;
    virtual void upload(size_t offset, const Byte* data, size_t length) = 0;
    virtual const float* evaluate(int type, const size_t* offsets, int count, const void* x) = 0;
};
std::unique_ptr<Device> make_device(size_t bytes);
} // namespace vramlift::q4
