// SPDX-License-Identifier: MIT
#pragma once
#include "strata/kernels/cpu/pool.hpp"
#include <memory>

namespace vramlift::q4 {
namespace cpu = strata::kernels::cpu;

struct Cache {
    virtual ~Cache() = default;
    virtual void prepare(int layer, const cpu::NativeFmt& format, cpu::ExpertJobMulti* jobs,
                         int count, cpu::NativeArithmetic arithmetic) noexcept = 0;
};
// One instance per model, created before Strata sizes --expert-cache auto.
std::unique_ptr<Cache> reserve();
} // namespace vramlift::q4
