// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"
#include <vector>

namespace vramlift::q4 {
// A cache entry owns its copy. No pointers into temporary Strata blob buffers.
struct Down {
    int type;
    std::vector<Byte> data;
    Down(int type, const Byte* src);
    void run(const Q8* x, float* out, int begin, int end) const;
    static int nonzero(const Q8* x);
    // Logical byte count for one full expert, with all metadata charged.
    size_t logical_bytes(int active) const;
};
} // namespace vramlift::q4
