// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace vramlift::q4 {
// Graph capture runs on the verifier thread. Neither function is called by
// Strata's CPU expert callback. The context is private to one model thread.
void graph_layer(int layer, const float* x, const int32_t* ids, void* stream);
void graph_begin(int tokens);
} // namespace vramlift::q4
