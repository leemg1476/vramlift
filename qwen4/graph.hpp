// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include "loan.hpp"

namespace vramlift::q4 {
// Graph capture runs on the verifier thread. Neither function is called by
// Strata's CPU expert callback. The context is private to one model thread.
void graph_layer(int layer, const float* x, const int32_t* ids, void* stream);
void graph_begin(int tokens);
void check_spill();
bool graph_sharing();
void graph_bind(const std::vector<LoanSlot>& slots);
void graph_spill(int layer, const int32_t* ids, const int32_t* counts,
                 const int32_t* start, const int32_t* dst, const unsigned long long* ptr,
                 uint8_t* stage, int nslots, void* stream);
} // namespace vramlift::q4
