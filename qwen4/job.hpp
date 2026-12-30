// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <cstdint>

namespace vramlift::q4 {
class Cache;
struct Down;
struct Q8;
struct Counters {
    std::atomic<uint64_t> gpu_down_fallback{0};
    std::atomic<bool> failed{false};
    std::atomic<int64_t> down_extra_bytes{0};
    std::atomic<uint64_t> down_rows{0}, down_skipped_columns{0}, down_checks{0};
};
struct Job {
    int id = -1;
    const float* ff = nullptr;
    const Q8* gpu_hidden = nullptr;
    const float* gpu_down = nullptr;
    const Down* down = nullptr;
    Counters* counters = nullptr;
    std::atomic<bool>* request_down = nullptr;
    std::atomic<bool>* down_checked = nullptr;
    int max_active = 0;
    bool check = false;
};
} // namespace vramlift::q4
