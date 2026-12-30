// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vramlift::q4 {
constexpr int loan_keys = 40*256;

// 'slot' points into Strata's private device cache. 'alias' is the mapped,
// unmodified native expert in Strata's RAM arena. Never borrow a slot without
// that second copy. Profiles and device residency masks remain read-only.
struct LoanSlot {
    int key;
    unsigned char* slot;
    const unsigned char* alias;
};

class LoanPool {
    std::vector<LoanSlot> available;
    std::array<unsigned,loan_keys> uses{};
    std::array<bool,loan_keys> primary{}, lent{};
    // Break ties without draining one layer before the next.
    static unsigned rank(int key) { return unsigned(key)*2654435761u; }
public:
    uint64_t spills = 0, routes = 0, native = 0;
    size_t left() const { return available.size(); }
    void init(const std::vector<LoanSlot>& entries) {
        if (!available.empty()) throw std::logic_error("duplicate cache binding");
        for (auto p : entries) {
            if (p.key < 0 || p.key >= loan_keys || primary[p.key] || !p.slot)
                throw std::invalid_argument("invalid primary slot");
            primary[p.key] = true;
            if (p.alias) available.push_back(p);
        }
        if (available.empty()) throw std::runtime_error("no mapped primary experts");
    }
    void visit(int key) {
        if (key < 0 || key >= loan_keys) throw std::out_of_range("invalid routed expert");
        ++routes;
        if (primary[key]) {
            ++uses[key];
            ++native;
            spills += lent[key];
        }
    }
    LoanSlot take(int key) {
        if (key < 0 || key >= loan_keys || primary[key] || available.empty())
            throw std::logic_error("bad slot loan");
        size_t best = 0;
        for (size_t i = 1; i < available.size(); ++i) {
            const int a = available[i].key, b = available[best].key;
            if (uses[a] < uses[b] || (uses[a] == uses[b] && rank(a) < rank(b))) best = i;
        }
        const LoanSlot p = available[best];
        lent[p.key] = true;
        available[best] = available.back();
        available.pop_back();
        return p;
    }
};
} // namespace vramlift::q4
