// SPDX-License-Identifier: MIT
// Exercise slot selection and accounting on synthetic inputs without a GPU.
#include "../qwen4/loan.hpp"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>

using namespace vramlift::q4;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("slot selection or accounting disagreement");
}

int main() {
    std::mt19937 rng(351235);
    unsigned long long restored = 0, requests = 0, admitted = 0;
    for (int trial = 0; trial < 12; ++trial) {
        LoanPool pool;
        std::vector<LoanSlot> slots;
        std::array<unsigned char, loan_keys> targets{}, aliases{};
        std::vector<int> keys(loan_keys), freq(loan_keys, 0);
        std::iota(keys.begin(), keys.end(), 0);
        std::shuffle(keys.begin(), keys.end(), rng);
        std::set<int> primary, lent, eligible;
        for (int j = 0; j < 4352; ++j) {
            int i = keys[j];
            primary.insert(i);
            bool pin = rng()%5 != 0;
            slots.push_back({i, targets.data()+i, pin ? aliases.data()+i : nullptr});
            if (pin) eligible.insert(i);
        }
        pool.init(slots);
        unsigned long long native = 0, spills = 0;
        for (int token = 0; token < 512; ++token) {
            for (int layer = 0; layer < 40; ++layer) {
                std::set<int> group;
                while (group.size() < 8) {
                    int e = int(rng()%256);
                    if (rng()%10 < 8) e %= 26;
                    group.insert(layer*256+e);
                }
                for (int i : group) {
                    pool.visit(i);
                    ++requests;
                    if (primary.count(i)) {
                        ++native;
                        ++freq[i];
                        spills += lent.count(i);
                    }
                }
            }
            for (int c = 0; c < 8 && lent.size() < 1792; ++c) {
                const int promoted = keys[4352+lent.size()];
                const auto from = pool.take(promoted);
                check(eligible.count(from.key));
                check(from.alias == aliases.data()+from.key);
                check(from.slot == targets.data()+from.key);
                check(lent.insert(from.key).second);
                for (int e : eligible) check(freq[from.key] <= freq[e]);
                eligible.erase(from.key);
                ++admitted;
            }
            check(pool.left() == eligible.size());
            check(pool.native == native && pool.spills == spills && pool.routes == 320ull*(token+1));
        }
        restored += spills;
    }
    std::printf("PASS synthetic routes=%llu restored=%llu loans=%llu\n", requests, restored, admitted);
}
