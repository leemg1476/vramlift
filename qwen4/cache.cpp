// SPDX-License-Identifier: MIT
#include "cache.hpp"
#include "device.hpp"
#include "down.hpp"
#include "pack.hpp"
#include "strata/quant/isa.hpp"
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>

namespace vramlift::q4 {
namespace {
using cpu::ExpertJobMulti;
using cpu::NativeFmt;
using cpu::NativeArithmetic;
constexpr size_t mib = 1u << 20;
constexpr int layers = 40, experts = 256, limit = 8;
constexpr size_t max_pending = 4;

int setting(const char* key, int fallback, int low, int high) {
    const char* s = std::getenv(key);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    long n = std::strtol(s, &end, 10);
    if (*end || n < low || n > high) throw std::invalid_argument(key);
    return int(n);
}

bool supported(int l, const NativeFmt& f) {
    if (l < 0 || l >= layers || f.n_embd != width || f.n_ff != hidden ||
        f.gu_act != 15 || f.d_act != 15 || f.had_block || f.had_gu || f.had_d || f.tail_off)
        return false;
    // Select by the actual GGUF descriptors. UD-IQ4_XS uses IQ4_XS/Q4_K
    // throughout. UD-Q4_K_M changes formats twice in its 40 layers.
    const int gu = f.gu_type, down = f.d_type;
    const bool known = (gu == IQ4 && (down == Q4 || down == Q5)) ||
                       (gu == Q4 && down == Q5) || (gu == Q5 && down == Q6);
    return known &&
           f.gu_row == size_t(stride(gu)*blocks) && f.d_row == size_t(stride(down)*2) &&
           f.act_bytes == blocks*sizeof(Q8) && f.h_bytes == 2*sizeof(Q8);
}

// Offsets may wrap in Strata's zero-copy GGUF path when up precedes gate.
const Byte* role(const Byte* blob, size_t offset) {
    return reinterpret_cast<const Byte*>(reinterpret_cast<uintptr_t>(blob) + offset);
}

struct Entry {
    int gu_type = -1, down_type = -1;
    unsigned visits = 0;
    bool pending = false, ready = false, verified = false, down_pending = false;
    std::atomic<bool> needs_down{false}, down_checked{false};
    size_t offset = 0;
    std::unique_ptr<Down> down;
};

struct Pending {
    int id, type, down_type;
    bool direct = false;
    std::vector<Byte> source;
    Panel panel;
    std::unique_ptr<Down> down;
};

template<int Type>
void encode(Pending& p) {
    const Model model(Type);
    const Byte* g = p.source.data();
    const Byte* u = g + hidden*blocks*stride(Type);
    p.panel = pack<Type>(g, u, model);
    if (!identical<Type>(p.panel, g, u, model))
        throw std::runtime_error("panel round trip failed");
    std::vector<Byte>().swap(p.source);
}

void build(Pending& p) {
    if (p.down_type) {
        p.down = std::make_unique<Down>(p.down_type, p.source.data());
        std::vector<Byte>().swap(p.source);
    } else if (p.direct) p.panel.bytes = std::move(p.source);
    else if (p.type == IQ4) encode<IQ4>(p);
    else if (p.type == Q4) encode<Q4>(p);
    else encode<Q5>(p);
}

// Optional counter for both arms. Charge every native CPU miss at its actual
// format size before applying any savings. Strata GPU hits and transfer traffic
// from the primary cache are outside this counter.
class Account final : public Cache {
    std::unique_ptr<Cache> tier;
    uint64_t gu = 0, down = 0, jobs_seen = 0;
public:
    explicit Account(std::unique_ptr<Cache> t) : tier(std::move(t)) {}
    void prepare(int layer, const NativeFmt& fmt, ExpertJobMulti* jobs, int n,
                 NativeArithmetic arithmetic) noexcept override {
        for (int i = 0; i < n; ++i) {
            const auto& f = jobs[i].fmt ? *jobs[i].fmt : fmt;
            if (jobs[i].nt != 1 || !supported(layer,f)) continue;
            gu += 2*f.gu_row*hidden;
            down += f.d_row*width;
            ++jobs_seen;
        }
        if (tier) tier->prepare(layer,fmt,jobs,n,arithmetic);
    }
    ~Account() override {
        std::fprintf(stderr, "vramlift-account: jobs=%llu gu=%llu down=%llu\n",
                     (unsigned long long)jobs_seen, (unsigned long long)gu, (unsigned long long)down);
    }
};

class Tier final : public Cache {
    std::unique_ptr<Device> gpu;
    size_t used = 0, host_used = 0, host_budget;
    uint64_t admitted = 0, raw = 0, payload = 0, hits = 0, checks = 0, avoided = 0, copied = 0;
    uint64_t candidates = 0;
    int threshold, max_active;
    bool verify, synchronous, graph = false, direct = false, full = false;
    bool gpu_down = false;
    Counters counters;
    std::array<Entry, layers*experts> entries{};
    float ff[limit][hidden]{};

    // Only the dispatch thread touches Strata, CUDA and the directory. The
    // worker consumes owned copies. Bound both queued and completed panels.
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::deque<Pending> queue, finished;
    size_t pending = 0;
    std::thread worker;

    void fail(const char* message) noexcept {
        if (!counters.failed.exchange(true))
            std::fprintf(stderr, "vramlift: %s, reverting to Strata\n", message);
    }

    void loop() noexcept {
        try {
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&]{ return stopping || !queue.empty(); });
                if (stopping) return;
                Pending p = std::move(queue.front());
                queue.pop_front();
                lock.unlock();
                build(p);
                lock.lock();
                finished.push_back(std::move(p));
            }
        } catch (const std::exception& ex) { fail(ex.what()); }
    }

    void install(Pending& p) {
        auto& entry = entries[p.id];
        if (p.down) {
            if (p.down->data.size() <= host_budget-host_used) {
                host_used += p.down->data.size();
                entry.down = std::move(p.down);
            }
            entry.down_pending = false;
            return;
        }
        const size_t n = p.panel.bytes.size();
        const size_t alloc = (n + 15) & ~size_t(15);
        if (alloc > gpu->capacity() - used) {
            // A smaller type may still fit. Do not retry this particular panel.
            full = gpu->capacity() - used < 1100*1000;
            return;
        }
        gpu->publish(p.id,p.type,used,std::move(p.panel.bytes),p.direct);
        entry.offset = used;
        entry.ready = true;
        entry.pending = false;
        used += alloc;
        raw += rows*blocks*stride(p.type);
        payload += gpu_down ? n - direct_down_bytes : n;
        ++admitted;
    }

    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        if (finished.empty()) return;
        Pending p = std::move(finished.front());
        finished.pop_front();
        lock.unlock();
        --pending;
        install(p);
    }

    void admit(int key, const NativeFmt& f, const Byte* blob) {
        auto& entry = entries[key];
        if (full || entry.pending || ++entry.visits < unsigned(threshold) || pending >= max_pending)
            return;
        // Stop accepting entries once even a short IQ4_XS panel is unlikely
        // to fit. Leave a small tail unused instead of packing every cold miss.
        if (gpu_down && (f.gu_type != IQ4 || f.d_type != Q4))
            throw std::invalid_argument("GPU down requires IQ4_XS/Q4_K");
        if (gpu->capacity()-used < (gpu_down ? full_bytes : 1100*1000)) {
            full = true;
            return;
        }
        const size_t gu = f.gu_row*hidden;
        Pending p{};
        p.id = key;
        p.type = f.gu_type;
        p.direct = direct && f.gu_type == IQ4;
        p.source.resize(gu*2 + (gpu_down ? direct_down_bytes : 0));
        std::memcpy(p.source.data(), blob, gu);
        std::memcpy(p.source.data()+gu, role(blob, f.up_off), gu);
        if (gpu_down)
            std::memcpy(p.source.data()+2*gu, role(blob,f.down_off), direct_down_bytes);
        entry.pending = true;
        submit(std::move(p));
    }

    bool room_for_down(const NativeFmt& f) const {
        const size_t expanded_headers = f.d_type == Q6 ? 0 : 4*4096;
        return host_budget-host_used >= width*f.d_row + expanded_headers;
    }

    void admit_down(int key, const NativeFmt& f, const Byte* blob) {
        auto& entry = entries[key];
        if (entry.down || entry.down_pending || !entry.needs_down.load() ||
            pending >= max_pending || !room_for_down(f)) return;
        Pending p{};
        p.id = key;
        p.down_type = f.d_type;
        p.source.resize(width*f.d_row);
        std::memcpy(p.source.data(), role(blob,f.down_off), p.source.size());
        entry.down_pending = true;
        submit(std::move(p));
    }

    void submit(Pending p) {
        copied += p.source.size();
        if (synchronous || p.direct) {
            build(p);
            install(p);
        } else {
            std::lock_guard<std::mutex> lock(mutex);
            queue.push_back(std::move(p));
            ++pending;
            wake.notify_one();
        }
    }

    void run(int l, const NativeFmt& base, ExpertJobMulti* jobs, int count,
             NativeArithmetic arithmetic) {
        if (!synchronous && pending) drain();
        int map[limit], n = 0;
        size_t offsets[limit];
        const float* published[limit]{};
        const void* activation = nullptr;
        for (int j = 0; j < count; ++j) {
            const auto& job = jobs[j];
            const auto& f = job.fmt ? *job.fmt : base;
            if (!job.blob || job.nt != 1 || !job.nact[0] || job.vl.id < 0 ||
                job.vl.id >= experts || !supported(l,f) ||
                f.gu_type != base.gu_type || f.d_type != base.d_type) continue;
            if (!activation) activation = job.nact[0];
            if (activation != job.nact[0]) continue;
            ++candidates;
            const int key = l*experts + job.vl.id;
            auto& entry = entries[key];
            // The directory is keyed by layer and expert. A caller changing
            // the quantization for that key must not decode a stale panel.
            if (entry.gu_type < 0) {
                entry.gu_type = f.gu_type;
                entry.down_type = f.d_type;
            }
            if (entry.gu_type != f.gu_type || entry.down_type != f.d_type) continue;
            if (!entry.ready) admit(key, f, job.blob);
            if (!entry.ready) continue;
            if (graph) {
                published[n] = gpu->lookup(key,f.gu_type,entry.offset,activation);
                if (!published[n]) continue; // publication takes effect next token
            }
            map[n] = j;
            offsets[n++] = entry.offset;
        }
        if (!n) return;
        const float* data = graph ? nullptr : gpu->evaluate(base.gu_type, offsets, n, activation);
        for (int i = 0; i < n; ++i) {
            auto& job = jobs[map[i]];
            const auto& f = job.fmt ? *job.fmt : base;
            auto& entry = entries[l*experts + job.vl.id];
            const float* g = graph ? published[i] : data + i*rows;
            const float* u = g + hidden;
            for (int r = 0; r < hidden; ++r)
                ff[i][r] = (g[r]/(1.f + std::exp(-g[r]))) * u[r];
            const bool check = verify || !entry.verified;
            if (check) {
                float expected[hidden];
                float* dst[] = {expected};
                if (arithmetic == NativeArithmetic::WindowInvariant)
                    cpu::native_gu_rows_invariant(f, job.blob, job.nact, 1, dst, 0, hidden);
                else
                    cpu::native_gu_rows(f, job.blob, job.nact, 1, dst, 0, hidden);
                if (std::memcmp(ff[i], expected, sizeof(expected))) {
                    int first = 0;
                    while (first < hidden && !std::memcmp(ff[i]+first, expected+first, sizeof(float))) ++first;
                    std::fprintf(stderr, "vramlift: gate/up mismatch at layer %d expert %d row %d\n",
                                 l, job.vl.id, first);
                    throw std::runtime_error("gate/up mismatch");
                }
                entry.verified = true;
                ++checks;
            } else {
                avoided += 2*hidden*f.gu_row;
            }
            if (gpu_down) {
                const auto down = gpu->lookup_down(l*experts+job.vl.id,entry.offset,g);
                if (!down.quant || !down.values) throw std::runtime_error("missing down result");
                job.vl.gpu_hidden = down.quant;
                job.vl.gpu_down = down.values;
            } else admit_down(l*experts + job.vl.id, f, job.blob);
            job.vl.ff = ff[i];
            job.vl.down = entry.down.get();
            job.vl.max_active = max_active;
            job.vl.counters = &counters;
            if (!gpu_down && !entry.down && !entry.down_pending && room_for_down(f))
                job.vl.request_down = &entry.needs_down;
            job.vl.down_checked = &entry.down_checked;
            job.vl.check = verify || !entry.down_checked.load();
            ++hits;
        }
    }

public:
    explicit Tier(int budget)
        : gpu(make_device(size_t(budget)*mib, setting("VRAMLIFT_QWEN4_SHARE",0,0,1) != 0)),
          host_budget(size_t(setting("VRAMLIFT_QWEN4_DOWN_MIB", budget/2, 0, 16384))*mib),
          threshold(setting("VRAMLIFT_QWEN4_AFTER", 3, 1, 1000000)),
          max_active(setting("VRAMLIFT_QWEN4_MAX_ACTIVE", 64, 0, hidden)),
          verify(setting("VRAMLIFT_QWEN4_CHECK", 0, 0, 1)),
          synchronous(setting("VRAMLIFT_QWEN4_SYNC", 0, 0, 1)) {
        gpu_down = setting("VRAMLIFT_QWEN4_GPU_DOWN",0,0,1);
        if (!gpu_down && setting("VRAMLIFT_QWEN4_SHARE",0,0,1))
            throw std::invalid_argument("slot sharing requires GPU down");
        if (gpu_down) {
            if (!setting("VRAMLIFT_QWEN4_DIRECT",0,0,1))
                throw std::invalid_argument("GPU down requires direct IQ4_XS panels");
            gpu->enable_full();
        }
        graph = gpu->attach();
        if (gpu_down && !graph) throw std::runtime_error("GPU down requires a captured graph");
        direct = graph && setting("VRAMLIFT_QWEN4_DIRECT",0,0,1);
        if (!synchronous) worker = std::thread(&Tier::loop, this);
        std::fprintf(stderr, "vramlift: q4_lite gpu_mib=%d down_mib=%zu after=%d check=%d sync=%d graph=%d direct=%d\n",
                     budget, host_budget/mib, threshold, int(verify), int(synchronous), int(graph), int(direct));
    }

    void prepare(int layer, const NativeFmt& f, ExpertJobMulti* jobs, int count,
                 NativeArithmetic arithmetic) noexcept override {
        if (count < 1 || count > limit || !supported(layer, f) || counters.failed.load()) return;
        try {
            run(layer, f, jobs, count, arithmetic);
        } catch (const std::exception& ex) {
            fail(ex.what());
        }
        if (counters.failed.load())
            for (int i = 0; i < count; ++i) jobs[i].vl = {};
    }

    ~Tier() override {
        if (worker.joinable()) {
            { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
            wake.notify_one();
            worker.join();
        }
        if (gpu_down) std::fprintf(stderr,
            "vramlift-full: admitted=%llu down_bytes=%llu fallback=%llu\n",
            (unsigned long long)admitted, (unsigned long long)(admitted*direct_down_bytes),
            (unsigned long long)counters.gpu_down_fallback.load());
        std::fprintf(stderr,
            "vramlift: candidates=%llu admitted=%llu gu_raw=%llu gu_payload=%llu arena_used=%zu "
            "down_alloc=%zu admission_reads=%llu gu_hits=%llu gu_checks=%llu gu_avoided=%llu "
            "down_rows=%llu down_zero_products=%llu down_checked_rows=%llu down_extra=%lld failed=%d\n",
            (unsigned long long)candidates, (unsigned long long)admitted,
            (unsigned long long)raw, (unsigned long long)payload, used, host_used,
            (unsigned long long)copied, (unsigned long long)hits, (unsigned long long)checks,
            (unsigned long long)avoided, (unsigned long long)counters.down_rows.load(),
            (unsigned long long)counters.down_skipped_columns.load(),
            (unsigned long long)counters.down_checks.load(), (long long)counters.down_extra_bytes.load(),
            int(counters.failed.load()));
    }
};
} // namespace

std::unique_ptr<Cache> reserve() {
    try {
        int budget = setting("VRAMLIFT_QWEN4_MIB", 0, 0, 16384);
        const bool account = setting("VRAMLIFT_QWEN4_ACCOUNT", 0, 0, 1);
        if (!budget) {
            if (account) return std::make_unique<Account>(nullptr);
            return {};
        }
        if (budget < 2) throw std::invalid_argument("VRAMLIFT_QWEN4_MIB must be at least 2");
        if (strata::quant::default_arith() != strata::quant::Arith::Avx2)
            throw std::runtime_error("AVX2 arithmetic required");
        auto cache = std::make_unique<Tier>(budget);
        if (account) return std::make_unique<Account>(std::move(cache));
        return cache;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "vramlift: %s, disabled\n", ex.what());
        return {};
    }
}
} // namespace vramlift::q4
