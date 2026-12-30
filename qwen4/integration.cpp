// SPDX-License-Identifier: MIT
// Exercises the actual patched Strata ExpertPool with a CPU implementation of the
// device interface. This executable cannot report CUDA throughput.
#include "cache.hpp"
#include "device.hpp"
#include "loan.hpp"
#include "pack.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>

namespace strata::quant::avx2 {
void quantize_q8_K_avx2(const float* __restrict, void* __restrict, int64_t);
}

namespace vramlift::q4 {
namespace {
bool inject_error = false, simulate_graph = false;
struct Host;
Host* backend = nullptr;
struct Host final : Device {
    std::vector<Byte> storage;
    float out[8*rows]{};
    struct PanelRef {
        int key, type;
        size_t offset;
        bool direct;
        unsigned available;
    };
    std::vector<PanelRef> panels;
    unsigned window = 0;
    bool in_callback = false, full = false, bad_hidden = false, bad_output = false;
    mutable Q8 quant[8][hidden/256]{};
    mutable float down_values[8][width]{};
    void enable_full() override { full = true; }
    DownResult lookup_down(int key, size_t offset, const float* gu) const override {
        if (!full || gu != frame[key%8] || offset+full_bytes > capacity()) return {};
        float ff[hidden];
        for (int i = 0; i < hidden; ++i) ff[i] = (gu[i]/(1.f+std::exp(-gu[i]))) * gu[hidden+i];
        auto* h = quant[key%8];
        strata::quant::avx2::quantize_q8_K_avx2(ff,h,hidden);
        auto* dst = down_values[key%8];
        for (int r = 0; r < width; ++r) {
            float av[8]{}, bias[4]{};
            for (int b = 0; b < hidden/256; ++b) {
                const Byte* w = storage.data()+offset+direct_gu_bytes+(r*2+b)*144;
                for (int j = 0; j < 8; ++j) {
                    int dot = 0;
                    for (int g = 0; g < 8; ++g)
                        for (int k = 0; k < 4; ++k) {
                            int i = 32*g+4*j+k;
                            dot += code(w,Q4,i)*int(h[b].q[i])*scale(w,g);
                        }
                    av[j] = madd(half_value(w)*h[b].d, float(dot), av[j]);
                    if (j < 4) bias[j] = madd(half_value(w+2)*h[b].d, float(min_pair(w,h[b],j)), bias[j]);
                }
            }
            for (int d = 4; d; d /= 2) {
                for (int j = 0; j < d; ++j) {
                    av[j] += av[j+d];
                    if (d < 4) bias[j] += bias[j+d];
                }
            }
            dst[r] = av[0]-bias[0];
        }
        if (bad_hidden) h[1].q[19] ^= 1;
        if (bad_output || bad_hidden) dst[37] = 1000000.f;
        return {h,dst};
    }
    mutable float frame[8][rows]{};
    explicit Host(size_t bytes) : storage(bytes) { backend = this; }
    ~Host() override { if (backend == this) backend = nullptr; }
    bool attach() override { return simulate_graph; }
    void publish(int key, int type, size_t offset, std::vector<Byte>&& bytes, bool direct) override {
        if (!simulate_graph) return Device::publish(key,type,offset,std::move(bytes),direct);
        if (offset > capacity() || bytes.size() > capacity()-offset) throw std::out_of_range("publication");
        std::memcpy(storage.data()+offset,bytes.data(),bytes.size());
        panels.push_back({key,type,offset,direct,window+1});
    }
    const float* lookup(int key, int type, size_t offset, const void* a) const override {
        for (const auto& p : panels) {
            if (window < p.available || p.key != key || p.offset != offset || p.type != type) continue;
            Q8 x[blocks];
            std::memcpy(x,a,sizeof(x));
            const auto* data = storage.data()+offset;
            // Dummy graph inputs are restricted to two experts at each layer.
            float* result = frame[key%8];
            const auto model = Model(type);
            for (int row = 0; row < rows; ++row) {
                if (p.direct) {
                    if (type != IQ4) throw std::runtime_error("direct format");
                    const Byte* w = data+row*blocks*136;
                    Partial sum[8]{};
                    for (int b = 0; b < blocks; ++b, w += 136) {
                        for (int lane = 0; lane < 8; ++lane) {
                            int dot = 0;
                            for (int g = 0; g < 8; ++g)
                                for (int j = 0; j < 4; ++j) {
                                    int i = g*32+lane*4+j;
                                    int v = iq_value(code(w,type,i)), q8 = x[b].q[i];
                                    if (q8 == -128 && v < 0) v = -v;
                                    dot += v*q8*iq_scale(w,g);
                                }
                            sum[lane].sum = madd(half_value(w)*x[b].d,float(dot),sum[lane].sum);
                        }
                    }
                    for (int d = 4; d; d /= 2)
                        for (int i = 0; i < d; ++i) sum[i].sum += sum[i+d].sum;
                    result[row] = sum[0].sum;
                } else {
                    result[row] = type == IQ4 ? host_dot<IQ4>(data,row,x,model.decode)
                                : type == Q4 ? host_dot<Q4>(data,row,x,model.decode)
                                : host_dot<Q5>(data,row,x,model.decode);
                }
            }
            return result;
        }
        return nullptr;
    }
    size_t capacity() const override { return storage.size(); }
    void upload(size_t offset, const Byte* src, size_t n) override {
        if (simulate_graph && in_callback) throw std::runtime_error("upload during callback");
        if (offset+n > capacity()) throw std::out_of_range("device overflow");
        std::memcpy(storage.data()+offset, src, n);
    }
    const float* evaluate(int type, const size_t* offsets, int n, const void* src) override {
        if (simulate_graph && in_callback) throw std::runtime_error("evaluate during callback");
        const auto model = Model(type);
        Q8 x[blocks];
        std::memcpy(x, src, sizeof(x));
        for (int i = 0; i < n; ++i) {
            const Byte* panel = storage.data()+offsets[i];
            for (int r = 0; r < rows; ++r) {
                out[i*rows+r] = type == IQ4 ? host_dot<IQ4>(panel,r,x,model.decode)
                              : type == Q4 ? host_dot<Q4>(panel,r,x,model.decode)
                              : host_dot<Q5>(panel,r,x,model.decode);
            }
        }
        if (inject_error) out[0] = out[hidden] = 1e6f;
        return out;
    }
};
} // namespace
std::unique_ptr<Device> make_device(size_t bytes, bool share) {
    if (share) throw std::logic_error("slot loans require a real GPU");
    return std::make_unique<Host>(bytes);
}
} // namespace vramlift::q4

namespace {
using namespace vramlift::q4;
void expect(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
void set_option(const char* name, const char* value = nullptr) {
#ifdef _WIN32
    expect(::_putenv_s(name, value ? value : "") == 0, name);
#else
    expect((value ? ::setenv(name, value, 1) : ::unsetenv(name)) == 0, name);
#endif
}
void read_role(const std::string& dir, int layer, const char* role, Byte* p, size_t n) {
    char name[48];
    std::snprintf(name, sizeof(name), "/%02d_%s.bin", layer, role);
    std::ifstream f(dir+name, std::ios::binary);
    expect(bool(f.read(reinterpret_cast<char*>(p),n)), "read failed");
}
enum class Probe { Normal, Fault, Dense, Zero, Full, FullCheck, BadHidden, BadDown };

void check(const std::string& dir, int l, cpu::ExpertPool& pool, Cache& cache, Probe probe, bool iq4) {
    auto arithmetic = l == 19 ? cpu::NativeArithmetic::WindowInvariant : cpu::NativeArithmetic::Default;
    cpu::NativeFmt fmt{};
    std::string error;
    if (!cpu::native_fmt(iq4 || l < 8 ? IQ4 : l < 32 ? Q4 : Q5, iq4 ? Q4 : l < 32 ? Q5 : Q6,
                         width, hidden, fmt, error))
        throw std::runtime_error(error);
    const size_t n = fmt.up_off, d = fmt.bytes - fmt.down_off;
    constexpr int count = 2;
    std::vector<Byte> g(count*n), u(count*n), down(count*d);
    read_role(dir,l,"gate",g.data(),g.size());
    read_role(dir,l,"up",u.data(),u.size());
    read_role(dir,l,"down",down.data(),down.size());
    float a[width], expected[count][width], actual[count][width];
    for (int i = 0; i < width; ++i) a[i] = float((i*7919)%8191-4095)/1024.f;
    if (probe == Probe::Zero) std::fill_n(a, width, 0.f);
    alignas(64) Byte act[cpu::kNativeActBytes]{};
    cpu::native_quant_act(fmt,a,act);
    cpu::ExpertJobMulti jobs[count]{};
    cpu::NativeFmt mapped[count];
    std::vector<Byte> blobs(count*fmt.bytes);
    for (int e = 0; e < count; ++e) {
        Byte* b = blobs.data()+e*fmt.bytes;
        std::memcpy(b,g.data()+e*n,n);
        std::memcpy(b+n,u.data()+e*n,n);
        std::memcpy(b+2*n,down.data()+e*d,d);
        auto& j = jobs[e];
        j.nt = 1;
        j.blob = b;
        j.nact[0] = act;
        j.out[0] = expected[e];
        if (e) {
            // Same expert addressed via three independent GGUF mappings.
            j.blob = g.data()+e*n;
            mapped[e] = fmt;
            mapped[e].up_off = uintptr_t(u.data()+e*n) - uintptr_t(j.blob);
            mapped[e].down_off = uintptr_t(down.data()+e*d) - uintptr_t(j.blob);
            j.fmt = &mapped[e];
        }
    }
    pool.run_split_multi_native(fmt,jobs,count,arithmetic);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    int passes = 0, visits = 0;
    for (;;) {
        for (int e = 0; e < count; ++e) {
            jobs[e].vl = {};
            jobs[e].vl.id = e;
            jobs[e].out[0] = actual[e];
        }
        expect(backend != nullptr,"mock backend missing");
        ++backend->window;
        backend->in_callback = true;
        cache.prepare(l,fmt,jobs,count,arithmetic);
        backend->in_callback = false;
        pool.run_split_multi_native(fmt,jobs,count,arithmetic);
        expect(!std::memcmp(expected, actual, sizeof(actual)), "ExpertPool mismatch");
        ++visits;
        if (backend->full) {
            if (visits < 4) {
                expect(!jobs[0].vl.ff && !jobs[1].vl.ff, "premature full panel use");
                continue;
            }
            const auto& v = jobs[0].vl;
            auto c = v.counters;
            expect(c && v.gpu_down && jobs[1].vl.gpu_down, "missing down output");
            if (probe == Probe::BadDown) {
                expect(c->failed, "failed to reject incorrect down output");
                return;
            }
            expect(!c->failed, "full panel failed");
            if (probe == Probe::BadHidden) {
                expect(c->gpu_down_fallback == count && c->down_extra_bytes == 0 && c->down_rows == 0,
                       "incorrect hidden fallback accounting");
                return;
            }
            const uint64_t passes = uint64_t(visits-3);
            const uint64_t verified = probe == Probe::FullCheck ? passes : 1;
            expect(c->gpu_down_fallback == 0 && c->down_rows == passes*width*count &&
                   c->down_checks == verified*width*count, "full projection checks");
            expect(c->down_extra_bytes == -int64_t((passes-verified)*count*direct_down_bytes),
                   "full byte credit");
            if (passes == 3) return;
            continue;
        }
        if (probe == Probe::Dense || probe == Probe::Zero) {
            // Two MiB fits the first peer but cannot fit both. At the default
            // admission threshold the first two visits must stay native.
            const auto& hot = jobs[0].vl;
            const int first = simulate_graph ? 4 : 3;
            expect(bool(hot.ff) == (visits >= first), "incorrect admission threshold");
            expect(!jobs[1].vl.ff && !jobs[1].vl.down, "arena budget exceeded");
            expect(bool(hot.down) == (probe == Probe::Zero && visits >= first+1),
                   "incorrect lazy down admission");
            if (visits == first+2) {
                expect(hot.counters && !hot.counters->failed.load(), "tier disabled");
                if (probe == Probe::Zero)
                    expect(hot.counters->down_rows == 2*width, "sparse down not used");
                else
                    expect(hot.counters->down_rows == 0, "dense input took sparse kernel");
                return;
            }
            continue;
        }
        if (probe == Probe::Fault) {
            expect(!jobs[0].vl.ff && !jobs[1].vl.ff, "fault failed to restore native jobs");
            return;
        }
        if (jobs[0].vl.down && jobs[1].vl.down) {
            const auto& first = jobs[0].vl;
            expect(first.ff && !first.counters->failed.load(), "down hook failed");
            expect(first.counters->down_rows.load() >= width*count, "down path not run");
            if (++passes == 2) break;
        }
        expect(std::chrono::steady_clock::now() < deadline, "no cache hits");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    for (auto& j : jobs) {
        j.vl = {};
        j.vl.id = 0;
        j.nt = 2;
    }
    cache.prepare(l,fmt,jobs,count,arithmetic);
    expect(!jobs[0].vl.ff && !jobs[1].vl.ff, "multi-token job was modified");
    jobs[0].nt = 1;
    auto unsupported = fmt;
    unsupported.had_block = 128;
    cache.prepare(l,unsupported,jobs,1,arithmetic);
    expect(!jobs[0].vl.ff, "unsupported format was modified");
}

void loan_test() {
    LoanPool p;
    Byte a[6]{};
    p.init({{5,a,a+1},{7,a+2,a+3},{19,a+4,nullptr}});
    p.visit(7);
    auto first = p.take(457);
    expect(first.key == 5 && first.slot == a && first.alias == a+1,"borrowed a hot or unmapped slot");
    p.visit(5); p.visit(19); p.visit(453); p.visit(5);
    auto last = p.take(452);
    expect(last.key == 7 && p.left() == 0 && p.routes == 5 && p.native == 4 && p.spills == 2,
           "loan accounting");
    bool refused = false;
    try { p.take(8); } catch (const std::logic_error&) { refused = true; }
    expect(refused,"accepted an exhausted native cache");
    std::cout << "PASS: loan eligibility, priority, transfer counts and exhaustion\n";
}
} // namespace

int main(int argc, char** argv) try {
    using namespace vramlift::q4;
    const bool iq4 = argc == 3 && std::string(argv[2]) == "--iq4-xs";
    expect(argc == 2 || iq4, "expected sample directory [--iq4-xs]");
    set_option("VRAMLIFT_QWEN4_GPU_DOWN","0");
    set_option("VRAMLIFT_QWEN4_SHARE","0");
    loan_test();
    set_option("VRAMLIFT_QWEN4_ACCOUNT", "0");
    set_option("VRAMLIFT_QWEN4_MIB", "0");
    expect(!reserve(), "extension is not opt-in");
    set_option("VRAMLIFT_QWEN4_ACCOUNT", "1");
    expect(bool(reserve()), "cannot enable baseline counters");
    set_option("VRAMLIFT_QWEN4_MIB", "12");
    set_option("VRAMLIFT_QWEN4_DOWN_MIB", "8");
    set_option("VRAMLIFT_QWEN4_AFTER", "1");
    set_option("VRAMLIFT_QWEN4_MAX_ACTIVE", "512");
    cpu::ExpertPool pool(2,false,true);
    for (const char* mode : {"0","1"}) {
        set_option("VRAMLIFT_QWEN4_SYNC", mode);
        set_option("VRAMLIFT_QWEN4_CHECK", mode);
        auto cache = reserve();
        expect(bool(cache), "cannot initialize test tier");
        for (int l : {0,19,39}) check(argv[1], l, pool, *cache, Probe::Normal, iq4);
    }
    set_option("VRAMLIFT_QWEN4_MIB", "2");
    set_option("VRAMLIFT_QWEN4_MAX_ACTIVE");
    set_option("VRAMLIFT_QWEN4_AFTER");
    set_option("VRAMLIFT_QWEN4_CHECK");
    for (auto probe : {Probe::Dense, Probe::Zero}) {
        auto cache = reserve();
        expect(bool(cache), "cannot initialize small tier");
        check(argv[1],19,pool,*cache,probe,iq4);
    }
    simulate_graph = true;
    for (const char* direct : {"0","1"}) {
        if (!iq4 && direct[0] == '1') continue;
        set_option("VRAMLIFT_QWEN4_DIRECT",direct);
        for (Probe probe : {Probe::Dense, Probe::Zero}) {
            auto cache = reserve();
            expect(bool(cache),"cannot initialize graph simulator");
            check(argv[1],19,pool,*cache,probe,iq4);
        }
    }
    if (iq4) {
        set_option("VRAMLIFT_QWEN4_MIB","4");
        set_option("VRAMLIFT_QWEN4_GPU_DOWN","1");
        for (auto probe : {Probe::Full,Probe::FullCheck,Probe::BadHidden,Probe::BadDown}) {
            set_option("VRAMLIFT_QWEN4_CHECK",probe == Probe::FullCheck ? "1" : "0");
            auto cache = reserve();
            expect(bool(cache),"cannot initialize full graph simulator");
            backend->bad_hidden = probe == Probe::BadHidden;
            backend->bad_output = probe == Probe::BadDown;
            check(argv[1],19,pool,*cache,probe,true);
        }
        set_option("VRAMLIFT_QWEN4_GPU_DOWN","0");
        std::cout << "PASS: full IQ4_XS/Q4_K cache, hidden mismatch fallback, bad down rejection\n";
    }
    simulate_graph = false;
    set_option("VRAMLIFT_QWEN4_DIRECT", "0");
    set_option("VRAMLIFT_QWEN4_AFTER", "1");
    auto broken = reserve();
    expect(bool(broken), "cannot initialize test tier");
    inject_error = true;
    check(argv[1],0,pool,*broken,Probe::Fault,iq4);
    std::cout << "PASS: ExpertPool, synchronous and asynchronous admission, "
                 "mapped roles, delayed graph publication, budget, dense/sparse fallback, injected error\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
