// SPDX-License-Identifier: MIT
// Exercises the actual patched Strata ExpertPool with a CPU implementation of the
// device interface. This executable cannot report CUDA throughput.
#include "cache.hpp"
#include "device.hpp"
#include "pack.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>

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
    bool in_callback = false;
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
std::unique_ptr<Device> make_device(size_t bytes) { return std::make_unique<Host>(bytes); }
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
enum class Probe { Normal, Fault, Dense, Zero };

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
} // namespace

int main(int argc, char** argv) try {
    using namespace vramlift::q4;
    const bool iq4 = argc == 3 && std::string(argv[2]) == "--iq4-xs";
    expect(argc == 2 || iq4, "expected sample directory [--iq4-xs]");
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
