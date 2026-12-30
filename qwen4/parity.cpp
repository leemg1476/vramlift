// SPDX-License-Identifier: MIT
// Compare with unmodified Strata AVX2 translation units from the pinned checkout.
#include "down.hpp"
#include "pack.hpp"
#include "device.hpp"
#ifdef VL_TEST_CUDA
#include "graph_check.hpp"
#endif
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

// MSVC includes __restrict in the decorated names of the upstream AVX2 functions.
namespace strata::quant::avx2 {
void quantize_q8_K_avx2(const float* __restrict, void* __restrict, int64_t);
void dot_iq4_xs_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void dot_q4_K_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void dot_q5_K_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
void dot_q6_K_q8_K_opt(int, float* __restrict, const void* __restrict, const void* __restrict);
} // namespace strata::quant::avx2

namespace {
using namespace vramlift::q4;
using namespace strata::quant::avx2;
constexpr int trials = 4;
struct Metrics {
    uint64_t raw = 0, packed = 0, literal = 0, small_headers = 0;
    uint64_t gu = 0, down = 0, zeros = 0, down_bytes = 0, down_logical = 0;
};

std::vector<Byte> read_panel(const std::string& dir, int l, const char* name, size_t n) {
    char file[40];
    std::snprintf(file, sizeof(file), "/%02d_%s.bin", l, name);
    std::ifstream f(dir + file, std::ios::binary);
    std::vector<Byte> data(n);
    if (!f.read(reinterpret_cast<char*>(data.data()), n) || f.peek() != EOF)
        throw std::runtime_error("missing or incorrect length " + dir + file);
    return data;
}

UInt random32(UInt& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void activation(int trial, int layer, Q8* x) {
    UInt state = 0x986137acu + layer*trials + trial;
    float values[width]{};
    for (int i = 0; i < width; ++i) {
        int v = int(random32(state) % 65535) - 32767;
        if (trial == 0) values[i] = v / 8192.f;
        if (trial == 1 && i%11 == 0) values[i] = v / 2048.f;
        if (trial == 2) values[i] = i%2 ? -1.f : 1.f;
        // Trial 3 is all zeros. Zero-initialize the Q8_K block sums too.
    }
    quantize_q8_K_avx2(values, x, width);
}

void equal(float expected, float actual, int layer, int expert, int trial, int row, const char* kind) {
    if (std::memcmp(&expected, &actual, 4) || !std::isfinite(actual)) {
        std::fprintf(stderr, "%s layer=%d expert=%d trial=%d row=%d expected=%.9g actual=%.9g\n",
                     kind, layer, expert, trial, row, expected, actual);
        throw std::runtime_error("non-finite value or bit mismatch");
    }
}

// Independent inverse for the GGUF byte layout. Reassemble the source row
// instead of using the forward code extractor as the only round-trip oracle.
template<int Type>
void round_trip(const Panel& panel, const Byte* g, const Byte* u, const Model& model) {
    const size_t n = blocks*stride(Type);
    std::vector<Byte> row(n);
    for (int r = 0; r < rows; ++r) {
        const Byte* original = (r < hidden ? g : u) + (r%hidden)*n;
        const UInt index = u32(panel.bytes.data() + 4*r);
        const Byte* packed = panel.bytes.data() + (index & position);
        if (index & plain) {
            std::memcpy(row.data(), packed, n);
        } else {
            std::memset(row.data(), 0, n);
            Stream lanes[8];
            for (int i = 0; i < 8; ++i) lanes[i] = open_stream<Type>(packed,i,index);
            for (int b = 0; b < blocks; ++b) {
                auto h = header<Type>(packed,b,index);
                Byte* dest = row.data()+b*stride(Type);
                dest[0] = Byte(h.d);
                dest[1] = Byte(h.d >> 8);
                if (Type == IQ4) std::memcpy(dest+2,h.w+2,6);
                else {
                    dest[2] = Byte(h.dm);
                    dest[3] = Byte(h.dm >> 8);
                    std::memcpy(dest+4,h.w+4,12);
                }
                for (int group = 0; group < 8; ++group) {
                    auto ctx = context<Type>(h.w,half_bits(h.d),half_bits(h.dm),group);
                    for (int j = 0; j < 32; ++j) {
                        int v = lanes[j/4].read(model.decode.entry+ctx.bank) ^ ctx.flip;
                        if (Type == IQ4) dest[8+16*group+j%16] |= Byte(v << (4*(j/16)));
                        else {
                            const int base = Type == Q5 ? 48 : 16;
                            dest[base+32*(group/2)+j] |= Byte((v&15) << (4*(group%2)));
                            if (Type == Q5) dest[16+j] |= Byte((v>>4) << group);
                        }
                    }
                }
            }
        }
        if (std::memcmp(row.data(), original, n))
            throw std::runtime_error("GGUF byte restoration failed");
    }
}

template<int Type>
Metrics layer(const std::string& dir, int l, int count, int down_type, Device* gpu) {
    const Model model(Type);
    const int gu_stride = stride(Type)*blocks;
    const int d_stride = stride(down_type)*2;
    const size_t gu_size = gu_stride*hidden, d_size = d_stride*width;
    auto gate = read_panel(dir, l, "gate", count*gu_size);
    auto up = read_panel(dir, l, "up", count*gu_size);
    auto down = read_panel(dir, l, "down", count*d_size);
    auto gu_dot = Type == IQ4 ? dot_iq4_xs_q8_K_opt :
                  Type == Q4 ? dot_q4_K_q8_K_opt : dot_q5_K_q8_K_opt;
    auto down_dot = down_type == Q4 ? dot_q4_K_q8_K_opt :
                    down_type == Q5 ? dot_q5_K_q8_K_opt : dot_q6_K_q8_K_opt;
    std::vector<Panel> panels;
    std::vector<Down> columns;
    Metrics result;
    size_t offsets[8]{}, cursor = 0;
    for (int e = 0; e < count; ++e) {
        const Byte* g = gate.data()+e*gu_size;
        const Byte* u = up.data()+e*gu_size;
        panels.emplace_back(pack<Type>(g,u,model));
        const auto& p = panels.back();
        if (!identical<Type>(p,g,u,model)) throw std::runtime_error("round trip failed");
        round_trip<Type>(p,g,u,model);
        offsets[e] = cursor;
        if (gpu) gpu->upload(cursor, p.bytes.data(), p.bytes.size());
        cursor += (p.bytes.size() + 15) & ~size_t(15);
        columns.emplace_back(down_type, down.data()+e*d_size);
        result.raw += gu_size*2;
        result.packed += p.bytes.size();
        result.literal += p.literal_rows;
        result.small_headers += p.small_rows;
    }
    for (int t = 0; t < trials; ++t) {
        Q8 x[blocks]{};
        activation(t, l, x);
        const float* device = gpu ? gpu->evaluate(Type, offsets, count, x) : nullptr;
        for (int e = 0; e < count; ++e) {
            float dots[rows], ff[hidden], out[width];
            for (int r = 0; r < rows; ++r) {
                const Byte* base = (r < hidden ? gate : up).data() + e*gu_size;
                float ref;
                gu_dot(width, &ref, base + (r%hidden)*gu_stride, x);
                dots[r] = device ? device[e*rows+r] :
                    host_dot<Type>(panels[e].bytes.data(), r, x, model.decode);
                equal(ref, dots[r], l, e, t, r, "gu");
                ++result.gu;
            }
            for (int r = 0; r < hidden; ++r)
                ff[r] = dots[r] / (1.f + std::exp(-dots[r])) * dots[hidden+r];
            Q8 h[2]{};
            quantize_q8_K_avx2(ff, h, hidden);
            const int nonzero = Down::nonzero(h);
            // Include slices straddling tile boundaries and a partial last tile.
            for (int i = 0; i < width; i += 293)
                columns[e].run(h, out, i, i+293 < width ? i+293 : width);
            for (int r = 0; r < width; ++r) {
                float ref;
                down_dot(hidden, &ref, down.data() + e*d_size + r*d_stride, h);
                equal(ref, out[r], l, e, t, r, "down");
                ++result.down;
            }
            // Record only trial 0 for this illustration of logical weight bytes.
            // The all-zero and deliberately sparse fixtures never contribute.
            if (!t) {
                result.zeros += hidden-nonzero;
                result.down_bytes += d_size;
                result.down_logical += columns[e].logical_bytes(nonzero);
            }
        }
    }
    return result;
}
} // namespace

int main(int argc, char** argv) try {
    const bool iq4 = argc == 3 && std::string(argv[2]) == "--iq4-xs";
    if (argc != 2 && !iq4) throw std::runtime_error("expected sample directory [--iq4-xs]");
    std::unique_ptr<vramlift::q4::Device> gpu;
#ifdef VL_TEST_CUDA
    vramlift::q4::graph_check(false);
    vramlift::q4::graph_check(true);
    vramlift::q4::graph_check(true,true);
    gpu = vramlift::q4::make_device(16u << 20);
    std::cerr << "CUDA gate/up and AVX2 down\n";
#else
    std::cerr << "Host simulation of gate/up and AVX2 down\n";
#endif
    std::cout << "layer,experts,gate_up,down,gu_bytes,packed_bytes,literal_rows,short_headers,"
                 "gu_equal,down_equal,trial0_zero_columns,down_bytes,trial0_column_bytes\n";
    for (int l = 0; l < 40; ++l) {
        int n = l==0 || l==7 || l==8 || l==19 || l==31 || l==32 || l==39 ? 8 : 2;
        const int down = iq4 ? Q4 : l < 32 ? Q5 : Q6;
        auto m = iq4 || l < 8 ? layer<IQ4>(argv[1],l,n,down,gpu.get()) :
                 l < 32 ? layer<Q4>(argv[1],l,n,down,gpu.get()) : layer<Q5>(argv[1],l,n,down,gpu.get());
        std::cout << l << ',' << n << ',' << (iq4 || l<8 ? "IQ4_XS" : l<32 ? "Q4_K" : "Q5_K")
                  << ',' << (iq4 ? "Q4_K" : l<32 ? "Q5_K" : "Q6_K") << ',' << m.raw << ',' << m.packed
                  << ',' << m.literal << ',' << m.small_headers << ',' << m.gu << ',' << m.down
                  << ',' << m.zeros << ',' << m.down_bytes << ',' << m.down_logical << std::endl;
    }
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
