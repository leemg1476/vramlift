// SPDX-License-Identifier: MIT
// Arithmetic shared by the CUDA kernel and the host parity test. No GGML ABI casts.
#pragma once

#ifndef __CUDACC_RTC__
#include <cmath>
#include <cstring>
#endif

#ifdef __CUDACC__
#define VL_INLINE __host__ __device__ __forceinline__
#else
#define VL_INLINE inline
#endif

namespace vramlift::q4 {
using Byte = unsigned char;
using UInt = unsigned int;
constexpr int Q4 = 12, Q5 = 13, Q6 = 14, IQ4 = 23;
constexpr int width = 2048, hidden = 512, rows = hidden * 2;
constexpr int blocks = width / 256;
constexpr UInt plain = 0x80000000u, small = 0x40000000u, position = 0x3fffffffu;

struct Q8 {
    float d;
    signed char q[256];
    short sums[16];
};
static_assert(sizeof(Q8) == 292 && sizeof(UInt) == 4);

VL_INLINE int stride(int type) {
    return type == IQ4 ? 136 : type == Q4 ? 144 : type == Q5 ? 176 : 210;
}

VL_INLINE UInt u16(const Byte* p) { return p[0] | (UInt(p[1]) << 8); }
VL_INLINE UInt u32(const Byte* p) { return u16(p) | (u16(p + 2) << 16); }

VL_INLINE float half_bits(UInt h) {
    const UInt e = (h >> 10) & 31, m = h & 1023;
    if (!e) return (h & 32768 ? -1.0f : 1.0f) * float(m) * 0x1p-24f;
    const UInt bits = ((h & 32768) << 16) | ((e == 31 ? 255 : e + 112) << 23) | (m << 13);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
#endif
}

VL_INLINE float half_value(const Byte* p) { return half_bits(u16(p)); }

VL_INLINE float madd(float a, float b, float c) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// Only Q5_K's scalar min term depends on the host compiler's FP contraction.
VL_INLINE float q5_min(float scale, float total, float acc) {
#if defined(VL_Q5_SEPARATE_MIN)
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fmul_rn(scale, total), acc);
#else
    volatile float product = scale * total;
    return product + acc;
#endif
#else
    return madd(scale, total, acc);
#endif
}

VL_INLINE int scale(const Byte* b, int g) {
    const Byte* s = b + 4;
    return g < 4 ? (s[g] & 63) : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
}

VL_INLINE int minimum(const Byte* b, int g) {
    const Byte* s = b + 4;
    return g < 4 ? (s[g+4] & 63) : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
}

VL_INLINE int iq_scale(const Byte* b, int g) {
    return (((b[4 + g/2] >> (4*(g%2))) & 15) | (((u16(b+2) >> (2*g)) & 3) << 4)) - 32;
}

VL_INLINE int iq_value(int v) {
    // Lookup implemented as four packed words to avoid device-local arrays.
    const UInt word = v < 4 ? 0xbfad9881u : v < 8 ? 0xf6eaddcfu :
                      v < 12 ? 0x26190d01u : 0x71594535u;
    return int(static_cast<signed char>(word >> (8*(v%4))));
}

// Return a native code in activation order. Q6_K's -32 bias is handled separately.
VL_INLINE int code(const Byte* b, int type, int i) {
    if (type == IQ4) return (b[8 + (i/32)*16 + i%16] >> (4*((i/16)%2))) & 15;
    if (type == Q6) {
        const int j = i%128;
        const int lo = (b[(i/128)*64 + j%64] >> (4*(j/64))) & 15;
        const int hi = (b[128 + (i/128)*32 + j%32] >> (2*(j/32))) & 3;
        return lo | (hi << 4);
    }
    const int lo = (b[(type == Q4 ? 16 : 48) + (i/64)*32 + i%32] >> (4*((i/32)%2))) & 15;
    return type == Q4 ? lo : lo | (((b[16 + i%32] >> (i/32)) & 1) << 4);
}

struct Table {
    // Entries contain symbol, frequency and the residue within that symbol.
    UInt entry[512];
};
struct Stream {
    const Byte* next;
    UInt state;
    VL_INLINE int read(const UInt* table) {
        const UInt t = table[state & 255];
        state = ((t >> 8) & 255) * (state >> 8) + (t >> 16);
        if (state < 256) state = (state << 8) | *next++;
        return t & 255;
    }
};

struct Header {
    const Byte* w;
    UInt d, dm;
};

// Most rows need only a few bits for the high bytes of FP16 coefficients.
// Keep the original header when its range exceeds the short representation.
template<int Type>
VL_INLINE Header header(const Byte* row, int b, UInt flags) {
    if (!(flags & small)) {
        const Byte* w = row + b*((flags & plain) ? stride(Type) : Type == IQ4 ? 8 : 16);
        return {w, u16(w), Type == IQ4 ? 0u : u16(w+2)};
    }
    if (Type == IQ4) {
        const Byte* w = row + 4 + b*7 - 1;
        const UInt hi = (row[b/2] >> (4*(b%2))) & 15;
        return {w, w[1] | ((hi & 7) << 8) | ((hi & 8) << 12), 0};
    }
    const Byte* w = row + 8 + b*14 - 2;
    const UInt dh = row[0] + ((u32(row+2) >> (3*b)) & 7);
    const UInt mh = row[1] + ((u32(row+5) >> (3*b)) & 7);
    return {w, w[2] | (dh << 8), w[3] | (mh << 8)};
}

struct Context { int bank, flip; };

template<int Type>
VL_INLINE Context context(const Byte* w, float d, float dm, int g) {
    if (Type == IQ4) {
        const int s = iq_scale(w, g);
        return {s <= -28 || s >= 28 ? 256 : 0, 0};
    }
    // Reflect codes when the estimated zero is to the right of the midpoint.
    // All comparisons involve FP16 values times small integers, exact in FP32.
    constexpr int max_code = Type == Q4 ? 15 : 31;
    const float step = d*scale(w,g);
    const float twice_zero = 2*dm*minimum(w,g);
    const float delta = twice_zero - max_code*step;
    const float limit = (max_code+1)*step;
    return {(delta*5 > limit || -delta*5 > limit) ? 256 : 0, delta > 0 ? max_code : 0};
}

template<int Type>
VL_INLINE Stream open_stream(const Byte* row, int lane, UInt flags) {
    const Byte* lens = row + ((flags & small) ? (Type == IQ4 ? 60 : 120) : blocks*(Type == IQ4 ? 8 : 16));
    const Byte* p = lens + 7;
    for (int i = 0; i < lane; ++i) p += lens[i];
    return {p+2, u16(p)};
}

VL_INLINE int min_pair(const Byte* w, const Q8& x, int i) {
    return minimum(w, 2*i) * (x.sums[4*i] + x.sums[4*i+1]) +
           minimum(w, 2*i+1) * (x.sums[4*i+2] + x.sums[4*i+3]);
}

struct Partial { float sum, bias; };

// Each CUDA group of eight lanes follows the AVX2 integer partition, block order,
// fused multiply-adds and final tree, including the host Q5_K min convention.
template<int Type>
VL_INLINE Partial lane_dot(const Byte* data, int r, int lane, const Q8* x, const Table& table) {
    UInt index = u32(data + 4*r);
    const bool raw = (index & plain) != 0;
    const Byte* row = data + (index & position);
    Stream s{};
    if (!raw) s = open_stream<Type>(row, lane, index);
    Partial acc{};
    for (int b = 0; b < blocks; ++b) {
        const Header h = header<Type>(row, b, index);
        const Byte* w = h.w;
        const float d = half_bits(h.d), dm = half_bits(h.dm);
        const Q8& a = x[b];
        int sum = 0;
        for (int g = 0; g < 8; ++g) {
            int dot = 0;
            const Context ctx = context<Type>(w, d, dm, g);
            for (int j = 0; j < 4; ++j) {
                const int i = g*32 + lane*4 + j;
                int v = raw ? code(w, Type, i) : (s.read(table.entry + ctx.bank) ^ ctx.flip);
                int q = a.q[i];
                if (Type == IQ4) {
                    v = iq_value(v);
                    // AVX2 psignb transfers the sign to an int8 and wraps -128.
                    if (q == -128 && v < 0) v = -v;
                }
                dot += v*q;
            }
            sum += dot*(Type == IQ4 ? iq_scale(w, g) : scale(w, g));
        }
        acc.sum = madd(d*a.d, float(sum), acc.sum);
        if (Type == Q4 && lane < 4) {
            acc.bias = madd(-a.d*dm, float(min_pair(w, a, lane)), acc.bias);
        }
        if (Type == Q5 && lane == 0) {
            int m = 0;
            for (int i = 0; i < 4; ++i) m += min_pair(w, a, i);
            acc.bias = q5_min(-a.d*dm, float(m), acc.bias);
        }
    }
    return acc;
}

#ifndef __CUDACC_RTC__
template<int Type>
inline float host_dot(const Byte* data, int row, const Q8* x, const Table& table) {
    Partial p[8];
    for (int i = 0; i < 8; ++i) p[i] = lane_dot<Type>(data, row, i, x, table);
    for (int d = 4; d; d /= 2) {
        for (int i = 0; i < d; ++i) {
            p[i].sum += p[i+d].sum;
            if (Type == Q4 && d < 4) p[i].bias += p[i+d].bias;
        }
    }
    return Type == IQ4 ? p[0].sum : p[0].sum + p[0].bias;
}
#endif
} // namespace vramlift::q4
#undef VL_INLINE
