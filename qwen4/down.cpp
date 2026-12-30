// SPDX-License-Identifier: MIT
#include "down.hpp"
#include <immintrin.h>
#include <stdexcept>

namespace vramlift::q4 {
namespace {
constexpr int tile = 32;
constexpr int nblocks = hidden/256;

constexpr int column_bytes(int t) { return t == Q4 ? 16 : t == Q5 ? 20 : 24; }
constexpr int meta_bytes(int t) { return tile*(t == Q6 ? 18 : 20); }
constexpr int tile_bytes(int t) { return meta_bytes(t) + 256*column_bytes(t); }

inline __m256i plane(const Byte* bits, int bit) {
    const auto groups = _mm256_setr_epi32(0, 0, 0x01010101, 0x01010101,
                                         0x02020202, 0x02020202, 0x03030303, 0x03030303);
    const auto mask = _mm256_set1_epi64x(0x8040201008040201ull);
    auto hi = _mm256_shuffle_epi8(_mm256_set1_epi32(int(u32(bits))), groups);
    auto set = _mm256_cmpeq_epi8(_mm256_and_si256(hi, mask), mask);
    return _mm256_and_si256(set, _mm256_set1_epi8(char(bit)));
}

template<int Type>
inline __m256i unpack_column(const Byte* p) {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    auto v = _mm256_inserti128_si256(_mm256_castsi128_si256(packed), _mm_srli_epi16(packed, 4), 1);
    v = _mm256_and_si256(v, _mm256_set1_epi8(15));
    if (Type != Q4) v = _mm256_or_si256(v, plane(p+16, 16));
    if (Type == Q6) v = _mm256_or_si256(v, plane(p+20, 32));
    return v;
}

inline __m256i coeff(const Byte* p) {
    return _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

inline __m256 scales(const Byte* p, float d) {
    return _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                         _mm256_set1_ps(d));
}

template<int Type>
void tile_dot(const Byte* base, const Q8* x, float* result) {
    // Strata Q4_K reduces four independent pairs of minima. Collapsing
    // these to a single scalar, as Q5_K does, changes rounding on real rows.
    constexpr int pairs = Type == Q4 ? 4 : 1;
    __m256 acc[8][4]{}, bias[pairs][4]{};
    for (int b = 0; b < nblocks; ++b) {
        const Byte* p = base + b*tile_bytes(Type);
        const Q8& a = x[b];
        __m256i lanes[8][4]{}, mins[pairs][4]{};
        // A whole column occupies 16, 20 or 24 contiguous bytes. Test the actual
        // quantized activation before any load from that column.
        for (int g = 0; g < 8; ++g) {
            for (int lane = 0; lane < 8; ++lane) {
                const int first = g*32 + lane*4;
                if (!u32(reinterpret_cast<const Byte*>(a.q + first))) continue;
                __m256i lo = _mm256_setzero_si256(), hi = lo;
                for (int j = first; j < first+4; ++j) {
                    if (a.q[j] == 0) continue;
                    auto w = unpack_column<Type>(p + meta_bytes(Type) + j*column_bytes(Type));
                    const auto q = _mm256_set1_epi16(a.q[j]);
                    const auto wl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(w));
                    const auto wh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(w, 1));
                    lo = _mm256_add_epi16(lo, _mm256_mullo_epi16(wl, q));
                    hi = _mm256_add_epi16(hi, _mm256_mullo_epi16(wh, q));
                }
                // 4 * 63 * 128 fits a signed short. Widen before applying the scale.
                __m256i v[] = {_mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo)),
                               _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo, 1)),
                               _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi)),
                               _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi, 1))};
                const Byte* sc = p + (Type == Q6 ? first/16 : g)*tile;
                for (int k = 0; k < 4; ++k) {
                    auto prod = _mm256_mullo_epi32(v[k], coeff(sc + k*8));
                    lanes[lane][k] = _mm256_add_epi32(lanes[lane][k], prod);
                }
            }
            // Q6_K distributes the offset by sub-block pair, independent of the
            // product lanes. Q5_K subtracts the scalar minimum after reduction.
            for (int k = 0; k < 4; ++k) {
                if (Type != Q6) {
                    auto q = _mm256_set1_epi32(a.sums[g*2] + a.sums[g*2+1]);
                    auto m = _mm256_mullo_epi32(q, coeff(p + (8+g)*tile + k*8));
                    auto& lane = mins[Type == Q4 ? g/2 : 0][k];
                    lane = _mm256_add_epi32(lane, m);
                } else {
                    for (int s = 2*g; s < 2*g+2; ++s) {
                        auto q = _mm256_set1_epi32(32*a.sums[s]);
                        auto m = _mm256_mullo_epi32(q, coeff(p + s*tile + k*8));
                        lanes[g][k] = _mm256_sub_epi32(lanes[g][k], m);
                    }
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            auto d = scales(p + 16*tile + k*16, a.d);
            for (int i = 0; i < 8; ++i)
                acc[i][k] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(lanes[i][k]), acc[i][k]);
            if (Type != Q6) {
                auto m = scales(p + 18*tile + k*16, -a.d);
                for (int i = 0; i < pairs; ++i) {
                    const auto total = _mm256_cvtepi32_ps(mins[i][k]);
#if defined(VL_Q5_SEPARATE_MIN)
                    if constexpr (Type == Q5) {
                        bias[i][k] = _mm256_add_ps(_mm256_mul_ps(m, total), bias[i][k]);
                        continue;
                    }
#endif
                    bias[i][k] = _mm256_fmadd_ps(m, total, bias[i][k]);
                }
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        for (int d = 4; d > 0; d /= 2)
            for (int i = 0; i < d; ++i) acc[i][k] = _mm256_add_ps(acc[i][k], acc[i+d][k]);
        if constexpr (Type == Q4) {
            const auto even = _mm256_add_ps(bias[0][k], bias[2][k]);
            const auto odd = _mm256_add_ps(bias[1][k], bias[3][k]);
            bias[0][k] = _mm256_add_ps(even, odd);
        }
        auto y = Type == Q6 ? acc[0][k] : _mm256_add_ps(acc[0][k], bias[0][k]);
        _mm256_storeu_ps(result + k*8, y);
    }
}
} // namespace

Down::Down(int t, const Byte* src) : type(t) {
    if (t != Q4 && t != Q5 && t != Q6) throw std::invalid_argument("down type");
    data.resize(size_t(width/tile)*nblocks*tile_bytes(t));
    for (int r = 0; r < width; ++r) {
        const int k = r%tile;
        for (int b = 0; b < nblocks; ++b) {
            const Byte* w = src + (r*nblocks+b)*stride(t);
            Byte* p = data.data() + ((r/tile)*nblocks+b)*tile_bytes(t);
            for (int g = 0; g < 16; ++g)
                p[g*tile+k] = t == Q6 ? w[192+g] : Byte(g < 8 ? scale(w,g) : minimum(w,g-8));
            std::memcpy(p + 16*tile + k*2, t == Q6 ? w+208 : w, 2);
            if (t != Q6) std::memcpy(p + 18*tile + k*2, w+2, 2);
            for (int i = 0; i < 256; ++i) {
                const int v = code(w,t,i);
                Byte* col = p + meta_bytes(t) + i*column_bytes(t);
                col[k%16] |= Byte((v & 15) << (4*(k/16)));
                if (t != Q4) col[16+k/8] |= Byte(((v >> 4) & 1) << (k%8));
                if (t == Q6) col[20+k/8] |= Byte((v >> 5) << (k%8));
            }
        }
    }
}

int Down::nonzero(const Q8* x) {
    int n = 0;
    for (int b = 0; b < nblocks; ++b)
        for (auto v : x[b].q) n += (v != 0);
    return n;
}

size_t Down::logical_bytes(int active) const {
    return (width/tile)*(nblocks*meta_bytes(type) + active*column_bytes(type));
}

void Down::run(const Q8* x, float* out, int begin, int end) const {
    for (int r = begin/tile*tile; r < end; r += tile) {
        const Byte* p = data.data() + (r/tile)*nblocks*tile_bytes(type);
        float tmp[tile];
        const bool whole = r >= begin && r+tile <= end;
        float* y = whole ? out+r : tmp;
        if (type == Q4) tile_dot<Q4>(p, x, y);
        else if (type == Q5) tile_dot<Q5>(p, x, y);
        else tile_dot<Q6>(p, x, y);
        if (!whole)
            for (int i = 0; i < tile; ++i)
                if (r+i >= begin && r+i < end) out[r+i] = tmp[i];
    }
}
} // namespace vramlift::q4
