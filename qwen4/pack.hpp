// SPDX-License-Identifier: MIT
#pragma once
#include "dot.cuh"
#include <array>
#include <stdexcept>
#include <vector>

namespace vramlift::q4 {
struct Model {
    Table decode{};
    UInt freq[2][32]{}, start[2][32]{}, reciprocal[2][32]{};

    explicit Model(int type) {
        // Static distributions. Every symbol is representable, including outliers.
        static constexpr int iq[][16] = {
            {10,7,11,14,17,20,22,22,22,22,21,20,17,14,10,7},
            {8,3,6,10,16,21,26,29,31,29,25,20,15,9,5,3}};
        static constexpr int q4[][16] = {
            {10,8,11,16,20,25,27,28,26,23,18,14,10,7,5,8},
            {14,14,19,24,27,29,29,26,21,16,11,8,5,3,3,7}};
        static constexpr int q5[][32] = {
            {8,4,4,4,5,6,7,8,10,11,12,12,13,14,14,14,13,13,12,11,10,8,7,6,5,4,4,3,2,2,3,7},
            {10,6,6,8,9,10,11,12,13,14,14,14,14,14,13,12,11,10,9,7,6,5,4,4,3,2,2,2,1,1,2,7}};
        if (type != IQ4 && type != Q4 && type != Q5) throw std::invalid_argument("gate/up type");
        for (int k = 0; k < 2; ++k) {
            const int* f = type == IQ4 ? iq[k] : type == Q4 ? q4[k] : q5[k];
            UInt offset = 0;
            for (int v = 0; v < (type == Q5 ? 32 : 16); ++v) {
                start[k][v] = offset;
                freq[k][v] = f[v];
                reciprocal[k][v] = ((1u << 24) + f[v]-1) / f[v];
                for (UInt j = 0; j < freq[k][v]; ++j) {
                    if (offset >= 256) throw std::logic_error("rANS frequency overflow");
                    decode.entry[256*k+offset++] = v | (freq[k][v] << 8) | (j << 16);
                }
            }
            if (offset != 256) throw std::logic_error("rANS table incomplete");
        }
    }
};

inline void write32(Byte* p, UInt v) {
    for (int i = 0; i < 4; ++i) p[i] = Byte(v >> (8*i));
}

struct Panel {
    std::vector<Byte> bytes;
    int literal_rows = 0, small_rows = 0;
};

template<int Type>
bool short_header(Byte* out, const Byte* row) {
    const int n = stride(Type);
    if (Type == IQ4) {
        std::memset(out, 0, 4);
        for (int b = 0; b < blocks; ++b) {
            const Byte* w = row + n*b;
            if (w[1] & 0x78) return false;
            out[b/2] |= Byte(((w[1] & 7) | ((w[1] & 128) >> 4)) << (4*(b%2)));
            out[4+b*7] = w[0];
            std::memcpy(out + 5+b*7, w+2, 6);
        }
        return true;
    }
    int d = 255, m = 255;
    for (int b = 0; b < blocks; ++b) {
        if (row[b*n+1] < d) d = row[b*n+1];
        if (row[b*n+3] < m) m = row[b*n+3];
    }
    UInt dh = 0, mh = 0;
    for (int b = 0; b < blocks; ++b) {
        const Byte* w = row + b*n;
        if (w[1]-d > 7 || w[3]-m > 7) return false;
        dh |= UInt(w[1]-d) << (3*b);
        mh |= UInt(w[3]-m) << (3*b);
        out[8+b*14] = w[0];
        out[9+b*14] = w[2];
        std::memcpy(out + 10+b*14, w+4, 12);
    }
    out[0] = Byte(d);
    out[1] = Byte(m);
    for (int i = 0; i < 3; ++i) {
        out[2+i] = Byte(dh >> (8*i));
        out[5+i] = Byte(mh >> (8*i));
    }
    return true;
}

template<int Type>
inline void contexts(const Byte* row, Context (&ctx)[blocks][8]) {
    for (int b = 0; b < blocks; ++b) {
        const Byte* w = row + b*stride(Type);
        const float d = half_value(w), dm = Type == IQ4 ? 0.f : half_value(w+2);
        for (int g = 0; g < 8; ++g) ctx[b][g] = context<Type>(w,d,dm,g);
    }
}

// One offset per row. Seven lengths are enough to locate eight lane streams.
// Metadata stays byte-exact. Literal fallback limits expansion to the row directory.
template<int Type>
Panel pack(const Byte* gate, const Byte* up, const Model& model) {
    static_assert(Type == IQ4 || Type == Q4 || Type == Q5);
    constexpr int head = Type == IQ4 ? 8 : 16;
    const int row_bytes = blocks*stride(Type);
    Panel panel;
    auto& out = panel.bytes;
    out.reserve(rows*(row_bytes + 4));
    out.resize(4*rows);
    for (int r = 0; r < rows; ++r) {
        const Byte* row = (r < hidden ? gate : up) + (r%hidden)*row_bytes;
        const UInt offset = UInt(out.size());
        out.resize(offset + blocks*head + 7);
        const bool compact = short_header<Type>(out.data() + offset, row);
        const UInt lens = offset + (compact ? (Type == IQ4 ? 60 : 120) : blocks*head);
        out.resize(lens+7);
        if (!compact) {
            for (int b = 0; b < blocks; ++b)
                std::memcpy(out.data() + offset + b*head, row + b*stride(Type), head);
        }
        bool literal = false;
        Context choices[blocks][8];
        contexts<Type>(row, choices);
        for (int lane = 0; lane < 8; ++lane) {
            Byte buf[258];
            Byte* const end = buf + sizeof(buf);
            Byte* p = end;
            UInt state = 256;
            for (int b = blocks-1; b >= 0; --b) {
                for (int g = 7; g >= 0; --g) {
                    const Byte* w = row + b*stride(Type);
                    const auto ctx = choices[b][g];
                    for (int j = 3; j >= 0; --j) {
                        int v = code(w, Type, g*32 + lane*4 + j) ^ ctx.flip;
                        const int k = ctx.bank/256;
                        const UInt f = model.freq[k][v];
                        const UInt emit = state >= (f << 8);
                        p[-1] = Byte(state);
                        p -= emit;
                        state >>= 8*emit;
                        // State < 65536, f < 256. Rounding the reciprocal up
                        // adds < 1/256 to state/f and cannot change its floor.
                        UInt q = UInt((static_cast<unsigned long long>(state) *
                                       model.reciprocal[k][v]) >> 24);
                        state += q*(256-f) + model.start[k][v];
                    }
                }
            }
            *--p = Byte(state >> 8);
            *--p = Byte(state);
            if (end-p > 255 || out.size() - offset + (end-p) >= size_t(row_bytes)) {
                literal = true;
                break;
            }
            if (lane < 7) out[lens+lane] = Byte(end-p);
            out.insert(out.end(), p, end);
        }
        if (literal) {
            out.resize(offset);
            out.insert(out.end(), row, row + row_bytes);
            ++panel.literal_rows;
        }
        if (!literal && compact) ++panel.small_rows;
        write32(out.data() + 4*r, offset | (literal ? plain : compact ? small : 0));
    }
    return panel;
}

// This verifier only consumes panels generated above in the same process.
// It checks all header bytes and every code, covering every bit of the source.
template<int Type>
bool identical(const Panel& panel, const Byte* gate, const Byte* up, const Model& model) {
    constexpr int head = Type == IQ4 ? 8 : 16;
    const int row_bytes = blocks*stride(Type);
    for (int r = 0; r < rows; ++r) {
        const Byte* src = (r < hidden ? gate : up) + (r%hidden)*row_bytes;
        const UInt index = u32(panel.bytes.data() + 4*r);
        const Byte* row = panel.bytes.data() + (index & position);
        if (index & plain) {
            if (std::memcmp(row, src, row_bytes)) return false;
            continue;
        }
        for (int b = 0; b < blocks; ++b) {
            const auto h = header<Type>(row, b, index);
            const Byte* w = src + b*stride(Type);
            constexpr int scales = Type == IQ4 ? 2 : 4;
            if (h.d != u16(w) || (Type != IQ4 && h.dm != u16(w+2)) ||
                std::memcmp(h.w + scales, w + scales, head-scales)) return false;
        }
        Context choices[blocks][8];
        contexts<Type>(src, choices);
        for (int lane = 0; lane < 8; ++lane) {
            auto s = open_stream<Type>(row, lane, index);
            for (int b = 0; b < blocks; ++b)
                for (int g = 0; g < 8; ++g) {
                    const Byte* w = src + b*stride(Type);
                    const auto ctx = choices[b][g];
                    for (int j = 0; j < 4; ++j)
                        if ((s.read(model.decode.entry + ctx.bank) ^ ctx.flip) !=
                            code(w, Type, g*32+lane*4+j)) return false;
                }
            if (s.state != 256) return false;
        }
    }
    return true;
}
} // namespace vramlift::q4
