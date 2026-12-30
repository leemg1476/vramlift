// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include "device.hpp"
#include "graph.hpp"
#include <cstdio>
#include "device.cuh"
#include "pack.hpp"
#include <stdexcept>

namespace vramlift::q4 {
namespace {
void require(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// One private mailbox per layer, visible to the CPU only after Strata
// publishes the routing for that layer. There is no spinning CUDA kernel.
// The GPU never waits for the host to fill a mailbox.
using Tag = unsigned long long;
constexpr int graph_layers = 40, graph_experts = 256;
constexpr int directory_size = graph_layers*graph_experts;
constexpr Tag offset_mask = (Tag(1) << 40) - 1;
constexpr Tag full_bit = Tag(1) << 57;
constexpr Tag direct_bit = Tag(1) << 56;
constexpr size_t directory_bytes = directory_size*sizeof(Tag);
struct Frame {
    Tag tag[8];
    int id[8];
    Q8 x[blocks];
    float result[8*rows];
    Q8 quant[8*(hidden/256)];
    float down[8*width];
};
struct ContextGPU {
    const Tag* directory;
    const Byte* arena;
    const Table* tables;
    Q8* input;
    Frame* frame;
    const int32_t* ids;
    int layer;
    float* gu;
    Q8* quant;
    const Tag* placements;
};

__device__ __forceinline__ Tag route(ContextGPU ctx, int slot) {
    int id = ctx.ids[slot];
    return unsigned(id) < graph_experts ? ctx.directory[ctx.layer*graph_experts + id] : 0;
}

// Strata CPU Q8_K: signed first max, separate FP32 multiply and rounding
// add. There are eight warps, one for each block of 256 input components.
// Reconstruct from the exact float vector that the doorbell will publish.
__global__ void prepare_input(ContextGPU ctx, const float* x) {
    const int t = int(threadIdx.x), b = t/32, lane = t%32;
    const Tag tag = lane < 8 ? route(ctx,lane) : 0;
    if (ctx.placements && t < 8) ctx.frame->id[t] = ctx.ids[t];
    if (!__any_sync(0xffffffffu, tag != 0)) return;
    if (t < 8) {
        ctx.frame->tag[t] = tag;
        ctx.frame->id[t] = ctx.ids[t];
    }
    float v[8], maximum = 0.f;
    int first = 256;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + 32*j;
        v[j] = x[256*b+i];
        const float val = fabsf(v[j]);
        if (val > maximum) { maximum = val; first = i; }
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, maximum, d);
        const int i = __shfl_xor_sync(0xffffffffu, first, d);
        if (other > maximum || (other == maximum && i < first)) { maximum = other; first = i; }
    }
    const float scale = first < 256 ? __fdiv_rn(-127.f, x[256*b + first]) : 0.f;
    if (!lane) ctx.input[b].d = ctx.frame->x[b].d = first < 256 ? __fdiv_rn(1.f,scale) : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float f = __fadd_rn(__fmul_rn(scale, v[j]),12582912.f);
        const int value = (__float_as_int(f) & 0x007fffff) - 0x00400000;
        const auto q = static_cast<signed char>(value < 127 ? value : 127);
        ctx.input[b].q[j*32 + lane] = ctx.frame->x[b].q[j*32 + lane] = q;
        int sum = int(q);
        #pragma unroll
        for (int d = 8; d; d /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, d, 16);
        if (!(lane % 16))
            ctx.input[b].sums[j*2 + lane/16] = ctx.frame->x[b].sums[j*2 + lane/16] = short(sum);
    }
}

// Tile four consecutive rows (32 IQ4_XS blocks) in place once, on
// admission. One warp will later fetch four rows at the same block index.
// Each lane gets one aligned uint4 of eight 16-bit PRMT selectors. The
// original 8-byte block headers follow the codes, in the same tile order.
// No extra VRAM, PCIe read or quantization step is needed.
constexpr int tile_rows = 4, tile_blocks = tile_rows*blocks;
static_assert(rows % tile_rows == 0 && tile_blocks == 32);
__global__ void layout_iq4(Byte* panel) {
    __shared__ UInt src[tile_blocks*34];
    Byte* tile = panel + int(blockIdx.x)*tile_blocks*136;
    const int t = int(threadIdx.x);
    for (int i = t; i < tile_blocks*34; i += 256)
        src[i] = reinterpret_cast<const UInt*>(tile)[i];
    __syncthreads();
    const int index = t/8, lane = t%8;
    const UInt* w = src + ((index%tile_rows)*blocks + index/tile_rows)*34;
    UInt v[4] = {};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const UInt a = (w[2 + 4*g + lane%4] >> (lane < 4 ? 0 : 4)) & 0x0f0f0f0fu;
        const UInt s = (a & 15u) | ((a >> 4) & 240u) | ((a >> 8) & 3840u) | ((a >> 12) & 61440u);
        v[g/2] |= s << (16*(g%2));
    }
    reinterpret_cast<uint4*>(tile)[t] = make_uint4(v[0],v[1],v[2],v[3]);
    if (!lane) reinterpret_cast<uint2*>(tile + tile_blocks*128)[index] = make_uint2(w[0],w[1]);
}

__device__ __forceinline__ int iq_bytes(UInt selector) {
    const UInt lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, selector & 0x7777u);
    const UInt hi = __byte_perm(0x26190d01u, 0x71594535u, selector & 0x7777u);
    return int(__byte_perm(lo, hi, 0x3210u | ((selector & 0x8888u) >> 1)));
}

__device__ __forceinline__ float direct_iq4(const Byte* panel, int r, int lane, const Q8* x) {
    const Byte* tile = panel + (r/tile_rows)*tile_blocks*136;
    float total = 0;
    #pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const int index = b*tile_rows + r%tile_rows;
        const uint2 h = reinterpret_cast<const uint2*>(tile + tile_blocks*128)[index];
        const uint4 packed = reinterpret_cast<const uint4*>(tile)[8*index+lane];
        const UInt codes[] = {packed.x, packed.y, packed.z, packed.w};
        int sum = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const UInt s = codes[g/2] >> (16*(g%2));
            int v = iq_bytes(s);
            const int q = reinterpret_cast<const int*>(x[b].q)[8*g+lane];
            // PSIGNB leaves -128 unchanged. The usual Q8_K range is [-127,127].
            const UInt neg128 = __vcmpeq4(UInt(q),0x80808080u);
            if (neg128) {
                const UInt mask = neg128 & __vcmplts4(UInt(v),0);
                v = int((UInt(v) & ~mask) | (__vsub4(0,UInt(v)) & mask));
            }
            const int scale = int(((h.y >> (4*g)) & 15u) | (((h.x >> (16+2*g)) & 3u) << 4)) - 32;
            sum += __dp4a(v,q,0)*scale;
        }
        total = __fmaf_rn(__fmul_rn(half_bits(h.x & 65535u),x[b].d),float(sum),total);
    }
    return total;
}

__device__ __forceinline__ const Byte* panel_for(ContextGPU ctx, int slot, Tag tag) {
    if (ctx.placements)
        return reinterpret_cast<const Byte*>(ctx.placements[ctx.layer*graph_experts+ctx.ids[slot]]);
    return ctx.arena + ((tag & offset_mask)-1);
}

__global__ void routed_rows(ContextGPU ctx) {
    const int slot = int(blockIdx.y);
    const Tag tag = route(ctx,slot);
    if (!tag) return; // block-uniform
    const Byte* panel = panel_for(ctx,slot,tag);
    const int t = int(threadIdx.x), r = (int(blockIdx.x)*threads + t)/8, lane = t%8;
    const int type = int((tag >> 40) & 255);
    if (tag & direct_bit) {
        float sum = direct_iq4(panel, r, lane, ctx.input);
        #pragma unroll
        for (int d = 4; d; d /= 2)
            sum = __fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,d,8));
        if (!lane) {
            float* dest = (tag & full_bit) ? ctx.gu : ctx.frame->result;
            dest[slot*rows + r] = sum;
        }
        return;
    }
    Batch batch{};
    batch.panels[slot] = panel;
    batch.input = ctx.input;
    batch.result = ctx.frame->result;
    batch.table = ctx.tables + (type == IQ4 ? 0 : type == Q4 ? 1 : 2);
    if (type == IQ4) compute<IQ4>(batch);
    else if (type == Q4) compute<Q4>(batch);
    else compute<Q5>(batch);
}

// The auxiliary D2H buffer is only a result. Keep the intermediate gate/up
// values in device memory so the next kernel never reads mapped host memory.
__global__ void quantize_hidden(ContextGPU ctx) {
    const int slot = int(blockIdx.x);
    if (!(route(ctx,slot) & full_bit)) return;
    const int t = int(threadIdx.x), b = t/32, lane = t%32;
    const float* gu = ctx.gu + slot*rows;
    const int at = slot*(hidden/256) + b;
    Q8& q = ctx.quant[at];
    Q8& mirror = ctx.frame->quant[at];
    float v[8], maximum = 0, signed_max = 0;
    int first = 256;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + 32*j, pos = b*256 + i;
        const float g = gu[pos], u = gu[hidden+pos];
        ctx.frame->result[slot*rows+pos] = g;
        ctx.frame->result[slot*rows+hidden+pos] = u;
        v[j] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f,expf(-g))), u);
        if (fabsf(v[j]) > maximum) {
            maximum = fabsf(v[j]);
            signed_max = v[j];
            first = i;
        }
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, maximum, d);
        const float val = __shfl_xor_sync(0xffffffffu, signed_max, d);
        const int i = __shfl_xor_sync(0xffffffffu, first, d);
        if (other > maximum || (other == maximum && i < first)) {
            maximum = other;
            signed_max = val;
            first = i;
        }
    }
    // A one-ulp change in the largest SiLU product can change every
    // dequantized value in its Q8_K block. Re-evaluate just that product
    // with double exp rounded to float, then preserve the CPU's FP32 order.
    // The host still checks the complete quantized block before using down.
    if (ctx.placements && first < 256) {
        if (!lane) {
            const int pos = b*256 + first;
            const float g = gu[pos];
            const float ex = __double2float_rn(exp(-double(g)));
            signed_max = __fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,ex)),gu[hidden+pos]);
        }
        signed_max = __shfl_sync(0xffffffffu,signed_max,0);
        if (lane == first%32) v[first/32] = signed_max;
    }
    const float scale = first < 256 ? __fdiv_rn(-127.f,signed_max) : 0.f;
    if (!lane) mirror.d = q.d = first < 256 ? __fdiv_rn(1.f,scale) : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float f = __fadd_rn(__fmul_rn(scale,v[j]),12582912.f);
        const int value = (__float_as_int(f) & 0x007fffff) - 0x00400000;
        const auto a = static_cast<signed char>(value < 127 ? value : 127);
        mirror.q[j*32+lane] = q.q[j*32+lane] = a;
        int sum = int(a);
        #pragma unroll
        for (int d = 8; d; d /= 2)
            sum += __shfl_down_sync(0xffffffffu,sum,d,16);
        if (!(lane % 16))
            mirror.sums[j*2+lane/16] = q.sums[j*2+lane/16] = short(sum);
    }
}

// Match Strata's Q4_K AVX2 dot product. Each lane accumulates one group
// of four adjacent products per scale. Four lanes handle the min terms.
__global__ void routed_down(ContextGPU ctx) {
    const int slot = int(blockIdx.y);
    const Tag tag = route(ctx,slot);
    if (!(tag & full_bit)) return;
    const int t = int(threadIdx.x), lane = t%8, start = int(blockIdx.x)*(threads/8);
    const int r = start + t/8;
    const Byte* panel = panel_for(ctx,slot,tag) + direct_gu_bytes;
    const Q8* x = ctx.quant + slot*(hidden/256);
    float sum = 0, bias = 0;
    #pragma unroll
    for (int b = 0; b < hidden/256; ++b) {
        const Byte* w = panel + (r*(hidden/256)+b)*144;
        const Q8& a = x[b];
        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const UInt c = reinterpret_cast<const UInt*>(w+16)[g*8+lane];
            const int* q = reinterpret_cast<const int*>(a.q) + g*16+lane;
            dot += __dp4a(int(c & 0x0f0f0f0fu), q[0], 0) * scale(w,2*g);
            dot += __dp4a(int((c>>4) & 0x0f0f0f0fu), q[8], 0) * scale(w,2*g+1);
        }
        sum = __fmaf_rn(__fmul_rn(half_value(w),a.d),float(dot),sum);
        if (lane < 4)
            bias = __fmaf_rn(__fmul_rn(half_value(w+2),a.d),float(min_pair(w,a,lane)),bias);
    }
    #pragma unroll
    for (int d = 4; d; d /= 2) {
        sum = __fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,d,8));
        if (d < 4) bias = __fadd_rn(bias,__shfl_down_sync(0xffffffffu,bias,d,8));
    }
    __shared__ float result[threads/8];
    if (!lane) result[t/8] = __fsub_rn(sum,bias);
    __syncthreads();
    if (t < threads/8)
        ctx.frame->down[slot*width+start+t] = result[t];
}

// Native hits still go through Strata's original grouped CUDA path.
// For a loaned slot, fetch the original blob *once* into its existing unused
// PCIe scratch. The GPU plan gives group -> first route -> expert. This kernel
// precedes grouped() on the same stream. No access to the CPU pool here.
__global__ void fetch_loaned(const Tag* locations, const int32_t* ids,
                             const int32_t* counts, const int32_t* start, const int32_t* dst,
                             Tag* ptr, Byte* stage, Tag* moved) {
    const int g = int(blockIdx.y);
    if (g >= counts[0]) return;
    const int e = ids[dst[start[g]]];
    const Tag raw = locations[e];
    if (!raw) return;
    const uint4* from = reinterpret_cast<const uint4*>(raw);
    uint4* to = reinterpret_cast<uint4*>(stage+g*full_bytes);
    for (int i = int(blockIdx.x*blockDim.x+threadIdx.x); i < int(full_bytes/16);
         i += int(blockDim.x*gridDim.x))
        to[i] = from[i];
    if (!threadIdx.x && !blockIdx.x) {
        ptr[g] = reinterpret_cast<Tag>(to);
        atomicAdd(moved,1ull);
    }
}

struct Delivery {
    int key;
    size_t offset;
    Tag tag;
    std::vector<Byte> bytes;
};

struct CudaDevice;
thread_local CudaDevice* active = nullptr;

constexpr size_t input_size = blocks*sizeof(Q8);
constexpr size_t output_size = 8*rows*sizeof(float);
constexpr size_t upload_size = full_bytes;
constexpr size_t quant_size = 8*(hidden/256)*sizeof(Q8);
constexpr size_t reserved = (directory_bytes + input_size + output_size + quant_size + 3*sizeof(Table) + 255) & ~size_t(255);

struct CudaDevice final : Device {
    int device = 0;
    cudaStream_t stream = nullptr;
    Byte* arena = nullptr;
    Byte* stage = nullptr;
    size_t usable = 0;
    Table* tables = nullptr;
    Q8* input = nullptr;
    float* output = nullptr;

    Frame *frames = nullptr, *mapped = nullptr;
    Tag *directory = nullptr, *shadow = nullptr;
    std::vector<Delivery> deliveries;
    bool ready = false, full = false;
    unsigned long long windows = 0, pushes = 0;

    bool share = false, bound = false, counted = false;
    int seen = 0;
    Tag *locations = nullptr, *moved = nullptr;
    std::vector<Tag> host_ptr;
    std::unique_ptr<LoanPool> pool;
    size_t eligible = 0;
    void bind(const std::vector<LoanSlot>& slots) {
        if (!share || !full || !frames || bound || windows)
            throw std::runtime_error("incompatible decode for shared slots");
        pool = std::make_unique<LoanPool>();
        pool->init(slots);
        eligible = pool->left();
        if (eligible*full_bytes < usable) usable = eligible*full_bytes;
        bound = true;
        std::fprintf(stderr,"vramlift-bind: slots=%zu mapped=%zu limit=%zu\n",
                     slots.size(),eligible,usable/full_bytes);
    }

    // Read only the preceding graph's private mailbox, after verification
    // has finished. Count traffic separately from admission and audit reads.
    void tally() {
        if (!counted) return;
        for (int l = 0; l < graph_layers; ++l)
            for (int j = 0; j < 8; ++j) {
                int id = frames[l].id[j];
                if (id < 0 || id >= graph_experts)
                    throw std::runtime_error("missing route in shared cache");
                pool->visit(l*graph_experts+id);
            }
        counted = false;
    }

    void enable_full() override {
        if (frames) throw std::logic_error("enable full panels before graph attachment");
        full = true;
    }
    bool attach() override {
        if (active) throw std::runtime_error("only one CUDA graph cache per verifier thread");
        require(cudaHostAlloc(reinterpret_cast<void**>(&frames), sizeof(Frame)*graph_layers, cudaHostAllocMapped));
        require(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),frames,0));
        require(cudaMallocHost(reinterpret_cast<void**>(&shadow),directory_bytes));
        std::memset(frames,0,sizeof(Frame)*graph_layers);
        std::memset(shadow,0,directory_bytes);
        require(cudaMemsetAsync(directory,0,directory_bytes,stream));
        cudaFuncAttributes a{};
        require(cudaFuncGetAttributes(&a,prepare_input));
        require(cudaFuncGetAttributes(&a,routed_rows));
        require(cudaFuncGetAttributes(&a,layout_iq4));
        if (share) {
            require(cudaFuncGetAttributes(&a,fetch_loaned));
            require(cudaMemsetAsync(locations,0,directory_bytes+sizeof(Tag),stream));
        }
        if (full) {
            require(cudaFuncGetAttributes(&a,quantize_hidden));
            require(cudaFuncGetAttributes(&a,routed_down));
        }
        require(cudaStreamSynchronize(stream));
        active = this;
        std::fprintf(stderr,"vramlift-graph: attached, staging between token windows\n");
        return true;
    }

    void capture(int layer, const float* x, const int32_t* ids, cudaStream_t cs) {
        if (layer < 0 || layer >= graph_layers) return;
        ContextGPU ctx{directory, arena, tables, input, mapped + layer, ids, layer,
                       output, reinterpret_cast<Q8*>(output+8*rows),locations};
        prepare_input<<<1,256,0,cs>>>(ctx,x);
        routed_rows<<<dim3(rows*8/threads,8),threads,0,cs>>>(ctx);
        if (full) {
            quantize_hidden<<<8,64,0,cs>>>(ctx);
            routed_down<<<dim3(width*8/threads,8),threads,0,cs>>>(ctx);
        }
    }

    void publish(int key, int type, size_t offset, std::vector<Byte>&& bytes, bool direct) override {
        if (active != this || key < 0 || key >= directory_size || offset >= usable ||
            bytes.empty() || bytes.size() > usable-offset || bytes.size() > upload_size ||
            (full && !direct) ||
            (direct && (type != IQ4 || offset%16 || bytes.size() != (full ? full_bytes : direct_gu_bytes))))
            throw std::invalid_argument("invalid graph panel");
        const Tag tag = Tag(offset+1) | (Tag(type)<<40) | (direct ? direct_bit : 0) | (full ? full_bit : 0);
        deliveries.push_back({key,offset,tag,std::move(bytes)});
    }

    void begin(int tokens) {
        ready = false;
        if (share) {
            if (tokens != 1 || !bound || seen != graph_layers)
                throw std::runtime_error("slot sharing requires a full single-token CUDA graph");
            tally();
            for (int i = 0; i < graph_layers; ++i)
                for (int& id : frames[i].id) id = -1;
            counted = true;
        }
        if (tokens != 1) return;
        for (int i = 0; i < graph_layers; ++i)
            std::memset(frames[i].tag,0,sizeof(frames[i].tag));
        if (!deliveries.empty()) {
            // Only here, between windows, may we block on the upload stream.
            // The graph never sees a key until the last byte is resident.
            for (const auto& p : deliveries) {
                Byte* target = share ? nullptr : arena + p.offset;
                if (share) {
                    if (p.bytes.size() != full_bytes || host_ptr[p.key])
                        throw std::runtime_error("duplicate or partial shared panel");
                    const auto src = pool->take(p.key);
                    target = src.slot;
                    host_ptr[p.key] = reinterpret_cast<Tag>(target);
                    host_ptr[src.key] = reinterpret_cast<Tag>(src.alias);
                }
                transfer(target,p.bytes.data(),p.bytes.size());
                if (p.tag & direct_bit) {
                    layout_iq4<<<rows/tile_rows,256,0,stream>>>(target);
                    require(cudaGetLastError());
                }
                shadow[p.key] = p.tag;
            }
            if (share)
                require(cudaMemcpyAsync(locations,host_ptr.data(),directory_bytes,cudaMemcpyHostToDevice,stream));
            require(cudaMemcpyAsync(directory,shadow,directory_bytes,cudaMemcpyHostToDevice,stream));
            require(cudaStreamSynchronize(stream));
            pushes += deliveries.size();
            deliveries.clear();
        }
        ready = true;
        ++windows;
        if (windows == 1 || windows == 8 || windows % 64 == 0)
            std::fprintf(stderr,"vramlift-graph: token=%llu installed=%llu\n",windows,pushes);
    }

    const float* lookup(int key, int type, size_t offset, const void* activation) const override {
        if (!ready || active != this || key < 0 || key >= directory_size) return nullptr;
        const auto& frame = frames[key/graph_experts];
        for (int j = 0; j < 8; ++j) {
            const Tag tag = frame.tag[j];
            if (!tag || frame.id[j] != key%graph_experts || tag != shadow[key] ||
                (tag & offset_mask) != offset+1 || int((tag >> 40)&255) != type) continue;
            // The native Q8_K encoder leaves the unused sums of a zero block
            // unspecified. Only compare bytes that participate in arithmetic.
            const auto* x = static_cast<const Byte*>(activation);
            for (int b = 0; b < blocks; ++b) {
                const auto& a = frame.x[b];
                const size_t bytes = type == IQ4 || a.d == 0 ? offsetof(Q8,sums) : sizeof(Q8);
                if (std::memcmp(&a,x+b*sizeof(Q8),bytes))
                    throw std::runtime_error("graph and CPU Q8_K activations differ");
            }
            return frame.result + j*rows;
        }
        return nullptr;
    }

    DownResult lookup_down(int key, size_t offset, const float* gu) const override {
        if (!full || !ready || active != this || key < 0 || key >= directory_size) return {};
        const auto& frame = frames[key/graph_experts];
        for (int j = 0; j < 8; ++j) {
            if (gu != frame.result+j*rows || frame.id[j] != key%graph_experts ||
                frame.tag[j] != shadow[key] || !(frame.tag[j] & full_bit) ||
                (frame.tag[j] & offset_mask) != offset+1) continue;
            return {frame.quant+j*(hidden/256), frame.down+j*width};
        }
        return {};
    }

    void init(size_t bytes, bool shared_slots) {
        share = shared_slots;
        if (bytes < reserved + upload_size) throw std::invalid_argument("arena too small");
        require(cudaGetDevice(&device));
        int least = 0, highest = 0;
        require(cudaDeviceGetStreamPriorityRange(&least, &highest));
        require(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, highest));
        // Allocate before Strata sizes its normal cache. No device allocations,
        // pageable transfers or default-stream waits during the layer callback.
        const size_t footprint = share ? reserved+directory_bytes+sizeof(Tag) : bytes;
        require(cudaMalloc(reinterpret_cast<void**>(&arena), footprint));
        require(cudaMallocHost(reinterpret_cast<void**>(&stage), output_size + input_size + upload_size));
        usable = share ? bytes/full_bytes*full_bytes : bytes - reserved;
        directory = reinterpret_cast<Tag*>(arena + (share ? 0 : usable));
        if (share) {
            host_ptr.resize(directory_size,0);
            locations = reinterpret_cast<Tag*>(arena+reserved);
            moved = locations+directory_size;
        }
        // Shared capacity belongs to the existing Strata slots, not this
        // allocation. All CUDA working buffers follow the directory.
        tables = reinterpret_cast<Table*>(directory + directory_size);
        input = reinterpret_cast<Q8*>(tables + 3);
        output = reinterpret_cast<float*>(reinterpret_cast<Byte*>(input) + input_size);
        const auto end = reinterpret_cast<const Byte*>(output) + output_size + quant_size;
        const auto work_end = share ? arena + reserved : arena + footprint;
        if (end > work_end || (share && reinterpret_cast<const Byte*>(moved+1) != arena + footprint))
            throw std::logic_error("CUDA workspace layout exceeds allocation");
        const Table h[] = {Model(IQ4).decode, Model(Q4).decode, Model(Q5).decode};
        require(cudaMemcpy(tables, h, sizeof(h), cudaMemcpyHostToDevice));
        // Resolve modules before entering the graph/host handshake.
        cudaFuncAttributes a{};
        require(cudaFuncGetAttributes(&a, vramlift_iq4xs));
        require(cudaFuncGetAttributes(&a, vramlift_q4k));
        require(cudaFuncGetAttributes(&a, vramlift_q5k));
    }

    size_t capacity() const override { return usable; }

    void check_device() const {
        int current;
        require(cudaGetDevice(&current));
        if (current != device) throw std::runtime_error("CUDA device changed");
    }

    void upload(size_t offset, const Byte* data, size_t length) override {
        if (length > upload_size || offset > usable || length > usable-offset)
            throw std::out_of_range("panel upload outside arena");
        if (share) throw std::logic_error("standalone upload on shared device");
        transfer(arena+offset,data,length);
    }

    void transfer(Byte* target, const Byte* data, size_t length) {
        check_device();
        Byte* pinned = stage + output_size + input_size;
        std::memcpy(pinned, data, length);
        require(cudaMemcpyAsync(target, pinned, length, cudaMemcpyHostToDevice, stream));
        require(cudaStreamSynchronize(stream));
    }

    const float* evaluate(int type, const size_t* offsets, int count, const void* x) override {
        check_device();
        if (share || count < 1 || count > 8 || (type != IQ4 && type != Q4 && type != Q5))
            throw std::invalid_argument("invalid GPU batch");
        Batch batch{};
        for (int i = 0; i < count; ++i) {
            if (offsets[i] >= usable) throw std::out_of_range("bad arena offset");
            batch.panels[i] = arena + offsets[i];
        }
        batch.input = input;
        batch.result = output;
        batch.table = tables + (type == IQ4 ? 0 : type == Q4 ? 1 : 2);
        std::memcpy(stage + output_size, x, input_size);
        require(cudaMemcpyAsync(input, stage + output_size, input_size, cudaMemcpyHostToDevice, stream));
        dim3 grid(rows*8/threads, count);
        if (type == IQ4) vramlift_iq4xs<<<grid,threads,0,stream>>>(batch);
        else if (type == Q4) vramlift_q4k<<<grid,threads,0,stream>>>(batch);
        else vramlift_q5k<<<grid,threads,0,stream>>>(batch);
        require(cudaGetLastError());
        require(cudaMemcpyAsync(stage, output, count*rows*sizeof(float), cudaMemcpyDeviceToHost, stream));
        require(cudaStreamSynchronize(stream));
        return reinterpret_cast<const float*>(stage);
    }

    ~CudaDevice() override {
        if (active == this) active = nullptr;
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        if (share && bound) {
            try {
                tally();
                Tag fetched = 0;
                require(cudaMemcpy(&fetched,moved,sizeof(Tag),cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "vramlift-shared: routes=%llu native=%llu spills=%llu fetched=%llu installed=%llu mapped=%zu staging_reads=%llu\n",
                    (Tag)pool->routes,(Tag)pool->native,(Tag)pool->spills,fetched,pushes,eligible,
                    pushes*full_bytes*2);
            } catch (...) {
                std::fprintf(stderr,"vramlift-shared: incomplete\n");
            }
        }
        if (stream) cudaStreamDestroy(stream);
        if (shadow) cudaFreeHost(shadow);
        if (frames) cudaFreeHost(frames);
        if (stage) cudaFreeHost(stage);
        if (arena) cudaFree(arena);
        if (previous != device) cudaSetDevice(previous);
    }
};
} // namespace

void graph_layer(int layer, const float* x, const int32_t* ids, void* stream) {
    if (active) active->capture(layer,x,ids,static_cast<cudaStream_t>(stream));
}

void graph_begin(int tokens) {
    if (active) active->begin(tokens);
}

// Check a mixed plan with non-identity route order and both native groups
// and restored groups before loading a user model. No model data is used.
void check_spill() {
    // Construct the actual shared backend, including the lookup tables,
    // before claiming that mapped slot restoration is operational.
    {
        auto probe = make_device(size_t(2912)<<20,true);
        probe->enable_full();
        if (!probe->attach() || !graph_sharing() || probe->capacity() != 1792*full_bytes)
            throw std::runtime_error("shared workspace initialization failed");
        std::fprintf(stderr,"vramlift-test: shared workspace PASS slots=1792 bytes=%zu\n",
                     reserved+directory_bytes+sizeof(Tag));
    }
    struct Raw {
        Byte* host = nullptr;
        Byte* device = nullptr;
        ~Raw() {
            if (device) cudaFree(device);
            if (host) cudaFreeHost(host);
        }
    } raw;
    struct Plan {
        int32_t ids[8], count[4], start[9], dst[8];
        Tag ptr[8], moved, locations[256];
    } p{};
    constexpr size_t data_bytes = full_bytes*8;
    require(cudaHostAlloc(reinterpret_cast<void**>(&raw.host),full_bytes*2,cudaHostAllocMapped));
    require(cudaMalloc(reinterpret_cast<void**>(&raw.device),data_bytes+sizeof(Plan)));
    Byte* alias = nullptr;
    require(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias),raw.host,0));
    for (size_t i = 0; i < full_bytes*2; ++i) raw.host[i] = Byte((i*17u) ^ (i>>13));
    p.count[0] = 4;
    for (int i = 0; i < 8; ++i) {
        p.ptr[i] = i+1;
        p.start[i] = i;
        p.ids[i] = 251-i;
        p.dst[i] = 7-i;
    }
    p.locations[244] = reinterpret_cast<Tag>(alias+full_bytes);
    p.locations[247] = reinterpret_cast<Tag>(alias);
    auto* plan = reinterpret_cast<Plan*>(raw.device+data_bytes);
    require(cudaMemset(raw.device,0,data_bytes));
    require(cudaMemcpy(plan,&p,sizeof(p),cudaMemcpyHostToDevice));
    fetch_loaned<<<dim3(48,8),256>>>(plan->locations,plan->ids,plan->count,plan->start,
        plan->dst,plan->ptr,raw.device,&plan->moved);
    require(cudaGetLastError());
    require(cudaMemcpy(&p,plan,sizeof(p),cudaMemcpyDeviceToHost));
    if (p.moved != 2) throw std::runtime_error("native restore counter mismatch");
    std::vector<Byte> captured(full_bytes);
    for (int i = 0; i < 8; ++i) {
        const Byte* group = raw.device+size_t(i)*full_bytes;
        const bool fetched = i == 0 || i == 3;
        const Tag address = fetched ? reinterpret_cast<Tag>(group) : Tag(i+1);
        if (p.ptr[i] != address) throw std::runtime_error("native group address mismatch");
        require(cudaMemcpy(captured.data(),group,full_bytes,cudaMemcpyDeviceToHost));
        if (fetched) {
            if (std::memcmp(captured.data(),raw.host+(i ? 0 : full_bytes),full_bytes))
                throw std::runtime_error("native restore content mismatch");
        } else {
            for (auto value : captured) if (value) throw std::runtime_error("native restore overrun");
        }
    }
    std::fprintf(stderr,"vramlift-test: mapped slot restore PASS fetched=2 untouched=6\n");
}

bool graph_sharing() { return active && active->share; }

void graph_bind(const std::vector<LoanSlot>& slots) {
    if (graph_sharing()) active->bind(slots);
}

void graph_spill(int layer, const int32_t* ids, const int32_t* counts,
                 const int32_t* start, const int32_t* dst, const Tag* ptr,
                 uint8_t* stage, int nslots, void* stream) {
    if (!graph_sharing()) return;
    if (!stage || nslots < 8 || layer < 0 || layer >= graph_layers)
        throw std::runtime_error("no native staging space");
    if (layer == 0) active->seen = 0;
    if (active->seen != layer) throw std::runtime_error("expected sequential MoE layers");
    ++active->seen;
    fetch_loaned<<<dim3(48,8),256,0,static_cast<cudaStream_t>(stream)>>>(
        active->locations + layer*graph_experts,ids,counts,start,dst,
        const_cast<Tag*>(ptr),stage,active->moved);
}

std::unique_ptr<Device> make_device(size_t bytes, bool share) {
    auto dev = std::make_unique<CudaDevice>();
    dev->init(bytes,share);
    return dev;
}
} // namespace vramlift::q4
