// Host part of the reversible Muse Q4_K experiment. No change to CPU rounding or group boundaries.
#include "combo_data.hpp"
#include <immintrin.h>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cassert>
namespace strata::glimmer::combo {
static void init_dm(CpuD& d,const B *src,int n,int blocks,bool cols){
    if (!blocks || !n) return;
    if(n%128)throw std::runtime_error("CPU tile must contain a whole number of 128-row tiles");
    d.rows=n;d.groups=blocks;d.data.resize(size_t(n)*blocks*128);
    d.dm.resize(size_t(n)*blocks);d.m.resize(size_t(n)*blocks);
    for(int r=0;r<n;r++) for(int b=0;b<blocks;b++){
        const B* p=src+144ull*(size_t(r)*blocks+b);
        int id=cols?b*n+r:r*blocks+b;
        std::memcpy(&d.dm[id],p,4);
        unsigned v=p[8]&63;d.m[id]=v;
        unsigned s[3];std::memcpy(s,p+4,12);
        if(s[0]!=0x01010101u || s[1]!=(v|((v>>4)<<6))*0x01010101u || s[2]!=(1|((v&15)<<4))*0x01010101u)
            throw std::runtime_error("not a supported Muse Q4_K super-block");
        if(!cols)std::memcpy(&d.data[128ull*id],p+16,128);
    }
}
void init_rows(CpuD& d,const B *src,int n,int b){init_dm(d,src,n,b,false);}
void init_columns(CpuD& d,const B *src,int n,int blocks){
    if(!n)return;
    init_dm(d,src,n,blocks,true);
    // Group-major tiles. Each activated column reads one aligned 64-byte line per 128 output rows.
    // Physical output order accommodates the lane-local AVX2 unpack of pairs below.
    d.data.resize(size_t(n)*blocks*128+64);
    size_t pad=(-reinterpret_cast<uintptr_t>(d.data.data()))&63;
    B *dst=d.data.data()+pad;
    for(int b=0;b<blocks;b++) for(int r=0;r<n;r+=128){
        B *tile=dst+size_t(b*n+r)*128;
        for(int u=0;u<64;++u){
            int lane=(u/32)*64+(u%16)/8*16+((u%32)/16)*8+(u%8);
            const B *p=src+144ull*(size_t(r+lane)*blocks+b)+16;
            const B *q=p+144ull*32*blocks;
            for(int pair=0;pair<4;pair++){
                for(int j=0;j<32;j++){
                    unsigned a=p[pair*32+j],z=q[pair*32+j];
                    tile[(64*pair+j)*64+u]=(a&15)|(z<<4);
                    tile[(64*pair+j+32)*64+u]=(a>>4)|(z&0xf0);
                }
            }
        }
    }
}
inline float getd(U v){return _cvtsh_ss(static_cast<unsigned short>(v));}
inline int sum8(__m256i t){
    __m128i a=_mm_add_epi32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
    a=_mm_add_epi32(a,_mm_srli_si128(a,8));a=_mm_add_epi32(a,_mm_srli_si128(a,4));
    return _mm_cvtsi128_si32(a);
}
static void rows(const CpuD& w,const ActQ8_KBlock* x,float* out,int r0,int r1){
    const __m256i mask=_mm256_set1_epi8(15),one=_mm256_set1_epi16(1);
    int ss[80];
    for(int b=0;b<w.groups;++b){
        int s=0;for(int t=0;t<16;++t)s+=x[b].bsums[t];ss[b]=s;
    }
    for(int r=r0;r<r1;++r){
        float acc=0;
        for(int b=0;b<w.groups;++b){
            int id=r*w.groups+b;const B *p=w.data.data()+id*128;
            __m256i total=_mm256_setzero_si256();
            #pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto a=_mm256_loadu_si256((const __m256i*)(p+32*j));
                auto q0=_mm256_load_si256((const __m256i*)(x[b].qs+64*j));
                auto q1=_mm256_load_si256((const __m256i*)(x[b].qs+64*j+32));
                auto u=_mm256_maddubs_epi16(_mm256_and_si256(a,mask),q0);
                auto v=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(a,4),mask),q1);
                total=_mm256_add_epi32(total,_mm256_madd_epi16(_mm256_add_epi16(u,v),one));
            }
            U dm=w.dm[id];int mi=w.m[id]*ss[b];
            acc+=x[b].d*(getd(dm)*float(sum8(total))-getd(dm>>16)*float(mi));
        }
        out[r]=acc;
    }
}
// Pair nonzero columns. A segment is split before any int16 accumulator could overflow.
struct Pair {int j,k;short scales;};
struct Segments {
    Pair pairs[256];int ends[40],n=0,slen=0,sx=0;
    void build(const int8_t* x){
        int pending=-1,pos=0,neg=0;
        n=slen=sx=0;
        for(int j=0;j<256;++j){
            int a=x[j];if(!a)continue;
            sx+=a;
            if(pos+std::max(0,a)>2184||neg-std::min(0,a)>2184){
                if(pending>=0)pairs[n++]={pending,pending,short(B(x[pending]))};
                ends[slen++]=n;pending=-1;pos=neg=0;
            }
            pos+=std::max(0,a);neg-=std::min(0,a);
            if(pending<0)pending=j;
            else{pairs[n++]={pending,j,short(unsigned(B(x[pending]))|(unsigned(B(a))<<8))};pending=-1;}
        }
        if(pending>=0)pairs[n++]={pending,pending,short(B(x[pending]))};
        if(n)ends[slen++]=n;
    }
};
static inline void append16(int* dst,__m256i v,int k,bool add){
    __m256i a=_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
    __m256i b=_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v,1));
    auto d=(__m256i*)(dst+k);
    if(add){a=_mm256_add_epi32(a,d[0]);b=_mm256_add_epi32(b,d[1]);}
    d[0]=a;d[1]=b;
}
static inline void tile128(const B* p,const Segments& s,int* dst){
    const __m256i mask=_mm256_set1_epi8(15);
    int a0=0;
    for(int t=0;t<s.slen;t++){
        __m256i y[8];
        for(int q=0;q<8;q++)y[q]=_mm256_setzero_si256();
        for(int a=a0;a<s.ends[t];++a){
            const Pair& v=s.pairs[a];
            const __m256i vq=_mm256_set1_epi16(v.scales);
            #pragma GCC unroll 2
            for(int k=0;k<2;k++){
                auto w0=_mm256_load_si256((const __m256i*)(p+v.j*64+32*k));
                auto w1=_mm256_load_si256((const __m256i*)(p+v.k*64+32*k));
                auto lo=_mm256_unpacklo_epi8(w0,w1);
                auto hi=_mm256_unpackhi_epi8(w0,w1);
                y[k*4+0]=_mm256_add_epi16(y[k*4+0],_mm256_maddubs_epi16(_mm256_and_si256(lo,mask),vq));
                y[k*4+1]=_mm256_add_epi16(y[k*4+1],_mm256_maddubs_epi16(_mm256_and_si256(hi,mask),vq));
                y[k*4+2]=_mm256_add_epi16(y[k*4+2],_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(lo,4),mask),vq));
                y[k*4+3]=_mm256_add_epi16(y[k*4+3],_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(hi,4),mask),vq));
            }
        }
        for(int q=0;q<8;q++)append16(dst,y[q],q*16,t>0);
        a0=s.ends[t];
    }
}
static void columns(const CpuD& w,const ActQ8_KBlock* x,float* out,int wid,int nw){
    int n=w.rows, r0=(n/256*wid/nw)*256,r1=(n/256*(wid+1)/nw)*256;
    const B* data=w.data.data()+((-reinterpret_cast<uintptr_t>(w.data.data()))&63);
    std::fill(out+r0,out+r1,0.f);
    for(int b=0;b<w.groups;b++){
        Segments s;s.build(x[b].qs);if(!s.n)continue;
        __m256 ad=_mm256_set1_ps(x[b].d);
        __m256i sm=_mm256_set1_epi32(s.sx);
        for(int r=r0;r<r1;r+=128){
            alignas(32) int dot[128];int id=b*n+r;
            tile128(data+size_t(id)*128,s,dot);
            for(int j=0;j<128;j+=8){
                auto dm=_mm256_loadu_si256((const __m256i*)(w.dm.data()+id+j));
                auto lm=_mm256_and_si256(dm,_mm256_set1_epi32(0xffff));
                auto mm=_mm256_srli_epi32(dm,16);
                auto pair=_mm256_permute4x64_epi64(_mm256_packus_epi32(lm,mm),0xd8);
                auto sc=_mm256_cvtph_ps(_mm256_castsi256_si128(pair));
                auto mn=_mm256_cvtph_ps(_mm256_extracti128_si256(pair,1));
                auto v=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(w.m.data()+id+j)));
                auto a=_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i*)(dot+j)));
                auto z=_mm256_cvtepi32_ps(_mm256_mullo_epi32(sm,v));
                auto y=_mm256_loadu_ps(out+r+j);
                auto term=_mm256_sub_ps(_mm256_mul_ps(sc,a),_mm256_mul_ps(mn,z));
                _mm256_storeu_ps(out+r+j,_mm256_add_ps(y,_mm256_mul_ps(ad,term)));
            }
        }
    }
}
// Specialized Q8_K activation path. Match the stock scalar SiLU and nearest-even quantization.
static int nonzero(const ActQ8_KBlock* x,int blocks){
    int n=0;
    for(int b=0;b<blocks;b++)for(int j=0;j<256;j++)n+=(x[b].qs[j]!=0);return n;
}
inline void act(const float* g,const float* u,float *mid,ActQ8_KBlock &q){
    float peak=0;
    for(int i=0;i<256;i++){
        const float a=g[i]/(1.0f+std::exp(-g[i]))*u[i];mid[i]=a;
        peak=std::max(peak,std::fabs(a));
    }
    float d=peak/127.f,inv=d>0?1.f/d:0;q.d=d;
    for(int i=0;i<16;i++){
        int sm=0;
        for(int j=0;j<16;j++){
            int k=16*i+j;
            int z=std::clamp((int)std::lrintf(mid[k]*inv),-127,127);q.qs[k]=int8_t(z);sm+=z;
        }
        q.bsums[i]=int16_t(sm);
    }
}
void State::worker(int layer,CpuFfnSliceParams& a,int wid,int nw){
    auto &x=p->layer[layer];int n=x.cpu_ff, h=a.n_embd;
    auto origX=a.x_act->q8k.data();
    float *g=x.gu_cpu.data(),*u=g+n;
    int rm=n-x.moved; int bot=(rm/256*wid/nw)*256,top=(rm/256*(wid+1)/nw)*256;
    if(rm){
        if(x.col_gu){
            columns(x.gate,origX,g+x.moved,wid,nw);
            columns(x.up,origX,u+x.moved,wid,nw);
        }else if(x.compact_cpu){
            rows(x.gate,origX,g+x.moved,bot,top);
            rows(x.up,origX,u+x.moved,bot,top);
        }else{
            int l=x.moved+bot,r=x.moved+top;
            cpu_ffn_dot_rows_tile(12,a.gate.data,a.gate.row_bytes,h,l,r,*a.x_act,0,1,g,n,a.simd_override);
            cpu_ffn_dot_rows_tile(12,a.up.data,a.up.row_bytes,h,l,r,*a.x_act,0,1,u,n,a.simd_override);
        }
        for(int j=x.moved+bot;j<x.moved+top;j+=256)
            act(g+j,u+j,a.act_mid+j,a.a_act->q8k[j/256]);
    }
    if(x.moved){
        int lo=(x.moved/256*wid/nw)*256,hi=(x.moved/256*(wid+1)/nw)*256;
        for(int j=lo;j<hi;j+=256)act(p->h_gu+j,p->h_gu+x.moved+j,a.act_mid+j,a.a_act->q8k[j/256]);
    }
    if(a.barrier_fn&&nw>1)a.barrier_fn(a.barrier_ctx,0);
    const auto* mid=a.a_act->q8k.data();
    int lo=h*wid/nw,hi=h*(wid+1)/nw;
    if(x.column)columns(x.down,mid,a.y_cpu,wid,nw);
    else if(x.compact_cpu)rows(x.down,mid,a.y_cpu,lo,hi);
    else cpu_ffn_dot_rows_tile(12,a.down.data,a.down.row_bytes,n,lo,hi,*a.a_act,0,1,a.y_cpu,h,a.simd_override);
}
void check_cpu(Plan& plan,Layer& x,int l,CpuFfnSliceParams& a){
    int n=x.cpu_ff,h=a.n_embd;float *g=x.gu_cpu.data(),*u=g+n;
    auto& ref=plan.reference;auto& tmp=plan.v_mid;
    ref.K=n;ref.T=1;ref.f32=nullptr;ref.has_q8k=true;ref.q8k.resize(n/256);
    tmp.resize(n+2*h+2*n);
    CpuFfnSliceParams c=a;
    c.act_mid=tmp.data();c.y_cpu=tmp.data()+n;c.a_act=&ref;c.barrier_fn=nullptr;c.barrier_ctx=nullptr;
    cpu_ffn_slice_worker(c,0,1);
    int diff=0;
    for(int j=0;j<n;j++)diff+=std::memcmp(&c.act_mid[j],&a.act_mid[j],4)!=0;
    for(int i=0;i<n/256;i++)diff+=std::memcmp(&a.a_act->q8k[i],&ref.q8k[i],292)!=0;
    for(int j=0;j<h;j++)diff+=std::memcmp(&a.y_cpu[j],&c.y_cpu[j],4)!=0;
    if(diff){std::fprintf(stderr,"[combo] validation failure l=%d n=%d differences=%d\n",l,n,diff);
        for(int j=0,k=0;j<h&&k<4;j++)if(a.y_cpu[j]!=c.y_cpu[j]){std::fprintf(stderr," at %d %.8g vs %.8g\n",j,a.y_cpu[j],c.y_cpu[j]);++k;}
        throw std::runtime_error("CPU partial did not reproduce Strata");}
}
void State::after(int l,CpuFfnSliceParams& a){
    auto& z=p->layer[l];
    if(check && z.count<p->ck)check_cpu(*p,z,l,a);
    int m=z.cpu_ff,rm=m-z.moved,h=a.n_embd,x=nonzero(a.x_act->q8k.data(),h/256),k=nonzero(a.a_act->q8k.data(),m/256);
    L gu=2ull*rm*((z.col_gu?x:h)/2ull+size_t(h/256)*(z.col_gu||z.compact_cpu?5:16));
    // For column matrices the half-byte count is exact across all rows, even when x is odd.
    if(z.col_gu)gu=1ull*rm*x+2ull*rm*(h/256)*5;
    L down=1ull*h*(z.column?k:m)/2+1ull*h*(m/256)*(z.column||z.compact_cpu?5:16);
    L total=gu+down;
    z.used+=total;z.nzx+=x;z.nza+=k;
    z.skip+=1ull*rm*(z.col_gu?h-x:0)+1ull*h*(z.column?m-k:0)/2;
    if(p->fp)std::fprintf(p->fp,"%d,%d,%d,%d,%d,%d,%llu,%llu,%llu\n",
              z.count,l,m,z.moved,x,k,gu,down,total);
    ++z.count;
}
}
