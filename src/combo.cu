// Repack the existing GPU FFNs on the T4. Use the recovered storage for the
// original CPU slice's gate/up rows, retaining the CPU Q8_K activation rule and
// per-super-block FP32 operation order. No draft, lookahead or token batching.
#include "glimmer_model.hpp"
#include "lossless.cuh"
#include <vector>
#include <chrono>
#include <cstdlib>
#include <cstring>
namespace strata::glimmer::combo {
static int option(const char* name,int fallback){
    if(const char* v=std::getenv(name))return std::atoi(v);return fallback;
}
static double mib(double x){return x/(1u<<20);}
static void report_mem(const char* label){
    size_t a=0,b=0;safe(cudaMemGetInfo(&a,&b));
    std::fprintf(stderr,"[combo] %s free %.1f MiB total %.1f MiB\n",label,mib(a),mib(b));
}
__device__ __forceinline__ int dot32(uint4 q,const int8_t* x){
    const uint4 a=*(const uint4*)x,b=*(const uint4*)(x+32);
    constexpr U m=0x0f0f0f0fu;int t=0;
    t=__dp4a(int(q.x&m),int(a.x),t);t=__dp4a(int(q.y&m),int(a.y),t);
    t=__dp4a(int(q.z&m),int(a.z),t);t=__dp4a(int(q.w&m),int(a.w),t);
    t=__dp4a(int((q.x>>4)&m),int(b.x),t);t=__dp4a(int((q.y>>4)&m),int(b.y),t);
    t=__dp4a(int((q.z>>4)&m),int(b.z),t);t=__dp4a(int((q.w>>4)&m),int(b.w),t);
    return t;
}
__global__ void cpu_gu(const B* __restrict__ gate,const B* __restrict__ up,
                       const ActQ8_KBlock* __restrict__ a,float* __restrict__ out,int n){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,wr=tid/32,l=tid&31;
    if(wr>=2*n)return;
    int row=wr<n?wr:wr-n;
    const B* src=wr<n?gate:up;
    const U* dm=(const U*)(src+128*n*26);
    const B* m=src+132*n*26;
    int q=l&7;
    float sum=0;
    #pragma unroll 1
    for(int j=0;j<26;j+=4){
        int b=j+(l>>3);
        int dot=0,sm=0;U h=0,minv=0;float scale=0;
        if(b<26){
            int id=row*26+b;
            uint4 data=((const uint4*)src)[id*8+q];
            const ActQ8_KBlock& ab=a[b];
            dot=dot32(data,ab.qs+64*(q/2)+16*(q&1));
            sm=int(ab.bsums[2*q])+ab.bsums[2*q+1];
            if(!q){h=dm[id];minv=m[id];scale=ab.d;}
        }
        #pragma unroll
        for(int k=4;k;k>>=1){
            dot+=__shfl_xor_sync(~0u,dot,k);
            sm+=__shfl_xor_sync(~0u,sm,k);
        }
        float d=__half2float(__ushort_as_half(h&65535));
        float z=__half2float(__ushort_as_half(h>>16));
        float term=__fmul_rn(scale,__fsub_rn(__fmul_rn(d,float(dot)),__fmul_rn(z,float(sm*int(minv)))));
        #pragma unroll
        for(int s=0;s<4;s++){
            float t=__shfl_sync(~0u,term,s*8);
            if(j+s<26)sum=__fadd_rn(sum,t);
        }
    }
    if(!l)out[wr]=sum;
}
static void gpu_rows(Plan& p,const B* input,Packed& dst,int rows){
    int n=rows*26;
    safe(cudaMemcpy(p.stage,input,size_t(n)*144,cudaMemcpyHostToDevice));
    dst=encode_device(p,p.stage,n,1,p.hard);
    p.movecost+=dst.bytes;
}
static void ensure_valid(Plan& p){
    int failed=0;safe(cudaMemcpy(&failed,p.errors,4,cudaMemcpyDeviceToHost));
    if(failed)throw std::runtime_error("compact GPU verification failed: "+std::to_string(failed));
}
void State::setup(GlimmerModelData& model,int slots){
    int mode=option("STRATA_COMBO",0);
    if(!mode)return;
    if(slots!=1||model.num_gpus!=1||model.cfg.n_layers!=52||model.cfg.n_embd!=6656||model.cfg.n_ff!=19968)
        throw std::runtime_error("combo experiment requires solo Muse-Glimmer");
    cudaDeviceProp prop{};safe(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=7||prop.minor!=5)throw std::runtime_error("T4 test build only");
    auto start=std::chrono::steady_clock::now();
    enabled=true;p=new Plan();auto& pl=*p;
    pl.mode=mode;
    pl.pack=option("STRATA_CODEC",mode>=2?2:0);
    pl.move=option("STRATA_MOVE",mode>=2?658:0);
    pl.ck=option("STRATA_CHECK",0);check=pl.ck>0;
    pl.hard=option("STRATA_ROUNDTRIP",1);
    pl.numlayers=option("STRATA_PACK_LAYERS",52);
    if(pl.pack<0||pl.pack>2||pl.move<0||pl.move>4056)throw std::runtime_error("invalid configuration");
    if(const char* trace=std::getenv("STRATA_TRACE")){
        pl.fp=std::fopen(trace,"w");if(!pl.fp)throw std::runtime_error("cannot open trace");
        std::fprintf(pl.fp,"step,layer,host_width,gpu_rows,x_active,mid_active,gu_bytes,down_bytes,total_bytes\n");
    }
    std::fprintf(stderr,"[combo] mode=%d codec=%d requested_move=%d check=%d verify_pack=%d\n",mode,pl.pack,pl.move,pl.ck,pl.hard);
    report_mem("before");
    init_lut(pl);
    const int capn=6656*78;
    if(pl.pack||pl.move)pl.scratch=alloc<B>(capn*200);
    int groups=0;
    for(int l=0;l<52;l++){
        auto& lw=model.layers[l];auto& x=pl.layer[l];
        auto& hf=lw.host_ffn;
        if(hf.active()){
            if(hf.gate_qtype!=12||hf.up_qtype!=12||hf.down_qtype!=12)throw std::runtime_error("requires Q4_K host panels");
            x.cpu_ff=hf.cpu_ff;cpu[l]=true;
            groups+=hf.n_cpu_groups;
            x.original=hf.gate.size()+hf.up.size()+hf.down.size();
            if(pl.first<0)pl.first=l;
        }
        int nf=19968-x.cpu_ff;
        x.gpu_ff=nf;
        if(!pl.pack||!nf||l>=pl.numlayers)continue;
        auto &g=lw.wffn_gate,&u=lw.wffn_up,&d=lw.wffn_down;
        if(g.n_out!=nf||d.n_in!=nf||u.n_out!=nf)throw std::runtime_error("unexpected panel width");
        int j=0;
        for(auto* t:{&g,&u,&d}){
            if(t->qtype!=12||!t->owns_mem||t->packed||t->sm86_tiled_kind||t->nvfp4_prepacked||t->bytes!=(size_t(nf)*26*144))
                throw std::runtime_error("compact GPU format requires raw Q4_K");
            Packed &mat=x.gpu[j++];
            mat=encode_device(pl,(const B*)t->d_ptr,nf*26,pl.pack,pl.hard);
            pl.orig+=t->bytes;pl.retained+=mat.bytes;
            model.replace_gpu_alloc(0,t->d_ptr,mat.ptr,t->bytes,mat.bytes);
            t->d_ptr=mat.ptr;
            pl.largest=std::max(pl.largest,t->bytes);
            t->bytes=mat.bytes;
        }
        packed[l]=true;
    }
    if(pl.move>groups)throw std::runtime_error("promotion count exceeds original host split");
    if(pl.pack||pl.move){
        size_t piece=std::max(pl.largest,size_t(capn)*144);
        pl.capacity=pl.pack?piece*3:piece;
        pl.stage=alloc<B>(pl.capacity);
        pl.d_act=alloc<ActQ8_KBlock>(26);
        pl.d_gu=alloc<float>(2*19968);
        safe(cudaMallocHost(&pl.h_gu,2*19968*sizeof(float)));
    }
    report_mem("after_pack");
    std::fprintf(stderr,"[combo] raw_gpu=%llu packed_gpu=%llu scratch=%zu saved_MiB=%.2f\n",
        pl.orig,pl.retained,pl.capacity,mib(pl.orig-pl.retained));
    int left=pl.move;
    // Prioritize complete CPU layers. The CPU still owns activation quantization and the down projection.
    for(int l=51;l>=0;l--){
        auto& lw=model.layers[l];auto& x=pl.layer[l];const auto& h=lw.host_ffn;
        if(!h.active())continue;
        x.gu_cpu.resize(size_t(h.cpu_ff)*2);
        x.moved=std::min(left*256,h.cpu_ff);left-=x.moved/256;
        if(x.moved){
            gpu_rows(pl,h.gate.data(),x.gu[0],x.moved);gpu_rows(pl,h.up.data(),x.gu[1],x.moved);
        }
        x.column=option("STRATA_COL_D",mode==1||mode==3);
        x.col_gu=option("STRATA_COL_GU",mode==1||mode==3);
        x.compact_cpu=option("STRATA_CPU5",1);
        if(x.column)init_columns(x.down,h.down.data(),6656,x.cpu_ff/256);
        else if(x.compact_cpu)init_rows(x.down,h.down.data(),6656,x.cpu_ff/256);
        if(x.cpu_ff>x.moved){
            int n=x.cpu_ff-x.moved;size_t off=size_t(x.moved)*26*144;
            if(x.col_gu){
                init_columns(x.gate,h.gate.data()+off,n,26);
                init_columns(x.up,h.up.data()+off,n,26);
            }else if(x.compact_cpu){
                init_rows(x.gate,h.gate.data()+off,n,26);
                init_rows(x.up,h.up.data()+off,n,26);
            }
        }
    }
    ensure_valid(pl);
    if(pl.scratch){safe(cudaFree(pl.scratch));pl.scratch=nullptr;}
    std::fprintf(stderr,"[combo] source_groups=%d moved_gu=%d promoted_gpu_bytes=%llu verified_bad=0 setup=%.3fs\n",groups,pl.move-left,pl.movecost,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    report_mem("after_setup");
}
void State::ready(){if(enabled)report_mem("ready");}
void State::expand(int l,const GlimmerLayerWeights& a,GlimmerLayerWeights& t,cudaStream_t st){
    auto& v=p->layer[l];
    t.wffn_gate=a.wffn_gate;t.wffn_up=a.wffn_up;t.wffn_down=a.wffn_down;
    int j=0;size_t used=0;
    for(auto* m:{&t.wffn_gate,&t.wffn_up,&t.wffn_down}){
        const auto& x=v.gpu[j++];
        m->d_ptr=p->stage+used;m->bytes=size_t(144)*x.blocks;m->owns_mem=false;used+=m->bytes;
        if(used>p->capacity)throw std::runtime_error("scratch capacity");
        expand_device(x,m->d_ptr,*p,st);
    }
}
void State::before(int l,CpuFfnSliceParams& a,cudaStream_t stream){
    auto& x=p->layer[l];
    if(x.moved){
        safe(cudaMemcpyAsync(p->d_act,a.x_act->q8k.data(),26*sizeof(ActQ8_KBlock),cudaMemcpyHostToDevice,stream));
        cpu_gu<<<(2*x.moved+3)/4,128,0,stream>>>(x.gu[0].ptr,x.gu[1].ptr,p->d_act,p->d_gu,x.moved);
        safe(cudaGetLastError());
        safe(cudaMemcpyAsync(p->h_gu,p->d_gu,sizeof(float)*2*x.moved,cudaMemcpyDeviceToHost,stream));
        safe(cudaStreamSynchronize(stream));
    }
}
void State::decode(int,void*,void*,float*,cudaStream_t){throw std::runtime_error("no direct kernel selected");}
void State::verify_gpu(int,const float*,cudaStream_t){}
void State::finish(){
    if(!enabled||!p)return;
    int cnt=0;double used=0,orig=0,skip=0;
    for(int l=0;l<52;l++){
        auto& x=p->layer[l];
        if(x.count){
            std::fprintf(stderr,"[combo] layer %d steps %d move %d width %d nx %.5f na %.5f bytes %.1f\n",l,x.count,x.moved,x.cpu_ff,
                         double(x.nzx)/x.count/6656.,double(x.nza)/x.count/x.cpu_ff,double(x.used)/x.count);
            used+=double(x.used)/x.count;orig+=x.original;skip+=double(x.skip)/x.count;cnt=x.count;
        }
        for(auto &k:x.gu)if(k.ptr)cudaFree(k.ptr);
    }
    if(p->fp)std::fclose(p->fp);
    if(cnt)std::fprintf(stderr,"[combo] steps=%d original=%.0f read=%.3f skip=%.3f fraction=%.7f check_per_layer=%d\n",
                      cnt,orig,used,skip,used/orig,p->ck);
    cudaFree(p->stage);cudaFree(p->scratch);cudaFree(p->errors);cudaFree(p->d_lut);
    cudaFree(p->d_act);cudaFree(p->d_gu);cudaFree(p->d_out);if(p->h_gu)cudaFreeHost(p->h_gu);
    delete p;p=nullptr;enabled=false;
}
State::~State(){finish();}
}
