// Lossless Muse GGUF super-block packing. A warp encodes 4 x 256 nibbles.
// Each nibble becomes sign, two saturated magnitude bits and a conditional suffix.
#pragma once
#include "combo_data.hpp"
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <algorithm>
namespace strata::glimmer::combo {
inline void safe(cudaError_t err){ if(err!=cudaSuccess)throw std::runtime_error(std::string("combo CUDA: ")+cudaGetErrorString(err)); }
template<class T> inline T* alloc(size_t n){T *ptr=nullptr;safe(cudaMalloc(&ptr,n*sizeof(T)));return ptr;}
__device__ __forceinline__ U incl(U k,int l){
    #pragma unroll
    for(int d=1;d<32;d*=2){
        U r=__shfl_up_sync(0xffffffff,k,d);if(l>=d)k+=r;
    }
    return k;
}
__device__ __forceinline__ U mask(U n){return n==32?~0u:((1u<<n)-1u);}
__device__ __forceinline__ void putbits(U *p,U off,U v,int len){
    if(!len||!v)return;
    int j=off/32,s=off%32;
    atomicOr(p+j,v<<s);
    if(s+len>32)atomicOr(p+j+1,v>>(32-s));
}
__device__ __forceinline__ U getbits(const U *p,U off){
    const U i=off>>5;
    return __funnelshift_r(p[i],p[i+1],off&31);
}
__device__ __forceinline__ uint4 header(U d,U m){
    return make_uint4(d,0x01010101u,0x01010101u*(m|((m>>4)<<6)),0x01010101u*(1|((m&15)<<4)));
}
__global__ void pack5(const B *in,B* out,int n,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*8)return;
    int b=i/8,l=i&7;
    auto* v=(const uint4*)in+b*9;
    ((uint4*)out)[i]=v[1+l];
    if(!l){
        uint4 x=v[0];U m=x.z&63U;uint4 h=header(x.x,m);
        if(h.y!=x.y||h.z!=x.z||h.w!=x.w)atomicAdd(err,1);
        ((U*)(out+n*128))[b]=x.x;
        out[n*132+b]=B(m);
    }
}
__global__ void expand5(const B *in,B* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*8)return;
    int b=i/8,l=i&7;
    uint4 *v=(uint4*)out+b*9;
    v[1+l]=((const uint4*)in)[i];
    if(!l)v[0]=header(((const U*)(in+n*128))[b],in[n*132+b]);
}
__global__ void encode4(const B* in,U* dst,int nt,U* cursor,int* err){
    int i=blockIdx.x*blockDim.x+threadIdx.x,t=i/32,l=i&31;
    if(t>=nt)return;
    const int b=i/8;
    const uint4* v=(const uint4*)in+9*b;
    U m=0;
    if((l&7)==0){
        uint4 h=v[0];m=h.z&63U;
        uint4 ref=header(h.x,m);
        if(h.y!=ref.y||h.z!=ref.z||h.w!=ref.w)atomicAdd(err,1);
        dst[b]=h.x;
    }
    U m1=__shfl_sync(~0u,m,8),m2=__shfl_sync(~0u,m,16),m3=__shfl_sync(~0u,m,24);
    if(!l)dst[4*nt+t]=m|(m1<<8)|(m2<<16)|(m3<<24);
    uint4 data=v[1+(l&7)];U a=0,c=0,s=0,e=0,x=0,y=0;int ct=0,et=0;
    U words[4]={data.x,data.y,data.z,data.w};
    #pragma unroll
    for(int j=0;j<32;j++){
        U q=(words[j/8]>>(4*(j&7)))&15;
        U sg=q>>3;U mag=sg?(q&7):(7-q);U sat=min(3u,mag);
        s|=sg<<j;a|=(sat&1)<<j;c|=(sat>>1)<<j;
        if(mag>=3){e|=U(mag>=4)<<ct;++ct;}
        if(mag>=4){x|=(mag&1)<<et;y|=((mag>>1)&1)<<et;++et;}
    }
    U* head=dst+6*nt+t*96;head[l]=a;head[32+l]=c;head[64+l]=s;
    U dc=U(ct)+(U(et)<<16);
    U scan=incl(dc,l),sum=__shfl_sync(~0u,scan,31);
    U first=scan-dc,tot1=sum&65535,tot2=sum>>16,off=0;
    if(!l){off=atomicAdd(cursor,(tot1+2*tot2+31)/32);dst[5*nt+t]=off;}
    off=__shfl_sync(~0u,off,0);
    U* tail=dst+102*nt+off;
    putbits(tail,first&65535,e,ct);
    putbits(tail,tot1+(first>>16),x,et);
    putbits(tail,tot1+tot2+(first>>16),y,et);
}
__device__ __forceinline__ U dep(U v,U m,const B* __restrict__ lut){
    U r=0;
    #pragma unroll
    for(int i=0;i<4;i++){
       U key=(m>>(8*i))&255;U pos=__popc(m&((1u<<(8*i))-1));
       r|=U(__ldg(lut+((key<<8)|((v>>pos)&255))))<<(8*i);
    }
    return r;
}
__device__ __forceinline__ U stretch(U v){
    v&=255;
    v=(v|(v<<12))&0x000f000f;
    v=(v|(v<<6))&0x03030303;
    return (v|(v<<3))&0x11111111;
}
__device__ __forceinline__ U interleave(U a,U c,U h,U s){
    return (stretch(a)|(stretch(c)<<1)|(stretch(h)<<2)|(stretch(s)<<3));
}
__global__ void decode4(const U* __restrict__ src,B* __restrict__ out,int nt,const B* __restrict__ lut){
    int i=blockIdx.x*blockDim.x+threadIdx.x,t=i/32,l=i&31;
    if(t>=nt)return;
    int b=i/8;
    auto *v=(uint4*)out+9*b;
    if(!(l&7))v[0]=header(src[b],(src[nt*4+t]>>(l&24))&63);
    const U* head=src+6*nt+t*96;
    U a=head[l],c=head[32+l],s=head[64+l],tag=a&c;
    const U* tail=src+102*nt+src[5*nt+t];
    U n=__popc(tag),end=incl(n,l),total=__shfl_sync(~0u,end,31);
    U ext=getbits(tail,end-n)&mask(n);
    U k=__popc(ext),end2=incl(k,l),tot2=__shfl_sync(~0u,end2,31);
    U m=dep(ext,tag,lut);
    U x=getbits(tail,total+end2-k);
    U y=getbits(tail,total+tot2+end2-k);
    a=(a^m)^dep(x,m,lut)^~s;c=(c^m)^dep(y,m,lut)^~s;
    U h=m^~s;
    v[1+(l&7)]=make_uint4(interleave(a,c,h,s),interleave(a>>8,c>>8,h>>8,s>>8),
                              interleave(a>>16,c>>16,h>>16,s>>16),interleave(a>>24,c>>24,h>>24,s>>24));
}
__global__ void bytecompare(const U* a,const U* b,int n,int* err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&a[i]!=b[i])atomicAdd(err,1);
}
inline void init_lut(Plan& p){
    B lut[65536];
    for(int m=0;m<256;m++)for(int v=0;v<256;v++){
        int z=0,k=0;
        for(int b=0;b<8;b++)if(m&(1<<b)){z|=((v>>k)&1)<<b;++k;}
        lut[256*m+v]=B(z);
    }
    p.d_lut=alloc<B>(65536);
    safe(cudaMemcpy(p.d_lut,lut,65536,cudaMemcpyHostToDevice));
    p.errors=alloc<int>(1);safe(cudaMemset(p.errors,0,4));
}
inline void expand_device(const Packed &x,void* dst,const Plan& p,cudaStream_t stream){
    int n=x.blocks;
    if(x.codec==1)expand5<<<(n*8+255)/256,256,0,stream>>>(x.ptr,(B*)dst,n);
    else decode4<<<(n*8+255)/256,256,0,stream>>>((U*)x.ptr,(B*)dst,n/4,p.d_lut);
    safe(cudaGetLastError());
}
inline Packed encode_device(Plan &p,const B *input,int n,int codec,bool verify){
    if(n%4)throw std::runtime_error("unexpected FFN super-block count");
    Packed x;x.blocks=n;x.codec=codec;
    if(codec==1){
        x.bytes=133*n;x.ptr=alloc<B>(x.bytes);
        pack5<<<(n*8+255)/256,256>>>(input,x.ptr,n,p.errors);
    }else{
        int nt=n/4,capacity=(102+96)*nt+4;
        U *mem=(U*)p.scratch;
        if(!mem)throw std::runtime_error("compression scratch not allocated");
        safe(cudaMemset(mem+102*nt,0,(capacity-102*nt)*4));
        U *cursor=mem+capacity-1;
        encode4<<<(n*8+255)/256,256>>>(input,mem,nt,cursor,p.errors);
        U words=0;safe(cudaMemcpy(&words,cursor,4,cudaMemcpyDeviceToHost));
        if(words>96*nt)throw std::runtime_error("bad suffix length");
        x.bytes=(102*nt+words+2)*4;
        x.ptr=alloc<B>(x.bytes);
        safe(cudaMemcpy(x.ptr,mem,x.bytes,cudaMemcpyDeviceToDevice));
    }
    if(verify){
        expand_device(x,p.scratch,p,0);
        bytecompare<<<(36*n+255)/256,256>>>((const U*)input,(const U*)p.scratch,36*n,p.errors);
    }
    safe(cudaGetLastError());
    return x;
}
}
