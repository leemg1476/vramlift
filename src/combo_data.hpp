#pragma once
#include "combo.hpp"
#include <vector>
#include <cstdio>
namespace strata::glimmer::combo {
using B = unsigned char;
using U = unsigned;
using L = unsigned long long;
struct Packed {
    B *ptr=nullptr;
    int blocks=0, bytes=0, codec=0;
};
struct CpuD {
    std::vector<B> data;
    std::vector<U> dm;
    std::vector<B> m;
    std::vector<int> active;
    int groups=0, rows=0;
};
struct Layer {
    Packed gpu[3],gu[2];
    CpuD down, gate, up;
    int h=6656, gpu_ff=0, cpu_ff=0, moved=0;
    bool column=false, col_gu=false, compact_cpu=false;
    L original=0, gu_on_gpu=0, down_on_gpu=0;
    std::vector<float> gu_cpu;
    int count=0;
    double elapsed=0.;
    L used=0,skip=0,nzx=0,nza=0;
    size_t xzero=0,azero=0;
    double t0=0.;
};
struct Plan {
    Layer layer[52];
    int pack=0, move=0, mode=0, numlayers=52, full=0, ck=0;
    int *errors=nullptr;
    B *stage=nullptr,*scratch=nullptr,*d_lut=nullptr;
    size_t capacity=0,largest=0;
    float *d_gu=nullptr,*h_gu=nullptr,*d_out=nullptr;
    ActQ8_KBlock* d_act=nullptr;
    bool log=false,hard=false;
    std::vector<float> verify;
    std::vector<float> v_mid;
    CpuFfnActBuf reference;
    FILE* fp=nullptr;
    L orig=0,retained=0,movecost=0,extra=0,blocks=0;
    int step=0;
    int first=-1;
};
void init_columns(CpuD &d,const B *src,int n,int blocks);
void init_rows(CpuD &d,const B *src,int n,int blocks);
void check_cpu(Plan&,Layer&,int,CpuFfnSliceParams&);
}
