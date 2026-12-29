#include "lossless.cuh"
#include <iostream>
#include <vector>
#include <fstream>
#include <random>
#include <chrono>
using namespace strata::glimmer::combo;
int main(){
    auto st=std::chrono::steady_clock::now();
    Plan p;init_lut(p);
    int n=6656*78;
    int bytes=n*144;
    auto *src=alloc<B>(bytes);
    p.scratch=alloc<B>(n*200);
    auto *out=alloc<B>(bytes);
    std::ifstream file("muse.gguf",std::ios::binary);
    std::ifstream meta("meta.in");
    std::string name;size_t off;int b;
    while(meta>>name>>off>>b)if(name=="blk.0.ffn_gate.weight")break;
    if(b!=n)return 2;
    std::vector<B> dat(bytes);file.seekg(off);file.read((char*)dat.data(),bytes);
    if(!file)return 3;
    for(int pat=0;pat<4;pat++){
        if(pat>=1){
            for(int i=0;i<n;i++)for(int j=0;j<128;j++)dat[144*i+16+j]=pat==1?0x87:pat==2?0xf0:(i*17+j*13)&255;
        }
        safe(cudaMemcpy(src,dat.data(),bytes,cudaMemcpyHostToDevice));
        for(int codec:{1,2}){
            Packed x=encode_device(p,src,n,codec,true);
            safe(cudaDeviceSynchronize());
            int err;safe(cudaMemcpy(&err,p.errors,4,cudaMemcpyDeviceToHost));
            std::cout<<"pat="<<pat<<" codec="<<codec<<" bytes/block="<<double(x.bytes)/n<<" mismatch="<<err<<std::endl;
            if(err)return 4;
            if(!pat){
                cudaEvent_t e1,e2;safe(cudaEventCreate(&e1));safe(cudaEventCreate(&e2));
                for(int pass=0;pass<2;++pass){
                    safe(cudaEventRecord(e1));
                    for(int j=0;j<30;j++)expand_device(x,out,p,0);
                    safe(cudaEventRecord(e2));safe(cudaEventSynchronize(e2));float ms=0;safe(cudaEventElapsedTime(&ms,e1,e2));
                    std::cout<<"  ms="<<ms/30<<" GB/s output="<<bytes*30./ms/1e6<<std::endl;
                }
                safe(cudaEventDestroy(e1));safe(cudaEventDestroy(e2));
            }
            safe(cudaFree(x.ptr));
        }
    }
    std::cout<<"PASS in "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-st).count()<<"s"<<std::endl;
}
