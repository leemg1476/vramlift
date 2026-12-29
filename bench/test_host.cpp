#include "combo_host.cpp"
#include <random>
using namespace strata::glimmer;
using namespace strata::glimmer::combo;
int main(){
 std::mt19937 gen(602);
 for(int n:{256,768})for(int b:{1,7,26,78}){
  CpuD a,c;
  std::vector<B> raw(144*n*b);
  for(int i=0;i<n*b;i++){
   B* q=&raw[i*144];U d=0x30003000+(gen()%1024)+((gen()%1024)<<16);
   U m=(gen()%32)*2+1;
   U meta[]={d,0x01010101u,(m|((m>>4)<<6))*0x01010101u,(1|((m&15)<<4))*0x01010101u};
   std::memcpy(q,meta,16);
   for(int j=0;j<128;j++)q[16+j]=gen()%256;
  }
  init_columns(a,raw.data(),n,b);init_rows(c,raw.data(),n,b);
  std::vector<ActQ8_KBlock> x(b);
  std::vector<float> y(n),z(n);
  for(int block:{0,1,2,3,4,5,6,7}){
   for(auto& item:x){
    item.d=1.0f/127;
    for(int j=0;j<16;j++){
      int s=0;
      for(int i=j*16;i<j*16+16;i++){
       int q=int(gen()%255)-127;
       if(block==1)q=127;
       if(block==2)q=-127;
       if(block==3)q=(i==35)?1:0;
       if(block==4)q=0;
       if(block==5 && gen()%3)q=0;
       if(block==6)q=(i&1)?127:-127;
       if(block==7)q=gen()%15-7;
       item.qs[i]=int8_t(q);s+=q;
      }
      item.bsums[j]=s;
    }
   }
   rows(c,x.data(),z.data(),0,n);
   for(int w=0;w<2;w++)columns(a,x.data(),y.data(),w,2);
   for(int r=0;r<n;r++){
    float acc=0;
    for(int k=0;k<b;k++){
     const B *p=raw.data()+(r*b+k)*144;
     int tot=0,sm=0;
     for(int j=0;j<256;++j){
       int a=x[k].qs[j];sm+=a;
       tot+=a*((p[16+32*(j/64)+(j&31)]>>((j&32)?4:0))&15);
     }
     U d;std::memcpy(&d,p,4);
     acc+=x[k].d*(getd(d)*float(tot)-getd(d>>16)*float((p[8]&63)*sm));
    }
    if(z[r]!=acc||y[r]!=acc){
      printf("FAIL n %d b %d block %d r %d scalar %.9g rows %.9g cols %.9g\n",n,b,block,r,acc,z[r],y[r]);return 2;
    }
   }
  }
 }
 puts("CPU host formats, AVX2 active columns, extreme integer data and rounding: PASS");
}
