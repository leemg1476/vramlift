#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <iostream>
#include <set>
int main(){
 auto f=fopen("muse.gguf","rb");if(!f)return 2;
 std::vector<unsigned char> data(144*65536);
 std::string name; uint64_t off,n;
 uint64_t tot=0,bad=0,neg=0,noc=0;
 std::set<unsigned> mvall;
 while(std::cin>>name>>off>>n){
   std::set<unsigned> mv;
   uint64_t fails=0,signs=0,zeros=0;
   fseek(f,off,SEEK_SET);tot+=n;
   while(n){
    uint64_t cur=n>65536?65536:n;
    if(fread(data.data(),144,cur,f)!=cur)return 3;
    for(unsigned j=0;j<cur;j++){
      const unsigned char *q=data.data()+j*144;
      unsigned a,b,c;std::memcpy(&a,q+4,4);std::memcpy(&b,q+8,4);std::memcpy(&c,q+12,4);
      unsigned m=q[8]&63;
      if(a!=0x01010101u || b!=0x01010101u*(m|((m>>4)<<6)) || c!=0x01010101u*(1|((m&15)<<4))) ++fails;
      if((q[1]|q[3])&128)++signs;
      if((q[0]|q[1])==0 || (q[2]|q[3])==0)++zeros;
      mv.insert(m);
    }
    n-=cur;
   }
   std::cout<<name<<" "<<fails<<" "<<signs<<" "<<zeros<<" "<<mv.size()<<"\n";
   bad+=fails;neg+=signs;noc+=zeros;
   mvall.insert(mv.begin(),mv.end());
 }
 std::cout<<"ALL "<<tot<<" bad "<<bad<<" signs "<<neg<<" zeros "<<noc<<" m ";for(auto u:mvall)std::cout<<u<<",";
 std::cout<<std::endl;fclose(f);
}
