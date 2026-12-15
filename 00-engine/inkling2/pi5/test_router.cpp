#include <cstdint>
#include <cassert>
#include <fstream>
#include <string>
#include <thread>
struct ggml_tensor {void *data; int64_t ne[2]; size_t nb[2];};
#include "router.hpp"
int main(){
    int32_t in[256]={},out[16]={};
    for(int t=0;t<2;t++) for(int k=0;k<8;k++) in[128*t+k]=k+8*t;
    ggml_tensor a{in,{8,2},{4,512}}, b{out,{8,2},{4,32}};
    auto call=[&](int i){substrate_pi::observe(&b,&a,i,4,substrate_pi::slot_id(23));};
    std::thread t1(call,1),t2(call,2),t3(call,3);
    call(0); t1.join();t2.join();t3.join();
    for(int i=0;i<16;i++) assert(out[i]==i);
    std::ifstream f(std::getenv("SUBSTRATE_ROUTES"));
    std::string line;
    assert(std::getline(f,line) && line=="23,2,0,0,1,2,3,4,5,6,7");
    assert(std::getline(f,line) && line=="23,2,1,8,9,10,11,12,13,14,15");
    assert(!std::getline(f,line));
}
