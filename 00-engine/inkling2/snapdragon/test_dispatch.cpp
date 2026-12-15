// Reproduce ggml invoking the single-output callback on the entire worker pool.
// No model is required. Without Qualcomm OpenCL this exercises the scalar path.
#include <cassert>
#include <cstddef>
#include <thread>
#include <vector>
#include <algorithm>
constexpr int GGML_TYPE_F32=0;
struct ggml_tensor {
    float *data;
    int type=GGML_TYPE_F32;
    size_t ne[4]={1152,8,1,1};
    size_t nb[2]={4,1152*4};
};
struct llama_hparams { float situ_beta=2, situ_linear_beta=3; };
static bool ggml_is_contiguous(const ggml_tensor *t){return t->nb[1]==1152*4;}
#define GGML_ASSERT(x) assert(x)
#include "dispatch.hpp"

int main(){
    static float inputs[2*mini::count],out[mini::count];
    ggml_tensor gate{inputs},up{inputs+mini::width},dst{out};
    gate.nb[1]=up.nb[1]=2*mini::width*sizeof(float);
    llama_hparams hp;
    assert(mini_shape(&gate) && mini_shape(&up));
    for(size_t i=0;i<2*mini::count;++i) inputs[i]=float(int(i%97)-48)/13;
    for(int n:{1,4,12}){
        std::fill_n(out,mini::count,-999.f);
        for(int i=1;i<n;++i) mini_situ_op(&dst,&gate,&up,i,n,&hp);
        for(float v:out) assert(v==-999.f);
        std::vector<std::thread> pool;
        for(int i=0;i<n;++i)
            pool.emplace_back([&,i]{mini_situ_op(&dst,&gate,&up,i,n,&hp);});
        for(auto &t:pool) t.join();
        for(size_t i=0;i<mini::count;++i){
            size_t k=i/mini::width*2*mini::width+i%mini::width;
            float ref=mini::reference(gate.data[k],up.data[k],2,3);
            assert(std::abs(out[i]-ref)<2e-5f*(1+std::abs(ref)));
        }
    }
    std::puts("PASS dispatch with 1, 4 and 12 workers");
}
