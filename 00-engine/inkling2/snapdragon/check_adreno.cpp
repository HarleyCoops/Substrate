#include "adreno.hpp"
#include <random>
int main() {
    using namespace mini;
    static float a[2*count],out[count];
    static Adreno gpu;
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> random(-18,18);
    float worst=0;
    for(int t=0;t<64;t++){
        for(float &v:a) v=random(rng);
        const size_t stride=t%2 ? 2*width : width;
        const float *u=a+(t%2 ? width : count);
        float beta=1.f+t%7, lb=t%5;
        if(!gpu.run(a,u,stride,stride,out,beta,lb)) return 2;
        for(size_t i=0;i<count;++i){
            size_t k=(i/width)*stride+i%width;
            float ref=reference(a[k],u[k],beta,lb);
            float delta=std::abs(out[i]-ref);
            if(!std::isfinite(out[i]) || delta>2e-5f*(1+std::abs(ref))) return 3;
            if(delta>worst) worst=delta;
        }
    }
    std::printf("PASS 64 actual GPU launches, %zu values, max absolute error %.9g\n",64*count,worst);
}
