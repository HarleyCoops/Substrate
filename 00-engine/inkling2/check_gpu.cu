// Compare the exact upstream and candidate kernels outside graph capture.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define ggml_cuda_pdl_lc() ((void)0)
#define ggml_cuda_pdl_sync() ((void)0)
#include "stock_situ.cuh"
#include "mini_situ.cuh"
#define OK(expr) do { cudaError_t err=(expr); if(err!=cudaSuccess){ \
    fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(err)); return 2; } } while(0)

int main(int argc, char **argv) {
    constexpr int w=1152, n=8*w;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> sample(-45,45);
    std::vector<float> data(8*2400*2), a(n), b(n);
    float *x, *ref, *got;
    OK(cudaMalloc(&x,data.size()*4));
    OK(cudaMalloc(&ref,n*4));
    OK(cudaMalloc(&got,n*4));
    for(int trial=0;trial<64;trial++) {
        for(auto &v:data) v=sample(rng);
        data[0]=0; data[1]=-100; data[2]=100;
        int gs=trial%2 ? 2304 : 1152;
        int us=trial%2 ? 2304 : 1192;
        float *u=x+(trial%2 ? w : 8*2400);
        OK(cudaMemcpy(x,data.data(),data.size()*4,cudaMemcpyHostToDevice));
        OK(cudaMemset(got,0xff,n*4));
        situ_f32<<<dim3(5,8),256>>>(x,u,ref,w,8,1,8,gs,gs*8,gs*8,us,us*8,us*8,
                                    .25f,0,4,0,1.f/25,0,25,0);
        OK(cudaGetLastError());
        mini_situ_decode<<<dim3(9,8),128>>>(x,u,got,gs,us,.25f,0,4,0,1.f/25,0,25,0);
        OK(cudaGetLastError());
        OK(cudaMemcpy(a.data(),ref,n*4,cudaMemcpyDeviceToHost));
        OK(cudaMemcpy(b.data(),got,n*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<n;i++) if(memcmp(&a[i],&b[i],4)) {
            fprintf(stderr,"Mismatch trial=%d index=%d %.9g %.9g\n",trial,i,a[i],b[i]);
            return 1;
        }
    }
    puts("SiTU bit parity passed for 589824 outputs");
    if (argc == 2 && !strcmp(argv[1], "--profile")) {
        // Same inputs and launch geometry as the parity test. CUDA events measure
        // elapsed stream time per launch, including possible host enqueue gaps.
        cudaEvent_t start, stop;
        OK(cudaEventCreate(&start));
        OK(cudaEventCreate(&stop));
        constexpr int launches = 1000;
        for (int layout = 0; layout < 2; ++layout) {
            const int gs = layout ? 2304 : 1152, us = layout ? 2304 : 1192;
            float *u = x + (layout ? w : 8*2400);
            for (int pair = -1; pair < 10; ++pair) {
                for (int order = 0; order < 2; ++order) {
                    const bool custom = (pair + order + 2) % 2;
                    OK(cudaEventRecord(start));
                    for (int j = 0; j < launches; ++j) {
                        if (custom) {
                            mini_situ_decode<<<dim3(9,8),128>>>(x,u,got,gs,us,.25f,0,4,0,1.f/25,0,25,0);
                        } else {
                            situ_f32<<<dim3(5,8),256>>>(x,u,ref,w,8,1,8,gs,gs*8,gs*8,us,us*8,us*8,
                                                       .25f,0,4,0,1.f/25,0,25,0);
                        }
                    }
                    OK(cudaGetLastError());
                    OK(cudaEventRecord(stop));
                    OK(cudaEventSynchronize(stop));
                    float ms;
                    OK(cudaEventElapsedTime(&ms, start, stop));
                    if (pair >= 0) printf("SITU %s %s %d %.6f\n", layout ? "interleaved" : "separate",
                                          custom ? "ptx" : "stock", pair, ms*1000/launches);
                }
            }
        }
        OK(cudaEventDestroy(start));
        OK(cudaEventDestroy(stop));
    }
    OK(cudaFree(x)); OK(cudaFree(ref)); OK(cudaFree(got));
}
