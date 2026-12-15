#pragma once
#define NOMINMAX
#include <windows.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <cstdlib>

namespace mini {
constexpr size_t width=1152, rows=8, count=width*rows;
constexpr char source[]=R"CLC(
__kernel void mini_situ(__global const float *gate, __global const float *up,
                        __global float *out, float beta, float lb) {
    size_t i=get_global_id(0);
    float g=gate[i], u=up[i];
    float act=beta*tanh(g*(1.0f/beta));
    float lin=lb>0.0f ? lb*tanh(u*(1.0f/lb)) : u;
    out[i]=(act*(1.0f/(1.0f+exp(-g))))*lin;
}
)CLC";

// Load only the system's ARM64 OpenCL ICD. Opaque handles follow the OpenCL 1.2 ABI.
class Adreno {
    using H=void*;
    using U=unsigned;
    using Bits=unsigned long long;
    HMODULE lib=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    H device=nullptr,ctx=nullptr,q=nullptr,prog=nullptr,kernel=nullptr,buf[3]={};
    float packed[2][count];
    std::mutex lock;
    bool ready=false;
    template<class F> F symbol(const char *name) {
        auto p=lib ? GetProcAddress(lib,name) : nullptr;
        if(!p) throw std::runtime_error(name);
        return reinterpret_cast<F>(p);
    }
    static void check(int code) {
        if(code) { std::fprintf(stderr,"OpenCL status %d\n",code); throw std::runtime_error("Adreno command"); }
    }
    using Notify=void(*)(const char*,const void*,size_t,void*);
    using Build=void(*)(H,void*);
    using Transfer=int(*)(H,H,U,size_t,size_t,void*,U,const H*,H*);
    using Write=int(*)(H,H,U,size_t,size_t,const void*,U,const H*,H*);
    void init() {
        H p[16]; U n=0;
        check(symbol<int(*)(U,H*,U*)>("clGetPlatformIDs")(16,p,&n));
        for(U i=0;i<n && i<16 && !device;++i) {
            H d[8]; U m=0;
            if(symbol<int(*)(H,Bits,U,H*,U*)>("clGetDeviceIDs")(p[i],4,8,d,&m)) continue;
            for(U j=0;j<m && j<8;++j){
                char name[256]={},vendor[256]={};
                auto info=symbol<int(*)(H,U,size_t,void*,size_t*)>("clGetDeviceInfo");
                if(info(d[j],0x102b,sizeof(name),name,nullptr) || info(d[j],0x102c,sizeof(vendor),vendor,nullptr)) continue;
                if(!std::strstr(name,"Adreno") || _stricmp(vendor,"QUALCOMM") != 0) continue;
                std::fprintf(stderr,"OpenCL GPU %s (%s)\n",name,vendor);
                device=d[j]; break;
            }
        }
        if(!device) throw std::runtime_error("No Qualcomm Adreno GPU");
        int e=0;
        ctx=symbol<H(*)(const intptr_t*,U,const H*,Notify,H,int*)>("clCreateContext")(nullptr,1,&device,nullptr,nullptr,&e); check(e);
        q=symbol<H(*)(H,H,Bits,int*)>("clCreateCommandQueue")(ctx,device,0,&e); check(e);
        const char *src=source;
        prog=symbol<H(*)(H,U,const char**,const size_t*,int*)>("clCreateProgramWithSource")(ctx,1,&src,nullptr,&e); check(e);
        e=symbol<int(*)(H,U,const H*,const char*,Build,H)>("clBuildProgram")(prog,1,&device,nullptr,nullptr,nullptr);
        if(e){
            char log[4096]={};
            symbol<int(*)(H,H,U,size_t,void*,size_t*)>("clGetProgramBuildInfo")(prog,device,0x1183,sizeof(log),log,nullptr);
            std::fprintf(stderr,"%s\n",log); check(e);
        }
        kernel=symbol<H(*)(H,const char*,int*)>("clCreateKernel")(prog,"mini_situ",&e); check(e);
        for(auto &b:buf){b=symbol<H(*)(H,Bits,size_t,H,int*)>("clCreateBuffer")(ctx,1,count*sizeof(float),nullptr,&e);check(e);}
        ready=true;
    }
    void release(const char *name,H h) {
        if(h) if(auto f=GetProcAddress(lib,name)) reinterpret_cast<int(*)(H)>(f)(h);
    }
public:
    Adreno() {
        try { init(); } catch(const std::exception &e) { std::fprintf(stderr,"Adreno unavailable: %s\n",e.what()); }
    }
    ~Adreno(){
        for(auto b:buf) release("clReleaseMemObject",b);
        release("clReleaseKernel",kernel); release("clReleaseProgram",prog);
        release("clReleaseCommandQueue",q); release("clReleaseContext",ctx);
        if(lib) FreeLibrary(lib);
    }
    bool run(const float *g,const float *u,size_t gs,size_t us,float *out,float beta,float lb) {
        std::lock_guard<std::mutex> guard(lock);
        if(!ready) return false;
        try {
            for(size_t j=0;j<rows;j++){
                std::memcpy(packed[0]+j*width,g+j*gs,width*sizeof(float));
                std::memcpy(packed[1]+j*width,u+j*us,width*sizeof(float));
            }
            auto write=symbol<Write>("clEnqueueWriteBuffer");
            auto arg=symbol<int(*)(H,U,size_t,const void*)>("clSetKernelArg");
            for(U i=0;i<2;i++) check(write(q,buf[i],1,0,count*sizeof(float),packed[i],0,nullptr,nullptr));
            for(U i=0;i<3;i++) check(arg(kernel,i,sizeof(H),&buf[i]));
            check(arg(kernel,3,sizeof(float),&beta));check(arg(kernel,4,sizeof(float),&lb));
            size_t global=count,local=128;
            check(symbol<int(*)(H,H,U,const size_t*,const size_t*,const size_t*,U,const H*,H*)>("clEnqueueNDRangeKernel")
                  (q,kernel,1,nullptr,&global,&local,0,nullptr,nullptr));
            check(symbol<Transfer>("clEnqueueReadBuffer")(q,buf[2],1,0,count*sizeof(float),out,0,nullptr,nullptr));
            return true;
        } catch(const std::exception &e) {
            std::fprintf(stderr,"Disabling GPU after %s\n",e.what()); ready=false; return false;
        }
    }
};
inline float reference(float g,float u,float beta,float lb) {
    return ((beta*std::tanh(g*(1.f/beta)))*(1.f/(1.f+std::exp(-g))))*(lb>0 ? lb*std::tanh(u*(1.f/lb)) : u);
}
}
