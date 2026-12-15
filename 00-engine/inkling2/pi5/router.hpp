#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

// CPU-only graph tap. Source can be a noncontiguous view of argsort output.
// The heap-free slot table lives for the full lifetime of every graph.
namespace substrate_pi {
inline int *slot_id(int slot) {
    static std::array<int,48> slots=[]{
        std::array<int,48> a{};
        for(int i=0;i<48;++i) a[i]=i;
        return a;
    }();
    return &slots.at(slot);
}

static void observe(ggml_tensor *out,const ggml_tensor *ids,int ith,int,void *user) {
    if(ith!=0) return;
    const int slot=*static_cast<int*>(user);
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    static FILE *stream=[]()->FILE* {
        const char *path=std::getenv("SUBSTRATE_ROUTES");
        if(!path || !*path) return nullptr;
        FILE *f=std::fopen(path,"a");
        if(!f) std::perror("SUBSTRATE_ROUTES");
        return f;
    }();
    for(int64_t t=0;t<ids->ne[1];++t) {
        int32_t top[8];
        std::memcpy(top,static_cast<const char*>(ids->data)+t*ids->nb[1],sizeof(top));
        std::memcpy(static_cast<char*>(out->data)+t*out->nb[1],top,sizeof(top));
        if(stream) {
            std::fprintf(stream,"%d,%lld,%lld,%d,%d,%d,%d,%d,%d,%d,%d\n",
                slot,(long long)ids->ne[1],(long long)t,
                top[0],top[1],top[2],top[3],top[4],top[5],top[6],top[7]);
        }
    }
    if(stream && slot==23) std::fflush(stream);
}
}
