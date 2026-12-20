#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

// CPU-only graph tap for the pinned reference. It copies the selected expert
// IDs unchanged and writes one CSV line per token and layer to $I4_ROUTES:
//   layer,batch_width,token_offset,id0,...,id5
// The source can be a noncontiguous view. The slot table has static lifetime.
namespace i4_routes {
constexpr int max_layers = 64;
constexpr int max_used   = 8;

inline int * slot_id(int slot) {
    static std::array<int, max_layers> slots = [] {
        std::array<int, max_layers> a{};
        for (int i = 0; i < max_layers; ++i) { a[i] = i; }
        return a;
    }();
    return &slots.at(slot);
}

static void observe(ggml_tensor * out, const ggml_tensor * ids, int ith, int, void * user) {
    if (ith != 0) { return; }
    const int layer = *static_cast<int *>(user);
    const int used  = (int) ids->ne[0];
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    static FILE * stream = []() -> FILE * {
        const char * path = std::getenv("I4_ROUTES");
        if (!path || !*path) { return nullptr; }
        FILE * f = std::fopen(path, "a");
        if (!f) { std::perror("I4_ROUTES"); }
        return f;
    }();
    for (int64_t t = 0; t < ids->ne[1]; ++t) {
        int32_t top[max_used];
        for (int k = 0; k < used; ++k) {
            std::memcpy(&top[k], static_cast<const char *>(ids->data) + t*ids->nb[1] + k*ids->nb[0], sizeof(int32_t));
            std::memcpy(static_cast<char *>(out->data) + t*out->nb[1] + k*out->nb[0], &top[k], sizeof(int32_t));
        }
        if (stream) {
            std::fprintf(stream, "%d,%lld,%lld", layer, (long long) ids->ne[1], (long long) t);
            for (int k = 0; k < used; ++k) { std::fprintf(stream, ",%d", top[k]); }
            std::fputc('\n', stream);
        }
    }
    if (stream) { std::fflush(stream); }
}
}
