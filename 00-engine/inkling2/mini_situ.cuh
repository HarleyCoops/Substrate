// Mini decode only: 8 experts x 1152 channels. Each of 72 CTAs owns
// 128 channels. The two views may have different row strides (in floats).
static __global__ void mini_situ_decode(
        const float * gate, const float * up, float * out,
        int64_t gs, int64_t us, float s0, float b0, float s1, float b1,
        float s2, float b2, float s3, float b3) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.y;
    const int ch = blockIdx.x * 128 + threadIdx.x;
    ggml_cuda_pdl_sync();
    float g, u;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(g) : "l"(gate + row*gs + ch) : "memory");
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(u) : "l"(up + row*us + ch) : "memory");
    const float act = s1*tanhf(s0*g + b0) + b1;
    const float sig = 1.0f/(1.0f + expf(-g));
    const float lin = s3*tanhf(s2*u + b2) + b3;
    float y;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(act), "f"(sig));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(y), "f"(lin));
    asm volatile("st.global.f32 [%0], %1;" :: "l"(out + row*1152 + ch), "f"(y) : "memory");
}
