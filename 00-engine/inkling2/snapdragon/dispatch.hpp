#pragma once
#include "adreno.hpp"
// Model-owned parameters outlive graph execution. CPU tensors can be split views.
static void mini_situ_op(ggml_tensor *dst,const ggml_tensor *g,const ggml_tensor *u,
                         int ith,int,void *data) {
    // ggml can invoke a custom op on every worker in the graph pool.
    // Worker zero writes the entire tensor before the next graph barrier.
    if (ith != 0) return;
    GGML_ASSERT(ggml_is_contiguous(dst));
    const auto &hp=*static_cast<const llama_hparams*>(data);
    const float *gate=(const float*)g->data, *up=(const float*)u->data;
    float *out=(float*)dst->data;
    size_t gs=g->nb[1]/sizeof(float),us=u->nb[1]/sizeof(float);
    static mini::Adreno gpu;
    if(gpu.run(gate,up,gs,us,out,hp.situ_beta,hp.situ_linear_beta)){
        static const bool logged=[](){
            std::fprintf(stderr,"MINI_DISPATCH Adreno OpenCL SiTU 1152x8\n");return true;
        }();
        (void)logged;
        return;
    }
    for(size_t i=0;i<mini::count;i++){
        size_t row=i/mini::width,ch=i%mini::width;
        out[i]=mini::reference(gate[row*gs+ch],up[row*us+ch],hp.situ_beta,hp.situ_linear_beta);
    }
}
static bool mini_shape(const ggml_tensor *t) {
    return t->type==GGML_TYPE_F32 && t->ne[0]==1152 && t->ne[1]==8 &&
           t->ne[2]==1 && t->ne[3]==1 && t->nb[0]==sizeof(float) &&
           t->nb[1]>=1152*sizeof(float) && t->nb[1]%sizeof(float)==0;
}
