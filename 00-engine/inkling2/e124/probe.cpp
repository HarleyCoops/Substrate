// Inspect the pinned Inkling graph without editing any routing decision.
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void require(bool ok, const char * why) {
    if (!ok) { std::cerr << "STOP: " << why << std::endl; std::exit(2); }
}
struct Row { uint8_t ids[8]; float weights[8]; };
static_assert(sizeof(Row)==40, "unexpected ABI");
struct Capture {
    int n;
    bool fixture=false;
    std::array<const ggml_tensor *,48> ids{};
    std::array<bool,48> done{};
    std::vector<Row> rows;
    void reset(int count) {
        n=count;
        done.fill(false);
        ids.fill(nullptr);
        rows.resize(n*48);
    }
};
static bool callback(ggml_tensor * t, bool ask, void * data) {
    auto & c=*static_cast<Capture*>(data);
    int slot=-1;
    char extra;
    // Remember the actual index operand, including views with a padded token stride.
    if (ask && std::sscanf(t->name,"ffn_moe_weights-%d%c",&slot,&extra)==1) {
        require(slot>=0 && slot<48 && t->op==GGML_OP_GET_ROWS,"unexpected router gather");
        c.ids[slot]=t->src[1];
        return false;
    }
    if (std::sscanf(t->name,"ffn_moe_weights_norm-%d%c",&slot,&extra)!=1) return false;
    if (ask) return true;
    require(slot>=0 && slot<48 && !c.done[slot],"unexpected slot or split microbatch");
    const auto * idx=c.ids[slot];
    require(idx && idx->type==GGML_TYPE_I32 && idx->ne[0]==8 && idx->ne[1]==c.n &&
            idx->nb[0]==4 && idx->nb[1]>=32 && idx->nb[1]<=512,"unexpected expert indices");
    require(t->type==GGML_TYPE_F32 && t->ne[0]==8 && t->ne[1]==c.n &&
            ggml_is_contiguous(t),"unexpected normalized weights");
    for (auto * x : std::array<const ggml_tensor *,2>{idx,t}) {
        auto * buf=x->view_src ? x->view_src->buffer : x->buffer;
        require(buf!=nullptr,"missing backend buffer");
        auto * dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
        require(c.fixture || (dev && ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU),
                "router tensor is not GPU resident");
    }
    std::vector<uint8_t> bytes(idx->nb[1]*(c.n-1)+32);
    std::vector<float> w(c.n*8);
    ggml_backend_tensor_get(idx,bytes.data(),0,bytes.size());
    ggml_backend_tensor_get(t,w.data(),0,w.size()*sizeof(float));
    for (int j=0;j<c.n;++j) {
        auto & row=c.rows[48*j+slot];
        bool seen[128]={};
        float sum=0;
        for (int k=0;k<8;++k) {
            int32_t id;
            std::memcpy(&id,bytes.data()+idx->nb[1]*j+4*k,4);
            require(id>=0 && id<128 && !seen[id],"invalid or duplicate expert");
            seen[id]=true;
            row.ids[k]=uint8_t(id);
            float weight=w[8*j+k];
            require(std::isfinite(weight) && weight>=0,"invalid routing coefficient");
            row.weights[k]=weight;
            sum+=weight;
        }
        require(std::abs(sum-1.f)<1e-3f,"routing coefficients do not sum to one");
    }
    c.done[slot]=true;
    return true;
}
int main(int argc,char **argv) {
    if (argc==2 && std::string(argv[1])=="--selftest") {
        auto * ctx=ggml_init({1024*1024,nullptr,true});
        auto * base=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,128,2);
        auto * view=ggml_view_2d(ctx,base,8,2,128*4,0);
        auto * weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,8,2);
        auto * buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
        require(buf!=nullptr,"test allocation");
        int32_t ids[256]={};
        float w[16];
        for(int i=0;i<8;i++) {
            ids[i]=i;
            ids[128+i]=127-i;
            w[i]=w[8+i]=(i+1)/36.f;
        }
        ggml_backend_tensor_set(base,ids,0,sizeof(ids));
        ggml_backend_tensor_set(weights,w,0,sizeof(w));
        ggml_tensor gather{};
        gather.op=GGML_OP_GET_ROWS;
        gather.src[1]=view;
        Capture cap{};
        cap.fixture=true;
        cap.reset(2);
        for (int i=0;i<48;++i) {
            ggml_format_name(&gather,"ffn_moe_weights-%d",i);
            ggml_format_name(weights,"ffn_moe_weights_norm-%d",i);
            require(!callback(&gather,true,&cap) && callback(weights,true,&cap) &&
                    callback(weights,false,&cap),"test callback");
            require(cap.done[i] && cap.rows[i].ids[3]==3 && cap.rows[48+i].ids[3]==124 &&
                    cap.rows[48+i].weights[3]==w[3],"test stride or alignment");
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        std::cout<<"PASS 48 slots, padded index rows, normalized weights"<<std::endl;
        return 0;
    }
    require(argc==5,"probe MODEL PROMPTS.tsv OUT_PREFIX trace|plain");
    const bool trace=std::string(argv[4])=="trace";
    require(trace || std::string(argv[4])=="plain","unknown mode");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model!=nullptr,"cannot load checkpoint");
    auto * vocab=llama_model_get_vocab(model);
    Capture cap{};
    auto cp=llama_context_default_params();
    cp.n_ctx=2048;
    cp.n_batch=512;
    cp.n_ubatch=512;
    if (trace) {cp.cb_eval=callback;cp.cb_eval_user_data=&cap;}
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx!=nullptr,"context failed");
    std::ifstream prompts(argv[2]);
    const std::string prefix=argv[3];
    std::ofstream meta(prefix+".tsv");
    std::ofstream binary(prefix+".bin",std::ios::binary);
    require(prompts && meta && binary,"cannot open input or output");
    std::string line;
    int trial=0;
    while (std::getline(prompts,line)) {
        size_t sep=line.find('\t');
        require(sep!=std::string::npos,"expected decode count and text");
        int generate=std::stoi(line.substr(0,sep));
        std::string prompt=line.substr(sep+1);
        std::vector<llama_token> tokens(512);
        int n=llama_tokenize(vocab,prompt.data(),int(prompt.size()),tokens.data(),512,true,false);
        require(n>0 && n<=512 && generate>=0 && generate<=128,"prompt/decode bounds");
        tokens.resize(n);
        llama_memory_clear(llama_get_memory(ctx),true);
        for(int step=0;step<=generate;++step) {
            int start=step ? int(tokens.size())-1 : 0;
            int count=step ? 1 : n;
            auto batch=llama_batch_get_one(tokens.data()+start,count);
            cap.reset(count);
            require(llama_decode(ctx,batch)==0,"decode failed");
            llama_synchronize(ctx);
            if (trace) {
                require(std::all_of(cap.done.begin(),cap.done.end(),[](bool b){return b;}),"missing visits");
                binary.write(reinterpret_cast<const char*>(cap.rows.data()),cap.rows.size()*sizeof(Row));
            }
            if (step==generate) break;
            float * logits=llama_get_logits_ith(ctx,-1);
            require(logits!=nullptr,"missing logits");
            llama_token id=int(std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits);
            if(llama_vocab_is_eog(vocab,id)) break;
            tokens.push_back(id);
        }
        meta<<trial<<'\t'<<n;
        for(auto t:tokens) meta<<'\t'<<t;
        meta<<std::endl;
        binary.flush();
        require(binary && meta,"trace write failed");
        if (++trial%10==0) std::cout<<trial<<" prompts complete"<<std::endl;
    }
    require(trial>0,"empty workload");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
