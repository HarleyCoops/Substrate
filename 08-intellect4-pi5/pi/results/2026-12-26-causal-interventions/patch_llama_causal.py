#!/usr/bin/env python3
"""Patch pinned llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a) with:
1. Device-buffered 43x6 expert route capture (zero host sync per layer).
2. Zero-overhead causal single-expert intervention hooks at n_tokens == 1:
   - SWAP: additive bias on learned-layer selection_probs[256, 1] before argsort_top_k
     (so entering_id receives its exact unbiased activation weight g_entering = sqrt(softplus(z_entering))).
   - SCALE: multiplicative factor on post-norm weights[1, 6, 1] right before ggml_mul(experts, weights)
     (leaving the other 5 experts' router weights and the shared expert untouched).
   - NORMS: captures per-layer [6] raw output L2 norms ||y_k||_2 and [6] effective router weights g_k
     across all 43 layers into a 2 KB GPU buffer for exact norm-matched control selection.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PUBLIC_HEADER = r"""#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

struct substrate_causal_config {
    bool    graph_enabled;   // Attach dynamic causal input tensors on n_tokens==1 graphs
    int32_t target_layer;    // 0..42, or -1 for unity (bias=0, scales=1)
    int32_t mode;            // 0=unity, 1=scale_slot, 2=swap_experts
    int32_t leaving_or_slot; // slot 0..5 for mode=1; leaving expert_id 0..255 for mode=2
    int32_t entering_id;     // entering expert_id 0..255 for mode=2
    float   scale;           // multiplier for mode=1 (e.g., 1.0, 0.5, 0.0)
};

void substrate_causal_set_config(const struct substrate_causal_config * cfg);
void substrate_causal_get_config(struct substrate_causal_config * out);
bool substrate_causal_copy_last_routes(int32_t * out_ids_43x6);
bool substrate_causal_copy_last_norms(float * out_raw_norms_43x6, float * out_weights_43x6);

#ifdef __cplusplus
}
#endif
"""

INTERNAL_HEADER = r"""#pragma once
#include "substrate-causal.h"
#include "llama-graph.h"
#include "ggml-backend.h"

#include <array>
#include <cstring>
#include <mutex>
#include <vector>

namespace substrate_causal {

struct CausalState {
    static constexpr int32_t kLayers = 43;
    static constexpr int32_t kLearnedStart = 3;
    static constexpr int32_t kLearnedLayers = 40;
    static constexpr int32_t kExperts = 256;
    static constexpr int32_t kTopK = 6;

    std::mutex mu;
    substrate_causal_config cfg = { false, -1, 0, -1, -1, 1.0f };
    uint64_t graph_epoch = 1;

    ggml_context * ctx_dev = nullptr;
    ggml_backend_buffer_t buf_dev = nullptr;
    ggml_tensor * routes_dev = nullptr;    // [6, 43] F32 (cast from I32)
    ggml_tensor * raw_norms_dev = nullptr; // [6, 43] F32 ||y_k||_2
    ggml_tensor * weights_dev = nullptr;   // [6, 43] F32 g_k (before slot scale)
    bool has_last = false;

    ~CausalState() {
        if (buf_dev) {
            ggml_backend_buffer_free(buf_dev);
            buf_dev = nullptr;
        }
        if (ctx_dev) {
            ggml_free(ctx_dev);
            ctx_dev = nullptr;
        }
    }

    void ensure_allocated_locked(ggml_backend_dev_t dev) {
        if (routes_dev != nullptr) {
            return;
        }
        ggml_init_params p = {
            /*.mem_size   =*/ ggml_tensor_overhead() * 8,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_dev = ggml_init(p);
        routes_dev    = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kTopK, kLayers);
        raw_norms_dev = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kTopK, kLayers);
        weights_dev   = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kTopK, kLayers);
        ggml_set_name(routes_dev,    "sub_causal_routes_dev");
        ggml_set_name(raw_norms_dev, "sub_causal_norms_dev");
        ggml_set_name(weights_dev,   "sub_causal_weights_dev");
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        buf_dev = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft);
        GGML_ASSERT(buf_dev != nullptr && "failed to allocate causal capture buffers");
    }

    void set_config(const substrate_causal_config & c) {
        std::lock_guard<std::mutex> g(mu);
        if (cfg.graph_enabled != c.graph_enabled) {
            ++graph_epoch;
        }
        cfg = c;
    }

    substrate_causal_config get_config() {
        std::lock_guard<std::mutex> g(mu);
        return cfg;
    }

    bool copy_routes(int32_t * out_ids) {
        std::lock_guard<std::mutex> g(mu);
        if (!routes_dev || !has_last) {
            return false;
        }
        float tmp[kLayers * kTopK];
        ggml_backend_tensor_get(routes_dev, tmp, 0, sizeof(tmp));
        for (int i = 0; i < kLayers * kTopK; ++i) {
            out_ids[i] = (int32_t)(tmp[i] + 0.5f);
        }
        return true;
    }

    bool copy_norms(float * out_norms, float * out_weights) {
        std::lock_guard<std::mutex> g(mu);
        if (!raw_norms_dev || !weights_dev || !has_last) {
            return false;
        }
        ggml_backend_tensor_get(raw_norms_dev, out_norms, 0, sizeof(float) * kLayers * kTopK);
        ggml_backend_tensor_get(weights_dev, out_weights, 0, sizeof(float) * kLayers * kTopK);
        return true;
    }
};

inline CausalState & state() {
    static CausalState s;
    return s;
}

class CausalGraphInput : public llm_graph_input_i {
public:
    bool active_graph = false;
    uint64_t built_epoch = 0;
    ggml_tensor * swap_bias_all = nullptr;   // [256, 40] F32
    ggml_tensor * slot_scales_all = nullptr; // [1, 6, 43] F32

    CausalGraphInput(bool act, uint64_t ep) : active_graph(act), built_epoch(ep) {}

    void set_input(const llama_ubatch * ubatch) override {
        auto & st = state();
        std::lock_guard<std::mutex> g(st.mu);
        if (ubatch && ubatch->n_tokens == 1) {
            st.has_last = true;
        }
        if (!active_graph) {
            return;
        }
        if (swap_bias_all) {
            std::vector<float> hb((size_t)(CausalState::kExperts * CausalState::kLearnedLayers), 0.0f);
            if (st.cfg.mode == 2 &&
                st.cfg.target_layer >= CausalState::kLearnedStart &&
                st.cfg.target_layer < CausalState::kLayers &&
                st.cfg.leaving_or_slot >= 0 && st.cfg.leaving_or_slot < CausalState::kExperts &&
                st.cfg.entering_id >= 0 && st.cfg.entering_id < CausalState::kExperts) {
                const size_t base = (size_t)(st.cfg.target_layer - CausalState::kLearnedStart) * CausalState::kExperts;
                hb[base + (size_t)st.cfg.leaving_or_slot] = -10000.0f;
                hb[base + (size_t)st.cfg.entering_id]     = +10000.0f;
            }
            ggml_backend_tensor_set(swap_bias_all, hb.data(), 0, hb.size() * sizeof(float));
        }
        if (slot_scales_all) {
            std::vector<float> hs((size_t)(CausalState::kTopK * CausalState::kLayers), 1.0f);
            if (st.cfg.mode == 1 &&
                st.cfg.target_layer >= 0 && st.cfg.target_layer < CausalState::kLayers &&
                st.cfg.leaving_or_slot >= 0 && st.cfg.leaving_or_slot < CausalState::kTopK) {
                const size_t base = (size_t)st.cfg.target_layer * CausalState::kTopK;
                hs[base + (size_t)st.cfg.leaving_or_slot] = st.cfg.scale;
            } else if (st.cfg.mode == 3 &&
                       st.cfg.target_layer >= 0 && st.cfg.target_layer < CausalState::kLayers) {
                const size_t base = (size_t)st.cfg.target_layer * CausalState::kTopK;
                for (size_t k = 0; k < (size_t)CausalState::kTopK; ++k) {
                    hs[base + k] = st.cfg.scale;
                }
            } else if (st.cfg.mode == 4) {
                int32_t l0 = std::max<int32_t>(0, st.cfg.leaving_or_slot);
                int32_t l1 = std::min<int32_t>(CausalState::kLayers - 1, st.cfg.entering_id);
                for (int32_t l = l0; l <= l1; ++l) {
                    const size_t base = (size_t)l * CausalState::kTopK;
                    for (size_t k = 0; k < (size_t)CausalState::kTopK; ++k) {
                        hs[base + k] = st.cfg.scale;
                    }
                }
            }
            ggml_backend_tensor_set(slot_scales_all, hs.data(), 0, hs.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        (void)params;
        auto & st = state();
        std::lock_guard<std::mutex> g(st.mu);
        return (st.cfg.graph_enabled == active_graph) && (st.graph_epoch == built_epoch);
    }
};

} // namespace substrate_causal
"""

CPP_IMPL = r"""
void llm_graph_context::build_causal_capture_dev() const {
    if (model.arch != LLM_ARCH_DEEPSEEK4 || n_tokens != 1) {
        return;
    }
    auto & st = substrate_causal::state();
    bool cg_en = false;
    uint64_t ep = 0;
    ggml_tensor * rdev = nullptr;
    ggml_tensor * ndev = nullptr;
    ggml_tensor * wdev = nullptr;
    {
        std::lock_guard<std::mutex> g(st.mu);
        cg_en = st.cfg.graph_enabled;
        ep = st.graph_epoch;
        st.ensure_allocated_locked(model.dev_output());
        rdev = st.routes_dev;
        ndev = st.raw_norms_dev;
        wdev = st.weights_dev;
    }

    if (rdev && ndev && wdev) {
        for (int32_t il = 0; il < 43; ++il) {
            if (res->t_sub_topk[(size_t)il]) {
                ggml_tensor * src = ggml_reshape_1d(ctx0, ggml_cast(ctx0, res->t_sub_topk[(size_t)il], GGML_TYPE_F32), 6);
                ggml_tensor * dst = ggml_view_1d(ctx0, rdev, 6, (size_t)(il * 6) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
            if (res->t_sub_raw_norms[(size_t)il]) {
                ggml_tensor * src = ggml_reshape_1d(ctx0, res->t_sub_raw_norms[(size_t)il], 6);
                ggml_tensor * dst = ggml_view_1d(ctx0, ndev, 6, (size_t)(il * 6) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
            if (res->t_sub_weights[(size_t)il]) {
                ggml_tensor * src = ggml_reshape_1d(ctx0, res->t_sub_weights[(size_t)il], 6);
                ggml_tensor * dst = ggml_view_1d(ctx0, wdev, 6, (size_t)(il * 6) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
        }
    }

    auto inp = std::make_unique<substrate_causal::CausalGraphInput>(cg_en, ep);
    inp->swap_bias_all   = res->t_sub_swap_bias_all;
    inp->slot_scales_all = res->t_sub_slot_scales_all;
    res->add_input(std::move(inp));
}

extern "C" {

void substrate_causal_set_config(const struct substrate_causal_config * cfg) {
    if (cfg) {
        substrate_causal::state().set_config(*cfg);
    }
}

void substrate_causal_get_config(struct substrate_causal_config * out) {
    if (out) {
        *out = substrate_causal::state().get_config();
    }
}

bool substrate_causal_copy_last_routes(int32_t * out_ids_43x6) {
    return substrate_causal::state().copy_routes(out_ids_43x6);
}

bool substrate_causal_copy_last_norms(float * out_raw_norms_43x6, float * out_weights_43x6) {
    return substrate_causal::state().copy_norms(out_raw_norms_43x6, out_weights_43x6);
}

} // extern "C"
"""

DAEMON_CMAKE = """set(TARGET i4-causal-daemon)
add_executable(${TARGET} causal_daemon.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/vendor ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
"""


def replace_once(path: Path, before: str, after: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(before)
    if count != 1:
        raise ValueError(f"Expected 1 occurrence in {path}, found {count}: {before!r}")
    path.write_text(text.replace(before, after, 1), encoding="utf-8")


def patch_tree(root: Path, daemon_cpp: Path) -> None:
    inc = root / "include"
    src = root / "src"
    pub_hdr = inc / "substrate-causal.h"
    int_hdr = src / "substrate-causal-internal.hpp"

    if not int_hdr.exists():
        pub_hdr.write_text(PUBLIC_HEADER, encoding="utf-8")
        int_hdr.write_text(INTERNAL_HEADER, encoding="utf-8")

        graph_h = src / "llama-graph.h"
        replace_once(
            graph_h,
            "    std::vector<ggml_tensor *> t_moe_ids;",
            "    std::vector<ggml_tensor *> t_moe_ids;\n"
            "    std::array<ggml_tensor *, 128> t_sub_topk{};\n"
            "    std::array<ggml_tensor *, 128> t_sub_raw_norms{};\n"
            "    std::array<ggml_tensor *, 128> t_sub_weights{};\n"
            "    ggml_tensor * t_sub_swap_bias_all = nullptr;\n"
            "    ggml_tensor * t_sub_slot_scales_all = nullptr;",
        )
        replace_once(
            graph_h,
            "    void build_h_nextn_dev() const;",
            "    void build_h_nextn_dev() const;\n    void build_causal_capture_dev() const;",
        )

        graph_cpp = src / "llama-graph.cpp"
        replace_once(
            graph_cpp,
            '#include "llama-model.h"',
            '#include "llama-model.h"\n#include "substrate-causal-internal.hpp"',
        )
        replace_once(
            graph_cpp,
            "    t_moe_ids.clear();",
            "    t_moe_ids.clear();\n"
            "    t_sub_topk.fill(nullptr);\n"
            "    t_sub_raw_norms.fill(nullptr);\n"
            "    t_sub_weights.fill(nullptr);\n"
            "    t_sub_swap_bias_all = nullptr;\n"
            "    t_sub_slot_scales_all = nullptr;",
        )

        # Hook 1: Optional swap bias on selection_probs before argsort_top_k (learned layers 3..42, n_tokens==1)
        replace_once(
            graph_cpp,
            "    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;\n    if (selected_experts == nullptr) {",
            "    // select experts\n"
            "    ggml_tensor * selected_experts = selected_experts_in;\n"
            "    if (selected_experts == nullptr && arch == LLM_ARCH_DEEPSEEK4 && n_tokens == 1 && il >= 3 && il < 43) {\n"
            "        if (substrate_causal::state().get_config().graph_enabled) {\n"
            "            if (res->t_sub_swap_bias_all == nullptr) {\n"
            "                res->t_sub_swap_bias_all = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 256, 40);\n"
            "                ggml_set_input(res->t_sub_swap_bias_all);\n"
            "            }\n"
            "            ggml_tensor * bias_l = ggml_view_2d(ctx0, res->t_sub_swap_bias_all, 256, 1, 256 * sizeof(float), (size_t)(il - 3) * 256 * sizeof(float));\n"
            "            selection_probs = ggml_add(ctx0, selection_probs, bias_l);\n"
            "        }\n"
            "    }\n"
            "    if (selected_experts == nullptr) {",
        )

        # Hook 2: Record selected_experts
        replace_once(
            graph_cpp,
            '    cb(selected_experts, "ffn_moe_topk", il);',
            '    cb(selected_experts, "ffn_moe_topk", il);\n'
            '    if (arch == LLM_ARCH_DEEPSEEK4 && n_tokens == 1 && il >= 0 && il < 43) {\n'
            '        res->t_sub_topk[(size_t)il] = selected_experts;\n'
            '    }',
        )

        # Hook 3: Capture raw norms ||y_k||_2 and pre-scale weights g_k, and apply optional slot_scales before ggml_mul(experts, weights)
        replace_once(
            graph_cpp,
            '    if (!weight_before_ffn) {\n        experts = ggml_mul(ctx0, experts, weights);\n        cb(experts, "ffn_moe_weighted", il);\n    }',
            '    if (arch == LLM_ARCH_DEEPSEEK4 && n_tokens == 1 && il >= 0 && il < 43) {\n'
            '        res->t_sub_weights[(size_t)il] = weights;\n'
            '        ggml_tensor * exp_2d = ggml_reshape_2d(ctx0, experts, n_embd, n_expert_used);\n'
            '        res->t_sub_raw_norms[(size_t)il] = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, exp_2d)));\n'
            '        if (substrate_causal::state().get_config().graph_enabled) {\n'
            '            if (res->t_sub_slot_scales_all == nullptr) {\n'
            '                res->t_sub_slot_scales_all = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 6, 43);\n'
            '                ggml_set_input(res->t_sub_slot_scales_all);\n'
            '            }\n'
            '            ggml_tensor * sc_l = ggml_view_3d(ctx0, res->t_sub_slot_scales_all, 1, 6, 1, sizeof(float), 6 * sizeof(float), (size_t)il * 6 * sizeof(float));\n'
            '            weights = ggml_mul(ctx0, weights, sc_l);\n'
            '        }\n'
            '    }\n'
            '    if (!weight_before_ffn) {\n'
            '        experts = ggml_mul(ctx0, experts, weights);\n'
            '        cb(experts, "ffn_moe_weighted", il);\n'
            '    }',
        )

        graph_cpp.write_text(graph_cpp.read_text(encoding="utf-8") + "\n" + CPP_IMPL, encoding="utf-8")

        model_cpp = src / "llama-model.cpp"
        replace_once(
            model_cpp,
            "    llm->build_h_nextn_dev();",
            "    llm->build_h_nextn_dev();\n\n    llm->build_causal_capture_dev();",
        )

        ctx_cpp = src / "llama-context.cpp"
        replace_once(
            ctx_cpp,
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());",
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors()) + 40u*model.hparams.n_layer_all;",
        )

        tools_cmake = root / "tools" / "CMakeLists.txt"
        replace_once(
            tools_cmake,
            "    add_subdirectory(quantize)",
            "    add_subdirectory(quantize)\n    add_subdirectory(i4-causal-daemon)",
        )

    daemon_dir = root / "tools" / "i4-causal-daemon"
    daemon_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(daemon_cpp, daemon_dir / "causal_daemon.cpp")
    (daemon_dir / "CMakeLists.txt").write_text(DAEMON_CMAKE, encoding="utf-8")


if __name__ == "__main__":
    patch_tree(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
