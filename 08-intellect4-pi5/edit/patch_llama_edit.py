#!/usr/bin/env python3
"""Patch pinned llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a) with:
1. Live SUBPATCH1 (.subp) CUDA graph overlays across full prefill & decode (n_tokens >= 1):
   - SITE_SHARED_DOWN (1): FP32 low-rank overlay on blk.{l}.ffn_down_shexp.
   - SITE_ROUTED_DOWN (2): FP32 low-rank overlay on blk.{l}.ffn_down_exps[e] prior to router weighting.
   - SITE_ROUTER_BIAS (3): FP32 additive score bias on blk.{l}.exp_probs_b prior to top-k selection.
2. Batched & single-step FFN SwiGLU key capture (h_shexp [2048] and h_routed [2048, 6]) on layers 35..42
   plus 43-layer top-6 routes and router weights for fast AlphaEdit null-space covariance K0 @ K0^T.
3. Single-token probe delta injection (delta [4096] on shared or routed slot) for exact 43-layer gain sweep.
4. Direct dequantization helper for output_norm * output.weight[tok, :] rows.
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

struct llama_model;

enum {
    SUBP_SITE_SHARED_DOWN = 1,
    SUBP_SITE_ROUTED_DOWN = 2,
    SUBP_SITE_ROUTER_BIAS = 3,
};

// Reset all active SUBPATCH1 overlays.
void substrate_edit_clear_patches(void);

// Load and append records from a validated SUBPATCH1 (.subp) byte buffer.
// Returns total active record count (>= 0) or negative error code.
int32_t substrate_edit_load_subp_bytes(const uint8_t * data, size_t len);

// Enable/disable SwiGLU key & route capture (captures n_tokens <= 64 on layers 35..42).
void substrate_edit_set_capture(bool enabled);

// Copy captured activations from the last evaluated ubatch (1 <= n_tokens <= 64).
// cap_layer_idx is 0..7 corresponding to trunk layers 35..42.
int32_t substrate_edit_last_captured_tokens(void);
bool substrate_edit_copy_shexp_keys(int32_t trunk_layer, float * out_2048_x_nt);
bool substrate_edit_copy_routed_keys(int32_t trunk_layer, float * out_2048_x_6_x_nt);
bool substrate_edit_copy_routes(int32_t * out_6_x_nt_x_43, float * out_weights_6_x_nt_x_43);

// Direct probe delta injection on n_tokens == 1:
// site=0 disables; site=1 adds scale * delta_4096 to shared expert output at layer;
// site=2 adds scale * delta_4096 to routed slot (0..5) output before router weight at layer.
void substrate_edit_set_probe(int32_t site, int32_t layer, int32_t slot, float scale, const float * delta_4096);

// Dequantize exact rows of model->output multiplied elementwise by model->output_norm.
bool substrate_edit_get_unembed_rows(
    const struct llama_model * model,
    const int32_t * tok_ids,
    int32_t n_toks,
    float * out_rows_4096
);

#ifdef __cplusplus
}
#endif
"""

INTERNAL_HEADER = r"""#pragma once
#include "substrate-edit.h"
#include "llama-graph.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace substrate_edit {

static constexpr int32_t kLayers       = 43;
static constexpr int32_t kHashLayers   = 3;
static constexpr int32_t kEmbd         = 4096;
static constexpr int32_t kInter        = 2048;
static constexpr int32_t kExperts      = 256;
static constexpr int32_t kTopK         = 6;
static constexpr int32_t kCapStart     = 35;
static constexpr int32_t kCapLayers    = 8;   // trunk layers 35..42
static constexpr int32_t kMaxCapTokens = 64;

struct SharedTerm {
    std::vector<float> v;      // [kInter]
    std::vector<float> u_scaled; // [kEmbd] = alpha * u
};

struct RoutedTerm {
    int32_t expert = 0;
    std::vector<float> v;      // [kInter]
    std::vector<float> u_scaled; // [kEmbd] = alpha * u
};

struct LayerPatchPack {
    std::vector<SharedTerm> shared_terms;
    std::vector<RoutedTerm> routed_terms;
    bool has_router_bias = false;
    std::array<float, kExperts> router_bias{};
};

struct EditState {
    std::mutex mu;
    uint64_t patch_epoch = 1;
    int32_t total_records = 0;
    std::array<LayerPatchPack, kLayers> layers{};

    bool capture_enabled = false;
    int32_t last_cap_nt = 0;

    // Probe state (n_tokens == 1)
    int32_t probe_site = 0; // 0=off, 1=shexp, 2=routed_slot
    int32_t probe_layer = -1;
    int32_t probe_slot = 0;
    float   probe_scale = 0.0f;
    std::array<float, kEmbd> probe_delta{};

    // Persistent device capture buffers
    ggml_context * ctx_dev = nullptr;
    ggml_backend_buffer_t buf_dev = nullptr;
    ggml_tensor * cap_shexp_dev  = nullptr; // [kInter * kMaxCapTokens, kCapLayers] F32
    ggml_tensor * cap_routed_dev = nullptr; // [kInter * kTopK * kMaxCapTokens, kCapLayers] F32
    ggml_tensor * cap_routes_dev = nullptr; // [kTopK * kMaxCapTokens, kLayers] F32
    ggml_tensor * cap_weights_dev= nullptr; // [kTopK * kMaxCapTokens, kLayers] F32

    ~EditState() {
        if (buf_dev) {
            ggml_backend_buffer_free(buf_dev);
            buf_dev = nullptr;
        }
        if (ctx_dev) {
            ggml_free(ctx_dev);
            ctx_dev = nullptr;
        }
    }

    void ensure_cap_buffers_locked(ggml_backend_dev_t dev) {
        if (cap_shexp_dev != nullptr) {
            return;
        }
        ggml_init_params p = {
            /*.mem_size   =*/ ggml_tensor_overhead() * 12,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_dev = ggml_init(p);
        cap_shexp_dev   = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kInter * kMaxCapTokens, kCapLayers);
        cap_routed_dev  = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kInter * kTopK * kMaxCapTokens, kCapLayers);
        cap_routes_dev  = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kTopK * kMaxCapTokens, kLayers);
        cap_weights_dev = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, kTopK * kMaxCapTokens, kLayers);
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        buf_dev = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft);
        GGML_ASSERT(buf_dev != nullptr && "failed to allocate substrate edit capture buffers");
    }

    void clear_patches() {
        std::lock_guard<std::mutex> g(mu);
        for (auto & lp : layers) {
            lp.shared_terms.clear();
            lp.routed_terms.clear();
            lp.has_router_bias = false;
            lp.router_bias.fill(0.0f);
        }
        total_records = 0;
        ++patch_epoch;
    }

    int32_t load_subp(const uint8_t * data, size_t len) {
        if (!data || len < 128 || (len % 64) != 0) return -1;
        if (std::memcmp(data, "SUBP1\0\0\0", 8) != 0) return -2;
        uint32_t ver = 0, endian = 0, n_recs = 0;
        uint64_t fsz = 0, rec_off = 0, pay_off = 0;
        std::memcpy(&ver, data + 0x08, 4);
        std::memcpy(&endian, data + 0x0C, 4);
        std::memcpy(&fsz, data + 0x10, 8);
        std::memcpy(&n_recs, data + 0x18, 4);
        std::memcpy(&rec_off, data + 0x50, 8);
        std::memcpy(&pay_off, data + 0x58, 8);
        if (ver != 1 || endian != 0x01020304 || fsz != len) return -3;
        if (n_recs > 1024 || rec_off != 128 || (pay_off % 64) != 0) return -4;
        if (rec_off + (uint64_t)n_recs * 64 > pay_off || pay_off > len) return -5;

        std::lock_guard<std::mutex> g(mu);
        for (uint32_t i = 0; i < n_recs; ++i) {
            const uint8_t * r = data + rec_off + (size_t)i * 64;
            uint32_t site = 0, layer = 0, rank = 0, d_in = 0, d_out = 0;
            int32_t expert = -1;
            float alpha = 0.0f;
            uint64_t v_off = 0, v_bytes = 0, u_off = 0, u_bytes = 0;
            std::memcpy(&site, r + 0x00, 4);
            std::memcpy(&layer, r + 0x04, 4);
            std::memcpy(&expert, r + 0x08, 4);
            std::memcpy(&rank, r + 0x0C, 4);
            std::memcpy(&d_in, r + 0x10, 4);
            std::memcpy(&d_out, r + 0x14, 4);
            std::memcpy(&alpha, r + 0x18, 4);
            std::memcpy(&v_off, r + 0x20, 8);
            std::memcpy(&v_bytes, r + 0x28, 8);
            std::memcpy(&u_off, r + 0x30, 8);
            std::memcpy(&u_bytes, r + 0x38, 8);

            if (layer >= (uint32_t)kLayers || rank < 1) return -6;
            if (v_off < pay_off || v_off + v_bytes > len || v_bytes != (uint64_t)rank * d_in * 4) return -7;
            const float * vp = reinterpret_cast<const float *>(data + v_off);

            auto & lp = layers[layer];
            if (site == SUBP_SITE_SHARED_DOWN) {
                if (expert != -1 || d_in != (uint32_t)kInter || d_out != (uint32_t)kEmbd) return -8;
                if (u_off < pay_off || u_off + u_bytes > len || u_bytes != (uint64_t)rank * d_out * 4) return -9;
                const float * up = reinterpret_cast<const float *>(data + u_off);
                if (alpha != 0.0f) {
                    for (uint32_t k = 0; k < rank; ++k) {
                        SharedTerm t;
                        t.v.assign(vp + (size_t)k * d_in, vp + (size_t)(k + 1) * d_in);
                        t.u_scaled.resize(d_out);
                        for (uint32_t o = 0; o < d_out; ++o) {
                            t.u_scaled[o] = alpha * up[(size_t)k * d_out + o];
                        }
                        lp.shared_terms.push_back(std::move(t));
                    }
                }
            } else if (site == SUBP_SITE_ROUTED_DOWN) {
                if (expert < 0 || expert >= kExperts || d_in != (uint32_t)kInter || d_out != (uint32_t)kEmbd) return -10;
                if (u_off < pay_off || u_off + u_bytes > len || u_bytes != (uint64_t)rank * d_out * 4) return -11;
                const float * up = reinterpret_cast<const float *>(data + u_off);
                if (alpha != 0.0f) {
                    for (uint32_t k = 0; k < rank; ++k) {
                        RoutedTerm t;
                        t.expert = expert;
                        t.v.assign(vp + (size_t)k * d_in, vp + (size_t)(k + 1) * d_in);
                        t.u_scaled.resize(d_out);
                        for (uint32_t o = 0; o < d_out; ++o) {
                            t.u_scaled[o] = alpha * up[(size_t)k * d_out + o];
                        }
                        lp.routed_terms.push_back(std::move(t));
                    }
                }
            } else if (site == SUBP_SITE_ROUTER_BIAS) {
                if (expert != -1 || layer < (uint32_t)kHashLayers || rank != 1 || d_in != (uint32_t)kExperts || d_out != 0) return -12;
                if (alpha != 0.0f) {
                    lp.has_router_bias = true;
                    for (int32_t e = 0; e < kExperts; ++e) {
                        lp.router_bias[(size_t)e] += alpha * vp[e];
                    }
                }
            } else {
                return -13;
            }
            ++total_records;
        }
        ++patch_epoch;
        return total_records;
    }
};

inline EditState & state() {
    static EditState s;
    return s;
}

class EditGraphInput : public llm_graph_input_i {
public:
    uint64_t built_epoch = 0;
    bool built_cap = false;
    int32_t built_probe_site = 0;
    int32_t built_probe_layer = -1;
    int32_t built_probe_slot = 0;

    std::array<ggml_tensor *, kLayers> t_sh_v{};
    std::array<ggml_tensor *, kLayers> t_sh_ut{};
    std::array<ggml_tensor *, kLayers> t_rt_v{};
    std::array<ggml_tensor *, kLayers> t_rt_ut{};
    std::array<ggml_tensor *, kLayers> t_rt_mask{};
    std::array<ggml_tensor *, kLayers> t_rb_bias{};
    ggml_tensor * t_probe_vec = nullptr; // [4096] or [4096, 6]

    EditGraphInput(uint64_t ep, bool cap, int32_t ps, int32_t pl, int32_t pslot)
        : built_epoch(ep), built_cap(cap), built_probe_site(ps), built_probe_layer(pl), built_probe_slot(pslot) {}

    void set_input(const llama_ubatch * ubatch) override {
        auto & st = state();
        std::lock_guard<std::mutex> g(st.mu);
        if (built_cap && ubatch && ubatch->n_tokens >= 1 && (int32_t)ubatch->n_tokens <= kMaxCapTokens) {
            st.last_cap_nt = (int32_t)ubatch->n_tokens;
        }

        for (int32_t l = 0; l < kLayers; ++l) {
            const auto & lp = st.layers[(size_t)l];
            if (t_sh_v[(size_t)l] && t_sh_ut[(size_t)l] && !lp.shared_terms.empty()) {
                const size_t R = lp.shared_terms.size();
                std::vector<float> hv(R * (size_t)kInter);
                std::vector<float> hut((size_t)kEmbd * R);
                for (size_t k = 0; k < R; ++k) {
                    std::memcpy(hv.data() + k * (size_t)kInter, lp.shared_terms[k].v.data(), (size_t)kInter * sizeof(float));
                    for (size_t o = 0; o < (size_t)kEmbd; ++o) {
                        // U_T has ne0 = R (contiguous), ne1 = kEmbd
                        hut[k + R * o] = lp.shared_terms[k].u_scaled[o];
                    }
                }
                ggml_backend_tensor_set(t_sh_v[(size_t)l], hv.data(), 0, hv.size() * sizeof(float));
                ggml_backend_tensor_set(t_sh_ut[(size_t)l], hut.data(), 0, hut.size() * sizeof(float));
            }

            if (t_rt_v[(size_t)l] && t_rt_ut[(size_t)l] && t_rt_mask[(size_t)l] && !lp.routed_terms.empty()) {
                const size_t M = lp.routed_terms.size();
                std::vector<float> hv(M * (size_t)kInter);
                std::vector<float> hut((size_t)kEmbd * M);
                std::vector<float> hmask(M * (size_t)kExperts, 0.0f);
                for (size_t m = 0; m < M; ++m) {
                    std::memcpy(hv.data() + m * (size_t)kInter, lp.routed_terms[m].v.data(), (size_t)kInter * sizeof(float));
                    for (size_t o = 0; o < (size_t)kEmbd; ++o) {
                        hut[m + M * o] = lp.routed_terms[m].u_scaled[o];
                    }
                    const int32_t eid = lp.routed_terms[m].expert;
                    if (eid >= 0 && eid < kExperts) {
                        // Mask has ne0 = M (contiguous), ne1 = 256
                        hmask[m + M * (size_t)eid] = 1.0f;
                    }
                }
                ggml_backend_tensor_set(t_rt_v[(size_t)l], hv.data(), 0, hv.size() * sizeof(float));
                ggml_backend_tensor_set(t_rt_ut[(size_t)l], hut.data(), 0, hut.size() * sizeof(float));
                ggml_backend_tensor_set(t_rt_mask[(size_t)l], hmask.data(), 0, hmask.size() * sizeof(float));
            }

            if (t_rb_bias[(size_t)l] && lp.has_router_bias) {
                ggml_backend_tensor_set(t_rb_bias[(size_t)l], lp.router_bias.data(), 0, (size_t)kExperts * sizeof(float));
            }
        }

        if (t_probe_vec) {
            if (st.probe_site == 1) {
                std::vector<float> pv((size_t)kEmbd);
                for (size_t i = 0; i < (size_t)kEmbd; ++i) pv[i] = st.probe_scale * st.probe_delta[i];
                ggml_backend_tensor_set(t_probe_vec, pv.data(), 0, pv.size() * sizeof(float));
            } else if (st.probe_site == 2) {
                std::vector<float> pv((size_t)kEmbd * (size_t)kTopK, 0.0f);
                if (st.probe_slot >= 0 && st.probe_slot < kTopK) {
                    float * dst = pv.data() + (size_t)st.probe_slot * (size_t)kEmbd;
                    for (size_t i = 0; i < (size_t)kEmbd; ++i) dst[i] = st.probe_scale * st.probe_delta[i];
                }
                ggml_backend_tensor_set(t_probe_vec, pv.data(), 0, pv.size() * sizeof(float));
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        (void)params;
        auto & st = state();
        std::lock_guard<std::mutex> g(st.mu);
        return built_epoch == st.patch_epoch &&
               built_cap == st.capture_enabled &&
               built_probe_site == st.probe_site &&
               built_probe_layer == st.probe_layer &&
               built_probe_slot == st.probe_slot;
    }
};

} // namespace substrate_edit
"""

GRAPH_CPP_IMPL = r"""
void llm_graph_context::build_edit_capture_dev() const {
    if (model.arch != LLM_ARCH_DEEPSEEK4) {
        return;
    }
    auto & st = substrate_edit::state();
    uint64_t ep = 0;
    bool cap_en = false;
    int32_t ps = 0, pl = -1, pslot = 0;
    {
        std::lock_guard<std::mutex> g(st.mu);
        ep = st.patch_epoch;
        cap_en = st.capture_enabled;
        ps = st.probe_site;
        pl = st.probe_layer;
        pslot = st.probe_slot;
        if (cap_en && n_tokens >= 1 && n_tokens <= substrate_edit::kMaxCapTokens) {
            st.ensure_cap_buffers_locked(model.dev_output());
        }
    }

    if (cap_en && n_tokens >= 1 && n_tokens <= substrate_edit::kMaxCapTokens && st.cap_shexp_dev) {
        for (int32_t il = 0; il < 43; ++il) {
            if (res->t_sub_topk[(size_t)il]) {
                const int64_t nel = 6 * n_tokens;
                ggml_tensor * src = ggml_reshape_1d(ctx0, ggml_cast(ctx0, res->t_sub_topk[(size_t)il], GGML_TYPE_F32), nel);
                ggml_tensor * dst = ggml_view_1d(ctx0, st.cap_routes_dev, nel, (size_t)il * (size_t)(6 * substrate_edit::kMaxCapTokens) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
            if (res->t_sub_weights[(size_t)il]) {
                const int64_t nel = 6 * n_tokens;
                ggml_tensor * src = ggml_reshape_1d(ctx0, res->t_sub_weights[(size_t)il], nel);
                ggml_tensor * dst = ggml_view_1d(ctx0, st.cap_weights_dev, nel, (size_t)il * (size_t)(6 * substrate_edit::kMaxCapTokens) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
        }
        for (int32_t c = 0; c < substrate_edit::kCapLayers; ++c) {
            if (res->t_sub_cap_shexp[(size_t)c]) {
                const int64_t nel = 2048 * n_tokens;
                ggml_tensor * src = ggml_reshape_1d(ctx0, res->t_sub_cap_shexp[(size_t)c], nel);
                ggml_tensor * dst = ggml_view_1d(ctx0, st.cap_shexp_dev, nel, (size_t)c * (size_t)(2048 * substrate_edit::kMaxCapTokens) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
            if (res->t_sub_cap_routed[(size_t)c]) {
                const int64_t nel = 2048 * 6 * n_tokens;
                ggml_tensor * src = ggml_reshape_1d(ctx0, res->t_sub_cap_routed[(size_t)c], nel);
                ggml_tensor * dst = ggml_view_1d(ctx0, st.cap_routed_dev, nel, (size_t)c * (size_t)(2048 * 6 * substrate_edit::kMaxCapTokens) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
            }
        }
    }

    auto inp = std::make_unique<substrate_edit::EditGraphInput>(ep, cap_en, ps, pl, pslot);
    inp->t_sh_v      = res->t_sub_sh_v;
    inp->t_sh_ut     = res->t_sub_sh_ut;
    inp->t_rt_v      = res->t_sub_rt_v;
    inp->t_rt_ut     = res->t_sub_rt_ut;
    inp->t_rt_mask   = res->t_sub_rt_mask;
    inp->t_rb_bias   = res->t_sub_rb_bias;
    inp->t_probe_vec = res->t_sub_probe_vec;
    res->add_input(std::move(inp));
}

extern "C" {

void substrate_edit_clear_patches(void) {
    substrate_edit::state().clear_patches();
}

int32_t substrate_edit_load_subp_bytes(const uint8_t * data, size_t len) {
    return substrate_edit::state().load_subp(data, len);
}

void substrate_edit_set_capture(bool enabled) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    st.capture_enabled = enabled;
    st.last_cap_nt = 0;
}

int32_t substrate_edit_last_captured_tokens(void) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    return st.last_cap_nt;
}

bool substrate_edit_copy_shexp_keys(int32_t trunk_layer, float * out_2048_x_nt) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    const int32_t c = trunk_layer - substrate_edit::kCapStart;
    if (!st.cap_shexp_dev || st.last_cap_nt <= 0 || c < 0 || c >= substrate_edit::kCapLayers) return false;
    const size_t nbytes = (size_t)(2048 * st.last_cap_nt) * sizeof(float);
    const size_t off = (size_t)c * (size_t)(2048 * substrate_edit::kMaxCapTokens) * sizeof(float);
    ggml_backend_tensor_get(st.cap_shexp_dev, out_2048_x_nt, off, nbytes);
    return true;
}

bool substrate_edit_copy_routed_keys(int32_t trunk_layer, float * out_2048_x_6_x_nt) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    const int32_t c = trunk_layer - substrate_edit::kCapStart;
    if (!st.cap_routed_dev || st.last_cap_nt <= 0 || c < 0 || c >= substrate_edit::kCapLayers) return false;
    const size_t nbytes = (size_t)(2048 * 6 * st.last_cap_nt) * sizeof(float);
    const size_t off = (size_t)c * (size_t)(2048 * 6 * substrate_edit::kMaxCapTokens) * sizeof(float);
    ggml_backend_tensor_get(st.cap_routed_dev, out_2048_x_6_x_nt, off, nbytes);
    return true;
}

bool substrate_edit_copy_routes(int32_t * out_6_x_nt_x_43, float * out_weights_6_x_nt_x_43) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    if (!st.cap_routes_dev || !st.cap_weights_dev || st.last_cap_nt <= 0) return false;
    const int32_t nt = st.last_cap_nt;
    std::vector<float> tmp((size_t)(6 * nt));
    for (int32_t il = 0; il < 43; ++il) {
        const size_t off = (size_t)il * (size_t)(6 * substrate_edit::kMaxCapTokens) * sizeof(float);
        ggml_backend_tensor_get(st.cap_routes_dev, tmp.data(), off, tmp.size() * sizeof(float));
        for (int32_t i = 0; i < 6 * nt; ++i) {
            out_6_x_nt_x_43[il * (6 * nt) + i] = (int32_t)(tmp[(size_t)i] + 0.5f);
        }
        if (out_weights_6_x_nt_x_43) {
            ggml_backend_tensor_get(st.cap_weights_dev, out_weights_6_x_nt_x_43 + il * (6 * nt), off, tmp.size() * sizeof(float));
        }
    }
    return true;
}

void substrate_edit_set_probe(int32_t site, int32_t layer, int32_t slot, float scale, const float * delta_4096) {
    auto & st = substrate_edit::state();
    std::lock_guard<std::mutex> g(st.mu);
    st.probe_site = site;
    st.probe_layer = layer;
    st.probe_slot = slot;
    st.probe_scale = scale;
    if (delta_4096) {
        std::memcpy(st.probe_delta.data(), delta_4096, 4096 * sizeof(float));
    } else {
        st.probe_delta.fill(0.0f);
    }
}

} // extern "C"
"""

MODEL_UNEMBED_IMPL = r"""
#include "substrate-edit.h"

extern "C" bool substrate_edit_get_unembed_rows(
    const struct llama_model * model,
    const int32_t * tok_ids,
    int32_t n_toks,
    float * out_rows_4096
) {
    if (!model || !model->output || !model->output_norm || !tok_ids || !out_rows_4096 || n_toks <= 0) {
        return false;
    }
    const int64_t n_embd = model->output->ne[0];
    const int64_t n_vocab = model->output->ne[1];
    if (n_embd != 4096) return false;

    std::vector<float> norm_w((size_t)n_embd, 1.0f);
    if (model->output_norm->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(model->output_norm, norm_w.data(), 0, (size_t)n_embd * sizeof(float));
    } else {
        const size_t nb = ggml_row_size(model->output_norm->type, n_embd);
        std::vector<uint8_t> raw_n(nb);
        ggml_backend_tensor_get(model->output_norm, raw_n.data(), 0, nb);
        const auto * tr_n = ggml_get_type_traits(model->output_norm->type);
        if (!tr_n || !tr_n->to_float) return false;
        tr_n->to_float(raw_n.data(), norm_w.data(), n_embd);
    }

    const size_t row_bytes = ggml_row_size(model->output->type, n_embd);
    const size_t row_stride = model->output->nb[1];
    std::vector<uint8_t> raw_row(row_bytes);
    const auto * tr = ggml_get_type_traits(model->output->type);

    for (int32_t i = 0; i < n_toks; ++i) {
        const int32_t tid = tok_ids[i];
        if (tid < 0 || tid >= n_vocab) return false;
        float * dst = out_rows_4096 + (size_t)i * (size_t)n_embd;
        if (model->output->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(model->output, dst, (size_t)tid * row_stride, (size_t)n_embd * sizeof(float));
        } else {
            if (!tr || !tr->to_float) return false;
            ggml_backend_tensor_get(model->output, raw_row.data(), (size_t)tid * row_stride, row_bytes);
            tr->to_float(raw_row.data(), dst, n_embd);
        }
        for (int64_t j = 0; j < n_embd; ++j) {
            dst[j] *= norm_w[(size_t)j];
        }
    }
    return true;
}
"""

DAEMON_CMAKE = """set(TARGET i4-edit-daemon)
add_executable(${TARGET} edit_daemon.cpp)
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
    pub_hdr = inc / "substrate-edit.h"
    int_hdr = src / "substrate-edit-internal.hpp"

    if not int_hdr.exists():
        pub_hdr.write_text(PUBLIC_HEADER, encoding="utf-8")
        int_hdr.write_text(INTERNAL_HEADER, encoding="utf-8")

        graph_h = src / "llama-graph.h"
        replace_once(
            graph_h,
            "    std::vector<ggml_tensor *> t_moe_ids;",
            "    std::vector<ggml_tensor *> t_moe_ids;\n"
            "    std::array<ggml_tensor *, 43> t_sub_topk{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_weights{};\n"
            "    std::array<ggml_tensor *, 8>  t_sub_cap_shexp{};\n"
            "    std::array<ggml_tensor *, 8>  t_sub_cap_routed{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_sh_v{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_sh_ut{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_rt_v{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_rt_ut{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_rt_mask{};\n"
            "    std::array<ggml_tensor *, 43> t_sub_rb_bias{};\n"
            "    ggml_tensor * t_sub_probe_vec = nullptr;",
        )
        replace_once(
            graph_h,
            "    void build_h_nextn_dev() const;",
            "    void build_h_nextn_dev() const;\n    void build_edit_capture_dev() const;",
        )

        graph_cpp = src / "llama-graph.cpp"
        replace_once(
            graph_cpp,
            '#include "llama-model.h"',
            '#include "llama-model.h"\n#include "substrate-edit-internal.hpp"',
        )
        replace_once(
            graph_cpp,
            "    t_moe_ids.clear();",
            "    t_moe_ids.clear();\n"
            "    t_sub_topk.fill(nullptr);\n"
            "    t_sub_weights.fill(nullptr);\n"
            "    t_sub_cap_shexp.fill(nullptr);\n"
            "    t_sub_cap_routed.fill(nullptr);\n"
            "    t_sub_sh_v.fill(nullptr);\n"
            "    t_sub_sh_ut.fill(nullptr);\n"
            "    t_sub_rt_v.fill(nullptr);\n"
            "    t_sub_rt_ut.fill(nullptr);\n"
            "    t_sub_rt_mask.fill(nullptr);\n"
            "    t_sub_rb_bias.fill(nullptr);\n"
            "    t_sub_probe_vec = nullptr;",
        )

        # Hook A: Shared expert in build_ffn (capture SwiGLU h_shexp + apply SITE_SHARED_DOWN & probe site 1)
        replace_once(
            graph_cpp,
            '        cb(cur, "ffn_gate_par", il);\n    }\n\n    if (down) {\n        cur = build_lora_mm(down, cur);\n    }',
            '        cb(cur, "ffn_gate_par", il);\n    }\n\n'
            '    ggml_tensor * sub_h_shexp = cur;\n'
            '    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 35 && il < 43 && n_tokens >= 1 && n_tokens <= 64) {\n'
            '        res->t_sub_cap_shexp[(size_t)(il - 35)] = sub_h_shexp;\n'
            '    }\n'
            '    if (down) {\n'
            '        cur = build_lora_mm(down, cur);\n'
            '        if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 43) {\n'
            '            auto & st = substrate_edit::state();\n'
            '            size_t R = 0;\n'
            '            bool do_probe = false;\n'
            '            {\n'
            '                std::lock_guard<std::mutex> g(st.mu);\n'
            '                R = st.layers[(size_t)il].shared_terms.size();\n'
            '                do_probe = (n_tokens == 1 && st.probe_site == 1 && st.probe_layer == il);\n'
            '            }\n'
            '            if (R > 0) {\n'
            '                ggml_tensor * tv  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2048, (int64_t)R);\n'
            '                ggml_tensor * tut = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t)R, 4096);\n'
            '                ggml_set_input(tv);\n'
            '                ggml_set_input(tut);\n'
            '                res->t_sub_sh_v[(size_t)il]  = tv;\n'
            '                res->t_sub_sh_ut[(size_t)il] = tut;\n'
            '                ggml_tensor * c = ggml_mul_mat(ctx0, tv, sub_h_shexp);\n'
            '                ggml_tensor * d = ggml_mul_mat(ctx0, tut, c);\n'
            '                cur = ggml_add(ctx0, cur, d);\n'
            '            }\n'
            '            if (do_probe) {\n'
            '                ggml_tensor * pv = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 4096, 1);\n'
            '                ggml_set_input(pv);\n'
            '                res->t_sub_probe_vec = pv;\n'
            '                cur = ggml_add(ctx0, cur, pv);\n'
            '            }\n'
            '        }\n'
            '    }',
        )

        # Hook B: Router bias overlay (SITE_ROUTER_BIAS) before argsort_top_k
        replace_once(
            graph_cpp,
            "    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;\n    if (selected_experts == nullptr) {",
            "    // select experts\n"
            "    ggml_tensor * selected_experts = selected_experts_in;\n"
            "    if (selected_experts == nullptr && arch == LLM_ARCH_DEEPSEEK4 && il >= 3 && il < 43) {\n"
            "        auto & st = substrate_edit::state();\n"
            "        bool has_rb = false;\n"
            "        { std::lock_guard<std::mutex> g(st.mu); has_rb = st.layers[(size_t)il].has_router_bias; }\n"
            "        if (has_rb) {\n"
            "            ggml_tensor * rb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 256, 1);\n"
            "            ggml_set_input(rb);\n"
            "            res->t_sub_rb_bias[(size_t)il] = rb;\n"
            "            selection_probs = ggml_add(ctx0, selection_probs, rb);\n"
            "        }\n"
            "    }\n"
            "    if (selected_experts == nullptr) {",
        )

        # Hook C: Record selected_experts
        replace_once(
            graph_cpp,
            '    cb(selected_experts, "ffn_moe_topk", il);',
            '    cb(selected_experts, "ffn_moe_topk", il);\n'
            '    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 43 && n_tokens >= 1 && n_tokens <= 64) {\n'
            '        res->t_sub_topk[(size_t)il] = selected_experts;\n'
            '    }',
        )

        # Hook D1: Capture FP32 routed SwiGLU keys before amax cast
        replace_once(
            graph_cpp,
            '        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;',
            '        ggml_tensor * sub_h_routed_f32 = cur;\n'
            '        if (arch == LLM_ARCH_DEEPSEEK4 && il >= 35 && il < 43 && n_tokens >= 1 && n_tokens <= 64) {\n'
            '            res->t_sub_cap_routed[(size_t)(il - 35)] = sub_h_routed_f32;\n'
            '        }\n'
            '        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;',
        )

        # Hook D2: Apply SITE_ROUTED_DOWN & probe site 2 before returning experts (prior to router weighting)
        replace_once(
            graph_cpp,
            '        if (amax_src1.scale_s) {\n'
            '            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);\n'
            '        }\n\n'
            '        return experts;',
            '        if (amax_src1.scale_s) {\n'
            '            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);\n'
            '        }\n\n'
            '        if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 43) {\n'
            '            auto & st = substrate_edit::state();\n'
            '            size_t M = 0;\n'
            '            bool do_probe = false;\n'
            '            {\n'
            '                std::lock_guard<std::mutex> g(st.mu);\n'
            '                M = st.layers[(size_t)il].routed_terms.size();\n'
            '                do_probe = (n_tokens == 1 && st.probe_site == 2 && st.probe_layer == il);\n'
            '            }\n'
            '            if (M > 0) {\n'
            '                ggml_tensor * tv   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2048, (int64_t)M);\n'
            '                ggml_tensor * tut  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t)M, 4096);\n'
            '                ggml_tensor * tmsk = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t)M, 256);\n'
            '                ggml_set_input(tv);\n'
            '                ggml_set_input(tut);\n'
            '                ggml_set_input(tmsk);\n'
            '                res->t_sub_rt_v[(size_t)il]    = tv;\n'
            '                res->t_sub_rt_ut[(size_t)il]   = tut;\n'
            '                res->t_sub_rt_mask[(size_t)il] = tmsk;\n'
            '                ggml_tensor * h_flat   = ggml_reshape_2d(ctx0, sub_h_routed_f32, 2048, 6 * n_tokens);\n'
            '                ggml_tensor * ids_c    = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids);\n'
            '                ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ids_c, 6 * n_tokens);\n'
            '                ggml_tensor * c        = ggml_mul_mat(ctx0, tv, h_flat);\n'
            '                ggml_tensor * gmask    = ggml_get_rows(ctx0, tmsk, ids_flat);\n'
            '                c = ggml_mul(ctx0, c, gmask);\n'
            '                ggml_tensor * d_flat   = ggml_mul_mat(ctx0, tut, c);\n'
            '                experts = ggml_add(ctx0, experts, ggml_reshape_3d(ctx0, d_flat, 4096, 6, n_tokens));\n'
            '            }\n'
            '            if (do_probe) {\n'
            '                ggml_tensor * pv = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 4096, 6, 1);\n'
            '                ggml_set_input(pv);\n'
            '                res->t_sub_probe_vec = pv;\n'
            '                experts = ggml_add(ctx0, experts, pv);\n'
            '            }\n'
            '        }\n\n'
            '        return experts;',
        )

        # Hook E: Record router weights
        replace_once(
            graph_cpp,
            '    if (!weight_before_ffn) {\n        experts = ggml_mul(ctx0, experts, weights);\n        cb(experts, "ffn_moe_weighted", il);\n    }',
            '    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 43 && n_tokens >= 1 && n_tokens <= 64) {\n'
            '        res->t_sub_weights[(size_t)il] = weights;\n'
            '    }\n'
            '    if (!weight_before_ffn) {\n        experts = ggml_mul(ctx0, experts, weights);\n        cb(experts, "ffn_moe_weighted", il);\n    }',
        )

        graph_cpp.write_text(graph_cpp.read_text(encoding="utf-8") + "\n" + GRAPH_CPP_IMPL, encoding="utf-8")

        model_cpp = src / "llama-model.cpp"
        replace_once(
            model_cpp,
            "    llm->build_h_nextn_dev();",
            "    llm->build_h_nextn_dev();\n\n    llm->build_edit_capture_dev();",
        )
        model_cpp.write_text(model_cpp.read_text(encoding="utf-8") + "\n" + MODEL_UNEMBED_IMPL, encoding="utf-8")

        ctx_cpp = src / "llama-context.cpp"
        replace_once(
            ctx_cpp,
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());",
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors()) + 80u*model.hparams.n_layer_all;",
        )

        tools_cmake = root / "tools" / "CMakeLists.txt"
        replace_once(
            tools_cmake,
            "    add_subdirectory(quantize)",
            "    add_subdirectory(quantize)\n    add_subdirectory(i4-edit-daemon)",
        )

    daemon_dir = root / "tools" / "i4-edit-daemon"
    daemon_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(daemon_cpp, daemon_dir / "edit_daemon.cpp")
    (daemon_dir / "CMakeLists.txt").write_text(DAEMON_CMAKE, encoding="utf-8")


if __name__ == "__main__":
    patch_tree(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
