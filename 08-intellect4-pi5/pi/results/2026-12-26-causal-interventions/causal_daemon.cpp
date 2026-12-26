#include "llama.h"
#include "substrate-causal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using json = nlohmann::json;

static int32_t argmax_f32(const float * v, int32_t n) {
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best = i;
        }
    }
    return best;
}

struct DistMetrics {
    int32_t argmax_id = 0;
    float   argmax_logit = 0.0f;
    double  log_z = 0.0;
    double  kl_base_to_cur = 0.0;
    float   max_abs_logit_diff = 0.0f;
    double  l2_logit_diff = 0.0;
};

static double compute_log_z(const float * lg, int32_t n) {
    double m = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n; ++i) {
        if ((double)lg[i] > m) m = (double)lg[i];
    }
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += std::exp((double)lg[i] - m);
    }
    return m + std::log(s);
}

static DistMetrics compare_logits(const float * base_lg, double base_log_z, const float * cur_lg, int32_t n) {
    DistMetrics out;
    out.argmax_id = argmax_f32(cur_lg, n);
    out.argmax_logit = cur_lg[out.argmax_id];
    out.log_z = compute_log_z(cur_lg, n);
    double kl = 0.0;
    double sq = 0.0;
    float max_d = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        const double lb = (double)base_lg[i] - base_log_z;
        const double lc = (double)cur_lg[i] - out.log_z;
        const double pb = std::exp(lb);
        if (pb > 1e-30) {
            kl += pb * (lb - lc);
        }
        const float d = std::fabs(cur_lg[i] - base_lg[i]);
        if (d > max_d) max_d = d;
        sq += (double)d * (double)d;
    }
    out.kl_base_to_cur = kl;
    out.max_abs_logit_diff = max_d;
    out.l2_logit_diff = std::sqrt(sq);
    return out;
}

static std::vector<std::pair<int32_t, float>> topk_logits(const float * lg, int32_t n, int32_t k) {
    std::vector<std::pair<int32_t, float>> top;
    top.reserve((size_t)k + 1);
    for (int32_t i = 0; i < n; ++i) {
        const float val = lg[i];
        if ((int32_t)top.size() < k) {
            top.emplace_back(i, val);
            if ((int32_t)top.size() == k) {
                std::sort(top.begin(), top.end(), [](auto & a, auto & b) { return a.second > b.second; });
            }
        } else if (val > top.back().second) {
            top.back() = {i, val};
            for (int32_t j = k - 1; j > 0 && top[j].second > top[j - 1].second; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    std::sort(top.begin(), top.end(), [](auto & a, auto & b) { return a.second > b.second; });
    return top;
}

int main(int argc, char ** argv) {
    std::string model_path;
    int32_t n_ctx = 4096;
    int32_t n_batch = 512;
    int32_t n_threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-c" || a == "--ctx-size") && i + 1 < argc) n_ctx = std::stoi(argv[++i]);
        else if ((a == "-b" || a == "--batch-size") && i + 1 < argc) n_batch = std::stoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) n_threads = std::stoi(argv[++i]);
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: i4-causal-daemon -m <gguf>\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.use_extra_bufts = false;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_batch;
    cparams.n_ubatch = (uint32_t)n_batch;
    cparams.n_seq_max = 2;
    cparams.kv_unified = true;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.n_outputs_max = (uint32_t)n_batch;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to init ctx\n");
        return 1;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    std::cout << json{{"status", "ready"}, {"vocab_size", n_vocab}, {"n_ctx", n_ctx}}.dump() << std::endl;

    std::vector<float> base_logits((size_t)n_vocab, 0.0f);
    double base_log_z = 0.0;
    int32_t base_routes[43 * 6] = {0};
    bool has_base = false;

    auto eval_tokens = [&](llama_seq_id seq_id, const std::vector<int32_t> & toks, int32_t pos_start, int32_t chunk_sz) -> int32_t {
        int32_t off = 0;
        const int32_t total = (int32_t)toks.size();
        int32_t last_bidx = -1;
        while (off < total) {
            const int32_t ch = std::min(chunk_sz, total - off);
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < ch; ++i) {
                const int32_t bidx = llama_batch_ext_add_token(batch, seq_id, toks[(size_t)(off + i)]);
                const llama_pos p = pos_start + off + i;
                llama_batch_ext_set_pos(batch, bidx, &p);
                if (off + i == total - 1) {
                    llama_batch_ext_set_output_logits(batch, bidx, true);
                    last_bidx = bidx;
                }
            }
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) return -1;
            off += ch;
        }
        llama_synchronize(ctx);
        return last_bidx;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json req = json::parse(line);
        const std::string cmd = req.at("cmd").get<std::string>();

        if (cmd == "quit") {
            std::cout << json{{"ok", true}}.dump() << std::endl;
            break;
        } else if (cmd == "prefill_prefix") {
            // Prefills tokens monotonically onto frozen checkpoint seq_id=0 with causal graph disabled.
            substrate_causal_config cfg = { false, -1, 0, -1, -1, 1.0f };
            substrate_causal_set_config(&cfg);
            const auto toks = req.at("tokens").get<std::vector<int32_t>>();
            const int32_t chunk_sz = req.value("chunk_size", 64);
            const int32_t pos_start = req.value("pos_start", 0);
            const bool clear_all = req.value("clear_all", pos_start == 0);
            if (clear_all) {
                llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            } else {
                // Ensure scratch seq 1 does not share tail cells with seq 0 before extending seq 0
                llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            }
            if (toks.empty()) {
                std::cout << json{{"ok", true}, {"pos_end", pos_start}}.dump() << std::endl;
                continue;
            }
            const int32_t bidx = eval_tokens(0, toks, pos_start, chunk_sz);
            if (bidx < 0) {
                std::cout << json{{"ok", false}, {"error", "prefill_failed"}}.dump() << std::endl;
            } else {
                std::cout << json{{"ok", true}, {"pos_end", pos_start + (int32_t)toks.size()}}.dump() << std::endl;
            }
        } else if (cmd == "eval_step") {
            // Clones frozen prefix seq 0 -> scratch seq 1 (zero-copy CoW for hybrid KV + CSA/LID + idx),
            // then evaluates ONE token at `pos` on seq 1 with specified causal config.
            const int32_t tok = req.at("token").get<int32_t>();
            const int32_t pos = req.at("pos").get<int32_t>();
            const bool save_as_base = req.value("save_as_baseline", false);
            const bool return_norms = req.value("return_norms", false);
            const bool return_routes = req.value("return_routes", false);
            const auto tracked_toks = req.value("tracked_tokens", std::vector<int32_t>{});

            substrate_causal_config cfg;
            cfg.graph_enabled   = req.value("graph_enabled", true);
            cfg.target_layer    = req.value("target_layer", -1);
            cfg.mode            = req.value("mode", 0);
            cfg.leaving_or_slot = req.value("leaving_or_slot", -1);
            cfg.entering_id     = req.value("entering_id", -1);
            cfg.scale           = req.value("scale", 1.0f);
            substrate_causal_set_config(&cfg);

            llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            if (pos > 0) {
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            }
            const int32_t bidx = eval_tokens(1, {tok}, pos, 1);
            if (bidx < 0) {
                std::cout << json{{"ok", false}, {"error", "eval_step_failed"}}.dump() << std::endl;
                continue;
            }
            const float * lg = llama_get_logits_ith(ctx, bidx);
            int32_t cur_routes[43 * 6] = {0};
            substrate_causal_copy_last_routes(cur_routes);

            if (save_as_base) {
                std::memcpy(base_logits.data(), lg, (size_t)n_vocab * sizeof(float));
                base_log_z = compute_log_z(lg, n_vocab);
                std::memcpy(base_routes, cur_routes, sizeof(cur_routes));
                has_base = true;
            }

            DistMetrics dm;
            if (has_base) {
                dm = compare_logits(base_logits.data(), base_log_z, lg, n_vocab);
            } else {
                dm.argmax_id = argmax_f32(lg, n_vocab);
                dm.argmax_logit = lg[dm.argmax_id];
                dm.log_z = compute_log_z(lg, n_vocab);
            }

            // Count downstream route flips vs baseline for layers > target_layer (and across all learned layers 3..42)
            int32_t total_learned_set_flips = 0;
            int32_t downstream_set_flips = 0;
            int32_t downstream_slot_swaps = 0;
            int32_t target_layer_swaps = 0;
            if (has_base) {
                for (int l = 3; l < 43; ++l) {
                    int shared = 0;
                    for (int a = 0; a < 6; ++a) {
                        for (int b = 0; b < 6; ++b) {
                            if (base_routes[l * 6 + a] == cur_routes[l * 6 + b]) {
                                ++shared;
                                break;
                            }
                        }
                    }
                    const int swaps = 6 - shared;
                    if (swaps > 0) {
                        ++total_learned_set_flips;
                        if (cfg.target_layer >= 0 && l > cfg.target_layer) {
                            ++downstream_set_flips;
                            downstream_slot_swaps += swaps;
                        }
                    }
                    if (l == cfg.target_layer) {
                        target_layer_swaps = swaps;
                    }
                }
            }

            json j_tracked = json::object();
            for (int32_t tid : tracked_toks) {
                if (tid >= 0 && tid < n_vocab) {
                    const double lp_cur = (double)lg[tid] - dm.log_z;
                    const double lp_base = has_base ? ((double)base_logits[(size_t)tid] - base_log_z) : lp_cur;
                    j_tracked[std::to_string(tid)] = {
                        {"logit", lg[tid]},
                        {"logp", lp_cur},
                        {"prob", std::exp(lp_cur)},
                        {"D_drop_nats", lp_base - lp_cur},
                    };
                }
            }

            auto top5 = topk_logits(lg, n_vocab, 5);
            json j_top5 = json::array();
            for (auto & pr : top5) {
                j_top5.push_back({{"id", pr.first}, {"logit", pr.second}, {"prob", std::exp((double)pr.second - dm.log_z)}});
            }

            json resp = {
                {"ok", true},
                {"pos", pos},
                {"argmax_id", dm.argmax_id},
                {"argmax_logit", dm.argmax_logit},
                {"kl_nats", dm.kl_base_to_cur},
                {"max_abs_logit_diff", dm.max_abs_logit_diff},
                {"l2_logit_diff", dm.l2_logit_diff},
                {"total_learned_set_flips", total_learned_set_flips},
                {"downstream_set_flips", downstream_set_flips},
                {"downstream_slot_swaps", downstream_slot_swaps},
                {"target_layer_swaps", target_layer_swaps},
                {"top5", j_top5},
                {"tracked", j_tracked},
            };

            if (return_routes) {
                json jr = json::array();
                for (int l = 0; l < 43; ++l) {
                    json row = json::array();
                    for (int k = 0; k < 6; ++k) row.push_back(cur_routes[l * 6 + k]);
                    jr.push_back(row);
                }
                resp["routes"] = jr;
            }
            if (return_norms) {
                float rn[43 * 6] = {0};
                float rw[43 * 6] = {0};
                substrate_causal_copy_last_norms(rn, rw);
                json jn = json::array();
                json jw = json::array();
                for (int l = 0; l < 43; ++l) {
                    json rn_l = json::array();
                    json rw_l = json::array();
                    for (int k = 0; k < 6; ++k) {
                        rn_l.push_back(rn[l * 6 + k]);
                        rw_l.push_back(rw[l * 6 + k]);
                    }
                    jn.push_back(rn_l);
                    jw.push_back(rw_l);
                }
                resp["raw_norms"] = jn;
                resp["router_weights"] = jw;
            }
            std::cout << resp.dump() << std::endl;
        } else if (cmd == "propagate_from_swap") {
            // Replay tokens[0..N-1] one by one from pos_start, applying the causal config ONLY at `inject_pos`,
            // then running unperturbed for all positions > inject_pos so KV ripple propagates naturally!
            const auto toks = req.at("tokens").get<std::vector<int32_t>>();
            const int32_t pos_start = req.value("pos_start", 0);
            const int32_t inject_pos = req.at("inject_pos").get<int32_t>();
            const bool save_base_traj = req.value("save_base_traj", false);

            substrate_causal_config inject_cfg;
            inject_cfg.graph_enabled   = req.value("graph_enabled", true);
            inject_cfg.target_layer    = req.value("target_layer", -1);
            inject_cfg.mode            = req.value("mode", 0);
            inject_cfg.leaving_or_slot = req.value("leaving_or_slot", -1);
            inject_cfg.entering_id     = req.value("entering_id", -1);
            inject_cfg.scale           = req.value("scale", 1.0f);

            substrate_causal_config clean_cfg = { false, -1, 0, -1, -1, 1.0f };

            // Maintain static trajectory buffer for comparison across calls
            static std::vector<std::array<int32_t, 43 * 6>> base_traj_routes;
            static std::vector<int32_t> base_traj_argmax;
            static std::vector<float> base_end_logits;
            static double base_end_log_z = 0.0;

            if (save_base_traj) {
                base_traj_routes.clear();
                base_traj_argmax.clear();
            }

            llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            if (pos_start > 0) {
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            }

            json per_pos = json::array();
            int32_t total_argmax_flips = 0;
            int32_t total_learned_flips_after = 0;
            const float * last_lg = nullptr;

            for (size_t idx = 0; idx < toks.size(); ++idx) {
                const int32_t cur_p = pos_start + (int32_t)idx;
                if (cur_p == inject_pos) {
                    substrate_causal_set_config(&inject_cfg);
                } else {
                    substrate_causal_set_config(&clean_cfg);
                }
                const int32_t bidx = eval_tokens(1, {toks[idx]}, cur_p, 1);
                if (bidx < 0) {
                    std::cout << json{{"ok", false}, {"error", "prop_failed"}, {"pos", cur_p}}.dump() << std::endl;
                    goto next_cmd;
                }
                last_lg = llama_get_logits_ith(ctx, bidx);
                const int32_t am = argmax_f32(last_lg, n_vocab);
                std::array<int32_t, 43 * 6> r{};
                substrate_causal_copy_last_routes(r.data());

                if (save_base_traj) {
                    base_traj_routes.push_back(r);
                    base_traj_argmax.push_back(am);
                    if (idx + 1 == toks.size()) {
                        base_end_logits.assign(last_lg, last_lg + n_vocab);
                        base_end_log_z = compute_log_z(last_lg, n_vocab);
                    }
                } else if (idx < base_traj_routes.size()) {
                    int set_flips = 0;
                    int slot_swaps = 0;
                    for (int l = 3; l < 43; ++l) {
                        int sh = 0;
                        for (int a = 0; a < 6; ++a) {
                            for (int b = 0; b < 6; ++b) {
                                if (base_traj_routes[idx][l * 6 + a] == r[l * 6 + b]) { ++sh; break; }
                            }
                        }
                        if (sh < 6) {
                            ++set_flips;
                            slot_swaps += (6 - sh);
                        }
                    }
                    const bool am_flip = (am != base_traj_argmax[idx]);
                    if (cur_p > inject_pos) {
                        total_learned_flips_after += set_flips;
                        if (am_flip) ++total_argmax_flips;
                    }
                    per_pos.push_back({
                        {"pos", cur_p},
                        {"learned_set_flips", set_flips},
                        {"learned_slot_swaps", slot_swaps},
                        {"argmax_id", am},
                        {"base_argmax_id", base_traj_argmax[idx]},
                        {"argmax_flipped", am_flip},
                    });
                }
            }

            if (save_base_traj) {
                std::cout << json{{"ok", true}, {"saved_positions", base_traj_routes.size()}}.dump() << std::endl;
            } else {
                DistMetrics end_dm = compare_logits(base_end_logits.data(), base_end_log_z, last_lg, n_vocab);
                std::cout << json{
                    {"ok", true},
                    {"inject_pos", inject_pos},
                    {"total_learned_flips_after_inject", total_learned_flips_after},
                    {"total_argmax_flips_after_inject", total_argmax_flips},
                    {"end_pos_kl_nats", end_dm.kl_base_to_cur},
                    {"end_pos_max_abs_logit_diff", end_dm.max_abs_logit_diff},
                    {"end_pos_argmax_id", end_dm.argmax_id},
                    {"per_pos", per_pos},
                }.dump() << std::endl;
            }
        } else if (cmd == "rollout_from_swap") {
            // Clones seq 0 -> seq 1, runs prompt_tail from pos_start (injecting causal config ONLY at inject_pos),
            // then performs free-running greedy autoregressive decoding for n_gen tokens (stopping on eos_ids if given).
            const auto tail = req.at("prompt_tail").get<std::vector<int32_t>>();
            const int32_t pos_start = req.value("pos_start", 0);
            const int32_t inject_pos = req.at("inject_pos").get<int32_t>();
            const int32_t n_gen = req.value("n_gen", 64);

            substrate_causal_config inject_cfg;
            inject_cfg.graph_enabled   = req.value("graph_enabled", true);
            inject_cfg.target_layer    = req.value("target_layer", -1);
            inject_cfg.mode            = req.value("mode", 0);
            inject_cfg.leaving_or_slot = req.value("leaving_or_slot", -1);
            inject_cfg.entering_id     = req.value("entering_id", -1);
            inject_cfg.scale           = req.value("scale", 1.0f);
            substrate_causal_config clean_cfg = { false, -1, 0, -1, -1, 1.0f };

            llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            if (pos_start > 0) {
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            }

            const float * last_lg = nullptr;
            int32_t cur_p = pos_start;
            for (size_t idx = 0; idx < tail.size(); ++idx, ++cur_p) {
                if (cur_p == inject_pos) {
                    substrate_causal_set_config(&inject_cfg);
                } else {
                    substrate_causal_set_config(&clean_cfg);
                }
                const int32_t bidx = eval_tokens(1, {tail[idx]}, cur_p, 1);
                if (bidx < 0) {
                    std::cout << json{{"ok", false}, {"error", "rollout_tail_failed"}, {"pos", cur_p}}.dump() << std::endl;
                    goto next_cmd;
                }
                last_lg = llama_get_logits_ith(ctx, bidx);
            }

            std::vector<int32_t> gen_ids;
            gen_ids.reserve((size_t)n_gen);
            if (last_lg && n_gen > 0) {
                int32_t next_tok = argmax_f32(last_lg, n_vocab);
                gen_ids.push_back(next_tok);
                substrate_causal_set_config(&clean_cfg);
                for (int32_t step = 1; step < n_gen; ++step, ++cur_p) {
                    const int32_t bidx = eval_tokens(1, {next_tok}, cur_p, 1);
                    if (bidx < 0) {
                        std::cout << json{{"ok", false}, {"error", "rollout_gen_failed"}, {"pos", cur_p}}.dump() << std::endl;
                        goto next_cmd;
                    }
                    last_lg = llama_get_logits_ith(ctx, bidx);
                    next_tok = argmax_f32(last_lg, n_vocab);
                    gen_ids.push_back(next_tok);
                }
            }
            std::cout << json{{"ok", true}, {"generated_ids", gen_ids}}.dump() << std::endl;
        }
        next_cmd:;
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
