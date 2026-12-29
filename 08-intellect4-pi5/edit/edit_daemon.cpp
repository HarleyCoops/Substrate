#include "llama.h"
#include "substrate-edit.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

static double compute_kl(const float * base_lg, double base_log_z, const float * cur_lg, double cur_log_z, int32_t n, float * out_max_diff) {
    double kl = 0.0;
    float max_d = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        const double lb = (double)base_lg[i] - base_log_z;
        const double lc = (double)cur_lg[i] - cur_log_z;
        const double pb = std::exp(lb);
        if (pb > 1e-30) {
            kl += pb * (lb - lc);
        }
        const float d = std::fabs(cur_lg[i] - base_lg[i]);
        if (d > max_d) max_d = d;
    }
    if (out_max_diff) *out_max_diff = max_d;
    return kl;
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

static bool write_bin_file(const std::string & path, const void * data, size_t nbytes, bool append = false) {
    std::ofstream ofs(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(data), (std::streamsize)nbytes);
    return (bool)ofs;
}

static bool read_bin_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize((size_t)sz);
    ifs.seekg(0);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char *>(out.data()), sz);
    }
    return (bool)ifs;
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
        std::fprintf(stderr, "usage: i4-edit-daemon -m <gguf>\n");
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
        } else if (cmd == "clear_patches") {
            substrate_edit_clear_patches();
            std::cout << json{{"ok", true}, {"records", 0}}.dump() << std::endl;
        } else if (cmd == "load_patch") {
            const std::string path = req.at("path").get<std::string>();
            std::vector<uint8_t> blob;
            if (!read_bin_file(path, blob)) {
                std::cout << json{{"ok", false}, {"error", "read_failed"}}.dump() << std::endl;
                continue;
            }
            const int32_t rc = substrate_edit_load_subp_bytes(blob.data(), blob.size());
            if (rc < 0) {
                std::cout << json{{"ok", false}, {"error", "invalid_subp"}, {"code", rc}}.dump() << std::endl;
            } else {
                std::cout << json{{"ok", true}, {"records", rc}}.dump() << std::endl;
            }
        } else if (cmd == "unembed_rows") {
            const auto tids = req.at("token_ids").get<std::vector<int32_t>>();
            const std::string out_bin = req.at("out_bin").get<std::string>();
            std::vector<float> rows(tids.size() * 4096u);
            if (!substrate_edit_get_unembed_rows(model, tids.data(), (int32_t)tids.size(), rows.data()) ||
                !write_bin_file(out_bin, rows.data(), rows.size() * sizeof(float), false)) {
                std::cout << json{{"ok", false}, {"error", "unembed_failed"}}.dump() << std::endl;
            } else {
                std::cout << json{{"ok", true}, {"n_rows", (int32_t)tids.size()}}.dump() << std::endl;
            }
        } else if (cmd == "collect_cov") {
            // Streams sequences through chunk_size <= 64 with capture enabled, appending SwiGLU keys to binary files.
            const auto seqs = req.at("sequences").get<std::vector<std::vector<int32_t>>>();
            const auto layers = req.at("layers").get<std::vector<int32_t>>();
            const std::string out_dir = req.at("out_dir").get<std::string>();
            const bool save_routed = req.value("save_routed", false);

            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            substrate_edit_set_capture(true);

            // Truncate output files
            for (int32_t l : layers) {
                write_bin_file(out_dir + "/shexp_L" + std::to_string(l) + ".f32", nullptr, 0, false);
                if (save_routed) {
                    write_bin_file(out_dir + "/routed_L" + std::to_string(l) + ".f32", nullptr, 0, false);
                    write_bin_file(out_dir + "/eids_L" + std::to_string(l) + ".i32", nullptr, 0, false);
                }
            }

            int64_t total_toks = 0;
            std::vector<float> sh_buf(2048 * 64);
            std::vector<float> rt_buf(2048 * 6 * 64);
            std::vector<int32_t> eids_all(43 * 6 * 64);

            for (const auto & toks : seqs) {
                if (toks.empty()) continue;
                llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
                int32_t off = 0;
                const int32_t n = (int32_t)toks.size();
                while (off < n) {
                    const int32_t ch = std::min<int32_t>(64, n - off);
                    std::vector<int32_t> sub(toks.begin() + off, toks.begin() + off + ch);
                    if (eval_tokens(0, sub, off, ch) < 0) {
                        substrate_edit_set_capture(false);
                        std::cout << json{{"ok", false}, {"error", "cov_eval_failed"}}.dump() << std::endl;
                        goto next_cmd;
                    }
                    if (save_routed) {
                        substrate_edit_copy_routes(eids_all.data(), nullptr);
                    }
                    for (int32_t l : layers) {
                        if (substrate_edit_copy_shexp_keys(l, sh_buf.data())) {
                            write_bin_file(out_dir + "/shexp_L" + std::to_string(l) + ".f32",
                                           sh_buf.data(), (size_t)(2048 * ch) * sizeof(float), true);
                        }
                        if (save_routed && substrate_edit_copy_routed_keys(l, rt_buf.data())) {
                            write_bin_file(out_dir + "/routed_L" + std::to_string(l) + ".f32",
                                           rt_buf.data(), (size_t)(2048 * 6 * ch) * sizeof(float), true);
                            write_bin_file(out_dir + "/eids_L" + std::to_string(l) + ".i32",
                                           eids_all.data() + (size_t)(l * 6 * ch), (size_t)(6 * ch) * sizeof(int32_t), true);
                        }
                    }
                    total_toks += ch;
                    off += ch;
                }
            }
            substrate_edit_set_capture(false);
            std::cout << json{{"ok", true}, {"total_tokens", total_toks}}.dump() << std::endl;
        } else if (cmd == "prefill_prefix") {
            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            substrate_edit_set_capture(false);
            const auto toks = req.at("tokens").get<std::vector<int32_t>>();
            const int32_t chunk_sz = req.value("chunk_size", 64);
            const int32_t pos_start = req.value("pos_start", 0);
            const bool clear_all = req.value("clear_all", pos_start == 0);
            if (clear_all) {
                llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            } else {
                llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            }
            if (!toks.empty()) {
                if (eval_tokens(0, toks, pos_start, chunk_sz) < 0) {
                    std::cout << json{{"ok", false}, {"error", "prefill_failed"}}.dump() << std::endl;
                    continue;
                }
            }
            std::cout << json{{"ok", true}, {"pos_end", pos_start + (int32_t)toks.size()}}.dump() << std::endl;
        } else if (cmd == "capture_step") {
            // Evaluates 1 token at `pos` on scratch seq 1 cloned from seq 0, dumping SwiGLU keys & routes.
            const int32_t tok = req.at("token").get<int32_t>();
            const int32_t pos = req.at("pos").get<int32_t>();
            const auto layers = req.value("layers", std::vector<int32_t>{42});
            const std::string out_prefix = req.value("out_prefix", std::string(""));
            const auto tracked = req.value("tracked_tokens", std::vector<int32_t>{});
            const std::string dump_logits = req.value("dump_logits", std::string(""));

            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            substrate_edit_set_capture(true);
            llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            if (pos > 0) {
                llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            }
            const int32_t bidx = eval_tokens(1, {tok}, pos, 1);
            if (bidx < 0) {
                substrate_edit_set_capture(false);
                std::cout << json{{"ok", false}, {"error", "capture_step_failed"}}.dump() << std::endl;
                continue;
            }
            const float * lg = llama_get_logits_ith(ctx, bidx);
            const double log_z = compute_log_z(lg, n_vocab);
            if (!dump_logits.empty()) {
                write_bin_file(dump_logits, lg, (size_t)n_vocab * sizeof(float), false);
            }

            std::vector<int32_t> eids(43 * 6);
            std::vector<float> rw(43 * 6);
            substrate_edit_copy_routes(eids.data(), rw.data());

            if (!out_prefix.empty()) {
                std::vector<float> sh(2048);
                std::vector<float> rt(2048 * 6);
                for (int32_t l : layers) {
                    if (substrate_edit_copy_shexp_keys(l, sh.data())) {
                        write_bin_file(out_prefix + "_shexp_L" + std::to_string(l) + ".f32", sh.data(), sh.size() * sizeof(float), false);
                    }
                    if (substrate_edit_copy_routed_keys(l, rt.data())) {
                        write_bin_file(out_prefix + "_routed_L" + std::to_string(l) + ".f32", rt.data(), rt.size() * sizeof(float), false);
                    }
                }
            }
            substrate_edit_set_capture(false);

            json top_arr = json::array();
            for (const auto & kv : topk_logits(lg, n_vocab, 16)) {
                top_arr.push_back({{"id", kv.first}, {"logit", kv.second}, {"prob", std::exp((double)kv.second - log_z)}});
            }
            json tr_obj = json::object();
            for (int32_t tid : tracked) {
                if (tid >= 0 && tid < n_vocab) {
                    tr_obj[std::to_string(tid)] = {{"logit", lg[tid]}, {"prob", std::exp((double)lg[tid] - log_z)}};
                }
            }
            json l_routes = json::object();
            for (int32_t l : layers) {
                if (l >= 0 && l < 43) {
                    json ids_l = json::array();
                    json w_l = json::array();
                    for (int k = 0; k < 6; ++k) {
                        ids_l.push_back(eids[l * 6 + k]);
                        w_l.push_back(rw[l * 6 + k]);
                    }
                    l_routes[std::to_string(l)] = {{"experts", ids_l}, {"weights", w_l}};
                }
            }
            std::cout << json{
                {"ok", true},
                {"argmax_id", argmax_f32(lg, n_vocab)},
                {"log_z", log_z},
                {"top16", top_arr},
                {"tracked", tr_obj},
                {"layer_routes", l_routes}
            }.dump() << std::endl;
        } else if (cmd == "probe_delta") {
            // Sweeps scalar gains on a unit 4096-dim residual direction delta_bin at (layer, site, slot) on scratch seq 1.
            const int32_t tok = req.at("token").get<int32_t>();
            const int32_t pos = req.at("pos").get<int32_t>();
            const int32_t layer = req.at("layer").get<int32_t>();
            const int32_t site = req.at("site").get<int32_t>();
            const int32_t slot = req.value("slot", 0);
            const int32_t target_id = req.at("target_id").get<int32_t>();
            const auto scales = req.at("scales").get<std::vector<float>>();
            const std::string delta_bin = req.at("delta_bin").get<std::string>();

            std::vector<uint8_t> raw_d;
            if (!read_bin_file(delta_bin, raw_d) || raw_d.size() != 4096 * sizeof(float)) {
                std::cout << json{{"ok", false}, {"error", "bad_delta_bin"}}.dump() << std::endl;
                continue;
            }
            const float * dptr = reinterpret_cast<const float *>(raw_d.data());

            // Baseline (scale = 0 with probe disabled)
            substrate_edit_set_capture(false);
            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
            if (pos > 0) llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
            const int32_t b0 = eval_tokens(1, {tok}, pos, 1);
            if (b0 < 0) {
                std::cout << json{{"ok", false}, {"error", "probe_base_failed"}}.dump() << std::endl;
                continue;
            }
            std::vector<float> base_lg((size_t)n_vocab);
            std::memcpy(base_lg.data(), llama_get_logits_ith(ctx, b0), (size_t)n_vocab * sizeof(float));
            const double base_lz = compute_log_z(base_lg.data(), n_vocab);

            json sweep = json::array();
            for (float sc : scales) {
                substrate_edit_set_probe(site, layer, slot, sc, dptr);
                llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
                if (pos > 0) llama_memory_seq_cp(llama_get_memory(ctx), 0, 1, -1, -1);
                const int32_t bi = eval_tokens(1, {tok}, pos, 1);
                if (bi < 0) {
                    substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
                    std::cout << json{{"ok", false}, {"error", "probe_step_failed"}}.dump() << std::endl;
                    goto next_cmd;
                }
                const float * lg = llama_get_logits_ith(ctx, bi);
                const double lz = compute_log_z(lg, n_vocab);
                float max_d = 0.0f;
                const double kl = compute_kl(base_lg.data(), base_lz, lg, lz, n_vocab, &max_d);
                const auto top2 = topk_logits(lg, n_vocab, 2);
                const float t_logit = lg[target_id];
                const float runner_up = (top2[0].first == target_id) ? top2[1].second : top2[0].second;
                sweep.push_back({
                    {"scale", sc},
                    {"argmax_id", top2[0].first},
                    {"target_logit", t_logit},
                    {"target_prob", std::exp((double)t_logit - lz)},
                    {"margin", t_logit - runner_up},
                    {"kl_nats", kl},
                    {"max_abs_diff", max_d}
                });
            }
            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            std::cout << json{{"ok", true}, {"sweep", sweep}}.dump() << std::endl;
        } else if (cmd == "generate") {
            // Full greedy generation from tokens (or continuing from seq 0 if use_prefix=true)
            substrate_edit_set_probe(0, -1, 0, 0.0f, nullptr);
            const auto toks = req.at("tokens").get<std::vector<int32_t>>();
            const int32_t max_new = req.value("max_new", 32);
            const bool stop_eos = req.value("stop_eos", true);
            const std::string dump_first_logits = req.value("dump_first_logits", std::string(""));

            substrate_edit_set_capture(false);
            llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            const int32_t b0 = eval_tokens(0, toks, 0, 64);
            if (b0 < 0) {
                std::cout << json{{"ok", false}, {"error", "gen_prefill_failed"}}.dump() << std::endl;
                continue;
            }
            const float * lg = llama_get_logits_ith(ctx, b0);
            if (!dump_first_logits.empty()) {
                write_bin_file(dump_first_logits, lg, (size_t)n_vocab * sizeof(float), false);
            }
            const double first_lz = compute_log_z(lg, n_vocab);
            json first_top5 = json::array();
            for (const auto & kv : topk_logits(lg, n_vocab, 5)) {
                first_top5.push_back({{"id", kv.first}, {"logit", kv.second}, {"prob", std::exp((double)kv.second - first_lz)}});
            }

            std::vector<int32_t> gen;
            int32_t cur_tok = argmax_f32(lg, n_vocab);
            int32_t cur_pos = (int32_t)toks.size();
            if (max_new > 0) {
                gen.push_back(cur_tok);
                while ((int32_t)gen.size() < max_new) {
                    if (stop_eos && (cur_tok == 1 || cur_tok == 128016)) break;
                    const int32_t bn = eval_tokens(0, {cur_tok}, cur_pos, 1);
                    if (bn < 0) break;
                    cur_pos += 1;
                    cur_tok = argmax_f32(llama_get_logits_ith(ctx, bn), n_vocab);
                    gen.push_back(cur_tok);
                }
            }
            std::cout << json{
                {"ok", true},
                {"generated_ids", gen},
                {"first_top5", first_top5}
            }.dump() << std::endl;
        } else {
            std::cout << json{{"ok", false}, {"error", "unknown_cmd"}}.dump() << std::endl;
        }
next_cmd:;
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
