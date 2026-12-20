// Reference oracle CLI linked against pinned llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a).
// Supports exact token-ID or text prompt input, greedy decoding, and raw FP32 logit dumps.

#include "llama.h"

#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

static std::vector<llama_token> parse_token_csv(const std::string & csv) {
    std::vector<llama_token> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        out.push_back(static_cast<llama_token>(std::stoi(item)));
    }
    return out;
}

static llama_token argmax_f32(const float * logits, int32_t n_vocab) {
    int32_t best_idx = 0;
    float best_val = -INFINITY;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && (best_val == -INFINITY || v > best_val)) {
            best_val = v;
            best_idx = i;
        }
    }
    return static_cast<llama_token>(best_idx);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    std::string prompt_text;
    std::string tokens_csv;
    std::string dump_logits_path;
    std::string kv_type_str = "f16";
    int32_t n_predict = 8;
    int32_t n_threads = 4;
    int32_t n_ctx_arg = 0;
    int32_t n_batch_arg = 0;
    bool use_mmap = true;
    bool stop_on_eos = true;
    bool sequential_prefill = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") {
            model_path = next_val();
        } else if (a == "-p" || a == "--prompt") {
            prompt_text = next_val();
        } else if (a == "--tokens") {
            tokens_csv = next_val();
        } else if (a == "-n" || a == "--n-predict") {
            n_predict = std::stoi(next_val());
        } else if (a == "-t" || a == "--threads") {
            n_threads = std::stoi(next_val());
        } else if (a == "-c" || a == "--ctx-size") {
            n_ctx_arg = std::stoi(next_val());
        } else if (a == "-b" || a == "--batch-size") {
            n_batch_arg = std::stoi(next_val());
        } else if (a == "--dump-logits") {
            dump_logits_path = next_val();
        } else if (a == "--kv-type") {
            kv_type_str = next_val();
        } else if (a == "--no-mmap") {
            use_mmap = false;
        } else if (a == "--mmap") {
            use_mmap = true;
        } else if (a == "--ignore-eos") {
            stop_on_eos = false;
        } else if (a == "--sequential-prefill") {
            sequential_prefill = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (model_path.empty() || (prompt_text.empty() && tokens_csv.empty())) {
        std::fprintf(stderr,
            "usage: i4-oracle -m <model.gguf> (--tokens id0,id1,... | --prompt <text>) "
            "[-n N] [-t T] [-c CTX] [--kv-type f16|f32] [--dump-logits out.f32] [--ignore-eos]\n");
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mparams.use_extra_bufts = false;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "i4-oracle: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens;
    if (!tokens_csv.empty()) {
        prompt_tokens = parse_token_csv(tokens_csv);
    } else {
        const int32_t needed = -llama_tokenize(
            vocab, prompt_text.c_str(), static_cast<int32_t>(prompt_text.size()), nullptr, 0, true, true);
        if (needed <= 0) {
            std::fprintf(stderr, "i4-oracle: tokenization returned %d\n", needed);
            llama_model_free(model);
            return 1;
        }
        prompt_tokens.resize(static_cast<size_t>(needed));
        const int32_t got = llama_tokenize(
            vocab, prompt_text.c_str(), static_cast<int32_t>(prompt_text.size()),
            prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, true);
        if (got < 0) {
            std::fprintf(stderr, "i4-oracle: failed to tokenize prompt\n");
            llama_model_free(model);
            return 1;
        }
    }

    if (prompt_tokens.empty()) {
        std::fprintf(stderr, "i4-oracle: empty prompt token list\n");
        llama_model_free(model);
        return 1;
    }

    const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
    const int32_t min_ctx = n_prompt + std::max<int32_t>(n_predict, 1) + 16;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx_arg > 0 ? std::max(n_ctx_arg, min_ctx) : std::max(512, min_ctx));
    const int32_t eff_batch = n_batch_arg > 0 ? n_batch_arg : std::max<int32_t>(512, n_prompt);
    cparams.n_batch = static_cast<uint32_t>(eff_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min<int32_t>(eff_batch, 512));
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (kv_type_str == "f32") {
        cparams.type_k = GGML_TYPE_F32;
        cparams.type_v = GGML_TYPE_F32;
    } else if (kv_type_str == "f16") {
        cparams.type_k = GGML_TYPE_F16;
        cparams.type_v = GGML_TYPE_F16;
    } else {
        std::fprintf(stderr, "i4-oracle: unsupported --kv-type %s\n", kv_type_str.c_str());
        llama_model_free(model);
        return 2;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "i4-oracle: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    const auto t_prompt_start = std::chrono::steady_clock::now();
    if (sequential_prefill) {
        for (int32_t i = 0; i < n_prompt; ++i) {
            batch_set_tokens(batch, &prompt_tokens[static_cast<size_t>(i)], 1, i);
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                std::fprintf(stderr, "i4-oracle: prefill failed at pos %d (rc=%d)\n", i, rc);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
        }
    } else {
        int32_t offset = 0;
        while (offset < n_prompt) {
            const int32_t chunk = std::min<int32_t>(eff_batch, n_prompt - offset);
            batch_set_tokens(batch, prompt_tokens.data() + offset, chunk, offset);
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                std::fprintf(stderr, "i4-oracle: prefill failed at offset %d (rc=%d)\n", offset, rc);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
            offset += chunk;
        }
    }
    llama_synchronize(ctx);
    const auto t_prompt_end = std::chrono::steady_clock::now();

    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        std::fprintf(stderr, "i4-oracle: null prefill logits\n");
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "i4-oracle: failed to open %s\n", dump_logits_path.c_str());
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        out.write(reinterpret_cast<const char *>(logits), static_cast<std::streamsize>(n_vocab * sizeof(float)));
        out.close();
    }

    std::vector<llama_token> generated;
    int32_t decode_steps = 0;
    const auto t_gen_start = std::chrono::steady_clock::now();

    if (n_predict > 0) {
        llama_token tok = argmax_f32(logits, n_vocab);
        generated.push_back(tok);

        int32_t cur_pos = n_prompt;
        for (int32_t step = 1; step < n_predict; ++step) {
            if (stop_on_eos && llama_vocab_is_eog(vocab, tok)) {
                break;
            }
            batch_set_tokens(batch, &tok, 1, cur_pos);
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                std::fprintf(stderr, "i4-oracle: decode failed at pos %d (rc=%d)\n", cur_pos, rc);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
            llama_synchronize(ctx);
            ++cur_pos;
            ++decode_steps;
            const float * step_logits = llama_get_logits_ith(ctx, -1);
            tok = argmax_f32(step_logits, n_vocab);
            generated.push_back(tok);
            if (stop_on_eos && llama_vocab_is_eog(vocab, tok)) {
                break;
            }
        }
    }
    const auto t_gen_end = std::chrono::steady_clock::now();

    const double prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();
    const double gen_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    const double prompt_s_per_tok = n_prompt > 0 ? (prompt_ms / 1000.0) / static_cast<double>(n_prompt) : 0.0;
    const double gen_s_per_tok = decode_steps > 0 ? (gen_ms / 1000.0) / static_cast<double>(decode_steps) : 0.0;

    std::printf("{\n");
    std::printf("  \"vocab_size\": %d,\n", n_vocab);
    std::printf("  \"kv_type\": \"%s\",\n", kv_type_str.c_str());
    std::printf("  \"prompt_token_ids\": [");
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        if (i > 0) std::printf(", ");
        std::printf("%d", static_cast<int>(prompt_tokens[i]));
    }
    std::printf("],\n");
    std::printf("  \"generated_token_ids\": [");
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) std::printf(", ");
        std::printf("%d", static_cast<int>(generated[i]));
    }
    std::printf("],\n");
    std::printf("  \"prompt_ms\": %.6f,\n", prompt_ms);
    std::printf("  \"generation_ms\": %.6f,\n", gen_ms);
    std::printf("  \"generation_decode_steps\": %d,\n", decode_steps);
    std::printf("  \"prompt_seconds_per_token\": %.9f,\n", prompt_s_per_tok);
    std::printf("  \"generation_seconds_per_token\": %.9f\n", gen_s_per_tok);
    std::printf("}\n");

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
