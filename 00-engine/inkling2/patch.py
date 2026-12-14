"""Install the Mini assembly path into a disposable, pinned llama.cpp checkout."""
import sys
from pathlib import Path

def install(root):
    src = Path(root) / "src"
    loop = src / "models/inkling2-loop.cpp"
    vocab = src / "llama-vocab.cpp"
    graph = loop.read_text(encoding="utf8")
    tokens = vocab.read_text(encoding="utf8")
    a = graph.index("    // DSpark target features are indexed")
    b = graph.index("    build_output(cur, blocks);", a)
    graph = '#include <cstdint>\nextern "C" void mini_schedule(void *, int, int, int, int);\n' + graph[:a] + """
    struct visit_t { int32_t physical, slot, pass; };
    static_assert(sizeof(visit_t) == 12);
    std::vector<visit_t> plan(n_layer);
    mini_schedule(plan.data(), m.n_phys, start, end, m.n_passes);
    ggml_tensor * prelude = nullptr;
    ggml_tensor * bank_out = nullptr;
    std::vector<ggml_tensor *> saved, bank;
    int visit = 0;
    for (const auto & row : plan) {
        const int ip = row.physical;
        if (ip == start) {
            if (!row.pass) {
                prelude = cur;
                saved = blocks;
            } else {
                bank.assign(blocks.begin() + saved.size() + 1, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = saved;
            }
        }
        res->t_layer_inp[visit++] = cur;
        if (row.pass) {
            const auto & ctrl = m.loop_layers[ip - start];
            cur = build_layer(row.slot, ip, cur, blocks,
                              mix(bank, bank_out, ctrl.msg_query), &ctrl);
        } else {
            cur = build_layer(row.slot, ip, cur, blocks);
        }
    }
""" + graph[b:]
    a = tokens.index("            for (int i = 1; i < (int) symbols.size();", tokens.index("struct llm_tokenizer_bpe_session"))
    b = tokens.index("            // add the finished tokens", a)
    tokens = '#include <cstdint>\nextern "C" int mini_merge(uint32_t *, int32_t *, int);\n' + tokens[:a] + """
            // Keep the heap for pathological long words (quadratic scan otherwise).
            if (tok_pre == LLAMA_VOCAB_PRE_TYPE_GPT4O && vocab.get_ignore_merges()
                    && symbols.size() > 1 && symbols.size() <= 512) {
                int n = (int) symbols.size();
                std::vector<uint32_t> lengths(n);
                std::vector<int32_t> ranks(n, -1);
                for (int j = 0; j < n; ++j) lengths[j] = symbols[j].n;
                auto refresh = [&](int first, int last) {
                    const char * p = word.data();
                    for (int j = 0; j < last && j+1 < n; ++j) {
                        if (j >= first) {
                            ranks[j] = vocab.find_bpe_rank(std::string_view(p, lengths[j]),
                                std::string_view(p + lengths[j], lengths[j+1]));
                        }
                        p += lengths[j];
                    }
                };
                refresh(0, n);
                while (n > 1) {
                    int j = mini_merge(lengths.data(), ranks.data(), n);
                    if (j < 0) break;
                    --n;
                    refresh(j-1, j+1);
                }
                symbols.resize(n);
                const char * p = word.data();
                for (int j = 0; j < n; ++j) {
                    symbols[j].text = p;
                    symbols[j].n = lengths[j];
                    p += lengths[j];
                }
            } else {
""" + tokens[a:b] + "            }\n" + tokens[b:]
    loop.write_text(graph, encoding="utf8")
    vocab.write_text(tokens, encoding="utf8")
    with (src / "CMakeLists.txt").open("a") as cm:
        cm.write('\ntarget_sources(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/mini.o")\n')

if __name__ == "__main__":
    install(sys.argv[1])
