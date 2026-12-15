"""Patch a fresh copy of the pinned llama.cpp tree on a 64-bit Linux host."""
import sys
from pathlib import Path
from shutil import copyfile
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from patch import install

def replace(file, before, after):
    text = file.read_text(encoding="utf8")
    if text.count(before) != 1:
        raise ValueError(f"Unexpected pinned source: {file} {before}")
    file.write_text(text.replace(before, after), encoding="utf8")

root = Path(sys.argv[1])
src = root/"src"
install(root)
copyfile(here/"router.hpp", src/"substrate-router.hpp")
graph = src/"llama-graph.cpp"
anchor = '    cb(selected_experts, "ffn_moe_topk", il);'
replace(graph, '#include "llama-model.h"', '#include "llama-model.h"\n#include "substrate-router.hpp"')
replace(graph, anchor, anchor + """
    if (arch == LLM_ARCH_INKLING2_LOOP && n_expert == 128 && n_expert_used == 8 &&
        il >= 0 && il < 48 && selected_experts->type == GGML_TYPE_I32 &&
        selected_experts->ne[0] == 8 && selected_experts->nb[0] == sizeof(int32_t) &&
        selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 &&
        std::getenv("SUBSTRATE_ROUTES")) {
        selected_experts = ggml_map_custom1(ctx0, selected_experts,
            substrate_pi::observe, 1, substrate_pi::slot_id(il));
    }
""")
replace(src/"llama-model-loader.cpp", "prefetch && use_mmap ? -1 : 0",
        'prefetch && use_mmap && !std::getenv("MINI_DEMAND_PAGE") ? -1 : 0')
replace(src/"llama-model-loader.cpp", '#include "llama-model-loader.h"',
        '#include "llama-model-loader.h"\n#include <cstdlib>')
