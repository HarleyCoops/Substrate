"""Patch a fresh copy of the pinned reference llama.cpp tree.

Two changes, each one active only when its environment variable is set:
  I4_DEMAND_PAGE  the loader does not ask the kernel to read the full file.
  I4_ROUTES       path of a CSV file that gets the selected expert IDs.
Without these variables the build behaves as the unpatched reference.
"""
import sys
import tarfile
from pathlib import Path
from shutil import copyfile

here = Path(__file__).resolve().parent


def replace(file, before, after):
    text = file.read_text(encoding="utf8")
    if text.count(before) != 1:
        raise ValueError(f"Unexpected pinned source: {file} {before}")
    file.write_text(text.replace(before, after), encoding="utf8")


def check_archive(path, rev):
    with tarfile.open(path) as archive:
        found = archive.pax_headers.get("comment")
    if found != rev:
        raise ValueError(f"Archive holds revision {found}, expected {rev}")
    print("Archive revision", found)


def patch(root):
    src = root/"src"
    copyfile(here/"i4-routes.hpp", src/"i4-routes.hpp")
    graph = src/"llama-graph.cpp"
    anchor = '    cb(selected_experts, "ffn_moe_topk", il);'
    replace(graph, '#include "llama-model.h"', '#include "llama-model.h"\n#include "i4-routes.hpp"')
    replace(graph, anchor, anchor + """
    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < i4_routes::max_layers &&
        selected_experts->type == GGML_TYPE_I32 && selected_experts->ne[0] <= i4_routes::max_used &&
        selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 && std::getenv("I4_ROUTES")) {
        selected_experts = ggml_map_custom1(ctx0, selected_experts,
            i4_routes::observe, 1, i4_routes::slot_id(il));
    }
""")
    loader = src/"llama-model-loader.cpp"
    replace(loader, "prefetch && use_mmap ? -1 : 0",
            'prefetch && use_mmap && !std::getenv("I4_DEMAND_PAGE") ? -1 : 0')
    replace(loader, '#include "llama-model-loader.h"',
            '#include "llama-model-loader.h"\n#include <cstdlib>')
    print("Patched", root)


if __name__ == "__main__":
    if sys.argv[1] == "--check-archive":
        check_archive(sys.argv[2], sys.argv[3])
    else:
        patch(Path(sys.argv[1]))
