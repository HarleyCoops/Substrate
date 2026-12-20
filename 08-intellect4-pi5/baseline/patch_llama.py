"""Patch a pinned copy of llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a) for Pi 5 Gate 1 and Gate 3."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROUTER_HEADER = """#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace substrate_i4 {

inline int * layer_slot(int il) {
    static std::array<int, 128> slots = [] {
        std::array<int, 128> a{};
        for (int i = 0; i < 128; ++i) {
            a[i] = i;
        }
        return a;
    }();
    return &slots.at(static_cast<size_t>(il));
}

inline const char * routes_env_path() {
    const char * p = std::getenv("SUBSTRATE_ROUTES");
    if (p && *p) {
        return p;
    }
    p = std::getenv("I4_ROUTES");
    if (p && *p) {
        return p;
    }
    return nullptr;
}

static void observe_routes(ggml_tensor * out, const ggml_tensor * ids, int ith, int, void * user) {
    if (ith != 0) {
        return;
    }
    const int layer = *static_cast<int *>(user);
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);

    static FILE * stream = []() -> FILE * {
        const char * path = routes_env_path();
        if (!path) {
            return nullptr;
        }
        FILE * f = std::fopen(path, "a");
        if (!f) {
            std::perror("SUBSTRATE_ROUTES");
        }
        return f;
    }();

    const int64_t k = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    int32_t top[32];
    for (int64_t t = 0; t < n_tok; ++t) {
        const char * src_row = static_cast<const char *>(ids->data) + t * ids->nb[1];
        char * dst_row = static_cast<char *>(out->data) + t * out->nb[1];
        for (int64_t j = 0; j < k; ++j) {
            int32_t val = 0;
            std::memcpy(&val, src_row + j * ids->nb[0], sizeof(int32_t));
            if (j < 32) {
                top[j] = val;
            }
            std::memcpy(dst_row + j * out->nb[0], &val, sizeof(int32_t));
        }
        if (stream && k <= 32) {
            std::fprintf(stream, "%d,%lld,%lld", layer, static_cast<long long>(n_tok), static_cast<long long>(t));
            for (int64_t j = 0; j < k; ++j) {
                std::fprintf(stream, ",%d", top[j]);
            }
            std::fputc('\\n', stream);
        }
    }
    if (stream) {
        std::fflush(stream);
    }
}

} // namespace substrate_i4
"""

ORACLE_CMAKE = """set(TARGET i4-oracle)
add_executable(${TARGET} oracle_cli.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
"""


def replace_once(path: Path, before: str, after: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(before)
    if count != 1:
        raise ValueError(f"Expected exactly 1 occurrence in {path}, found {count}: {before!r}")
    path.write_text(text.replace(before, after, 1), encoding="utf-8")


def patch_tree(root: Path) -> None:
    here = Path(__file__).resolve().parent
    src = root / "src"
    if not src.is_dir():
        raise FileNotFoundError(f"Not a llama.cpp source tree: {root}")

    router_dst = src / "substrate-i4-router.hpp"
    if router_dst.exists():
        # Already patched; keep operation idempotent.
        return

    router_dst.write_text(ROUTER_HEADER, encoding="utf-8")

    # 1. Demand-paged mmap with no full-file prefetch when I4_NO_PREFETCH=1 (or MINI_DEMAND_PAGE=1).
    loader = src / "llama-model-loader.cpp"
    replace_once(
        loader,
        '#include "llama-model-loader.h"',
        '#include "llama-model-loader.h"\n#include <cstdlib>',
    )
    replace_once(
        loader,
        "const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;",
        'const size_t prefetch_size = prefetch && use_mmap && !std::getenv("I4_NO_PREFETCH") && !std::getenv("MINI_DEMAND_PAGE") ? -1 : 0;',
    )

    # 2. MoE selected-experts observer for LLM_ARCH_DEEPSEEK4 (covers both hash tid2eid and learned top-k layers).
    graph = src / "llama-graph.cpp"
    replace_once(
        graph,
        '#include "llama-model.h"',
        '#include "llama-model.h"\n#include "substrate-i4-router.hpp"',
    )
    anchor = '    cb(selected_experts, "ffn_moe_topk", il);'
    tap = """
    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 128 &&
        selected_experts->type == GGML_TYPE_I32 &&
        selected_experts->ne[0] >= 1 && selected_experts->ne[0] <= 32 &&
        selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 &&
        substrate_i4::routes_env_path() != nullptr) {
        selected_experts = ggml_map_custom1(
            ctx0, selected_experts, substrate_i4::observe_routes, 1, substrate_i4::layer_slot(il));
    }"""
    replace_once(graph, anchor, anchor + tap)

    # 3. Install i4-oracle tool target into tools/i4-oracle.
    oracle_dir = root / "tools" / "i4-oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(here / "oracle_cli.cpp", oracle_dir / "oracle_cli.cpp")
    (oracle_dir / "CMakeLists.txt").write_text(ORACLE_CMAKE, encoding="utf-8")

    tools_cmake = root / "tools" / "CMakeLists.txt"
    replace_once(
        tools_cmake,
        "    add_subdirectory(quantize)",
        "    add_subdirectory(quantize)\n    add_subdirectory(i4-oracle)",
    )


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch_llama.py <llama.cpp-source-dir>", file=sys.stderr)
        return 2
    patch_tree(Path(sys.argv[1]).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
