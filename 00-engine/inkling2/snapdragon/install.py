"""Only run in the disposable checkout created by build.ps1."""
from pathlib import Path
import sys
import shutil
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from patch import install

def replace(path, before, after):
    s = path.read_text(encoding="utf8")
    if s.count(before) != 1:
        raise ValueError(f"Unexpected source in {path}")
    path.write_text(s.replace(before, after), encoding="utf8")

root = Path(sys.argv[1])
src = root/"src"
install(root)
for f in ("dispatch.hpp", "adreno.hpp"):
    shutil.copyfile(here/f, src/f)
graph = src/"llama-graph.cpp"
replace(graph, '#include "llama-model.h"', '#include "llama-model.h"\n#include "dispatch.hpp"')
anchor = "                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);"
replace(graph, anchor, """                    if (mini_shape(cur) && mini_shape(up) && !std::getenv("MINI_STOCK_SITU")) {
                        cur = ggml_map_custom2(ctx0, cur, up, mini_situ_op, 1,
                                               const_cast<llama_hparams *>(&model.hparams));
                        cb(cur, "ffn_moe_situ", il);
                        break;
                    }
""" + anchor)
replace(src/"llama-model-loader.cpp", "prefetch && use_mmap ? -1 : 0",
        'prefetch && use_mmap && !std::getenv("MINI_DEMAND_PAGE") ? -1 : 0')
replace(src/"llama-model-loader.cpp", '#include "llama-model-loader.h"',
        '#include "llama-model-loader.h"\n#include <cstdlib>')
replace(src/"CMakeLists.txt", "/mini.o", "/mini.obj")
