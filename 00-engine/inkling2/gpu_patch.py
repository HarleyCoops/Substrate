"""Add a guarded Mini decode specialization. Preserve stock prefill and fallback."""
import sys
from pathlib import Path
from shutil import copyfile

def install(root):
    d = Path(root)/"ggml/src/ggml-cuda"
    path = d/"inkling2.cu"
    src = path.read_text()
    marker = "    const int  block_size = 256;"
    first = src.index("static __global__ void situ_f32(")
    end = src.index("void ggml_cuda_op_situ(",first)
    at = src.index(marker,end)
    if at > src.index("ggml_cuda_kernel_launch(situ_f32",end) or "mini_situ_decode" in src:
        raise ValueError("Unexpected SiTU source")
    copyfile(Path(__file__).with_name("mini_situ.cuh"),d/"mini_situ.cuh")
    (d/"stock_situ.cuh").write_text(src[first:end])
    dispatch = """
    if (ne0 == 1152 && gate->ne[1] == 8 && nrows == 8 &&
        gate->nb[1] % sizeof(float) == 0 && up->nb[1] % sizeof(float) == 0 &&
        !std::getenv("MINI_STOCK_SITU")) {
        static const bool logged = [] {
            std::fprintf(stderr, "MINI_DISPATCH situ 1152x8\\n");
            return true;
        }();
        (void) logged;
        const ggml_cuda_kernel_launch_params launch(dim3(9, 8, 1), dim3(128, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(mini_situ_decode, launch,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data,
            (int64_t)(gate->nb[1]/sizeof(float)), (int64_t)(up->nb[1]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
        return;
    }
"""
    path.write_text(src[:first] + '#include <cstdio>\n#include <cstdlib>\n#include "mini_situ.cuh"\n' +
                    src[first:at] + dispatch + src[at:])

if __name__ == "__main__":
    install(sys.argv[1])
