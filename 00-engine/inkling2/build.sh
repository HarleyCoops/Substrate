#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
cc -O2 test.c mini.S -o test-mini
./test-mini
# Rebuild in an isolated checkout. Never patch the user's llama.cpp tree.
work=$(mktemp -d)
echo "Temporary build: $work"
git init -q "$work"
git -C "$work" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
git -C "$work" checkout -q --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$rev"
flags=(-DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
       -DCMAKE_BUILD_TYPE=Release)
if [[ "${GPU_ARCH:-}" ]]; then
    flags+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$GPU_ARCH")
else
    flags+=(-DGGML_CUDA=OFF)
fi
compile() {
    cmake -S "$work" -B "$work/build" "${flags[@]}"
    cmake --build "$work/build" --target llama-server -j "${JOBS:-2}"
    cp "$work/build/bin/llama-server" "$1"
}
compile reference
printf '%s\n' "$work" > build-path
cc -c -fPIC mini.S -o "$work/src/mini.o"
python3 patch.py "$work"
if [[ "${GPU_ARCH:-}" ]]; then
    python3 gpu_patch.py "$work"
    nvcc -std=c++17 -O3 -arch="sm_$GPU_ARCH" -I"$work/ggml/src/ggml-cuda" check_gpu.cu -o "$work/check_gpu"
    "$work/check_gpu"
fi
compile candidate
nm candidate > "$work/symbols"
grep ' T mini_schedule$' "$work/symbols"
grep ' T mini_merge$' "$work/symbols"
