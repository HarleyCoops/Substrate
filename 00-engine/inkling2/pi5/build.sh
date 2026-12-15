#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(uname -m)" = aarch64 || { echo "Requires 64-bit ARM Linux"; exit 1; }
rev=0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
out=$(realpath -m "${1:-./build}")
mkdir -p "$out"
work=$(mktemp -d "$out/src.XXXXXXXX")
echo "Disposable source tree: $work"
cc -O2 ../test.c ../snapdragon/mini_arm64.S -o "$work/check-host"
"$work/check-host"
c++ -std=c++17 -O2 -pthread test_router.cpp -o "$work/test-router"
SUBSTRATE_ROUTES="$work/check.csv" "$work/test-router"
python3 -m unittest -v test_profile test_live test_tools
git init -q "$work"
git -C "$work" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
git -C "$work" checkout -q --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$rev"
cc -c -fPIC ../snapdragon/mini_arm64.S -o "$work/src/mini.o"
python3 install.py "$work"
cmake -S "$work" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_OPENMP=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_CPU_KLEIDIAI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$work/build" --target llama-server -j "${JOBS:-2}"
"$work/build/bin/llama-server" --version
install -m 755 "$work/build/bin/llama-server" "$out/inkling-pi5"
