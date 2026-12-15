#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src="$here/.."
out=$(realpath -m "$1")
mkdir -p "$out"
work=$(mktemp -d "$out/source.XXXXXX")
rev=0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
git init -q "$work"
git -C "$work" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
git -C "$work" checkout --detach -q FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$rev"
cc -O2 "$src/test.c" "$src/mini.S" -o "$work/test-mini"
"$work/test-mini"
cc -c -fPIC "$src/mini.S" -o "$work/src/mini.o"
python3 "$src/patch.py" "$work"
opts=(-DGGML_CUDA=OFF)
if [[ "$2" != cpu ]]; then
    [[ "$2" =~ ^[0-9]+$ ]]
    opts=(-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=OFF "-DCMAKE_CUDA_ARCHITECTURES=$2")
    python3 "$src/gpu_patch.py" "$work"
fi
cp "$here/probe.cpp" "$work/e124.cpp"
cat >> "$work/CMakeLists.txt" <<'EOF'

add_executable(e124 e124.cpp)
target_compile_features(e124 PRIVATE cxx_std_17)
target_link_libraries(e124 PRIVATE llama ggml)
EOF
cmake -S "$work" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF "${opts[@]}"
cmake --build "$work/build" --target e124 -j "${JOBS:-2}"
"$work/build/bin/e124" --selftest
install -m 755 "$work/build/bin/e124" "$out/e124"
