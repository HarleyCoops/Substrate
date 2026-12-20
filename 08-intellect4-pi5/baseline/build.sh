#!/usr/bin/env bash
# Build the pinned reference llama.cpp (the oracle) on the Pi. CPU only.
#   bash build.sh [OUT_DIR]
# Without network: set I4_LLAMA_SOURCE to the archive that fetch.sh made.
set -euo pipefail
cd "$(dirname "$0")"
. ./pin.sh
if [ "$(uname -m)" != aarch64 ] && [ -z "${I4_ALLOW_ANY_ARCH:-}" ]; then
  echo "Requires 64-bit ARM Linux (set I4_ALLOW_ANY_ARCH=1 for a test build)"; exit 1
fi
out=$(realpath -m "${1:-./build}")
mkdir -p "$out"
work=$(mktemp -d "$out/src.XXXXXXXX")
echo "Disposable source tree: $work"
python3 -m unittest -v test_measure
if [ -n "${I4_LLAMA_SOURCE:-}" ]; then
  src=$(realpath "$I4_LLAMA_SOURCE")
  if [ -f "$src.sha256" ]; then (cd "$(dirname "$src")" && sha256sum -c "$(basename "$src").sha256"); fi
  python3 patch_oracle.py --check-archive "$src" "$I4_LLAMA_REV"
  tar -xzf "$src" -C "$work" --strip-components=1
else
  git init -q "$work"
  git -C "$work" fetch --depth=1 "$I4_LLAMA_URL" "$I4_LLAMA_REV"
  git -C "$work" checkout -q --detach FETCH_HEAD
  test "$(git -C "$work" rev-parse HEAD)" = "$I4_LLAMA_REV"
fi
python3 patch_oracle.py "$work"
cmake -S "$work" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_OPENMP=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_CPU_KLEIDIAI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$work/build" --target llama-server -j "${JOBS:-2}"
"$work/build/bin/llama-server" --version
install -m 755 "$work/build/bin/llama-server" "$out/llama-server-i4"
printf '{"llama_cpp_rev": "%s", "machine": "%s", "compiler": "%s"}\n' \
  "$I4_LLAMA_REV" "$(uname -m)" "$(c++ --version | head -1)" > "$out/oracle-build.json"
echo "Built: $out/llama-server-i4"
