#!/usr/bin/env bash
# Build the pinned CPU-only reference llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a)
# on Raspberry Pi 5 (ARMv8.2-A + dotprod, no GPU, offline-capable).
set -euo pipefail

cd "$(dirname "$0")"

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "${I4_ALLOW_NON_ARM64:-0}" != "1" ]]; then
    echo "error: baseline/build.sh targets 64-bit ARM Linux (aarch64); got '$ARCH'." >&2
    echo "Set I4_ALLOW_NON_ARM64=1 only when building the reference oracle on a non-ARM CI runner." >&2
    exit 1
fi

REV="165d8a2fefaffe02335ca2c98a225c6b1158b04a"
OUT_DIR="$(realpath -m "${1:-./build}")"
mkdir -p "$OUT_DIR"

CMAKE_BIN="${CMAKE:-}"
if [[ -z "$CMAKE_BIN" ]]; then
    if command -v cmake >/dev/null 2>&1; then
        CMAKE_BIN="cmake"
    elif command -v uvx >/dev/null 2>&1; then
        CMAKE_BIN="uvx --from cmake cmake"
    elif [[ -x "$HOME/.local/bin/uvx" ]]; then
        CMAKE_BIN="$HOME/.local/bin/uvx --from cmake cmake"
    else
        echo "error: cmake not found on PATH." >&2
        exit 1
    fi
fi

WORK_DIR="${I4_WORK_DIR:-$(mktemp -d "$OUT_DIR/src.XXXXXXXX")}"
mkdir -p "$WORK_DIR"
echo "Reference llama.cpp workspace: $WORK_DIR"

if [[ -n "${I4_LLAMA_SRC:-}" ]]; then
    if [[ -f "$I4_LLAMA_SRC" ]]; then
        tar -xzf "$I4_LLAMA_SRC" -C "$WORK_DIR" --strip-components=1
    elif [[ -d "$I4_LLAMA_SRC" ]]; then
        cp -a "$I4_LLAMA_SRC"/. "$WORK_DIR"/
    else
        echo "error: I4_LLAMA_SRC='$I4_LLAMA_SRC' does not exist" >&2
        exit 1
    fi
elif [[ -f "./vendor/llama.cpp-${REV:0:8}.tar.gz" ]]; then
    tar -xzf "./vendor/llama.cpp-${REV:0:8}.tar.gz" -C "$WORK_DIR" --strip-components=1
else
    if [[ ! -d "$WORK_DIR/.git" ]]; then
        git init -q "$WORK_DIR"
        git -C "$WORK_DIR" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$REV"
        git -C "$WORK_DIR" checkout -q --detach FETCH_HEAD
    fi
    ACTUAL_REV="$(git -C "$WORK_DIR" rev-parse HEAD)"
    if [[ "$ACTUAL_REV" != "$REV" ]]; then
        echo "error: expected commit $REV, got $ACTUAL_REV" >&2
        exit 1
    fi
fi

python3 ./patch_llama.py "$WORK_DIR"

ARM_FLAGS=()
if [[ "$ARCH" == "aarch64" ]]; then
    ARM_FLAGS=(-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod)
fi

$CMAKE_BIN -S "$WORK_DIR" -B "$WORK_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF \
    "${ARM_FLAGS[@]}" \
    -DGGML_OPENMP=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_HIP=OFF \
    -DGGML_SYCL=OFF \
    -DGGML_METAL=OFF \
    -DGGML_CPU_KLEIDIAI=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_CURL=OFF

TARGETS=(llama-server i4-oracle llama-quantize)
if [[ -n "${I4_TARGETS:-}" ]]; then
    read -r -a TARGETS <<< "$I4_TARGETS"
fi

$CMAKE_BIN --build "$WORK_DIR/build" --target "${TARGETS[@]}" -j "${JOBS:-4}"

for bin in "${TARGETS[@]}"; do
    install -m 755 "$WORK_DIR/build/bin/$bin" "$OUT_DIR/$bin"
done

echo "$REV" > "$OUT_DIR/LLAMA_CPP_REV"
echo "Built targets (${TARGETS[*]}) at $OUT_DIR (llama.cpp $REV)"
