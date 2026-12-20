#!/usr/bin/env bash
# Single-command Gate 1 entrypoint on Raspberry Pi 5:
#   bash 08-intellect4-pi5/baseline/run.sh /mnt/nvme/models/DeepSeek-V4-Flash-0731-AD-IQ1_M-00001-of-00004.gguf baseline.json
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "usage: bash $0 <path-to-model.gguf> [output.json]" >&2
    exit 2
fi

MODEL_PATH="$(realpath "$1")"
OUT_JSON="$(realpath -m "${2:-./baseline.json}")"
shift $(( $# >= 2 ? 2 : 1 ))

if [[ ! -x "$HERE/build/llama-server" ]]; then
    echo "Building pinned CPU-only reference llama.cpp..."
    I4_TARGETS="llama-server i4-oracle" bash "$HERE/build.sh" "$HERE/build"
fi

python3 "$HERE/measure.py" \
    --model "$MODEL_PATH" \
    --output "$OUT_JSON" \
    --server "$HERE/build/llama-server" \
    "$@"
