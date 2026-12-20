#!/usr/bin/env bash
# Gate 1 in one command: build the reference if it is not built, then measure.
#   bash run.sh /path/to/model.gguf [extra measure.py options]
# Output: baseline-result.json in the current directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
test $# -ge 1 || { echo "usage: bash run.sh /path/to/model.gguf [measure.py options]"; exit 2; }
model=$1; shift
out="${I4_BUILD_DIR:-$here/build}"
if [ ! -x "$out/llama-server-i4" ]; then
  bash "$here/build.sh" "$out"
fi
exec python3 "$here/measure.py" --model "$model" --server "$out/llama-server-i4" "$@"
