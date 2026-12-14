#!/usr/bin/env bash
set -euo pipefail
dest="$1"
rev=08b86d163caedc53e3ac051a9b493c5ea152260b
mkdir -p "$dest"
if ! command -v uv >/dev/null; then
    python3 -m pip install --quiet uv
fi
if [[ ! -d "$dest/hermes/.git" ]]; then
    git init -q "$dest/hermes"
fi
cd "$dest/hermes"
if [[ "$(git rev-parse HEAD 2>/dev/null || true)" != "$rev" ]]; then
    git fetch --depth 1 https://github.com/NousResearch/hermes-agent.git "$rev"
    git checkout -q --detach FETCH_HEAD
fi
test "$(git rev-parse HEAD)" = "$rev"
uv sync --frozen --python 3.14 --no-dev
.venv/bin/python -c 'from run_agent import AIAgent; print("Hermes import OK")'
