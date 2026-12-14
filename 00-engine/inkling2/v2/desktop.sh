#!/usr/bin/env bash
# Build as a dedicated non-root user. Keep dependency installation separate from the probe.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
base="$1"
shift
test "$(id -u)" != 0
export PATH="$HOME/.local/bin:$base/node/bin:$base/node-tools/node_modules/.bin:$base/station/hermes/.venv/bin:$PATH"
if [[ "${1:-}" == build ]]; then
    cd "$base"
    if [[ ! -x node/bin/node ]] && [[ "$(node -v 2>/dev/null || true)" != v26.12.1 ]]; then
        curl -fsSLo node.tar.xz https://nodejs.org/dist/v26.12.1/node-v26.12.1-linux-x64.tar.xz
        echo "6170b2d474e1c626f43cff3adc118df9fe3b573258a4fc3d850c8dbc6b079bbd  node.tar.xz" | sha256sum -c -
        mkdir -p node
        tar -xf node.tar.xz -C node --strip-components=1
    fi
    if ! command -v uv >/dev/null; then
        python3 -m pip install --user uv
    fi
    bash "$here/install.sh" "$base/station"
    cd "$base/station/hermes"
    npm install --prefix "$base/node-tools" "pnpm@$(node -p 'require("./pm/lock.json").packages.pnpm.version')"
    pnpm install --frozen-lockfile --reporter=append-only
    node scripts/build/electron-runtime.mjs --source .
    pnpm --dir apps/desktop run build
    exit
fi
cd "$base/station/hermes"
export HERMES_HOME="$base/test-profile" HERMES_DESKTOP_HERMES_ROOT="$PWD"
mkdir -p "$HERMES_HOME"
openbox >"$base/window.log" 2>&1 &
wpid=$!
cd apps/desktop
if [[ "${1:-}" == chat ]]; then
    export HERMES_HOME="$base/inkling-profile"
    export OPENAI_BASE_URL="http://127.0.0.1:$2/v1" OPENAI_API_KEY=local-only
    trap 'kill "$wpid" 2>/dev/null || true' EXIT
    "$base/station/hermes/.venv/bin/python" "$here/provider.py" "$2" "$3"
    if [[ "${5:-}" == live ]]; then
        node "$here/desktop_chat.cjs" "$4" live
    else
        timeout 540 node "$here/desktop_chat.cjs" "$4"
    fi
    exit
fi
setsid pnpm exec electron . --disable-gpu >"$base/desktop.log" 2>&1 &
epid=$!
trap 'kill -- "-$epid" "$wpid" 2>/dev/null || true' EXIT
for i in {1..60}; do
    kill -0 "$epid" 2>/dev/null || { tail -40 "$base/desktop.log"; exit 1; }
    if xdotool search --onlyvisible --name '[Hh]ermes' >/dev/null; then break; fi
    sleep 2
done
for i in {1..36}; do
    sleep 4
    scrot -o "$base/start.png"
    words="$(tesseract "$base/start.png" stdout 2>/dev/null)"
    if grep -Eiq 'New ?chat|Set up your agent|Hermes Market' <<<"$words"; then break; fi
done
if [[ -n "${GITHUB_ACTIONS:-}" ]]; then tail -30 "$base/desktop.log"; fi
sleep 3
xdotool search --onlyvisible --name '[Hh]ermes' getwindowname
cd "$base"
if [[ $# == 0 ]]; then
    python "$here/smoke.py" --desktop-test
else
    timeout 180 python -u "$here/hermes_task.py" "$1" "$2" "$3" --desktop --ask "Inspect Hermes and open Settings. Report what changed." --max-iterations 4 --max-tokens 1024 --time-budget-seconds 180
fi
