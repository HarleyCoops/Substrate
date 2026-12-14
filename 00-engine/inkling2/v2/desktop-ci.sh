#!/usr/bin/env bash
# Temporary Linux display for a clean desktop build. No credentials or host workspace.
set -euo pipefail
test "${GITHUB_ACTIONS:-}" = true
here="$PWD"
bash install.sh "$RUNNER_TEMP/station"
cd "$RUNNER_TEMP/station/hermes"
npm install --prefix "$RUNNER_TEMP/node-tools" "pnpm@$(node -p 'require("./pm/lock.json").packages.pnpm.version')"
export PATH="$RUNNER_TEMP/node-tools/node_modules/.bin:$PWD/.venv/bin:$PATH"
export HERMES_HOME="$RUNNER_TEMP/test-profile" HERMES_DESKTOP_HERMES_ROOT="$PWD"
mkdir -p "$HERMES_HOME"
pnpm install --frozen-lockfile --reporter=append-only
node scripts/build/electron-runtime.mjs --source .
pnpm --dir apps/desktop run build
export DISPLAY=:88
Xvfb :88 -screen 0 1440x900x24 -nolisten tcp &
xpid=$!
sleep 2
openbox >"$RUNNER_TEMP/window.log" 2>&1 &
wpid=$!
cd apps/desktop
pnpm exec electron . >"$RUNNER_TEMP/desktop.log" 2>&1 &
epid=$!
trap 'kill "$epid" "$wpid" "$xpid" 2>/dev/null || true' EXIT
for i in {1..60}; do
  kill -0 "$epid" 2>/dev/null || { tail -40 "$RUNNER_TEMP/desktop.log"; exit 1; }
  if xdotool search --onlyvisible --name '[Hh]ermes' >/dev/null; then break; fi
  sleep 2
done
sleep 15
xdotool search --onlyvisible --name '[Hh]ermes' getwindowname
python "$here/desktop_probe.py"
