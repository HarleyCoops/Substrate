#!/usr/bin/env bash
set -euo pipefail
bash desktop.sh "$RUNNER_TEMP" build
xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" bash desktop.sh "$RUNNER_TEMP"
xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" "$RUNNER_TEMP/station/hermes/.venv/bin/python" smoke.py --native "$RUNNER_TEMP"
