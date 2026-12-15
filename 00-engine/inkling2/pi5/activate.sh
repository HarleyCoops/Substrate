#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/substrate-pi5"
test -f Inkling-2-Mini-IQ2_XXS.gguf
python3 -m py_compile live/*.py
mkdir -p "$HOME/.config/systemd/user"
install -m 600 live/substrate-inkling.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable substrate-inkling.service
systemctl --user restart substrate-inkling.service
if ! python3 -u live/check_live.py; then
    journalctl --user -u substrate-inkling.service -n 20 --no-pager
    exit 1
fi
if [ "$(loginctl show-user "$(id -un)" -p Linger --value)" != yes ]; then
    loginctl --no-ask-password enable-linger "$(id -un)" || echo 'Linger unavailable. Service may stop after final logout.'
fi
loginctl show-user "$(id -un)" -p Linger
