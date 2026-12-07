#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [ -x ".venv/bin/python" ]; then
    exec .venv/bin/python web_ui.py "$@"
elif [ -x "venv/bin/python" ]; then
    exec venv/bin/python web_ui.py "$@"
else
    exec python3 web_ui.py "$@"
fi
