#!/bin/bash
# One command: creates the Python environment, installs the libraries, opens the project in PyCharm.
#   bash start.sh
set -e
cd "$(dirname "$0")"

PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
echo "==> Python: $PY ($($PY --version))"

if [ ! -d .venv ]; then
  echo "==> creating .venv"
  "$PY" -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip wheel

echo "==> installing libraries (first time takes a few minutes)"
FAILED=""
while read -r pkg; do
  [ -z "$pkg" ] && continue
  if .venv/bin/pip install -q "$pkg" >/dev/null 2>&1; then
    echo "   ok   $pkg"
  else
    echo "   FAIL $pkg  (only the algorithm that needs it will be skipped)"
    FAILED="$FAILED $pkg"
  fi
done < requirements.txt
[ -n "$FAILED" ] && echo "==> not installed:$FAILED"

echo "==> opening PyCharm"
open -a "PyCharm" . 2>/dev/null || open -a "PyCharm CE" . 2>/dev/null || open -a "PyCharm Professional Edition" . \
  || echo "PyCharm not found - open this folder from PyCharm: File > Open"
