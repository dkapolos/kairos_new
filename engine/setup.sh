#!/usr/bin/env bash
# KAIROS one-command setup (macOS / Apple Silicon).
# Usage:  bash setup.sh    (creates venv, installs deps, copies .env)
# Idempotent — safe to re-run.
set -e

# --- locate a Python >= 3.10 ---
PY=""
for c in /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
         /usr/local/bin/python3.12 /usr/local/bin/python3.11 python3.12 python3.11; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10+. Install with:  brew install python@3.12"
  exit 1
fi
echo "Using $($PY --version) at $PY"

# --- (re)create venv ---
if [ -d .venv ]; then
  echo "Removing old .venv ..."
  rm -rf .venv
fi
"$PY" -m venv .venv
source .venv/bin/activate

# --- install ---
pip install --upgrade pip
pip install -e ".[nowcast,xai,dashboard]"

# --- .env ---
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from template."
else
  echo ".env already exists — left unchanged."
fi

echo ""
echo "Done. Activate with:   source .venv/bin/activate"
echo "Make sure your data files are in: kairos/data/"
echo "Then try:   python -m kairos.run chat \"where is supply chain risk highest?\""
