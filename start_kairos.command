#!/bin/bash
# KAIROS launcher — double-click to start the chat. No terminal knowledge needed.
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  echo "First run: installing (this can take a few minutes)…"
  ./setup.sh || { echo "Setup failed — check internet and retry."; read -p "Press Enter to close"; exit 1; }
fi
source .venv/bin/activate
# Ollama (the local AI) must be running for explanations & routing
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama…"
  (ollama serve >/dev/null 2>&1 &)
  sleep 3
fi
export KAIROS_NOWCAST_LIVE=1
echo "Opening KAIROS in your browser…"
exec streamlit run kairos/dashboard/chat.py
