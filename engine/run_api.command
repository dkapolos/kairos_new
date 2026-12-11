#!/bin/bash
# KAIROS API server — double-click to start the REST backend for the web UI.
cd "$(dirname "$0")"
source .venv/bin/activate 2>/dev/null || { echo "Run ./start_kairos.command first to set up."; read -p "Press Enter"; exit 1; }
# Ollama for LLM explanations (optional but recommended)
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then (ollama serve >/dev/null 2>&1 &); sleep 2; fi
export KAIROS_NOWCAST_LIVE=1
echo "KAIROS API on http://localhost:8000  (docs at http://localhost:8000/docs)"
exec uvicorn kairos.api:app --host 0.0.0.0 --port 8000
