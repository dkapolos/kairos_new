#!/bin/bash
# KAIROS web app (chat + digital twin) — double-click to start everything.
#
# start_kairos.command launches the Streamlit chat, which has no Twin view.
# The Twin lives in the React UI, and that needs BOTH the API and the dev
# server running. Doing that by hand means two terminals, which is two too
# many for a pilot user — so this starts both, waits for them, opens the
# browser, and shuts both down together on Ctrl-C or when the window closes.
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "First run: installing (this can take a few minutes)…"
  ./setup.sh || { echo "Setup failed — check internet and retry."; read -p "Press Enter to close"; exit 1; }
fi
source .venv/bin/activate

if ! command -v npm >/dev/null 2>&1; then
  echo "Node.js is required for the web UI. Install it from https://nodejs.org and retry."
  echo "(The Streamlit chat — start_kairos.command — works without Node.)"
  read -p "Press Enter to close"; exit 1
fi

# Ollama for LLM explanations & routing (optional — falls back to rule-based)
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama…"
  (ollama serve >/dev/null 2>&1 &)
  sleep 3
fi

if [ ! -x "frontend/node_modules/.bin/vite" ]; then
  echo "Installing web UI dependencies (first run only)…"
  (cd frontend && npm install) || { echo "npm install failed."; read -p "Press Enter to close"; exit 1; }
fi

# One trap for both children: killing only the API would leave a dev server
# running on 5173 that silently fails every request.
#
# Both servers are started so that the PID we capture IS the server, not a
# wrapper around it — the dev server via `exec` inside its subshell rather than
# through `npm run dev` / `npx`. Verified necessary: those add two wrapper
# processes, and killing the outermost one orphaned vite, which kept holding
# port 5173 after the window closed so the next launch found the port taken.
API_PID=""; WEB_PID=""; NEWS_PID=""
cleanup() {
  echo; echo "Stopping KAIROS…"
  [ -n "$API_PID" ] && kill "$API_PID" 2>/dev/null
  [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null
  [ -n "$NEWS_PID" ] && kill "$NEWS_PID" 2>/dev/null
  exit 0
}
trap cleanup INT TERM EXIT

export KAIROS_NOWCAST_LIVE=1
echo "Starting the KAIROS engine…"
uvicorn kairos.api:app --host 0.0.0.0 --port 8000 > /tmp/kairos_api.log 2>&1 &
API_PID=$!

# News aggregator (kairos/core/news_aggregator.py): refreshes the persisted
# outputs/news/ store every hour for as long as this window stays open, so
# chat headlines are populated and the nowcast's news_sentiment signal can
# accumulate the calendar history it needs. Only runs while KAIROS is open —
# see refresh_news.command's docstring if you'd rather have it run
# unattended (launchd/cron) instead of tying it to this session.
echo "Starting the news aggregator (hourly background refresh)…"
python -m kairos.core.news_aggregator --loop 3600 > /tmp/kairos_news.log 2>&1 &
NEWS_PID=$!

# Wait for the API rather than racing it — the UI's first request would
# otherwise land before the engine is listening and show a connection error.
for i in $(seq 1 40); do
  curl -s http://localhost:8000/health >/dev/null 2>&1 && break
  sleep 1
done

echo "Starting the web interface…"
(cd frontend && exec ./node_modules/.bin/vite --port 5173) > /tmp/kairos_web.log 2>&1 &
WEB_PID=$!
sleep 4

echo
echo "  KAIROS is running:  http://localhost:5173"
echo "  Engine:             http://localhost:8000"
echo "  Logs:               /tmp/kairos_api.log  ·  /tmp/kairos_web.log  ·  /tmp/kairos_news.log"
echo
echo "  Keep this window open. Close it (or press Ctrl-C) to stop KAIROS."
echo
open http://localhost:5173
wait $API_PID
