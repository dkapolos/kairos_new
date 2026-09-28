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

# News aggregator (kairos/core/news_aggregator.py): hourly background refresh
# for as long as this window stays open, so chat headlines are populated and
# the nowcast's news_sentiment signal can accumulate the calendar history it
# needs. `exec` below would replace this shell (and drop this trap) before
# streamlit ever exits, leaking the background job — so this runs as a plain
# foreground command instead, same pattern as start_kairos_web.command.
NEWS_PID=""
cleanup() { [ -n "$NEWS_PID" ] && kill "$NEWS_PID" 2>/dev/null; }
trap cleanup INT TERM EXIT
echo "Starting the news aggregator (hourly background refresh)…"
python -m kairos.core.news_aggregator --loop 3600 > /tmp/kairos_news.log 2>&1 &
NEWS_PID=$!

echo "Opening KAIROS in your browser…"
streamlit run kairos/dashboard/chat.py
