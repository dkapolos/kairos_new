#!/bin/bash
# KAIROS news aggregator — double-click to start the periodic background
# refresh (RSS + GDELT + Google News → persisted store → LLM extraction).
#
# This does NOT need to be running for chat/nowcasting to work — they just
# read whatever is already in outputs/news/articles.jsonl, which starts
# empty. Run this (or add it to cron/launchd) so that store actually has
# something in it, and so nowcasting's news_sentiment signal can eventually
# accumulate enough monthly history to be used (see fetch_news_signal()'s
# docstring in kairos/core/news_aggregator.py).
cd "$(dirname "$0")"
source .venv/bin/activate 2>/dev/null || { echo "Run ./start_kairos.command first to set up."; read -p "Press Enter"; exit 1; }

echo "KAIROS news aggregator: refreshing every hour. Close this window (or Ctrl-C) to stop."
echo "Store: outputs/news/articles.jsonl"
echo
exec python -m kairos.core.news_aggregator --loop 3600
