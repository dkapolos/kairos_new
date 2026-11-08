#!/bin/bash
# KAIROS public mode — double-click to serve the engine to the Vercel frontend.
#
# Runs the API, Ollama and the news aggregator locally, and exposes the API
# through an ngrok static domain so the Vercel-hosted UI (and anyone using it)
# can reach it. Keeps the Mac awake while this window is open. The frontend is
# NOT started here — it lives on Vercel.
#
# One-time setup:
#   brew install ngrok && ngrok config add-authtoken <token>
#   cp public.env.example public.env   # then fill in NGROK_DOMAIN + KAIROS_CORS_ORIGINS
cd "$(dirname "$0")"

if [ ! -f public.env ]; then
  echo "public.env missing — copy public.env.example to public.env and fill it in."
  read -p "Press Enter to close"; exit 1
fi
set -a; source public.env; set +a

if ! command -v ngrok >/dev/null 2>&1; then
  echo "ngrok is required: brew install ngrok && ngrok config add-authtoken <token>"
  read -p "Press Enter to close"; exit 1
fi
if [ -z "$NGROK_DOMAIN" ] || [ -z "$KAIROS_CORS_ORIGINS" ]; then
  echo "Set NGROK_DOMAIN and KAIROS_CORS_ORIGINS in public.env."
  read -p "Press Enter to close"; exit 1
fi

# Public means authenticated. Generate a key on first run and persist it, so the
# value to paste into Vercel (VITE_KAIROS_API_KEY) stays the same afterwards.
if [ -z "$KAIROS_API_KEY" ]; then
  KAIROS_API_KEY=$(openssl rand -hex 24)
  echo "KAIROS_API_KEY=$KAIROS_API_KEY" >> public.env
  echo "Generated an API key and saved it to public.env."
fi
export KAIROS_API_KEY

if [ ! -d ".venv" ]; then
  echo "First run: installing (this can take a few minutes)…"
  ./setup.sh || { echo "Setup failed — check internet and retry."; read -p "Press Enter to close"; exit 1; }
fi
source .venv/bin/activate

if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama…"
  (ollama serve >/dev/null 2>&1 &)
  sleep 3
fi

# Same single-trap pattern as start_kairos_web.command: one cleanup for every child.
API_PID=""; NEWS_PID=""; NGROK_PID=""; AWAKE_PID=""
cleanup() {
  echo; echo "Stopping KAIROS public mode…"
  for p in "$API_PID" "$NEWS_PID" "$NGROK_PID" "$AWAKE_PID"; do
    [ -n "$p" ] && kill "$p" 2>/dev/null
  done
  exit 0
}
trap cleanup INT TERM EXIT

# -i stops idle sleep, -s stops system sleep on AC power; -w ties it to this shell.
caffeinate -i -s -w $$ &
AWAKE_PID=$!

export KAIROS_NOWCAST_LIVE=1
echo "Starting the KAIROS engine…"
# --proxy-headers: behind ngrok every request arrives from 127.0.0.1, which would
# make all users share one rate-limit bucket. Trust X-Forwarded-For from the
# local ngrok agent so limits apply per visitor.
uvicorn kairos.api:app --host 127.0.0.1 --port 8000 \
  --proxy-headers --forwarded-allow-ips=127.0.0.1 > /tmp/kairos_api.log 2>&1 &
API_PID=$!

python -m kairos.core.news_aggregator --loop 3600 > /tmp/kairos_news.log 2>&1 &
NEWS_PID=$!

for i in $(seq 1 40); do
  curl -s http://localhost:8000/health >/dev/null 2>&1 && break
  sleep 1
done

echo "Opening the tunnel…"
ngrok http --url="$NGROK_DOMAIN" 8000 --log=stdout > /tmp/kairos_ngrok.log 2>&1 &
NGROK_PID=$!
sleep 3
if ! kill -0 "$NGROK_PID" 2>/dev/null; then
  echo "ngrok failed to start — see /tmp/kairos_ngrok.log"
  read -p "Press Enter to close"; exit 1
fi

echo
echo "  KAIROS is public at:  https://$NGROK_DOMAIN"
echo "  Local engine:         http://localhost:8000"
echo "  Logs:                 /tmp/kairos_api.log · /tmp/kairos_ngrok.log · /tmp/kairos_news.log"
echo
echo "  Vercel env vars (frontend project):"
echo "    VITE_KAIROS_API=https://$NGROK_DOMAIN"
echo "    VITE_KAIROS_API_KEY=$KAIROS_API_KEY"
echo
echo "  Keep this window open. Close it (or press Ctrl-C) to stop."
echo
wait $API_PID
