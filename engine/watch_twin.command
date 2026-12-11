#!/bin/bash
# KAIROS digital twin watcher — double-click to start a periodic background
# sync + alert watch (kairos/core/twin.py's watch_once(), looped hourly).
#
# Each tick re-syncs the twin for one sector/quarter and checks whether any
# country newly crossed into alert since the last sync, appending it to
# outputs/twin/alerts_<sector>.jsonl (and POSTing it to KAIROS_TWIN_ALERT_WEBHOOK
# if that env var is set). Chat/nowcasting don't need this running — they just
# read whatever vintage is already stored — but without it the twin only
# updates when something else happens to call POST /twin/sync.
cd "$(dirname "$0")"
source .venv/bin/activate 2>/dev/null || { echo "Run ./start_kairos.command first to set up."; read -p "Press Enter"; exit 1; }

SECTOR="${1:-M}"
echo "KAIROS digital twin watcher: syncing sector $SECTOR every hour. Close this window (or Ctrl-C) to stop."
echo "Vintages: outputs/twin/twin_${SECTOR}_*.json  ·  Alerts: outputs/twin/alerts_${SECTOR}.jsonl"
echo
exec python -m kairos.core.twin --sector "$SECTOR" --loop 3600
