#!/usr/bin/env python3
"""Start the KAIROS API backend.

    python3 run_api.py

Same as `uvicorn kairos.api:app --host 0.0.0.0 --port 8000` (what
run_api.command does) — this just lets you launch it with a plain `python3`
command instead of remembering the uvicorn CLI syntax.
"""
import uvicorn

if __name__ == "__main__":
    # Per-request live/offline handling now goes through kairos.core.live_context
    # (set from each /ask request's `live` field) — no process-wide env var default
    # needed or read here anymore.
    print("KAIROS API on http://localhost:8000  (docs at http://localhost:8000/docs)")
    uvicorn.run("kairos.api:app", host="0.0.0.0", port=8000)
