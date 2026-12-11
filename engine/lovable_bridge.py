"""Publish original scientific outputs into Lovable Cloud without changing models.

Run on the existing Python engine host, not inside the Lovable Worker.
Set KAIROS_LOVABLE_INGEST_URL and KAIROS_INGEST_SECRET on that host.
This bridge fails closed on publication errors; local source files remain a
recovery copy, not proof that Cloud saved the result.
"""
import json
import os
from urllib.request import Request, urlopen


def publish(payload):
    url = os.environ.get("KAIROS_LOVABLE_INGEST_URL")
    secret = os.environ.get("KAIROS_INGEST_SECRET")
    if not url or not secret:
        raise RuntimeError("Kairos Cloud publication is not configured")
    if not url.startswith("https://"):
        raise RuntimeError("Cloud publication requires HTTPS")
    request = Request(url, data=json.dumps(payload, default=str).encode(),
                      headers={"Content-Type": "application/json",
                               "Authorization": "Bearer " + secret}, method="POST")
    with urlopen(request, timeout=60) as response:
        if not json.load(response).get("saved"):
            raise RuntimeError("Cloud did not confirm publication")


def install():
    from kairos.core import twin, news_aggregator as news
    original_save = twin.save
    original_watch = twin.watch_once
    original_append = news._append_records
    original_refresh = news.refresh

    def save(state):
        path = original_save(state)
        entry = twin._last_history_entry(state.sector, state.quarter)
        publish({"kind": "twin", "snapshot": state.to_dict(), "history": entry})
        return path

    def watch(*args, **kwargs):
        result = original_watch(*args, **kwargs)
        if result.get("alert_event"):
            publish({"kind": "alert", "alert": result["alert_event"]})
        return result

    def append(records):
        original_append(records)
        for offset in range(0, len(records), 500):
            publish({"kind": "news", "records": records[offset:offset + 500]})

    def refresh(*args, **kwargs):
        state = original_refresh(*args, **kwargs)
        publish({"kind": "news_state", "state": state})
        return state

    twin.save = save
    twin.watch_once = watch
    news._append_records = append
    news.refresh = refresh


install()
from kairos.api import app  # noqa: E402: install hooks before API initialization