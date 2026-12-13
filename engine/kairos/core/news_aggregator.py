"""Economic news/article aggregator — text sources feeding the LLM, not just
numbers.

Every other live source in this codebase (nowcasting.py, leading_indicators.py,
data_registry.py) is a numeric API: Eurostat, ECB, World Bank, GDELT *tone*
(a single daily number). None of it is actual article text an LLM can read.
This module adds that layer:

  1. Fetch article metadata (title, snippet, source, url) from free, no-key
     sources: Google News RSS (search + site-scoped for institutions whose own
     feed blocks non-browser clients — ECB/Eurostat/IMF/OECD RSS endpoints
     were checked live; only ECB's (https://www.ecb.europa.eu/rss/press.html)
     answers a plain requests.get — Eurostat's redirects to a login wall and
     IMF/OECD return 403 to a non-browser UA), the GDELT DOC 2.0 API (article
     search, not the tone timeline nowcasting.py already uses), and ECB press.
  2. Persist every article once (content-addressed by a hash of its URL) to
     outputs/news/articles.jsonl — an append-only store, same "one file,
     dedup by content hash" philosophy as twin.py.
  3. Ask the LLM to extract structured signals per NEW article only (sectors,
     countries, event type, sentiment, a one-line summary) via llm.json() —
     the same JSON-extraction machinery routing/dgp_select already use.

Batch/scheduled, not per-request: refresh() makes real network calls (RSS +
GDELT, the latter server-rate-limited to 1 req/5s) and can run one LLM
extraction per new article, so it does not belong on the hot path of a chat
request. Run it periodically — `python -m kairos.core.news_aggregator --loop
3600` (see refresh_news.command) or a cron entry — and let chat/nowcasting
only ever READ the persisted store via get_news_context() / fetch_news_signal().
This mirrors live_cache.py's TTL-cache reasoning, just persisted to disk
instead of kept in memory, since it needs to survive process restarts and
accumulate calendar history for fetch_news_signal() to be usable at all.

Two consumers:
  - answer.py's explain(): news_context_text() adds recent relevant headlines
    as grounding color for the chat answer (explicitly labeled "unverified
    news, not a computed fact" — this codebase's explain() is otherwise
    anti-hallucination-guarded to ONLY use computed numbers, so headlines
    must never be presented as equivalent to those).
  - nowcasting.py's _assemble(): fetch_news_signal() is an additional monthly
    column, same shape as every other fetcher there, gated behind the same
    "needs its own >=12 months of history or the panel drops it" rule already
    used for CFG.
"""
from __future__ import annotations
import hashlib
import json
import os
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import CFG
from . import persist

# ----------------------------- sources -----------------------------
# ECB is the only institution whose own press RSS answered a plain,
# non-browser GET when checked live (200, application/rss+xml). Eurostat's
# candidate feed redirects to a login wall; IMF/OECD candidates returned 403
# to a non-browser client. Rather than guess more institutional feed URLs
# that may 404/403/change without notice, those are covered via Google News
# site-scoped search below (confirmed working, and robust to an institution
# quietly moving its own feed).
FEEDS: list[dict[str, str]] = [
    {"name": "ECB press releases", "url": "https://www.ecb.europa.eu/rss/press.html"},
]

# name -> Google News query, site-scoped so results stay on that institution's
# own domain instead of third-party coverage ABOUT it.
INSTITUTION_QUERIES: list[tuple[str, str]] = [
    ("Eurostat", "site:ec.europa.eu/eurostat GDP OR inflation OR unemployment"),
    ("IMF", "site:imf.org Europe economic outlook OR forecast"),
    ("OECD", "site:oecd.org Europe economic outlook OR forecast"),
    ("World Bank", "site:worldbank.org Europe growth OR economy"),
]

# Broad macro queries for the GDELT DOC API (article search, not the tone
# timeline nowcasting.py uses). Kept short: GDELT's public endpoint replies
# with a rate-limit notice above ~1 request/5s, so refresh() only fires a
# few of these, spaced out — see refresh().
MACRO_QUERIES: list[str] = [
    "European Central Bank interest rate OR inflation",
    "European Union economy recession OR growth forecast",
]

# Sectors this codebase actively analyzes/tests (see router.py's SKILLS and
# nowcasting.py's SECTOR_DATASETS) — the default scope for per-sector news
# queries. Pass `sectors=` to refresh() to widen or narrow this.
DEFAULT_SECTORS = ["M", "J", "K", "G", "C", "F"]

# ISO3 -> plain English name, for building an on-demand country-scoped query
# (see fetch_now()). Same 23-country EU KLEMS/VoC panel loader.py's VOC dict
# covers — this module has no reason to name a country outside that panel.
COUNTRY_NAMES: dict[str, str] = {
    "AUT": "Austria", "BEL": "Belgium", "DNK": "Denmark", "FIN": "Finland",
    "DEU": "Germany", "NLD": "Netherlands", "SWE": "Sweden",
    "FRA": "France", "ITA": "Italy", "ESP": "Spain", "PRT": "Portugal",
    "GRC": "Greece", "BGR": "Bulgaria", "HRV": "Croatia", "CZE": "Czech Republic",
    "EST": "Estonia", "HUN": "Hungary", "LVA": "Latvia", "LTU": "Lithuania",
    "POL": "Poland", "ROU": "Romania", "SVK": "Slovakia", "SVN": "Slovenia",
}


def _country_query(country: str) -> str:
    name = COUNTRY_NAMES.get(country.upper(), country)
    return f'"{name}" economy OR inflation OR growth OR crisis'

# ----------------------------- source credibility -----------------------------
# `source` arrives in three different shapes depending on which fetcher found
# the article (see fetch_rss/fetch_google_news/fetch_gdelt_articles above):
# a hardcoded feed name ("ECB press releases"), a Google News display name
# ("Reuters"), or a GDELT domain ("reuters.com"). SOURCE_TIERS keys cover both
# the domain and the display-name spelling of every source we recognize, so
# _credibility_tier() matches regardless of which fetcher produced the record.
# Tier 1 = wire services / major financial press / official institutions,
# tier 2 = national/industry press, tier 3 = everything else (blogs, social,
# unrecognized outlets) — unscored sources default to tier 3.
SOURCE_TIERS: dict[str, tuple[int, float]] = {
    # tier 1 — wire services & major financial press
    "reuters": (1, 1.0), "reuters.com": (1, 1.0),
    "bloomberg": (1, 1.0), "bloomberg.com": (1, 1.0),
    "financial times": (1, 1.0), "ft.com": (1, 1.0),
    "wall street journal": (1, 1.0), "wsj.com": (1, 1.0),
    "associated press": (1, 1.0), "apnews.com": (1, 1.0),
    "ap news": (1, 1.0),
    # tier 1 — official EU/international institutions
    "ecb press releases": (1, 1.0), "ecb.europa.eu": (1, 1.0),
    "european central bank": (1, 1.0),
    "eurostat": (1, 1.0), "ec.europa.eu": (1, 1.0),
    "imf": (1, 1.0), "imf.org": (1, 1.0),
    "oecd": (1, 1.0), "oecd.org": (1, 1.0),
    "world bank": (1, 1.0), "worldbank.org": (1, 1.0),
    # tier 2 — national / industry press
    "the economist": (2, 0.7), "economist.com": (2, 0.7),
    "cnbc": (2, 0.7), "cnbc.com": (2, 0.7),
    "bbc": (2, 0.7), "bbc.com": (2, 0.7), "bbc.co.uk": (2, 0.7),
    "politico": (2, 0.7), "politico.eu": (2, 0.7),
    "handelsblatt": (2, 0.7), "handelsblatt.com": (2, 0.7),
    "le monde": (2, 0.7), "lemonde.fr": (2, 0.7),
    "euronews": (2, 0.7), "euronews.com": (2, 0.7),
}
_DEFAULT_TIER = (3, 0.3)


def _credibility_tier(source: str) -> tuple[int, float]:
    """(tier, weight) for a raw `source` string in any of the three shapes
    the fetchers produce. Exact (case-insensitive) match first, then a
    substring/brand match (so "Reuters" and "reuters.com" both resolve to the
    same tier even though they're different literal strings) — defaults to
    tier 3 (lowest trust/weight) for anything unrecognized."""
    s = (source or "").strip().lower()
    if not s:
        return _DEFAULT_TIER
    if s in SOURCE_TIERS:
        return SOURCE_TIERS[s]
    for name, tier in SOURCE_TIERS.items():
        if name in s or s in name:
            return tier
    return _DEFAULT_TIER

_STRIP_HTML = None  # lazily compiled regex, see _strip_html()


def _strip_html(text: str) -> str:
    global _STRIP_HTML
    if not text:
        return ""
    if _STRIP_HTML is None:
        import re
        _STRIP_HTML = re.compile(r"<[^>]+>")
    return _STRIP_HTML.sub(" ", text).strip()


def _sector_query(sector: str) -> str:
    """Reuse nowcasting.py's already-curated crisis-vocabulary terms per
    sector where they exist (kept in one place so the two never drift), else
    fall back to the sector's plain NACE name."""
    try:
        from .nowcasting import SECTOR_TERMS
        terms = SECTOR_TERMS.get(sector)
        if terms:
            return " OR ".join(terms)
    except Exception:  # noqa: BLE001
        pass
    from ..data.loader import NACE_SECTORS
    name = NACE_SECTORS.get(sector, sector)
    return f'"{name}" Europe economy'


# ----------------------------- fetchers -----------------------------
# Every fetcher here returns list[dict] and NEVER raises — a down/renamed/
# rate-limited source returns [] and the caller just gets fewer articles this
# run, matching the never-crash-on-a-down-source convention used throughout
# nowcasting.py/leading_indicators.py.

_FEED_TIMEOUT_S = 20           # overall deadline for one download (seconds)
_FEED_MAX_BYTES = 8 * 1024 * 1024
_READ_SLICE_S = 5              # per-recv socket timeout, so the worker notices the deadline quickly


_CLEANUP_S = 3                 # how long the caller waits for the helper to wind down after interrupting it


def _interrupt(resp) -> None:
    """Break a read that is blocked on ``resp`` from another thread.

    Checking a deadline between chunks cannot interrupt a read that is still
    waiting for the rest of its chunk while a server trickles bytes, so the
    socket itself is shut down (urllib3 >= 2.3 ``HTTPResponse.shutdown()``, pinned
    in constraints.txt), which makes the blocked recv return, then closed."""
    if resp is None:
        return
    try:
        resp.raw.shutdown()
    except Exception:  # noqa: BLE001  (older urllib3 / already closed)
        try:
            import socket
            resp.raw._connection.sock.shutdown(socket.SHUT_RDWR)
        except Exception:  # noqa: BLE001
            pass
    try:
        resp.close()
    except Exception:  # noqa: BLE001
        pass


def _download(url: str, headers: dict | None = None, total_s: float | None = None,
              max_bytes: int = _FEED_MAX_BYTES) -> bytes:
    """GET ``url`` with a hard *total* deadline, leaving nothing running after it.

    requests' ``timeout`` bounds the connect and each individual read, not the
    whole download, so a server that trickles bytes can hold a refresh forever. The
    body is streamed on a helper thread. At ``total_s`` the caller raises
    ``TimeoutError`` and first *interrupts* the helper's response (socket shutdown
    + close), then waits up to ``_CLEANUP_S`` for it to exit, so no thread or
    connection is abandoned. Size is capped too. Residual limit: while the server
    is still sending the response *headers* there is no response object to
    interrupt yet; that phase is bounded only by the connect/read timeouts and the
    helper exits as soon as it returns. Every fetcher turns an exception into
    "no articles"."""
    import requests
    total_s = _FEED_TIMEOUT_S if total_s is None else total_s
    deadline = time.monotonic() + total_s
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"resp": None, "abort": False}

    def work() -> None:
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(min(5, total_s), min(_READ_SLICE_S, total_s))) as r:
                state["resp"] = r
                if state["abort"]:
                    raise TimeoutError(f"download exceeded {total_s}s")
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(chunk_size=4096):
                    if state["abort"] or time.monotonic() > deadline:
                        raise TimeoutError(f"download exceeded {total_s}s")
                    buf += chunk
                    if len(buf) > max_bytes:
                        raise ValueError("response too large")
                out["data"] = bytes(buf)
        except BaseException as e:  # noqa: BLE001
            out["err"] = e

    t = threading.Thread(target=work, daemon=True, name="kairos-news-download")
    t.start()
    t.join(total_s)
    if t.is_alive():
        state["abort"] = True
        _interrupt(state["resp"])
        t.join(_CLEANUP_S)
        raise TimeoutError(f"download exceeded {total_s}s")
    if "err" in out:
        raise out["err"]
    return out["data"]


def _parse_feed(url: str):
    """Download a feed with a bounded total time, then hand the bytes to
    feedparser. `feedparser.parse(url)` opens the URL itself with NO timeout,
    so one unresponsive publisher could hold a refresh job (and its worker
    thread) forever. Same parser, same entries; only the download is bounded.
    Raises on a failed download, which every caller already turns into
    "no articles"."""
    import feedparser
    return feedparser.parse(_download(url, headers={
        "User-Agent": getattr(feedparser, "USER_AGENT", "Mozilla/5.0"),
        "Accept": "application/atom+xml, application/rss+xml, application/xml;q=0.9, */*;q=0.8",
    }))


def fetch_rss(url: str, name: str) -> list[dict]:
    try:
        d = _parse_feed(url)
        out = []
        for e in d.entries:
            out.append({
                "url": getattr(e, "link", "") or "",
                "title": (getattr(e, "title", "") or "").strip(),
                "source": name,
                "published": getattr(e, "published", "") or getattr(e, "updated", "") or "",
                "snippet": _strip_html(getattr(e, "summary", ""))[:400],
            })
        return [a for a in out if a["url"] and a["title"]]
    except Exception:  # noqa: BLE001
        return []


def fetch_google_news(query: str, max_records: int = 20) -> list[dict]:
    """Google News RSS search — free, no key, confirmed live (200,
    application/xml). Entry titles are "Headline - Source"; split that off
    since RSS gives no separate source field here."""
    try:
        url = (f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
               "&hl=en-US&gl=US&ceid=US:en")
        d = _parse_feed(url)
        out = []
        for e in d.entries[:max_records]:
            title = (getattr(e, "title", "") or "").strip()
            source = "Google News"
            if " - " in title:
                title, _, source = title.rpartition(" - ")
            out.append({
                "url": getattr(e, "link", "") or "",
                "title": title.strip(),
                "source": source.strip() or "Google News",
                "published": getattr(e, "published", "") or "",
                "snippet": _strip_html(getattr(e, "summary", ""))[:400],
            })
        return [a for a in out if a["url"] and a["title"]]
    except Exception:  # noqa: BLE001
        return []


def fetch_gdelt_articles(query: str, max_records: int = 20, timespan: str = "3d") -> list[dict]:
    """GDELT 2.0 DOC API article search (mode=artlist) — confirmed live and
    JSON-shaped when checked directly, but the public endpoint replies with a
    plain-text rate-limit notice above ~1 req/5s; that response fails
    r.json() and is caught below like any other unavailable source. Callers
    (refresh()) are responsible for spacing repeated calls."""
    try:
        url = ("https://api.gdeltproject.org/api/v2/doc/doc"
               f"?query={urllib.parse.quote(query)}&mode=artlist"
               f"&maxrecords={max_records}&format=json&sort=hybridrel&timespan={timespan}")
        data = json.loads(_download(url, headers={"User-Agent": "Mozilla/5.0"}))
        arts = data.get("articles", []) if isinstance(data, dict) else []
        out = []
        for a in arts:
            out.append({
                "url": a.get("url", "") or "",
                "title": (a.get("title", "") or "").strip(),
                "source": a.get("domain", "") or "GDELT",
                "published": a.get("seendate", "") or "",
                "snippet": "",
            })
        return [a for a in out if a["url"] and a["title"]]
    except Exception:  # noqa: BLE001
        return []


# ----------------------------- LLM extraction -----------------------------
_EXTRACT_SYSTEM = (
    "You are an economic-news analyst extracting structured signals from ONE "
    "news headline + snippet for an EU sector-country decision-support system. "
    "Respond with strict JSON only:\n"
    '{"relevant": true|false (about the EU/euro-area economy, markets, or '
    "policy; false for unrelated/local/celebrity/sports news), "
    '"sectors": [zero or more NACE letters from A-S that this article clearly '
    "concerns; [] if none or unsure — do not guess], "
    '"countries": [zero or more ISO3 country codes clearly named; [] if '
    "EU-wide or none], "
    '"event_type": one of ["rate_decision","inflation","growth","employment",'
    '"supply_chain","policy","market_stress","corporate","geopolitical","other"], '
    '"sentiment": a number from -1 (very negative for the EU economy) to 1 '
    "(very positive), 0 if neutral/unclear, "
    '"summary": a neutral one-sentence summary, under 160 characters}.\n'
    "Base this ONLY on the given title/snippet — never invent facts not stated in them."
)

_EXTRACT_DEFAULTS = {
    "relevant": True, "sectors": [], "countries": [], "event_type": "other",
    "sentiment": 0.0, "extracted": False,
}


def _extract_with_llm(article: dict) -> dict:
    from .llm import get_llm
    llm = get_llm()
    out = dict(_EXTRACT_DEFAULTS)
    out["summary"] = article.get("title", "")[:160]
    if not llm.available:
        return out
    user = (f"Title: {article.get('title', '')}\n"
            f"Snippet: {article.get('snippet') or '(none)'}")
    # think=False: this fires once per new article per refresh (potentially
    # dozens) — same reasoning llm.py's json() docstring gives for
    # dgp_select's 210-call benchmark(), a reasoning pass here would burn far
    # more tokens "thinking" than the one-line JSON answer is worth.
    raw = llm.json(_EXTRACT_SYSTEM, user, temperature=0.1, agent="news_extract",
                   think=False)
    if not raw:
        return out
    try:
        sectors = [s for s in (raw.get("sectors") or [])
                   if isinstance(s, str) and 1 <= len(s) <= 3]
        countries = [c for c in (raw.get("countries") or []) if isinstance(c, str)]
        sentiment = float(raw.get("sentiment", 0.0))
        return {
            "relevant": bool(raw.get("relevant", True)),
            "sectors": sectors,
            "countries": countries,
            "event_type": str(raw.get("event_type", "other")) or "other",
            "sentiment": max(-1.0, min(1.0, sentiment)),
            "summary": (str(raw.get("summary", "")).strip()[:200]
                        or article.get("title", "")[:160]),
            "extracted": True,
        }
    except Exception:  # noqa: BLE001
        return out


# ----------------------------- persistence -----------------------------
# One append-only JSONL file, deduped by a hash of the article URL — same
# "one file, content-addressed" shape as twin.py's history_<sector>.jsonl,
# just addressed by URL instead of a state hash.

def _news_dir() -> Path:
    d = CFG.out_dir / "news"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _store_path() -> Path:
    return _news_dir() / "articles.jsonl"


def _state_path() -> Path:
    return _news_dir() / "state.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a same-directory temp file + os.replace() (atomic on POSIX
    and Windows) so a concurrent refresh_state() read (e.g. the hourly
    background refresh racing a manual POST /news/refresh, both writing
    state.json) can never observe a torn/partial write — same fix and
    rationale as twin.py's _atomic_write_text(), including using
    tempfile.mkstemp() rather than a pid-keyed name: two concurrent refreshes
    running as different THREADS of the same worker process would otherwise
    collide on an identical temp path (reproduced live in twin.py's version
    of this helper — see its docstring)."""
    import tempfile
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise


def _url_id(url: str) -> str:
    return hashlib.sha256(url.strip().encode("utf-8", "ignore")).hexdigest()[:24]


def _load_all() -> list[dict]:
    p = _store_path()
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    return out


def _load_ids() -> set[str]:
    return {r["id"] for r in _load_all() if "id" in r}


# A refresh job and an on-demand fetch can run as two threads of this process,
# and Cloud Run may run several instances. Appends and the age-pruning rewrite
# both go through persist.append_lines / persist.rewrite_lines: a per-file lock
# orders the local file operations, and generation-checked read-modify-write
# against the stored copy orders them across instances (an append is never lost
# and a pruned article is never brought back).

def _record_id(line: bytes) -> str | None:
    try:
        rid = json.loads(line).get("id")
    except Exception:  # noqa: BLE001
        return None
    return rid if isinstance(rid, str) and rid else None


def _append_records(records: list[dict]) -> int:
    """Append records, skipping any whose article id is already stored. The id
    check runs on the newest stored content inside persist's serialized, retried
    append, so two concurrent refreshes (threads or instances) that fetched the
    same article cannot both add it with different timestamps. Returns the
    number actually added."""
    if not records:
        return 0
    return persist.append_lines(
        _store_path(), [json.dumps(r, ensure_ascii=False) for r in records], key=_record_id)


def _prune_transform(max_age_days: int):
    def transform(data: bytes) -> bytes:
        cutoff = time.time() - max_age_days * 86400
        out: list[bytes] = []
        dropped = False
        for raw in data.splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:  # noqa: BLE001
                out.append(raw)
                continue
            if rec.get("fetched_at_epoch", cutoff) >= cutoff:
                out.append(raw)
            else:
                dropped = True
        return b"".join(l + b"\n" for l in out) if dropped else data
    return transform


def _prune(max_age_days: int = 180) -> None:
    """Drop records older than max_age_days so the store doesn't grow
    unboundedly across months of periodic refreshes. The rewrite is atomic
    locally (temp file + os.replace) and compare-and-swap in the bucket."""
    p = _store_path()
    if p.exists() or persist.enabled():
        persist.rewrite_lines(p, _prune_transform(max_age_days))


# ----------------------------- refresh (the batch job) -----------------------------

def _tag(articles: list[dict], source_kind: str, sector_hint: str | None) -> list[dict]:
    for a in articles:
        a["source_kind"] = source_kind
        a["sector_hint"] = sector_hint
    return articles


def _dedupe_new(raw: list[dict], existing_ids: set[str]) -> list[dict]:
    """Raw fetched articles minus ones already in the store (by URL hash),
    each tagged with its id. Shared by refresh() and fetch_now()."""
    seen = set(existing_ids)
    new_articles = []
    for a in raw:
        url = (a.get("url") or "").strip()
        if not url:
            continue
        aid = _url_id(url)
        if aid in seen:
            continue
        seen.add(aid)
        a["id"] = aid
        new_articles.append(a)
    return new_articles


def _build_records(new_articles: list[dict], extract: bool,
                   checkpoint=None) -> tuple[list[dict], int]:
    """New articles -> store records: LLM-extract (or skip) + credibility tier
    + fetch timestamp. Shared by refresh() (many articles, a batch sweep) and
    fetch_now() (few, from one on-demand query) so the extraction/record shape
    can't drift between the two call sites."""
    now_epoch = time.time()
    now_iso = datetime.now(timezone.utc).isoformat()
    n_extracted = 0
    records = []
    for a in new_articles:
        if checkpoint is not None:
            checkpoint("extract")              # may raise JobCancelled: stop before each LLM call
        extracted = _extract_with_llm(a) if extract else dict(
            _EXTRACT_DEFAULTS, summary=a.get("title", "")[:160],
            sectors=[a["sector_hint"]] if a.get("sector_hint") else [])
        if extracted.get("extracted"):
            n_extracted += 1
        tier, weight = _credibility_tier(a.get("source", ""))
        records.append({
            "id": a["id"], "url": a["url"], "title": a.get("title", ""),
            "source": a.get("source", ""), "source_kind": a.get("source_kind", ""),
            "sector_hint": a.get("sector_hint"),
            "published": a.get("published", ""),
            "fetched_at": now_iso, "fetched_at_epoch": now_epoch,
            "snippet": a.get("snippet", ""),
            "relevant": extracted.get("relevant", True),
            "sectors": extracted.get("sectors", []),
            "countries": extracted.get("countries", []),
            "event_type": extracted.get("event_type", "other"),
            "sentiment": extracted.get("sentiment", 0.0),
            "summary": extracted.get("summary", ""),
            "extracted": extracted.get("extracted", False),
            "credibility_tier": tier,
            "credibility_weight": weight,
        })
    return records, n_extracted


def refresh(sectors: list[str] | None = None, per_query_limit: int = 12,
            gdelt_queries: int = 2, extract: bool = True,
            max_new_articles: int = 80,
            on_progress=None) -> dict[str, Any]:
    """The batch job: fetch from every source, dedupe against the persisted
    store, LLM-extract only the new articles (bounded by max_new_articles so
    one run can't trigger an unbounded number of LLM calls), append, and
    prune old records. Meant to run periodically — see module docstring —
    never inline in a chat request.

    ``on_progress(step, total, name)`` is the durable worker's callback. It
    raises ``JobCancelled`` once the worker has lost its lease; that is allowed
    to propagate, and it is called before every fetch, before every LLM
    extraction and immediately before each persistence write, so a stale worker
    stops fetching, extracting and writing."""
    sectors = sectors or DEFAULT_SECTORS
    n_gdelt = len(MACRO_QUERIES[:max(0, gdelt_queries)])
    fetch_steps = len(FEEDS) + len(INSTITUTION_QUERIES) + len(sectors) + n_gdelt
    total = [fetch_steps + 3]                    # + append, prune, state; extraction added later
    step = [0]

    def checkpoint(name: str) -> None:
        step[0] += 1
        if on_progress is not None:
            on_progress(min(step[0], total[0]), total[0], name)

    existing_ids = _load_ids()
    raw: list[dict] = []

    for feed in FEEDS:
        checkpoint("fetch feeds")
        raw.extend(_tag(fetch_rss(feed["url"], feed["name"]), "institution", None))

    for _name, q in INSTITUTION_QUERIES:
        checkpoint("fetch institutions")
        raw.extend(_tag(fetch_google_news(q, per_query_limit), "institution", None))

    for sec in sectors:
        checkpoint("fetch sectors")
        raw.extend(_tag(fetch_google_news(_sector_query(sec), per_query_limit),
                        "sector_press", sec))

    for i, q in enumerate(MACRO_QUERIES[:max(0, gdelt_queries)]):
        if i:
            time.sleep(6)  # GDELT's public endpoint rate-limits above ~1 req/5s
        checkpoint("fetch macro")
        raw.extend(_tag(fetch_gdelt_articles(q, max_records=per_query_limit),
                        "macro_press", None))

    new_articles = _dedupe_new(raw, existing_ids)
    truncated = len(new_articles) > max_new_articles
    new_articles = new_articles[:max_new_articles]
    total[0] += len(new_articles)

    from .llm import get_llm
    llm = get_llm()
    records, n_extracted = _build_records(new_articles, extract, checkpoint)

    checkpoint("store articles")                 # last check before the first write
    added = _append_records(records)
    checkpoint("prune")
    _prune()
    state = {
        "last_refresh": datetime.now(timezone.utc).isoformat(),
        "n_fetched_raw": len(raw),
        "n_new": added,
        "n_new_truncated": truncated,
        "n_extracted": n_extracted,
        "n_total_stored": len(_load_ids()),
        "sectors": sectors,
        "llm_available": bool(llm.available),
    }
    checkpoint("save state")
    _atomic_write_text(_state_path(), json.dumps(state, indent=2))
    persist.sync_file(_state_path())
    return state


def fetch_now(sector: str | None = None, country: str | None = None,
              query: str | None = None, max_records: int = 10,
              extract: bool = True) -> dict[str, Any]:
    """On-demand, synchronous fetch scoped to ONE query — for a chat request
    that explicitly asks for fresh news right now (e.g. "φέρε νέα για τη
    Γερμανία τώρα"), unlike refresh() which is the periodic, all-sources
    batch job (see module docstring).

    Deliberately narrow so this is safe to call inline on the chat request
    path: ONE Google News RSS call (a single synchronous HTTP GET) — no GDELT
    (rate-limited to ~1 req/5s, which refresh() already has to sleep around)
    and no institution/macro sweep. `query` (a free-text override) takes
    precedence over `country`, which takes precedence over `sector` — pass
    whichever the caller resolved from the user's question. Writes into the
    SAME persisted store refresh() uses (dedup by URL hash, LLM-extracted,
    atomic write), so this is additive to the batch job, not a parallel
    store: a later chat read or scheduled refresh() sees these articles too.
    """
    q = (query or "").strip()
    if not q and country:
        q = _country_query(country)
    if not q and sector:
        q = _sector_query(sector)
    if not q:
        q = "European Union economy"

    existing_ids = _load_ids()
    raw = _tag(fetch_google_news(q, max_records), "on_demand",
              sector.upper() if sector else None)
    new_articles = _dedupe_new(raw, existing_ids)

    from .llm import get_llm
    llm = get_llm()
    records, n_extracted = _build_records(new_articles, extract)
    _append_records(records)

    # Every article this query matched (not just the NEW ones) formatted for
    # a caller to use directly as grounding — a repeat of the same query
    # would otherwise return an empty n_new/records and the caller (e.g.
    # explain()'s live search, see router.py) would see nothing, even though
    # Google News just answered with real, relevant results. The persisted
    # store's URL-hash dedup is about not double-STORING an article, not
    # about hiding it from THIS call's answer.
    seen_titles: set[str] = set()
    articles = []
    for a in raw:
        title = a.get("title", "")
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        articles.append({"title": title, "source": a.get("source", ""),
                         "url": a.get("url", ""), "snippet": a.get("snippet", "")})

    return {
        "query": q,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "n_fetched_raw": len(raw),
        "n_new": len(records),
        "n_extracted": n_extracted,
        "n_total_stored": len(_load_ids()),
        "llm_available": bool(llm.available),
        "article_ids": [r["id"] for r in records],
        "articles": articles[:max_records],
    }


def refresh_state() -> dict[str, Any] | None:
    """Last-refresh metadata without triggering a new fetch — for a status
    endpoint/UI badge."""
    p = _state_path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


# ----------------------------- consumers -----------------------------

def get_news_context(sector: str | None = None, top_n: int = 6,
                      max_age_days: int = 21, require_relevant: bool = True,
                      event_type: str | None = None,
                      country: str | None = None) -> list[dict]:
    """Recent, sector/country-scoped articles from the persisted store,
    most-recent first — reads only; never fetches live (see module docstring,
    and fetch_now() for the on-demand path that does). An article with no
    sector/sector_hint at all (macro/institutional coverage) is kept
    regardless of `sector` — it's still valid EU-economy context; `country`
    has no such fallback since it only ever comes from the LLM's explicit
    `countries` tag. Pass `event_type` (one of _EXTRACT_SYSTEM's event_type
    enum, e.g. "supply_chain") to narrow further to articles the LLM
    classified as that kind of event."""
    recs = _load_all()
    if not recs:
        return []
    cutoff = time.time() - max_age_days * 86400
    cand = [r for r in recs if r.get("fetched_at_epoch", 0) >= cutoff]
    if require_relevant:
        cand = [r for r in cand if r.get("relevant", True)]
    if event_type:
        cand = [r for r in cand if r.get("event_type") == event_type]
    if sector:
        cand = [r for r in cand if
                sector in (r.get("sectors") or []) or r.get("sector_hint") == sector
                or not (r.get("sectors") or r.get("sector_hint"))]
    if country:
        cu = country.upper()
        cand = [r for r in cand if cu in [c.upper() for c in (r.get("countries") or [])]]
    # Most-credible first (lower tier number = more credible), most-recent
    # first within a tier — so top_n keeps the best-sourced articles rather
    # than just the newest ones when both compete for the same slot.
    cand.sort(key=lambda r: (
        _credibility_tier(r.get("source", ""))[0] if r.get("credibility_tier") is None
        else r["credibility_tier"],
        -r.get("fetched_at_epoch", 0),
    ))
    out, seen_titles = [], set()
    for r in cand:
        title = r.get("title", "")
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        tier, weight = ((r["credibility_tier"], r["credibility_weight"])
                        if r.get("credibility_tier") is not None
                        else _credibility_tier(r.get("source", "")))
        out.append({
            "title": title, "source": r.get("source", ""),
            "published": r.get("published", ""),
            "summary": r.get("summary") or title,
            "sentiment": r.get("sentiment"), "event_type": r.get("event_type"),
            "url": r.get("url", ""),
            "credibility_tier": tier, "credibility_weight": weight,
        })
        if len(out) >= top_n:
            break
    return out


def news_context_text(sector: str | None = None, top_n: int = 5) -> str:
    """Formatted for prompt injection into answer.py's explain() and
    agents/decision.py's agent_output(). Explicitly labeled as unverified
    news, not a computed fact — the callers' system prompts otherwise
    instruct the LLM to use ONLY the given numbers, and headlines must stay
    clearly a different, lower-trust kind of input.

    Each line is tagged with a bracket id ([n1], [n2], ...) and its
    credibility tier so the LLM has something stable to cite back and can
    weigh tier-1 wire-service claims differently from tier-3 unknowns — see
    _EXPLAIN_SYSTEM's citation-enforcement rule in answer.py."""
    items = get_news_context(sector, top_n=top_n)
    if not items:
        return ""
    lines = []
    for i, a in enumerate(items, start=1):
        s = a.get("sentiment")
        tag = f", sentiment {s:+.2f}" if isinstance(s, (int, float)) else ""
        tier = a.get("credibility_tier", 3)
        lines.append(f"- [n{i}] {a['title']} ({a['source'] or 'unknown source'}, "
                     f"tier {tier}{tag})")
    return ("Recent related headlines (unverified news reporting, for context/"
            "color only — never treat these as a computed fact or a source of "
            "numbers). If you reference one, cite its bracket id (e.g. [n2]):\n"
            + "\n".join(lines))


def fetch_news_signal(sector: str, min_months: int = 12):
    """Monthly mean news sentiment for `sector`, built from the persisted
    article store — never fetches live. Returns None until `min_months`
    calendar months of periodic refreshes have accumulated (a fresh install
    has no history yet), the same honest-None convention every fetcher in
    nowcasting.py/leading_indicators.py already follows for "not enough
    history to use". The time axis is when KAIROS fetched each article
    (fetched_at), not its original publish date — RSS/GDELT publish-date
    formats are too inconsistent to parse reliably across all three sources,
    while fetched_at is always a clean epoch this module wrote itself.
    """
    import pandas as pd
    recs = [r for r in _load_all()
            if r.get("extracted") and isinstance(r.get("sentiment"), (int, float))
            and r.get("fetched_at_epoch")
            and (sector in (r.get("sectors") or []) or r.get("sector_hint") == sector)]
    if not recs:
        return None
    idx = pd.to_datetime([r["fetched_at_epoch"] for r in recs], unit="s", utc=True)
    sent = pd.Series([float(r["sentiment"]) for r in recs], index=idx).tz_localize(None)
    wt = pd.Series([_credibility_tier(r.get("source", ""))[1]
                    if r.get("credibility_weight") is None else float(r["credibility_weight"])
                    for r in recs], index=sent.index)
    # credibility-weighted monthly mean: a tier-1 wire-service article counts
    # more toward the month's sentiment than a tier-3 unknown one, instead of
    # a flat unweighted mean over whatever happened to be fetched that month.
    weighted = (sent * wt)
    s = (weighted.groupby(weighted.index.to_period("M")).sum()
         / wt.groupby(wt.index.to_period("M")).sum())
    s.index = s.index.to_timestamp("M")
    s = s.sort_index().dropna()
    return s if len(s) >= min_months else None


def fetch_country_news_signal(country: str, min_months: int = 6):
    """Monthly mean news sentiment for one ISO3 country, built from the LLM's
    `countries` tag — same construction as fetch_news_signal(), but keyed by
    country instead of sector.

    min_months defaults lower here (6, vs fetch_news_signal's 12): a country
    is only tagged when the LLM extractor explicitly names it, and most of
    this module's queries are sector/institution-scoped rather than
    country-scoped (see FEEDS/INSTITUTION_QUERIES/DEFAULT_SECTORS), so
    per-country coverage is inherently sparser than per-sector coverage.
    Requiring 12 months here would make this signal nearly impossible to ever
    accumulate. Callers combining series across countries (e.g.
    cross_country.py's news_sentiment_comovement) should still additionally
    require enough OVERLAPPING months between any two countries compared —
    this function only guarantees one country's own series is long enough to
    not be pure noise on its own.
    """
    import pandas as pd
    cu = country.upper()
    recs = [r for r in _load_all()
            if r.get("extracted") and isinstance(r.get("sentiment"), (int, float))
            and r.get("fetched_at_epoch")
            and cu in [c.upper() for c in (r.get("countries") or [])]]
    if not recs:
        return None
    idx = pd.to_datetime([r["fetched_at_epoch"] for r in recs], unit="s", utc=True)
    s = pd.Series([float(r["sentiment"]) for r in recs], index=idx).tz_localize(None)
    s = s.sort_index().resample("ME").mean().dropna()
    return s if len(s) >= min_months else None


# ----------------------------- CLI -----------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="KAIROS news aggregator — batch refresh of economic news/articles")
    parser.add_argument("--loop", type=int, default=0,
                        help="if >0, refresh every N seconds forever instead of once "
                             "(e.g. --loop 3600 for hourly)")
    parser.add_argument("--sectors", type=str, default="",
                        help="comma-separated NACE letters, default: " + ",".join(DEFAULT_SECTORS))
    parser.add_argument("--no-extract", action="store_true",
                        help="skip LLM extraction (just fetch + store raw metadata)")
    args = parser.parse_args()
    secs = [s.strip().upper() for s in args.sectors.split(",") if s.strip()] or None
    while True:
        try:
            state = refresh(sectors=secs, extract=not args.no_extract)
            print(f"[news_aggregator] {json.dumps(state)}")
        except Exception as e:  # noqa: BLE001
            print(f"[news_aggregator] refresh failed: {e}")
        if args.loop <= 0:
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
