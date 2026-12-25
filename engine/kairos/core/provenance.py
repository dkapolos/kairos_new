"""Where an answer comes from: run identifiers, deployed code, and the inputs a forecast rested on.

Every value here is produced by the backend. The revision and the commit come from the process environment
(Cloud Run's own ``K_REVISION``; ``KAIROS_CODE_COMMIT``, set when the image is built) and never from the Host
header or anything a client sends. What is not available is ``None`` with the reason in ``unavailable``: it is
never guessed. No URL, credential, visitor identity or service account is ever part of the record.

Within one request every workflow uses ONE nowcast and ONE set of foreign-investment series (``shared``).
Before, a single answer fetched them once per step, so a source that failed in one step and answered in the
next could give two parts of the same answer different inputs with nothing to show it.

``explain_change`` compares a forecast with the last one recorded for the same sector, quarter and data mode on
this instance and says which inputs moved. It splits the change exactly (forecast = base − 0.12 × crisis
probability), and it says so when it cannot explain one.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from . import obs

CRISIS_WEIGHT = 0.12                     # lstm_forecaster/forecasting: adjusted = annual - 0.12 * crisis_prob
_REVISION_OK = re.compile(r"^[a-z][a-z0-9-]{0,62}$")
_COMMIT_OK = re.compile(r"^[0-9a-f]{7,40}$")
_SCOPE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("kairos_provenance", default=None)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ deployed code
def service_revision() -> str | None:
    v = os.getenv("K_REVISION", "")
    return v if _REVISION_OK.match(v) else None


def code_commit() -> tuple[str | None, str | None]:
    """(commit, where it came from). An image has no .git, so its commit is known only if the build recorded it."""
    v = os.getenv("KAIROS_CODE_COMMIT", "").strip().lower()
    if _COMMIT_OK.match(v):
        return v, "image build"
    from .twin import _code_version
    local = _code_version()
    return (local, "local git checkout") if _COMMIT_OK.match(local) else (None, None)


# ------------------------------------------------------------------ hashes
def sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:16]


def sha_series(s: Any) -> str:
    """Content hash of a pandas Series/DataFrame: labels and values, not object identity."""
    h = hashlib.sha256()
    frame = s.to_frame("v") if hasattr(s, "to_frame") and getattr(s, "ndim", 1) == 1 else s
    h.update("|".join(map(str, frame.columns)).encode())
    h.update(frame.to_csv(float_format="%.12g").encode())
    return h.hexdigest()[:16]


def sha_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


# ------------------------------------------------------------------ one request, one snapshot of the live inputs
@contextlib.contextmanager
def request_scope() -> Iterator[dict[str, Any]]:
    scope: dict[str, Any] = {"shared": {}, "forecasts": [], "baselines": {}}
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def shared(key: tuple, compute: Callable[[], Any]) -> Any:
    """``compute()`` once per request for ``key``; outside a request (CLI, tests, twin sync) it is just called."""
    scope = _SCOPE.get()
    if scope is None:
        return compute()
    if key not in scope["shared"]:
        scope["shared"][key] = compute()
    return copy.deepcopy(scope["shared"][key])


# ------------------------------------------------------------------ forecasts
def forecast_record(sector: str, quarter: str, live: bool, panel_ts: Any, nowcast: dict[str, Any], detail: dict[str, Any],
                    meta: dict[str, Any], weights: Path | None) -> dict[str, Any]:
    inputs = nowcast.get("inputs") or []
    rec = {
        "sector": sector, "reference_quarter": quarter, "live": bool(live), "computed_at": now_iso(),
        "model": {"name": meta.get("model"), "weights_sha256": sha_file(weights) if weights else None,
                  "config_hash": meta.get("config_hash"), "trained_at": meta.get("trained_at_iso"), "seed": meta.get("seed"),
                  "from_cache": meta.get("cached"), "lookback": meta.get("lookback"), "horizon": meta.get("horizon"),
                  "hidden": meta.get("hidden"), "epochs_trained": meta.get("epochs_trained"), "val_rmse": meta.get("val_rmse"),
                  "crisis_weight": CRISIS_WEIGHT},
        "panel_sha256": sha_series(panel_ts[[c for c in ("country", "year", "VA_Q", "EMP", "I_GFCF", "CRISIS") if c in panel_ts.columns]]),
        "model_input_sha256": meta.get("windows_sha256"), "fdi_countries": meta.get("fdi_countries_used"),
        "crisis_index": {"value": nowcast.get("macro_crisis_prob"), "source_as_of": nowcast.get("data_through"),
                         "sources": list(nowcast.get("sources") or []),
                         **{k: list(nowcast.get(k) or []) for k in ("unavailable_sources", "excluded_sources", "reused_sources")}},
        "live_inputs": inputs,
        "by_country": {c: {"growth": d["adjusted_growth"], "base": d["base_annual_growth"], "crisis_prob": float(d["crisis_prob"])}
                       for c, d in detail.items()},
    }
    rec["inputs_sha256"] = sha({"panel": rec["panel_sha256"], "windows": rec["model_input_sha256"], "weights": rec["model"]["weights_sha256"],
                                "crisis": rec["crisis_index"]["value"], "cp": {c: v["crisis_prob"] for c, v in rec["by_country"].items()}})
    rec["result_sha256"] = sha({c: v["growth"] for c, v in rec["by_country"].items()})
    return rec


def _log_path(sector: str, quarter: str, live: bool) -> Path:
    from .config import CFG
    safe = re.sub(r"[^A-Za-z0-9-]", "_", f"{sector}_{quarter}_{'live' if live else 'offline'}")
    return CFG.out_dir / "forecast_provenance" / f"{safe}.json"


def register_forecast(rec: dict[str, Any]) -> dict[str, Any]:
    """Compare with the last record of an EARLIER request on this instance, then become the last record. Failure to read
    or write the file never touches the forecast: the comparison is then reported as unavailable.

    One request can compute the same forecast several times (the showcase does). All of them are compared with the same
    earlier record, and a repeat of the same inputs and result keeps the first record, so that the text of the answer
    and its structured record name the same runs."""
    path = _log_path(rec["sector"], rec["reference_quarter"], rec["live"])
    scope = _SCOPE.get()
    if scope is not None:
        twin = next((r for r in scope["forecasts"] if all(r[k] == rec[k] for k in ("sector", "reference_quarter", "live", "inputs_sha256", "result_sha256"))), None)
        if twin is not None:
            return copy.deepcopy(twin)
    if scope is not None and path in scope["baselines"]:
        previous = scope["baselines"][path]
    else:
        previous = None
        try:
            if path.exists():
                previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
        if scope is not None:
            scope["baselines"][path] = previous
    rec["change"] = explain_change(previous, rec)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps({k: v for k, v in rec.items() if k != "change"}, default=str), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass
    if scope is not None:
        scope["forecasts"].append(rec)
    return rec


def explain_change(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """Which recorded inputs differ, and how much of the change in each forecast each part accounts for."""
    if not old:
        return {"compared_with": None, "status": "no_previous_run", "changed_inputs": [], "by_country": {}, "same_sources": None}
    changed: list[dict[str, Any]] = []
    oc, nc = old["crisis_index"], new["crisis_index"]
    if oc["value"] != nc["value"]:
        changed.append({"input": "crisis_index", "old": oc["value"], "new": nc["value"], "old_as_of": oc["source_as_of"], "new_as_of": nc["source_as_of"]})
    if set(oc["sources"]) != set(nc["sources"]):
        changed.append({"input": "crisis_sources", "added": sorted(set(nc["sources"]) - set(oc["sources"])),
                        "removed": sorted(set(oc["sources"]) - set(nc["sources"]))})
    was = {i["column"]: i for i in old.get("live_inputs") or []}
    moved = [i["source"] for i in new.get("live_inputs") or [] if i["column"] in was and was[i["column"]]["sha256"] != i["sha256"]]
    if moved:
        changed.append({"input": "live_series", "sources": moved})
    if old["model"]["weights_sha256"] != new["model"]["weights_sha256"]:
        changed.append({"input": "model_weights", "old": old["model"]["weights_sha256"], "new": new["model"]["weights_sha256"]})
    if old.get("fdi_countries") != new.get("fdi_countries"):
        a, b = set(old.get("fdi_countries") or []), set(new.get("fdi_countries") or [])
        changed.append({"input": "fdi_coverage", "added": sorted(b - a), "removed": sorted(a - b)})
    if old["panel_sha256"] != new["panel_sha256"]:
        changed.append({"input": "annual_panel", "old": old["panel_sha256"], "new": new["panel_sha256"]})
    elif old.get("model_input_sha256") != new.get("model_input_sha256") and not any(c["input"] == "fdi_coverage" for c in changed):
        changed.append({"input": "model_input", "old": old.get("model_input_sha256"), "new": new.get("model_input_sha256")})
    diffs = {}
    for c, n in new["by_country"].items():
        o = old["by_country"].get(c)
        if o and abs(n["growth"] - o["growth"]) >= 5e-5:
            crisis = -CRISIS_WEIGHT * (n["crisis_prob"] - o["crisis_prob"])
            diffs[c] = {"old": o["growth"], "new": n["growth"], "change": round(n["growth"] - o["growth"], 4),
                        "from_crisis_probability": round(crisis, 4), "from_base_forecast": round(n["base"] - o["base"], 4)}
    if not diffs:
        status = "same_result"
    else:
        status = "explained" if changed else "unexplained"
    return {"compared_with": old["computed_at"], "status": status, "changed_inputs": changed, "by_country": diffs,
            "same_sources": set(oc["sources"]) == set(nc["sources"])}


# ------------------------------------------------------------------ the record of an answer
def run_record(reference_quarter: str, forecasts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    commit, source = code_commit()
    rid, generated = obs.get_request_id(), obs.request_id_is_generated()
    out: dict[str, Any] = {
        "job_id": obs.get_job_id(), "request_id": rid, "request_id_origin": None if rid is None else ("server" if generated else "client"),
        "service_revision": service_revision(), "code_commit": commit, "code_commit_source": source,
        "reference_quarter": reference_quarter, "generated_at": now_iso(),
        "forecast": (forecasts or [None])[-1],
    }
    why = {"job_id": "answered inline, without a background job", "request_id": "not run inside an HTTP request",
           "service_revision": "not running on Cloud Run", "code_commit": "the build did not record a commit"}
    out["unavailable"] = {k: why[k] for k in why if out[k] is None}
    return out


# ------------------------------------------------------------------ text
def _pp(x: float, el: bool) -> str:
    s = f"{100 * x:+.1f}".replace("-", "−")
    return (s.replace(".", ",") + " π.μ.") if el else s + " pp"


_INPUT_EL = {"crisis_index": "δείκτης κρίσης", "crisis_sources": "πηγές του δείκτη κρίσης", "live_series": "τιμές ζωντανών σειρών",
             "model_weights": "βάρη του μοντέλου", "fdi_coverage": "κάλυψη των σειρών άμεσων ξένων επενδύσεων", "annual_panel": "ετήσιο πάνελ",
             "model_input": "είσοδος του μοντέλου"}
_INPUT_EN = {"crisis_index": "crisis index", "crisis_sources": "crisis-index sources", "live_series": "live series values", "model_weights": "model weights",
             "fdi_coverage": "coverage of the foreign-investment series", "annual_panel": "annual panel", "model_input": "model input"}


def _describe(c: dict[str, Any], el: bool) -> str:
    name = (_INPUT_EL if el else _INPUT_EN)[c["input"]]
    d = (lambda v: str(v).replace(".", ",")) if el else str
    if c["input"] == "crisis_index":
        return f"{name} {d(c['old'])} → {d(c['new'])}"
    if c["input"] == "live_series":
        return f"{name} ({', '.join(c['sources'])})"
    parts = [("προστέθηκαν " if el else "added ") + ", ".join(c["added"])] if c.get("added") else []
    parts += [("έλειψαν " if el else "missing ") + ", ".join(c["removed"])] if c.get("removed") else []
    return name + (f" ({'· '.join(parts)})" if parts else "")


def _source_lines(ci: dict[str, Any], synthetic: bool, el: bool) -> list[str]:
    """Which sources are missing from the index and why, and what that means for comparing it with another run."""
    L = []
    gone, out, old = ci["unavailable_sources"], ci.get("excluded_sources") or [], ci.get("reused_sources") or []
    if gone:
        L.append(("Δεν απάντησαν σε αυτή την εκτέλεση: " if el else "Did not answer in this run: ") + ", ".join(gone) + ".")
    if out:
        L.append(("Απάντησαν αλλά δεν μπήκαν στον δείκτη, γιατί η σειρά τους είναι αραιή ή σύντομη: " if el else
                  "Answered but are not in the index, because their series is sparse or short: ") + ", ".join(out) + ".")
    if old:
        L.append(("Δεν απάντησαν τώρα και χρησιμοποιήθηκε η τελευταία λήψη τους: " if el else "Did not answer now, so their last download was used: ")
                 + ", ".join(f"{e['source']} ({e['downloaded_at'].replace('T', ' ').replace('+00:00', ' UTC')})" for e in old) + ".")
    if gone and not synthetic:
        L.append("Ο δείκτης εξαρτάται από το ποιες πηγές απαντούν. Με άλλο σύνολο πηγών αλλάζει η τιμή του και ό,τι υπολογίζεται από αυτήν." if el else
                 "The index depends on which sources answer. A different set of sources changes its value and everything computed from it.")
    return L


def forecast_text(rec: dict[str, Any], el: bool, name: Callable[[str], str] = str) -> str:
    """The provenance paragraph of a forecast answer, and the explanation of a change when there is one."""
    ci, m = rec["crisis_index"], rec["model"]
    dash = "άγνωστο" if el else "unknown"
    v = dash if ci["value"] is None else str(ci["value"]).replace(".", "," if el else ".")
    src = ", ".join(ci["sources"]) or dash
    synthetic = any(s.lower().startswith("synthetic") for s in ci["sources"])      # the nowcast then uses no live series at all
    if el:
        L = [f"Προέλευση της πρόβλεψης: μοντέλο {m['name'] or dash}, βάρη {m['weights_sha256'] or dash}, τρίμηνο αναφοράς {rec['reference_quarter']}. "
             + (f"Δείκτης κρίσης {v}, από συνθετική σειρά, χωρίς επαρκή ζωντανά δεδομένα. Δεν περιγράφει την τρέχουσα συγκυρία." if synthetic else
                f"Δείκτης κρίσης {v}, με δεδομένα έως {ci['source_as_of'] or dash}. Πηγές: {src}.")]
        L += _source_lines(ci, synthetic, el)
    else:
        L = [f"Forecast provenance: model {m['name'] or dash}, weights {m['weights_sha256'] or dash}, reference quarter {rec['reference_quarter']}. "
             + (f"Crisis index {v}, from a synthetic series, without enough live data. It does not describe current conditions." if synthetic else
                f"Crisis index {v}, with data through {ci['source_as_of'] or dash}. Sources: {src}.")]
        L += _source_lines(ci, synthetic, el)
    ch = rec.get("change") or {}
    if ch.get("status") in ("explained", "unexplained"):
        top = sorted(ch["by_country"].items(), key=lambda kv: -abs(kv[1]["change"]))[:2]
        moves = "· ".join(f"{name(c)} {_pp(d['change'], el)}" for c, d in top)
        when = ch["compared_with"].replace("T", " ").replace("+00:00", " UTC")
        if ch["status"] == "explained":
            what = "· ".join(_describe(c, el) for c in ch["changed_inputs"])
            c0, d0 = top[0]
            L.append((f"Η πρόβλεψη άλλαξε από την προηγούμενη καταγεγραμμένη εκτέλεση ({when}): {moves}. Άλλαξαν οι είσοδοι: {what}. Για {name(c0)}, "
                      f"{_pp(d0['from_crisis_probability'], el)} προέρχονται από την πιθανότητα κρίσης και {_pp(d0['from_base_forecast'], el)} από τη βασική πρόβλεψη.")
                     if el else
                     (f"The forecast moved since the last recorded run ({when}): {moves}. Changed inputs: {what}. For {name(c0)}, "
                      f"{_pp(d0['from_crisis_probability'], el)} come from the crisis probability and {_pp(d0['from_base_forecast'], el)} from the base forecast."))
        else:
            L.append(f"Η πρόβλεψη άλλαξε από την προηγούμενη καταγεγραμμένη εκτέλεση ({when}): {moves}, χωρίς καταγεγραμμένη αλλαγή στις εισόδους. Η αιτία "
                     "παραμένει ανεξήγητη." if el else
                     f"The forecast moved since the last recorded run ({when}): {moves}, with no recorded change in its inputs. The cause is unexplained.")
        if ch.get("same_sources") is False:
            L.append("Οι δύο εκτελέσεις δεν είχαν τις ίδιες πηγές, οπότε οι τιμές του δείκτη δεν είναι άμεσα συγκρίσιμες." if el else
                     "The two runs did not have the same sources, so their index values are not directly comparable.")
    return " ".join(L).replace("π.μ..", "π.μ.")
