"""The digital twin: one dated, persisted state of the EU productivity network.

Every other module here computes state *ad hoc*: a question arrives, the panel
is reloaded, the nowcast is refetched (or served from live_cache's 10-minute
TTL), per-cell crisis probabilities are derived, the answer is rendered, and
all of it is thrown away. Two identical questions minutes apart could therefore
be answered off two different underlying states — and nothing recorded which
state any given answer had actually seen.

This module makes that state a first-class object instead. A `TwinState` is the
model's estimate of the real system at one point in time:

    macro block   — the sector's common factor, crisis probability, activity
    per-cell block — every country cell's structural features + its current
                     crisis probability, expected growth and supply-chain risk
    provenance    — which sources fed it, live or offline, which code version,
                    and a content-addressed `snapshot_id` over the state itself

Four operations make it a twin rather than a cache:

    sync()      pull the twin's state up to a point in time (`quarter`), and
                persist that vintage
    load()      read back a stored vintage — the state an answer was based on
    diff()      compare two vintages: what actually moved, who crossed the
                alert line, or (via snapshot_id) whether anything changed at all
    simulate()  run a counterfactual *against* the twin without mutating it —
                shock the macro factor, supplier concentration or institutional
                quality and re-derive the whole cell block

Three more make it a monitored, comparable fleet of twins rather than one
static snapshot:

    simulate()'s idiosyncratic shocks now DIFFUSE along cross_country.py's
                significant Granger links (`_spillover_edges`) — a shock aimed
                at one country also nudges the countries it structurally leads
    watch_once()/alerts()  a scheduled tick (the `--loop` CLI at the bottom of
                this file) that re-syncs and persists any newly-crossed alert
                line to `alerts_<sector>.jsonl`, optionally POSTing it to a
                webhook — see refresh_news.command's sibling, watch_twin.command
    portfolio() a read-only cross-sector view: which sector carries the most
                systemic risk right now, and which countries are on alert in
                more than one sector at once

`snapshot_id` deliberately excludes the sync timestamp, so re-syncing an
unchanged world reproduces the same id: "has the state moved?" is answerable
without diffing every field.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import zlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG
from . import persist

TWIN_VERSION = 1
ALERT_THRESHOLD = 0.55          # same cut agent_nowcasting uses for alert_countries

# Structural (slow-moving) cell fields, kept so simulate() can rebuild a panel
# from the twin alone — the counterfactual runs against the stored state, not
# against a fresh reload that might already have drifted.
STRUCTURAL_FIELDS = ["voc", "VA_Q", "EMP", "I_GFCF", "CPI", "ECI",
                     "VDI", "tier1_concentration"]


# --------------------------------------------------------------------------
# state projection (shared with agent_nowcasting)
# --------------------------------------------------------------------------
def project_cells(panel: pd.DataFrame, macro_cp: float,
                  sector: str, quarter: str, seed_offset: int = 0,
                  idio_crisis_prob: dict[str, float] | None = None) -> dict[str, Any]:
    """Derive the per-cell state from the macro crisis probability.

    The macro factor is modulated per cell by supplier concentration,
    institutional quality (CPI) and VoC distance (VDI). This is the twin's
    state-projection step and `agent_nowcasting` calls the same function, so
    the twin and the live agent path can never disagree about what a cell's
    crisis probability is.

    `idio_crisis_prob` (default None, reproducing the exact behavior above)
    adds a per-country ADDITIVE term on top of the shared macro factor — an
    idiosyncratic shock (e.g. a political crisis in ONE country) rather than
    the EU-wide common shock every cell already loads on via `macro_cp`.
    twin_mc.py's simulate_batch() samples these independently per country per
    scenario; simulate()'s single-shock path leaves this unset.

    zlib.crc32, NOT the builtin hash(): Python randomizes str hashing per
    process (PYTHONHASHSEED) by default, so the same quarter string used to
    seed different noise on every process restart — breaking "same question,
    same quarter -> same numbers" across server restarts or multiple workers.
    Seeding on sector+quarter (not quarter alone) keeps two sectors nowcast in
    the same quarter from drawing an identical noise vector.

    The seed being a pure function of (sector, quarter) is also what makes
    simulate() honest: baseline and shocked runs draw the *same* noise vector,
    so every difference between them comes from the shock rather than from
    resampling.

    `seed_offset` (default 0, reproducing the exact behavior above) lets a
    caller draw a DIFFERENT noise vector for the same (sector, quarter) —
    twin_mc.py's simulate_batch() uses this to get genuine Monte Carlo
    variation across scenarios instead of N identical deterministic calls.
    """
    rng = np.random.default_rng(
        (zlib.crc32(f"{sector}{quarter}".encode()) + seed_offset) % (2 ** 32))
    conc = panel["tier1_concentration"].to_numpy()
    cpi = panel["CPI"].to_numpy() / 100
    vdi = panel["VDI"].to_numpy()
    vdi_n = (vdi - vdi.min()) / (vdi.max() - vdi.min() + 1e-9)
    idio = (panel["country"].map(idio_crisis_prob).fillna(0.0).to_numpy()
           if idio_crisis_prob else 0.0)
    crisis_prob = np.clip(
        0.5 * macro_cp + 0.3 * conc - 0.2 * cpi + 0.2 * vdi_n + idio
        + rng.normal(0, 0.03, len(panel)), 0, 1)
    nowcast_growth = np.clip(
        0.02 - 0.10 * crisis_prob + rng.normal(0, 0.01, len(panel)), -0.2, 0.1)
    countries = panel["country"].tolist()
    return {
        "crisis_prob": dict(zip(countries, crisis_prob.round(3))),
        "nowcast_growth": dict(zip(countries, nowcast_growth.round(4))),
        "alert_countries": panel["country"][crisis_prob > ALERT_THRESHOLD].tolist(),
    }


# --------------------------------------------------------------------------
# provenance helpers
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _code_version() -> str:
    """Short git SHA of the working tree, so a stored vintage says which code
    produced it. Best-effort: a tarball checkout with no .git is not an error."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[2]),
             "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        return sha or "unknown"
    except Exception:  # noqa: BLE001 — no git, not a repo, git missing entirely
        return "unknown"


def _digest(payload: Any) -> str:
    """Content address of a JSON-able payload. sort_keys so dict ordering can
    never make an identical state hash differently."""
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _clean(v: Any) -> Any:
    """numpy scalars -> python scalars, NaN -> None, so the twin round-trips
    through JSON without turning into the literal string 'NaN'."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else f
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    return v


# --------------------------------------------------------------------------
# the state object
# --------------------------------------------------------------------------
@dataclass
class TwinState:
    """The estimated state of one sector's EU network at a point in time."""
    sector: str
    quarter: str                      # the as-of quarter this state represents
    vintage: str                      # ISO-8601 UTC of the sync that built it
    macro: dict[str, Any] = field(default_factory=dict)
    cells: dict[str, dict[str, Any]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    snapshot_id: str = ""

    # --- derived views ---
    @property
    def countries(self) -> list[str]:
        return list(self.cells)

    def alert_cells(self, threshold: float = ALERT_THRESHOLD) -> list[str]:
        return [c for c, v in self.cells.items()
                if (v.get("crisis_prob") or 0.0) > threshold]

    def to_panel(self) -> pd.DataFrame:
        """Rebuild a cells DataFrame (loader.load_cells layout) from the stored
        state — this is what lets simulate() run against the twin itself."""
        rows = []
        for c, v in self.cells.items():
            row = {"country": c, "sector": self.sector}
            row.update({k: v.get(k) for k in STRUCTURAL_FIELDS})
            rows.append(row)
        df = pd.DataFrame(rows)
        df["voc_distance"] = df["VDI"]
        return df

    # --- serialization ---
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TwinState":
        return cls(sector=d["sector"], quarter=d["quarter"], vintage=d["vintage"],
                   macro=d.get("macro", {}), cells=d.get("cells", {}),
                   provenance=d.get("provenance", {}),
                   snapshot_id=d.get("snapshot_id", ""))

    def compute_snapshot_id(self) -> str:
        """Content address over *what the state says*, never over when it was
        synced or which code version synced it — so an unchanged world
        re-syncs to the same id and `diff()` can answer 'did anything move?'
        in one comparison."""
        return _digest({"v": TWIN_VERSION, "sector": self.sector,
                        "quarter": self.quarter,
                        "macro": {k: v for k, v in self.macro.items()
                                  if k not in ("sources",)},
                        "cells": self.cells})

    def summary_text(self) -> str:
        alerts = self.alert_cells()
        return (f"Twin[{self.sector} · {self.quarter} · {self.snapshot_id}] "
                f"macro crisis prob {self.macro.get('crisis_probability')}, "
                f"{len(self.cells)} cells, {len(alerts)} on alert"
                + (f" ({', '.join(alerts)})" if alerts else "")
                + f" · data through {self.macro.get('data_through')}"
                + f" · sources: {', '.join(self.macro.get('sources', []) or ['-'])}"
                + ("" if self.provenance.get("point_in_time") else
                   f"\n⚠ {self.provenance.get('point_in_time_note')}"
                   if self.provenance.get("point_in_time_note") else ""))


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------
def twin_dir() -> Path:
    d = CFG.out_dir / "twin"
    d.mkdir(parents=True, exist_ok=True)
    return d


def twin_path(sector: str, quarter: str) -> Path:
    return twin_dir() / f"twin_{sector}_{quarter}.json"


def history_path(sector: str) -> Path:
    return twin_dir() / f"history_{sector}.jsonl"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a same-directory temp file + os.replace(), which is atomic
    on POSIX and Windows. A plain path.write_text() truncates the file before
    writing its new content, so a concurrent load() (a GET /twin racing this
    sync's POST, or the hourly background refresh racing a chat request) can
    observe a partially-written file mid-write and raise json.JSONDecodeError
    — reproduced live: ~4000 such errors across a few seconds of concurrent
    save()/load() in a stress test. os.replace() guarantees any reader always
    sees either the complete old file or the complete new one, never a torn
    write.

    tempfile.mkstemp() (not a pid-based name) for the temp path: FastAPI runs
    concurrent requests as different THREADS of the same worker process, so
    an os.getpid()-keyed name is identical across two concurrent syncs of the
    same (sector, quarter) — reproduced live, a real run: two threads picked
    the same temp path, one's os.replace() succeeded, the other's then raised
    FileNotFoundError because its temp file had already been renamed away.
    mkstemp() is guaranteed unique per call, thread or process.
    """
    import tempfile
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise


def save(twin: TwinState) -> Path:
    """Write the vintage and append a line to the sector's history log.

    The state file is per (sector, quarter) and is overwritten on re-sync —
    it holds the *current best estimate* of that quarter. The append-only
    history log is what preserves the sequence of vintages, so a later
    re-sync of an old quarter (data revisions, a source coming back online)
    is visible rather than silently swallowed.
    """
    path = twin_path(twin.sector, twin.quarter)
    _atomic_write_text(path, json.dumps(twin.to_dict(), indent=2, default=str))
    persist.sync_file(path)

    prev = _last_history_entry(twin.sector, twin.quarter)
    entry = {
        "vintage": twin.vintage,
        "quarter": twin.quarter,
        "snapshot_id": twin.snapshot_id,
        "changed": prev is None or prev.get("snapshot_id") != twin.snapshot_id,
        "macro_crisis_prob": twin.macro.get("crisis_probability"),
        "n_alerts": len(twin.alert_cells()),
        "live": twin.provenance.get("live"),
        "code_version": twin.provenance.get("code_version"),
        "data_through": twin.macro.get("data_through"),
    }
    with history_path(twin.sector).open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    persist.sync_file(history_path(twin.sector))
    return path


def _read_history(sector: str) -> list[dict[str, Any]]:
    p = history_path(sector)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue        # a truncated final line (killed mid-append) is not fatal
    return out


def _last_history_entry(sector: str, quarter: str) -> dict[str, Any] | None:
    for e in reversed(_read_history(sector)):
        if e.get("quarter") == quarter:
            return e
    return None


def history(sector: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Vintage log for a sector, oldest first (or the last `limit` entries)."""
    h = _read_history(sector)
    return h[-limit:] if limit else h


def load(sector: str = "M", quarter: str | None = None) -> TwinState | None:
    """Read a stored vintage. With no quarter, returns the latest quarter held
    (quarter labels sort correctly as strings: 2024Q1 < 2024Q3 < 2025Q1)."""
    if quarter is not None:
        p = twin_path(sector, quarter)
        if not p.exists():
            return None
    else:
        candidates = sorted(twin_dir().glob(f"twin_{sector}_*.json"))
        if not candidates:
            return None
        p = candidates[-1]
    return TwinState.from_dict(json.loads(p.read_text()))


# --------------------------------------------------------------------------
# sync
# --------------------------------------------------------------------------
def _point_in_time_flags(nc: dict[str, Any], years_ahead: int = 0,
                         has_growth_forecast: bool = False) -> dict[str, Any]:
    """Did the as-of cut actually bind?

    nowcast(as_of=...) truncates every *fetched* source to that date, but its
    synthetic fallback (no live sources available, or none with enough usable
    history) is generated over a fixed window and returned before that
    truncation runs. A vintage built that way is stamped with the requested
    quarter while resting on data from after it — so record explicitly whether
    this vintage is a true point-in-time reconstruction rather than letting the
    quarter label imply it.
    """
    requested, through = nc.get("as_of_requested"), nc.get("data_through")
    if not requested:
        return {"point_in_time": False,
                "point_in_time_note": "no as-of cut requested — latest available data"}
    today = datetime.now(timezone.utc).date().isoformat()
    if requested > today:
        # `through <= requested` would otherwise read as "the cut bound" for
        # ANY future quarter (there's no future data to truncate away), and
        # silently report point_in_time=True — implying a real reconstruction
        # of a date that hasn't happened.
        if has_growth_forecast:
            note = (
                f"requested quarter ({requested}) is {years_ahead} year(s) ahead: "
                f"growth is a genuine LSTM forecast for that horizon "
                f"(cells[*].growth_forecast), not a reconstruction of the future "
                f"state — no live signal exists for a date that hasn't happened. "
                f"crisis_prob is still today's nowcast (through {through}), held "
                f"flat: KAIROS has no forward-projection model for crisis "
                f"probability itself yet, only for growth.")
        else:
            note = (
                f"requested quarter ({requested}) is in the future — there is no "
                f"data to cut at, and no growth forecast could be produced for it "
                f"either. This vintage is today's live nowcast (through {through}), "
                f"labelled with a future quarter, not a reconstruction of what "
                f"will be true then.")
        return {"point_in_time": False, "point_in_time_note": note}
    if through and through <= requested:
        return {"point_in_time": True, "point_in_time_note": None}
    return {
        "point_in_time": False,
        "point_in_time_note": (
            f"as-of cut did not bind: sources run through {through}, past the "
            f"requested {requested}. The offline/synthetic nowcast fallback is "
            f"generated over a fixed window and ignores the cut, so this vintage "
            f"is labelled with the quarter but is not a point-in-time "
            f"reconstruction of it."),
    }


def _years_ahead(quarter: str) -> int:
    """Whole calendar years `quarter` sits beyond the real current quarter,
    floored at 0. VA_Q (what the LSTM forecaster is trained on) is ANNUAL
    data, so a within-year quarter offset (e.g. "2026Q3" -> "2027Q1" is only
    2 quarters) isn't a meaningful forecasting resolution — this rounds to
    calendar-year granularity, the model's actual resolution, rather than
    implying a precision the data doesn't support."""
    from .state import current_quarter
    try:
        target_year = pd.Period(quarter, freq="Q").year
    except Exception:  # noqa: BLE001
        return 0
    now_year = pd.Period(current_quarter(), freq="Q").year
    return max(0, target_year - now_year)


def _future_growth_forecast(sector: str, years_ahead: int,
                            nc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Real N-years-ahead per-country growth from the LSTM forecaster
    (lstm_forecaster.forecast_panel_lstm's step_adjusted_growth) — a genuine
    forward projection, not today's nowcast wearing a future label. Capped at
    the trained horizon: beyond it there is no additional trained signal, so
    the last trained step is reused with an explicit note rather than
    silently implying more foresight than the model has.

    Deliberately growth-only: crisis_probability has no forward-projection
    model in KAIROS today (nowcast() is a same-period read of live signals,
    not a forecaster) — see the point-in-time note this feeds into."""
    try:
        from ..data.loader import load_panel
        from .lstm_forecaster import forecast_panel_lstm
        panel_ts = load_panel(sector=sector)
        fc = forecast_panel_lstm(panel_ts, nowcast=nc, sector=sector)
    except Exception:  # noqa: BLE001
        return {}
    meta = fc.pop("_meta", {}) if isinstance(fc, dict) else {}
    horizon = int(meta.get("horizon") or 3)
    step = min(years_ahead, horizon)  # cap: no trained signal beyond `horizon`
    out = {}
    for c, v in fc.items():
        steps = v.get("step_adjusted_growth") or []
        intervals = v.get("step_interval_80") or []
        if not steps:
            continue
        idx = min(step, len(steps)) - 1
        out[c] = {
            "growth_forecast": steps[idx],
            "growth_forecast_interval_80": intervals[idx] if idx < len(intervals) else None,
            "growth_forecast_years_ahead": years_ahead,
            "growth_forecast_model": meta.get("model", "LSTM"),
            "growth_forecast_beyond_trained_horizon": years_ahead > horizon,
        }
    return out


def _comparative_context(sector: str, countries: list[str],
                         as_of_year: int | None = None) -> dict[str, dict[str, Any]]:
    """Per-country RCA / business demography / FDI / top export market —
    the "why THIS country for THIS sector" layer (comparative_advantage.py,
    fdi.py, target_markets.py), folded into the twin so it's part of the
    persisted, dated state instead of only appearing in a chat answer.

    `as_of_year`: restrict every source to its own year at or before this one
    (default None: truly latest) — a POINT-IN-TIME reconstruction for a past
    quarter, matching what nowcast()'s `as_of` cut already does for
    crisis_prob/growth. Without this, re-syncing an old quarter (e.g.
    "2022Q1") would silently attach TODAY's RCA/FDI/export-market figures to
    a state labelled 2022 — internally inconsistent, and exactly the kind of
    "future label on old/unrelated data" this project treats as a bug
    (see _point_in_time_flags's future-quarter branch above).

    Each source is its own live external call and is independently wrapped:
    a rate-limited/unreachable source degrades to that source's fields simply
    being absent from the twin (never a fabricated value, never a failed
    sync) — same convention those modules already use internally. NOT added
    to STRUCTURAL_FIELDS: these are context, not inputs simulate() reasons
    over, so they don't change the counterfactual math."""
    out: dict[str, dict[str, Any]] = {c: {} for c in countries}
    try:
        # Called directly (not via the rca_by_country/business_demography_by_country
        # wrappers) so the underlying data YEAR is available too — worth
        # recording for audit ("which year's RCA is this, really") given the
        # whole point of this parameter is point-in-time trust.
        from .comparative_advantage import sector_specialization
        spec = sector_specialization(countries, nace_class=sector, as_of_year=as_of_year)
        for c, v in spec["by_country"].items():
            if v.get("rca") is not None:
                out[c]["rca"] = _clean(v["rca"])
                out[c]["rca_year"] = v.get("sector_va_year")
            for k in ("birth_rate_pct", "death_rate_pct", "birth_rate_year", "death_rate_year"):
                if v.get(k) is not None:
                    out[c][k] = _clean(v[k])
    except Exception:  # noqa: BLE001
        pass
    try:
        from .fdi import fdi_flow_by_country
        fdi = fdi_flow_by_country(sector, countries, as_of_year=as_of_year)
        for c, v in fdi.items():
            out[c]["fdi_net_inflow_usd_m"] = _clean(v.get("net_inflow_usd_m"))
            out[c]["fdi_year"] = v.get("year")
            if "yoy_growth_pct" in v:
                out[c]["fdi_yoy_growth_pct"] = _clean(v["yoy_growth_pct"])
    except Exception:  # noqa: BLE001
        pass
    try:
        from .target_markets import top_target_markets
        for c in countries:
            tm = top_target_markets(sector, c, top_n=1, as_of_year=as_of_year)
            markets = tm.get("top_markets") or []
            if markets:
                out[c]["top_export_partner"] = markets[0]["partner"]
                out[c]["top_export_partner_year"] = tm.get("year")
                out[c]["top_export_partner_value_th_eur"] = _clean(
                    markets[0]["export_value_th_eur"])
    except Exception:  # noqa: BLE001
        pass
    return out


def sync(sector: str = "M", quarter: str | None = None,
         live: bool | None = None, persist: bool = True) -> TwinState:
    """Bring the twin up to date for `sector` as of `quarter`, and store it.

    `quarter` is a real point-in-time cut, not a label: nowcast() truncates
    every source to data available at or before that quarter, so syncing
    2021Q2 reconstructs the state as it would have been seen then rather than
    stamping today's data with an old name.
    """
    from ..data.loader import load_cells
    from . import nowcasting as N
    from .live_context import get_live
    from .state import current_quarter
    from .supply_chain import supply_chain_analysis

    quarter = quarter or current_quarter()
    live = get_live() if live is None else bool(live)

    panel = load_cells(sector=sector)
    nc = N.nowcast(live=live, sector=sector, as_of=N._parse_quarter(quarter))
    proj = project_cells(panel, nc["crisis_probability"], sector, quarter)
    sc = supply_chain_analysis(panel, {"crisis_prob": proj["crisis_prob"]}, sector=sector)
    countries = panel["country"].tolist()
    years_ahead = _years_ahead(quarter)
    # Point-in-time cut for RCA/FDI/target-markets: the requested quarter's
    # year, clamped to THIS year for a future quarter (there's no future RCA
    # data — same "use latest known" fallback crisis_prob/growth already
    # apply to a future request, see _future_growth_forecast/_point_in_time_flags).
    try:
        req_year = pd.Period(quarter, freq="Q").year
    except Exception:  # noqa: BLE001
        req_year = None
    as_of_year = min(req_year, pd.Period(current_quarter(), freq="Q").year) if req_year else None
    comp = _comparative_context(sector, countries, as_of_year=as_of_year)
    future_growth = _future_growth_forecast(sector, years_ahead, nc) if years_ahead >= 1 else {}

    cells: dict[str, dict[str, Any]] = {}
    for _, row in panel.iterrows():
        c = row["country"]
        risk = sc["by_country"].get(c, {})
        cells[c] = {
            **{k: _clean(row[k]) for k in STRUCTURAL_FIELDS},
            "crisis_prob": _clean(proj["crisis_prob"].get(c)),
            "nowcast_growth": _clean(proj["nowcast_growth"].get(c)),
            "supply_risk": _clean(risk.get("risk_score")),
            "hhi": _clean(risk.get("hhi")),
            "binding_tier": risk.get("binding_tier"),
            **comp.get(c, {}),
            **{k: _clean(v) for k, v in future_growth.get(c, {}).items()},
        }

    twin = TwinState(
        sector=sector,
        quarter=quarter,
        vintage=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        macro={
            "crisis_probability": nc["crisis_probability"],
            "activity_index": nc["activity_index"],
            "latest_factor_z": nc["latest_factor_z"],
            "alert": nc["alert"],
            "n_months": nc["n_months"],
            "as_of_requested": nc.get("as_of_requested"),
            "data_through": nc.get("data_through"),
            "sources": nc["sources"],
        },
        cells=cells,
        provenance={
            "twin_version": TWIN_VERSION,
            "code_version": _code_version(),
            "live": live,
            "n_cells": len(cells),
            "sources": nc["sources"],
            "bottlenecks": sc.get("bottlenecks", []),
            "growth_forecast_years_ahead": years_ahead,
            "comparative_context_as_of_year": as_of_year,
            **_point_in_time_flags(nc, years_ahead, bool(future_growth)),
        },
    )
    twin.snapshot_id = twin.compute_snapshot_id()
    if persist:
        save(twin)
    return twin


def sync_or_load(sector: str = "M", quarter: str | None = None,
                 live: bool | None = None) -> TwinState:
    """Stored vintage for this (sector, quarter) if one exists, else sync one.

    Read paths (chat answers, dashboards) want *the* state, not a fresh fetch
    of it — this is the accessor they should use so an answer is anchored to a
    persisted, citable snapshot_id instead of whatever the network returned
    that second.
    """
    from .state import current_quarter
    quarter = quarter or current_quarter()
    existing = load(sector, quarter)
    return existing if existing is not None else sync(sector, quarter, live=live)


# --------------------------------------------------------------------------
# diff
# --------------------------------------------------------------------------
def diff(old: TwinState, new: TwinState) -> dict[str, Any]:
    """What moved between two vintages of the twin."""
    if old.sector != new.sector:
        return {"error": f"cannot diff across sectors ({old.sector} vs {new.sector})"}

    moves = []
    for c in sorted(set(old.cells) | set(new.cells)):
        o, n = old.cells.get(c), new.cells.get(c)
        if o is None or n is None:
            moves.append({"country": c,
                          "status": "added" if o is None else "removed"})
            continue
        d = {"country": c, "status": "present"}
        # rca/fdi/birth-death/growth_forecast: added after crisis_prob/
        # nowcast_growth/supply_risk existed, so an OLDER vintage's cells
        # simply won't have these keys — `.get(f)` returns None for it and
        # the isinstance guard below skips the delta rather than crashing or
        # fabricating a "from 0" change.
        for f in ("crisis_prob", "nowcast_growth", "supply_risk", "rca",
                 "fdi_net_inflow_usd_m", "birth_rate_pct", "death_rate_pct",
                 "growth_forecast"):
            ov, nv = o.get(f), n.get(f)
            d[f"d_{f}"] = (round(nv - ov, 4)
                           if isinstance(ov, (int, float)) and isinstance(nv, (int, float))
                           else None)
        # top_export_partner is categorical (a country code) — a delta
        # doesn't apply; report the from/to pair only when it actually
        # changed, so "who do we sell to most" shifts are visible too.
        o_mkt, n_mkt = o.get("top_export_partner"), n.get("top_export_partner")
        if o_mkt and n_mkt and o_mkt != n_mkt:
            d["top_export_partner_change"] = {"from": o_mkt, "to": n_mkt}
        moves.append(d)

    old_alerts, new_alerts = set(old.alert_cells()), set(new.alert_cells())
    movers = sorted((m for m in moves if m.get("d_crisis_prob") is not None),
                    key=lambda m: abs(m["d_crisis_prob"]), reverse=True)
    # A country can swap its top export market without a big crisis-prob
    # move (or any at all) — surfaced separately so it isn't lost inside the
    # crisis-ranked top_movers list.
    market_shifts = [{"country": m["country"], **m["top_export_partner_change"]}
                     for m in moves if "top_export_partner_change" in m]

    o_cp, n_cp = old.macro.get("crisis_probability"), new.macro.get("crisis_probability")
    d_macro = (round(n_cp - o_cp, 4)
               if isinstance(o_cp, (int, float)) and isinstance(n_cp, (int, float))
               else None)
    identical = old.snapshot_id == new.snapshot_id and bool(old.snapshot_id)

    # Recent headlines for context on WHY the numbers moved — a local-file
    # read of news_aggregator.py's persisted store (never live), kept as its
    # own field rather than blended into _diff_text below: _diff_text is a
    # plain computed-fact string (deltas/alerts, no LLM), and this codebase's
    # convention (answer.py's explain(), agent_output()'s narrative) is that
    # unverified news is always a separately labeled "color" field, never
    # merged into a string that reads as a computed fact.
    try:
        from .news_aggregator import get_news_context
        news_context = get_news_context(sector=new.sector, top_n=5)
    except Exception:  # noqa: BLE001
        news_context = []

    return {
        "sector": new.sector,
        "from": {"quarter": old.quarter, "vintage": old.vintage,
                 "snapshot_id": old.snapshot_id},
        "to": {"quarter": new.quarter, "vintage": new.vintage,
               "snapshot_id": new.snapshot_id},
        "identical": identical,
        "macro_crisis_prob": {"from": o_cp, "to": n_cp, "delta": d_macro},
        "entered_alert": sorted(new_alerts - old_alerts),
        "left_alert": sorted(old_alerts - new_alerts),
        "cells": moves,
        "top_movers": movers[:5],
        "export_market_shifts": market_shifts,
        "interpretation": _diff_text(old, new, identical, d_macro,
                                     sorted(new_alerts - old_alerts),
                                     sorted(old_alerts - new_alerts), movers,
                                     market_shifts),
        "news_context": news_context,
    }


def _diff_text(old: TwinState, new: TwinState, identical: bool,
               d_macro: float | None, entered: list[str], left: list[str],
               movers: list[dict], market_shifts: list[dict] | None = None) -> str:
    head = (f"Twin {new.sector}: {old.quarter} ({old.snapshot_id}) → "
            f"{new.quarter} ({new.snapshot_id}). ")
    if identical:
        return head + "State is byte-identical — nothing moved."
    parts = []
    if d_macro is not None:
        parts.append(f"macro crisis probability {d_macro:+.3f} "
                     f"({old.macro.get('crisis_probability')} → "
                     f"{new.macro.get('crisis_probability')})")
    if entered:
        parts.append(f"entered alert: {', '.join(entered)}")
    if left:
        parts.append(f"left alert: {', '.join(left)}")
    if movers:
        top = movers[0]
        parts.append(f"largest cell move {top['country']} "
                     f"{top['d_crisis_prob']:+.3f}")
    if market_shifts:
        parts.append("export market shifted for " + ", ".join(
            f"{m['country']} ({m['from']}→{m['to']})" for m in market_shifts))
    return head + ("; ".join(parts) if parts else "no material change") + "."


# --------------------------------------------------------------------------
# network diffusion (cross_country.py's Granger links, applied to shocks)
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _spillover_edges(sector: str, countries: tuple[str, ...]) -> tuple[tuple[str, str, float], ...]:
    """Directed, significant Granger-causal links between this twin's
    countries (cross_country.py, demeaned against the common EU cycle) — used
    by simulate() to let an idiosyncratic shock in one country spill over into
    the countries it structurally leads, instead of keeping every
    idiosyncratic shock artificially confined to the one country it was aimed
    at (a political crisis in Hungary, say, plausibly leans on Slovakia too).

    Cached on (sector, countries): the underlying VA_Q panel this analysis
    runs on is annual and does not change quarter to quarter, so recomputing
    the Granger regressions on every simulate() call would be wasted, and
    identical, work.

    Best-effort: too little history, too few countries, or a missing
    statsmodels install all degrade to an empty tuple via
    cross_country_spillovers' own "error" return — simulate() then behaves
    exactly as it did with no network diffusion, never an error of its own.
    """
    try:
        from .cross_country import cross_country_spillovers
        res = cross_country_spillovers(sector=sector, countries=list(countries))
        links = res.get("granger_links") or []
        return tuple((l["cause"], l["effect"], round(1.0 - l["p_value"], 4))
                     for l in links if l.get("significant"))
    except Exception:  # noqa: BLE001
        return ()


def _diffuse_idio_shock(sector: str, panel_countries: list[str],
                        idio: dict[str, float], damping: float) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Spread each direct idiosyncratic shock in `idio` along significant
    Granger links to the countries it structurally leads, weighted by
    `damping * (1 - p_value)`. Returns the ADDITIONAL per-country delta (not
    merged with `idio` — the caller decides how to combine them) plus the
    list of edges that actually fired, so simulate()'s response can show its
    work instead of just a bigger number nobody can trace back."""
    if not idio or damping <= 0:
        return {}, []
    edges = _spillover_edges(sector, tuple(sorted(panel_countries)))
    propagated: dict[str, float] = {}
    fired = []
    for cause, effect, weight in edges:
        if cause not in idio:
            continue
        add = damping * weight * idio[cause]
        propagated[effect] = propagated.get(effect, 0.0) + add
        fired.append({"cause": cause, "effect": effect, "weight": weight,
                      "propagated_delta": round(add, 4)})
    return propagated, fired


# --------------------------------------------------------------------------
# counterfactual simulation
# --------------------------------------------------------------------------
def simulate(twin: TwinState, crisis_prob_delta: float = 0.0,
             concentration_delta: float = 0.0, cpi_delta: float = 0.0,
             countries: list[str] | None = None, seed_offset: int = 0,
             idio_crisis_prob_delta: dict[str, float] | None = None,
             network_diffusion: bool = True,
             diffusion_damping: float = 0.35) -> dict[str, Any]:
    """Run a what-if against the twin, without mutating it.

    Shocks:
      crisis_prob_delta   shift the macro crisis probability (system-wide)
      concentration_delta shift tier-1 supplier concentration
      cpi_delta           shift institutional quality (CPI points)
      idio_crisis_prob_delta  per-country ADDITIVE crisis-prob shock, on top
                          of the system-wide one — e.g. {"HUN": 0.3} models a
                          political crisis in Hungary alone, distinct from an
                          EU-wide common shock every cell would otherwise
                          share equally. Default None: no idiosyncratic term,
                          identical to the pre-existing behavior.

    `countries` restricts the structural shocks (concentration, CPI) to a
    subset of cells; the macro shock is by definition system-wide, since it
    moves the common factor every cell loads on. `idio_crisis_prob_delta`
    keys not present in the twin are ignored rather than erroring, since a
    caller sampling per-country shocks across many scenarios (twin_mc.py)
    should not need to pre-filter its dict against this twin's exact panel.

    `network_diffusion` (default True) additionally spreads each
    idio_crisis_prob_delta entry along this sector's significant Granger
    links (see `_spillover_edges` / cross_country.py): a shock aimed at one
    country also nudges the countries it structurally leads, scaled by
    `diffusion_damping` (default 0.35, so a neighbour never moves more than
    35% as much as the country the shock was aimed at, even for a link with
    p-value -> 0). Set False to reproduce the pre-diffusion behavior exactly
    (e.g. for a caller that wants a shock confined to exactly the countries
    it named). Has no effect when no idio_crisis_prob_delta is given.
    """
    from .supply_chain import supply_chain_analysis

    panel = twin.to_panel()
    if panel.empty:
        return {"error": "twin has no cells to simulate"}

    targets = set(countries) if countries else set(panel["country"])
    unknown = targets - set(panel["country"])
    if unknown:
        return {"error": f"unknown countries for this twin: {sorted(unknown)}"}

    base_cp = float(twin.macro.get("crisis_probability") or 0.0)
    shocked_cp = float(np.clip(base_cp + crisis_prob_delta, 0.0, 1.0))

    direct_idio = dict(idio_crisis_prob_delta or {})
    spillover_delta, spillover_edges = (
        _diffuse_idio_shock(twin.sector, panel["country"].tolist(), direct_idio, diffusion_damping)
        if network_diffusion else ({}, []))
    if spillover_delta:
        idio_crisis_prob_delta = dict(direct_idio)
        for c, d in spillover_delta.items():
            idio_crisis_prob_delta[c] = idio_crisis_prob_delta.get(c, 0.0) + d

    shocked_panel = panel.copy()
    mask = shocked_panel["country"].isin(targets)
    if concentration_delta:
        shocked_panel.loc[mask, "tier1_concentration"] = np.clip(
            shocked_panel.loc[mask, "tier1_concentration"] + concentration_delta, 0.0, 1.0)
    if cpi_delta:
        shocked_panel.loc[mask, "CPI"] = np.clip(
            shocked_panel.loc[mask, "CPI"] + cpi_delta, 0.0, 100.0)

    def _state(p: pd.DataFrame, cp: float, idio=None) -> dict[str, Any]:
        proj = project_cells(p, cp, twin.sector, twin.quarter, seed_offset=seed_offset,
                             idio_crisis_prob=idio)
        sc = supply_chain_analysis(p, {"crisis_prob": proj["crisis_prob"]})
        return {"proj": proj, "risk": {c: v["risk_score"]
                                       for c, v in sc["by_country"].items()}}

    base = _state(panel, base_cp)
    shock = _state(shocked_panel, shocked_cp, idio=idio_crisis_prob_delta)

    rows = []
    for c in panel["country"]:
        b_cp, s_cp = base["proj"]["crisis_prob"][c], shock["proj"]["crisis_prob"][c]
        b_g, s_g = base["proj"]["nowcast_growth"][c], shock["proj"]["nowcast_growth"][c]
        b_r, s_r = base["risk"].get(c), shock["risk"].get(c)
        rows.append({
            "country": c,
            "crisis_prob": round(float(b_cp), 3),
            "crisis_prob_shocked": round(float(s_cp), 3),
            "d_crisis_prob": round(float(s_cp - b_cp), 3),
            "growth": round(float(b_g), 4),
            "growth_shocked": round(float(s_g), 4),
            "d_growth": round(float(s_g - b_g), 4),
            "supply_risk": b_r,
            "supply_risk_shocked": s_r,
            "d_supply_risk": (round(float(s_r - b_r), 2)
                              if b_r is not None and s_r is not None else None),
        })

    base_alerts = set(base["proj"]["alert_countries"])
    shock_alerts = set(shock["proj"]["alert_countries"])
    rows.sort(key=lambda r: abs(r["d_crisis_prob"]), reverse=True)

    idio_desc = (", ".join(f"{c} {d:+.2f}" for c, d in direct_idio.items())
                if direct_idio else "")
    shock_desc = ", ".join(
        p for p in [
            f"macro crisis prob {crisis_prob_delta:+.2f}" if crisis_prob_delta else "",
            f"concentration {concentration_delta:+.2f}" if concentration_delta else "",
            f"CPI {cpi_delta:+.1f}" if cpi_delta else "",
            f"idiosyncratic [{idio_desc}]" if idio_desc else "",
        ] if p) or "no shock"
    scope = "all cells" if not countries else ", ".join(sorted(targets))

    newly = sorted(shock_alerts - base_alerts)
    cleared = sorted(base_alerts - shock_alerts)
    mean_d = float(np.mean([r["d_crisis_prob"] for r in rows])) if rows else 0.0
    interpretation = (
        f"Counterfactual on twin {twin.sector} {twin.quarter} ({twin.snapshot_id}): "
        f"{shock_desc} applied to {scope}. Mean cell crisis probability moves "
        f"{mean_d:+.3f}"
        + (f"; newly on alert: {', '.join(newly)}" if newly else "")
        + (f"; cleared: {', '.join(cleared)}" if cleared else "")
        + (f"; largest move {rows[0]['country']} {rows[0]['d_crisis_prob']:+.3f}"
           if rows else "")
        + ". The twin itself is unchanged."
        + (f" Network diffusion (damping {diffusion_damping:.2f}) additionally spread "
           f"the idiosyncratic shock to {len(spillover_edges)} Granger-linked "
           f"neighbour(s): {', '.join(e['effect'] for e in spillover_edges)}."
           if spillover_edges else "")
    )

    return {
        "sector": twin.sector,
        "quarter": twin.quarter,
        "snapshot_id": twin.snapshot_id,
        "shock": {"crisis_prob_delta": crisis_prob_delta,
                  "concentration_delta": concentration_delta,
                  "cpi_delta": cpi_delta,
                  "idio_crisis_prob_delta": direct_idio or None,
                  "countries": sorted(targets) if countries else None,
                  "description": shock_desc},
        "network_diffusion": {
            "enabled": network_diffusion,
            "damping": diffusion_damping,
            "edges_fired": spillover_edges,
            "propagated_delta": {c: round(d, 4) for c, d in spillover_delta.items()},
        },
        "macro": {"crisis_prob": round(base_cp, 3),
                  "crisis_prob_shocked": round(shocked_cp, 3)},
        "cells": rows,
        "newly_on_alert": newly,
        "cleared_alert": cleared,
        "mean_d_crisis_prob": round(mean_d, 4),
        "interpretation": interpretation,
    }


# --------------------------------------------------------------------------
# scheduled sync + alerting
# --------------------------------------------------------------------------
def alerts_path(sector: str) -> Path:
    return twin_dir() / f"alerts_{sector}.jsonl"


def _post_webhook(url: str, payload: dict[str, Any]) -> None:
    """Best-effort POST of an alert event. A dead or misconfigured webhook
    must never break the sync loop that's watching for real alerts — same
    'a side channel failing is not the primary output failing' convention as
    news_aggregator's per-source fetch wrapping. `requests` is only an
    optional extra ([nowcast]/[news] in pyproject.toml), so a missing import
    degrades the same way as a network failure: silently skipped."""
    try:
        import requests
        requests.post(url, json=payload, timeout=5)
    except Exception:  # noqa: BLE001
        pass


def watch_once(sector: str = "M", quarter: str | None = None,
               live: bool | None = None, webhook_url: str | None = None) -> dict[str, Any]:
    """Sync one vintage and record any cells that newly crossed into alert
    since the PREVIOUS vintage held for this same (sector, quarter) — i.e.
    what changed as fresh data streamed in since the last sync, using
    diff()'s own entered_alert/left_alert fields rather than a separate
    alerting rule. This is the single tick an external scheduler (the --loop
    CLI below, cron, a systemd timer, launchd) drives on an interval; kept
    idempotent and side-effect-scoped to one (sector, quarter) so calling it
    from several schedulers/processes concurrently is safe (worst case: a
    duplicate alert line, never a corrupted one — same atomic-write guarantee
    save() already gives twin_path()).

    Returns {'alert_event': None} when nothing newly entered alert (including
    when this is the first sync ever for this quarter — there is no
    'previous' to compare against), so a caller can tell 'checked, all quiet'
    from 'checked, something moved' without re-parsing the diff itself.
    """
    from .state import current_quarter
    quarter = quarter or current_quarter()
    prev = load(sector, quarter)
    new = sync(sector, quarter, live=live)
    changed = prev is None or prev.snapshot_id != new.snapshot_id
    event = None
    if prev is not None and changed:
        d = diff(prev, new)
        if d.get("entered_alert"):
            event = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sector": sector, "quarter": quarter,
                "entered_alert": d["entered_alert"],
                "left_alert": d.get("left_alert") or [],
                "macro_crisis_prob": d["macro_crisis_prob"],
                "from_snapshot_id": prev.snapshot_id,
                "to_snapshot_id": new.snapshot_id,
                "interpretation": d["interpretation"],
            }
            with alerts_path(sector).open("a") as fh:
                fh.write(json.dumps(event) + "\n")
            persist.sync_file(alerts_path(sector))
            if webhook_url:
                _post_webhook(webhook_url, event)
    return {"twin": new, "changed": changed, "alert_event": event}


def alerts(sector: str = "M", limit: int | None = None) -> list[dict[str, Any]]:
    """Persisted alert-crossing log for a sector, oldest first (or the last
    `limit` entries) — every tick of watch_once() that found a country newly
    entering alert. Empty (not an error) when nothing has ever fired, same
    'no history yet is a valid state' convention as history()."""
    p = alerts_path(sector)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue        # a truncated final line (killed mid-append) is not fatal
    return out[-limit:] if limit else out


# --------------------------------------------------------------------------
# multi-sector portfolio view
# --------------------------------------------------------------------------
def portfolio(sectors: list[str] | None = None, quarter: str | None = None) -> dict[str, Any]:
    """A cross-sector view over whatever twins are already stored: which
    sector currently carries the most systemic risk, and which countries are
    on alert in more than one sector at once (a country in trouble in ONE
    sector is a local story; the same country on alert across several sectors
    at the same quarter is an economy-wide one this per-sector twin can't see
    on its own).

    Read-only — never syncs. A portfolio call spans many sectors, and forcing
    a live sync (the ~13-fetch cost of a single /twin/sync) for each of them
    on every call would make this N times more expensive than the state it's
    summarizing; call /twin/sync for whichever sectors need a fresh vintage
    first, same as any other twin read. Sectors with no stored twin (for this
    quarter or at all) are reported in `sectors_missing` rather than failing
    the whole call — a portfolio over a partially-populated fleet of twins is
    still useful, and demanding all-or-nothing would make the feature
    unusable until every sector had been synced at least once.
    """
    from ..data.loader import NACE_SECTORS
    sectors = sectors or list(NACE_SECTORS.keys())

    per_sector: list[dict[str, Any]] = []
    missing: list[str] = []
    country_alert_sectors: dict[str, list[str]] = {}
    for s in sectors:
        t = load(s, quarter)
        if t is None:
            missing.append(s)
            continue
        alert_cells = t.alert_cells()
        for c in alert_cells:
            country_alert_sectors.setdefault(c, []).append(s)
        per_sector.append({
            "sector": s, "quarter": t.quarter, "snapshot_id": t.snapshot_id,
            "macro_crisis_prob": t.macro.get("crisis_probability"),
            "n_alert_cells": len(alert_cells), "alert_cells": alert_cells,
        })
    per_sector.sort(key=lambda r: r["macro_crisis_prob"] if r["macro_crisis_prob"] is not None else -1,
                    reverse=True)

    cross_sector_alert = sorted(
        ({"country": c, "n_sectors_on_alert": len(ss), "sectors": sorted(ss)}
         for c, ss in country_alert_sectors.items() if len(ss) >= 2),
        key=lambda r: -r["n_sectors_on_alert"])

    cps = [r["macro_crisis_prob"] for r in per_sector if r["macro_crisis_prob"] is not None]
    mean_cp = float(np.mean(cps)) if cps else None
    top = per_sector[0] if per_sector else None

    return {
        "sectors_requested": sectors,
        "sectors_covered": [r["sector"] for r in per_sector],
        "sectors_missing": missing,
        "quarter": quarter,
        "eu_mean_macro_crisis_prob": round(mean_cp, 3) if mean_cp is not None else None,
        "highest_risk_sector": top,
        "per_sector": per_sector,
        "cross_sector_alert_countries": cross_sector_alert,
        "interpretation": (
            f"Portfolio over {len(per_sector)}/{len(sectors)} requested sectors with a "
            f"stored twin" + (f" (missing: {', '.join(missing)})" if missing else "") + ". "
            + (f"EU-wide mean macro crisis probability {mean_cp:.3f}. "
               if mean_cp is not None else "")
            + (f"Highest-risk sector: {top['sector']} ({top['macro_crisis_prob']}). "
               if top and top["macro_crisis_prob"] is not None else "")
            + (f"{len(cross_sector_alert)} countr{'y is' if len(cross_sector_alert) == 1 else 'ies are'} "
               "on alert in 2+ sectors at once: "
               + ", ".join(f"{r['country']} ({r['n_sectors_on_alert']})"
                          for r in cross_sector_alert[:5]) + "."
               if cross_sector_alert else "No country is on alert in more than one sector.")
        ),
    }


# --------------------------------------------------------------------------
# CLI: periodic sync + alert watch (mirrors news_aggregator.py's --loop)
# --------------------------------------------------------------------------
def main() -> None:
    import argparse
    import time as _time
    parser = argparse.ArgumentParser(
        description="KAIROS digital twin — periodic sync + alert watch")
    parser.add_argument("--sector", default="M", help="NACE sector code")
    parser.add_argument("--loop", type=int, default=0,
                        help="if >0, sync every N seconds forever instead of once "
                             "(e.g. --loop 3600 for hourly)")
    parser.add_argument("--offline", action="store_true",
                        help="sync against offline/synthetic sources instead of live")
    parser.add_argument("--webhook", default=os.getenv("KAIROS_TWIN_ALERT_WEBHOOK") or None,
                        help="POST newly-entered-alert events here; default from "
                             "KAIROS_TWIN_ALERT_WEBHOOK, unset means no webhook")
    args = parser.parse_args()
    while True:
        try:
            r = watch_once(sector=args.sector, live=not args.offline, webhook_url=args.webhook)
            tag = "ALERT" if r["alert_event"] else ("changed" if r["changed"] else "unchanged")
            print(f"[twin] {args.sector} {r['twin'].quarter} {r['twin'].snapshot_id} — {tag}")
            if r["alert_event"]:
                print(f"[twin]   {r['alert_event']['interpretation']}")
        except Exception as e:  # noqa: BLE001
            print(f"[twin] sync failed: {e}")
        if args.loop <= 0:
            break
        _time.sleep(args.loop)


if __name__ == "__main__":
    main()
