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

`snapshot_id` deliberately excludes the sync timestamp, so re-syncing an
unchanged world reproduces the same id: "has the state moved?" is answerable
without diffing every field.
"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import zlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG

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
                  sector: str, quarter: str) -> dict[str, Any]:
    """Derive the per-cell state from the macro crisis probability.

    The macro factor is modulated per cell by supplier concentration,
    institutional quality (CPI) and VoC distance (VDI). This is the twin's
    state-projection step and `agent_nowcasting` calls the same function, so
    the twin and the live agent path can never disagree about what a cell's
    crisis probability is.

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
    """
    rng = np.random.default_rng(zlib.crc32(f"{sector}{quarter}".encode()))
    conc = panel["tier1_concentration"].to_numpy()
    cpi = panel["CPI"].to_numpy() / 100
    vdi = panel["VDI"].to_numpy()
    vdi_n = (vdi - vdi.min()) / (vdi.max() - vdi.min() + 1e-9)
    crisis_prob = np.clip(
        0.5 * macro_cp + 0.3 * conc - 0.2 * cpi + 0.2 * vdi_n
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


def save(twin: TwinState) -> Path:
    """Write the vintage and append a line to the sector's history log.

    The state file is per (sector, quarter) and is overwritten on re-sync —
    it holds the *current best estimate* of that quarter. The append-only
    history log is what preserves the sequence of vintages, so a later
    re-sync of an old quarter (data revisions, a source coming back online)
    is visible rather than silently swallowed.
    """
    path = twin_path(twin.sector, twin.quarter)
    path.write_text(json.dumps(twin.to_dict(), indent=2, default=str))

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
def _point_in_time_flags(nc: dict[str, Any]) -> dict[str, Any]:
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
    sc = supply_chain_analysis(panel, {"crisis_prob": proj["crisis_prob"]})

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
            **_point_in_time_flags(nc),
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
        for f in ("crisis_prob", "nowcast_growth", "supply_risk"):
            ov, nv = o.get(f), n.get(f)
            d[f"d_{f}"] = (round(nv - ov, 4)
                           if isinstance(ov, (int, float)) and isinstance(nv, (int, float))
                           else None)
        moves.append(d)

    old_alerts, new_alerts = set(old.alert_cells()), set(new.alert_cells())
    movers = sorted((m for m in moves if m.get("d_crisis_prob") is not None),
                    key=lambda m: abs(m["d_crisis_prob"]), reverse=True)

    o_cp, n_cp = old.macro.get("crisis_probability"), new.macro.get("crisis_probability")
    d_macro = (round(n_cp - o_cp, 4)
               if isinstance(o_cp, (int, float)) and isinstance(n_cp, (int, float))
               else None)
    identical = old.snapshot_id == new.snapshot_id and bool(old.snapshot_id)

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
        "interpretation": _diff_text(old, new, identical, d_macro,
                                     sorted(new_alerts - old_alerts),
                                     sorted(old_alerts - new_alerts), movers),
    }


def _diff_text(old: TwinState, new: TwinState, identical: bool,
               d_macro: float | None, entered: list[str], left: list[str],
               movers: list[dict]) -> str:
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
    return head + ("; ".join(parts) if parts else "no material change") + "."


# --------------------------------------------------------------------------
# counterfactual simulation
# --------------------------------------------------------------------------
def simulate(twin: TwinState, crisis_prob_delta: float = 0.0,
             concentration_delta: float = 0.0, cpi_delta: float = 0.0,
             countries: list[str] | None = None) -> dict[str, Any]:
    """Run a what-if against the twin, without mutating it.

    Shocks:
      crisis_prob_delta   shift the macro crisis probability (system-wide)
      concentration_delta shift tier-1 supplier concentration
      cpi_delta           shift institutional quality (CPI points)

    `countries` restricts the structural shocks (concentration, CPI) to a
    subset of cells; the macro shock is by definition system-wide, since it
    moves the common factor every cell loads on.

    Baseline is re-derived from the stored state rather than read off it, so
    baseline and shocked pass through exactly the same code path with the same
    RNG seed — every reported difference is caused by the shock.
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

    shocked_panel = panel.copy()
    mask = shocked_panel["country"].isin(targets)
    if concentration_delta:
        shocked_panel.loc[mask, "tier1_concentration"] = np.clip(
            shocked_panel.loc[mask, "tier1_concentration"] + concentration_delta, 0.0, 1.0)
    if cpi_delta:
        shocked_panel.loc[mask, "CPI"] = np.clip(
            shocked_panel.loc[mask, "CPI"] + cpi_delta, 0.0, 100.0)

    def _state(p: pd.DataFrame, cp: float) -> dict[str, Any]:
        proj = project_cells(p, cp, twin.sector, twin.quarter)
        sc = supply_chain_analysis(p, {"crisis_prob": proj["crisis_prob"]})
        return {"proj": proj, "risk": {c: v["risk_score"]
                                       for c, v in sc["by_country"].items()}}

    base = _state(panel, base_cp)
    shock = _state(shocked_panel, shocked_cp)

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

    shock_desc = ", ".join(
        p for p in [
            f"macro crisis prob {crisis_prob_delta:+.2f}" if crisis_prob_delta else "",
            f"concentration {concentration_delta:+.2f}" if concentration_delta else "",
            f"CPI {cpi_delta:+.1f}" if cpi_delta else "",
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
    )

    return {
        "sector": twin.sector,
        "quarter": twin.quarter,
        "snapshot_id": twin.snapshot_id,
        "shock": {"crisis_prob_delta": crisis_prob_delta,
                  "concentration_delta": concentration_delta,
                  "cpi_delta": cpi_delta,
                  "countries": sorted(targets) if countries else None,
                  "description": shock_desc},
        "macro": {"crisis_prob": round(base_cp, 3),
                  "crisis_prob_shocked": round(shocked_cp, 3)},
        "cells": rows,
        "newly_on_alert": newly,
        "cleared_alert": cleared,
        "mean_d_crisis_prob": round(mean_d, 4),
        "interpretation": interpretation,
    }
