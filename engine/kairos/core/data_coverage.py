"""How much of a sector's resilience analysis rests on real source data.

``data.loader.load_panel`` / ``load_cells`` quietly fill whatever they cannot find with
synthetic values: a missing (country, year) value-added observation, a country without a CPI
score, a country-year without an ECI value. The resilience analysis then runs on the mixed panel
without saying so. This module reads the same source files the loader reads, mirrors its
selection rules, and reports, per sector, what was real and what was filled — without changing the
loader or any calculation.

What enters the analytical result:
  * the drawdown of a country uses VA_Q in [crisis_year - 1, crisis_year + 2] for each crisis
    (``resilience._drawdown``); a synthetic value in that window enters that country's drawdown;
  * the regression's covariates are CPI (from ``load_cells``) and the last-year ECI of the panel; a
    country without a real value contributes a synthetic one to R².
Synthetic rows OUTSIDE those windows are counted but do not enter the result.
"""
from __future__ import annotations

from typing import Any, Callable

CRISIS_LEAD = 1        # resilience._drawdown: peak = level the year before the crisis year
CRISIS_TRAIL = 2       # ... trough = min over the crisis year and the two after
PANEL_START = 1995     # load_panel's first year


def _long(frame_fn, path, sector: str, col: str):
    frame = frame_fn(path, sector)
    if frame is None or col not in frame.columns:
        return None
    return frame[["country", "year", col]].dropna()


def _covariate_sources(data_dir) -> dict[str, Any]:
    """Which countries have a REAL CPI score and which (country, year) pairs have a real ECI."""
    from ..data import loader as L
    cpi = L._load_cpi(data_dir, 2021) or {}
    eci_pairs: set[tuple[str, int]] = set()
    eci_by_country: set[str] = set()
    df = L._read_csv(data_dir / "growth_proj_eci_rankings.csv")
    if df is not None:
        ccol = L._find_col(df, r"iso3", r"country.*code", r"^country")
        ycol = L._find_col(df, r"^year$", r"year")
        ecol = L._find_col(df, r"eci_hs12", r"eci_hs92", r"eci_sitc", r"\beci\b")
        if ccol and ecol:
            import pandas as pd
            tmp = df.dropna(subset=[ecol])
            for _, r in tmp.iterrows():
                c = L._iso3(r[ccol])
                eci_by_country.add(c)
                if ycol:
                    y = pd.to_numeric(r[ycol], errors="coerce")
                    if y == y:
                        eci_pairs.add((c, int(y)))
    return {"cpi": set(cpi), "eci_pairs": eci_pairs, "eci_countries": eci_by_country,
            "eci_has_year": bool(eci_pairs)}


def make_probe() -> Callable[[str], dict[str, Any]]:
    """A per-sector coverage function. The covariate sources do not depend on the sector, so
    they are read once per probe, not once per sector."""
    cache: dict[str, Any] = {}

    def probe(sector: str) -> dict[str, Any]:
        from ..data import loader as L
        from .config import CFG
        from .resilience import CRISIS_YEARS
        d = CFG.data_dir
        if "cov" not in cache:
            cache["cov"] = _covariate_sources(d)
        cov = cache["cov"]
        countries = list(L.DEFAULT_COUNTRIES)
        na, ca = d / "national_accounts_by_sector.xlsx", d / "capital_accounts_by_sector.xlsx"
        va = _long(L._klems_sector_frame, na, sector, "VA_Q")
        emp = _long(L._klems_sector_frame, na, sector, "EMP")
        gf = _long(L._klems_sector_frame, ca, sector, "I_GFCF")
        ends = [int(f["year"].max()) for f in (va, emp, gf) if f is not None and len(f)]
        end_year = max(ends) if ends else 2021          # exactly load_panel's rule
        years = list(range(PANEL_START, end_year + 1))
        real: set[tuple[str, int]] = set()
        if va is not None:
            for c, y in zip(va["country"], va["year"]):
                if c in countries and PANEL_START <= int(y) <= end_year:
                    real.add((c, int(y)))
        panel_rows = len(countries) * len(years)
        by_country = {c: sum(1 for y in years if (c, y) in real) for c in countries}
        with_source = [c for c in countries if by_country[c] > 0]
        full = [c for c in countries if by_country[c] == len(years)]
        window_years = sorted({y for cy in CRISIS_YEARS.values()
                               for y in range(cy - CRISIS_LEAD, cy + CRISIS_TRAIL + 1)
                               if PANEL_START <= y <= end_year})
        win_missing = {c: [y for y in window_years if (c, y) not in real] for c in countries}
        win_countries = [c for c in countries if win_missing[c]]
        win_rows = sum(len(v) for v in win_missing.values())

        cpi_missing = [c for c in countries if c not in cov["cpi"]]
        if cov["eci_has_year"]:
            eci_missing = [c for c in countries if (c, end_year) not in cov["eci_pairs"]]
        else:
            eci_missing = [c for c in countries if c not in cov["eci_countries"]]
        n = len(countries)
        level_synth = bool(win_rows)
        covariate_synth = bool(cpi_missing or eci_missing)
        source_rows = len(real)
        out = {
            "source_rows": source_rows,
            "synthetic_rows": panel_rows - source_rows,
            "panel_rows": panel_rows,
            "row_coverage_ratio": round(source_rows / panel_rows, 4) if panel_rows else 0.0,
            "panel_years": [years[0], years[-1]] if years else None,
            "countries_in_panel": n,
            "countries_with_source": len(with_source),
            "country_coverage_ratio": round(len(with_source) / n, 4) if n else 0.0,
            "countries_fully_observed": len(full),
            "crisis_window_years": window_years,
            "synthetic_rows_in_crisis_windows": win_rows,
            "countries_with_synthetic_in_crisis_windows": win_countries,
            "covariates": {
                "CPI": {"countries_with_source": n - len(cpi_missing), "synthetic_countries": cpi_missing},
                "ECI": {"countries_with_source": n - len(eci_missing), "synthetic_countries": eci_missing},
            },
            "synthetic_in_resilience_level": level_synth,
            "synthetic_in_r2": level_synth or covariate_synth,
        }
        return out

    return probe


def classify(cov: dict[str, Any] | None) -> tuple[str, list[str]]:
    """('observed' | 'exploratory', reasons). Only a sector whose level AND R² rest on real
    observations is 'observed'; with no coverage information nothing is assumed."""
    if cov is None:
        return "exploratory", ["data provenance was not assessed"]
    why: list[str] = []
    if cov["source_rows"] == 0:
        why.append("no source value-added rows")
    if cov["synthetic_in_resilience_level"]:
        why.append(f"{cov['synthetic_rows_in_crisis_windows']} synthetic-filled value-added rows in the crisis "
                   f"windows ({len(cov['countries_with_synthetic_in_crisis_windows'])} countries) enter the "
                   "drawdowns")
    for name, c in cov["covariates"].items():
        if c["synthetic_countries"]:
            why.append(f"{len(c['synthetic_countries'])} countries have a synthetic {name} value in the regression")
    return ("exploratory" if why else "observed"), why
