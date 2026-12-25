"""Capital–labour co-movement, substitution and automation: a descriptive, data-audited workflow.

Four user questions are related but NOT equivalent, and this module keeps them apart:

  1. descriptive co-movement   did capital and labour move together or in opposite directions?
  2. estimated substitutability  an elasticity of substitution, only if the data identify one
  3. technological automation susceptibility  needs ICT/software/robot/task proxies of automation
  4. causality                 never inferred here

What the EU KLEMS workbooks in this system contain (see ``audit``) supports (1) only. They hold real
capital STOCKS and investment by asset, employment, hours, real value added, labour compensation and
current-price value added. They hold NO capital user cost / rental price, NO capital services, NO capital
compensation (value added less labour compensation is a residual that includes mixed income, not a
measured return to capital), NO labour composition and NO robot/software-adoption/task data. So

  * the substitution elasticity is reported as "Not estimable with the available data", with exactly what
    is missing — it is never estimated from investment and employment alone;
  * ICT capital is reported as ICT-CAPITAL INTENSITY, never as automation potential;
  * a fall in employment while real value added also falls is flagged as an output decline, not
    attributed to capital substitution.

Data are read read-only from ``CFG.data_dir``; nothing is written, nothing licensed is copied into a
result beyond derived summary statistics, and a missing workbook yields ``data_unavailable`` — the
synthetic fallback of ``data.loader`` is never used here. Rows can be flagged synthetic (``_synthetic``);
a sector whose used observations include any is exploratory and excluded from every ranking.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import nace
from . import resilience_all as RA
from . import sector_request as SR

NOT_ESTIMABLE = "Not estimable with the available data"
DEFAULT_PERIOD = (2000, 2019)           # common window; ends before the pandemic, starts where every country reports
MIN_YEARS = 10                          # observed years needed in a country-sector window for a trend
FLAT_TOLERANCE = 0.001                  # |trend growth| below 0.1% a year is "no clear direction"
MIN_COUNTRIES = 5                       # country-sector cells needed for a sector result
BOOTSTRAP_DRAWS = 1000

NA_FILE, CA_FILE = "national_accounts_by_sector.xlsx", "capital_accounts_by_sector.xlsx"
# Workbook columns this module may use. Anything else is not assumed to exist.
ICT_ASSETS = ("IT", "CT", "Soft_DB")                       # IT equipment, communication tech, software & databases
NON_ICT_ASSETS = ("OMach", "TraEq", "OCon", "Rstruc", "OIPP", "RD")   # cultivated assets (Cult) are excluded
_NA_COLS = ("COMP", "EMP", "EMPE", "H_EMP", "H_EMPE", "VA_Q", "VA_CP", "GO_Q")
_CA_COLS = (["Kq_GFCF", "K_GFCF", "Iq_GFCF"]
            + [f"{p}_{a}" for p in ("Kq", "K", "Iq") for a in ICT_ASSETS + NON_ICT_ASSETS])
_NATIONAL_AGGREGATE = re.compile(r"^(EU|EA)")

CATEGORIES = {
    "capital_up_labour_down": "capital increasing, labour decreasing",
    "capital_up_labour_up": "capital and labour both increasing",
    "capital_down_labour_down": "capital and labour both decreasing",
    "capital_down_labour_up": "capital decreasing, labour increasing",
    "indeterminate": "no clear direction in capital or labour (within the flat tolerance)",
}

# ------------------------------------------------------------------ data
_CACHE: dict[tuple, pd.DataFrame] = {}


def _read(path: Path) -> dict[str, pd.DataFrame] | None:
    if not path.exists():
        return None
    for engine in ("calamine", None):
        try:
            return pd.read_excel(path, sheet_name=None, header=1, **({"engine": engine} if engine else {}))
        except Exception:  # noqa: BLE001
            continue
    return None


def load_long(data_dir: Path | None = None) -> pd.DataFrame | None:
    """The national-accounts and capital-accounts workbooks merged on (sector, country, year), national
    economies only (EU/euro-area aggregates dropped). None when either workbook is absent or unreadable.
    Read-only; cached per file modification time."""
    from .config import CFG
    d = Path(data_dir or CFG.data_dir)
    na_p, ca_p = d / NA_FILE, d / CA_FILE
    if not (na_p.exists() and ca_p.exists()):
        return None
    key = (str(na_p), na_p.stat().st_mtime_ns, str(ca_p), ca_p.stat().st_mtime_ns)
    if key in _CACHE:
        return _CACHE[key]
    na, ca = _read(na_p), _read(ca_p)
    if not na or not ca:
        return None

    def stack(sheets: dict, cols: tuple | list) -> pd.DataFrame:
        parts = []
        for df in sheets.values():
            if {"NACE Code", "Geo Code", "Year"} <= set(df.columns):
                keep = ["NACE Code", "Geo Code", "Year"] + [c for c in cols if c in df.columns]
                parts.append(df[keep])
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return out.rename(columns={"NACE Code": "sector", "Geo Code": "country", "Year": "year"})

    a, b = stack(na, _NA_COLS), stack(ca, _CA_COLS)
    if a.empty or b.empty:
        return None
    m = a.merge(b, on=["sector", "country", "year"], how="outer")
    m["sector"] = m["sector"].astype(str).str.strip()
    m["country"] = m["country"].astype(str).str.strip()
    m = m[~m["country"].str.match(_NATIONAL_AGGREGATE)]
    m["year"] = pd.to_numeric(m["year"], errors="coerce")
    m = m.dropna(subset=["year"]).astype({"year": int})
    _CACHE.clear()                      # one workbook pair in memory at a time
    _CACHE[key] = m
    return m


# ----------------------------------------------------------------- audit
def _present(df: pd.DataFrame | None, col: str) -> dict[str, Any]:
    if df is None or col not in df.columns or not df[col].notna().any():
        return {"available": False}
    s = df.loc[df[col].notna()]
    return {"available": True, "column": col, "first_year": int(s["year"].min()), "last_year": int(s["year"].max()),
            "observations": int(len(s)), "countries": int(s["country"].nunique()), "sectors": int(s["sector"].nunique())}


def audit(df: pd.DataFrame | None) -> dict[str, Any]:
    """Which of the variables the analysis could use are actually in the data, with real coverage — read from
    the data, never assumed from EU KLEMS naming conventions."""
    def group(names: dict[str, str]) -> dict[str, Any]:
        return {label: _present(df, col) for label, col in names.items()}

    cols = set(df.columns) if df is not None else set()
    out = {
        "data_available": df is not None,
        "capital": group({"real_capital_stock_total": "Kq_GFCF", "capital_stock_current_prices_total": "K_GFCF",
                          **{f"real_capital_stock_{a}": f"Kq_{a}" for a in ICT_ASSETS + NON_ICT_ASSETS}}),
        "investment": group({"real_investment_total": "Iq_GFCF",
                             **{f"real_investment_{a}": f"Iq_{a}" for a in ICT_ASSETS + NON_ICT_ASSETS}}),
        "labour": group({"employment_persons": "EMP", "employees": "EMPE", "hours_worked": "H_EMP",
                         "hours_worked_employees": "H_EMPE", "labour_compensation": "COMP"}),
        "output": group({"real_value_added": "VA_Q", "value_added_current_prices": "VA_CP", "real_gross_output": "GO_Q"}),
        # variables the task names that this workbook family does not contain: looked up, not assumed
        "not_in_workbook": {
            "capital_services": "no capital-services volume index (only capital stocks)",
            "capital_compensation": "no measured capital compensation (value added less labour compensation is a "
                                    "residual that includes mixed income and is not used as one)",
            "capital_user_cost": "no user cost of capital / rental price (no depreciation, required return or "
                                 "capital-gain terms; Ip_* are investment-goods price indices)",
            "labour_composition": "no skill, education or age composition of labour",
            "automation_proxies": "no robot stock, software-adoption, task-content or AI-exposure measure "
                                  "(ICT capital stock is the closest series and is not an automation measure)",
        },
        "ict_vs_non_ict": {"separable": all(f"Kq_{a}" in cols for a in ICT_ASSETS + NON_ICT_ASSETS[:3]),
                           "ict_assets": list(ICT_ASSETS), "non_ict_assets": list(NON_ICT_ASSETS),
                           "aggregation": "sum of chain-linked asset volumes (an approximation: chain-linked volumes "
                                          "are not exactly additive)"},
    }
    return out


def substitution_status(aud: dict[str, Any], df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Whether a capital–labour substitution elasticity can be estimated, and if not exactly why.

    Identification of an elasticity of substitution from a CES/translog cost-share or factor-demand model needs
    quantities AND the price of capital relative to the price of labour, over enough countries and years. A wage
    is derivable (compensation per hour); a capital user cost is not in the workbook."""
    have_user_cost = bool(df is not None and "user_cost" in df.columns and df["user_cost"].notna().any())
    needs = {
        "capital_quantity": audit_ok(aud, "capital", "real_capital_stock_total"),
        "labour_quantity": audit_ok(aud, "labour", "hours_worked") or audit_ok(aud, "labour", "employment_persons"),
        "real_value_added": audit_ok(aud, "output", "real_value_added"),
        "wage_(labour_compensation_per_hour)": audit_ok(aud, "labour", "labour_compensation") and audit_ok(aud, "labour", "hours_worked"),
        "capital_user_cost_or_rental_price": have_user_cost,
    }
    missing = [k for k, v in needs.items() if not v]
    if missing:
        return {"status": NOT_ESTIMABLE, "estimated": False, "missing": missing,
                "present": [k for k, v in needs.items() if v],
                "explanation": ("An elasticity of substitution is identified from how the capital–labour ratio responds to the "
                                "relative price of capital and labour. Missing here: " + ", ".join(missing)
                                + ". Investment and employment alone cannot identify substitution: they move together or "
                                  "apart for many reasons (demand, technology, relative prices, the cycle)."),
                "would_be_needed": ("a capital user-cost series by country, sector and year (asset prices, depreciation and a "
                                    "required rate of return), ideally capital services rather than stocks, labour composition, "
                                    "and valid instruments for the endogenous factor prices")}
    return {"status": "estimable", "estimated": False, "missing": [], "present": list(needs),
            "explanation": "required series are present; run estimate_substitution"}


def audit_ok(aud: dict[str, Any], group: str, key: str) -> bool:
    return bool(aud.get(group, {}).get(key, {}).get("available"))


# ------------------------------------------------- trend growth and classes
def _trend(years: np.ndarray, values: np.ndarray) -> float:
    """Log-linear OLS trend growth (per year) of a positive series."""
    x = years - years.mean()
    y = np.log(values)
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def classify(g_capital: float | None, g_labour: float | None, tol: float = FLAT_TOLERANCE) -> str:
    if g_capital is None or g_labour is None or not math.isfinite(g_capital) or not math.isfinite(g_labour):
        return "indeterminate"
    if abs(g_capital) < tol or abs(g_labour) < tol:
        return "indeterminate"
    return f"capital_{'up' if g_capital > 0 else 'down'}_labour_{'up' if g_labour > 0 else 'down'}"


def _sum_assets(frame: pd.DataFrame, prefix: str, assets: tuple) -> pd.Series | None:
    cols = [f"{prefix}_{a}" for a in assets]
    if not all(c in frame.columns for c in cols):
        return None
    block = frame[cols]
    return block.sum(axis=1).where(block.notna().all(axis=1))        # all assets must be observed; nothing is filled


AGGREGATION_TOLERANCE = 0.005     # the two aggregations must agree within 0.5 percentage points a year


def _weighted_growth(f: pd.DataFrame, assets: tuple) -> float | None:
    """Alternative aggregate: asset trend growth weighted by each asset's mean current-price share of the group
    (Törnqvist-style). Used only as a sensitivity check on the summed chain-linked volumes."""
    q, k = [f"Kq_{a}" for a in assets], [f"K_{a}" for a in assets]
    if not all(c in f.columns for c in q + k):
        return None
    sub = f.dropna(subset=q + k)
    sub = sub[(sub[q] > 0).all(axis=1) & (sub[k] > 0).all(axis=1)]
    if len(sub) < MIN_YEARS:
        return None
    w = sub[k].div(sub[k].sum(axis=1), axis=0).mean()
    yrs = sub["year"].to_numpy(float)
    return float(sum(w[kk] * _trend(yrs, sub[qq].to_numpy(float)) for qq, kk in zip(q, k)))


def _cell(frame: pd.DataFrame, period: tuple[int, int]) -> dict[str, Any] | None:
    """Trend growth rates for ONE country-sector over the years where every core series is observed."""
    lo, hi = period
    f = frame[(frame["year"] >= lo) & (frame["year"] <= hi)].sort_values("year").copy()
    core = ["Kq_GFCF", "EMP", "H_EMP", "VA_Q"]
    if any(c not in f.columns for c in core):
        return None
    ict, non_ict = _sum_assets(f, "Kq", ICT_ASSETS), _sum_assets(f, "Kq", NON_ICT_ASSETS)
    f["_ict"], f["_non_ict"] = (ict if ict is not None else np.nan), (non_ict if non_ict is not None else np.nan)
    ok = f[core].notna().all(axis=1) & (f[core] > 0).all(axis=1)
    f = f[ok]
    if len(f) < MIN_YEARS:
        return None
    yrs = f["year"].to_numpy(float)
    g = {k: _trend(yrs, f[c].to_numpy(float)) for k, c in (("capital", "Kq_GFCF"), ("employment", "EMP"),
                                                           ("hours", "H_EMP"), ("value_added", "VA_Q"))}
    out: dict[str, Any] = {"n_years": int(len(f)), "first_year": int(f["year"].min()), "last_year": int(f["year"].max()),
                           "g": g, "synthetic_years": int(f["_synthetic"].sum()) if "_synthetic" in f.columns else 0}
    out["g"]["capital_per_worker"] = g["capital"] - g["employment"]
    out["g"]["capital_per_hour"] = g["capital"] - g["hours"]
    out["g"]["labour_productivity_per_hour"] = g["value_added"] - g["hours"]
    for name, col in (("ict_capital", "_ict"), ("non_ict_capital", "_non_ict")):
        sub = f[f[col].notna() & (f[col] > 0)]
        out["g"][name] = _trend(sub["year"].to_numpy(float), sub[col].to_numpy(float)) if len(sub) >= MIN_YEARS else None
    out["g"]["ict_capital_alt"] = _weighted_growth(f, ICT_ASSETS)
    out["g"]["non_ict_capital_alt"] = _weighted_growth(f, NON_ICT_ASSETS)
    # ICT share of the capital stock at current prices (additive at current prices): descriptive intensity level
    kc = [f"K_{a}" for a in ICT_ASSETS]
    if "K_GFCF" in f.columns and all(c in f.columns for c in kc):
        sub = f.dropna(subset=kc + ["K_GFCF"])
        sub = sub[sub["K_GFCF"] > 0]
        if len(sub) >= MIN_YEARS:
            share = sub[kc].sum(axis=1) / sub["K_GFCF"]
            out["ict_share_of_capital_stock"] = {"start": float(share.iloc[0]), "end": float(share.iloc[-1]),
                                                 "first_year": int(sub["year"].iloc[0]), "last_year": int(sub["year"].iloc[-1])}
    if {"COMP", "VA_CP"} <= set(f.columns):
        sub = f.dropna(subset=["COMP", "VA_CP"])
        sub = sub[sub["VA_CP"] > 0]
        if len(sub) >= MIN_YEARS:
            ls = sub["COMP"] / sub["VA_CP"]
            out["labour_share_trend_pp_per_year"] = float(100 * np.polyfit(sub["year"].to_numpy(float), ls.to_numpy(float), 1)[0])
    return out


def _median(xs: list[float]) -> float | None:
    return float(np.median(xs)) if xs else None


def _boot_ci(xs: list[float], seed: int = 20260101) -> list[float] | None:
    """Percentile bootstrap interval for the median across countries (countries are resampled)."""
    if len(xs) < MIN_COUNTRIES:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(xs, float)
    meds = np.median(arr[rng.integers(0, len(arr), (BOOTSTRAP_DRAWS, len(arr)))], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def _name(code: str) -> str:
    return RA.sector_name(code)


def country_rows(cells: dict[str, dict], countries: list[str]) -> dict[str, dict[str, Any] | None]:
    """The trend growth rates already computed for each requested country (ISO3), or None when it lacks the common years."""
    from ..data.loader import _geo_to_iso3
    by = {_geo_to_iso3(geo): c for geo, c in cells.items()}
    return {iso: {"capital": by[iso]["g"]["capital"], "employment": by[iso]["g"]["employment"], "hours": by[iso]["g"]["hours"],
                  "value_added": by[iso]["g"]["value_added"], "n_years": by[iso]["n_years"], "synthetic_years": by[iso]["synthetic_years"]}
            if iso in by else None for iso in countries}


def analyse_sector(df: pd.DataFrame, code: str, period: tuple[int, int] = DEFAULT_PERIOD,
                   asked: list[str] | None = None) -> dict[str, Any]:
    """The structured result for one sector code. ``asked``: also list these countries' own rates, which the
    median above is taken from; without it the result has no such field."""
    base = {"sector": code, "name": _name(code), "level": RA.level_of(code), "period": list(period)}
    sub = df[df["sector"] == code]
    cells = {}
    for ctry, fr in sub.groupby("country"):
        c = _cell(fr, period)
        if c:
            cells[ctry] = c
    countries = sorted(sub["country"].unique())
    if len(cells) < MIN_COUNTRIES:
        return {**base, "status": "insufficient_data", "evidence_class": None,
                "estimation_status": NOT_ESTIMABLE, "co_movement": None, "sample": {"n_countries": len(cells),
                "countries_in_workbook": len(countries), "min_countries": MIN_COUNTRIES, "min_years": MIN_YEARS},
                "warnings": [f"too few countries with {MIN_YEARS}+ common years of capital, employment, hours and value added "
                             f"in {period[0]}-{period[1]} ({len(cells)} of {len(countries)}); no descriptive result"],
                "unsupported_interpretations": _UNSUPPORTED}
    keys = ("capital", "employment", "hours", "value_added", "capital_per_worker", "capital_per_hour",
            "labour_productivity_per_hour", "ict_capital", "non_ict_capital", "ict_capital_alt", "non_ict_capital_alt")
    med = {k: _median([c["g"][k] for c in cells.values() if c["g"].get(k) is not None]) for k in keys}
    ci = {k: _boot_ci([c["g"][k] for c in cells.values() if c["g"].get(k) is not None]) for k in ("capital", "employment", "hours", "value_added")}
    cat = classify(med["capital"], med["employment"])
    cat_h = classify(med["capital"], med["hours"])
    per_country = {ctry: classify(c["g"]["capital"], c["g"]["employment"]) for ctry, c in cells.items()}
    dist = {k: sum(1 for v in per_country.values() if v == k) for k in CATEGORIES}
    n_real = sum(c["n_years"] - c["synthetic_years"] for c in cells.values())
    n_syn = sum(c["synthetic_years"] for c in cells.values())
    va_down = med["value_added"] is not None and med["value_added"] < -FLAT_TOLERANCE
    warnings: list[str] = []
    if cat.endswith("labour_down") and va_down:
        warnings.append("output decline: real value added also falls, so the employment decline is not attributed to "
                        "capital substitution")
    if cat != cat_h:
        warnings.append(f"employment and hours-worked classifications differ ({cat} versus {cat_h})")
    if len(cells) < len(countries):
        warnings.append(f"{len(countries) - len(cells)} of {len(countries)} countries in the workbook lack the "
                        f"required common years in {period[0]}-{period[1]} and are excluded")
    if med["ict_capital"] is None:
        warnings.append("ICT capital could not be separated for this sector (asset series incomplete)")
    if n_syn:
        warnings.append(f"{n_syn} synthetic-filled observations enter this result: exploratory, excluded from rankings")
    shares = [c["ict_share_of_capital_stock"] for c in cells.values() if "ict_share_of_capital_stock" in c]
    ls = [c["labour_share_trend_pp_per_year"] for c in cells.values() if "labour_share_trend_pp_per_year" in c]
    est = estimate_substitution(df, code) if "user_cost" in df.columns else None     # only ever with a user-cost series
    out = {
        **base, "status": "completed", "evidence_class": "observed" if n_syn == 0 else "exploratory",
        "variables": {"capital": "Kq_GFCF (real capital stock)", "employment": "EMP (persons employed)",
                      "hours": "H_EMP (hours worked)", "value_added": "VA_Q (real value added)",
                      "ict_capital": "Kq_IT + Kq_CT + Kq_Soft_DB (real, summed; approximate)",
                      "non_ict_capital": "Kq_OMach + Kq_TraEq + Kq_OCon + Kq_Rstruc + Kq_OIPP + Kq_RD (real, summed; approximate)"},
        "growth_measure": "log-linear OLS trend growth, per year, over the years where all four core series are observed; "
                          "the sector value is the median across countries",
        "sample": {"n_countries": len(cells), "countries": sorted(cells), "countries_in_workbook": len(countries),
                   "n_years_min": min(c["n_years"] for c in cells.values()), "n_years_max": max(c["n_years"] for c in cells.values()),
                   "n_observations_real": int(n_real), "n_observations_synthetic": int(n_syn)},
        "growth_per_year": med,
        "uncertainty": {"measure": "95% percentile bootstrap interval of the cross-country median (countries resampled)",
                        "median_intervals": ci, "iqr_capital": _iqr([c["g"]["capital"] for c in cells.values()]),
                        "iqr_employment": _iqr([c["g"]["employment"] for c in cells.values()]),
                        "note": "descriptive dispersion across countries, not a sampling distribution of a structural parameter"},
        "co_movement": {"category": cat, "label": CATEGORIES[cat], "basis": "median trend growth of capital and of employment",
                        "category_hours": cat_h, "label_hours": CATEGORIES[cat_h],
                        "countries_by_category": dist,
                        "share_of_countries_in_category": dist[cat] / len(cells),
                        "value_added_context": ("real value added falling" if va_down else
                                                "real value added rising" if (med["value_added"] or 0) > FLAT_TOLERANCE else
                                                "real value added flat"),
                        "output_decline": bool(cat.endswith("labour_down") and va_down),
                        "kind": "descriptive co-movement; not an estimated substitution elasticity and not evidence of automation"},
        "ict_capital_intensity": {"growth_per_year": med["ict_capital"], "non_ict_growth_per_year": med["non_ict_capital"],
                                  "approximate": True,
                                  "approximation_note": "APPROXIMATE: sums of chain-linked asset volumes, which are not exactly additive",
                                  "growth_per_year_alt": med["ict_capital_alt"], "non_ict_growth_per_year_alt": med["non_ict_capital_alt"],
                                  "aggregation_sensitivity": _sensitivity(med),
                                  "ict_share_of_capital_stock_median": {"start": _median([s["start"] for s in shares]),
                                                                        "end": _median([s["end"] for s in shares])} if shares else None,
                                  "label": "ICT-capital intensity and ICT-related co-movement; not automation potential"},
        "labour_share_trend_pp_per_year_median": _median(ls),
        "estimation_status": est["status"] if est else NOT_ESTIMABLE,
        "substitution_estimate": est,
        "automation_susceptibility": {"status": "not_assessed",
                                      "reason": "no robot, software-adoption, task-content or AI-exposure proxy is available; ICT capital "
                                                "stock alone does not measure automation susceptibility"},
        "warnings": warnings, "unsupported_interpretations": _UNSUPPORTED,
    }
    if asked:
        out["requested_countries"] = country_rows(cells, asked)
    return out


def _ict_top_three_robust(ok: list[dict]) -> bool:
    """The top three by summed volumes must be the top three by the share-weighted aggregate (ties within the
    tolerance count as the same), and place three must be separated from place four by more than the tolerance."""
    if len(ok) < 4:
        return False
    tol = AGGREGATION_TOLERANCE
    for key in ("growth_per_year", "growth_per_year_alt"):
        v = sorted((r["ict_capital_intensity"][key] for r in ok), reverse=True)
        if v[2] - v[3] <= tol:
            return False
    a = sorted(ok, key=lambda r: -r["ict_capital_intensity"]["growth_per_year"])[:3]
    b = sorted(ok, key=lambda r: -r["ict_capital_intensity"]["growth_per_year_alt"])[:3]
    return {r["sector"] for r in a} == {r["sector"] for r in b}


def _sensitivity(med: dict) -> dict[str, Any]:
    a, b = med.get("ict_capital"), med.get("ict_capital_alt")
    if a is None or b is None:
        return {"checked": False, "agrees": False, "max_abs_difference": None}
    d = abs(a - b)
    return {"checked": True, "agrees": d <= AGGREGATION_TOLERANCE, "max_abs_difference": d,
            "tolerance": AGGREGATION_TOLERANCE,
            "alternative": "asset growth weighted by mean current-price asset shares"}


def _iqr(xs: list[float]) -> float | None:
    return float(np.percentile(xs, 75) - np.percentile(xs, 25)) if len(xs) >= 2 else None


_UNSUPPORTED = ["causal effect of capital on employment", "an elasticity of substitution between capital and labour",
                "automation or technological displacement", "automation potential or susceptibility of the sector"]


# ------------------------------------------------------------ orchestration
def run_capital_labour(sectors: list[str] | None = None, *, scope: str = "sections",
                       period: tuple[int, int] = DEFAULT_PERIOD, df: pd.DataFrame | None | bool = True,
                       on_progress: Callable[[int, int, str], None] | None = None,
                       countries: list[str] | None = None) -> dict[str, Any]:
    """Single-, multi- or all-sector run (the same registry and scope semantics as the resilience workflow).
    ``df=True`` reads the configured workbooks; pass a frame (tests) or None for 'no data'."""
    requested, unsupported = RA.resolve_requested(sectors, scope)
    frame = load_long() if df is True else df
    aud = audit(frame)
    subst = substitution_status(aud, frame)
    results: list[dict[str, Any]] = []
    total = len(requested)
    for i, code in enumerate(requested):
        if on_progress:
            on_progress(i, total, f"sector {code}")
        if code in unsupported:
            results.append({"sector": code, "name": _name(code), "level": "unsupported", "status": "failed",
                            "evidence_class": None, "estimation_status": NOT_ESTIMABLE, "co_movement": None,
                            "warnings": ["unsupported sector code: not a supported NACE section or sub-sector band"],
                            "unsupported_interpretations": _UNSUPPORTED})
        elif frame is None:
            results.append({"sector": code, "name": _name(code), "level": RA.level_of(code), "status": "data_unavailable",
                            "evidence_class": None, "estimation_status": NOT_ESTIMABLE, "co_movement": None,
                            "warnings": ["the EU KLEMS workbooks are not available to this service; no synthetic values are substituted"],
                            "unsupported_interpretations": _UNSUPPORTED})
        else:
            results.append(analyse_sector(frame, code, period, countries))
    return assemble(requested, results, aud, subst, period, scope if sectors is None else "explicit")


def assemble(requested: list[str], results: list[dict], aud: dict, subst: dict, period: tuple[int, int], scope: str) -> dict[str, Any]:
    done = [r for r in results if r["status"] == "completed"]
    observed = [r for r in done if r["evidence_class"] == "observed"]
    exploratory = [r for r in done if r["evidence_class"] != "observed"]
    status = "complete" if len(done) == len(requested) else ("partial" if done else "failed")
    by_cat = {k: [r["sector"] for r in observed if r["co_movement"]["category"] == k] for k in CATEGORIES}
    out = {
        "mode": "capital_labour", "status": status, "complete": status == "complete", "scope": scope,
        "period": list(period), "requested_sectors": list(requested),
        "completed_sectors": [r["sector"] for r in done],
        "failed_sectors": [{"sector": r["sector"], "name": r["name"], "kind": r["status"], "reason": r["warnings"][0] if r["warnings"] else None}
                           for r in results if r["status"] != "completed"],
        "evidence": {"observed": [r["sector"] for r in observed],
                     "exploratory": [{"sector": r["sector"], "reasons": r["warnings"]} for r in exploratory],
                     "rule": "only sectors resting entirely on real workbook observations enter a classification list, ranking "
                             "or cross-sector statistic; sectors with synthetic-filled observations are exploratory and listed separately"},
        "data_audit": aud,
        "substitution": subst,
        "automation": {"status": "not_assessed",
                       "reason": "technological automation susceptibility needs genuine automation proxies (robots, software adoption, "
                                 "task content); none is in the data. ICT capital is reported as ICT-capital intensity only.",
                       "concepts": {"descriptive_co_movement": "reported", "estimated_substitutability": NOT_ESTIMABLE,
                                    "technological_automation_susceptibility": "not assessed"}},
        "sectors": results,
        "classification": by_cat,
        "comparison": compare(observed),
    }
    return out


MIN_SECTORS_FOR_RHO = 8       # below this a rank correlation is computed but not stated: with four sectors it takes few values and 1.00 is common


def compare(observed: list[dict]) -> dict[str, Any]:
    """Cross-sector descriptive statistics over fully observed sectors only."""
    if len(observed) < 3:
        return {"n_sectors": len(observed), "ranked_by_capital_per_hour_growth": [], "correlation": None,
                "note": "fewer than three observed sectors: no cross-sector statistic"}
    rank = sorted(({"sector": r["sector"], "capital_per_hour_growth": r["growth_per_year"]["capital_per_hour"],
                    "category": r["co_movement"]["category"]} for r in observed if r["growth_per_year"]["capital_per_hour"] is not None),
                  key=lambda x: -x["capital_per_hour_growth"])
    xs = [r["growth_per_year"]["capital"] for r in observed]
    ys = [r["growth_per_year"]["employment"] for r in observed]
    rho = _spearman(xs, ys)
    overlap = RA._overlaps([r["sector"] for r in observed])
    return {"n_sectors": len(observed), "ranked_by_capital_per_hour_growth": rank,
            "correlation": {"statistic": "Spearman rank correlation of sector median capital growth and employment growth",
                            "value": rho, "n": len(observed), "min_n_to_report": MIN_SECTORS_FOR_RHO,
                            "reported_in_text": rho is not None and len(observed) >= MIN_SECTORS_FOR_RHO,
                            "interpretation": "a descriptive cross-sector association; it is not a substitution elasticity and says "
                                              "nothing about causation or automation"},
            "overlapping_sectors": overlap}


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------- substitution estimator
def estimate_substitution(df: pd.DataFrame, sector: str, min_countries: int = 10, min_years: int = 10) -> dict[str, Any]:
    """CES factor-demand estimate of the elasticity of substitution — ONLY when a capital user-cost series exists.

    Specification (cost minimisation under CES): ln(K/L)[c,t] = a[c] + sigma * ln(w/r)[c,t] + e, where w is the wage
    (labour compensation per hour), r the capital user cost and a[c] a country fixed effect (within estimator).
    Identification: within-country time variation in relative factor prices, assumed exogenous to the ratio — a strong
    assumption (factor prices respond to factor supplies and technology), so the estimate is an association with
    cluster-robust (by country) standard errors, not a causal elasticity. Returns NOT_ESTIMABLE whenever the series,
    the country count or the years are insufficient."""
    need = ["Kq_GFCF", "H_EMP", "COMP", "user_cost"]
    gate = substitution_status(audit(df), df)
    if any(c not in df.columns for c in need) or gate["status"] == NOT_ESTIMABLE:
        return {"sector": sector, "status": NOT_ESTIMABLE, "estimated": False, "missing": gate.get("missing") or ["user_cost"],
                "explanation": gate.get("explanation")}
    s = df[df["sector"] == sector].dropna(subset=need)
    s = s[(s[need] > 0).all(axis=1)]
    counts = s.groupby("country")["year"].nunique()
    s = s[s["country"].isin(counts[counts >= min_years].index)]
    n_c = s["country"].nunique()
    if n_c < min_countries:
        return {"sector": sector, "status": NOT_ESTIMABLE, "estimated": False, "missing": [],
                "explanation": f"only {n_c} countries have {min_years}+ years of all required series; {min_countries} are required"}
    y = np.log(s["Kq_GFCF"] / s["H_EMP"])
    x = np.log((s["COMP"] / s["H_EMP"]) / s["user_cost"])
    yd, xd = y - y.groupby(s["country"]).transform("mean"), x - x.groupby(s["country"]).transform("mean")
    sxx = float((xd ** 2).sum())
    if sxx <= 1e-12:
        return {"sector": sector, "status": NOT_ESTIMABLE, "estimated": False, "missing": [],
                "explanation": "no within-country variation in the relative factor price"}
    beta = float((xd * yd).sum() / sxx)
    resid = yd - beta * xd
    score = (xd * resid).groupby(s["country"]).sum()
    g = len(score)
    var = float((score ** 2).sum()) / sxx ** 2 * (g / (g - 1))
    se = math.sqrt(var)
    return {"sector": sector, "status": "estimated", "estimated": True, "sigma": beta, "std_error": se,
            "ci95": [beta - 1.96 * se, beta + 1.96 * se], "n_observations": int(len(s)), "n_countries": int(n_c),
            "specification": "within (country fixed effects) regression of ln(K/L) on ln(w/r), cluster-robust by country",
            "identifying_assumption": "relative factor prices are exogenous to the capital-labour ratio within a country",
            "limitations": ["factor prices are endogenous: an association, not a causal elasticity", "no instruments used",
                            "small number of clusters (countries) makes the standard errors approximate",
                            "a stock, not a capital-services flow, measures capital"]}


# ---------------------------------------------------------- request reading
_PATTERNS = {
    "down": re.compile(r"(?:capital|invest\w*)[^.?!]{0,60}\b(?:declin\w*|fall\w*|falling|shrink\w*|decreas\w*|dropp\w*|lower\w*|reduc\w*|"
                       r"loss|lost)\b[^.?!]{0,30}\b(?:work\s*force|employment|labou?r|jobs|workers|hours)\b"
                       r"|(?:declin\w*|fall\w*|falling|shrink\w*|decreas\w*)\s+(?:work\s*force|employment|labou?r|jobs)", re.I),
    "up": re.compile(r"(?:capital|invest\w*)[^.?!]{0,60}\b(?:ris\w*|grow\w*|increas\w*|expand\w*|higher|gain\w*)\b[^.?!]{0,30}"
                     r"\b(?:work\s*force|employment|labou?r|jobs|workers|hours)\b", re.I),
    "substitution": re.compile(r"\bsubstitut\w+|\bcomplement\w*\b|capital[\s-]+(?:and\s+)?labou?r|labou?r[\s-]+(?:and\s+)?capital", re.I),
    "automation": re.compile(r"\bautomat\w+|\brobot\w*|new technolog\w+|\bdigiti[sz]\w+|labou?r[- ]saving|\bAI\b", re.I),
}
_CAPITAL_LABOUR = re.compile(
    r"capital[\s-]+(?:and\s+)?labou?r|labou?r[\s-]+(?:and\s+)?capital|capital\s+(?:deepening|intensity|per\s+(?:worker|hour))"
    r"|(?:capital|invest\w*)\b[^.?!]{0,70}\b(?:work\s*force|employment|labou?r|jobs|workers|hours)\b"
    r"|\b(?:work\s*force|employment|labou?r|jobs)\b[^.?!]{0,70}\b(?:capital|investment)\b"
    r"|\bamenable to automation\b|\bautomat\w+\b[^.?!]{0,50}\bsectors?\b|\bsectors?\b[^.?!]{0,60}\bautomat\w+\b"
    r"|\bsubstitut\w+\b[^.?!]{0,40}\b(?:capital|labou?r)\b|\b(?:capital|labou?r)\b[^.?!]{0,40}\bsubstitut\w+"
    # Greek: "κοινές κινήσεις επενδύσεων, απασχόλησης και ωρών εργασίας", "ανάλυση κεφαλαίου και εργασίας"
    r"|κεφαλαί\w*\s*(?:-|–|και)\s*(?:της\s+)?εργασί\w+|εργασί\w+\s*(?:-|–|και)\s*(?:του\s+)?κεφαλαί\w*"
    r"|(?:κεφάλαι\w*|κεφαλαί\w*|επενδύσ\w*|επένδυσ\w*)[^.;?!\n]{0,70}(?:απασχόλησ\w*|εργατικ\w+\s+δυναμικ\w+|ωρών\s+εργασίας|ώρες\s+εργασίας)"
    r"|(?:απασχόλησ\w*|ωρών\s+εργασίας|ώρες\s+εργασίας)[^.;?!\n]{0,70}(?:κεφάλαι\w*|κεφαλαί\w*|επενδύσ\w*|επένδυσ\w*)"
    r"|υποκατάστασ\w*[^.;?!\n]{0,40}(?:εργασί\w+|κεφαλαί\w+)|αυτοματοποίησ\w*[^.;?!\n]{0,60}(?:κλάδ\w+|τομ[έε]\w+)", re.I)
_UNSUPPORTED_ASK = re.compile(r"\brobot\w*|\btask[- ](?:content|based)|\bAI exposure|\bmachine learning|\bgenerative", re.I)


def is_capital_labour_request(question: str) -> bool:
    """A capital–labour / automation question about sectors. Resilience questions are excluded here (they
    keep their own route), and discussion-only requests are decided before this is asked."""
    q = question or ""
    if any(kw in q.lower() for kw in ("resilien", "ανθεκτικ", "withstand", "varieties of capitalism")):
        return False
    return bool(_CAPITAL_LABOUR.search(q))


def parse_request(question: str) -> dict[str, Any]:
    """-> {"intents", "sectors", "unsupported", "scope", "asks_unsupported_proxy"}.
    No sector named means all top-level sections (the questions ask 'in which sectors ...')."""
    q = question or ""
    named = SR.parse_sector_mentions(q)
    intents = [k for k, rx in (("capital_up_labour_down", _PATTERNS["down"]), ("capital_up_labour_up", _PATTERNS["up"]),
                               ("substitution", _PATTERNS["substitution"]), ("automation", _PATTERNS["automation"])) if rx.search(q)]
    sectors = list(named["sectors"])
    if not sectors and not named["unsupported"]:
        from .router import extract_sectors
        # sector WORDS ("in manufacturing") count, but the topic's own vocabulary ("new technologies", "digital",
        # "capital", "labour") must not be read as the ICT or any other sector
        topic = re.compile(r"\b(?:new\s+)?technolog\w*|\bautomat\w*|\bdigit\w*|\bcapital\w*|\blabou?r\w*|\binvest\w*|"
                           r"\bemploy\w*|\bwork\s*force|\bworkers?|\bjobs?|\bsubstitut\w*|\brobot\w*|\bmachin\w*|\bsoftware", re.I)
        sectors = [c for c in extract_sectors(topic.sub(" ", q)) if c in nace.SECTIONS or c in RA.supported_bands()]
    return {"intents": intents or ["co_movement"], "sectors": sectors, "unsupported": named["unsupported"],
            "scope": "explicit" if sectors else "sections", "asks_unsupported_proxy": bool(_UNSUPPORTED_ASK.search(q))}


def clarification_text(p: dict[str, Any]) -> str:
    bad = ", ".join(p["unsupported"])
    known = ", ".join(p["sectors"])
    return (f"I could not match {bad} to a supported sector code" + (f" (I did recognise: {known})" if known else "")
            + ". I will not substitute a different sector or run an unrelated analysis. Please send the capital–labour "
              "question again using supported codes — sections " + ", ".join(nace.SECTIONS) + " or sub-sector bands: "
            + ", ".join(RA.supported_bands()) + ", or ask about all sectors.")


# --------------------------------------------------------------- narrative
def _g(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.2f}%"


def synthesize(res: dict[str, Any], intents: list[str] | None = None, asks_proxy: bool = False) -> str:
    """Deterministic narrative generated only from the structured result."""
    L: list[str] = []
    done = [r for r in res["sectors"] if r["status"] == "completed"]
    obs = [r for r in done if r["evidence_class"] == "observed"]
    exp = [r for r in done if r["evidence_class"] != "observed"]
    p0, p1 = res["period"]
    if not done:
        reasons = "; ".join(f"sector {f['sector']} ({f['reason']})" for f in res["failed_sectors"][:6])
        return ("No capital–labour result is available: " + (reasons or "no sector could be analysed") + ". "
                "No synthetic values were substituted. Substitution: " + NOT_ESTIMABLE + ". Automation susceptibility: not assessed.")
    if res["status"] == "partial":
        bad = ", ".join(f"sector {f['sector']}" for f in res["failed_sectors"])
        L.append(f"PARTIAL result: {len(done)} of {len(res['requested_sectors'])} requested sectors analysed. Not analysed: {bad}.")
    L.append(f"Capital–labour co-movement, {p0}-{p1} (EU KLEMS; trend growth per year, median across countries). These are "
             "descriptive co-movements. They are not estimated substitution elasticities and they are not evidence of automation "
             "or of a causal effect of capital on employment.")
    L.append(f"{len(obs)} sectors rest entirely on real workbook observations" + (f" and {len(exp)} on partly synthetic-filled values "
             "(exploratory; excluded from every classification and ranking)." if exp else "."))
    cls = res["classification"]

    def listing(key: str) -> str:
        secs = cls.get(key) or []
        by = {r["sector"]: r for r in obs}
        return "; ".join(f"sector {c} ({by[c]['name']}): capital {_g(by[c]['growth_per_year']['capital'])}, employment "
                         f"{_g(by[c]['growth_per_year']['employment'])}, hours {_g(by[c]['growth_per_year']['hours'])}, real value added "
                         f"{_g(by[c]['growth_per_year']['value_added'])}" for c in secs)

    for key in ("capital_up_labour_down", "capital_up_labour_up", "capital_down_labour_down", "capital_down_labour_up", "indeterminate"):
        secs = cls.get(key) or []
        L += ["", f"Capital and labour — {CATEGORIES[key]}: " + (f"{len(secs)} sector(s)." if secs else "no sector.")]
        if secs:
            L.append(listing(key) + ".")
    flagged = [r for r in obs if r["co_movement"]["output_decline"]]
    if flagged:
        L += ["", "Output declines. In " + ", ".join(f"sector {r['sector']}" for r in flagged) + " real value added falls alongside "
              "employment, so the employment decline is not attributed to capital substitution."]
    L += ["", "Three concepts are kept apart.",
          "1. Descriptive co-movement: reported above, per sector, with sample sizes and country dispersion in the structured result.",
          f"2. Estimated substitutability: {res['substitution']['status']}. " + (res["substitution"].get("explanation") or "")
          + " No substitution elasticity was estimated.",
          "3. Technological automation susceptibility: not assessed. " + res["automation"]["reason"]]
    ict = [r for r in obs if r["ict_capital_intensity"]["growth_per_year"] is not None]
    if ict:
        ok = [r for r in ict if r["ict_capital_intensity"]["aggregation_sensitivity"]["agrees"]]
        head = ("ICT-capital intensity (not automation potential). ICT capital (IT equipment, communication technology, software and "
                "databases) is an APPROXIMATE aggregate: it sums chain-linked asset volumes, which are not exactly additive. ")
        if _ict_top_three_robust(ok):
            top = sorted(ok, key=lambda r: -r["ict_capital_intensity"]["growth_per_year"])[:3]
            L += ["", head + "Under both the summed and a share-weighted aggregation, the same three sectors have the fastest approximate "
                  "ICT-capital growth: " + ", ".join(f"sector {r['sector']} (about {_g(r['ict_capital_intensity']['growth_per_year'])} a year, approximate)" for r in top)
                  + ". These are approximate magnitudes; this does not identify which sectors are amenable to automation."]
        else:
            L += ["", head + "The ordering of sectors by ICT-capital growth is not robust to how asset volumes are aggregated (or the "
                  "third and fourth places cannot be told apart, or too few sectors have both aggregations), so no ICT ranking or precise ICT "
                  "growth figure is reported. This is ICT-related co-movement only; it does not identify which sectors are amenable to automation."]
    if asks_proxy:
        L += ["", "You asked about robots, tasks or AI exposure. The data contain no such measure, so no statement about it is made."]
    cmp_ = res["comparison"]
    if cmp_.get("correlation") and cmp_["correlation"]["value"] is not None:
        c = cmp_["correlation"]
        L += ["", f"Across the {c['n']} observed sectors, the rank correlation between median capital growth and median employment growth "
                  f"is {c['value']:.2f}. This is a descriptive cross-sector association, not a substitution elasticity."
              if c["n"] >= MIN_SECTORS_FOR_RHO else
              f"No cross-sector rank correlation is stated: {c['n']} sectors are too few for one (at least {MIN_SECTORS_FOR_RHO} are needed)."]
    if exp:
        L += ["", "Exploratory sectors (synthetic-filled values enter the result; excluded from the above): "
              + ", ".join(f"sector {r['sector']}" for r in exp) + "."]
    skipped = [f for f in res["failed_sectors"] if f["kind"] != "completed"]
    if skipped and res["status"] != "partial":
        pass
    L += ["", "Data coverage. Real capital stock, employment, hours, real value added, labour compensation and investment by asset are "
              "available; capital user cost, capital services, capital compensation, labour composition and automation proxies are not "
              "(see the data audit)."]
    return "\n".join(L)


# ------------------------------------------------------------- consistency
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_CLAIMS = re.compile(
    r"\b(?:capital\s+(?:investment\s+)?(?:causes?|caused|replaces?|replaced|displaces?|displaced|destroys?|destroyed)\b|"
    r"(?:caused|driven|explained)\s+by\s+(?:capital|automation|investment)|"
    r"automation\s+(?:causes?|caused|explains?|explained|replaced|displaced)|"
    r"(?:proves?|proved|demonstrates?|demonstrated|confirms?|confirmed)\s+(?:that\s+)?(?:automation|substitution|capital)|"
    r"(?:highly|most|more)\s+(?:amenable|susceptible|exposed|prone)\s+to\s+automation|"
    r"substitution\s+elasticity\s+(?:of|is|was|equals)\s+-?\d)", re.I)
_NEG = re.compile(r"\b(?:not|never|no|cannot|isn't|doesn't|does not|do not|neither|nor|without)\b", re.I)
_SEC = re.compile(r"\b(?:[Ss]ector|[Κκ]λάδο(?:ς|υ|ι|υς)?)\s+([A-Z][0-9A-Z]*(?:-[0-9A-Z]+)?)\b")
_GVAL = re.compile(r"(capital|employment|hours|real value added|κεφάλαιο|απασχόληση|ώρες|πραγματική προστιθέμενη αξία)\s+([+-]\d+[.,]\d\d)%")


def check_consistency(text: str, res: dict[str, Any]) -> list[str]:
    out: list[str] = []
    by = {s["sector"]: s for s in res.get("sectors", [])}
    keymap = {"capital": "capital", "employment": "employment", "hours": "hours", "real value added": "value_added",
              "κεφάλαιο": "capital", "απασχόληση": "employment", "ώρες": "hours", "πραγματική προστιθέμενη αξία": "value_added"}
    exp = {c for c, s in by.items() if s["status"] == "completed" and s["evidence_class"] != "observed"}
    for sent in _SENT.split(text or ""):
        s = sent.strip()
        if not s:
            continue
        refs = [(m.start(), m.group(1)) for m in _SEC.finditer(s)]
        for _, c in refs:
            if c not in by:
                out.append(f"references sector {c}, which is not in the structured results: “{s[:100]}”")
        for m in _GVAL.finditer(s):
            before = [c for p, c in refs if p <= m.start() and c in by]
            if not before:
                continue
            r = by[before[-1]]
            exp_v = (r.get("growth_per_year") or {}).get(keymap[m.group(1)]) if r["status"] == "completed" else None
            if exp_v is None or abs(float(m.group(2).replace(",", ".")) - exp_v * 100) > 0.0051:
                out.append(f"wrong {m.group(1)} growth for sector {before[-1]}: text says {m.group(2)}%, structured result is "
                           f"{None if exp_v is None else round(exp_v * 100, 2)}%")
        mm = _CLAIMS.search(s)
        if mm and not _NEG.search(s):
            out.append(f"makes an unsupported causal, substitution or automation claim: “{s[:100]}”")
        if re.search(r"\bautomation\b", s, re.I) and re.search(r"\b(?:ict|software)\b[^.\n]{0,40}\bautomation\s+potential\b", s, re.I) and not _NEG.search(s):
            out.append(f"labels ICT capital as automation potential: “{s[:100]}”")
        named_exp = [c for _, c in refs if c in exp]
        if named_exp and re.search(r"\b(?:rank\w*|highest|lowest|fastest|slowest)\b", s, re.I) and not re.search(r"exploratory|excluded|synthetic", s, re.I):
            out.append(f"uses exploratory sector {named_exp[0]} in a ranking: “{s[:100]}”")
    for sent in _SENT.split(text or ""):
        if re.search(r"\bICT\b", sent) and re.search(r"[+-]?\d+[.,]\d+%", sent) and not re.search(r"approximate|approximately|about|προσεγγιστικ|κατά προσέγγιση|περίπου", sent, re.I):
            out.append(f"gives an ICT-capital figure without labelling it approximate: “{sent.strip()[:100]}”")
    from .greek_text import NOT_ESTIMABLE_EL
    if res.get("substitution", {}).get("status") == NOT_ESTIMABLE and text and NOT_ESTIMABLE not in text and NOT_ESTIMABLE_EL not in text:
        out.append("does not state that substitution is not estimable")
    if exp and text and not re.search(r"exploratory|διερευνητικ", text, re.I):
        out.append("does not disclose exploratory (synthetic-filled) sectors")
    return out[:12]
