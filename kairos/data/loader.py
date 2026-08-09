"""Data loader — reads the real EU KLEMS / CPI / ECI project files.

Builds a per sector-country cell table for a given sector and reference year.
Handles the real file layouts:
  - growth_proj_eci_rankings.csv : long format, one row per (country, year)
  - CPI2025_Results.xlsx         : multi-sheet; CPI scores in 'Sheet 6'
  - national_accounts_by_sector.xlsx : long format EU KLEMS (VA_Q, EMP)
  - capital_accounts_by_sector.xlsx  : long format EU KLEMS (I_GFCF)

Column detection is fuzzy (headers vary), and a synthetic fallback fills any
feature whose file is missing so the pipeline always runs.
"""
from __future__ import annotations
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from rich.console import Console

from ..core.config import CFG

# Namespace prefixes used by ISO/IEC 29500 "Strict" OOXML (conformance="strict"
# in workbook.xml) -> the "Transitional" equivalents every common Python xlsx
# reader (openpyxl, calamine) actually understands. Excel can save either
# flavour; a Strict export makes openpyxl report ZERO sheets (silently, no
# error) because it can't resolve <sheet> entries under a namespace it
# doesn't recognize — this bit CPI2025_Results.xlsx, which loader.py's own
# fallback logic then silently papered over with synthetic CPI data on every
# load. See _read_possibly_strict_ooxml below.
_STRICT_OOXML_NS = {
    b"http://purl.oclc.org/ooxml/spreadsheetml/main":
        b"http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    b"http://purl.oclc.org/ooxml/officeDocument/relationships":
        b"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    b"http://purl.oclc.org/ooxml/officeDocument/customProperties":
        b"http://schemas.openxmlformats.org/officeDocument/2006/custom-properties",
    b"http://purl.oclc.org/ooxml/officeDocument/docPropsVTypes":
        b"http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes",
    b"http://purl.oclc.org/ooxml/officeDocument/extendedProperties":
        b"http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
    b"http://purl.oclc.org/ooxml/drawingml/main":
        b"http://schemas.openxmlformats.org/drawingml/2006/main",
    b"http://purl.oclc.org/ooxml/drawingml/chart":
        b"http://schemas.openxmlformats.org/drawingml/2006/chart",
    b"http://purl.oclc.org/ooxml/drawingml/spreadsheetDrawing":
        b"http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
}


def _read_possibly_strict_ooxml(path: Path):
    """Return something pandas can read (the path itself, or an in-memory
    rewritten copy) — transparently converts a Strict-OOXML .xlsx to
    Transitional so openpyxl can actually see its sheets."""
    try:
        with zipfile.ZipFile(path) as zf:
            wb_xml = zf.read("xl/workbook.xml")
            if b"purl.oclc.org/ooxml" not in wb_xml:
                return path  # normal Transitional file — no conversion needed
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zf.infolist():
                    data = zf.read(item.filename)
                    if item.filename.endswith((".xml", ".rels")):
                        for old, new in _STRICT_OOXML_NS.items():
                            data = data.replace(old, new)
                    zout.writestr(item, data)
            buf.seek(0)
            return buf
    except Exception:  # noqa: BLE001
        return path  # any issue inspecting/rewriting -> let the normal path try and fail

console = Console()

VOC = {
    "AUT": "CME", "BEL": "CME", "DNK": "CME", "FIN": "CME", "DEU": "CME",
    "NLD": "CME", "SWE": "CME",
    "FRA": "MME", "ITA": "MME", "ESP": "MME", "PRT": "MME", "GRC": "MME",
    "BGR": "DME", "HRV": "DME", "CZE": "DME", "EST": "DME", "HUN": "DME",
    "LVA": "DME", "LTU": "DME", "POL": "DME", "ROU": "DME", "SVK": "DME",
    "SVN": "DME",
}
DEFAULT_COUNTRIES = list(VOC.keys())

# ---- EU KLEMS sheet-per-sector reader (matches the real file layout) ----
# Each NACE sector is its own sheet; row 1 is a title, real headers are on row 2.
# Geo codes are Eurostat 2-letter (DE, EL...) -> map to ISO3 used by VOC/CPI/ECI.
_EUROSTAT2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "GR": "GRC",
    "ES": "ESP", "FI": "FIN", "FR": "FRA", "HR": "HRV", "HU": "HUN",
    "IE": "IRL", "IT": "ITA", "LT": "LTU", "LU": "LUX", "LV": "LVA",
    "MT": "MLT", "NL": "NLD", "PL": "POL", "PT": "PRT", "RO": "ROU",
    "SE": "SWE", "SI": "SVN", "SK": "SVK", "UK": "GBR", "GB": "GBR",
}


def _geo_to_iso3(x) -> str:
    s = str(x).strip().upper()
    return _EUROSTAT2_TO_ISO3.get(s, s[:3])


_KLEMS_CACHE: dict[str, dict] = {}


def _klems_sheets(path: Path) -> dict | None:
    key = str(path)
    if key in _KLEMS_CACHE:
        return _KLEMS_CACHE[key]
    if not path.exists():
        return None
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=1)
    except Exception:  # noqa: BLE001
        return None
    _KLEMS_CACHE[key] = sheets
    return sheets


def _klems_sector_frame(path: Path, sector: str) -> pd.DataFrame | None:
    """Return the long frame (country, year, all value cols) for one NACE sector."""
    sheets = _klems_sheets(path)
    if not sheets:
        return None
    sec = sector.upper()
    for _name, df in sheets.items():
        if "NACE Code" not in df.columns:
            continue
        codes = df["NACE Code"].dropna().astype(str).str.upper().unique()
        if sec in codes:
            sub = df[df["NACE Code"].astype(str).str.upper() == sec].copy()
            ccol = "Geo Code" if "Geo Code" in sub.columns else None
            ycol = "Year" if "Year" in sub.columns else None
            if not (ccol and ycol):
                return None
            sub = sub.rename(columns={ccol: "country", ycol: "year"})
            sub["country"] = sub["country"].map(_geo_to_iso3)
            sub["year"] = pd.to_numeric(sub["year"], errors="coerce")
            return sub.dropna(subset=["year"])
    return None




def _find_col(df: pd.DataFrame, *patterns: str) -> str | None:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in df.columns:
            if rx.search(str(c)):
                return c
    return None


def _iso3(x) -> str:
    return str(x).strip().upper()[:3]


def _read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


# ---------- individual feature loaders ----------
def _load_eci(d: Path, year: int) -> dict[str, float] | None:
    df = _read_csv(d / "growth_proj_eci_rankings.csv")
    if df is None:
        return None
    ccol = _find_col(df, r"iso3", r"country.*code", r"^country")
    ycol = _find_col(df, r"^year$", r"year")
    ecol = _find_col(df, r"eci_hs12", r"eci_hs92", r"eci_sitc", r"\beci\b")
    if not (ccol and ecol):
        return None
    df = df.dropna(subset=[ecol])
    if ycol:
        yrs = pd.to_numeric(df[ycol], errors="coerce")
        df = df[yrs.notna()].assign(_year=yrs[yrs.notna()])
        # nearest available year per country (mirrors _load_cpi's fallback)
        # instead of relying on row order when the exact year is missing —
        # picking "whichever row happens to be last in the file" for that
        # country only worked because this CSV happens to be sorted
        # ascending by year within each country block; a re-sorted or
        # re-exported file would silently pick an arbitrary year.
        df["_dist"] = (df["_year"] - year).abs()
        df = df.sort_values("_dist").drop_duplicates(subset=[ccol], keep="first")
    return {_iso3(r[ccol]): float(r[ecol]) for _, r in df.iterrows()}


def _load_cpi(d: Path, year: int) -> dict[str, float] | None:
    path = d / "CPI2025_Results.xlsx"
    if not path.exists():
        return None
    # The real file has a title banner; the timeseries sheet has headers on row 4
    # (header=3) with columns 'ISO3' and 'CPI score YYYY'. Some builds of this file
    # trip openpyxl, so fall back to the calamine engine. Also transparently
    # handles a Strict-OOXML export (see _read_possibly_strict_ooxml).
    src = _read_possibly_strict_ooxml(path)

    def _read(sheet, header, engine):
        try:
            if isinstance(src, io.BytesIO):
                src.seek(0)
            return pd.read_excel(src, sheet_name=sheet, header=header, engine=engine)
        except Exception:  # noqa: BLE001
            return None

    candidates = ["CPI Timeseries 2012 - 2025", "CPI Timeseries 2012 - 2024",
                  "CPI2025", 0]
    for engine in ("calamine", "openpyxl"):
        for sheet in candidates:
            for header in (3, 2, 0):
                df = _read(sheet, header, engine)
                if df is None or df.empty:
                    continue
                ccol = _find_col(df, r"^iso3$", r"iso3", r"iso", r"country")
                # exact-year CPI score column, else nearest available CPI year
                ycol = _find_col(df, rf"cpi\s*score\s*{year}")
                if not ycol:
                    # find all 'CPI score YYYY' columns and pick the nearest year
                    score_cols = [(int(m.group(1)), c) for c in df.columns
                                  if (m := re.search(r"cpi\s*score\s*(\d{4})",
                                                     str(c), re.IGNORECASE))]
                    if score_cols:
                        ycol = min(score_cols, key=lambda t: abs(t[0] - year))[1]
                scol = ycol or _find_col(df, r"cpi\s*score")
                if ccol and scol:
                    sub = df[[ccol, scol]].dropna()
                    m = {}
                    for _, r in sub.iterrows():
                        try:
                            m[_iso3(r[ccol])] = float(r[scol])
                        except (ValueError, TypeError):
                            continue
                    if len(m) > 10:
                        return m
    return None


# ---------- synthetic fallback ----------
def _synth(countries, rng):
    out = {}
    for c in countries:
        voc = VOC.get(c, "MME")
        base = {"CME": 1.0, "MME": 0.7, "DME": 0.5}[voc]
        out[c] = dict(
            VA_Q=10000 * base * (1 + rng.normal(0, 0.1)),
            EMP=300 * base * (1 + rng.normal(0, 0.1)),
            I_GFCF=1500 * base * (1 + rng.normal(0, 0.15)),
            CPI=float(np.clip({"CME": 78, "MME": 55, "DME": 48}[voc] + rng.normal(0, 6), 10, 95)),
            ECI={"CME": 1.4, "MME": 0.8, "DME": 0.5}[voc] + rng.normal(0, 0.3),
        )
    return out


def load_cells(sector: str = "M", year: int = 2021,
               countries: list[str] | None = None) -> pd.DataFrame:
    countries = countries or DEFAULT_COUNTRIES
    rng = np.random.default_rng(42)
    d = CFG.data_dir
    syn = _synth(countries, rng)
    used, missing = [], []

    eci = _load_eci(d, year);          (used if eci else missing).append("ECI")
    cpi = _load_cpi(d, year);          (used if cpi else missing).append("CPI")

    # --- EU KLEMS: read the sector sheet, pick the requested year per country ---
    def _klems_year_map(path, value_col):
        frame = _klems_sector_frame(path, sector)
        if frame is None or value_col not in frame.columns:
            return None
        sub = frame.dropna(subset=[value_col])
        if year in set(sub["year"].astype(int)):
            sub = sub[sub["year"].astype(int) == year]
        else:  # fall back to latest available year
            latest = int(sub["year"].max())
            sub = sub[sub["year"].astype(int) == latest]
        return {r["country"]: float(r[value_col]) for _, r in sub.iterrows()}

    na_path = d / "national_accounts_by_sector.xlsx"
    ca_path = d / "capital_accounts_by_sector.xlsx"
    va = _klems_year_map(na_path, "VA_Q")
    emp = _klems_year_map(na_path, "EMP")
    igfcf = _klems_year_map(ca_path, "I_GFCF")
    (used if va else missing).append("VA_Q")
    (used if emp else missing).append("EMP")
    (used if igfcf else missing).append("I_GFCF")

    rows = []
    for c in countries:
        s = syn[c]
        rows.append(dict(
            country=c, sector=sector, year=year, voc=VOC.get(c, "MME"),
            VA_Q=(va or {}).get(c, s["VA_Q"]),
            EMP=(emp or {}).get(c, s["EMP"]),
            I_GFCF=(igfcf or {}).get(c, s["I_GFCF"]),
            CPI=(cpi or {}).get(c, s["CPI"]),
            ECI=(eci or {}).get(c, s["ECI"]),
        ))
    panel = pd.DataFrame(rows)

    if used:
        console.print(f"[green]Loaded core panel (curated vars):[/] {', '.join(sorted(set(used)))} "
                      f"[dim]· all 94 workbook variables available via 'analyze' / chat[/]"
                      + (f"  [yellow](synthetic for: {', '.join(sorted(set(missing)))})[/]"
                         if missing else ""))
    else:
        console.print(f"[yellow]No real files matched in {d}/ → fully synthetic panel.[/]")

    # derived features
    panel["tier1_concentration"] = panel["voc"].map(
        {"CME": 0.45, "MME": 0.58, "DME": 0.70}).astype(float)
    # continuous VoC Distance Index (VDI): distance from the CME frontier on
    # institutional quality (CPI) and complexity (ECI), z-scored.
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    panel["VDI"] = (z(panel["CPI"]).max() - z(panel["CPI"])) * 0.5 \
                 + (z(panel["ECI"]).max() - z(panel["ECI"])) * 0.5
    panel["voc_distance"] = panel["VDI"]
    return panel.reset_index(drop=True)


def load_panel(sector: str = "M", countries: list[str] | None = None) -> pd.DataFrame:
    """Full time-series panel (country x year) for econometrics.

    Returns long format with VA_Q, EMP, I_GFCF, CPI, ECI and a CRISIS dummy.
    Falls back to a synthetic AR panel when files are missing.
    """
    countries = countries or DEFAULT_COUNTRIES
    d = CFG.data_dir
    rng = np.random.default_rng(7)

    def _klems_long(path: Path, value_col: str):
        frame = _klems_sector_frame(path, sector)
        if frame is None or value_col not in frame.columns:
            return None
        out = frame[["country", "year", value_col]].copy()
        out.columns = ["country", "year", "val"]
        return out.dropna()

    va = _klems_long(d / "national_accounts_by_sector.xlsx", "VA_Q")
    emp = _klems_long(d / "national_accounts_by_sector.xlsx", "EMP")
    gf = _klems_long(d / "capital_accounts_by_sector.xlsx", "I_GFCF")
    eci_df = _read_csv(d / "growth_proj_eci_rankings.csv")

    # upper bound follows whatever year the real KLEMS source actually
    # reaches, so this doesn't silently stay capped at 2021 forever (and
    # start dropping real data) once the source workbook is refreshed —
    # the CRISIS dummy below already anticipates a 2022 row that a hardcoded
    # `range(1995, 2022)` could never actually reach.
    real_years = [int(f["year"].max()) for f in (va, emp, gf) if f is not None and len(f)]
    end_year = max(real_years) if real_years else 2021
    years = list(range(1995, end_year + 1))
    rows = []
    for c in countries:
        voc = VOC.get(c, "MME")
        base = {"CME": 1.0, "MME": 0.7, "DME": 0.5}[voc]
        for y in years:
            def pick(df, default):
                if df is None:
                    return default
                m = df[(df.country == c) & (df.year == y)]
                return float(m["val"].iloc[0]) if len(m) else default
            syn_va = 10000 * base * (1 + 0.02 * (y - 1995)) * (1 + rng.normal(0, 0.03))
            crisis = 1 if y in (2008, 2009, 2020, 2022) else 0
            rows.append(dict(
                country=c, year=y, voc=voc, CRISIS=crisis,
                VA_Q=pick(va, syn_va),
                EMP=pick(emp, 300 * base * (1 + rng.normal(0, 0.03))),
                I_GFCF=pick(gf, 1500 * base * (1 + rng.normal(0, 0.05))),
            ))
    panel = pd.DataFrame(rows)

    # attach ECI (year-matched if available)
    if eci_df is not None:
        ccol = _find_col(eci_df, r"iso3", r"country.*code", r"^country")
        ycol = _find_col(eci_df, r"^year$", r"year")
        ecol = _find_col(eci_df, r"eci_hs12", r"eci_hs92", r"eci_sitc", r"\beci\b")
        if ccol and ecol:
            tmp = eci_df.dropna(subset=[ecol]).copy()
            tmp["country"] = tmp[ccol].map(_iso3)
            if ycol:
                tmp["year"] = pd.to_numeric(tmp[ycol], errors="coerce")
                panel = panel.merge(tmp[["country", "year", ecol]].rename(columns={ecol: "ECI"}),
                                    on=["country", "year"], how="left")
            else:
                m = {r["country"]: r[ecol] for _, r in tmp.iterrows()}
                panel["ECI"] = panel["country"].map(m)
    if "ECI" not in panel:
        panel["ECI"] = panel["voc"].map({"CME": 1.4, "MME": 0.8, "DME": 0.5})
    panel["ECI"] = panel["ECI"].fillna(panel["voc"].map({"CME": 1.4, "MME": 0.8, "DME": 0.5}))
    return panel


# ---------------------------------------------------------------------------
# Full NACE sector registry (top-level letters + common sub-sectors present in
# the EU KLEMS workbook). The loader is generic — any code in the workbook works.
# ---------------------------------------------------------------------------
NACE_SECTORS = {
    "A": "Agriculture, forestry & fishing",
    "B": "Mining & quarrying",
    "C": "Manufacturing",
    "D": "Electricity & gas",
    "E": "Water supply & waste",
    "F": "Construction",
    "G": "Wholesale & retail trade",
    "H": "Transportation & storage",
    "I": "Accommodation & food service",
    "J": "Information & communication",
    "K": "Financial & insurance",
    "L": "Real estate",
    "M": "Professional, scientific & technical (KIBS)",
    "N": "Administrative & support services",
    "O": "Public administration & defence",
    "P": "Education",
    "Q": "Human health & social work",
    "R": "Arts, entertainment & recreation",
    "S": "Other services",
}


def available_sectors(path=None) -> dict:
    """NACE codes actually present in the national-accounts workbook, with names."""
    from .loader import _klems_sheets  # self-import safe at runtime
    from ..core.config import CFG
    p = path or (CFG.data_dir / "national_accounts_by_sector.xlsx")
    sheets = _klems_sheets(p)
    found = set()
    if sheets:
        for _n, df in sheets.items():
            if "NACE Code" in df.columns:
                found.update(df["NACE Code"].dropna().astype(str).str.upper().unique())
    top = {c: NACE_SECTORS.get(c, "") for c in sorted(found) if len(c) == 1 and c.isalpha()}
    sub = sorted(c for c in found if len(c) > 1 and c not in ("TOT", "TOT_IND", "MARKT", "MARKTXAG"))
    return {"top_level": top, "sub_sectors": sub}
