"""Generic variable access — ANY column from the EU KLEMS workbooks.

The standard pipeline uses 5 curated variables; this module opens up all ~100:
national accounts (compensation, employment, hours, gross output, intermediate
inputs, value added — in CP/PI/PYP/Q variants) and capital accounts (investment
and capital stock by asset type: R&D, IT, software, machinery, transport...).
"""
from __future__ import annotations
import re
import pandas as pd
from functools import lru_cache
from ..core.config import CFG

_PREFIX = {
    "COMP": "labour compensation", "EMP": "persons employed", "EMPE": "employees",
    "H_EMP": "hours worked (all)", "H_EMPE": "hours worked (employees)",
    "GO": "gross output", "II": "intermediate inputs", "VA": "value added",
    "I": "investment (GFCF)", "Ip": "investment price index",
    "Ipyp": "investment, prev-year prices", "Iq": "investment volume",
    "K": "capital stock", "Kpyp": "capital stock, prev-year prices",
    "Kq": "capital stock volume",
}
_SUFFIX = {
    "CP": "current prices", "PI": "price index", "PYP": "previous-year prices",
    "Q": "chain-linked volume",
    "CT": "communication tech", "Cult": "cultivated assets", "GFCF": "total",
    "IT": "IT equipment", "OCon": "other construction", "OIPP": "other IPP",
    "OMach": "machinery", "RD": "R&D", "Rstruc": "residential structures",
    "Soft_DB": "software & databases", "TraEq": "transport equipment",
}

ALIASES = {  # natural-language → variable code
    "αμοιβ": "COMP", "μισθ": "COMP", "compensation": "COMP", "wages": "COMP",
    "απασχόλησ": "EMP", "εργαζόμεν": "EMP", "employment": "EMP",
    "ώρες": "H_EMP", "hours": "H_EMP",
    "παραγωγή": "GO_Q", "gross output": "GO_Q", "output": "GO_Q",
    "ενδιάμεσ": "II_Q", "intermediate": "II_Q",
    "προστιθέμενη": "VA_Q", "value added": "VA_Q",
    "επενδύσ": "I_GFCF", "investment": "I_GFCF",
    "έρευνα": "I_RD", "r&d": "I_RD", "rd invest": "I_RD",
    "λογισμικ": "I_Soft_DB", "software": "I_Soft_DB",
    "κεφάλαι": "K_GFCF", "capital stock": "K_GFCF",
    "μηχανήμ": "I_OMach", "machinery": "I_OMach",
    "πληροφορικ": "I_IT", "μεταφορικ": "I_TraEq",
}


def describe_variable(code: str) -> str:
    parts = code.split("_")
    if code in _PREFIX:
        return _PREFIX[code]
    if len(parts) >= 2:
        pre = "_".join(parts[:-1]) if "_".join(parts[:-1]) in _PREFIX else parts[0]
        suf = parts[-1]
        p = _PREFIX.get(pre, pre)
        s = _SUFFIX.get(suf, suf)
        return f"{p} — {s}"
    return code


@lru_cache(maxsize=4)
def _workbook(name: str) -> dict[str, pd.DataFrame]:
    path = CFG.data_dir / name
    if not path.exists():
        return {}
    return pd.read_excel(path, sheet_name=None, header=1, engine="calamine")


def list_variables() -> dict:
    out = {}
    for wb in ("national_accounts_by_sector.xlsx", "capital_accounts_by_sector.xlsx"):
        sheets = _workbook(wb)
        if not sheets:
            continue
        df = next(iter(sheets.values()))
        meta = {"NACE Code", "Geo Code", "Sector Name", "Country", "Year"}
        out[wb.split("_")[0]] = sorted(c for c in df.columns if c not in meta)
    return out


def load_variable(var: str, sector: str = "C") -> pd.DataFrame | None:
    """Tidy panel [country, year, value] for one variable code in one NACE sector.
    Searches the national workbook first, then capital."""
    from .loader import _EUROSTAT2_TO_ISO3
    for wb in ("national_accounts_by_sector.xlsx", "capital_accounts_by_sector.xlsx"):
        for _name, df in _workbook(wb).items():
            if var not in df.columns or "NACE Code" not in df.columns:
                continue
            d = df[df["NACE Code"].astype(str).str.upper() == sector.upper()]
            if d.empty:
                continue
            geo = "Geo Code" if "Geo Code" in d.columns else "Country"
            t = d[[geo, "Year", var]].rename(columns={geo: "country", "Year": "year",
                                                      var: "value"})
            # The raw EU KLEMS workbook mixes real countries with non-EU
            # reference economies (e.g. Japan) and pre-computed regional
            # aggregates (EU11/EU15/EU19) in the same "country" column — with
            # no filter, those show up as if they were peer EU member states
            # in top5/bottom5 rankings and dominate cross-country correlations
            # purely by economic size (Japan's VA_Q/I_RD dwarf every actual EU
            # country, so "level_correlation" ends up mostly measuring "is
            # Japan much bigger than everyone else" rather than a real EU
            # cross-country relationship). Keep only real EU/UK geo codes.
            t["country"] = t["country"].astype(str).str.upper().str.strip()
            t = t[t["country"].isin(_EUROSTAT2_TO_ISO3)]
            t["value"] = pd.to_numeric(t["value"], errors="coerce")
            t = t.dropna(subset=["value"])
            if not t.empty:
                return t.sort_values(["country", "year"]).reset_index(drop=True)
    return None


def extract_variable_codes(question: str, max_vars: int = 2) -> list[str]:
    """Pull variable codes out of a free-text question: explicit codes (VA_Q,
    I_RD...) or natural-language aliases (Greek/English)."""
    ql = question.lower()
    avail = set(sum(list_variables().values(), []))
    found: list[str] = []
    for tok in re.findall(r"[A-Za-z][A-Za-z_]{1,12}", question):
        for code in avail:
            if tok.upper() == code.upper() and code not in found:
                found.append(code)
    real = re.search(r"πραγματικ\w+\s+επενδύσ|\breal\s+invest", ql)       # "real investment" is the volume (Iq_), not the current-price series (I_)
    for key, code in ALIASES.items():
        if real and code.startswith("I_") and "Iq_" + code[2:] in avail:
            code = "Iq_" + code[2:]
        if key in ql and code in avail and code not in found:
            found.append(code)
    return found[:max_vars]
