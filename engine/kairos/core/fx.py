"""National-currency -> EUR conversion for the EU KLEMS value-added levels.

EU KLEMS reports VA_Q (volume, constant prices) in MILLIONS OF NATIONAL
CURRENCY, so euro-area countries are in EUR but CZ/DK/HU/PL/RO/SE/BG are not.
Feeding raw VA_Q into a cross-country NPV therefore compares forint with euro
(a ~350x error for HU). Evidence in the data itself: VA per worker for HU is
~7,500 vs 40-100 for euro-area peers, a ratio equal to HUF/EUR.

VA_Q is at base-year prices (VA_PI = 100 in 2020 for every country checked),
so it is converted at the BASE-YEAR average rate, not the latest one.
Rates: Eurostat ert_bil_eur_a, annual average (the workbook already in
kairos/data/); BGN is the fixed currency-board peg. HR is already in EUR in
this release (VA per worker 27k, in line with LV/SK; as HRK it would be ~3.6k).
"""
from __future__ import annotations

KLEMS_BASE_YEAR = 2020

# national currency units per 1 EUR, annual average of KLEMS_BASE_YEAR
_PER_EUR = {
    "CZE": 26.455,   # CZK
    "DNK": 7.4542,   # DKK
    "HUN": 351.25,   # HUF
    "POL": 4.443,    # PLN
    "ROU": 4.8383,   # RON
    "SWE": 10.4848,  # SEK
    "BGR": 1.95583,  # BGN (peg)
}
_CURRENCY = {"CZE": "CZK", "DNK": "DKK", "HUN": "HUF", "POL": "PLN",
             "ROU": "RON", "SWE": "SEK", "BGR": "BGN"}


def currency(country: str) -> str:
    return _CURRENCY.get(country, "EUR")


def per_eur(country: str) -> float:
    """National-currency units per EUR for this (ISO3) country; 1.0 for EUR."""
    return _PER_EUR.get(country, 1.0)
