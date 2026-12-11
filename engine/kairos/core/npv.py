"""Real NPV quantification (Agent 10).

Replaces the toy 5-year sum with a proper discounted-cash-flow model:

  - Project free cash flows from a revenue base (VA_Q proxy) growing at the
    forecast rate, over an explicit horizon.
  - Discount at a risk-adjusted WACC that rises with the cell's crisis
    probability and supply-chain risk (higher risk -> higher discount rate).
  - Add a Gordon-growth terminal value at the horizon.
  - Combine the static DCF with the Real Options expand value to get the
    expanded (strategic) NPV and the option premium.
"""
from __future__ import annotations
import numpy as np


def _wacc(base_rate: float, crisis_prob: float, sc_risk_0_100: float) -> float:
    """Risk-adjusted discount rate. Base + crisis premium + supply-chain premium."""
    return base_rate + 0.06 * crisis_prob + 0.0008 * sc_risk_0_100


def payback_period(revenue_base: float, growth: float, wacc: float,
                    initial_investment: float | None = None,
                    fcf_margin: float = 0.15, max_years: int = 20,
                    discounted: bool = True) -> float | None:
    """Years until cumulative free cash flow recovers an upfront investment
    equal to `initial_investment` (default: one year of the project's current
    revenue base — the natural "buy-in" scale for a sector-level, per-unit-
    of-revenue techno-economic read, since no dollar ticket size is known at
    this granularity). Discounted by default (uses the same risk-adjusted
    WACC as the NPV itself); set discounted=False for a simple/nominal
    payback. Linearly interpolates within the year that crosses the
    threshold for a fractional answer. Returns None if not recovered within
    `max_years` (i.e. payback exceeds the horizon, not "never")."""
    if initial_investment is None:
        initial_investment = revenue_base
    rev = revenue_base
    cum = 0.0
    for t in range(1, max_years + 1):
        rev = rev * (1 + growth)
        fcf = rev * fcf_margin
        cf = fcf / ((1 + wacc) ** t) if discounted else fcf
        prev_cum = cum
        cum += cf
        if cum >= initial_investment:
            frac = (initial_investment - prev_cum) / cf if cf > 1e-9 else 0.0
            return round(t - 1 + frac, 2)
    return None


def dcf_npv(revenue_base: float, growth: float, wacc: float,
            horizon: int = 5, fcf_margin: float = 0.15,
            terminal_growth: float = 0.015) -> dict:
    """Standard DCF with explicit horizon + Gordon terminal value."""
    flows = []
    rev = revenue_base
    pv = 0.0
    for t in range(1, horizon + 1):
        rev = rev * (1 + growth)
        fcf = rev * fcf_margin
        disc = fcf / ((1 + wacc) ** t)
        flows.append(round(disc, 2))
        pv += disc
    # terminal value (Gordon growth), guard against wacc <= terminal_growth
    last_fcf = rev * fcf_margin * (1 + terminal_growth)
    if wacc > terminal_growth + 1e-4:
        tv = last_fcf / (wacc - terminal_growth)
    else:
        tv = last_fcf / 0.02
    tv_pv = tv / ((1 + wacc) ** horizon)
    payback = payback_period(revenue_base, growth, wacc, fcf_margin=fcf_margin)
    return {"pv_explicit": round(pv, 2), "pv_terminal": round(tv_pv, 2),
            "npv": round(pv + tv_pv, 2), "wacc": round(wacc, 4),
            "discounted_flows": flows, "payback_years": payback}


def npv_panel(panel, forecast: dict, nowcast: dict, supply_chain: dict,
              real_options: dict, base_rate: float = 0.04, horizon: int = 5,
              normalize_currency: bool | None = None) -> dict:
    """`normalize_currency` (default CFG.npv_normalize_currency): convert the
    revenue base from national currency to EUR (core/fx.py) so NPVs are
    comparable across countries. Every money field is then in EUR; the
    un-normalized figure is kept as `expanded_npv_native` (+ `native_currency`,
    `fx_per_eur`) so the unit-consistency check can show what the raw
    comparison would have looked like. NPV is linear in the revenue base, so
    native = EUR * fx_per_eur exactly."""
    from .config import CFG
    from .fx import currency, per_eur
    if normalize_currency is None:
        normalize_currency = CFG.npv_normalize_currency
    out = {}
    sc = supply_chain.get("by_country", {})
    for _, row in panel.iterrows():
        c = row["country"]
        fx = per_eur(c)
        rev_native = float(row["VA_Q"]) / 1000.0        # scale to a project size
        rev_base = rev_native / fx if normalize_currency else rev_native
        growth = forecast.get(c, {}).get("adjusted_growth", 0.0)
        cp = float(nowcast.get("crisis_prob", {}).get(c, 0.0))
        scr = float(sc.get(c, {}).get("risk_score", 0.0))
        wacc = _wacc(base_rate, cp, scr)
        d = dcf_npv(rev_base, growth, wacc, horizon=horizon)
        # expand_value is priced on a normalized underlying S0=1 (see
        # agent_real_options in strategy.py: S0 = 1 + forecast_growth*5, K=1.0)
        # — i.e. 1 unit of S0 IS "today's project value", which is exactly what
        # rev_base represents here too. So expand_value * rev_base converts it
        # directly into dollar terms with no extra scaling needed. This used to
        # have an unexplained further *0.1 on top (no derivation anywhere in the
        # code/docs) that made the option premium <1% of NPV in every observed
        # case — effectively invisible regardless of crisis/volatility.
        option_val = real_options.get(c, {}).get("expand_value", 0.0) * rev_base
        expanded = d["npv"] + option_val
        out[c] = {
            "static_npv": d["npv"],
            "wacc": d["wacc"],
            "option_value": round(option_val, 2),
            "expanded_npv": round(expanded, 2),
            "option_premium_pct": round(100 * option_val / (abs(d["npv"]) + 1e-6), 1),
            "pv_explicit": d["pv_explicit"],
            "pv_terminal": d["pv_terminal"],
            "payback_years": d["payback_years"],
            # Upfront capital the DCF/payback assume: one year of the project's
            # revenue base (see payback_period), in the same money unit as the NPV.
            "invested_capital": round(rev_base, 2),
            "currency": "EUR" if normalize_currency else currency(c),   # unit of the money fields
            "native_currency": currency(c),
            "fx_per_eur": fx,
            "expanded_npv_native": round(expanded * (fx if normalize_currency else 1.0), 2),
        }
    return out
