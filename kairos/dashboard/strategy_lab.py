"""KAIROS Strategy Lab — stress-test your portfolio with sliders & crisis presets.

Run:  streamlit run kairos/dashboard/strategy_lab.py
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

# MUST be set before any kairos/torch import: PyTorch-MPS inside a Streamlit
# worker thread segfaults on macOS. The lab only needs the light AR forecaster.
os.environ.setdefault("KAIROS_FORECAST", "light")
os.environ.setdefault("KAIROS_DEVICE", "cpu")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from kairos.core.config import CFG
from kairos.core.state import current_quarter
from kairos.data.loader import NACE_SECTORS

st.set_page_config(page_title="KAIROS Strategy Lab", layout="wide")
st.title("KAIROS Strategy Lab — what if?")
st.caption("Stress-test growth, crisis probability and discounting; compare to baseline.")

sector = st.sidebar.selectbox("Sector", list(NACE_SECTORS.keys()), index=12,
                              format_func=lambda c: f"{c} — {NACE_SECTORS[c]}")


@st.cache_data(show_spinner="Running baseline pipeline…")
def baseline(sec: str):
    from kairos.core.router import run_skill
    s = run_skill("forecast_growth", sec, current_quarter())
    growth = s["forecast"]["annual_growth"]
    prob = s["nowcast"]["crisis_prob"]
    return pd.DataFrame({"country": list(growth),
                         "base_growth": [growth[c] for c in growth],
                         "base_prob": [prob.get(c, 0.3) for c in growth]})


df = baseline(sector)

# ---- presets ----
c1, c2, c3 = st.columns(3)
if "shock" not in st.session_state:
    st.session_state.update(shock=0.0, prob_mult=1.0, rate=8.0)
if c1.button("Baseline"):
    st.session_state.update(shock=0.0, prob_mult=1.0, rate=8.0)
if c2.button("Simulate 2008 (GFC)"):
    st.session_state.update(shock=-15.0, prob_mult=2.5, rate=10.0)
if c3.button("Simulate 2020 (COVID)"):
    st.session_state.update(shock=-20.0, prob_mult=3.0, rate=9.0)

# ---- sliders ----
shock = st.slider("Growth shock (pp)", -30.0, 10.0, key="shock", step=0.5)
prob_mult = st.slider("Crisis-probability multiplier", 0.5, 4.0, key="prob_mult", step=0.1)
rate = st.slider("Discount rate (%)", 2.0, 15.0, key="rate", step=0.5)

# ---- recompute stressed view (5y NPV of a 100-unit cash-flow base) ----
g0 = df["base_growth"].to_numpy()
p0 = np.clip(df["base_prob"].to_numpy(), 0, 1)
g1 = g0 + shock / 100.0
p1 = np.clip(p0 * prob_mult, 0, 1)
r = rate / 100.0
years = np.arange(1, 6)


def npv(g, p):
    cf = 100 * (1 + g[:, None]) ** years[None, :]
    cf = cf * (1 - 0.5 * p[:, None])          # crisis haircut on cash flows
    return (cf / (1 + r) ** years[None, :]).sum(1)


out = df.copy()
out["base_NPV"] = npv(g0, p0).round(1)
out["stressed_NPV"] = npv(g1, p1).round(1)
out["ΔNPV %"] = (100 * (out["stressed_NPV"] / out["base_NPV"] - 1)).round(1)
out["stressed_growth"] = (g1).round(4)
out["stressed_prob"] = (p1).round(3)
out = out.sort_values("stressed_NPV", ascending=False)

st.subheader("Per-country impact")
st.dataframe(out[["country", "base_NPV", "stressed_NPV", "ΔNPV %",
                  "stressed_growth", "stressed_prob"]],
             width='stretch', height=420)
st.bar_chart(out.set_index("country")[["base_NPV", "stressed_NPV"]])
st.caption("NPV: 5-year discounted cash flows on a 100-unit base, with a 50% "
           "haircut weighted by crisis probability. A simplified, transparent "
           "stress model — directionally honest, not a full valuation.")
