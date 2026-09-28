"""Streamlit dashboard for KAIROS.

Run:  streamlit run kairos/dashboard/app.py
"""
from __future__ import annotations
import sys
from pathlib import Path

# allow `streamlit run kairos/dashboard/app.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from kairos.core.state import current_quarter
from kairos.dashboard.collect import collect

st.set_page_config(page_title="KAIROS Decision Dashboard", layout="wide")
st.title("KAIROS — Strategic Decision-Support Dashboard")

with st.sidebar:
    st.header("Inputs")
    sector = st.selectbox("Sector", ["M", "J", "K", "C", "G"], index=0)
    quarter = st.text_input("Quarter", current_quarter(),
                            help="Nowcast uses only data available up to this quarter — "
                                 "leave as the current quarter for the latest, or set an "
                                 "earlier one to see what the system would have said then.")
    run = st.button("Run decision cycle", type="primary")

if run or "data" not in st.session_state:
    with st.spinner("Running 16-agent pipeline…"):
        st.session_state["data"] = collect(sector, quarter)

d = st.session_state["data"]
rec = d["recommendation"]
df = pd.DataFrame(d["cells"])

# --- top KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Recommended cell", rec.get("decision_cell", "—"))
c2.metric("Competitive stance", rec.get("competitive_stance", "—"))
c3.metric("Expanded NPV", rec.get("expanded_npv", "—"))
c4.metric("Crisis prob", rec.get("crisis_prob", "—"))

st.subheader("Executive narrative")
st.info(rec.get("narrative", "—"))

news = rec.get("news") or []
if news:
    with st.expander(f"Recent headlines used as context ({len(news)}) — "
                     "unverified news, not a computed fact"):
        for a in news:
            s_score = a.get("sentiment")
            tag = f" · sentiment {s_score:+.2f}" if isinstance(s_score, (int, float)) else ""
            st.markdown(f"- **{a['title']}** — {a.get('source') or 'unknown source'}{tag}")

# --- agent decisions & automatic review ---
st.subheader("Agent decisions & automatic review")
from kairos.core.config import CFG as _CFG
if _CFG.langsmith_active:
    st.success(f"🔍 LangSmith tracing ON · project **{_CFG.langsmith_project}** — "
               f"see every agent's LLM call at https://smith.langchain.com")
else:
    st.caption("LangSmith tracing off. Set LANGSMITH_TRACING=1 and LANGSMITH_API_KEY "
              "in .env to inspect every agent's LLM call (prompt/response) in "
              "LangSmith.")

mc = d["model_choice"]
critic = d["critic"]

def _verdict_badge(v: dict):
    verdict = v.get("verdict", "not_evaluated")
    if verdict == "sound":
        st.success(f"✅ sound — {v.get('reasoning', '')}")
    elif verdict == "questionable":
        st.warning(f"⚠️ questionable — {v.get('reasoning', '')}")
    else:
        st.caption(f"— not evaluated ({v.get('reasoning', '')})")

dc1, dc2 = st.columns(2)
with dc1:
    st.markdown(f"**Agent 2 — model selection:** {mc.get('method', '—')}")
    st.caption(mc.get("reason", ""))
    st.markdown("_Critic review:_")
    _verdict_badge(critic.get("model_selection", {}))
with dc2:
    st.markdown("**Agent 11 — executive narrative critic:**")
    _verdict_badge(critic.get("output_narrative", {}))

fm = d["forecast_meta"]
if fm.get("model") == "LSTM":
    status = "cached model" if fm.get("cached") else "freshly trained (first use for this sector)"
    st.caption(f"**Agent 3 — forecaster:** LSTM, {status} · "
              f"backtest val RMSE={fm.get('val_rmse')}, MAE={fm.get('val_mae')} "
              f"({fm.get('n_train_windows')} training windows) — see per-country "
              f"80% intervals in the table below.")

# --- cell table + charts ---
left, right = st.columns([3, 2])
with left:
    st.subheader("Sector-country cells")
    st.dataframe(df, use_container_width=True, height=380)
    bottlenecks = d.get("supply_chain_bottlenecks") or []
    if bottlenecks:
        st.caption(f"Supply-chain bottleneck cells: {', '.join(bottlenecks)}")
    sc_events = d.get("supply_chain_recent_events") or []
    if sc_events:
        with st.expander(f"Recent supply-chain-tagged headlines ({len(sc_events)}) — "
                         "unverified news, not a computed input"):
            for a in sc_events:
                st.markdown(f"- **{a['title']}** — {a.get('source') or 'unknown source'}")
with right:
    st.subheader("Crisis probability by cell")
    if "crisis_prob" in df:
        st.bar_chart(df.set_index("country")["crisis_prob"])
    st.subheader("Expanded vs static NPV")
    if {"static_npv", "expanded_npv"}.issubset(df.columns):
        st.bar_chart(df.set_index("country")[["static_npv", "expanded_npv"]])

# --- diagnostics / econometrics ---
st.subheader("Econometrics (Agent 1)")
diag = d["diagnostics"]
dc1, dc2, dc3 = st.columns(3)
dc1.metric("Overall R²", diag.get("overall_r2"))
dc2.metric("CRISIS β", diag.get("crisis_beta"))
dc3.metric("CRISIS p-value", diag.get("crisis_p"))
reg = diag.get("production_regression", {})
if reg:
    st.dataframe(pd.DataFrame(reg).T, use_container_width=True)

# --- transmission + XAI ---
tc1, tc2 = st.columns(2)
with tc1:
    st.subheader("Crisis transmission by VoC")
    amp = d["transmission"].get("amplification_vs_MME", {})
    if amp:
        st.bar_chart(pd.Series(amp, name="amplification vs MME"))
with tc2:
    st.subheader("XAI — feature attribution")
    xai = d["xai"]
    st.caption(f"method: {xai.get('attribution_method')} · "
               f"surrogate R² (CV): {xai.get('surrogate_r2_cv')}")
    attr = xai.get("attribution", {})
    if attr:
        st.bar_chart(pd.Series(attr, name="importance"))
    st.write("**Counterfactual:** ", xai.get("counterfactual", "—"))

# --- competitive RL + game theory ---
gc1, gc2 = st.columns(2)
with gc1:
    st.subheader("Game Theory (static Nash)")
    st.json(d["game_theory"])
with gc2:
    st.subheader("Competitive RL (MADDPG)")
    st.json(d["competitive_rl"])

with st.expander("Agent trace"):
    for line in d["log"]:
        st.text(line)
