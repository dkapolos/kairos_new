"""KAIROS chat — ask in natural language, upload data, see which agent ran.

Run:  streamlit run kairos/dashboard/chat.py
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from kairos.core.config import CFG
from kairos.core.router import answer, SKILLS
from kairos.core.answer import summarize, explain
from kairos.core.llm import get_llm
from kairos.core.state import current_quarter

st.set_page_config(page_title="KAIROS Chat", layout="wide")
st.title("KAIROS — ask about your sector-country portfolio")

# ---- sidebar: data upload + settings ----
with st.sidebar:
    st.header("Data")
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    ups = st.file_uploader("Upload data files (.xlsx / .csv)",
                           type=["xlsx", "csv"], accept_multiple_files=True)
    if ups:
        for f in ups:
            (CFG.data_dir / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(ups)} file(s) to {CFG.data_dir}/")
        names = "\n".join(f"• {f.name}" for f in ups)
        st.caption(names)
    st.divider()
    from kairos.data.loader import NACE_SECTORS
    sector = st.selectbox("Sector",
                          list(NACE_SECTORS.keys()), index=12,
                          format_func=lambda c: f"{c} — {NACE_SECTORS[c]}")
    st.caption("Core forecasting uses 5 curated indicators; all 94 workbook "
               "variables are available — just ask (e.g. \"relationship "
               "between R&D and value added\").")
    from kairos.core.live_context import set_live
    live = st.toggle("Live data (Eurostat / World Bank)", value=True,
                     help="Needed for quarterly resilience, governance and recovery questions")
    set_live(live)
    with st.expander("Advanced"):
        quarter = st.text_input("Reference quarter", current_quarter(),
                                help="Nowcast uses only data available up to this quarter — "
                                     "leave as the current quarter for the latest nowcast, or "
                                     "set an earlier one to see what the system would have "
                                     "said then. Quarterly/recovery analyses use their own "
                                     "fixed historical crisis dates regardless of this field.")
    llm = get_llm()
    from kairos.core.model_context import set_model_override
    model_options = llm.list_models()
    default_idx = model_options.index(llm.model) if llm.model in model_options else 0
    selected_model = st.selectbox(
        "Model", model_options, index=default_idx,
        disabled=not llm.available,
        help="Which Ollama model answers questions and does routing/review — "
             "pick between whatever you've pulled locally (`ollama list`).")
    set_model_override(selected_model if llm.available else None)
    st.caption(("🟢 LLM: " + selected_model) if llm.available
               else "🟡 LLM off — keyword router")
    with st.expander("What can I ask?"):
        for s in SKILLS:
            st.markdown(f"**{s.title}** — {s.description}")

# ---- chat history ----
if "msgs" not in st.session_state:
    st.session_state.msgs = []

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("routing"):
            r = m["routing"]
            with st.expander(f"🔎 Routed to: {r['skill_title']}  ·  via {r['router_source']}"):
                st.markdown(f"**Why:** {r['rationale']}")
                st.markdown("**Agents run (in order):** " + " → ".join(r["agents_run"]))
                rc = r.get("router_critic", {})
                if rc:
                    st.markdown(f"**Automatic review:** {rc.get('verdict', 'not_evaluated')} "
                               f"— {rc.get('reasoning', '')}")
        if m.get("table") is not None:
            st.dataframe(m["table"], use_container_width=True, height=300)
        if m.get("chart") is not None:
            col, df = m["chart"]
            st.bar_chart(df.set_index("country")[col])

# ---- input ----
q = st.chat_input("e.g. ‘Where is supply-chain risk highest?’ (English and Greek both supported)")
if q:
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Routing & running agents…"):
            res = answer(q, sector, quarter)
            summ = summarize(res)
            expl = "" if res.get("skill_id") in (
                "showcase", "data_sources", "source_diagnostic", "rl_evaluation"
            ) else explain(q, res, summ)
        st.markdown(summ["text"])
        if expl:
            st.markdown(expl)
        routing = {"skill_title": res["skill_title"], "rationale": res["rationale"],
                   "router_source": res["router_source"], "agents_run": res["agents_run"],
                   "router_critic": res.get("router_critic", {})}
        with st.expander(f"🔎 Routed to: {res['skill_title']}  ·  via {res['router_source']}"):
            st.markdown(f"**Why:** {res['rationale']}")
            st.markdown("**Agents run (in order):** " + " → ".join(res["agents_run"]))
            rc = routing["router_critic"]
            if rc:
                st.markdown(f"**Automatic review:** {rc.get('verdict', 'not_evaluated')} "
                           f"— {rc.get('reasoning', '')}")
        if summ["table"] is not None:
            st.dataframe(summ["table"], use_container_width=True, height=300)
        if summ["chart"] is not None:
            col, df = summ["chart"]
            st.bar_chart(df.set_index("country")[col])
    st.session_state.msgs.append({
        "role": "assistant",
        "content": summ["text"] + (("\n\n" + expl) if expl else ""),
        "routing": routing,
        "table": summ["table"], "chart": summ["chart"],
    })
