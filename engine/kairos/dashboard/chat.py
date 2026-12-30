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
from kairos.core import coverage as COV
from kairos.core.answer import summarize, explain, translate_deterministic_text
from kairos.core.text_qa import question_language
from kairos.core.llm import get_llm
from kairos.core.state import current_quarter

st.set_page_config(page_title="KAIROS Chat", layout="wide")
st.title("KAIROS — ask about your sector-country portfolio")


def _render_chart(chart):
    """chart is (value_col, dataframe[[label_col, value_col]]) — label_col is
    NOT always "country" (e.g. source_diagnostic's is "source", cross_country's
    is "pair", leading_diagnostic's is "indicator"), so the index column must
    be discovered generically the same way api.py's _chart_to_json() already
    does for the React frontend, rather than hardcoded — a hardcoded
    "country" here previously crashed every non-country-indexed chart."""
    col, df = chart
    if df is None or df.empty or col not in df.columns:
        return
    label_col = next((c for c in df.columns if c != col), None)
    if label_col is None:
        return
    st.bar_chart(df.set_index(label_col)[col])

# ---- sidebar: data upload + settings ----
with st.sidebar:
    st.header("Data")
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    ups = st.file_uploader("Upload data files (.xlsx / .csv)",
                           type=["xlsx", "csv"], accept_multiple_files=True)
    if ups:
        # f.name is the client-supplied filename from the multipart upload —
        # Path(f.name).name strips any directory components (e.g.
        # "../../../etc/x" or an absolute path) so a crafted upload can't
        # write outside CFG.data_dir. The [xlsx, csv] `type` filter above is
        # a UI hint only, not a server-side content check, so this is the
        # actual boundary enforcement.
        from pathlib import Path as _Path
        saved = 0
        for f in ups:
            safe_name = _Path(f.name).name
            if not safe_name or not safe_name.lower().endswith((".xlsx", ".csv")):
                st.warning(f"Skipped invalid filename: {f.name!r}")
                continue
            (CFG.data_dir / safe_name).write_bytes(f.getbuffer())
            saved += 1
        if saved:
            st.success(f"Saved {saved} file(s) to {CFG.data_dir}/")
        names = "\n".join(f"• {_Path(f.name).name}" for f in ups)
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

# ---- answer text ----
def _one(q, res):
    """(summary, narrative) of one workflow."""
    summ = summarize(res)
    # These skills' text is a deterministic f-string that never passes through explain() (already
    # self-describing). See translate_deterministic_text()'s docstring for the few without a Greek template.
    no_explain_skills = ("showcase", "data_sources", "source_diagnostic", "rl_evaluation", "news", "leading_diagnostic",
                         "user_game", "resilience_all", "capital_labour", "resilience_discussion")
    if res.get("skill_id") in no_explain_skills:
        return {**summ, "text": translate_deterministic_text(q, summ["text"])}, ""
    return summ, explain(q, res, summ)


def _reply(q, res):
    """The answer with its coverage statement: what ran, what was not applied, what did not run and why."""
    if res.get("needs_clarification"):
        return {"text": res["clarification"], "table": None, "chart": None}, ""
    el, cov = question_language(q) == "el", res.get("coverage")
    if res.get("skill_id") == COV.UNSUPPORTED:
        return {"text": COV.refusal(cov, el), "table": None, "chart": None}, ""
    parts = [p for p in res.get("components") or [res] if not p.get("component_error")]
    done = [_one(q, {**p, "coverage": cov}) for p in parts]
    text = "\n\n".join(t for summ, expl in done for t in (summ["text"], expl) if t)
    if cov:
        text = "\n\n".join(t for t in (COV.opening(cov, el), text, COV.closing(cov, el)) if t)
    pick = lambda k: next((summ[k] for summ, _ in done if summ.get(k) is not None), None)  # noqa: E731
    return {"text": text, "table": pick("table"), "chart": pick("chart")}, ""


# ---- chat history ----
if "msgs" not in st.session_state:
    st.session_state.msgs = []

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("routing"):
            r = m["routing"]
            with st.expander(f"🔎 Routed to: {r['skill_title']}  ·  via {r['router_source']}"):
                rf = r.get("rerouted_from")
                if rf:
                    st.markdown(f"**Rerouted:** the automatic review flagged "
                               f"'{rf['skill_title']}' as a mismatch ({rf['reasoning']}) "
                               f"— retried and switched to this skill instead.")
                st.markdown(f"**Why:** {r['rationale']}")
                st.markdown("**Agents run (in order):** " + " → ".join(r["agents_run"]))
                rc = r.get("router_critic", {})
                if rc:
                    st.markdown(f"**Automatic review:** {rc.get('verdict', 'not_evaluated')} "
                               f"— {rc.get('reasoning', '')}")
        if m.get("table") is not None:
            st.dataframe(m["table"], use_container_width=True, height=300)
        if m.get("chart") is not None:
            _render_chart(m["chart"])

# ---- input ----
q = st.chat_input("e.g. ‘Where is supply-chain risk highest?’ (English and Greek both supported)")
if q:
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Routing & running agents…"):
            res = answer(q, sector, quarter)
            summ, expl = _reply(q, res)
        st.markdown(summ["text"])
        if expl:
            st.markdown(expl)
        routing = {"skill_title": res["skill_title"], "rationale": res["rationale"],
                   "router_source": res.get("router_source", "rule"), "agents_run": res.get("agents_run", []),
                   "router_critic": res.get("router_critic", {}),
                   "rerouted_from": res.get("rerouted_from")}
        with st.expander(f"🔎 Routed to: {res['skill_title']}  ·  via {routing['router_source']}"):
            rf = routing["rerouted_from"]
            if rf:
                st.markdown(f"**Rerouted:** the automatic review flagged "
                           f"'{rf['skill_title']}' as a mismatch ({rf['reasoning']}) "
                           f"— retried and switched to this skill instead.")
            st.markdown(f"**Why:** {res['rationale']}")
            st.markdown("**Agents run (in order):** " + " → ".join(routing["agents_run"]))
            rc = routing["router_critic"]
            if rc:
                st.markdown(f"**Automatic review:** {rc.get('verdict', 'not_evaluated')} "
                           f"— {rc.get('reasoning', '')}")
        if summ["table"] is not None:
            st.dataframe(summ["table"], use_container_width=True, height=300)
        if summ["chart"] is not None:
            _render_chart(summ["chart"])
    st.session_state.msgs.append({
        "role": "assistant",
        "content": summ["text"] + (("\n\n" + expl) if expl else ""),
        "routing": routing,
        "table": summ["table"], "chart": summ["chart"],
    })
