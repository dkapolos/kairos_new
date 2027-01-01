"""Acceptance run: put the five recorded questions, and two about annual real investment, to a running KAIROS and check each answer's structure.

    export KAIROS_API_KEY=...                       # never printed or stored
    python engine/tests/accept_answers.py https://<tag>---<service-host> --out evidence \
        --revision <revision name> --commit $(git rev-parse HEAD)

engine/release.sh runs it, and promotes nothing unless every question that --list prints was asked and passed. It needs the service's own URL: the public site's proxy refuses requests that do not come
from its own pages.

Each question goes through /ask/async and /jobs/{id} in a session of its own, with the settings the interface sends.
The folder receives one JSON per answer, exactly as returned, the text of each question and answer, coverage.md with
what each answer asked for, ran and did not run and why, and manifest.json with times, identifiers, SHA-256 hashes and the
result of every check. The exit code is 0 only when all
checks pass. The checks read the structured fields; they say that the application behaved as specified on these
questions, not that its results are scientifically valid. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4  # noqa: E402

# written for this check, not recorded questions: what question 4 asks of four sectors, for one of them and for all
ONE_SECTOR = "Δείξε τις κοινές κινήσεις ετήσιων πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στον κλάδο F."
ALL_SECTORS = "Δείξε τις κοινές κινήσεις ετήσιων πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε όλους τους κλάδους."
QUESTIONS = {"1_general": Q1, "1_general_adapted": Q1_ADAPTED, "2_supply_chain": Q2, "3_custom_game": Q3, "4_four_sectors": Q4,
             "5_one_sector_investment": ONE_SECTOR, "6_all_sectors_investment": ALL_SECTORS}
SECTIONS = list("ABCDEFGHIJKLMNOPQRS")
# the independently validated values: mean drawdown in percent and R², one decimal and three decimals
VALIDATED = {"C10-C12": (5.6, 0.206), "R-S": (9.6, 0.284), "M": (4.1, 0.364), "F": (12.4, 0.707)}
# annual real investment, recomputed outside the application: growth correlation, elasticity within countries, R², observations, countries
ESTIMATES = ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2", "n_obs", "n_countries")
VALIDATED_INVESTMENT = {
    ("investment_employment", "C10-C12"): (0.004, -0.337, 0.016, 513, 19), ("investment_hours", "C10-C12"): (0.025, -0.346, 0.021, 498, 19),
    ("investment_employment", "R-S"): (0.037, 1.136, 0.187, 725, 27), ("investment_hours", "R-S"): (0.063, 1.251, 0.167, 725, 27),
    ("investment_employment", "M"): (0.044, 1.228, 0.488, 725, 27), ("investment_hours", "M"): (0.073, 1.345, 0.478, 725, 27),
    ("investment_employment", "F"): (0.144, 1.947, 0.452, 752, 28), ("investment_hours", "F"): (0.166, 1.86, 0.438, 752, 28)}
_LEAKS = re.compile(r"\.run\.app|gserviceaccount|\bgs://|storage\.googleapis|AIza[\w-]{10}|x-api-key", re.I)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ checks: (name, passed, what was found)
def _shocks(body: dict[str, Any], key: str) -> dict[str, float]:
    return {i["parameter"]: i["value"] for i in body["coverage"][key]}


CODES = {"ROUTING_ERROR", "EXECUTION_ERROR", "UNSUPPORTED_METHOD", "UNAPPLIED_SCENARIO", "MISSING_DATA", "SIDE_EFFECT_BLOCKED",
         "CLARIFICATION_REQUIRED", "WORKFLOW_LIMIT"}
VERDICT = {"complete": "sound", "complete_with_disclosed_limitations": "sound_with_disclosed_limits", "incomplete_execution": "incomplete",
           "unsupported_request": "unsupported", "clarification_required": "not_evaluated"}
# run in a general request next to resilience_all, capital_labour and showcase
GENERAL = {"institutions", "leading_diagnostic", "rl_evaluation", "bootstrap_mcs", "full_recommendation"}


def _contract(body: dict[str, Any], add: Callable[..., None], expected: str) -> None:
    """The rules every answer follows: one reason code per unmet item, a status that follows from the items, a review that
    follows from the status, and words that say the same. `expected`: the status when every supported workflow succeeds."""
    c, unmet = body["coverage"], body["coverage"].get("unmet_requests") or []
    add("every unmet item has one reason code and a reason", all(r["reason_code"] in CODES and r["reason"] for r in unmet), sorted({str(r.get("reason_code")) for r in unmet}))
    blocking = [r for r in unmet if r["blocks_completion"]]
    follows = ("incomplete_execution" if blocking or not c["executed_workflows"] else "complete_with_disclosed_limitations" if unmet else "complete")
    add("the status follows from the unmet items", c["coverage_status"] == follows, [c["coverage_status"], follows])
    add("the review follows from the status", body["router_critic"]["verdict"] == VERDICT[c["coverage_status"]], body["router_critic"]["verdict"])
    broken = [f"{r['item']}: {r['reason_code']} ({r['reason']})" for r in unmet if r["reason_code"] in ("EXECUTION_ERROR", "ROUTING_ERROR")
              or (r["supported"] and r["reason_code"] == "MISSING_DATA")]
    add("no supported workflow failed", not broken, broken)
    add(f"the status is {expected}", c["coverage_status"] == expected, c["coverage_status"])
    head = {"complete_with_disclosed_limitations": "Ολοκληρώθηκε η υποστηριζόμενη ανάλυση.",
            "incomplete_execution": "Η εκτέλεση δεν ολοκληρώθηκε."}.get(c["coverage_status"], "")
    add("the text opens with its status", body["text"].startswith(head), body["text"][:90])
    add("the text and the record agree", not (body.get("qa") or {}).get("coverage_conflicts"), (body.get("qa") or {}).get("coverage_conflicts"))


def _codes(body: dict[str, Any]) -> dict[str, str]:
    return {m["workflow"]: m["reason_code"] for m in body["coverage"]["not_executed"]}


def _greece(body: dict[str, Any], add: Callable[..., None], pooled: frozenset[str] = frozenset()) -> None:
    """Questions 1 and 2 are about Greece: every workflow that ran either gives figures for it or is named as giving none.
    `pooled`: workflows that estimate one figure for all countries, or have none."""
    c = body["coverage"]
    x = (c.get("countries") or [{}])[0]
    add("the country of the question is Greece and every workflow is accounted for", x.get("country") == "GRC" and
        set(x["with_result"]) | set(x["without_result"]) | pooled >= set(c["executed_workflows"]) and "Χώρα της ερώτησης: Ελλάδα" in body["text"], x)
    add("every workflow that has figures by country gives them for Greece", set(x.get("without_result") or []) <= pooled and bool(x.get("with_result")), x)


def _outputs(body: dict[str, Any], add: Callable[..., None]) -> None:
    """Every single output that the general question asks for is in the text, or the text says why it is not. A workflow that ran
    is not enough: once the equilibrium and the robustness estimates were computed and printed nowhere."""
    c, text = body["coverage"], body["text"]
    plan = {r["requested_output"]: r for r in c.get("request_plan") or []}
    add("every requested output is shown or named", bool(plan) and all(r["narrative_disclosed"] for r in plan.values()), [k for k, r in plan.items() if not r["narrative_disclosed"]])
    game = plan.get("fixed_game_nash") or {}
    eqs = (game.get("result") or {}).get("equilibria") or []
    line = next((ln for ln in text.split("\n") if ln.startswith("• Ισορροπία Nash: ")), "")
    add("the Nash equilibrium is in the text, with its payoffs", bool(game.get("executed")) and bool(line) and
        all(f"({e['profile'][0]}, {e['profile'][1]})" in line and all(str(p).replace(".", ",") in line for p in e["payoff"]) for e in eqs), line)
    add("a game of the user's own is asked for, not replaced", _codes(body).get("user_game") == "CLARIFICATION_REQUIRED" and "user_game" not in c["executed_workflows"], _codes(body).get("user_game"))
    gone = {m["workflow"]: m for m in c["not_executed"]}
    said = {}
    for m in ("FMOLS", "VECM", "GMM", "Hansen"):
        key = f"robustness_{m.lower()}"
        missing = gone.get(f"robustness [{key}]") or gone.get("robustness")
        said[m] = any(ln.startswith("• Έλεγχοι robustness, ") and m in ln for ln in text.split("\n")) if missing is None else f"• {missing['label']} (" in text
    add("every robustness check is in the text, or named with its reason", all(said.values()), said)
    wrong = [s for s in re.split(r"(?<=[.;!?])\s+|\n+", text) if re.search(r"μη\s+υποστηριζόμεν|δεν\s+υποστηρίζ", s, re.I) and re.search(r"σενάριο|\+20%|\+10%", s)]
    add("the scenario is not called unsupported", not wrong, wrong)
    if "leading_diagnostic" in c["executed_workflows"]:
        sc = (c.get("scopes") or {}).get("leading_diagnostic") or {}
        part = text.split("## Διάγνωση πρόδρομων δεικτών\n", 1)[-1].split("\n\n## ", 1)[0]
        named = set(re.findall(r"κλάδο\w*\s+([A-S](?:\d\d)?)\b", part))
        add("the leading indicators keep their own scope", bool(sc) and named <= set(sc["sectors"]) and (sc["aggregation_level"] != "aggregate" or "όχι για κλάδο" in part), [sc, sorted(named)])


def _general(body: dict[str, Any], add: Callable[..., None], expected: str = "complete_with_disclosed_limitations") -> None:
    c, codes = body["coverage"], _codes(body)
    _contract(body, add, expected)
    _greece(body, add, frozenset({"institutions", "bootstrap_mcs", "leading_diagnostic", "rl_evaluation"}))
    add("not a silent analysis of M alone", set(c["analyzed_sectors"]) == set(SECTIONS), c["analyzed_sectors"])
    add("the question forbids only the silent choice of M", c["forbidden_only_sector"] == "M" and "M" not in c["excluded_sectors"],
        [c["forbidden_only_sector"], c["excluded_sectors"]])
    add("showcase, resilience_all and capital_labour ran", {"showcase", "resilience_all", "capital_labour"} <= set(c["executed_workflows"]), c["executed_workflows"])
    add("the other read-only workflows ran too", GENERAL <= set(c["executed_workflows"]), sorted(GENERAL - set(c["executed_workflows"])))
    add("+20% and +10% are declared as not applied", _shocks(body, "unapplied_scenario_inputs") == {"imported_input_cost": 20.0, "energy_price": 10.0}
        and not c["applied_scenario_inputs"] and "Το σενάριο δεν εφαρμόστηκε" in body["text"]
        and {i["reason_code"] for i in c["unapplied_scenario_inputs"]} == {"UNAPPLIED_SCENARIO"}, _shocks(body, "unapplied_scenario_inputs"))
    add("the reference sector of the showcase is stated", "showcase" not in c["executed_workflows"] or c["assumed_sectors"] == ["M"], c["assumed_sectors"])
    add("nothing with side effects ran, and each is named so", not {"news", "digital_twin", "twin_montecarlo"} & set(c["executed_workflows"])
        and {codes.get(w) for w in ("news", "digital_twin", "twin_montecarlo")} == {"SIDE_EFFECT_BLOCKED"}, codes)
    _outputs(body, add)
    add("MC-1 and the diffusion test are named as limits", codes.get("dgp_benchmark") == codes.get("dgp_novelty") == "WORKFLOW_LIMIT", codes)


def _general_adapted(body: dict[str, Any], add: Callable[..., None]) -> None:
    """The adaptation names the twin, its Monte Carlo and MC-1 one by one. They are supported and do not run in one answer
    with others, so this execution is incomplete by definition, and says which they are."""
    _general(body, add, "incomplete_execution")
    blocking = {r["item"] for r in body["coverage"].get("unmet_requests") or [] if r["blocks_completion"]}
    add("what keeps it incomplete is exactly what was named and cannot run in one answer", blocking == {"digital_twin", "twin_montecarlo", "dgp_benchmark"}, sorted(blocking))


def _supply_chain(body: dict[str, Any], add: Callable[..., None]) -> None:
    c, codes = body["coverage"], _codes(body)
    _contract(body, add, "complete_with_disclosed_limitations")
    _greece(body, add)
    add("supply_chain_risk ran and nothing replaced it", body["skill_id"] == "supply_chain_risk" and not c["substitutions"], body["skill_id"])
    add("the analysed sector is C10-C12", c["analyzed_sectors"] == ["C10-C12"] == c["requested_sectors"], c["analyzed_sectors"])
    add("the shock is declared as not applied", _shocks(body, "unapplied_scenario_inputs") == {"imported_input_cost": 20.0}
        and "Το σενάριο δεν εφαρμόστηκε" in body["text"], _shocks(body, "unapplied_scenario_inputs"))
    add("upstream exposure has no data and pass-through has no method", codes.get("upstream_exposure") == "MISSING_DATA"
        and codes.get("cost_transmission_channels") == codes.get("adaptation_options") == "UNSUPPORTED_METHOD", codes)
    add("the simulated supplier shares are declared", "supplier_shares" in {d["input"] for d in c.get("data_limitations") or []}, c.get("data_limitations"))


def _custom_game(body: dict[str, Any], add: Callable[..., None]) -> None:
    g, c = body.get("user_game") or {}, body["coverage"]
    _contract(body, add, "complete")
    add("only the user's game ran", c["executed_workflows"] == ["user_game"] == c["requested_workflows"], c["executed_workflows"])
    add("solved by the deterministic solver", g.get("provenance") == "deterministic_user_game_solver" and g.get("status") == "solved", g.get("status"))
    add("pure equilibria (I,I) and (N,N)", sorted(map(tuple, g.get("pure_nash_equilibria") or [])) == [("I", "I"), ("N", "N")], g.get("pure_nash_equilibria"))
    add("no dominant strategy", [d["strategy"] for d in (g.get("dominant_strategies") or {}).values()] == [None, None], g.get("dominant_strategies"))
    mixed = [(m["p_row_first"], m["q_column_first"], *m["expected_payoffs"]) for m in g.get("mixed_nash_equilibria") or []]
    add("mixed equilibrium p(I)=3/8 with payoff 17/4", mixed == [("3/8", "3/8", "17/4", "17/4")], mixed)
    top = g.get("max_joint_payoff") or {}
    add("largest joint payoff 16 at (I,I)", (top.get("profiles"), top.get("joint_payoff")) == (["(I,I)"], "16"), top)
    add("only (I,I) is Pareto-efficient", g.get("pareto_efficient") == ["(I,I)"], g.get("pareto_efficient"))
    origin = g.get("payoff_provenance") or {}
    add("the payoffs are declared hypothetical", (origin.get("type"), origin.get("declared")) == ("hypothetical", True)
        and "υποθετικές μονάδες της ερώτησης" in body["text"], origin.get("type"))
    add("the sum of payoffs is not called a social optimum", not re.search(r"κοινωνικ\w+\s+βέλτιστ|social\s+optim", body["text"], re.I), "text")
    outputs = c.get("outputs") or {}
    add("every requested output of the game was delivered", bool(outputs) and set(outputs["requested"]) <= set(outputs["delivered"]), outputs.get("requested"))
    add("no analysis of sector N or any other", c["analyzed_sectors"] == [] and c["requested_sectors"] == [] and body["sector"] is None, c["analyzed_sectors"])
    add("the fixed game and its policy do not appear", not re.search(r"EXPAND|HOLD|EXIT", body["text"]), "text")


def _four_sectors(body: dict[str, Any], add: Callable[..., None]) -> None:
    """Every sector is analysed by the three workflows, and annual real investment with each of its two pairs. What is left is the three
    checks that the application does not have."""
    c = body["coverage"]
    _contract(body, add, "complete_with_disclosed_limitations")
    add("resilience_all, capital_labour and variable_analysis ran", c["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"], c["executed_workflows"])
    add("exactly the four sectors, in order", c["analyzed_sectors"] == list(VALIDATED), c["analyzed_sectors"])
    unsupported = {m["workflow"] for m in c["not_executed"] if m["reason_code"] == "UNSUPPORTED_METHOD"}
    add("HC3, leave-one-out and bootstrap are declared as unavailable", {"hc3_standard_errors", "leave_one_out", "bootstrap_checks"} <= unsupported, sorted(unsupported))
    add("nothing else is missing", len(c.get("unmet_requests") or []) == 3, [r["item"] for r in c.get("unmet_requests") or []])
    _investment(body, add, list(VALIDATED))
    add("no rank correlation is stated for four sectors", "η συσχέτιση κατάταξης της αύξησης" not in body["text"] and
        body["capital_labour"]["comparison"]["correlation"]["reported_in_text"] is False, "text")
    got, rows = {}, {}
    for s in (body.get("cross_sector") or {}).get("sectors") or []:
        got[s["sector"]] = (round(100 * s["resilience_level"]["mean_drawdown"], 1), s["explanatory_power"]["r2"])
        rows[s["sector"]] = (s["data_coverage"]["source_rows"], s["data_coverage"]["panel_rows"], s["evidence_class"])
    add("mean drawdown and R² equal the validated values", got == VALIDATED, got)
    add("621 of 621 observed rows in each sector", set(rows.values()) == {(621, 621, "observed")} and len(rows) == 4, rows)


def _investment(body: dict[str, Any], add: Callable[..., None], sectors: list[str]) -> None:
    """Annual real investment: one result for each sector and each pair, in the request plan, in the structured result and in the text."""
    c = body["coverage"]
    many = len(sectors) > 1
    wanted = {f"{pair} [{s}]" if many else pair: (pair, s) for s in sectors for pair in ("investment_employment", "investment_hours")}
    results = {r["requested_output"]: r["result"] or {} for r in c.get("request_plan") or [] if r["requested_output"].startswith("investment_")}
    got = {wanted[k]: tuple(r.get(e) for e in ESTIMATES) for k, r in results.items() if k in wanted}
    add("every sector and pair has a result of its own", set(results) == set(wanted) and all(v is not None for t in got.values() for v in t)
        and all(results[k].get("sector") == s for k, (_, s) in wanted.items() if k in results), sorted(set(wanted) ^ set(results)))
    add("every result says its variables, period, observations, method and units", all(r.get("variables") == ["Iq_GFCF", "EMP" if "employment" in k else "H_EMP"] and len(r.get("period") or []) == 2
        and (r.get("observations") or {}).get("country_years") == r.get("n_obs") and set(ESTIMATES[:3]) <= set(r.get("method") or {}) and {*ESTIMATES[:3], *r["variables"]} <= set(r.get("units") or {})
        for k, r in results.items()), sorted(results)[:3])
    places = [(r.get("output_location") or {}).get("line") for r in c.get("request_plan") or [] if r["requested_output"] in wanted]
    add("every result is placed at a line of its own", len(set(places)) == len(wanted) and all(x and f"\n• {x}: " in body["text"] for x in places), places[:3])
    flow = body.get("investment_flows") or {}
    add("the structured result covers the same sectors", (flow.get("status"), flow.get("completed_sectors"), len(flow.get("results") or [])) == ("complete", sectors, len(wanted)),
        [flow.get("status"), flow.get("completed_sectors")])
    part = next((s for s in body.get("sections") or [] if s["workflow"] == "variable_analysis"), {"text": ""})["text"]
    lines = [ln for ln in part.split("\n") if ln.startswith("• ")]
    words = {"investment_employment": " και απασχόληση (", "investment_hours": " και ώρες εργασίας ("}
    shown = {k: [ln for ln in lines if words[k[0]] in ln and (not many or ln.startswith(f"• κλάδος {k[1]} ("))] for k in got}
    add("the text holds the numbers of the results", len(lines) == len(wanted) and all(len(shown[k]) == 1 and all(str(v).replace(".", ",") in shown[k][0] for v in t) for k, t in got.items()), lines[:8])
    add("the flow is not confused with the capital stock", "όχι το απόθεμα κεφαλαίου" in part and "εθνικό νόμισμα" in part, part[:160])
    add("no common trend and no correlation of levels in national currencies", ("Δεν δίνονται συσχέτιση επιπέδων, έλεγχος Granger και κοινή ευρωπαϊκή τάση" if many else "Δεν δίνονται συσχέτιση επιπέδων και έλεγχος Granger") in part
        and not re.search(r"level_correlation|granger_p|eu_trend|EU trend", json.dumps(body, ensure_ascii=False)), part[-300:])
    known = {k: VALIDATED_INVESTMENT[k] for k in got if k in VALIDATED_INVESTMENT}
    add("the estimates equal the validated values", bool(known) and {k: got[k] for k in known} == known, {str(k): got[k] for k in known})


def _one_sector_investment(body: dict[str, Any], add: Callable[..., None]) -> None:
    c = body["coverage"]
    _contract(body, add, "complete")
    add("capital_labour and variable_analysis ran, on sector F", (c["executed_workflows"], c["analyzed_sectors"]) == (["capital_labour", "variable_analysis"], ["F"]),
        [c["executed_workflows"], c["analyzed_sectors"]])
    add("nothing is called unsupported, limited or left out", not c["not_executed"] and not c.get("unmet_requests"), c["not_executed"])
    _investment(body, add, ["F"])


def _all_sectors_investment(body: dict[str, Any], add: Callable[..., None]) -> None:
    c = body["coverage"]
    _contract(body, add, "complete")
    add("capital_labour and variable_analysis ran, on all sectors", (c["executed_workflows"], c["analyzed_sectors"]) == (["capital_labour", "variable_analysis"], SECTIONS),
        [c["executed_workflows"], c["analyzed_sectors"]])
    add("nothing is called unsupported, limited or left out", not c["not_executed"] and not c.get("unmet_requests"), c["not_executed"])
    _investment(body, add, SECTIONS)


CHECKS = {"1_general": _general, "1_general_adapted": _general_adapted, "2_supply_chain": _supply_chain, "3_custom_game": _custom_game, "4_four_sectors": _four_sectors,
          "5_one_sector_investment": _one_sector_investment, "6_all_sectors_investment": _all_sectors_investment}


def check(name: str, body: dict[str, Any], job_id: str | None = None, revision: str | None = None, commit: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(what: str, passed: bool, found: Any = None) -> None:
        out.append({"check": what, "passed": bool(passed), "found": found})

    p = body.get("provenance") or {}
    if not body.get("coverage") or not p:
        add("the answer carries coverage and provenance", False, "missing: this deployment does not have the new contract")
        return out
    CHECKS[name](body, add)
    if job_id:
        add("the answer names the job that produced it", p.get("job_id") == job_id, p.get("job_id"))
    if revision:
        add("answered by the expected revision", p.get("service_revision") == revision, p.get("service_revision"))
    if commit:
        add("built from the expected commit", p.get("code_commit") == commit.lower(), p.get("code_commit"))
    add("the routing line is in the language of the answer", bool(re.search(r"[α-ω]{4}", body.get("routed_to") or "")), body.get("routed_to"))
    if p.get("forecast"):
        f = p["forecast"]
        when = (f["change"].get("compared_with") or "").replace("T", " ").replace("+00:00", " UTC")
        stated = re.search(r"προηγούμενη καταγεγραμμένη εκτέλεση \(([^)]*)\)", body["text"])
        add("the text and the structured record compare with the same earlier run", stated is None or stated.group(1) == when,
            [stated.group(1) if stated else None, when])
        add("the forecast carries its inputs", bool(f["model"]["name"]) and f["crisis_index"]["value"] is not None and bool(f["model_input_sha256"]),
            [f["model"]["name"], f["crisis_index"]["value"]])
        add("a change of forecast is explained or reported as unexplained", f["change"]["status"] in
            ("no_previous_run", "same_result", "explained", "unexplained"), f["change"]["status"])
    leak = _LEAKS.search(json.dumps(body, ensure_ascii=False))
    add("no internal address, account or key in the answer", leak is None, leak.group(0) if leak else None)
    return out


def coverage_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """One row for each question, and one for each item that was not met, from the structured records only."""
    L = ["| Question | Requested | Executed | Status | Review | Revision |", "|---|---|---|---|---|---|"]
    for name, b in rows:
        c = b["coverage"]
        L.append(f"| {name} | {', '.join(c['requested_workflows'])} | {', '.join(c['executed_workflows'])}"
                 + (f" (inside them: {', '.join(c['also_covered'])})" if c["also_covered"] else "")
                 + f" | {c['coverage_status']} | {b['router_critic']['verdict']} | {(b.get('provenance') or {}).get('service_revision') or 'unknown'} |")
    L += ["", "| Question | Not met | Reason code | Reason | Keeps it incomplete |", "|---|---|---|---|---|"]
    for name, b in rows:
        L += [f"| {name} | {r['label']} | {r['reason_code']} | {r['reason'].rstrip('.')} | {'yes' if r['blocks_completion'] else 'no'} |" for r in b["coverage"].get("unmet_requests") or []]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ transport
def _call(url: str, payload: dict | None = None, timeout: int = 60) -> dict[str, Any]:
    headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "kairos-acceptance"}
    if os.getenv("KAIROS_API_KEY"):
        headers["X-API-Key"] = os.environ["KAIROS_API_KEY"]
    data = None if payload is None else json.dumps(payload).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read())


def ask(base: str, question: str, quarter: str, wait_s: int, poll_s: float) -> tuple[str | None, dict[str, Any]]:
    first = _call(f"{base}/ask/async", {"question": question, "quarter": quarter, "live": True})
    if first.get("result"):
        return None, first["result"]
    job, end = first["job_id"], time.monotonic() + wait_s
    while time.monotonic() < end:
        try:
            j = _call(f"{base}/jobs/{job}")
        except (urllib.error.URLError, TimeoutError):      # a dropped poll is not a failed job
            time.sleep(poll_s)
            continue
        if j["status"] == "done":
            return job, j["result"]
        if j["status"] == "error":
            raise RuntimeError(f"job {job}: {j.get('error')}")
        time.sleep(poll_s)
    raise TimeoutError(f"job {job} did not finish in {wait_s} s")


def main(argv: list[str] | None = None) -> int:
    if (sys.argv[1:] if argv is None else argv) == ["--list"]:      # the one list of what has to be asked; release.sh reads it
        print(json.dumps(list(QUESTIONS)))
        return 0
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("base", help="service URL")
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--revision")
    a.add_argument("--commit")
    a.add_argument("--only", nargs="*", choices=list(QUESTIONS))
    a.add_argument("--quarter", default=f"{datetime.now().year}Q{(datetime.now().month - 1) // 3 + 1}")
    a.add_argument("--wait", type=int, default=3600, help="seconds to wait for one job")
    a.add_argument("--poll", type=float, default=3.0)
    o = a.parse_args(argv)
    if o.out.exists() and any(o.out.iterdir()):
        a.error(f"{o.out} is not empty; evidence is never overwritten")
    o.out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"questions_file": "engine/tests/live_questions.py", "quarter": o.quarter, "live": True,
                                "expected_revision": o.revision, "expected_commit": o.commit, "started_at": now(), "runs": []}
    ok, answered = True, []
    for name in o.only or QUESTIONS:
        q, run = QUESTIONS[name], {"id": name, "started_at": now()}
        try:
            job, body = ask(o.base.rstrip("/"), q, o.quarter, o.wait, o.poll)
            raw = json.dumps(body, ensure_ascii=False, indent=1).encode()
            files = {f"{name}_question.txt": q.encode(), f"{name}_answer.json": raw, f"{name}_answer.txt": body["text"].encode()}
            for f, content in files.items():
                (o.out / f).write_bytes(content)
            p = body.get("provenance") or {}
            run |= {"job_id": job, "request_id": p.get("request_id"), "service_revision": p.get("service_revision"), "code_commit": p.get("code_commit"),
                    "generated_at": p.get("generated_at"), "coverage_status": (body.get("coverage") or {}).get("coverage_status"),
                    "sha256": {f: hashlib.sha256(c).hexdigest() for f, c in files.items()},
                    "checks": check(name, body, job, o.revision, o.commit)}
            if body.get("coverage", {}).get("unmet_requests") is not None:
                answered.append((name, body))
                (o.out / "coverage.md").write_text(coverage_table(answered), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - one failed question must not hide the others
            run |= {"error": f"{type(e).__name__}: {e}"[:300], "checks": [{"check": "an answer arrived", "passed": False, "found": None}]}
        run["finished_at"] = now()
        manifest["runs"].append(run)
        bad = [c for c in run["checks"] if not c["passed"]]
        ok &= not bad
        print(f"{name}: {len(run['checks']) - len(bad)}/{len(run['checks'])} checks passed", *(f"\n   FAILED {c['check']}: {c['found']}" for c in bad), flush=True)
        manifest |= {"finished_at": now(), "all_passed": ok}
        (o.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
