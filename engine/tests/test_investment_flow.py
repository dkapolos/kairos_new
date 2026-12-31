"""Annual real investment beside employment and hours worked, for one, several and all sectors: each sector and each pair is analysed on
its own, no sector stands for the others, and the answer says what ran.

The analysis itself is the real one (``analyze_variables``), on synthetic panels. The expected numbers are computed here in another way
(country dummies instead of demeaning, a polynomial fit for the trends). Nothing licensed is committed; the last test reads the real
EU KLEMS workbooks only where they exist (KAIROS_KLEMS_TEST_DIR), and holds aggregate estimates only."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from kairos.core import coverage as COV
from kairos.core import investment as INV
from kairos.core import var_analysis as VA
from kairos.core import workflow_plan as WP
from kairos.core.capital_labour import classify
from kairos.core.greek_text import _g, num
from kairos.core.nace import SECTIONS
from live_questions import Q1, Q1_ADAPTED, Q2, Q3, Q4
from test_capital_labour import _real_dir
from test_live_question_regressions import FOUR, world  # noqa: F401  (fixture)

ANALYZE = VA.analyze_variables
MEASURES = {"EMP": ("απασχόλησης", "investment_employment"), "H_EMP": ("ωρών εργασίας", "investment_hours")}
BOTH = "Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στον κλάδο {}."
SEVERAL = "Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στους κλάδους {}."
ALL = list(SECTIONS)
BOTH_EN = "Show the co-movement of real investment, employment and hours worked in sector {}."
NUMBERS = ("growth_correlation", "fe_loglog_elasticity", "fe_within_r2")
TRENDS = ("investment_trend", "measure_trend")


def panel(var, sector, countries=12, years=range(1995, 2022)):
    """A series of its own for each variable, sector and country, with levels that differ a lot between countries, as currencies do."""
    rng = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(f"{var}|{sector}")))
    cycle = np.random.default_rng(len(sector) + ord(sector[0])).normal(0, 0.03, (countries, len(years)))      # shared by the variables of a sector
    return pd.DataFrame([{"country": f"C{i:02d}", "year": y, "value": v} for i in range(countries)
                         for y, v in zip(years, 10.0 ** (i % 4) * 50 * np.cumprod(1.02 + cycle[i] + rng.normal(0, 0.02, len(years))))])


def trend(frame, of):
    """The growth per year of a log-linear trend."""
    return np.polyfit(frame.year, np.log(frame[of]), 1)[0]


def expected(code, sector, investment="Iq_GFCF", load=panel):
    m = load(investment, sector).merge(load(code, sector), on=["country", "year"], suffixes=("_i", "_l")).sort_values(["country", "year"])
    g = [(b[k] / a[k] - 1) for _, c in m.groupby("country") for a, b in [(c.iloc[:-1].reset_index(), c.iloc[1:].reset_index())] for k in ("value_i", "value_l")]
    p = m[(m.value_i > 0) & (m.value_l > 0)]
    d, y, x = pd.get_dummies(p.country).to_numpy(float), np.log(p.value_i.to_numpy()), np.log(p.value_l.to_numpy())

    def rest(z):
        return y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    full = np.column_stack([x, d])
    t = [(trend(c, "value_i"), trend(c, "value_l")) for _, c in p[p.year.between(2000, 2019)].groupby("country") if len(c) >= 10]
    return {"sector": sector, "investment_trend": round(np.median([a for a, _ in t]), 5), "measure_trend": round(np.median([b for _, b in t]), 5),
            "n_countries_trend": len(t), "n_loglog": len(p), "growth_correlation": round(np.corrcoef(pd.concat(g[::2]), pd.concat(g[1::2]))[0, 1], 3), "fe_loglog_elasticity": round(np.linalg.lstsq(full, y, rcond=None)[0][0], 3),
            "fe_within_r2": round(1 - rest(full) @ rest(full) / (rest(d) @ rest(d)), 3), "n_obs": len(m), "n_countries": m.country.nunique(), "years": f"{m.year.min()}-{m.year.max()}"}


@pytest.fixture
def flow(world, monkeypatch):  # noqa: F811
    """The application of ``world`` with the real variable analysis; .calls lists its inputs and .read the series it read. ``.gone`` removes
    series, or a series of one sector, as a workbook without them."""
    world.calls, world.gone, world.read = [], set(), set()

    def analyze(codes, sector="C"):
        world.ran.append(("variable_analysis", sector))
        world.calls.append((tuple(codes), sector))
        return ANALYZE(codes, sector)
    monkeypatch.setattr(VA, "analyze_variables", analyze)

    def load(var, sector="C"):
        world.read.add((var, sector))
        return None if {var, (var, sector)} & world.gone else panel(var, sector)
    monkeypatch.setattr(VA, "load_variable", load)
    return world


def growth(sector, investment="Iq_GFCF"):
    """The trend of the investment volume alone: the median of the countries, the lowest and the highest one."""
    m = panel(investment, sector)
    t = {c: trend(g, "value") for c, g in m[m.year.between(2000, 2019)].groupby("country")}
    lo, hi = min(t, key=t.get), max(t, key=t.get)
    return {"sector": sector, "investment_trend": round(np.median(list(t.values())), 5), "n_countries_trend": len(t), "lowest": lo, "lowest_trend": round(t[lo], 5), "highest": hi, "highest_trend": round(t[hi], 5)}


def rows(b):
    return {r["requested_output"]: r for r in b["coverage"]["request_plan"]}


def codes(b):
    return {r["item"]: r["reason_code"] for r in b["coverage"]["unmet_requests"]}


def outcome(b):
    return b["coverage"]["coverage_status"], (b["router_critic"] or {}).get("verdict")


def consistent(b):
    return COV.narrative_conflicts(b["coverage"], b["text"]) == [] and COV.violations(b["coverage"], b["router_critic"]["verdict"]) == [] and not (b.get("qa") or {}).get("coverage_conflicts")


def section(b, workflow="variable_analysis"):
    return next(s for s in b["sections"] if s["workflow"] == workflow)


def flow_text(b):
    return next((s["text"] for s in b.get("sections") or [] if s["workflow"] == "variable_analysis"), b["text"])


def bullets(b):
    return [ln for ln in flow_text(b).split("\n") if ln.startswith("• ") and "πραγματικές επενδύσεις" in ln + ln.replace("real investment", "πραγματικές επενδύσεις")]


def pairs(sectors, measures=("EMP", "H_EMP")):
    return [(("Iq_GFCF", m), s) for s in sectors for m in measures]


# ------------------------------------------------------------------ one sector: it runs, on the right variables, and the answer holds its numbers
@pytest.mark.parametrize("code", MEASURES)
@pytest.mark.parametrize("sector", FOUR)
def test_each_sector_and_pair_is_computed_and_shown(flow, sector, code):
    word, output = MEASURES[code]
    b = flow.ask(f"Δείξε τις κοινές κινήσεις ετήσιων πραγματικών επενδύσεων και {word} στον κλάδο {sector}.")
    c, row, want = b["coverage"], rows(b)[output], expected(code, sector)
    assert flow.calls == [(("Iq_GFCF", code), sector)], "one analysis, of the investment volume, on the sector of the question"
    assert c["requested_workflows"] == c["executed_workflows"] == ["capital_labour", "variable_analysis"] and c["analyzed_sectors"] == [sector]
    assert outcome(b) == ("complete", "sound") and c["unmet_requests"] == c["not_executed"] == [] and "UNSUPPORTED_METHOD" not in json.dumps(b)
    # the record, the table and the words hold the same numbers, and they are the right ones
    assert row["result"] == want and row["executed"] and row["narrative_disclosed"] and row["unmet_reason"] is None
    assert (row["required_capability"], row["supporting_workflow"]) == ("variable_analysis", "variable_analysis")
    s = section(b)
    assert row["output_location"]["section"] == "Οικονομετρική ανάλυση μεταβλητών" and f"## Οικονομετρική ανάλυση μεταβλητών\n{s['text']}" in b["text"]
    shown = [dict(zip(s["table"]["columns"], r)) for r in s["table"]["rows"]]
    assert [{k: v for k, v in r.items() if k != "name"} for r in shown] == [{"pair": row["label"], **want}]
    line = next(ln for ln in s["text"].split("\n") if ln.startswith("• "))
    assert all(num(want[k]) in line for k in NUMBERS) and all(_g(want[k]) in line for k in TRENDS) and f"n={want['n_obs']}, {want['n_countries']} χώρες" in line
    assert b["investment_flows"]["results"] == [{"output": output, "measure": code, **want}] and b["investment_flows"]["status"] == "complete" and b["sector"] is None
    assert set(rows(b)) == {"capital_labour", output}, "the pair that was not asked for is not listed"
    assert consistent(b)


@pytest.mark.parametrize("q,start,words", [
    (BOTH, "Ετήσιες πραγματικές επενδύσεις στον κλάδο F (Κατασκευές), EU KLEMS.", ("όχι το απόθεμα κεφαλαίου", "πραγματικές επενδύσεις και ώρες εργασίας", "Δεν δίνονται συσχέτιση επιπέδων, έλεγχος Granger και κοινή ευρωπαϊκή τάση", "όχι αιτία, υποκατάσταση")),
    (BOTH_EN, "Annual real investment in sector F — Construction, EU KLEMS.", ("not the capital stock", "real investment and hours worked", "correlation of levels, the Granger test and a common European trend are not given", "not a cause, substitution"))], ids=("el", "en"))
def test_both_pairs_of_one_question_are_answered_in_its_language(flow, q, start, words):
    b = flow.ask(q.format("F"))
    assert flow.calls == [(("Iq_GFCF", v), "F") for v in MEASURES] and outcome(b) == ("complete", "sound") and consistent(b)
    s = section(b)["text"]
    assert s.startswith(start) and all(w in s for w in words) and len([ln for ln in s.split("\n") if ln.startswith("• ")]) == 2
    assert {o: rows(b)[o]["result"] for _, o in MEASURES.values()} == {MEASURES[v][1]: expected(v, "F") for v in MEASURES}
    # what the analysis also returns, and cannot be read across currencies, is not in the answer
    assert "level_correlation" not in json.dumps(section(b)) and not {"chat_explain", "skill_translate"} & set(flow.llm.chat_agents)


def test_the_two_workflows_run_and_neither_stands_in_for_the_other(flow):
    b, stock = flow.ask(BOTH.format("F")), flow.ask("Δείξε τις κοινές κινήσεις κεφαλαίου, απασχόλησης και ωρών εργασίας στον κλάδο F.")
    assert stock["coverage"]["executed_workflows"] == ["capital_labour"] and len(flow.calls) == 2, "without annual investment in the question nothing is added"
    assert "Το κεφάλαιο είναι το πραγματικό απόθεμα, όχι η ροή των επενδύσεων." in section(b, "capital_labour")["text"]
    assert section(b, "capital_labour")["text"].strip() in stock["text"] and b["coverage"]["substitutions"] == []


@pytest.mark.parametrize("q", ["Ποια είναι η συσχέτιση ετήσιων πραγματικών επενδύσεων και απασχόλησης στον κλάδο F;", "What is the correlation of real investment and employment in sector F?",
                               "Πώς κινήθηκαν οι πραγματικές επενδύσεις και η απασχόληση στις κατασκευές;", "How did annual real investment and jobs move in construction?"])
def test_other_wordings_of_the_request_reach_the_same_analysis(flow, q):
    b = flow.ask(q)
    assert flow.calls == [(("Iq_GFCF", "EMP"), "F")] and outcome(b) == ("complete", "sound") and rows(b)["investment_employment"]["result"] == expected("EMP", "F") and consistent(b)


def test_without_a_word_for_capital_or_correlation_the_choice_is_not_left_to_a_model(flow):
    flow.llm.route_to = "showcase"
    b = flow.ask("Πώς εξελίχθηκαν οι πραγματικές επενδύσεις και οι θέσεις εργασίας στον κλάδο F;")
    assert b["skill_id"] == "variable_analysis" and flow.calls == [(("Iq_GFCF", "EMP"), "F")] and "router" not in flow.llm.json_agents
    r = rows(b)["investment_employment"]
    assert r["result"] == expected("EMP", "F") and r["output_location"]["section"] is None and r["narrative_disclosed"] and outcome(b) == ("complete", "sound") and consistent(b)


def test_beside_a_workflow_that_is_not_about_capital_it_is_not_dropped(flow):
    b = flow.ask("Δώσε την ανθεκτικότητα του κλάδου F και τις ετήσιες πραγματικές επενδύσεις του.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "variable_analysis"] and flow.calls == [] and outcome(b) == ("complete", "sound") and consistent(b)
    assert flow.read == {("Iq_GFCF", "F")} and rows(b)["investment_growth"]["result"] == growth("F")


def test_with_a_third_workflow_and_in_a_general_request_it_runs_too(flow):
    b = flow.ask("Για τον κλάδο F δείξε την ανθεκτικότητα και τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"] and outcome(b) == ("complete", "sound") and consistent(b)
    b = flow.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F και τις κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης.")
    r = rows(b)
    assert "variable_analysis" in b["coverage"]["executed_workflows"] and "investment_flows" not in codes(b) and consistent(b)
    assert r["investment_employment"]["result"] == expected("EMP", "F") and r["variable_pair"]["result"]["pair"] == "VA_Q vs I_RD", "the pair of the showcase is another one"


def test_the_asset_that_the_question_names_is_the_one_analysed(flow):
    b = flow.ask("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων σε λογισμικό και απασχόλησης στον κλάδο M.")
    assert flow.calls == [(("Iq_Soft_DB", "EMP"), "M")] and rows(b)["investment_employment"]["result"] == expected("EMP", "M", "Iq_Soft_DB")
    assert section(b)["text"].startswith("Ετήσιες πραγματικές επενδύσεις σε λογισμικό και βάσεις δεδομένων στον κλάδο M")


def test_real_investment_on_its_own_is_the_growth_of_the_volume_in_each_country(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.")
    assert flow.calls == [] and flow.read == {("Iq_GFCF", "F")} and b["skill_id"] == "variable_analysis" and outcome(b) == ("complete", "sound") and consistent(b)
    want = growth("F")
    assert rows(b)["investment_growth"]["result"] == want and _g(want["investment_trend"]) in b["text"] and "Δεν δίνεται κοινή ευρωπαϊκή τάση" in b["text"]
    assert b["table"]["columns"] == ["country", "investment_trend"] and len(b["table"]["rows"]) == 12 and "συσχέτιση" not in b["text"].lower()
    by_country = [r[1] for r in b["table"]["rows"]]
    assert by_country == sorted(by_country, reverse=True) and round(float(np.median(by_country)), 4) == round(want["investment_trend"], 4)
    flow.read.clear()
    flow.ask("Ανάλυσε τις επενδύσεις στον κλάδο F.")
    assert flow.calls == [(("I_GFCF",), "F")], "without 'real' the series, and its analysis, are the ones they were"


def test_a_request_by_code_runs_in_every_sector_too_and_for_one_sector_stays_what_it_was(flow):
    b = flow.ask("Compute the regression of Iq_GFCF on EMP in sectors F and M")
    assert flow.calls == pairs("FM", ("EMP",)) and outcome(b) == ("complete", "sound") and consistent(b) and "level_correlation" not in json.dumps(b)
    assert {k: v["result"] for k, v in rows(b).items()} == {f"investment_employment [{s}]": expected("EMP", s) for s in "FM"}
    flow.calls.clear()
    flow.llm.route_to = "variable_analysis"
    b = flow.ask("Compute the regression of Iq_GFCF on EMP in sector F")
    assert len(flow.calls) == 1 and flow.calls[0][1] == "F" and "investment_flows" not in b and "Granger" in b["text"]


def test_another_variable_that_the_question_names_is_paired_too(flow):
    b = flow.ask("Ποια είναι η σχέση της πραγματικής προστιθέμενης αξίας με τις πραγματικές επενδύσεις στους κλάδους F και M;")
    assert flow.calls == [(("VA_Q", "Iq_GFCF"), s) for s in "FM"] and outcome(b) == ("complete", "sound") and consistent(b)
    assert "κλάδος M" in b["text"] and "πραγματική προστιθέμενη αξία και πραγματικές επενδύσεις" in b["text"]


# ------------------------------------------------------------------ what is not said is asked
def test_without_a_sector_the_answer_asks_for_it_and_then_runs_the_whole_request(flow):
    first = flow.ask("Πώς κινήθηκαν οι πραγματικές επενδύσεις και οι ώρες εργασίας;")
    assert first["needs_clarification"] and first["slot"] == "sector" and flow.ran == [] and outcome(first)[0] == "clarification_required"
    assert set(codes(first).values()) == {"CLARIFICATION_REQUIRED"}
    b = flow.ask("κλάδος F", session=first["session"])
    assert flow.calls == [(("Iq_GFCF", "H_EMP"), "F")] and b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"]
    assert outcome(b) == ("complete", "sound") and rows(b)["investment_hours"]["result"] == expected("H_EMP", "F")


@pytest.mark.parametrize("q", ["Σύγκρινε τις πραγματικές επενδύσεις στους κλάδους Α και Ε.", "Compare real investment and employment in sectors C1 and F."], ids=("greek-letters", "half-a-code"))
def test_sectors_that_cannot_be_read_are_asked_and_do_not_become_all(flow, q):
    b = flow.ask(q)
    assert b["needs_clarification"] and b["slot"] == "sector" and flow.ran == [] and flow.read == set()


def test_the_users_answer_about_the_sector_is_the_one_used(flow):
    first = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις.")
    assert first["needs_clarification"] and first["slot"] == "sector" and flow.read == set()
    b = flow.ask("κλάδος M", session=first["session"])
    assert flow.read == {("Iq_GFCF", "M")} and outcome(b) == ("complete", "sound") and rows(b)["investment_growth"]["result"] == growth("M")


@pytest.mark.parametrize("reply,sectors", [("F και M", ["F", "M"]), ("κατασκευές και τουρισμός", ["F", "I"]), ("όλους τους κλάδους", ALL), ("all", ALL), ("όλους εκτός από F", [s for s in ALL if s != "F"])])
def test_an_answer_that_names_several_sectors_runs_every_one_of_them(flow, reply, sectors):
    first = flow.ask("Πώς κινήθηκαν οι πραγματικές επενδύσεις και οι ώρες εργασίας;")
    b = flow.ask(reply, session=first["session"])
    assert flow.calls == pairs(sectors, ("H_EMP",)) and b["coverage"]["analyzed_sectors"] == b["coverage"]["requested_sectors"] == sectors
    assert b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"] and outcome(b) == ("complete", "sound") and consistent(b) and b["sector"] is None


def test_an_answer_with_a_code_that_is_not_supported_runs_nothing(flow):
    first = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις.")
    assert flow.ask("F, M και X99", session=first["session"])["needs_clarification"] and flow.read == set()


def test_a_sector_understood_from_a_word_can_be_changed_to_several(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στις κατασκευές.")
    assert b["coverage"]["analyzed_sectors"] == ["F"] and "γράψε «αλλαγή»" in b["text"]
    again = flow.ask("αλλαγή", session=b["session"])
    b = flow.ask("C και M", session=again["session"])
    assert b["coverage"]["analyzed_sectors"] == ["C", "M"] and outcome(b) == ("complete", "sound") and consistent(b)


def test_the_answer_to_the_question_about_the_sector_of_another_workflow_is_read_as_before():
    assert INV.with_reply("Ποια είναι η πρόβλεψη ανάπτυξης;", "F και M") is None and INV.with_reply("Ανάλυσε τις πραγματικές επενδύσεις.", "F") is None


@pytest.mark.parametrize("q", ["Κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης στους κλάδους F και X99.", "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στους κλάδους F και X99."])
def test_a_code_that_is_not_supported_is_asked_about_and_not_left_out(flow, q):
    b = flow.ask(q)
    assert "Δεν αντιστοιχίζεται σε υποστηριζόμενο κωδικό κλάδου: X99. Αναγνώρισα: F." in b["text"]
    assert b["needs_clarification"] and b["slot"] == "sector_codes" and flow.ran == [] and flow.read == set() and outcome(b)[0] == "clarification_required"


@pytest.mark.parametrize("q,words", [("Πώς κινήθηκαν οι πραγματικές επενδύσεις και η εργασία στον κλάδο F;", ("την απασχόληση (άτομα), τις ώρες εργασίας ή και τα δύο;", "Στείλε ξανά την ερώτηση με το μέγεθος, π.χ.")),
                                     ("How did real investment and labour move?", ("employment (persons), hours worked, or both?", "with the measure and the sector, e.g.")),
                                     ("Κοινές κινήσεις πραγματικών επενδύσεων και εργασίας σε όλους τους κλάδους.", ("την απασχόληση (άτομα), τις ώρες εργασίας ή και τα δύο;",))], ids=("el", "en-no-sector", "all"))
def test_without_a_measure_of_labour_the_answer_asks_which_and_picks_none(flow, q, words):
    b = flow.ask(q)
    assert b["needs_clarification"] and b["slot"] == "variables" and flow.ran == [] and all(w in b["text"] for w in words)
    assert outcome(b)[0] == "clarification_required" and set(codes(b).values()) == {"CLARIFICATION_REQUIRED"} and "UNSUPPORTED_METHOD" not in json.dumps(b)
    again = flow.ask(BOTH.format("F"), session=b["session"])                    # the question sent again is a new one
    assert outcome(again) == ("complete", "sound") and len(flow.calls) == 2


def test_a_kind_of_asset_without_a_series_of_its_own_is_asked_and_not_replaced_by_the_total(flow):
    b = flow.ask("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων σε ΤΠΕ και απασχόλησης στον κλάδο M.")
    assert b["slot"] == "variables" and flow.ran == [] and "δεν υπάρχει μία σειρά" in b["text"] and "λογισμικό και βάσεις δεδομένων" in b["text"]


def test_in_a_general_request_the_missing_measure_is_named_and_the_rest_runs(flow):
    b = flow.ask("Εκτέλεσε όλα τα διαθέσιμα workflows για τον κλάδο F και τις κοινές κινήσεις πραγματικών επενδύσεων και εργασίας.")
    assert codes(b)["investment_flows"] == "CLARIFICATION_REQUIRED" and flow.calls == [] and "capital_labour" in b["coverage"]["executed_workflows"] and consistent(b)


# ------------------------------------------------------------------ a failure is a failure, not a limit
def test_a_pair_without_data_is_missing_data_and_the_other_pair_stays(flow):
    flow.gone = {"H_EMP"}
    b = flow.ask(BOTH.format("F"))
    r, gone = rows(b), "variable_analysis [investment_hours]"
    assert b["investment_flows"]["status"] == "partial" and b["investment_flows"]["results"][1]["error"]
    assert codes(b) == {gone: "MISSING_DATA"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)
    assert r["investment_employment"]["result"] == expected("EMP", "F") and (r[gone]["executed"], r[gone]["result"], r[gone]["output_location"]) == (False, None, None)
    assert "ώρες εργασίας" not in section(b)["text"] and "• πραγματικές επενδύσεις και ώρες εργασίας (έλλειψη δεδομένων): " in b["text"]


@pytest.mark.parametrize("why,code", [("data", "MISSING_DATA"), ("crash", "EXECUTION_ERROR")])
def test_when_the_chosen_workflow_gives_nothing_it_is_listed_with_that_reason(flow, monkeypatch, why, code):
    if why == "data":
        flow.gone = {"Iq_GFCF"}
    else:
        monkeypatch.setattr(VA, "analyze_variables", lambda *a, **k: (_ for _ in ()).throw(ValueError("singular matrix at /srv/x")))
    b = flow.ask(BOTH.format("F"))
    assert codes(b) == {"variable_analysis": code} and outcome(b) == ("incomplete_execution", "incomplete") and b["coverage"]["executed_workflows"] == ["capital_labour"]
    gone = b["coverage"]["not_executed"][0]
    assert gone["supported"] and rows(b)["variable_analysis"]["executed"] is False and "/srv/" not in json.dumps(b) and consistent(b)


def test_if_the_routing_ever_leaves_it_out_that_is_a_routing_error(flow):
    """The state before this change: capital_labour alone answered a question about one sector."""
    part = {"skill_id": "capital_labour", "sectors_used": ["F"], "state": {}, "capital_labour": {"requested_sectors": ["F"], "sectors": [{"sector": "F"}]}}
    c = COV.build(BOTH.format("F"), part, True)
    assert "investment_flows" not in COV.REASONS and COV.is_supported("investment_flows")
    assert {m["workflow"]: m["reason_code"] for m in c["not_executed"]}["investment_flows"] == "ROUTING_ERROR" and c["coverage_status"] == "incomplete_execution"


def test_a_pair_that_the_text_does_not_show_lowers_the_status(flow, monkeypatch):
    text = INV.text
    monkeypatch.setattr(INV, "text", lambda va, el: re.sub(r"• πραγματικές επενδύσεις και ώρες[^\n]*\n", "", text(va, el)))
    b = flow.ask(BOTH.format("F"))
    assert codes(b) == {"investment_hours": "EXECUTION_ERROR"} and outcome(b) == ("incomplete_execution", "incomplete")


# ------------------------------------------------------------------ several sectors: each one, and each pair, on its own
def test_question_4_word_for_word_runs_every_sector_and_pair(flow):
    b = flow.ask(Q4)
    c, r = b["coverage"], rows(b)
    assert flow.calls == pairs(FOUR) and c["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"] and c["analyzed_sectors"] == FOUR
    for s, code in ((s, code) for s in FOUR for code in MEASURES):
        row = r[f"{MEASURES[code][1]} [{s}]"]
        assert row["result"] == expected(code, s) and row["executed"] and row["narrative_disclosed"] and row["supporting_workflow"] == "variable_analysis"
        assert row["label"].endswith(f"κλάδος {s}")
    assert len({json.dumps({k: v for k, v in x["result"].items() if k != "sector"}, sort_keys=True) for k, x in r.items() if k.startswith("investment_")}) == 8, "eight different results"
    # only the checks that the application does not have are left, and they keep their reason
    assert codes(b) == {k: "UNSUPPORTED_METHOD" for k in ("hc3_standard_errors", "leave_one_out", "bootstrap_checks")} and "investment_flows" not in r
    assert outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and consistent(b)


SETS = [(SEVERAL.format("F και M"), "FM"), (SEVERAL.format("M, F, C10-C12 και R-S"), ["M", "F", "C10-C12", "R-S"]), ("Real investment, employment and hours worked in sectors C, F and M", "CFM"),
        (SEVERAL.replace("τους κλάδους", "ον κλάδο").format("C και στις κατασκευές"), "CF"), (SEVERAL.replace("τους κλάδους", "").replace("σ {}", "{}").format("στις κατασκευές και στη μεταποίηση"), "FC"),
        ("Compare real investment, employment and hours worked in construction and manufacturing", "FC"), ("Real investment, employment and hours worked: tourism versus construction", "IF"),
        (SEVERAL.format("C έως F"), "CDEF"), ("Real investment, employment and hours worked, sectors A to C and M", "ABCM")]


@pytest.mark.parametrize("q,sectors", SETS, ids=["two", "four-in-their-order", "en-codes", "code-and-word", "greek-words", "en-words", "versus", "range-el", "range-en"])
def test_every_sector_that_is_named_is_analysed_and_not_only_the_first(flow, q, sectors):
    b = flow.ask(q)
    c, got = b["coverage"], {x["sector"] for x in b["investment_flows"]["results"]}
    assert flow.calls == pairs(sectors) and got == set(sectors) and c["requested_sectors"] == c["analyzed_sectors"] == list(sectors) and c["added_sectors"] == c["missing_sectors"] == []
    assert {k: v["result"] for k, v in rows(b).items() if k.startswith("investment_")} == {f"{MEASURES[m][1]} [{s}]": expected(m, s) for s in sectors for m in MEASURES}
    assert len(bullets(b)) == 2 * len(sectors) and b["sector"] is None and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("q,sectors", [
    ("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε όλους τους κλάδους.", ALL), ("Real investment, employment and hours worked across all sectors", ALL),
    ("Πραγματικές επενδύσεις, απασχόληση και ώρες εργασίας ανά κλάδο", ALL), ("Real investment, employment and hours worked per industry", ALL),
    ("Σε ποιους κλάδους αυξήθηκαν οι πραγματικές επενδύσεις ενώ μειώθηκαν η απασχόληση και οι ώρες εργασίας;", ALL),
    ("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε όλους τους κλάδους εκτός από τις κατασκευές.", [s for s in ALL if s != "F"]),
    ("Real investment, employment and hours worked in all sectors except F and M", [s for s in ALL if s not in "FM"])], ids=("all", "all-en", "by-sector", "per-industry", "which", "without-a-word", "without-codes"))
def test_all_sectors_means_every_one_of_them(flow, q, sectors):
    b = flow.ask(q)
    c = b["coverage"]
    assert flow.calls == pairs(sectors) and c["analyzed_sectors"] == sectors and c["missing_sectors"] == [] and outcome(b) == ("complete", "sound") and consistent(b)
    assert [(x["sector"], x["measure"]) for x in b["investment_flows"]["results"]] == [(s, m) for s in sectors for m in MEASURES] and len(bullets(b)) == 2 * len(sectors)
    assert all(rows(b)[f"{MEASURES[m][1]} [{s}]"]["result"] == expected(m, s) for s in sectors for m in MEASURES)


def test_the_direction_of_the_trends_names_the_sectors_of_the_computed_medians(flow):
    b = flow.ask("In which sectors did real investment rise while employment fell?")
    by = {}
    for s in ALL:
        e = expected("EMP", s)
        by.setdefault(classify(e["investment_trend"], e["measure_trend"]), []).append(s)
    line = next(ln for ln in flow_text(b).split("\n") if ln.startswith("Direction of the trend growth of investment and employment"))
    assert len(by) == line.count("(") and all(f"({', '.join(v)})" in line for v in by.values())


def test_investment_alone_is_compared_across_the_sectors_without_one_european_trend(flow):
    b = flow.ask("Compare annual real investment in all sectors.")
    assert flow.read == {("Iq_GFCF", s) for s in ALL} and flow.calls == [] and outcome(b) == ("complete", "sound") and consistent(b)
    assert {k: v["result"] for k, v in rows(b).items()} == {f"investment_growth [{s}]": growth(s) for s in ALL}
    assert "A common European trend is not given, because investment is in national currency." in b["text"] and [r[0] for r in b["table"]["rows"]] == ALL


@pytest.mark.parametrize("q", ["Real investment and employment in construction after the energy crisis", "Real investment in research and employment in construction",
                               "Real investment and employment in the construction industry", "Real investment and employment in sector F and food prices"])
def test_a_word_that_names_something_else_adds_no_sector(q):
    assert INV.requested(q) == ["F"]


@pytest.mark.parametrize("q", [Q4, BOTH.format("F"), SEVERAL.format("F και M"), "Compare annual real investment in all sectors.", "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.",
                               "Ποια είναι η συσχέτιση πραγματικών επενδύσεων και απασχόλησης στους κλάδους F και M;"])
def test_no_number_of_the_answer_is_a_mean_or_a_correlation_of_national_currencies(flow, q):
    b = flow.ask(q)
    assert not re.search(r"level_correlation|granger_p|eu_trend|eu mean|mean of \d+ countries", json.dumps(b, ensure_ascii=False), re.I)
    levels = [s for ln in flow_text(b).split("\n") for s in re.split(r"(?<=\.)\s", ln) if re.search(r"επιπέδων|Granger|ευρωπαϊκή τάση|European trend|of levels", s)]
    assert len(levels) == 1 and re.search(r"^Δεν δίν|not given", levels[0]), "they are only named as not given"


# ------------------------------------------------------------------ the sectors of the API's own fields
@pytest.mark.parametrize("fields,sectors", [({"sectors": ["M", "F", "C10-C12"]}, ["M", "F", "C10-C12"]), ({"all_sectors": True}, ALL)])
def test_the_all_sectors_mode_runs_the_investment_beside_the_workflow_it_names(flow, fields, sectors):
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας", **fields)
    assert flow.calls == pairs(sectors) and b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"] and b["coverage"]["analyzed_sectors"] == sectors
    assert b["investment_flows"]["completed_sectors"] == sectors and outcome(b) == ("complete", "sound") and consistent(b)


def test_the_all_sectors_mode_without_investment_in_the_question_is_what_it_was(flow):
    b = flow.ask("Κοινές κινήσεις κεφαλαίου και απασχόλησης", sectors=["M", "F"])
    assert b["skill_id"] == "capital_labour" and flow.calls == [] and "investment_flows" not in b and b["sectors"] == ["M", "F"]


def test_the_sector_field_is_used_when_the_question_names_none(flow):
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας", sector="F")
    assert flow.calls == pairs("F") and b["coverage"]["analyzed_sectors"] == ["F"] and outcome(b) == ("complete", "sound") and consistent(b)


# ------------------------------------------------------------------ one sector or pair that fails never hides, and never stops the others
def test_a_sector_without_data_is_listed_and_the_others_are_reported(flow):
    flow.gone = {("Iq_GFCF", "M")}
    b = flow.ask(SEVERAL.format("F, M και C"))
    f = b["investment_flows"]
    assert (f["status"], f["completed_sectors"], [x["sector"] for x in f["failed_sectors"]]) == ("partial", ["F", "C"], ["M"]) and flow.calls == pairs("FMC")
    assert codes(b) == {"variable_analysis [M]": "MISSING_DATA"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)
    r = rows(b)
    assert (r["variable_analysis [M]"]["executed"], r["variable_analysis [M]"]["result"]) == (False, None) and r["investment_hours [C]"]["result"] == expected("H_EMP", "C")
    assert "κλάδος M" not in "".join(bullets(b)) and "• πραγματικές επενδύσεις, κλάδος M (έλλειψη δεδομένων): " in b["text"]


def test_one_pair_of_one_sector_that_breaks_is_an_execution_error_of_that_pair_only(flow, monkeypatch):
    real = VA.analyze_variables
    monkeypatch.setattr(VA, "analyze_variables", lambda c, sector="C": real(c, sector) if (c[1], sector) != ("H_EMP", "F") else (_ for _ in ()).throw(ValueError("singular matrix at /srv/x")))
    b = flow.ask(SEVERAL.format("F και M"))
    assert codes(b) == {"variable_analysis [F, investment_hours]": "EXECUTION_ERROR"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b) and "/srv/" not in json.dumps(b)
    assert {k for k, v in rows(b).items() if v["executed"] and k.startswith("investment_")} == {"investment_employment [F]", "investment_employment [M]", "investment_hours [M]"}


def test_an_analysis_without_any_estimate_is_missing_data_and_not_a_result(flow, monkeypatch):
    load = VA.load_variable
    monkeypatch.setattr(VA, "load_variable", lambda v, sector="C": load(v, sector).assign(value=0.0) if (v, sector) == ("H_EMP", "M") else load(v, sector))
    b = flow.ask(SEVERAL.format("F και M"))
    assert codes(b) == {"variable_analysis [M, investment_hours]": "MISSING_DATA"} and "too few positive observations" in b["text"] and consistent(b)


def test_when_every_sector_fails_the_workflow_did_not_run(flow):
    flow.gone = {"Iq_GFCF"}
    b = flow.ask(SEVERAL.format("F και M"))
    assert codes(b) == {"variable_analysis": "MISSING_DATA"} and b["coverage"]["executed_workflows"] == ["capital_labour"] and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)


def test_a_cancelled_run_stops_between_sectors(flow):
    from kairos.core.cancel import JobCancelled
    seen = []

    def on_progress(done, total, what):
        seen.append((done, total, what))
        if done == 1:
            raise JobCancelled("stopped")
    with pytest.raises(JobCancelled):
        INV.run("Iq_GFCF", ["EMP"], ["F", "M", "C"], on_progress)
    assert seen == [(0, 3, "sector F"), (1, 3, "sector M")] and flow.calls == pairs("F", ("EMP",))


def test_a_sector_that_the_text_does_not_show_lowers_the_status(flow, monkeypatch):
    text = INV.text
    monkeypatch.setattr(INV, "text", lambda va, el: re.sub(r"• κλάδος M[^\n]*απασχόληση[^\n]*\n", "", text(va, el)))
    b = flow.ask(SEVERAL.format("F και M"))
    assert codes(b) == {"investment_employment [M]": "EXECUTION_ERROR"} and outcome(b) == ("incomplete_execution", "incomplete")


def test_beside_resilience_every_sector_of_the_investment_runs_too(flow):
    b = flow.ask("Δώσε την ανθεκτικότητα και τις ετήσιες πραγματικές επενδύσεις στους κλάδους F και M.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "variable_analysis"] and flow.read == {("Iq_GFCF", "F"), ("Iq_GFCF", "M")} and codes(b) == {}
    assert {k: rows(b)[k]["result"] for k in ("investment_growth [F]", "investment_growth [M]")} == {f"investment_growth [{s}]": growth(s) for s in "FM"} and outcome(b) == ("complete", "sound") and consistent(b)


# ------------------------------------------------------------------ nothing else is routed differently
@pytest.mark.parametrize("q,run", [
    (Q1, [*WP.COMBINABLE, *WP.GENERAL]), (Q1_ADAPTED, [*WP.COMBINABLE, *WP.GENERAL]), (Q2, None), (Q3, None), (Q4, ["resilience_all", "capital_labour", "variable_analysis"]),
    ("Δείξε τις κοινές κινήσεις κεφαλαίου και απασχόλησης στον κλάδο F", None), ("Compute the regression of VA_Q on COMP in sector M", None),
    ("Κοινές κινήσεις κεφαλαίου και απασχόλησης στον κλάδο F. Μην χρησιμοποιήσεις πραγματικές επενδύσεις.", None)])
def test_the_plan_of_every_other_question_is_what_it_was(q, run):
    plan = WP.make_plan(q)
    assert (plan and plan["run"]) == run


# ------------------------------------------------------------------ the real workbooks, read only
REAL = {  # sector, measure: growth correlation, elasticity within countries, R², observations, those of the elasticity, countries, the two trends.
    # Recomputed outside the application
    ("C10-C12", "EMP"): (0.004, -0.337, 0.016, 513, 513, 19, 0.01049, -0.00442), ("C10-C12", "H_EMP"): (0.025, -0.346, 0.021, 498, 498, 19, 0.01049, -0.00573),
    ("R-S", "EMP"): (0.037, 1.136, 0.187, 725, 725, 27, 0.01605, 0.0177), ("R-S", "H_EMP"): (0.063, 1.251, 0.167, 725, 725, 27, 0.01605, 0.01245),
    ("M", "EMP"): (0.044, 1.228, 0.488, 725, 725, 27, 0.0368, 0.02803), ("M", "H_EMP"): (0.073, 1.345, 0.478, 725, 725, 27, 0.0368, 0.02359),
    ("F", "EMP"): (0.144, 1.947, 0.452, 752, 751, 28, 0.02068, 0.00182), ("F", "H_EMP"): (0.166, 1.86, 0.438, 752, 751, 28, 0.02068, -0.00158)}


@pytest.mark.skipif(_real_dir() is None, reason="EU KLEMS workbooks not available (set KAIROS_KLEMS_TEST_DIR)")
def test_the_pairs_on_the_real_workbooks(monkeypatch):
    from kairos.core.config import CFG
    from kairos.data import variables
    monkeypatch.setattr(CFG, "data_dir", _real_dir())
    variables._workbook.cache_clear()
    try:
        va = INV.run("Iq_GFCF", list(MEASURES), FOUR)
        got = {(r["sector"], r["measure"]): tuple(r[k] for k in (*NUMBERS, "n_obs", "n_loglog", "n_countries", *TRENDS)) for r in va["analyses"]}
        every = INV.run("Iq_GFCF", list(MEASURES), ALL)
    finally:
        variables._workbook.cache_clear()
    assert got == REAL and va["status"] == "complete"
    assert every["status"] == "complete" and every["completed_sectors"] == ALL and not any("error" in r for r in every["analyses"]) and len(every["analyses"]) == 38
