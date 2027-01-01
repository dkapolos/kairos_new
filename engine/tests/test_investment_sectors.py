"""Annual real investment beside employment and hours worked, for several and all sectors: each sector and each pair is a cell of its own,
computed by the analysis of one sector, and no cell stands for another one or disappears.

Synthetic panels and expected numbers as in tests/test_investment_flow.py, which holds the questions about one sector. The last test reads
the real EU KLEMS workbooks where they exist (KAIROS_KLEMS_TEST_DIR), read only."""
import itertools
import json
import re

import numpy as np
import pytest

from kairos.core import coverage as COV
from kairos.core import investment as INV
from kairos.core import var_analysis as VA
from kairos.core.greek_text import _g, num
from kairos.core.nace import SECTIONS
from kairos.core.sector_request import parse_constraints
from live_questions import Q4
from test_capital_labour import _real_dir
from test_investment_flow import ANALYZE, BOTH, MEASURES, NUMBERS, REAL, codes, consistent, expected, outcome, panel, rows, section
from test_investment_flow import flow as one_sector  # noqa: F401  (fixture)
from test_live_question_regressions import FOUR, world  # noqa: F401  (fixture)

SEVERAL = "Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στους κλάδους {}."
ALL = list(SECTIONS)


@pytest.fixture
def flow(one_sector, monkeypatch):  # noqa: F811
    """``.gone`` may also name a series of one sector: ("H_EMP", "M")."""
    monkeypatch.setattr(VA, "load_variable", lambda var, sector="C": None if {var, (var, sector)} & one_sector.gone else panel(var, sector))
    return one_sector


def cells(b):
    """{(sector, measure): the whole structured result}, from the field of the answer."""
    return {(r["sector"], next((v for v in r["variables"] if v != "Iq_GFCF"), None)): r for r in b["investment_flows"]["results"]}


def calls(sectors, measures=("EMP", "H_EMP")):
    return [(("Iq_GFCF", m), s) for s in sectors for m in measures]


def flow_text(b):
    return next((s["text"] for s in b.get("sections") or [] if s["workflow"] == "variable_analysis"), b["text"])


def bullets(b):
    return [ln for ln in flow_text(b).split("\n") if re.match(r"• (?:κλάδος|sector|πραγματικές|real)", ln)]


def wanted(sectors):
    return {f"{MEASURES[m][1]} [{s}]": expected(m, s) for s in sectors for m in MEASURES}


def shown(b):
    return {k: v["result"] for k, v in rows(b).items() if k.startswith("investment_")}


def growth(sector):
    """The growth of every country of the panel, first to last year, without the application's code."""
    m = panel("Iq_GFCF", sector).pivot(index="country", columns="year", values="value")
    g = ((m[2021] / m[1995]) ** (1 / 26) - 1).sort_values(ascending=False).round(4)
    return dict(g.head(5)), dict(g.tail(5))


# ------------------------------------------------------------------ which sectors
def test_question_4_word_for_word(flow):
    b = flow.ask(Q4)
    c = b["coverage"]
    assert flow.calls == calls(FOUR) and c["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"] and c["analyzed_sectors"] == FOUR
    assert shown(b) == wanted(FOUR) and len({json.dumps(r, sort_keys=True) for r in shown(b).values()}) == 8, "eight cells, eight different results"
    assert section(b)["text"].startswith("Ετήσιες πραγματικές επενδύσεις σε 4 κλάδους, EU KLEMS. Είναι η ροή κάθε έτους σε όγκο, όχι το απόθεμα κεφαλαίου.")
    # only the checks that the application does not have are left, and they keep their reason
    assert codes(b) == {k: "UNSUPPORTED_METHOD" for k in ("hc3_standard_errors", "leave_one_out", "bootstrap_checks")}
    assert outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and consistent(b)


SETS = [(SEVERAL.format("F και M"), "FM"), (SEVERAL.format("M, F, C10-C12 και R-S"), ["M", "F", "C10-C12", "R-S"]), ("Real investment, employment and hours worked in sectors C, F and M", "CFM"),
        ("Ποια είναι η συσχέτιση πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας στους κλάδους F, M και C;", "FMC"),
        ("What is the correlation of real investment, employment and hours worked in sectors M and F?", "MF"),
        (SEVERAL.replace("τους κλάδους", "ον κλάδο").format("C και στις κατασκευές"), "CF"), (SEVERAL.replace("τους κλάδους", "").replace("σ {}", "{}").format("στις κατασκευές και στη μεταποίηση"), "FC"),
        ("Compare real investment, employment and hours worked in construction and manufacturing", "FC"), ("Real investment, employment and hours worked: tourism versus construction", "IF"),
        (SEVERAL.format("C έως F"), "CDEF"), ("Real investment, employment and hours worked, sectors A to C and M", "ABCM")]


@pytest.mark.parametrize("q,sectors", SETS, ids=["two", "four-in-their-order", "en-codes", "correlation-el", "correlation-en", "code-and-word", "greek-words", "en-words", "versus", "range-el", "range-en"])
def test_every_sector_that_is_named_is_analysed_and_not_only_the_first(flow, q, sectors):
    b = flow.ask(q)
    c = b["coverage"]
    assert flow.calls == calls(sectors) and c["requested_sectors"] == c["analyzed_sectors"] == list(sectors) and c["added_sectors"] == c["missing_sectors"] == []
    assert shown(b) == wanted(sectors) and len(bullets(b)) == 2 * len(sectors) and b["sector"] is None
    assert c["executed_workflows"] == ["capital_labour", "variable_analysis"] and codes(b) == {} and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("q,sectors", [
    ("Δείξε τις κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε όλους τους κλάδους.", ALL), ("Real investment, employment and hours worked across all sectors", ALL),
    ("Ποια είναι η συσχέτιση πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε κάθε κλάδο;", ALL),
    ("Πραγματικές επενδύσεις, απασχόληση και ώρες εργασίας ανά κλάδο", ALL), ("Real investment, employment and hours worked per industry", ALL),
    ("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας σε όλους τους κλάδους εκτός από τις κατασκευές.", [s for s in ALL if s != "F"]),
    ("Real investment, employment and hours worked in all sectors except F and M", [s for s in ALL if s not in "FM"])], ids=("all", "all-en", "correlation", "by-sector", "per-industry", "without-a-word", "without-codes"))
def test_all_sectors_means_every_one_of_them(flow, q, sectors):
    b = flow.ask(q)
    c = b["coverage"]
    assert flow.calls == calls(sectors) and c["analyzed_sectors"] == sectors and c["missing_sectors"] == [] and codes(b) == {} and outcome(b) == ("complete", "sound") and consistent(b)
    assert list(cells(b)) == [(s, m) for s in sectors for m in MEASURES] and len(bullets(b)) == 2 * len(sectors) and shown(b) == wanted(sectors)


@pytest.mark.parametrize("words,measures", [("απασχόλησης", ["EMP"]), ("ωρών εργασίας", ["H_EMP"]), ("απασχόλησης και ωρών εργασίας", ["EMP", "H_EMP"])], ids=("employment", "hours", "both"))
@pytest.mark.parametrize("lead,run", [("Κοινές κινήσεις", ["capital_labour"]), ("Ανθεκτικότητα και κοινές κινήσεις", ["resilience_all", "capital_labour"])], ids=("stock", "resilience-and-stock"))
def test_each_pair_and_both_together_beside_the_other_workflows(flow, lead, run, words, measures):
    b = flow.ask(f"{lead} πραγματικών επενδύσεων και {words} στους κλάδους F και M.")
    assert flow.calls == calls("FM", measures) and b["coverage"]["executed_workflows"] == [*run, "variable_analysis"] and codes(b) == {} and outcome(b) == ("complete", "sound") and consistent(b)
    assert {w: {s for x, s in flow.ran if x == w} for w in run} == dict.fromkeys(run, {"F", "M"}) and len(bullets(b)) == 2 * len(measures)


def test_beside_resilience_alone_the_investment_of_every_sector_runs_too(flow):
    b = flow.ask("Δώσε την ανθεκτικότητα και τις ετήσιες πραγματικές επενδύσεις στους κλάδους F και M.")
    assert b["coverage"]["executed_workflows"] == ["resilience_all", "variable_analysis"] and flow.calls == [(("Iq_GFCF",), s) for s in "FM"]
    assert list(shown(b)) == ["investment_growth [F]", "investment_growth [M]"] and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("q", [SEVERAL.format("F, M, F και M"), SEVERAL.format("F, M και στις κατασκευές")], ids=("codes", "code-and-word"))
def test_a_sector_named_twice_is_analysed_once(flow, q):
    b = flow.ask(q)
    assert flow.calls == calls("FM") and b["coverage"]["requested_sectors"] == ["F", "M"] and outcome(b) == ("complete", "sound") and consistent(b)
    flow.calls.clear()
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας", sectors=["f", "M", "F", "M"])
    assert flow.calls == calls("FM") and list(cells(b)) == [(s, m) for s in "FM" for m in MEASURES]


def test_the_order_of_the_sectors_changes_the_order_and_no_result(flow):
    a, z = flow.ask(SEVERAL.format("C, F, M και R-S")), flow.ask(SEVERAL.format("R-S, M, F και C"))
    assert cells(a) == cells(z) and list(cells(a)) != list(cells(z)) and shown(a) == shown(z) and sorted(bullets(a)) == sorted(bullets(z))
    assert outcome(a) == outcome(z) == ("complete", "sound")


def without(*out):
    return [s for s in ALL if s not in out]


@pytest.mark.parametrize("q,sectors", [
    # codes and words in one list, whatever joins them
    ("Real investment in sectors C13-C15 and food manufacturing", ["C13-C15", "C10-C12"]),
    ("Real investment in food products, furniture and tourism", ["C10-C12", "C31-C33", "I"]),
    ("Real investment in furniture and tourism", ["C31-C33", "I"]),
    ("Real investment in retail and tourism", ["G47", "I"]),
    ("Compare real investment and employment in sector F versus manufacturing", ["F", "C"]),
    ("Real investment in sector F and employment in manufacturing", ["F", "C"]),
    ("Real investment and employment in sector F as well as in manufacturing", ["F", "C"]),
    ("Σύγκρινε τις πραγματικές επενδύσεις του κλάδου F με τη μεταποίηση", ["F", "C"]),
    ("Πραγματικές επενδύσεις στον κλάδο F αλλά και στη μεταποίηση", ["F", "C"]),
    ("Πραγματικές επενδύσεις όχι μόνο στις κατασκευές αλλά και στη μεταποίηση", ["F", "C"]),
    ("Πραγματικές επενδύσεις και απασχόληση στο λιανικό εμπόριο και στον τουρισμό", ["G47", "I"]),
    ("Πραγματικές επενδύσεις στη βιομηχανία τροφίμων και στις ελληνικές κατασκευές", ["C10-C12", "F"]),
    ("Πραγματικές επενδύσεις στον κατασκευαστικό και τον τουριστικό κλάδο", ["F", "I"]),
    ("Real investment in Greek construction and German furniture", ["F", "C31-C33"]),
    ("Real investment in construction and M", ["F", "M"]),
    ("Real investment in sector C10-C12 (food) and manufacturing", ["C10-C12", "C"]),
    ("Real investment in sectors C to F and tourism", ["C", "D", "E", "F", "I"]),
    ("Real investment in sectors A to C and F to H", ["A", "B", "C", "F", "G", "H"]),
    ("Πραγματικές επενδύσεις στους κλάδους C έως F", ["C", "D", "E", "F"]),
    # one sector said twice is one
    ("Real investment in C10-C12 food manufacturing", ["C10-C12"]),
    ("Real investment in J - software, K - finance and G - retail", ["J", "K", "G"]),
    ("Real investment in manufacturing (C), construction (F) and ICT (J)", ["C", "F", "J"]),
    ("Real investment in wholesale and retail trade", ["G"]),
    ("Real investment in furniture manufacturing and construction", ["C31-C33", "F"]),
    ("Real investment and employment in retail", ["G47"]),
    # a list shares what is said of its first item
    ("Real investment in all sectors except construction and manufacturing", without("F", "C")),
    ("Real investment in all sectors except construction, C and tourism", without("F", "C", "I")),
    ("Real investment in all sectors except F and manufacturing", without("F", "C")),
    ("Real investment in all sectors except tourism", without("I")),
    ("Real investment in all sectors but F", without("F")),
    ("Real investment in all sectors with the exception of construction and tourism", without("F", "I")),
    ("Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός από τις κατασκευές και τη μεταποίηση", without("F", "C")),
    ("Πραγματικές επενδύσεις σε όλους πλην κατασκευών και τουρισμού", without("F", "I")),
    ("Compare real investment in sectors C, F and M except construction", ["C", "M"]),
    ("Real investment in all sectors, especially F", ALL),
    ("Real investment and employment in each industry", ALL),
    # words that describe the investment or the question
    ("Real investment in construction for scientific purposes", ["F"]),
    ("Co-movement of real investment, employment and software in construction", ["F"]),
    ("Real investment, employment and new technologies in sector F", ["F"]),
    ("Real investment in sector F for the banking project", ["F"]),
    ("Φέτος θέλω πραγματικές επενδύσεις και ώρες εργασίας στις κατασκευές και στη γεωργία", ["F", "A"])])
def test_no_sector_of_the_question_is_left_out_added_or_turned_around(q, sectors):
    assert INV.requested(q) == sectors


# words that the router knows, words that only the resolver knows, and codes, in every order
WORDS_EN = {"construction": "F", "tourism": "I", "food": "C10-C12", "retail": "G47", "education": "P", "sector M": "M", "sector J62-J63": "J62-J63"}
WORDS_EL = {"τις κατασκευές": "F", "τη μεταποίηση": "C", "τον τουρισμό": "I", "την υγεία": "Q", "το εμπόριο": "G", "τον κλάδο M": "M"}
BOTH_OF = (WORDS_EN, ["Real investment in {0} and {1}", "Compare real investment in {0} versus {1}", "Is real investment in {0} correlated with employment, and in {1}?", "Real investment in both {0} and {1}",
                      "Real investment not only in {0} but also in {1}", "Real investment in {0}; also {1}"]), \
          (WORDS_EL, ["Πραγματικές επενδύσεις σ{0} και σ{1}", "Σύγκρινε τις πραγματικές επενδύσεις σ{0} με {1}", "Πραγματικές επενδύσεις και απασχόληση τόσο σ{0} όσο και σ{1}", "Πραγματικές επενδύσεις σ{0} αλλά και σ{1}"])
ALL_BUT = (WORDS_EN, ["Real investment in all sectors except {0} and {1}", "Real investment in all sectors other than {0} and {1}", "Real investment in all sectors apart from {0} and {1}", "Real investment in all sectors but {0} and {1}"]), \
          (WORDS_EL, ["Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός από {0} και {1}", "Πραγματικές επενδύσεις σε όλους τους κλάδους, όχι όμως σ{0} και σ{1}", "Πραγματικές επενδύσεις σε όλους τους κλάδους χωρίς {0} και {1}"])
NOT_THE_OTHER = (WORDS_EN, ["Real investment in {0}, not in {1}", "Real investment in {0} rather than {1}", "Real investment in {0} instead of {1}"]), \
                (WORDS_EL, ["Πραγματικές επενδύσεις σ{0} και όχι σ{1}", "Πραγματικές επενδύσεις σ{0}, όχι σ{1}"])
WITH_THE_REST = (WORDS_EN, ["Compare real investment in {0} with all other sectors", "Real investment in {0} and the remaining sectors", "Real investment in {0} versus the rest of the sectors", "Real investment in {0} and all sectors"]), \
                (WORDS_EL, ["Σύγκρινε τις πραγματικές επενδύσεις σ{0} με όλους τους άλλους κλάδους", "Πραγματικές επενδύσεις σ{0} και στους υπόλοιπους κλάδους", "Πραγματικές επενδύσεις σ{0} και σε όλους τους άλλους"])


@pytest.mark.parametrize("group,meant", [(BOTH_OF, lambda a, b: [[a, b]]), (ALL_BUT, lambda a, b: [without(a, b)]), (NOT_THE_OTHER, lambda a, b: [[a], []]), (WITH_THE_REST, lambda a, b: [ALL])],
                         ids=("both", "all-but", "not-the-other", "with-the-rest"))
def test_every_wording_gives_the_sectors_it_names_or_asks(group, meant):
    """[] is a question back to the user: one word alone is confirmed by the conversation. Any other set would be a wrong answer."""
    wrong = [(q, INV.requested(q)) for words, wordings in group for (x, a), (y, b) in itertools.permutations(words.items(), 2) for q in (w.format(x, y) for w in wordings)
             if INV.unread(q) or sorted(INV.requested(q)) not in [sorted(m) for m in meant(a, b)]]
    assert wrong == []


@pytest.mark.parametrize("q", ["Πραγματικές επενδύσεις στους κλάδους της μεταποίησης", "Πραγματικές επενδύσεις στους κλάδους του τουρισμού", "Real investment in the tourism sectors", "Real investment in agriculture sectors",
                               "Μην τρέξεις όλους τους κλάδους, μόνο τον F. Θέλω πραγματικές επενδύσεις."])
def test_the_word_sectors_beside_one_sector_does_not_mean_all_of_them(flow, q):
    assert INV.requested(q) == [] and INV.scope(q) == "none"
    b = flow.ask(q)
    assert b.get("needs_clarification") or len(b["coverage"]["analyzed_sectors"]) == 1


@pytest.mark.parametrize("q", [Q4, SEVERAL.format("F, M και C"), "Real investment in sectors C, D, E and not F", "Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός των M, N και O",
                               "Πραγματικές επενδύσεις στους κλάδους C10–C12, R–S, M και F", "Real investment with N = no investment, in sectors F and J", "Do not choose only sector M: real investment"])
def test_codes_are_read_as_every_other_workflow_reads_them(q):
    c, found = parse_constraints(q), INV._mentions(q)
    assert [m["code"] for m in found if m["role"] == "requested"] == c["requested_sectors"]
    assert [m["code"] for m in found if m["role"] == "excluded"] == c["excluded_sectors"]


@pytest.mark.parametrize("q", ["Real investment and employment in construction after the energy crisis", "Real investment in research and employment in construction",
                               "Real investment and employment in the construction industry", "Real investment and employment in sector F and food prices"])
def test_a_word_that_names_something_else_adds_no_sector(q):
    assert INV.requested(q) == ["F"]


# ------------------------------------------------------------------ one calculation, that of one sector
@pytest.mark.parametrize("sectors", [["F"], ["F", "M"], FOUR, ALL], ids=("one", "two", "four", "all"))
def test_every_cell_is_the_analysis_of_one_sector_and_nothing_else(flow, sectors):
    """No figure of an answer about many sectors exists that ``analyze_variables`` does not return for the sector and the pair alone."""
    for (s, m), r in cells(flow.ask(SEVERAL.format(", ".join(sectors)))).items():
        alone = ANALYZE(["Iq_GFCF", m], sector=s)
        assert {k: r[k] for k in (*NUMBERS, "n_obs", "n_countries", "years")} == {k: alone[k] for k in (*NUMBERS, "n_obs", "n_countries", "years")}
        assert r["observations"] == {"country_years": alone["n_obs"], "elasticity": alone["n_loglog"], "countries": alone["n_countries"]}
        assert {k for k, v in r.items() if isinstance(v, (int, float))} == {*NUMBERS, "n_obs", "n_countries"}, "no other figure"


def test_the_module_calculates_nothing_itself():
    from pathlib import Path
    code = Path(INV.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\bnumpy\b|\bnp\.|polyfit|corrcoef|\.mean\(|\.median\(|statsmodels", code)


def test_every_cell_says_what_it_is_in_the_plan_and_in_the_structured_result(flow):
    b = flow.ask(Q4)
    plan = {r["requested_output"]: r for r in b["coverage"]["request_plan"]}
    for (s, m), cell in cells(b).items():
        row = plan[f"{MEASURES[m][1]} [{s}]"]
        assert (row["required_capability"], row["supporting_workflow"], row["executed"], row["unmet_reason"], row["narrative_disclosed"]) == ("variable_analysis", "variable_analysis", True, None, True)
        assert row["output_location"]["section"] == "Οικονομετρική ανάλυση μεταβλητών" and row["label"].endswith(f"κλάδος {s}")
        assert [ln for ln in flow_text(b).split("\n") if ln.startswith(f"• {row['output_location']['line']}: ")] == [ln for ln in bullets(b) if ln.startswith(f"• κλάδος {s} (") and f"{MEASURES[m][0].replace('απασχόλησης', 'απασχόληση').replace('ωρών', 'ώρες')} (" in ln]
        assert {k: v for k, v in cell.items() if k != "output"} == row["result"], "one result, in both places"
        assert (cell["sector"], cell["variables"], cell["period"], cell["years"]) == (s, ["Iq_GFCF", m], [1995, 2021], "1995-2021")
        assert set(cell["method"]) == set(NUMBERS) and "country fixed effects" in cell["method"]["fe_loglog_elasticity"] and "No levels and no sectors are pooled" in cell["method"]["growth_correlation"]
        assert set(cell["units"]) == {"Iq_GFCF", m, *NUMBERS} and cell["units"][m] == {"EMP": "thousand persons", "H_EMP": "thousand hours"}[m]
        assert cell["units"]["Iq_GFCF"] == "million units of national currency, chain-linked volume, reference year 2020"


@pytest.mark.parametrize("q", [Q4, BOTH.format("F"), SEVERAL.format("F, M και C"), "Real investment, employment and hours worked across all sectors", "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.",
                               "Compare annual real investment in all sectors."], ids=("q4", "one", "three", "all", "alone-one", "alone-all"))
def test_every_figure_of_the_structured_result_is_in_the_line_of_its_own_cell(flow, q):
    b = flow.ask(q)
    el, many = b["coverage"]["language"] == "el", len(b["investment_flows"]["requested_sectors"]) > 1
    lines = bullets(b)
    assert len(lines) == len(b["investment_flows"]["results"])
    for r in b["investment_flows"]["results"]:
        word = {"investment_employment": "απασχόληση (" if el else "employment (", "investment_hours": "ώρες εργασίας (" if el else "hours worked ("}.get(r["output"], "")
        mine = [ln for ln in lines if word in ln and (not many or ln.startswith((f"• κλάδος {r['sector']} (", f"• sector {r['sector']} ")))]
        assert len(mine) == 1, (r["output"], r["sector"])
        text = mine[0]
        for k in (*NUMBERS, "n_obs", "n_countries"):
            if k in r:
                assert (num(r[k]) if el else str(r[k])) in text, k
        assert r["years"].replace("-", "–") in text if el else r["years"] in text
        for c, x in {**r.get("cagr_top5", {}), **r.get("cagr_bottom5", {})}.items():
            assert f"{c} {_g(x) if el else f'{100 * x:+.2f}%'}" in text


@pytest.mark.parametrize("q", [BOTH.format("F"), "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.", "Compare annual real investment in all sectors.", SEVERAL.format("F και M")])
def test_the_location_of_every_cell_is_its_own_line_of_the_text(flow, q):
    b = flow.ask(q)
    lines = [r["output_location"]["line"] for r in b["coverage"]["request_plan"] if r["requested_output"].startswith("investment_")]
    assert len(lines) == len(set(lines)) == len(bullets(b)) and all(sum(ln.startswith(f"• {x}: ") for ln in bullets(b)) == 1 for x in lines)


def test_the_observations_of_the_elasticity_are_shown_when_they_are_fewer(flow, monkeypatch):
    def load(var, sector="C"):
        p = panel(var, sector)
        return p.assign(value=p.value.where((p.country != "C00") | (p.year != 2000), 0.0)) if (var, sector) == ("Iq_GFCF", "F") else p
    monkeypatch.setattr(VA, "load_variable", load)
    b = flow.ask(SEVERAL.format("F και M"))
    assert cells(b)["F", "EMP"]["observations"] == {"country_years": 324, "elasticity": 323, "countries": 12} and cells(b)["M", "EMP"]["observations"]["elasticity"] == 324
    assert [ln.endswith("(n=323).") for ln in bullets(b)] == [True, False, True, False]


# ------------------------------------------------------------------ nothing pools national currencies, and the answer says what it leaves out
@pytest.mark.parametrize("q", [Q4, BOTH.format("F"), SEVERAL.format("F και M"), "Compare annual real investment in all sectors.", "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.",
                               "Ποια είναι η συσχέτιση πραγματικών επενδύσεων και απασχόλησης στους κλάδους F και M;", "Compute the regression of Iq_GFCF on EMP in sector F",
                               "Ποια είναι η σχέση της πραγματικής προστιθέμενης αξίας με τις πραγματικές επενδύσεις στους κλάδους F και M;"])
def test_no_figure_is_a_mean_or_a_correlation_of_national_currencies(flow, q):
    b = flow.ask(q)
    assert not re.search(r"level_correlation|level corr|granger_p|Granger: |eu_trend|EU trend|adf_p|latest_(?:top|bottom)", json.dumps(b, ensure_ascii=False), re.I)
    said = [s for s in re.split(r"(?<=\.)\s|\n", flow_text(b)) if re.search(r"συσχέτιση επιπέδων|Granger|ευρωπαϊκή τάση|European trend|correlation of levels", s)]
    assert len(said) == 1 and re.search(r"^Δεν δίνον|are not given", said[0]) and re.search("εθνικό νόμισμα|national currency", said[0])
    assert not re.search(r"(?<!όχι )αιτία,? |προκαλ|οφείλεται|\bcauses\b|\bcaused\b|\bdrives\b|leads to", flow_text(b))


@pytest.mark.parametrize("q,el", [(Q4, True), (BOTH.format("F"), True), (SEVERAL.format("F και M"), True), ("Correlate annual real investment and employment in sector F.", False),
                                  ("Correlate annual real investment and hours worked in sectors F and M.", False)], ids=("question-4", "one-el", "several-el", "one-en", "several-en"))
def test_the_correlation_is_described_as_one_over_the_rates_of_all_countries_of_a_sector(flow, q, el):
    b = flow.ask(q)
    said, results = flow_text(b), b["investment_flows"]["results"]
    parts = (("υπολογίζονται πρώτα μέσα σε κάθε χώρα", "οι ρυθμοί όλων των χωρών του ίδιου κλάδου μπαίνουν μαζί σε μία περιγραφική συσχέτιση", "δεν είναι μέσος όρος συσχετίσεων ανά χώρα",
              "Συσχέτιση, ελαστικότητα και R² περιγράφουν κοινή κίνηση, όχι αιτία") if el else
             ("first computed inside each country", "the rates of all countries of the same sector enter together into one descriptive correlation", "not a mean of correlations by country",
              "The correlation, the elasticity and its R² describe co-movement, not a cause"))
    assert [said.count(p) for p in parts] == [1] * 4
    # a mean or a correlation of each country is named only to say that it is not what was computed
    assert len(re.findall(r"μέσ\w+ όρ\w+|\bmean\b|\baverage\b", said)) == 1 and len(re.findall(r"συσχ[εέ]τ[ιί]σ\w+ (?:ανά|κάθε) χώρα|correlations? (?:by|per|of each|for each) country", said)) == 1
    for r, line in zip(results, bullets(b), strict=True):
        assert f"n={r['n_obs']}, {r['n_countries']} {'χώρες' if el else 'countries'}" in line
        assert "not a mean of correlations of single countries" in r["method"]["growth_correlation"] and all("not causal" in r["method"][k] for k in NUMBERS)


def test_investment_alone_gives_the_growth_of_countries_and_no_european_trend(flow):
    b = flow.ask("Compare annual real investment in all sectors.")
    assert flow.calls == [(("Iq_GFCF",), s) for s in ALL] and outcome(b) == ("complete", "sound") and consistent(b)
    for (s, _), r in cells(b).items():
        assert (r["cagr_top5"], r["cagr_bottom5"]) == growth(s) and r["units"] == {"Iq_GFCF": INV.unit("Iq_GFCF"), "cagr": "growth per year, as a fraction"} and r["variables"] == ["Iq_GFCF"]
    assert "A common European trend and a comparison of levels between countries are not given, because investment is in national currency." in b["text"]
    t = b["table"]
    assert [r[0] for r in t["rows"]] == ALL and t["columns"] == ["sector", "name", "years", "n_countries", "highest", "highest_cagr", "lowest", "lowest_cagr"]


def test_investment_alone_in_one_sector_keeps_the_rates_it_had(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στον κλάδο F.")
    top, low = growth("F")
    assert dict(map(tuple, b["table"]["rows"])) == {**low, **top} and b["table"]["columns"] == ["country", "cagr"] and (b["chart"]["x"], b["chart"]["y"]) == ("country", "cagr")
    profile = ANALYZE(["Iq_GFCF"], sector="F")
    assert (profile["cagr_top5"], profile["cagr_bottom5"]) == (top, low) and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("q,measures", [("Συσχέτιση πραγματικών επενδύσεων με τους απασχολούμενους στους κλάδους F και M", ["EMP"]), ("Σύγκρινε πραγματικές επενδύσεις και εργατοώρες στους κλάδους F και M", ["H_EMP"]),
                                        ("Correlate real investment with the number of employees in sectors F and M", None), ("Correlate real investment with exports in sectors F and M", None),
                                        ("Ποια είναι η συσχέτιση πραγματικών επενδύσεων στους κλάδους F και M;", None)])
def test_a_relation_has_its_second_variable_or_it_is_asked(flow, q, measures):
    b = flow.ask(q)
    if measures is None:
        assert b["needs_clarification"] and flow.calls == [] and set(codes(b).values()) == {"CLARIFICATION_REQUIRED"}
    else:
        assert list(cells(b)) == [(x, m) for x in ("F", "M") for m in measures] and outcome(b) == ("complete", "sound")


@pytest.mark.parametrize("q", ["Real investment in machinery and in buildings with employment in sector F", "Πραγματικές επενδύσεις σε λογισμικό και σε μηχανήματα στους κλάδους F και M"])
def test_two_kinds_of_asset_are_asked_about_and_neither_is_left_out(flow, q):
    b = flow.ask(q)
    assert b["needs_clarification"] and flow.calls == [] and outcome(b)[0] == "clarification_required"


@pytest.mark.parametrize("breaks,code", [(lambda *a, **k: {"error": "no data for Iq_GFCF"}, "MISSING_DATA"), (lambda *a, **k: 1 / 0, "EXECUTION_ERROR")], ids=("data", "crash"))
@pytest.mark.parametrize("q,items", [("Compare annual real investment in all sectors.", [f"investment_growth [{x}]" for x in ALL]), ("Annual real investment in sector F.", ["variable_analysis [investment_growth]"])], ids=("all", "one"))
def test_every_cell_has_its_row_in_the_plan_even_when_none_has_a_result(flow, monkeypatch, breaks, code, q, items):
    monkeypatch.setattr("kairos.core.var_analysis.analyze_variables", breaks)
    b = flow.ask(q)
    rows = b["coverage"]["request_plan"]
    assert [(r["requested_output"], r["supporting_workflow"], r["executed"], r["unmet_reason"]["reason_code"], r["narrative_disclosed"]) for r in rows] == [(x, "variable_analysis", False, code, True) for x in items]
    assert codes(b) == dict.fromkeys(items, code) and outcome(b)[0] == "incomplete_execution"


def test_growth_by_country_is_given_and_is_no_unmet_request(flow):
    b = flow.ask("Δώσε τον μέσο ετήσιο ρυθμό αύξησης των πραγματικών επενδύσεων ανά χώρα στον κλάδο F.")
    assert codes(b) == {} and outcome(b) == ("complete", "sound") and "μέσος ετήσιος ρυθμός ανά χώρα" in b["text"]
    b = flow.ask("Show the growth of real investment by country, and its correlation with employment, in sector F.")
    assert [r["variables"] for r in b["investment_flows"]["results"]] == [["Iq_GFCF", "EMP"], ["Iq_GFCF"]] and outcome(b) == ("complete", "sound") and consistent(b)
    b = flow.ask("Δώσε την αύξηση των πραγματικών επενδύσεων ανά χώρα και τη συσχέτισή τους με την απασχόληση στους κλάδους F και M.")
    assert [(r["sector"], r["variables"]) for r in b["investment_flows"]["results"]] == [(s, v) for s in ("F", "M") for v in (["Iq_GFCF", "EMP"], ["Iq_GFCF"])]
    assert codes(b) == {} and outcome(b) == ("complete", "sound") and consistent(b) and len(bullets(b)) == 4


AFTER_EN = ["in constant prices", "over time", "and a short comment", "and policy advice", "and productivity", "in plain language", "and the strongest correlation", "first and last year", "and nothing else", "and no forecast"]
AFTER_EL = ["σε σταθερές τιμές", "διαχρονικά", "και σύντομη περίληψη", "και τις βασικές διαφορές τους", "και το απόθεμα κεφαλαίου", "μόνο παρατηρούμενα στοιχεία", "και όχι πρόβλεψη", "με πίνακα", "πριν και μετά την κρίση"]


@pytest.mark.parametrize("lists,after", [(("Real investment in sectors F and M", "Real investment in the sectors construction and tourism", "Real investment in all sectors except F", "Real investment in all sectors"), AFTER_EN),
                                         (("Πραγματικές επενδύσεις στους κλάδους F και M", "Πραγματικές επενδύσεις σε όλους τους κλάδους", "Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός από τις κατασκευές"), AFTER_EL)], ids=("en", "el"))
def test_what_follows_a_list_of_sectors_does_not_stop_the_analysis(lists, after):
    for start in lists:
        for q in (f"{start}{joint}{rest}" for rest in after for joint in (", ", " ")):
            assert INV.unread(q) == [] and INV.requested(q) == INV.requested(start) != [], q


LISTS = [("Real investment in sectors {}", ["F", "M", "construction", "education", "C10-C12"], ["space tourism", "luxury goods", "gardening", "Atlantis", "pet grooming"]),
         ("Compare the sectors {} on real investment", ["F", "M", "tourism", "J"], ["medical tourism", "green hydrogen", "beauty care"]), ("For the sectors {}: real investment and hours worked", ["M", "construction", "R-S"], ["yoga studios", "space mining"]),
         ("Real investment in all sectors except {}", ["F", "education", "M"], ["luxury goods", "space tourism"]),
         ("Σύγκρινε τους κλάδους {} ως προς τις πραγματικές επενδύσεις", ["F", "M", "κατασκευές", "εκπαίδευση"], ["ιατρικός τουρισμός", "κηπουρική", "περιποίηση κατοικιδίων"])]


@pytest.mark.parametrize("form,sectors,names", LISTS, ids=("in", "compare", "for", "except", "el"))
def test_a_name_in_a_list_that_is_no_sector_is_never_passed_over(form, sectors, names):
    """Wherever it stands, with codes or words beside it, unless an "and" has closed the list before it ("F and M and ..."), or only a
    comma follows codes. Before, "sectors construction, space tourism and M" ran construction alone."""
    joins = ("{}, {} και {}", "{}, {}, {}") if "κλάδους" in form else ("{}, {} and {}", "{}, {}, and {}", "{}, {}, {}", "{} and {} and {}")
    for (a, b), name, join, place in itertools.product(itertools.permutations(sectors, 2), names, joins, range(3)):
        items = [a, b]
        items.insert(place, name)
        q = form.format(join.format(*items))
        sure, perhaps = INV._listed_names(q)
        if place < 2 or join.endswith(("and {}", "και {}")) and "{}, " in join:
            assert name in (*sure, *perhaps), q
        if not sure:                              # it runs, so every sector beside the name is there
            known = {m["code"] for m in INV._mentions(q)}
            assert known == {m["code"] for x in (a, b) for m in INV._mentions(form.format(x))} and len(known) in (1, 2), q


@pytest.mark.parametrize("q,sectors,names", [
    ("Real investment in sectors F (construction), M (professional services) and I (tourism)", ["F", "M", "I"], []), ("Real investment in the sectors most hit by the crisis", ALL, []),
    ("Real investment in the sectors mining, IT and arts", ["B", "R"], ["IT"]), ("Real investment in sectors manufacturing, trade, finance and public administration", ["C", "G", "K"], ["public administration"]),
    ("Real investment in the sectors construction and tourism in Greece, Spain and Italy", ["F", "I"], []), ("Σε ποιους κλάδους, F, M ή J, αυξήθηκαν οι πραγματικές επενδύσεις;", ["F", "M", "J"], [])])
def test_a_list_is_read_to_its_end(q, sectors, names):
    assert INV.requested(q) == sectors and [n for ns in INV._listed_names(q) for n in ns] == names


@pytest.mark.parametrize("form,sectors,names", [
    ("Real investment in the {} sectors", {"construction": "F", "tourism": "I", "education": "P", "M": "M"}, ["space tourism", "luxury goods", "services"]),
    ("Real investment and employment across the {} industries, 2000-2019", {"manufacturing": "C", "health": "Q", "C10-C12": "C10-C12"}, ["green hydrogen", "gardening"]),
    ("Πραγματικές επενδύσεις στον {} κλάδο", {"κατασκευαστικό": "F", "τουριστικό": "I", "εκπαιδευτικό": "P", "εμπορικό": "G"}, ["ναυτιλιακό"])], ids=("sectors", "industries", "el"))
def test_a_list_before_the_word_sectors_is_read_like_one_after_it(form, sectors, names):
    joint = " και " if "κλάδο" in form else " and "
    for known in itertools.permutations(sectors, 3):
        if len({sectors[x][0] for x in known}) < 3:
            continue
        q = form.format(", ".join(known[:-1]) + joint + known[-1])
        assert (INV.requested(q), INV._listed_names(q)) == ([sectors[x] for x in known], ([], [])), q
        for name, place in itertools.product(names, range(4)):
            items = [*known[:place], name, *known[place:]]
            q = form.format(", ".join(items[:-1]) + joint + items[-1])
            assert INV.unread(q) == [name], q


@pytest.mark.parametrize("q,sectors", [("Real investment in construction and other sectors", ALL), ("Real investment in construction and employment per sector", ["F"]), ("Real investment in the construction and tourism sectors in Greece and Spain", ["F", "I"]),
                                       ("Real investment in construction, employment and the differences between sectors", ["F"]), ("Πραγματικές επενδύσεις με τραπεζικό δανεισμό στον κλάδο F", ["F"])])
def test_the_word_sector_after_something_else_ends_no_list(q, sectors):
    assert sorted(INV.requested(q)) == sorted(sectors) and INV._listed_names(q) == ([], [])


def test_a_last_item_that_may_be_no_sector_is_said_in_the_answer_and_stops_nothing(flow):
    b = flow.ask("Real investment and employment in sectors F, M and luxury goods")
    assert flow.calls == calls(["F", "M"], ("EMP",)) and b["coverage"]["coverage_status"] == "complete_with_disclosed_limitations" and consistent(b)
    assert codes(b) == {"unread_sector_luxury goods": "CLARIFICATION_REQUIRED"} and "“luxury goods” as a sector" in b["text"] and rows(b)["unread_sector_luxury goods"]["narrative_disclosed"]


@pytest.mark.parametrize("after", ["and standard errors", "and elasticity", "and observations", "and keep it short", "and limitations", "and the number of countries", "yearly", "EU average", "side by side", "in English", "pre-crisis", "briefly"])
def test_what_else_a_list_may_end_with_is_no_sector_that_was_missed(after):
    for start in ("Real investment in sectors F, M", "Real investment in sectors F and M", "Real investment in the sectors construction, tourism and education", "Real investment in all sectors except F, M"):
        for q in (f"{start} {after}", f"{start}, {after}"):
            assert INV._listed_names(q) == ([], []) and INV.requested(q) == INV.requested(start), q


@pytest.mark.parametrize("q", ["Investment in machinery and in buildings with employment in sector F", "Επενδύσεις σε λογισμικό και σε μηχανήματα και απασχόληση στον κλάδο F"])
def test_plain_investment_is_not_read_as_real_investment(q):
    assert INV.read(q) is None


@pytest.mark.parametrize("q,item", [
    ("Σε ποιους κλάδους αυξήθηκαν οι πραγματικές επενδύσεις ενώ μειώθηκε η απασχόληση;", "sector_growth_of_investment"), ("In which sectors did real investment rise while employment fell?", "sector_growth_of_investment"),
    ("Κάνε έλεγχο Granger για τις πραγματικές επενδύσεις και την απασχόληση στους κλάδους F και M.", "granger_test_of_investment"),
    ("Δώσε τη συσχέτιση επιπέδων πραγματικών επενδύσεων και απασχόλησης στους κλάδους F και M.", "level_correlation_of_investment"),
    ("Compute the EU trend for Iq_GFCF in sector F", "sector_growth_of_investment"),
    ("Show the increase in real investment by country in sector F. Compute the EU trend for real investment in sector F.", "sector_growth_of_investment")],
    ids=("rise-el", "rise-en", "granger", "levels", "trend-by-code", "trend-beside-growth-by-country"))
def test_what_is_asked_by_name_and_left_out_is_an_unmet_request_and_not_a_complete_answer(flow, q, item):
    b = flow.ask(q)
    assert codes(b) == {item: "UNSUPPORTED_METHOD"} and outcome(b) == ("complete_with_disclosed_limitations", "sound_with_disclosed_limits") and consistent(b)
    assert "variable_analysis" in b["coverage"]["executed_workflows"] and len(bullets(b)) == len(cells(b)) and all("error" not in r for r in cells(b).values())


@pytest.mark.parametrize("q,pair", [("Compute the regression of Iq_GFCF on EMP in sectors F and M", ("Iq_GFCF", "EMP")), ("Compute the regression of EMP on Iq_GFCF in sectors F and M", ("EMP", "Iq_GFCF")),
                                    ("Ποια είναι η σχέση της πραγματικής προστιθέμενης αξίας με τις πραγματικές επενδύσεις στους κλάδους F και M;", ("VA_Q", "Iq_GFCF"))], ids=("code", "code-reversed", "words"))
def test_another_order_or_another_variable_keeps_the_regression_that_was_asked_for(flow, q, pair):
    b = flow.ask(q)
    assert flow.calls == [(pair, s) for s in "FM"] and outcome(b) == ("complete", "sound") and consistent(b)
    for r in b["investment_flows"]["results"]:
        assert r["variables"] == list(pair) and {k: r[k] for k in NUMBERS} == {k: ANALYZE(list(pair), r["sector"])[k] for k in NUMBERS}
    assert ("elasticity of employment with respect to real investment" in b["text"]) == (pair == ("EMP", "Iq_GFCF"))


# ------------------------------------------------------------------ the sectors of the API's own fields, and of a reply
# ------------------------------------------------------------------ which elasticity, and the variables beside labour
IQ, EMP, HOURS, VALUE = "Iq_GFCF", "EMP", "H_EMP", "VA_Q"
ON_IQ, IQ_ON = [[EMP, IQ]], [[IQ, EMP]]
DIRECTIONS = [
    ("Elasticity of employment with respect to real investment in sector F", ON_IQ), ("Elasticity of real investment with respect to employment in sector F", IQ_ON),
    ("Regress employment on real investment in sectors F and M", ON_IQ), ("Regress real investment on employment in sectors F and M", IQ_ON), ("Regression of employment on Iq_GFCF in sector F", ON_IQ),
    ("Regression of Iq_GFCF on employment in sector F", IQ_ON), ("Effect of real investment on employment and on hours worked in sector F", [[EMP, IQ], [HOURS, IQ]]), ("Effect of Iq_GFCF on EMP in sector F", ON_IQ),
    ("How does real investment affect employment in all sectors?", ON_IQ), ("Is employment affected by real investment in sector F?", ON_IQ), ("Does real investment depend on employment in sector F?", IQ_ON),
    ("How do hours worked respond to real investment in sector F?", [[HOURS, IQ]]), ("The employment elasticity of real investment in sector F", IQ_ON), ("Real investment in sector F and its effect on employment", ON_IQ),
    ("Regression in sector F with employment as the dependent variable and real investment as the independent variable", ON_IQ), ("Regression of real investment and employment in sector F; dependent variable: employment", ON_IQ),
    ("Elasticity of real investment with respect to employment and of hours worked with respect to real investment in sector F", [[IQ, EMP], [HOURS, IQ]]),
    ("Resilience in sector F, and the elasticity of employment with respect to real investment", ON_IQ),
    ("How elastic is employment with respect to real investment in construction?", ON_IQ), ("If real investment rises by 1%, by how much does employment change in sector F?", ON_IQ), ("Does higher real investment lead to higher employment in sector F?", ON_IQ),
    ("Κατά πόσο αλλάζουν οι πραγματικές επενδύσεις για κάθε 1% αύξηση της απασχόλησης στον κλάδο F;", IQ_ON), ("Οδηγούν οι πραγματικές επενδύσεις σε αύξηση της απασχόλησης στον κλάδο F;", ON_IQ), ("Με ερμηνευτική μεταβλητή τις πραγματικές επενδύσεις, παλινδρόμηση της απασχόλησης στον κλάδο F", ON_IQ),
    ("Regress employment on real investment and hours worked on real investment in sector F", [[EMP, IQ], [HOURS, IQ]]), ("Regress log employment on log real investment in sector F", ON_IQ),
    ("Ελαστικότητα της απασχόλησης ως προς τις πραγματικές επενδύσεις στον κλάδο F", ON_IQ), ("Ελαστικότητα των πραγματικών επενδύσεων ως προς την απασχόληση στον κλάδο F", IQ_ON),
    ("Ελαστικότητα της απασχόλησης, των ωρών εργασίας και της προστιθέμενης αξίας ως προς τις πραγματικές επενδύσεις στους κλάδους F και M", [[EMP, IQ], [HOURS, IQ], [VALUE, IQ]]),
    ("Παλινδρόμηση της απασχόλησης στις πραγματικές επενδύσεις στον κλάδο F", ON_IQ), ("Επίδραση των πραγματικών επενδύσεων στην απασχόληση στον κλάδο F", ON_IQ), ("Επίδραση της απασχόλησης στις πραγματικές επενδύσεις στον κλάδο F", IQ_ON),
    ("Πώς επηρεάζουν οι πραγματικές επενδύσεις την απασχόληση στον κλάδο F;", ON_IQ), ("Πώς επηρεάζεται η απασχόληση από τις πραγματικές επενδύσεις στον κλάδο F;", ON_IQ), ("Πώς επηρεάζει η απασχόληση τις πραγματικές επενδύσεις στον κλάδο F;", IQ_ON),
    ("Παλινδρόμηση με εξαρτημένη μεταβλητή την απασχόληση και ανεξάρτητη τις πραγματικές επενδύσεις στον κλάδο F", ON_IQ),
    ("Elasticity of employment with respect to real investment in sector F, and vice versa", [[IQ, EMP], [EMP, IQ]]), ("Ελαστικότητα της απασχόλησης ως προς τις πραγματικές επενδύσεις και αντίστροφα, κλάδος F", [[IQ, EMP], [EMP, IQ]])]
# no direction between the two is asked: investment first, as before
NO_DIRECTION = ["Correlation of real investment and employment in sector F", "Employment and real investment in sector F: correlation and elasticity", "Σύγκρινε τους κλάδους F και M ως προς τις πραγματικές επενδύσεις και την απασχόληση",
                "Effect of the crisis on real investment and on employment in sector F", "What affects real investment and employment in sector F?", "Πώς επηρεάζονται οι πραγματικές επενδύσεις και η απασχόληση από την κρίση στον κλάδο F;",
                "Επίδραση της κρίσης στις πραγματικές επενδύσεις και στην απασχόληση στον κλάδο F", "Υπάρχει αντίστροφη σχέση ανάμεσα σε πραγματικές επενδύσεις και απασχόληση στον κλάδο F; Δώσε ελαστικότητα."]


def asked(q):
    return INV.variables(q, INV.read(q))


@pytest.mark.parametrize("q,pairs", [*DIRECTIONS, *((q, IQ_ON) for q in NO_DIRECTION), (Q4, [[IQ, EMP], [IQ, HOURS]])])
def test_the_elasticity_is_the_one_the_question_asks_for(flow, q, pairs):
    assert asked(q) == pairs


@pytest.mark.parametrize("y", ["employment", "hours worked", "employment and hours worked", "real value added", "hours worked, employment and real value added"])
@pytest.mark.parametrize("form", ["Elasticity of {y} with respect to {x} {s}", "Estimate the elasticity of {y} {s} with respect to {x}", "{s}, regress {y} on {x}", "What is the impact of {x} on {y} {s}?", "The sensitivity of {y} {s} to {x}",
                                  "Resilience {s}, and the elasticity of {y} with respect to {x}"])
def test_swapping_the_two_sides_of_the_question_swaps_every_elasticity(flow, form, y):
    for x, s in itertools.product(("real investment", "Iq_GFCF"), ("in sector F", "in sectors F and M", "in construction", "in all sectors")):
        there, back = asked(form.format(y=y, x=x, s=s)), asked(form.format(y=x, x=y, s=s))
        assert all(b == IQ for _, b in there) and sorted(there) == sorted([c, i] for i, c in back), (x, s)


def test_the_reply_about_the_sectors_keeps_the_elasticity_and_the_variables(flow):
    first = flow.ask("Regress employment on real investment, and real value added on real investment.")
    assert first["needs_clarification"] and first["slot"] == "sector" and flow.calls == []
    b = flow.ask("F και M", session=first["session"])
    assert flow.calls == [((m, IQ), s) for s in ("F", "M") for m in (EMP, VALUE)] and b["coverage"]["coverage_status"] == "complete" and consistent(b)


@pytest.mark.parametrize("q,el", [("Regress employment and hours worked on real investment in sectors F and M", False), ("Ελαστικότητα της απασχόλησης και των ωρών εργασίας ως προς τις πραγματικές επενδύσεις στους κλάδους F και M", True)])
def test_the_other_direction_has_the_figures_of_its_own_regression(flow, q, el):
    b = flow.ask(q)
    assert b["coverage"]["coverage_status"] == "complete" and consistent(b)
    assert flow.calls == [((m, IQ), s) for s in ("F", "M") for m in MEASURES]
    assert shown(b) == {f"{MEASURES[m][1]} [{s}]": expected(IQ, s, investment=m) for s in ("F", "M") for m in MEASURES}
    for (s, m), r in cells(b).items():
        same = expected(m, s)                     # the correlation and R² have no direction, the elasticity has one
        assert (r["growth_correlation"], r["fe_within_r2"]) == (same["growth_correlation"], same["fe_within_r2"]) and r["fe_loglog_elasticity"] != same["fe_loglog_elasticity"]
    of = {"EMP": ("employment", "της απασχόλησης"), "H_EMP": ("hours worked", "των ωρών εργασίας")}
    for m, names in of.items():
        assert flow_text(b).count(f"ελαστικότητα {names[1]} ως προς τις επενδύσεις" if el else f"elasticity of {names[0]} with respect to real investment") == 2


def test_both_directions_are_two_outputs(flow):
    b = flow.ask("Elasticity of employment with respect to real investment in sectors F and M, and vice versa")
    assert b["coverage"]["coverage_status"] == "complete" and consistent(b)
    assert shown(b) == {k: v for s in ("F", "M") for k, v in ((f"investment_employment [{s}]", expected(EMP, s)), (f"investment_employment_reverse [{s}]", expected(IQ, s, investment=EMP)))}
    assert all(r["narrative_disclosed"] for r in rows(b).values()) and len(bullets(b)) == 4


@pytest.mark.parametrize("q,measures", [
    ("Real investment, employment and real value added in sectors F and M", [EMP, VALUE]), ("Πραγματικές επενδύσεις, απασχόληση και προστιθέμενη αξία στους κλάδους F και M", [EMP, VALUE]),
    ("Real investment, employment and VA_Q in sectors F and M", [EMP, VALUE]), ("Real investment and employment in sectors F and M. Also value added.", [EMP, VALUE]), ("Correlate real investment with employment, hours worked and gross output in sectors F and M", [EMP, HOURS, "GO_Q"]),
    ("Resilience of real value added, and real investment with employment and real value added in sectors F and M", [EMP, VALUE]), ("Πραγματικές επενδύσεις με απασχόληση και αμοιβές εργασίας στους κλάδους F και M", [EMP, "COMP"]),
    ("Real investment, employment, intermediate inputs and the capital stock in sectors F and M", [EMP, "II_Q", "K_GFCF"]), ("Real investment, hours worked and output in sectors F and M", [HOURS, "GO_Q"]),
    ("Real investment, employment and the real capital stock in sectors F and M", [EMP, "Kq_GFCF"])])
def test_every_variable_beside_labour_is_a_cell_of_its_own(flow, q, measures):
    b = flow.ask(q)
    assert b["coverage"]["coverage_status"] == "complete" and consistent(b)
    assert {k: {n: r[n] for n in (*NUMBERS, "n_obs", "n_countries", "years")} for k, r in cells(b).items()} == {(s, m): expected(m, s) for s in ("F", "M") for m in measures}
    assert len(shown(b)) == 2 * len(measures) == len(bullets(b)) and all(r["narrative_disclosed"] for r in rows(b).values())


@pytest.mark.parametrize("q", [
    "Resilience (fall of real value added) and real investment with employment in sector F", "Resilience in terms of real value added, and real investment with employment, in sector F", "Real investment and employment in sector F, not value added",
    "Real investment and employment in sector F, without value added or wages", "Real investment and employment in sector F. Give the output as a table.", "Πραγματικές επενδύσεις και απασχόληση στην παραγωγή ηλεκτρικής ενέργειας",
    "Real investment with employment in sector F, and a stress test with a fall of value added of 10%", "Capital–labour co-movement and real investment with employment in sector F, with value added as the scale"])
def test_a_variable_of_another_analysis_or_one_left_out_gets_no_cell(flow, q):
    assert asked(q) == IQ_ON


@pytest.mark.parametrize("q,items", [("Real investment, employment and productivity in sector F", ["productivity"]), ("Πραγματικές επενδύσεις, απασχόληση, εξαγωγές και πληθωρισμός στους κλάδους F και M", ["exports", "inflation"]),
                                     ("Real investment and labour productivity in sector F", ["productivity"])])
def test_what_the_workbooks_do_not_have_is_listed_and_not_left_out(flow, q, items):
    b = flow.ask(q)
    assert b["coverage"]["coverage_status"] == "complete_with_disclosed_limitations" and consistent(b)
    assert {k: v for k, v in codes(b).items() if k.startswith("relation_with_")} == {f"relation_with_{i}": "MISSING_DATA" for i in items}
    assert all(r["narrative_disclosed"] for r in rows(b).values())


@pytest.mark.parametrize("fields,sectors", [({"sectors": ["M", "F", "C10-C12"]}, ["M", "F", "C10-C12"]), ({"all_sectors": True}, ALL)])
def test_the_all_sectors_mode_runs_the_investment_beside_the_workflow_it_names(flow, fields, sectors):
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας", **fields)
    assert flow.calls == calls(sectors) and b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"] and b["coverage"]["analyzed_sectors"] == sectors
    assert b["investment_flows"]["completed_sectors"] == sectors and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("fields,sectors", [({"sectors": ["F", "M"]}, ["F", "M"]), ({"all_sectors": True}, ALL)])
def test_the_sectors_of_the_api_keep_every_workflow_of_question_4(flow, fields, sectors):
    b, plain = flow.ask(Q4, **fields), flow.ask(Q4)
    assert b["coverage"]["executed_workflows"] == plain["coverage"]["executed_workflows"] == ["resilience_all", "capital_labour", "variable_analysis"]
    assert codes(b) == codes(plain) and outcome(b) == outcome(plain) and "ROUTING_ERROR" not in json.dumps(b)
    assert list(cells(b)) == [(s, m) for s in sectors for m in ("EMP", "H_EMP")] and consistent(b)


@pytest.mark.parametrize("q,pairs", [
    ("Show resilience and the regression of Iq_GFCF on EMP in sectors F and M", [["Iq_GFCF", "EMP"]]), ("Show resilience and the regression of EMP on Iq_GFCF in sectors F and M", [["EMP", "Iq_GFCF"]]),
    ("Resilience and real investment with EMP and H_EMP in sectors F and M", [["EMP", "Iq_GFCF"], ["H_EMP", "Iq_GFCF"]]), ("Real investment with EMP and H_EMP in sectors F and M", [["EMP", "Iq_GFCF"], ["H_EMP", "Iq_GFCF"]]), ("Real investment, employment and H_EMP in sectors F and M", [["Iq_GFCF", "EMP"], ["Iq_GFCF", "H_EMP"]])])
def test_a_measure_named_by_its_code_is_analysed_beside_other_workflows_too(flow, q, pairs):
    b = flow.ask(q)
    assert [(r["sector"], r["variables"]) for r in b["investment_flows"]["results"]] == [(s, p) for s in ("F", "M") for p in pairs]


def test_the_all_sectors_mode_without_investment_in_the_question_is_what_it_was(flow):
    b = flow.ask("Κοινές κινήσεις κεφαλαίου και απασχόλησης", sectors=["M", "F"])
    assert b["skill_id"] == "capital_labour" and flow.calls == [] and "investment_flows" not in b and b["sectors"] == ["M", "F"]


def test_the_sector_field_is_used_when_the_question_names_none(flow):
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων, απασχόλησης και ωρών εργασίας", sector="F")
    assert flow.calls == calls("F") and b["coverage"]["analyzed_sectors"] == ["F"] and outcome(b) == ("complete", "sound") and consistent(b)


@pytest.mark.parametrize("reply,sectors", [("F και M", ["F", "M"]), ("κατασκευές και τουρισμός", ["F", "I"]), ("όλους τους κλάδους", ALL), ("all", ALL), ("όλους εκτός από F", [s for s in ALL if s != "F"])])
def test_a_reply_that_names_several_sectors_runs_every_one_of_them(flow, reply, sectors):
    first = flow.ask("Πώς κινήθηκαν οι πραγματικές επενδύσεις και οι ώρες εργασίας;")
    assert first["needs_clarification"] and first["slot"] == "sector" and flow.ran == []
    b = flow.ask(reply, session=first["session"])
    assert flow.calls == calls(sectors, ("H_EMP",)) and b["coverage"]["analyzed_sectors"] == b["coverage"]["requested_sectors"] == sectors
    assert b["coverage"]["executed_workflows"] == ["capital_labour", "variable_analysis"] and outcome(b) == ("complete", "sound") and consistent(b) and b["sector"] is None


@pytest.mark.parametrize("reply,sectors", [
    ("τρόφιμα, έπιπλα και τουρισμός", ["C10-C12", "C31-C33", "I"]), ("construction and engineering", ["F", "M"]), ("Construction sector and the tourism sector", ["F", "I"]),
    ("C έως F και M", ["C", "D", "E", "F", "M"]), ("A construction company and a hotel", ["F", "I"]), ("F και M, παρακαλώ", ["F", "M"]),
    ("όλους, παρακαλώ", ALL), ("all except engineering", without("M")),
    ("όλους εκτός από κατασκευές και μεταποίηση", without("F", "C")), ("all except construction and manufacturing", without("F", "C")), ("M και όχι κατασκευές", ["M"])])
def test_every_part_of_a_reply_is_read(reply, sectors):
    assert INV.with_reply("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις.", reply) == (sectors, [])


@pytest.mark.parametrize("reply", ["κατασκευές", "M", "G — Wholesale & retail trade", "Accommodation and food service activities", "κατασκευές στην Ελλάδα", "X99"])
def test_a_reply_with_one_sector_or_none_stays_with_the_conversation(reply):
    assert INV.with_reply("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις.", reply) is None


@pytest.mark.parametrize("reply,unread", [("κατασκευές και X99", "X99"), ("κατασκευές και κηπουρική", "κηπουρική"), ("F, M και X99", "X99"), ("όλους εκτός από κατασκευές και κηπουρική", "κηπουρική")])
def test_a_reply_with_a_part_that_is_no_sector_is_asked_again_and_runs_nothing(flow, reply, unread):
    first = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις.")
    b = flow.ask(reply, session=first["session"])
    assert b["needs_clarification"] and b["coverage"]["coverage_status"] == "clarification_required" and not b["coverage"]["executed_workflows"]
    assert f"«{unread}»" in b["text"] and "Αναγνώρισα: F" in b["text"] and flow.ran == []
    done = flow.ask("κατασκευές και τουρισμός", session=b["session"])
    assert done["coverage"]["analyzed_sectors"] == ["F", "I"] and outcome(done) == ("complete", "sound")


@pytest.mark.parametrize("reply,sectors", [("C and M", ["C", "M"]), ("food and furniture", ["C10-C12", "C31-C33"]), ("manufacturing", ["C"])])
def test_the_sectors_of_a_change_replace_those_of_the_question(flow, reply, sectors):
    first = flow.ask("Analyse annual real investment in sector F (construction).")
    assert first["coverage"]["analyzed_sectors"] == ["F"]
    b = flow.ask(reply, session=flow.ask("change", session=first["session"])["session"])
    assert b["coverage"]["analyzed_sectors"] == b["coverage"]["requested_sectors"] == sectors and outcome(b) == ("complete", "sound")
    assert flow.ask("Analyse annual real investment in sector M.", session=b["session"])["coverage"]["analyzed_sectors"] == ["M"]      # and not those of the next question


def test_a_sector_understood_from_a_word_can_be_changed_to_several(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στις κατασκευές.")
    assert b["coverage"]["analyzed_sectors"] == ["F"] and "γράψε «αλλαγή»" in b["text"]
    again = flow.ask("αλλαγή", session=b["session"])
    b = flow.ask("C και M", session=again["session"])
    assert b["coverage"]["analyzed_sectors"] == ["C", "M"] and outcome(b) == ("complete", "sound") and consistent(b)


def test_the_reply_about_the_sector_of_another_workflow_is_read_as_before():
    assert INV.with_reply("Ποια είναι η πρόβλεψη ανάπτυξης;", "F και M") is None and INV.with_reply("Ανάλυσε τις πραγματικές επενδύσεις.", "F") is None


# ------------------------------------------------------------------ a sector that is missing or not valid is asked about, never guessed
@pytest.mark.parametrize("q", ["Σύγκρινε τις πραγματικές επενδύσεις στους κλάδους Α και Ε.", "Compare real investment and employment in sectors C1 and F."], ids=("greek-letters", "half-a-code"))
def test_sectors_that_cannot_be_read_are_asked_and_do_not_become_all(flow, q):
    b = flow.ask(q)
    assert b["needs_clarification"] and b["slot"] == "sector" and flow.ran == [] and outcome(b)[0] == "clarification_required"


@pytest.mark.parametrize("q", ["Κοινές κινήσεις πραγματικών επενδύσεων και απασχόλησης στους κλάδους F και X99.", "Ανάλυσε τις ετήσιες πραγματικές επενδύσεις στους κλάδους F και X99."])
def test_a_code_that_is_not_valid_is_asked_about_and_not_left_out(flow, q):
    b = flow.ask(q)
    assert "Δεν αντιστοιχίζεται σε υποστηριζόμενο κωδικό κλάδου: X99. Αναγνώρισα: F." in b["text"]
    assert b["needs_clarification"] and b["slot"] == "sector_codes" and flow.ran == [] and outcome(b)[0] == "clarification_required"


@pytest.mark.parametrize("q,unknown,known", [
    ("Analyze annual real investment in sectors Atlantis.", "“Atlantis”", ""), ("Real investment and employment in the sectors construction and gardening", "“gardening”", "I did recognise: F."),
    ("Πραγματικές επενδύσεις στους κλάδους κηπουρικής και φωτογραφίας", "«κηπουρικής», «φωτογραφίας»", ""), ("Real investment in all sectors except construction and gardening", "“gardening”", "I did recognise: F."),
    ("Real investment in sectors F and garden maintenance services", "“garden maintenance services”", "I did recognise: F."),
    ("Real investment in sectors F, garden maintenance services and M", "“garden maintenance services”", "I did recognise: F, M."),
    ("Πραγματικές επενδύσεις στους κλάδους κατασκευών, φύλαξης μικρών παιδιών και τουρισμού", "«φύλαξης μικρών παιδιών»", "Αναγνώρισα: F, I."),
    ("Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός από κηπουρική", "«κηπουρική»", ""),
    ("Ανθεκτικότητα και πραγματικές επενδύσεις με απασχόληση στους κλάδους F, M και Ατλαντίδας", "«Ατλαντίδας»", "Αναγνώρισα: F, M.")])
def test_a_listed_name_that_is_no_sector_is_asked_about_and_does_not_become_all(flow, q, unknown, known):
    b = flow.ask(q)
    assert b["needs_clarification"] and b["slot"] == "sector_codes" and flow.ran == [] and flow.calls == [] and outcome(b)[0] == "clarification_required"
    assert unknown in b["text"] and known in b["text"]


@pytest.mark.parametrize("q", [Q4, "Σε ποιους κλάδους αυξήθηκαν οι πραγματικές επενδύσεις;", "Do sectors differ in real investment?", "Real investment in sectors overall", "Πραγματικές επενδύσεις σε όλους τους κλάδους και χώρες",
                               "Πραγματικές επενδύσεις στους κλάδους F, M και σύγκρινέ τους.", "Πραγματικές επενδύσεις σε όλους τους κλάδους εκτός αν λείπουν δεδομένα", "Real investment in sectors F and M in Germany and France",
                               "Στους κλάδους F και M, πόσο άλλαξαν οι πραγματικές επενδύσεις και η απασχόληση;", "Real investment in sectors F and M and the differences between them",
                               "Πραγματικές επενδύσεις στους κλάδους F, M και τι σημαίνει αυτό;", "Real investment in sectors (F, M)", "Πραγματικές επενδύσεις στους κλάδους F, M και απασχόληση", *(q for q, _ in SETS)])
def test_words_that_follow_the_sectors_and_name_none_are_no_reason_to_ask(q):
    assert INV.unread(q) == [] and INV.scope(q) == "many"


def test_a_code_that_is_not_valid_in_the_field_of_the_api_needs_a_clarification_and_is_no_technical_error(flow):
    b = flow.ask("Ανάλυσε τις ετήσιες πραγματικές επενδύσεις και την απασχόληση", sectors=["F", "X99"])
    assert codes(b)["investment_employment [X99]"] == "CLARIFICATION_REQUIRED" and cells(b)["X99", "EMP"]["reason_code"] == "CLARIFICATION_REQUIRED"
    assert shown(b)["investment_employment [F]"] == expected("EMP", "F") and outcome(b)[0] == "incomplete_execution" and flow.calls == calls("F", ("EMP",))


def test_labour_without_a_measure_is_asked_for_all_sectors_too(flow):
    b = flow.ask("Κοινές κινήσεις πραγματικών επενδύσεων και εργασίας σε όλους τους κλάδους.")
    assert b["needs_clarification"] and b["slot"] == "variables" and flow.ran == [] and "την απασχόληση (άτομα), τις ώρες εργασίας ή και τα δύο;" in b["text"]


# ------------------------------------------------------------------ a cell without a result is listed, and the others stay
def lost(b, cell, code):
    """The cell is named in the record, in its row, in the structured result and in the text, with one reason."""
    row = next(r for r in b["coverage"]["request_plan"] if r["requested_output"] == cell)
    assert codes(b)[cell] == row["unmet_reason"]["reason_code"] == code and row["unmet_reason"]["reason"]
    assert (row["executed"], row["result"], row["output_location"], row["supporting_workflow"], row["required_capability"], row["narrative_disclosed"]) == (False, None, None, "variable_analysis", "variable_analysis", True)
    out, sector = cell.rstrip("]").split(" [")
    r = next(r for r in b["investment_flows"]["results"] if (r["output"], r["sector"]) == (out, sector))
    assert r["reason_code"] == code and r["error"] and not {*NUMBERS, "n_obs"} & set(r) and f"• {row['label']} ({COV.CODE_LABELS[code][0]}): " in b["text"]


def test_one_series_missing_in_one_sector_is_missing_in_that_cell_only(flow):
    flow.gone = {("H_EMP", "M")}
    b = flow.ask(SEVERAL.format("F, M και C"))
    assert set(codes(b)) == {"investment_hours [M]"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)
    lost(b, "investment_hours [M]", "MISSING_DATA")
    want = {k: v for k, v in wanted("FMC").items() if k != "investment_hours [M]"}
    assert {k: v for k, v in shown(b).items() if v} == want and len(bullets(b)) == 5 and b["investment_flows"]["status"] == "partial"


def test_a_sector_without_investment_is_missing_in_each_of_its_cells(flow):
    flow.gone = {("Iq_GFCF", "M")}
    b = flow.ask(SEVERAL.format("F, M και C"))
    assert set(codes(b)) == {"investment_employment [M]", "investment_hours [M]"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)
    for cell in codes(b):
        lost(b, cell, "MISSING_DATA")
    f = b["investment_flows"]
    assert (f["status"], f["completed_sectors"], f["failed_sectors"]) == ("partial", ["F", "C"], ["M"]) and {k: v for k, v in shown(b).items() if v} == wanted("FC")


def test_a_cell_that_breaks_is_an_execution_error_of_that_cell_only(flow, monkeypatch):
    real = VA.analyze_variables
    monkeypatch.setattr(VA, "analyze_variables", lambda c, sector="C": real(c, sector) if (c[1], sector) != ("H_EMP", "F") else (_ for _ in ()).throw(ValueError("singular matrix at /srv/x")))
    b = flow.ask(SEVERAL.format("F και M"))
    assert set(codes(b)) == {"investment_hours [F]"} and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b) and "/srv/" not in json.dumps(b)
    lost(b, "investment_hours [F]", "EXECUTION_ERROR")
    assert not re.search("όριο|περιορισμ", next(r["reason"] for r in b["coverage"]["unmet_requests"])), "a failure is not called a limit"


def test_an_analysis_without_any_estimate_is_missing_data_and_not_a_result(flow, monkeypatch):
    load = VA.load_variable
    monkeypatch.setattr(VA, "load_variable", lambda v, sector="C": load(v, sector).assign(value=0.0) if (v, sector) == ("H_EMP", "M") else load(v, sector))
    b = flow.ask(SEVERAL.format("F και M"))
    lost(b, "investment_hours [M]", "MISSING_DATA")
    assert "too few positive observations" in b["text"] and consistent(b)


@pytest.mark.parametrize("q,ran", [(SEVERAL.format("F και M"), ["capital_labour"]), ("Compare annual real investment in sectors F and M.", [])], ids=("beside", "alone"))
def test_when_every_cell_fails_each_one_is_listed_and_the_workflow_did_not_run(flow, q, ran):
    flow.gone = {"Iq_GFCF"}
    b = flow.ask(q)
    assert set(codes(b)) == set(wanted("FM") if ran else ("investment_growth [F]", "investment_growth [M]")) and set(codes(b).values()) == {"MISSING_DATA"}
    assert b["coverage"]["executed_workflows"] == ran and outcome(b) == ("incomplete_execution", "incomplete") and consistent(b)


def test_a_cell_that_the_text_does_not_show_lowers_the_status(flow, monkeypatch):
    text = INV.text
    monkeypatch.setattr(INV, "text", lambda va, el: re.sub(r"• κλάδος M[^\n]*και απασχόληση[^\n]*\n", "", text(va, el)))
    b = flow.ask(SEVERAL.format("F και M"))
    assert codes(b) == {"investment_employment [M]": "EXECUTION_ERROR"} and outcome(b) == ("incomplete_execution", "incomplete")


def test_a_cancelled_run_stops_between_sectors(flow):
    from kairos.core.cancel import JobCancelled
    seen = []

    def on_progress(done, total, what):
        seen.append((done, total, what))
        if done == 1:
            raise JobCancelled("stopped")
    with pytest.raises(JobCancelled):
        INV.run("Iq_GFCF", [["Iq_GFCF", "EMP"]], ["F", "M", "C"], on_progress)
    assert seen == [(0, 3, "sector F"), (1, 3, "sector M")] and flow.calls == calls("F", ("EMP",))


# ------------------------------------------------------------------ coverage follows from what ran
@pytest.mark.parametrize("q", [Q4, *(q for q, _ in SETS[:5]), "Real investment, employment and hours worked across all sectors"])
def test_no_answer_calls_what_ran_a_limit_or_unsupported(flow, q):
    b = flow.ask(q)
    assert "WORKFLOW_LIMIT" not in codes(b).values() and "ROUTING_ERROR" not in codes(b).values() and not [k for k in codes(b) if "investment" in k]
    for s in re.split(r"(?<=[.;!?])\s+|\n+", b["text"]):
        assert not (re.search(r"πραγματικές επενδύσεις|real investment", s) and re.search(r"μη υποστηριζόμεν|δεν υποστηρίζ|έναν κλάδο κάθε φορά|unsupported|not supported|one sector at a time", s)), s


# ------------------------------------------------------------------ the real workbooks, read only
@pytest.mark.skipif(_real_dir() is None, reason="EU KLEMS workbooks not available (set KAIROS_KLEMS_TEST_DIR)")
def test_all_sectors_on_the_real_workbooks_against_a_calculation_of_its_own(monkeypatch):
    """Every cell of the 19 sections and of question 4, to three decimals, with country dummies and without the application's loader."""
    import pandas as pd
    from kairos.core.config import CFG
    from kairos.data import variables
    from test_capital_labour import _real_dir as where
    eu = set("AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK UK GB GR".split())
    books = {}
    for name, cols in (("capital_accounts_by_sector.xlsx", ["Iq_GFCF"]), ("national_accounts_by_sector.xlsx", ["EMP", "H_EMP"])):
        x = pd.concat(pd.read_excel(where() / name, sheet_name=None, header=1, engine="calamine").values())
        x = x[x["Geo Code"].isin(eu)].drop_duplicates(["NACE Code", "Geo Code", "Year"]).rename(columns={"Geo Code": "country", "Year": "year"})
        for c in cols:
            books[c] = x[["NACE Code", "country", "year"]].assign(value=pd.to_numeric(x[c], errors="coerce")).dropna()

    def load(var, sector):
        return books[var][books[var]["NACE Code"] == sector].drop(columns="NACE Code").astype({"year": int})
    monkeypatch.setattr(CFG, "data_dir", where())
    variables._workbook.cache_clear()
    try:
        va = INV.run("Iq_GFCF", [["Iq_GFCF", v] for v in MEASURES], [*ALL, *(s for s in FOUR if s not in ALL)])
    finally:
        variables._workbook.cache_clear()
    got = {(r["sector"], r["measure"]): {k: r.get(k) for k in (*NUMBERS, "n_obs", "n_countries", "years")} for r in va["analyses"]}
    assert va["status"] == "complete" and len(got) == 42 and all(np.isfinite([r[k] for k in NUMBERS]).all() for r in got.values())
    with np.errstate(divide="ignore", invalid="ignore"):
        assert got == {(s, m): _expected_real(m, s, load) for s, m in got}
    assert {k: tuple(got[k][x] for x in (*NUMBERS, "n_obs", "n_countries")) for k in REAL} == REAL


def _expected_real(code, sector, load):
    """``expected`` of the other file, for series that hold zeros: a rate that is not finite is left out, as in the application."""
    import pandas as pd
    m = load("Iq_GFCF", sector).merge(load(code, sector), on=["country", "year"], suffixes=("_i", "_l")).sort_values(["country", "year"])
    g = np.array([(b.value_i / a.value_i - 1, b.value_l / a.value_l - 1) for _, c in m.groupby("country") for a, b in zip(list(c.itertuples())[:-1], list(c.itertuples())[1:]) if a.value_i and a.value_l])
    p = m[(m.value_i > 0) & (m.value_l > 0)]
    d, y, x = pd.get_dummies(p.country).to_numpy(float), np.log(p.value_i.to_numpy()), np.log(p.value_l.to_numpy())
    full, rest = np.column_stack([x, d]), lambda z: y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    return {"growth_correlation": round(np.corrcoef(g.T)[0, 1], 3), "fe_loglog_elasticity": round(np.linalg.lstsq(full, y, rcond=None)[0][0], 3),
            "fe_within_r2": round(1 - rest(full) @ rest(full) / (rest(d) @ rest(d)), 3), "n_obs": len(m), "n_countries": m.country.nunique(), "years": f"{m.year.min()}-{m.year.max()}"}
