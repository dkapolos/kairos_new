"""Two closing sections of a general answer, written only when the question asks for them: what each workflow used and what kind
of result it gives, and one comparative line per sector.

"State the data and parameters of every workflow, whether its results are observed, exploratory or scenario-based, and its
limits, and close with a summary by sector" is a request like any other (core/request_plan.py). Every number here is copied
from a structured result or from the constant the workflow itself uses. Nothing is computed, and a value that a result does
not carry is left out instead of assumed.
"""
from __future__ import annotations

from typing import Any

from . import greek_text as G
from .request_plan import FACTS_EL, FACTS_EN, SUMMARY_EL, SUMMARY_EN

OBSERVED, EXPLORATORY, SCENARIO = "observed", "exploratory", "scenario-based"
_KINDS = (("observed: υπολογισμός από πραγματικές παρατηρήσεις. exploratory: εκτίμηση, πρόβλεψη ή προσομοίωση με υπόδειγμα. scenario-based: αποτέλεσμα υπό υποθετικές τιμές."),
          ("observed: computed from real observations. exploratory: an estimate, forecast or simulation of a model. scenario-based: a result under hypothetical values."))


def _join(xs: list[Any], el: bool) -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + (" και " if el else " and ") + xs[-1]


class _Answer:
    """What the finished parts of one answer hold, by workflow or by showcase step."""

    def __init__(self, parts: list[dict[str, Any]], executed: list[str], el: bool):
        self.el = el
        self.parts = {p["skill_id"]: p for p in parts if p["skill_id"] in executed}
        self.show = (self.parts.get("showcase") or {}).get("showcase") or {}
        self.sector = self.show.get("sector") or next((s for p in self.parts.values() for s in p.get("sectors_used") or []), None)

    def block(self, step: str) -> dict[str, Any]:
        from .coverage import step_problem
        b = (self.show.get("blocks") or {}).get(step)
        r = b.get("result") if b and step_problem(step, b) is None else None
        return r if isinstance(r, dict) else {}

    def n(self, x: Any) -> str:
        return G.num(x) if self.el else str(x)

    def panel(self, sector: str | None = None) -> str:
        """The annual panel of a sector, with the share of real rows, when the resilience workflow of this answer recorded it."""
        rows = (self.parts.get("resilience_all") or {}).get("resilience_all", {}).get("sectors") or []
        cov = next((r.get("data_coverage") for r in rows if r.get("sector") == (sector or self.sector) and r.get("status") == "completed"), None)
        if not cov or not cov.get("panel_years"):
            return "ετήσιο πάνελ του κλάδου" if self.el else "the sector's annual panel"
        a, b = cov["panel_years"][0], cov["panel_years"][-1]
        return (f"ετήσιο πάνελ EU KLEMS, {cov['countries_in_panel']} χώρες, {a}–{b}, {cov['source_rows']} από {cov['panel_rows']} γραμμές πραγματικές" if self.el else
                f"EU KLEMS annual panel, {cov['countries_in_panel']} countries, {a}–{b}, {cov['source_rows']} of {cov['panel_rows']} rows real")


def _crises(values: Any, el: bool) -> str:
    return _join(sorted(set(values)), el)


# each fact: (data, parameters, kind, limits) in the language of the answer
def _resilience_all(a: _Answer) -> tuple[str, str, str, str]:
    from .resilience import CRISIS_YEARS
    ra = a.parts["resilience_all"]["resilience_all"]
    done = [s for s in ra["sectors"] if s.get("status") == "completed"]
    synthetic = [s["sector"] for s in done if s.get("evidence_class") != OBSERVED]
    ns = sorted({s["explanatory_power"]["n_regression"] for s in done if (s.get("explanatory_power") or {}).get("n_regression")})
    n = f"{ns[0]}" if len(ns) == 1 else f"{ns[0]}–{ns[-1]}" if ns else None
    level = OBSERVED if not synthetic else EXPLORATORY if len(synthetic) == len(done) else OBSERVED + (f" ({EXPLORATORY} στους κλάδους {', '.join(synthetic)})" if a.el else f" ({EXPLORATORY} in sectors {', '.join(synthetic)})")
    if a.el:
        return (f"{a.panel(done[0]['sector']) if len(done) == 1 else f'ετήσια πάνελ EU KLEMS για {len(done)} κλάδους'}, δείκτες CPI και ECI, τύποι VoC",
                f"κρίσεις {_crises(CRISIS_YEARS.values(), True)}, παλινδρόμηση ανά κλάδο" + (f" (n={n})" if n else ""),
                f"μέση πτώση {level}, R² {EXPLORATORY}", "λίγες χώρες και κρίσεις, χωρίς διάστημα εμπιστοσύνης για το R², όχι αιτιακό αποτέλεσμα")
    return (f"{a.panel(done[0]['sector']) if len(done) == 1 else f'EU KLEMS annual panels of {len(done)} sectors'}, CPI and ECI scores, VoC types",
            f"crises of {_crises(CRISIS_YEARS.values(), False)}, one regression by sector" + (f" (n={n})" if n else ""),
            f"mean fall {level}, R² {EXPLORATORY}", "few countries and crises, no confidence interval for R², not a causal result")


def _capital_labour(a: _Answer) -> tuple[str, str, str, str]:
    cl = a.parts["capital_labour"]["capital_labour"]
    done = [s for s in cl["sectors"] if s.get("status") == "completed"]
    kind = OBSERVED if all(s.get("evidence_class") == OBSERVED for s in done) else EXPLORATORY
    p0, p1 = cl["period"]
    return ((f"EU KLEMS, πραγματικό απόθεμα κεφαλαίου, απασχόληση και ώρες, {p0}–{p1}", "ετήσιος ρυθμός τάσης ανά χώρα, διάμεσος των χωρών", kind,
             "κοινή κίνηση, όχι ένδειξη υποκατάστασης ή αυτοματοποίησης, το απόθεμα δεν είναι ετήσια επένδυση") if a.el else
            (f"EU KLEMS, real capital stock, employment and hours, {p0}–{p1}", "annual trend growth by country, median of the countries", kind,
             "co-movement, not evidence of substitution or automation, and the stock is not annual investment"))


def _forecast(a: _Answer) -> tuple[str, str, str, str]:
    m = (a.block("forecast").get("forecast") or {}).get("meta") or {}
    rmse = f"{m['val_rmse']:.3f}" if isinstance(m.get("val_rmse"), (int, float)) else None
    if a.el:
        return (f"{a.panel()}, και η ένδειξη κρίσης", f"υπόδειγμα {m.get('model', 'πρόβλεψης')}" + (f", παράθυρο {m['lookback']} ετών, ορίζοντας {m['horizon']} ετών" if m.get("lookback") and m.get("horizon") else ""),
                EXPLORATORY, (f"σφάλμα επικύρωσης (RMSE) {a.n(rmse)}, " if rmse else "") + "χωρίς διάστημα πρόβλεψης")
    return (f"{a.panel()}, and the crisis signal", f"model {m.get('model', 'of the forecast')}" + (f", window of {m['lookback']} years, horizon of {m['horizon']} years" if m.get("lookback") and m.get("horizon") else ""),
            EXPLORATORY, (f"validation error (RMSE) {rmse}, " if rmse else "") + "no prediction interval")


def _nowcast(a: _Answer) -> tuple[str, str, str, str]:
    nc = a.block("nowcast").get("nowcast") or {}
    sources, gone = nc.get("sources") or [], nc.get("unavailable_sources") or []
    synthetic = any(str(s).lower().startswith("synthetic") for s in sources)
    if a.el:
        return ("συνθετική σειρά, χωρίς επαρκή ζωντανά δεδομένα" if synthetic else f"{len(sources)} ζωντανές πηγές: {', '.join(map(str, sources))}",
                (f"στοιχεία έως {nc['data_through']}, " if nc.get("data_through") else "") + "αυξημένη επιφυλακή από πιθανότητα 40% και πάνω", EXPLORATORY,
                "κοινός δείκτης που προσαρμόζεται ανά χώρα, όχι διαπιστωμένη κρίση" + (f", δεν απάντησαν {len(gone)} πηγές" if len(gone) > 1 else ", δεν απάντησε μία πηγή" if gone else ""))
    return ("a synthetic series, without enough live data" if synthetic else f"{len(sources)} live sources: {', '.join(map(str, sources))}",
            (f"data through {nc['data_through']}, " if nc.get("data_through") else "") + "elevated alert from a probability of 40%", EXPLORATORY,
            "one common index adjusted by country, not an established crisis" + (f", {len(gone)} source{'s' if len(gone) > 1 else ''} did not answer" if gone else ""))


def _supply(a: _Answer) -> tuple[str, str, str, str]:
    return (("προσομοιωμένα μερίδια προμηθευτών και η ένδειξη κρίσης", "συγκέντρωση HHI και ενίσχυση διακύμανσης ανά βαθμίδα, κλίμακα 0–100", EXPLORATORY,
             "χωρίς στοιχεία εισαγωγών ή πίνακες εισροών–εκροών, καμία επίδραση κόστους δεν εκτιμάται") if a.el else
            ("simulated supplier shares and the crisis signal", "HHI concentration and variance amplification by tier, scale 0–100", EXPLORATORY,
             "no import data or input–output tables, no cost effect is estimated"))


def _valuation(a: _Answer) -> tuple[str, str, str, str]:
    return (("πρόβλεψη ανάπτυξης, ένδειξη κρίσης και κίνδυνος εφοδιασμού του ίδιου κλάδου", "προεξόφληση 5 ετών με τελική αξία, διωνυμικό δένδρο για τα πραγματικά δικαιώματα", EXPLORATORY,
             "το επιτόκιο, το περιθώριο και η τελική αξία είναι παραδοχές του συστήματος") if a.el else
            ("growth forecast, crisis signal and supply risk of the same sector", "5-year discounting with a terminal value, binomial tree for the real options", EXPLORATORY,
             "the rate, the margin and the terminal value are assumptions of the system"))


def _competition(a: _Answer) -> tuple[str, str, str, str]:
    level = (a.block("competition").get("game_theory") or {}).get("crisis_level")
    return (("αποδοχές που ορίζει το σύστημα και προσομοιωμένη αγορά", "στρατηγικές EXPAND, HOLD και EXIT" + (f", επίπεδο κρίσης {a.n(level)}" if level is not None else "") + ", πολιτική MADDPG", EXPLORATORY,
             "δεν αφορά πραγματικές εταιρείες, ελέγχθηκαν μόνο καθαρές στρατηγικές") if a.el else
            ("payoffs set by the system and a simulated market", "strategies EXPAND, HOLD and EXIT" + (f", crisis level {level}" if level is not None else "") + ", MADDPG policy", EXPLORATORY,
             "not about real firms, and only pure strategies were checked"))


def _robustness(a: _Answer) -> tuple[str, str, str, str]:
    c = (a.block("robustness").get("robustness") or {}).get("country_for_timeseries")
    return ((a.panel(), "FMOLS και VECM σε μία χώρα" + (f" ({G.country(c)}, η μεγαλύτερη τιμή VA_Q σε εθνικό νόμισμα)" if c else "") + ", GMM και Hansen σε όλες", EXPLORATORY,
             "τα μεγέθη είναι σε εθνικό νόμισμα, δεν περιλαμβάνονται HC3, leave-one-out ή bootstrap του θεσμικού υποδείγματος") if a.el else
            (a.panel(), "FMOLS and VECM on one country" + (f" ({c}, the largest VA_Q in national currency)" if c else "") + ", GMM and Hansen on all", EXPLORATORY,
             "values are in national currency, and HC3, leave-one-out or a bootstrap of the institutional model are not included"))


def _sources(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("source_diagnostic")
    names = [x["source"] for x in r.get("table") or []]
    return ((f"οι πηγές του nowcast με κοινή περίοδο: {', '.join(names)}", "κύρια συνιστώσα και διακύμανση που δεν εξηγούν οι άλλες πηγές", EXPLORATORY, "αφορά μόνο όσες πηγές απάντησαν") if a.el else
            (f"the nowcast sources with a common period: {', '.join(names)}", "first principal component and the variance that the other sources do not explain", EXPLORATORY, "it covers only the sources that answered"))


def _resilience(a: _Answer) -> tuple[str, str, str, str]:
    from .resilience import CRISIS_YEARS
    reg, folds = a.block("resilience_annual").get("regression") or {}, len(a.block("resilience_walkforward").get("folds") or [])
    n = f" (n={reg['n']})" if reg.get("n") else ""
    return ((f"{a.panel()}, δείκτες CPI και ECI, τύποι VoC", f"κρίσεις {_crises(CRISIS_YEARS.values(), True)}, παλινδρόμηση{n}" + (f", {folds} κρίσεις ελέγχου εκτός δείγματος" if folds > 1 else ""), EXPLORATORY,
             "λίγες χώρες και κρίσεις, όχι αιτιακό αποτέλεσμα") if a.el else
            (f"{a.panel()}, CPI and ECI scores, VoC types", f"crises of {_crises(CRISIS_YEARS.values(), False)}, regression{n}" + (f", {folds} held-out crises" if folds > 1 else ""), EXPLORATORY,
             "few countries and crises, not a causal result"))


def _quarterly(a: _Answer) -> tuple[str, str, str, str]:
    from .quarterly_resilience import CRISIS_QUARTERS
    r = a.block("resilience_quarterly")
    n = r.get("n_observations")
    return (("Eurostat, τριμηνιαία προστιθέμενη αξία" + (f", {n} παρατηρήσεις" if n else ""), f"{len(CRISIS_QUARTERS)} κρίσεις, διάστημα bootstrap 95% για το R²", EXPLORATORY, "συγκρίνει τύπους VoC, δεν δείχνει αιτία") if a.el else
            ("Eurostat, quarterly value added" + (f", {n} observations" if n else ""), f"{len(CRISIS_QUARTERS)} crises, 95% bootstrap interval for R²", EXPLORATORY, "it compares VoC types and shows no cause"))


def _recovery(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("recovery")
    share = r.get("censored_share")
    part = "" if not isinstance(share, (int, float)) else (f", {G.pct(share, 0)} των επεισοδίων δεν ανέκαμψαν στο διάστημα που εξετάστηκε" if a.el else f", {share:.0%} of the episodes did not recover within the window")
    return (("Eurostat, τριμηνιαία προστιθέμενη αξία", "τρίμηνα μέχρι την προηγούμενη κορυφή, σύγκριση τύπων VoC", EXPLORATORY, "μικρό δείγμα χωρών" + part) if a.el else
            ("Eurostat, quarterly value added", "quarters back to the earlier peak, comparison of VoC types", EXPLORATORY, "small sample of countries" + part))


def _governance(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("governance")
    year, k, n = r.get("year"), len(r.get("indicators") or []), r.get("n_cells")
    return (("δείκτες WGI της Παγκόσμιας Τράπεζας" + (f" ({year})" if year else "") + " και τριμηνιαία ανθεκτικότητα της Eurostat",
             "κύρια συνιστώσα" + (f" των {k} δεικτών" if k else " των δεικτών") + (f", {n} χώρες" if n else ""), EXPLORATORY, "συσχέτιση σε μικρό δείγμα, όχι αιτία") if a.el else
            ("World Bank WGI scores" + (f" ({year})" if year else "") + " and Eurostat quarterly resilience",
             "first principal component" + (f" of the {k} scores" if k else " of the scores") + (f", {n} countries" if n else ""), EXPLORATORY, "a correlation in a small sample, not a cause"))


def _cross_country(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("cross_country")
    y = r.get("n_years")
    return ((a.panel(), "αφαίρεση της κοινής ετήσιας τάσης, έλεγχοι Granger έως 2 υστερήσεις" + (f", {y} έτη" if y else ""), EXPLORATORY, "διόρθωση Bonferroni μόνο για τις υστερήσεις, όχι για το πλήθος των ζευγών, δεν δείχνει αιτιακή σχέση") if a.el else
            (a.panel(), "common yearly trend removed, Granger tests up to 2 lags" + (f", {y} years" if y else ""), EXPLORATORY, "Bonferroni correction for the lags only, not for the number of pairs, it shows no causal relation"))


def _cross_sector(a: _Answer) -> tuple[str, str, str, str]:
    secs = (a.block("cross_sector").get("cross_sector") or {}).get("sectors") or []
    return (("ετήσια πάνελ των κλάδων " + ", ".join(secs), "παλινδρόμηση διάχυσης, έλεγχοι Granger έως 2 υστερήσεις ανά ζεύγος κλάδων", EXPLORATORY, "το υψηλό R² μπορεί να αντανακλά κοινή τάση, δεν δείχνει αιτιακή σχέση") if a.el else
            ("annual panels of sectors " + ", ".join(secs), "spillover regression, Granger tests up to 2 lags for each pair of sectors", EXPLORATORY, "a high R² can reflect a common trend, it shows no causal relation"))


def _convergence(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("convergence")
    y, n = r.get("base_year"), r.get("n_cells")
    return (("κατά κεφαλήν ΑΕΠ" + (f" του {y}" if y else "") + " (Παγκόσμια Τράπεζα) και ταχύτητα ανάκαμψης (Eurostat)", "σύγκριση R² με και χωρίς τους τύπους VoC" + (f", {n} χώρες" if n else ""), EXPLORATORY, "μικρό δείγμα χωρών") if a.el else
            ("GDP per capita" + (f" of {y}" if y else "") + " (World Bank) and recovery speed (Eurostat)", "R² with and without the VoC types" + (f", {n} countries" if n else ""), EXPLORATORY, "small sample of countries"))


def _mc2(a: _Answer) -> tuple[str, str, str, str]:
    r = a.block("mc2_backtest")
    ys = _crises(r.get("crisis_years") or [], a.el) if r.get("crisis_years") else None
    late = r.get("converged") is False
    return (("ετήσιες μεταβολές της προστιθέμενης αξίας του κλάδου", f"{r.get('n_sims')} προσομοιώσεις AR(1) με επαναδειγματοληψία" + (f", έτη κρίσης {ys}" if ys else ""), EXPLORATORY,
             "αφορά προσομοιωμένες διαδρομές" + (", το τυπικό σφάλμα δεν έφτασε το όριο σύγκλισης" if late else "")) if a.el else
            ("annual changes of the sector's value added", f"{r.get('n_sims')} AR(1) simulations with resampling" + (f", crisis years {ys}" if ys else ""), EXPLORATORY,
             "it concerns simulated paths" + (", and the standard error did not reach the convergence limit" if late else "")))


def _mc3(a: _Answer) -> tuple[str, str, str, str]:
    conf = ((a.parts.get("bootstrap_mcs") or {}).get("bootstrap_mcs") or {}).get("mcs", {}).get("confidence")
    return ((a.panel(), "επαναδειγματοληψία χωρών ανά τύπο VoC, διαστήματα 95%" + (f", Model Confidence Set στο {G.pct(conf, 0)}" if isinstance(conf, (int, float)) else ""), EXPLORATORY, "λίγες χώρες σε κάθε τύπο, άρα πλατιά διαστήματα") if a.el else
            (a.panel(), "countries resampled by VoC type, 95% intervals" + (f", Model Confidence Set at {conf:.0%}" if isinstance(conf, (int, float)) else ""), EXPLORATORY, "few countries in each type, so wide intervals"))


def _variables(a: _Answer) -> tuple[str, str, str, str]:
    from . import investment as INV
    r = a.block("variable_analysis")
    flow = INV.result_of(a.parts.get("variable_analysis"))
    if flow:
        done = [x for x in flow["analyses"] if "error" not in x]
        what = _join(list(dict.fromkeys(INV.name(x, a.el) for x in done)), a.el)
        sizes = sorted({x.get("n_countries") or x["n_countries_trend"] for x in done})
        n, secs = f"{sizes[0]}–{sizes[-1]}" if len(sizes) > 1 else str(sizes[0]), flow["completed_sectors"]
        where = (f"κλάδος {secs[0]}" if a.el else f"sector {secs[0]}") if len(secs) == 1 else f"{len(secs)} κλάδοι" if a.el else f"{len(secs)} sectors"
        p0, p1 = flow["trend_period"]
        also = ("· στην επίδειξη, VA_Q και I_RD" if a.el else "; in the showcase, VA_Q and I_RD") if r else ""
        paired = any(x["measure"] is not None for x in done)
        more = (", συσχέτιση ετήσιων ρυθμών μεταβολής, λογαριθμική παλινδρόμηση με σταθερές επιδράσεις χώρας" if a.el else
                ", correlation of annual growth rates, log regression with country fixed effects") if paired else ""
        limit = ("κοινή κίνηση, όχι αιτία" if a.el else "co-movement, not a cause") if paired else "περιγραφικός ρυθμός" if a.el else "a descriptive rate"
        return ((f"EU KLEMS, {what}, {where}, {n} χώρες{also}", f"ρυθμοί τάσης {p0}–{p1}{more}", EXPLORATORY, limit) if a.el else
                (f"EU KLEMS, {what}, {where}, {n} countries{also}", f"trend growth {p0}–{p1}{more}", EXPLORATORY, limit))
    size = (f", {r['n_obs']} παρατηρήσεις, {r['n_countries']} χώρες" if a.el else f", {r['n_obs']} observations, {r['n_countries']} countries") if r.get("n_obs") and r.get("n_countries") else ""
    return (("EU KLEMS, προστιθέμενη αξία (VA_Q) και επενδύσεις σε έρευνα (I_RD)" + size, "λογαριθμική παλινδρόμηση με σταθερές επιδράσεις χώρας", EXPLORATORY, "κοινή κίνηση, όχι αιτία") if a.el else
            ("EU KLEMS, value added (VA_Q) and R&D investment (I_RD)" + size, "log regression with country fixed effects", EXPLORATORY, "co-movement, not a cause"))


def _institutions(a: _Answer) -> tuple[str, str, str, str]:
    return ((a.panel(), "ευαισθησία της προστιθέμενης αξίας στις κρίσεις ανά τύπο VoC, με βάση 1 τον τύπο MME", EXPLORATORY, "μία τιμή ανά τύπο οικονομίας, όχι ανά χώρα") if a.el else
            (a.panel(), "sensitivity of value added to crises by VoC type, with MME as 1", EXPLORATORY, "one value for each type of economy, not by country"))


def _leading(a: _Answer) -> tuple[str, str, str, str]:
    from .leading_diagnostic import indicator_scope
    ok = [x for x in a.parts["leading_diagnostic"]["leading_diag"].get("results") or [] if x.get("usable")]
    what = "· ".join(f"{x['indicator']} ({G._indicator_scope(x.get('scope')) if a.el else indicator_scope(x)})" for x in ok)
    crises = list(dict.fromkeys(c for x in ok for c in (x.get("scope") or {}).get("crises") or []))
    return ((what, "οι έξι μήνες πριν από κάθε κρίση έναντι ήρεμων περιόδων" + (f" ({', '.join(crises)})" if crises else ""), EXPLORATORY, "πολύ λίγες κρίσεις στο δείγμα") if a.el else
            (what.replace("· ", "; "), "the six months before each crisis against calm periods" + (f" ({', '.join(crises)})" if crises else ""), EXPLORATORY, "very few crises in the sample"))


def _rl(a: _Answer) -> tuple[str, str, str, str]:
    r = a.parts["rl_evaluation"]["rl_eval"]
    others = len([k for k in r.get("returns") or {} if k != "maddpg"])
    return (("προσομοιωμένη αγορά", f"{r.get('episodes')} επεισόδια με κοινές αρχικές συνθήκες" + (f", σύγκριση με {others} απλές πολιτικές" if others > 1 else ""), EXPLORATORY, "δεν αφορά πραγματική αγορά, κλάδο ή χώρα") if a.el else
            ("a simulated market", f"{r.get('episodes')} episodes with common starting conditions" + (f", compared with {others} simple policies" if others > 1 else ""), EXPLORATORY, "not about a real market, sector or country"))


def _recommendation(a: _Answer) -> tuple[str, str, str, str]:
    return (("πρόβλεψη, ένδειξη κρίσης, κίνδυνος εφοδιασμού, αποτίμηση και πολιτικές RL του ίδιου κλάδου", "κατάταξη χωρών με αξία προσαρμοσμένη στον κίνδυνο (CE-NPV)", EXPLORATORY, "μεταφέρει τα όρια όλων των εισόδων της") if a.el else
            ("forecast, crisis signal, supply risk, valuation and RL policies of the same sector", "ranking of countries by risk-adjusted value (CE-NPV)", EXPLORATORY, "it carries the limits of all its inputs"))


def _stress(a: _Answer) -> tuple[str, str, str, str]:
    return (("πρόβλεψη και αποτίμηση του ίδιου κλάδου", "προκαθορισμένο σενάριο, όχι τιμές του χρήστη", SCENARIO, "δεν είναι πρόβλεψη") if a.el else
            ("forecast and valuation of the same sector", "a preset scenario, not the user's values", SCENARIO, "it is not a forecast"))


_FACTS = {"resilience_all": _resilience_all, "capital_labour": _capital_labour, "forecast_growth": _forecast, "crisis_nowcast": _nowcast, "supply_chain_risk": _supply,
          "valuation_npv": _valuation, "competition": _competition, "robustness": _robustness, "source_diagnostic": _sources, "resilience": _resilience,
          "quarterly_resilience": _quarterly, "recovery": _recovery, "governance": _governance, "cross_country": _cross_country, "cross_sector": _cross_sector,
          "convergence": _convergence, "mc2_backtest": _mc2, "bootstrap_mcs": _mc3, "variable_analysis": _variables, "institutions": _institutions,
          "leading_diagnostic": _leading, "rl_evaluation": _rl, "full_recommendation": _recommendation, "stress_test": _stress}


def facts(parts: list[dict[str, Any]], c: dict[str, Any]) -> list[dict[str, str]]:
    """One record for every workflow of the answer that ran, by itself or inside the showcase: data, parameters, kind, limits."""
    from .coverage import label
    el = c["language"] == "el"
    a = _Answer(parts, c["executed_workflows"], el)
    gone = {m["workflow"] for m in c["not_executed"]}
    out = []
    for w in dict.fromkeys([*c["executed_workflows"], *c["also_covered"]]):
        if w in _FACTS and w not in gone:
            data, params, kind, limits = _FACTS[w](a)
            out.append({"workflow": w, "label": label(w, el), "data": data, "parameters": params, "kind": kind, "limits": limits})
    return out


def facts_section(parts: list[dict[str, Any]], c: dict[str, Any]) -> str:
    el = c["language"] == "el"
    rows = facts(parts, c)
    if not rows:
        return ""
    L = [FACTS_EL if el else FACTS_EN, _KINDS[0 if el else 1]]
    if c["unapplied_scenario_inputs"] and not any(r["kind"] == SCENARIO for r in rows):
        L.append("Κανένα αποτέλεσμα δεν είναι scenario-based, γιατί το σενάριο της ερώτησης δεν εφαρμόστηκε." if el else "No result is scenario-based, because the scenario of the question was not applied.")
    if "showcase" in c["executed_workflows"]:
        L.append("Η επίδειξη πλαισίου δεν έχει δική της ανάλυση. Οι ροές που περιέχει αναφέρονται μία μία." if el else "The framework showcase has no analysis of its own. The workflows inside it are listed one by one.")
    names = ("Δεδομένα", "Παράμετροι", "Είδος", "Όρια") if el else ("Data", "Parameters", "Kind", "Limits")
    L += [f"• {r['label']}. {names[0]}: {r['data']}. {names[1]}: {r['parameters']}. {names[2]}: {r['kind']}. {names[3]}: {r['limits']}." for r in rows]
    return "\n".join(L)


def sector_section(question: str, parts: list[dict[str, Any]], c: dict[str, Any]) -> str:
    """One line per sector with the values of the workflows that report by sector, side by side. Values are copied."""
    from . import country_request as CR
    from . import investment as INV
    el = c["language"] == "el"
    done = {p["skill_id"]: p for p in parts if p["skill_id"] in c["executed_workflows"]}
    rs = {s["sector"]: s for s in ((done.get("resilience_all") or {}).get("resilience_all") or {}).get("sectors") or [] if s.get("status") == "completed"}
    cl = {s["sector"]: s for s in ((done.get("capital_labour") or {}).get("capital_labour") or {}).get("sectors") or [] if s.get("status") == "completed"}
    flow = INV.result_of(done.get("variable_analysis"))
    iv: dict[str, list[dict[str, Any]]] = {}
    for x in flow.get("analyses") or []:
        if "error" not in x:
            iv.setdefault(x["sector"], []).append(x)
    secs = [s for s in c["analyzed_sectors"] if s in rs or s in cl or (s in iv and INV.several(flow))]
    if not secs:
        return ""
    asked = CR.extract(question)[:1]
    own = {}
    if asked and rs:
        own = {r["sector"]: r["values"]["mean_drawdown"] for r in CR.values(done["resilience_all"], asked[0]) or [] if r["values"]}
    pct = (lambda x: G.pct(x)) if el else (lambda x: f"{100 * x:.1f}%")
    g = G._g if el else (lambda x: "n/a" if x is None else f"{100 * x:+.2f}%")
    who = CR.name(asked[0], el) if asked else ""
    # the order of the resilience comparison: from the smallest fall to the largest
    secs.sort(key=lambda s: rs[s]["resilience_level"]["mean_drawdown"] if s in rs else float("inf"))
    L = [SUMMARY_EL if el else SUMMARY_EN,
         ("Από τη μικρότερη στη μεγαλύτερη μέση πτώση της προστιθέμενης αξίας στις κρίσεις. Κεφάλαιο και απασχόληση: ετήσιοι ρυθμοί τάσης. Οι υπόλοιπες ροές αφορούν έναν κλάδο ή ομάδες χωρών και δεν μπαίνουν στη σύγκριση." if rs else
          "Κεφάλαιο και απασχόληση: ετήσιοι ρυθμοί τάσης. Οι υπόλοιπες ροές αφορούν έναν κλάδο ή ομάδες χωρών και δεν μπαίνουν στη σύγκριση.") if el else
         ("From the smallest to the largest mean fall of value added in the crises. Capital and employment: annual trend growth. The other workflows concern one sector or groups of countries and are not part of the comparison." if rs else
          "Capital and employment: annual trend growth. The other workflows concern one sector or groups of countries and are not part of the comparison.")]
    for s in secs:
        bits = []
        if s in rs:
            bits.append((f"μέση πτώση {pct(rs[s]['resilience_level']['mean_drawdown'])}" if el else f"mean fall {pct(rs[s]['resilience_level']['mean_drawdown'])}")
                        + (f" ({who} {pct(own[s])})" if s in own else ""))
            r2 = (rs[s].get("explanatory_power") or {}).get("r2")
            if r2 is not None:
                bits.append(f"R² {G.num(r2, 3) if el else f'{r2:.3f}'}")
        if s in cl:
            v = cl[s]["growth_per_year"]
            bits.append(f"κεφάλαιο {g(v['capital'])}, απασχόληση {g(v['employment'])}" if el else f"capital {g(v['capital'])}, employment {g(v['employment'])}")
        if iv.get(s) and iv[s][0].get("investment_trend") is not None:
            bits.append(f"πραγματικές επενδύσεις {g(iv[s][0]['investment_trend'])}" if el else f"real investment {g(iv[s][0]['investment_trend'])}")
        if any(x.get("evidence_class") not in (OBSERVED, None) for x in (rs.get(s), cl.get(s)) if x):
            bits.append("με συνθετικές τιμές" if el else "with synthetic values")
        L.append(f"• {'κλάδος' if el else 'sector'} {s}: " + ", ".join(bits))
    return "\n".join(L)


def sections(question: str, parts: list[dict[str, Any]] | None, c: dict[str, Any]) -> str:
    """The sections that a general request asks for (``c["reports"]``), or nothing."""
    asked = set(c.get("reports") or []) if parts else set()
    out = []
    if asked & {"report_data_parameters", "report_evidence_kind", "report_uncertainty"}:
        out.append(facts_section(parts, c))
    if "report_sector_summary" in asked:
        out.append(sector_section(question, parts, c))
    return "\n\n".join(x for x in out if x)
