"""Greek answers for the deterministic workflows, WRITTEN from the structured results.

These answers used to be English text passed through a language model for translation, which introduced
misspelt words, stray code fences and once a stronger claim than the source made. Every sentence below is
fixed text with values copied from the same structured result the English text is written from, so no model
is involved and nothing needs repairing. Numbers use the Greek decimal comma; NACE codes, variable codes and
R² are never altered.
"""
from __future__ import annotations

from typing import Any

from . import nace

SECTIONS_EL = {
    "A": "Γεωργία, δασοκομία και αλιεία", "B": "Ορυχεία και λατομεία", "C": "Μεταποίηση",
    "D": "Ηλεκτρισμός και φυσικό αέριο", "E": "Ύδρευση και διαχείριση αποβλήτων", "F": "Κατασκευές",
    "G": "Χονδρικό και λιανικό εμπόριο", "H": "Μεταφορά και αποθήκευση", "I": "Καταλύματα και εστίαση",
    "J": "Ενημέρωση και επικοινωνία", "K": "Χρηματοπιστωτικές και ασφαλιστικές δραστηριότητες",
    "L": "Διαχείριση ακίνητης περιουσίας", "M": "Επαγγελματικές, επιστημονικές και τεχνικές δραστηριότητες",
    "N": "Διοικητικές και υποστηρικτικές δραστηριότητες", "O": "Δημόσια διοίκηση και άμυνα", "P": "Εκπαίδευση",
    "Q": "Υγεία και κοινωνική μέριμνα", "R": "Τέχνες, διασκέδαση και ψυχαγωγία", "S": "Άλλες υπηρεσίες",
}
BANDS_EL = {
    "C10-C12": "Τρόφιμα, ποτά και καπνός", "D-E": "Ενέργεια, ύδρευση και απόβλητα", "J62-J63": "Πληροφορική",
    "M-N": "Επαγγελματικές και διοικητικές δραστηριότητες", "O-Q": "Δημόσια διοίκηση, εκπαίδευση και υγεία",
    "R-S": "Τέχνες, ψυχαγωγία και άλλες υπηρεσίες",
}
COUNTRY_EL = {
    "AUT": "Αυστρία", "BEL": "Βέλγιο", "DNK": "Δανία", "FIN": "Φινλανδία", "DEU": "Γερμανία", "NLD": "Ολλανδία",
    "SWE": "Σουηδία", "FRA": "Γαλλία", "ITA": "Ιταλία", "ESP": "Ισπανία", "PRT": "Πορτογαλία", "GRC": "Ελλάδα",
    "BGR": "Βουλγαρία", "HRV": "Κροατία", "CZE": "Τσεχία", "EST": "Εσθονία", "HUN": "Ουγγαρία", "LVA": "Λετονία",
    "LTU": "Λιθουανία", "POL": "Πολωνία", "ROU": "Ρουμανία", "SVK": "Σλοβακία", "SVN": "Σλοβενία",
}
MANY = 8                                 # above this many sectors, per-sector details beyond the level go on one line
NOT_ESTIMABLE_EL = "Δεν εκτιμάται με τα διαθέσιμα δεδομένα"


def sector_name(code: str) -> str:
    if code in SECTIONS_EL:
        return SECTIONS_EL[code]
    if code in BANDS_EL:
        return BANDS_EL[code]
    return f"υποκλάδος του {code[0]}, {SECTIONS_EL[code[0]]}" if code[:1] in SECTIONS_EL else code


def country(code: str) -> str:
    return COUNTRY_EL.get(code, code)


def num(x: Any, nd: int | None = None) -> str:
    if x is None:
        return "μ.δ."
    s = f"{x:.{nd}f}" if nd is not None else str(x)
    return s.replace(".", ",")


def pct(x: float | None, nd: int = 1, signed: bool = False) -> str:
    if x is None:
        return "μ.δ."
    v = 100 * float(x)
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    return (f"{v:+.{nd}f}%" if signed else f"{v:.{nd}f}%").replace(".", ",")


def _klados(codes: list[str]) -> str:
    return ("κλάδος " if len(codes) == 1 else "κλάδοι ") + ", ".join(codes)


# --------------------------------------------------------------- resilience by sector
_REASON_EL = (
    ("the source workbook has no value-added rows", "το αρχείο δεδομένων δεν έχει παρατηρήσεις προστιθέμενης αξίας"),
    ("too few cells with data", "πολύ λίγες χώρες με δεδομένα"), ("no countries with data", "καμία χώρα με δεδομένα"),
    ("unsupported sector code", "μη υποστηριζόμενος κωδικός κλάδου"), ("analysis error", "σφάλμα ανάλυσης"),
)


def reason(text: str | None) -> str:
    t = text or ""
    return next((el for en, el in _REASON_EL if en in t), t or "άγνωστη αιτία")


def resilience_all(res: dict[str, Any]) -> str:
    done = [s for s in res["sectors"] if s["status"] == "completed"]
    obs = [s for s in done if s["evidence_class"] == "observed"]
    exp = [s for s in done if s["evidence_class"] != "observed"]
    req = res["requested_sectors"]
    L: list[str] = []
    bad = ", ".join(f"κλάδος {f['sector']} ({reason(f['reason'])})" for f in res["failed_sectors"])
    if res["status"] == "failed":
        return f"Διακλαδική θεσμική ανθεκτικότητα: κανένας ζητούμενος κλάδος δεν αναλύθηκε ({bad})."
    head = "Διακλαδική θεσμική ανθεκτικότητα"
    L.append(f"{head}: αναλύθηκαν και οι {len(req)} κλάδοι που ζητήθηκαν." if res["status"] == "complete" and len(req) > 1
             else f"{head}: αναλύθηκε ο κλάδος που ζητήθηκε." if res["status"] == "complete"
             else f"{head}, μερικό αποτέλεσμα: αναλύθηκαν {len(done)} από {len(req)} κλάδους. Δεν αναλύθηκαν: {bad}.")
    L.append((f"Παρατηρήσεις: {len(obs)} κλάδοι στηρίζονται εξ ολοκλήρου σε πραγματικά δεδομένα" if len(obs) != 1
              else "Παρατηρήσεις: 1 κλάδος στηρίζεται εξ ολοκλήρου σε πραγματικά δεδομένα")
             + (f" και {len(exp)} εν μέρει σε συνθετικές τιμές. Συγκρίνονται μόνο οι πρώτοι." if exp else "."))
    cmp_ = res["comparison"]
    by = {s["sector"]: s for s in obs}
    if not obs:
        L += ["", "Κανένας κλάδος δεν στηρίζεται εξ ολοκλήρου σε παρατηρήσεις, οπότε δεν γίνεται σύγκριση."]
    else:
        lv = cmp_["ranked_by_resilience_level"]
        L += ["", "## Επίπεδο ανθεκτικότητας",
              "Μετρά πόσο έπεσε η πραγματική προστιθέμενη αξία γύρω από τις κρίσεις. Μικρότερη πτώση σημαίνει μεγαλύτερη ανθεκτικότητα."]
        L += [f"• κλάδος {r['sector']} ({sector_name(r['sector'])}): μέση πτώση {pct(r['mean_drawdown'])}" for r in lv]
        if len(lv) >= 2:
            L.append(f"Η μικρότερη μέση πτώση είναι στον κλάδο {lv[0]['sector']} και η μεγαλύτερη στον κλάδο {lv[-1]['sector']}. Η βαθμολογία "
                     "0–100 κανονικοποιείται μέσα σε κάθε κλάδο, γι’ αυτό μεταξύ κλάδων συγκρίνεται μόνο η μέση πτώση.")
        r2s = cmp_["ranked_by_r2"]
        L += ["", "## Ερμηνευτική ικανότητα του θεσμικού υποδείγματος (R²)",
              "Το R² δείχνει πόσο καλά περιγράφει το υπόδειγμα (CPI, ECI, τύποι VoC) τις διαφορές ανάμεσα στις χώρες, μέσα στο ίδιο δείγμα. "
              "Δεν είναι επίπεδο ανθεκτικότητας, ούτε μερίδιο εξάρτησης, ούτε ένδειξη αιτιότητας."]
        many = len(obs) > MANY
        if many:                                  # nineteen bullets three times over is not readable: one line, same values
            L.append(", ".join(f"κλάδος {r['sector']} R²={num(r['r2'], 3)}" for r in r2s) + ".")
        else:
            L += [f"• κλάδος {r['sector']}: R²={num(r['r2'], 3)}" + (f", n παλινδρόμησης = {by[r['sector']]['explanatory_power']['n_regression']}"
                                                                   if by[r["sector"]]["explanatory_power"]["n_regression"] is not None else "") for r in r2s]
        none = [s["sector"] for s in obs if s["explanatory_power"]["r2"] is None]
        if none:
            L.append(f"Δεν υπάρχει R² για: {_klados(none)}.")
        het = cmp_["heterogeneity"]
        L += ["", "## Δείγμα και περιορισμοί"]
        gaps = [s for s in obs if s["data_coverage"] and s["data_coverage"]["source_rows"] != s["data_coverage"]["panel_rows"]]
        if many and not gaps:
            L.append("Κάθε κλάδος έχει πλήρη κάλυψη πηγής στο ετήσιο πάνελ.")
        for s in gaps if many else obs:
            cv, most, least = s["data_coverage"], s["most_resilient_countries"][:1], s["least_resilient_countries"][:1]
            L.append(f"• κλάδος {s['sector']}: πίνακας {s['sample']['n_countries']} χωρών"
                     + (f", παρατηρήσεις πηγής {cv['source_rows']} από {cv['panel_rows']}" if cv else "")
                     + (f", μεγαλύτερη ανθεκτικότητα {country(most[0]['country'])} ({most[0]['voc']})" if most else "")
                     + (f", μικρότερη {country(least[0]['country'])} ({least[0]['voc']})" if least else ""))
        ns = het["n_regression_range"]
        if ns and len(obs) > 1:
            L.append(f"Οι παλινδρομήσεις έχουν ίδιο μέγεθος δείγματος (n = {ns[0]})." if ns[0] == ns[1]
                     else f"Τα δείγματα των παλινδρομήσεων διαφέρουν (n από {ns[0]} έως {ns[1]}).")
        if len(obs) > 1:
            L.append(("Η εξειδίκευση του υποδείγματος είναι κοινή" if het["same_specification"] and het["specifications"]
                      else "Η εξειδίκευση του υποδείγματος διαφέρει μεταξύ κλάδων, άρα τα R² συγκρίνονται δυσκολότερα")
                     + (" και καλύπτεται ο ίδιος αριθμός κρίσεων." if het["same_crisis_coverage"] else " και η κάλυψη των κρίσεων διαφέρει."))
            ov = het["overlapping_sectors"]
            if ov:
                L.append("Επικαλυπτόμενοι κλάδοι, όχι ανεξάρτητες παρατηρήσεις: " + (", ".join(f"{a} και {b}" for a, b in ov) if len(ov) <= 6
                         else f"{len(ov)} ζεύγη, στα δομημένα αποτελέσματα") + ".")
    if exp:
        L += ["", "## Διερευνητικά αποτελέσματα",
              "Σε αυτούς τους κλάδους μπαίνουν συνθετικές τιμές. Μένουν έξω από κάθε σύγκριση και κατάταξη."]
        L += [f"• κλάδος {s['sector']} ({sector_name(s['sector'])}), διερευνητικό: μέση πτώση {pct(s['resilience_level']['mean_drawdown'])}, "
              f"R²={num(s['explanatory_power']['r2'], 3)}" + (f", παρατηρήσεις πηγής {s['data_coverage']['source_rows']} από {s['data_coverage']['panel_rows']}"
                                                              if s["data_coverage"] else "") for s in exp]
    L += ["", "Η ανάλυση δίνει p-values των συντελεστών, όχι διάστημα εμπιστοσύνης για το R². Τα αποτελέσματα είναι περιγραφικά, από λίγες χώρες "
              "και λίγες κρίσεις, και δεν τεκμηριώνουν αιτιακό μηχανισμό."]
    return "\n".join(L)


# --------------------------------------------------------------- capital and labour
CATEGORY_EL = {
    "capital_up_labour_down": "κεφάλαιο πάνω, απασχόληση κάτω", "capital_up_labour_up": "και τα δύο πάνω",
    "capital_down_labour_down": "και τα δύο κάτω", "capital_down_labour_up": "κεφάλαιο κάτω, απασχόληση πάνω",
    "indeterminate": "χωρίς σαφή κατεύθυνση",
}


def _g(x: float | None) -> str:
    return "μ.δ." if x is None else f"{100 * x:+.2f}%".replace(".", ",")


def capital_labour(res: dict[str, Any], asks_proxy: bool = False) -> str:
    done = [r for r in res["sectors"] if r["status"] == "completed"]
    obs = [r for r in done if r["evidence_class"] == "observed"]
    exp = [r for r in done if r["evidence_class"] != "observed"]
    p0, p1 = res["period"]
    if not done:
        return (f"Κοινές κινήσεις κεφαλαίου και εργασίας: δεν υπάρχει διαθέσιμο αποτέλεσμα για τους κλάδους που ζητήθηκαν. Δεν χρησιμοποιήθηκαν "
                f"συνθετικές τιμές. Υποκατάσταση: {NOT_ESTIMABLE_EL}. Επιδεκτικότητα στην αυτοματοποίηση: δεν αξιολογείται.")
    L = [f"Κοινές κινήσεις κεφαλαίου και εργασίας, {p0}–{p1} (EU KLEMS). Δίνεται ο μέσος ετήσιος ρυθμός τάσης, ως διάμεσος των χωρών. Το κεφάλαιο "
         "είναι το πραγματικό απόθεμα, όχι η ροή των επενδύσεων."]
    if res["status"] == "partial":
        L.append(f"Μερικό αποτέλεσμα: αναλύθηκαν {len(done)} από {len(res['requested_sectors'])} κλάδους. Δεν αναλύθηκαν: "
                 + ", ".join(f"κλάδος {f['sector']}" for f in res["failed_sectors"]) + ".")
    for r in obs:
        g = r["growth_per_year"]
        L.append(f"• κλάδος {r['sector']} ({sector_name(r['sector'])}): κεφάλαιο {_g(g['capital'])}, απασχόληση {_g(g['employment'])}, ώρες {_g(g['hours'])}, "
                 f"πραγματική προστιθέμενη αξία {_g(g['value_added'])}. Κατεύθυνση: {CATEGORY_EL[r['co_movement']['category']]} "
                 f"({r['sample']['n_countries']} χώρες).")
    down = [r["sector"] for r in obs if r["co_movement"]["output_decline"]]
    if down:
        L.append(f"Στους κλάδους {', '.join(down)} πέφτει και η πραγματική προστιθέμενη αξία, οπότε η πτώση της απασχόλησης δεν αποδίδεται σε υποκατάσταση."
                 if len(down) > 1 else
                 f"Στον κλάδο {down[0]} πέφτει και η πραγματική προστιθέμενη αξία, οπότε η πτώση της απασχόλησης δεν αποδίδεται σε υποκατάσταση.")
    if exp:
        L.append(f"Διερευνητικά, με συνθετικές τιμές, εκτός σύγκρισης: {_klados([r['sector'] for r in exp])}.")
    c = (res.get("comparison") or {}).get("correlation")
    if c and c.get("value") is not None:
        from .capital_labour import MIN_SECTORS_FOR_RHO as least
        L.append(f"Με {c['n']} κλάδους δεν δίνεται συσχέτιση κατάταξης ανάμεσα στην αύξηση κεφαλαίου και στην αύξηση απασχόλησης. Χρειάζονται τουλάχιστον {least}."
                 if c["n"] < least else
                 f"Σε {c['n']} κλάδους, η συσχέτιση κατάταξης της αύξησης κεφαλαίου με την αύξηση απασχόλησης είναι {num(c['value'], 2)}. "
                 "Είναι περιγραφική συσχέτιση, όχι ελαστικότητα υποκατάστασης.")
    L += ["", f"Οι κοινές κινήσεις δεν δείχνουν υποκατάσταση, αυτοματοποίηση ή αιτιακή επίδραση. Ελαστικότητα υποκατάστασης: {NOT_ESTIMABLE_EL}, γιατί δεν "
              "υπάρχει κόστος χρήσης κεφαλαίου. Επιδεκτικότητα στην αυτοματοποίηση: δεν αξιολογείται, γιατί δεν υπάρχει κατάλληλη μεταβλητή."]
    if asks_proxy:
        L.append("Για ρομπότ, περιεχόμενο εργασιών ή έκθεση στην τεχνητή νοημοσύνη δεν υπάρχει μεταβλητή στα δεδομένα.")
    return "\n".join(L)


# --------------------------------------------------------------- showcase
_BLOCK_EL = {
    "forecast": "πρόβλεψη ανάπτυξης", "nowcast": "ένδειξη κρίσης", "supply_chain": "εφοδιαστική αλυσίδα", "cross_sector": "διάχυση μεταξύ κλάδων",
    "valuation": "αποτίμηση", "competition": "ανταγωνισμός", "robustness": "οικονομετρικοί έλεγχοι", "source_diagnostic": "διάγνωση πηγών",
    "resilience_annual": "ετήσια ανθεκτικότητα", "resilience_walkforward": "ανθεκτικότητα εκτός δείγματος", "resilience_quarterly": "τριμηνιαία ανθεκτικότητα",
    "recovery": "ταχύτητα ανάκαμψης", "governance": "διακυβέρνηση", "cross_country": "διάχυση μεταξύ χωρών", "convergence": "σύγκλιση",
    "mc2_backtest": "backtest κρίσεων (MC-2)", "mc3_bootstrap": "διαστήματα bootstrap (MC-3)", "variable_analysis": "οικονομετρική ανάλυση μεταβλητών",
}
_STANCE_EL = {"ABANDON": "ABANDON (καμία είσοδος δεν συνιστάται τώρα)", "HOLD": "HOLD (όχι άμεση είσοδος)", "EXERCISE": "EXERCISE (είσοδος)"}
_DIRECTION_EL = {
    "higher governance → more resilient": "υψηλότερη διακυβέρνηση συμβαδίζει με μεγαλύτερη ανθεκτικότητα",
    "higher governance → less resilient": "υψηλότερη διακυβέρνηση συμβαδίζει με μικρότερη ανθεκτικότητα", "no clear direction": "χωρίς σαφή κατεύθυνση",
}
_CONVERGENCE_EL = {"institutions add signal beyond convergence": "οι θεσμοί προσθέτουν πληροφορία πέρα από τη σύγκλιση",
                   "convergence (GDP per capita) beats institutions": "το αρχικό κατά κεφαλήν ΑΕΠ εξηγεί περισσότερο από τους θεσμούς",
                   "neither explains much": "ούτε το αρχικό κατά κεφαλήν ΑΕΠ ούτε οι θεσμοί εξηγούν πολλά"}


def _money(x: Any) -> str:
    return f"{float(x):,.1f}".replace(",", " ").replace(".", ",").replace(" ", ".") + " εκατ. €"


def showcase(sh: dict[str, Any], skip: tuple[str, ...] = ()) -> str:
    """The showcase in words. ``skip``: steps whose own workflow answers elsewhere in the same answer."""
    from .coverage import step_problem
    blocks = sh.get("blocks") or {}
    no = [b for b, v in blocks.items() if step_problem(b, v) is not None]
    sec = sh.get("sector")
    L = [f"Επίδειξη πλαισίου στον κλάδο {sec} ({sector_name(sec)}). Αποτέλεσμα έδωσαν {len(blocks) - len(no)} από {len(blocks)} βήματα. Η ολοκλήρωση ενός βήματος δεν "
         "αποτελεί επιστημονική επικύρωση. Μέρος των εισόδων είναι προσομοιωμένο ή συνθετικό."]
    v = sh.get("verdict")
    if v:
        L.append(f"• Στάση πολιτικής: {_STANCE_EL.get(v['stance'], v['stance'])}. "
                 + (f"Λιγότερο δυσμενής επιλογή: {country(v['least_bad'])}." if v.get("defensive") and v.get("least_bad") else
                    f"Πρώτη χώρα: {country(v['cell'])}." if v.get("cell") else ""))
    L += [line for _, line in showcase_findings(sh, skip)]
    if no:
        L.append("• Δεν έδωσαν αποτέλεσμα: " + ", ".join(_BLOCK_EL.get(b, b) for b in no) + ".")
    return "\n".join(L)


def showcase_findings(sh: dict[str, Any], skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(output id, line) for every output of every step that gave a result. No output is left out in silence: one that a step
    computed and has no line here is caught by core/request_plan.py."""
    from .request_plan import step_values
    out: list[tuple[str, str]] = []
    for step, block in (sh.get("blocks") or {}).items():
        if not block.get("ok") or step in skip:
            continue
        for output, v in step_values(step, block.get("result")).items():
            if v is None:
                continue
            try:
                out.append((output, "• " + (_failed_el(output, v["error"]) if "error" in v else _FINDING_EL[output](v))))
            except (KeyError, IndexError, TypeError, AttributeError):      # an unusual result: no line, and the request plan reports the omission
                continue
    return out


def _failed_el(output: str, error: str) -> str:
    from .coverage import public_message
    from .request_plan import OUTPUT_LABELS
    name = OUTPUT_LABELS[output][0]
    return f"{name[:1].upper()}{name[1:]}: δεν έδωσε αποτέλεσμα («{public_message(error).rstrip('. ')}»)."


def _fixed_game(v: dict[str, Any]) -> str:
    from .game_context import fixed_game_equilibria
    return (f"Ισορροπία Nash: το σταθερό παίγνιο του KAIROS (EXPAND, HOLD, EXIT) {fixed_game_equilibria({'nash_equilibria': v['equilibria']}, True)}, "
            f"σε επίπεδο κρίσης {num(v['crisis_level'])}. Οι αποδοχές ορίζονται από το σύστημα, δεν είναι εκτιμήσεις, και δεν αναζητήθηκαν ισορροπίες σε μικτές στρατηγικές.")


def _vecm(v: dict[str, Any]) -> str:
    vec = "· ".join(f"{n} {num(b)}" for n, b in zip(v.get("variables") or [], v["cointegration_vector"]))
    return (f"Έλεγχοι robustness, VECM ({country(v['country'])}, n={v['n']}): διάνυσμα συνολοκλήρωσης {vec}, ταχύτητα προσαρμογής της πρώτης μεταβλητής "
            f"{num(v['alpha_adjustment'][0])}. Η μία σχέση συνολοκλήρωσης ορίζεται εκ των προτέρων.")


def _sources(v: dict[str, Any]) -> str:
    keep = ", ".join(v["keep"])
    return (f"Συμβολή των πηγών του nowcast ({v['n_sources']} πηγές): " + (f"ξεχωριστή πληροφορία δίνουν {keep}." if keep else "καμία δεν δίνει σαφώς ξεχωριστή πληροφορία.")
            + " Μερίδιο διακύμανσης που δεν εξηγούν οι άλλες πηγές: " + "· ".join(f"{n} {num(x)}" for n, x in v["unique_variance"].items()) + ".")


def _network(v: dict[str, Any]) -> str:
    top, lead = v.get("strongest_pair"), v.get("leader")
    return (f"Διάχυση μεταξύ χωρών ({v['countries']} χώρες, χωρίς την κοινή ευρωπαϊκή τάση): {v['n_significant_links']} στατιστικά σημαντικές σχέσεις Granger"
            + (f", οι περισσότερες από {country(lead['country'])} ({lead['leads_n']})" if lead else "") + "."
            + (f" Ισχυρότερη συσχέτιση: {country(top['a'])} και {country(top['b'])} ({num(top['corr'])})." if top else "") + " Δεν δείχνει αιτιακή επίδραση.")


_WALK_EL = {"generalizes (institutional signal predicts unseen crises)": "το θεσμικό σήμα προβλέπει τη σειρά των χωρών και σε κρίση που δεν είχε δει",
            "weak generalization": "ασθενής γενίκευση", "does not generalize out-of-sample": "δεν γενικεύεται εκτός δείγματος"}
# output of a showcase step -> its line, from the numbers of core/request_plan.py::step_values
_FINDING_EL: dict[str, Any] = {
    "growth_forecast": lambda v: (f"Πρόβλεψη ανάπτυξης: υψηλότερη {country(v['highest']['country'])} ({pct(v['highest']['value'], signed=True)}), "
                                  f"χαμηλότερη {country(v['lowest']['country'])} ({pct(v['lowest']['value'], signed=True)})."),
    "crisis_probability": lambda v: f"Ένδειξη κρίσης: μέση πιθανότητα {pct(v['mean'], 0)} σε {v['countries']} χώρες, {v['elevated']} σε αυξημένη επιφυλακή.",
    "supply_risk_index": lambda v: (f"Εφοδιαστική αλυσίδα: υψηλότερος δείκτης κινδύνου {country(v['highest']['country'])} ({num(v['highest']['value'])} στα 100). "
                                    "Τα μερίδια προμηθευτών είναι προσομοιωμένα."),
    "sector_spillovers": lambda v: f"Διάχυση μεταξύ κλάδων: R²={num(v['r2'])}, {v['significant_granger_links']} στατιστικά σημαντικές σχέσεις Granger.",
    "expanded_npv": lambda v: (f"Αποτίμηση: μεγαλύτερη διευρυμένη NPV {country(v['highest']['country'])} ({_money(v['highest']['value'])}). Η απόλυτη NPV ακολουθεί το "
                               "μέγεθος του κλάδου."),
    "fixed_game_nash": _fixed_game,
    "rl_stance": lambda v: f"Ανταγωνισμός, στάση της πολιτικής RL (όχι της ισορροπίας του παιγνίου): {v['recommended_competitive_stance']}.",
    "robustness_fmols": lambda v: (f"Έλεγχοι robustness, FMOLS ({country(v['country'])}, n={v['n']}): μακροχρόνιοι συντελεστές {num(v['betas'][0])} για την απασχόληση και "
                                   f"{num(v['betas'][1])} για τις επενδύσεις, R²={num(v['r2'])}."),
    "robustness_vecm": _vecm,
    "robustness_gmm": lambda v: (f"Έλεγχοι robustness, GMM Arellano–Bond (όλες οι χώρες, n={v['n']}): συντελεστής υστέρησης {num(v['persistence_rho'])}"
                                 + (f", p={num(v['pvalues']['d_lag_dep'])}" if (v.get("pvalues") or {}).get("d_lag_dep") is not None else "") + "."),
    "robustness_hansen": lambda v: (f"Έλεγχοι robustness, κατώφλι Hansen (όλες οι χώρες, n={v['n']}): κατώφλι επενδύσεων {num(v['gamma_star'])} σε εθνικό νόμισμα, κλίση της απασχόλησης "
                                    f"{num(v['regime_low_slope'])} κάτω και {num(v['regime_high_slope'])} πάνω από αυτό, F={num(v['f_stat'])}."),
    "source_contribution": _sources,
    "annual_resilience": lambda v: f"Ετήσια θεσμική ανθεκτικότητα: R²={num(v['r2'])}, υψηλότερη μέση βαθμολογία ο τύπος {v.get('most_resilient_voc', 'μ.δ.')}.",
    "walk_forward": lambda v: (f"Ανθεκτικότητα εκτός δείγματος ({v['held_out_crises']} κρίσεις ελέγχου): μέση συσχέτιση κατάταξης {num(v['mean_spearman_rho'])}, "
                               f"{_WALK_EL.get(v.get('verdict') or '', 'χωρίς χαρακτηρισμό')}. Το δείγμα είναι μικρό."),
    "quarterly_r2": lambda v: (f"Τριμηνιαία ανθεκτικότητα (n={v.get('n_observations')}): R²={num(v['r2'])}, διάστημα 95% [{num(v.get('r2_ci_low'))}· "
                               f"{num(v.get('r2_ci_high'))}]."),
    "recovery_speed": lambda v: f"Ταχύτητα ανάκαμψης: R²={num(v['r2'])}.",
    "governance_r2": lambda v: (f"Διακυβέρνηση (WGI): R²={num(v['r2_governance_index'])}, "
                                f"{_DIRECTION_EL.get((v.get('direction') or '').lower(), 'συσχέτιση χωρίς αιτιακή ερμηνεία')}."),
    "country_network": _network,
    "convergence_verdict": lambda v: (f"Σύγκλιση: {_CONVERGENCE_EL.get(v['verdict'], v['verdict'])}"
                                      + (f" (αύξηση του R² από τους τύπους VoC: {num(v['delta_r2_voc_beyond_gdp'])})" if v.get("delta_r2_voc_beyond_gdp") is not None else "") + "."),
    "mc2_metrics": lambda v: (f"Backtest κρίσεων (MC-2, {v['n_sims']} προσομοιώσεις): εντοπισμός {pct(v['detection_rate'], 0)}, "
                              f"ψευδείς συναγερμοί {pct(v['fp_rate'], 0)}."),
    "mc3_intervals": lambda v: ("Διαστήματα bootstrap 95% (MC-3) της μέσης βαθμολογίας ανθεκτικότητας: "
                                + ", ".join(f"{k} {num(d['mean'])} [{num(d['ci_low'])}· {num(d['ci_high'])}]" for k, d in v["by_voc"].items()) + "."),
    "variable_pair": lambda v: (f"Μεταβλητές {v['pair'].replace(' vs ', ' και ')}: ελαστικότητα {num(v.get('fe_loglog_elasticity'))}, συσχέτιση επιπέδων "
                                f"{num(v.get('level_correlation'))}. Περιγράφουν κοινή κίνηση, όχι αιτία."),
}


def robustness(rb: dict[str, Any]) -> str | None:
    """The four checks of the robustness suite, one line each. A check without a result is named with the module's own reason."""
    from .request_plan import step_values
    v = {k: x for k, x in step_values("robustness", {"robustness": rb}).items() if x is not None}
    if not v:
        return None
    sec = rb.get("sector")
    return (f"Οικονομετρικοί έλεγχοι στον κλάδο {sec} ({sector_name(sec)}).\n"
            + "\n".join("• " + (_failed_el(k, x["error"]) if "error" in x else _FINDING_EL[k](x)) for k, x in v.items())
            + "\nΔεν περιλαμβάνουν σφάλματα HC3, αφαίρεση μίας χώρας ή bootstrap του θεσμικού υποδείγματος.")


# --------------------------------------------------------------- single-sector summaries
def _sec(state: dict[str, Any], result: dict[str, Any]) -> str:
    return (result.get("sectors_used") or [state.get("sector")])[0]


# core/supply_chain.py: the first tier, from the top, whose modelled variance passes its limit; Tier-1 when none does
_TIER_EL = {"Tier-3": "ενίσχυση της διακύμανσης πάνω από το όριο ως την τρίτη βαθμίδα προμηθευτών",
            "Tier-2": "ενίσχυση της διακύμανσης πάνω από το όριο ως τη δεύτερη βαθμίδα προμηθευτών",
            "Tier-1": "ενίσχυση της διακύμανσης κάτω από τα όρια στη δεύτερη και στην τρίτη βαθμίδα"}


def supply_chain(state: dict[str, Any], result: dict[str, Any], countries: list[str]) -> str:
    sc = state["supply_chain"]
    risk, by, sec = sc["risk_score"], sc["by_country"], _sec(state, result)
    order = sorted(risk, key=risk.get, reverse=True)
    L = [f"Κίνδυνος εφοδιαστικής αλυσίδας στον κλάδο {sec} ({sector_name(sec)}), γενική εικόνα χωρίς σενάριο.",
         f"Υψηλότερος δείκτης κινδύνου: {country(order[0])} ({num(risk[order[0]])} στα 100, HHI {num(by[order[0]]['hhi'])}). Χώρες πάνω από το όριο 55: "
         + (", ".join(country(c) for c in sc["bottlenecks"]) or "καμία") + "."]
    for c in countries:
        if c in risk:
            d = by[c]
            L.append(f"{country(c)}: δείκτης {num(risk[c])} στα 100, θέση {order.index(c) + 1} από {len(order)}, HHI {num(d['hhi'])}"
                     + (f", μερίδιο μεγαλύτερου προμηθευτή {pct(d['top_supplier_share'])}" if d.get("top_supplier_share") is not None else "")
                     + (f", {_TIER_EL[d['binding_tier']]}" if d.get("binding_tier") in _TIER_EL else "") + ".")
    L += ["", "Τι είναι παρατηρημένο και τι όχι:",
          "• Παρατηρημένο: ο δείκτης CPI κάθε χώρας.",
          "• Από υπόδειγμα: η πιθανότητα κρίσης ανά χώρα και η ενίσχυση της διακύμανσης από βαθμίδα σε βαθμίδα.",
          "• Προσομοιωμένο: τα μερίδια προμηθευτών, και άρα ο HHI, παράγονται ανά τύπο VoC. Δεν είναι στοιχεία εισαγωγών ή προμηθευτών.",
          "Ο δείκτης είναι συγκριτικός. Δεν μετρά κόστος, παραγωγή ή προστιθέμενη αξία."]
    return "\n".join(L)


def variable_analysis(va: dict[str, Any]) -> str | None:
    if "error" in va or "pair" not in va:
        return None
    g = "· ".join(f"{k}: p={num(v)}" for k, v in (va.get("granger_pvalues") or {}).items()) or "μ.δ."
    return (f"{va['pair'].replace(' vs ', ' και ')}, κλάδος {va.get('sector')} (n={va['n_obs']}, {va['n_countries']} χώρες). Συσχέτιση επιπέδων {num(va['level_correlation'])}, "
            f"συσχέτιση ρυθμών μεταβολής {num(va['growth_correlation'])}. Ελαστικότητα λογαρίθμων με σταθερές επιδράσεις χώρας {num(va['fe_loglog_elasticity'])}, "
            f"R² εντός χωρών {num(va['fe_within_r2'])}. Granger: {g}. Το R² δείχνει κοινή διακύμανση, όχι μερίδιο εξάρτησης. Η ελαστικότητα συνδέει δύο "
            "όγκους και δεν δίνει το αποτέλεσμα μιας μεταβολής τιμών. Το Granger δείχνει χρονική προήγηση, όχι αιτία.")


def forecast_growth(state: dict[str, Any], result: dict[str, Any], countries: list[str]) -> str:
    fc, sec = state["forecast"]["annual_growth"], _sec(state, result)
    order = sorted(fc, key=fc.get, reverse=True)
    L = [f"Πρόβλεψη ετήσιας ανάπτυξης στον κλάδο {sec} ({sector_name(sec)}), μετά τη διόρθωση για την πιθανότητα κρίσης. Υψηλότερη: {country(order[0])} "
         f"({pct(fc[order[0]], signed=True)}). Χαμηλότερη: {country(order[-1])} ({pct(fc[order[-1]], signed=True)})."]
    L += [f"{country(c)}: {pct(fc[c], signed=True)}, θέση {order.index(c) + 1} από {len(order)}." for c in countries if c in fc]
    return "\n".join(L)


def crisis_nowcast(state: dict[str, Any], result: dict[str, Any], countries: list[str]) -> str:
    nc, sec = state["nowcast"], _sec(state, result)
    cp = nc["crisis_prob"]
    al = nc.get("alert_countries") or []
    L = [f"Ένδειξη κρίσης στον κλάδο {sec} ({sector_name(sec)}). Μακροοικονομικό σήμα: {num(nc.get('macro_crisis_prob'))} στην κλίμακα 0–1. Σε επιφυλακή: "
         + (", ".join(country(c) for c in al) or "καμία χώρα") + "."]
    L += [f"{country(c)}: πιθανότητα {pct(float(cp[c]))}." for c in countries if c in cp]
    src = nc.get("sources") or []
    if any(x.lower().startswith("synthetic") for x in src):
        L.append("Το σήμα προέρχεται από συνθετική σειρά, χωρίς επαρκή ζωντανά δεδομένα. Δεν περιγράφει την τρέχουσα συγκυρία.")
    elif src:
        from .provenance import _source_lines
        L.append(" ".join([f"Δεδομένα έως {nc.get('data_through') or 'άγνωστο'}. Πηγές: {', '.join(src)}."]
                          + _source_lines({"unavailable_sources": nc.get("unavailable_sources") or [], "excluded_sources": nc.get("excluded_sources"),
                                           "reused_sources": nc.get("reused_sources")}, False, True)))
    return "\n".join(L)


def competition(state: dict[str, Any], result: dict[str, Any]) -> str:
    from .game_context import fixed_game_equilibria
    gt, rl, sec = state["game_theory"], state["competitive_rl"], _sec(state, result)
    return (f"Ανταγωνισμός στον κλάδο {sec} ({sector_name(sec)}). Το σταθερό παίγνιο του KAIROS (EXPAND, HOLD, EXIT, με αποδοχές που ορίζει το ίδιο το σύστημα) "
            f"{fixed_game_equilibria(gt, True)}. Δεν αναζητήθηκαν ισορροπίες σε μικτές στρατηγικές. Επίπεδο κρίσης που χρησιμοποιήθηκε: {num(gt['crisis_level'])}. Χωριστά, η πολιτική ενισχυτικής μάθησης προτείνει: "
            f"{rl['recommended_competitive_stance']} (εκπαιδευμένη: {'ναι' if rl['trained'] else 'όχι'}). Και τα δύο αφορούν προσομοίωση, όχι πραγματικές εταιρείες.")


def resilience(rb: dict[str, Any]) -> str | None:
    rank, voc = rb.get("ranking") or {}, rb.get("voc") or {}
    if not rank.get("most_resilient"):
        return None
    f = lambda rows: ", ".join(f"{country(c['country'])} ({c['voc']})" for c in rows)  # noqa: E731
    r2 = (voc.get("regression") or {}).get("r2")
    sec = rank.get("sector")
    return (f"Θεσμική ανθεκτικότητα στον κλάδο {sec} ({sector_name(sec)}). Πιο ανθεκτικές χώρες: {f(rank['most_resilient'][:3])}. Λιγότερο ανθεκτικές: "
            f"{f(rank['least_resilient'][:2])}." + (f" Το θεσμικό υπόδειγμα έχει R²={num(r2, 3)} μέσα στο δείγμα. Αυτό είναι μέτρο προσαρμογής, όχι μερίδιο "
                                                    "εξάρτησης ούτε αιτιακή ένδειξη." if r2 is not None else ""))


# --------------------------------------------------------------- workflows a general request also runs
def institutions(state: dict[str, Any], result: dict[str, Any]) -> str:
    amp, sec = state["transmission"]["amplification_vs_MME"], _sec(state, result)
    return (f"Μετάδοση κρίσης ανά τύπο καπιταλισμού στον κλάδο {sec} ({sector_name(sec)}). Σχετικό μέγεθος του συντελεστή κρίσης, με βάση το MME: "
            + ", ".join(f"{v} {num(x)}" for v, x in amp.items()) + ". Τιμή πάνω από 1 σημαίνει μεγαλύτερο συντελεστή από το MME, κάτω από 1 μικρότερο. "
            "Είναι συσχέτιση στο δείγμα, όχι αιτιακό αποτέλεσμα των θεσμών.")


def bootstrap_mcs(b: dict[str, Any], sec: str) -> str | None:
    ci, mcs = b.get("ci") or {}, b.get("mcs") or {}
    if not ci.get("by_voc"):
        return None
    L = [f"MC-3 στον κλάδο {sec} ({sector_name(sec)}). Μέση βαθμολογία ανθεκτικότητας ανά τύπο καπιταλισμού, με διάστημα bootstrap 95%: "
         + ", ".join(f"{v} {num(d['mean'])} [{num(d['ci_low'])}· {num(d['ci_high'])}]" for v, d in ci["by_voc"].items()) + "."]
    if mcs.get("mcs_models"):
        gone = [e["model"] if isinstance(e, dict) else str(e) for e in mcs.get("eliminated") or []]
        L.append(f"Model Confidence Set: μένουν στο σύνολο {', '.join(mcs['mcs_models'])}, αποκλείονται {', '.join(gone) or 'κανένα'}.")
    return " ".join(L)


def rl_evaluation(ev: dict[str, Any]) -> str | None:
    rets = ev.get("returns") or {}
    if "maddpg" not in rets:
        return None
    names = {"maddpg": "εκπαιδευμένη πολιτική MADDPG", "random": "τυχαία", "static_aggressive": "σταθερή επιθετική", "static_neutral": "σταθερή ουδέτερη"}
    m, base = rets["maddpg"]["mean"], ev["best_baseline"]
    b = rets[base]["mean"]
    clear = "διαφορά πάνω από περίπου 2 τυπικά σφάλματα" if ev.get("statistically_clear") else "διαφορά μέσα στον θόρυβο της προσομοίωσης"
    return (f"Αξιολόγηση της πολιτικής RL σε {ev.get('episodes')} ζεύγη επεισοδίων προσομοιωμένης αγοράς. Μέση απόδοση (± τυπικό σφάλμα): "
            + "· ".join(f"{names.get(k, k)} {num(v['mean'])} ± {num(v['se'])}" for k, v in rets.items())
            + f". Η MADDPG {'ξεπερνά' if m > b else 'δεν ξεπερνά'} την καλύτερη απλή πολιτική ({names.get(base, base)})· {clear}."
            + ("" if ev.get("trained_policy") else " Δεν βρέθηκε εκπαιδευμένη πολιτική, οπότε αξιολογήθηκε αρχικοποιημένο δίκτυο.")
            + " Τα μεγέθη ανήκουν στην προσομοίωση, όχι σε πραγματικές επιχειρήσεις.")


_LEAD_EL = {"LEADS (elevated pre-crisis)": "προηγείται", "weak lead": "προηγείται ασθενώς", "no lead": "δεν προηγείται",
            "INVERTED (lower pre-crisis)": "αντίστροφη κίνηση πριν από την κρίση"}


GEO_EL = {"EU27_2020": "ΕΕ-27", "EA20": "ευρωζώνη", "EA19": "ευρωζώνη", "EA": "ευρωζώνη", "G7": "χώρες G7", "OECD": "χώρες του ΟΟΣΑ", "GBR": "Ηνωμένο Βασίλειο", "USA": "ΗΠΑ"}
NO_SCOPE_EL = "χωρίς δηλωμένο πεδίο"


def _indicator_scope(sc: dict[str, Any] | None) -> str:
    """What one indicator covers, from its own record: a sector, an area, or a statement that the record does not say."""
    sc = sc or {}
    where = (f"κλάδος {sc['sector']}" if sc.get("sector") else GEO_EL.get(sc["geography"], country(sc["geography"])) if sc.get("geography") else NO_SCOPE_EL)
    when = f", {sc['period'][0][:7]} έως {sc['period'][1][:7]}, {sc['months']} μήνες" if sc.get("period") and sc.get("months") else ""
    return where + when


def leading_diagnostic(r: dict[str, Any]) -> str | None:
    rows = r.get("results") or []
    ok = [x for x in rows if x.get("usable")]
    if not ok:
        return "Κανένας πρόδρομος δείκτης δεν έδωσε αρκετά στοιχεία σε αυτή την εκτέλεση. Δεν υπάρχει αποτέλεσμα." if rows else None
    no = [x["indicator"] for x in rows if not x.get("usable")]
    sc = r.get("scope") or {}
    secs, areas = ", ".join(sc.get("sectors") or []), " και ".join(dict.fromkeys(GEO_EL.get(g, country(g)) for g in sc.get("geographies") or []))
    head = {"aggregate": f"Διάγνωση πρόδρομων δεικτών για σύνολα χωρών ({areas}), όχι για κλάδο.",
            "sector": f"Διάγνωση πρόδρομων δεικτών για τον κλάδο {secs}.",
            "mixed": f"Διάγνωση πρόδρομων δεικτών. Άλλοι δείκτες αφορούν σύνολα χωρών ({areas}) και άλλοι τον κλάδο {secs}, όπως γράφεται σε καθέναν."}.get(
        sc.get("aggregation_level") or "", "Διάγνωση πρόδρομων δεικτών. Το αποτέλεσμα δεν δηλώνει για όλους τους δείκτες ποια γεωγραφία ή ποιον κλάδο αφορούν.")
    return (head + " Συγκρίνεται η στάθμη κάθε δείκτη στους έξι μήνες πριν από τις κρίσεις με τις ήρεμες περιόδους (σε τυπικές αποκλίσεις): "
            + "· ".join(f"{x['indicator']} {num(x['separation_sd'])}, {_LEAD_EL.get(x['verdict'], x['verdict'])} ({_indicator_scope(x.get('scope'))})" for x in ok) + "."
            + (f" Χωρίς αρκετά στοιχεία: {', '.join(no)}." if no else "") + " Λίγες κρίσεις στο δείγμα, άρα η ένδειξη είναι ασθενής.")


_PRESET_EL = {"2008 GFC": "κρίση του 2008", "2020 COVID": "πανδημία του 2020", "moderate crisis": "ήπια κρίση"}


def stress_test(stress: dict[str, Any], rows: list[dict[str, Any]], state: dict[str, Any], result: dict[str, Any], countries: list[str]) -> str:
    sec, by = _sec(state, result), {r["country"]: r["delta_pct"] for r in rows}
    order = sorted(by, key=by.get)
    show = lambda cs: ", ".join(f"{country(c)} ({num(by[c])}%)" for c in cs)  # noqa: E731
    return (f"Προκαθορισμένο σενάριο πίεσης «{_PRESET_EL.get(stress['preset'], stress['preset'])}» στον κλάδο {sec} ({sector_name(sec)}): ανάπτυξη "
            f"{pct(stress['growth_shock'], 0, signed=True)}, πιθανότητα κρίσης επί {num(stress['prob_multiplier'])}. Μέση μεταβολή NPV {num(round(sum(by.values()) / len(by), 1))}%. "
            f"Μεγαλύτερη έκθεση: {show(order[:3])}. Μικρότερη: {show(order[-3:][::-1])}."
            + "".join(f" {country(c)}: {num(by[c])}%." for c in countries if c in by and c not in order[:3] + order[-3:])
            + " Οι τιμές του σεναρίου είναι σταθερές της εφαρμογής, όχι πρόβλεψη.")


def full_recommendation(verdict: dict[str, Any], table: Any, state: dict[str, Any], result: dict[str, Any]) -> str:
    """The decision part of the full cycle, for an answer that also holds other workflows. `table`: the ranking."""
    sec = _sec(state, result)
    lead = verdict.get("least_bad") or verdict.get("cell")
    row = lambda r: (f"{country(r.country)}: CE-NPV {_money(r.ce_npv)}, NPV {_money(r.expanded_npv)}, πιθανότητα κρίσης {pct(float(r.crisis_prob))}, "  # noqa: E731
                     f"αναμενόμενη ανάπτυξη {pct(float(r.exp_growth), signed=True)}")
    ranked = table[table["light"].isin(["GREEN", "YELLOW"])].head(3)
    out = table[~table["light"].isin(["GREEN", "YELLOW"])]
    L = [f"Συνολική σύσταση για τον κλάδο {sec} ({sector_name(sec)}). Στάση: {_STANCE_EL.get(verdict['stance'], verdict['stance'])}. "
         + (f"Λιγότερο δυσμενής επιλογή: {country(lead)}." if verdict.get("defensive") else f"Πρώτη χώρα: {country(lead)}.")]
    if len(ranked):
        L.append(("Αν το κεφάλαιο πρέπει οπωσδήποτε να τοποθετηθεί, η κατάταξη" if verdict.get("defensive") else "Η κατάταξη") + " με βάση την προσαρμοσμένη στον κίνδυνο αξία είναι:")
        L += [f"• {row(r)}." for r in ranked.itertuples()]
    if len(out):
        L.append(f"Δεν {'περνούν' if len(out) > 1 else 'περνά'} το όριο κινδύνου: " + ", ".join(country(c) for c in out["country"]) + ".")
    L.append("Τα ποσά είναι σε εκατομμύρια ευρώ και εξαρτώνται από το μέγεθος του κλάδου. Είναι αποτέλεσμα υποδείγματος, όχι επενδυτική συμβουλή.")
    return "\n".join(L)


# --------------------------------------------------------------- how the workflow was chosen
_RULE_EL = {
    "user_game": "η ερώτηση δίνει δικό της πίνακα αποδοχών", "supply_chain_risk": "η ερώτηση αφορά την εφοδιαστική αλυσίδα ή το κόστος εισροών",
    "capital_labour": "η ερώτηση αφορά τις κοινές κινήσεις κεφαλαίου και εργασίας", "resilience_all": "η ερώτηση αφορά την ανθεκτικότητα πολλών κλάδων",
    "resilience_discussion": "η ερώτηση ζητά συζήτηση υπαρχόντων αποτελεσμάτων, χωρίς νέα ανάλυση",
    "variable_analysis": "η ερώτηση ονομάζει μεταβλητές των δεδομένων", "full_recommendation": "η ερώτηση συγκρίνει τρόπους εισόδου σε μια αγορά",
}
_SOURCE_EL = {"rule": "Η επιλογή έγινε με κανόνα", "llm": "Η επιλογή έγινε από γλωσσικό μοντέλο", "keyword": "Η επιλογή έγινε με λέξεις-κλειδιά",
              "session": "Η ροή ορίστηκε από το αίτημα ή από τη συνομιλία που προηγήθηκε"}
_NAMED_EL = "η ερώτηση ονομάζει αυτή τη ροή"
_SLOT_EL = {"sector_codes": "Ένας κωδικός κλάδου της ερώτησης δεν υποστηρίζεται.", "sector": "Η ερώτηση δεν ορίζει κλάδο.",
            "home_country": "Η ερώτηση αναφέρει υπάρχουσα επιχείρηση χωρίς χώρα έδρας.",
            "structured_results": "Δεν υπάρχουν ακόμη αποτελέσματα για συζήτηση."}


def routed(result: dict[str, Any]) -> str:
    """Which workflow answers and how it was chosen, in Greek. The router's own English rationale stays in `rationale`."""
    from .coverage import label
    if result.get("needs_clarification"):
        return _SLOT_EL.get(result.get("slot") or "", "Χρειάζεται διευκρίνιση.")
    sid = result.get("skill_id") or ""
    if sid == "unsupported_request":
        return "Το κύριο αίτημα δεν αντιστοιχεί σε καμία ροή. Δεν έτρεξε άλλη ροή στη θέση του."
    if result.get("components"):
        return "Η ερώτηση ζητά πολλές ροές. Επιλέχθηκαν: " + ", ".join(label(p["skill_id"], True) for p in result["components"]) + "."
    how = _SOURCE_EL.get(result.get("router_source") or "", "")
    if result.get("router_source") == "rule":
        how += f": {_NAMED_EL if (result.get('rationale') or '').startswith('The question names this workflow') else _RULE_EL.get(sid, 'σαφής διατύπωση της ερώτησης')}"
    return f"Ροή: {label(sid, True)}." + (f" {how}." if how else "")
