"""Acceptance run: put the five recorded questions to a running KAIROS and check each answer's structure.

    export KAIROS_API_KEY=...                       # never printed or stored
    python engine/tests/accept_answers.py https://<tag>---<service-host> --out evidence \
        --revision <revision name> --commit $(git rev-parse HEAD)

engine/release.sh runs it. It needs the service's own URL: the public site's proxy refuses requests that do not come
from its own pages.

Each question goes through /ask/async and /jobs/{id} in a session of its own, with the settings the interface sends.
The folder receives one JSON per answer, exactly as returned, the text of each question and answer, and
manifest.json with times, identifiers, SHA-256 hashes and the result of every check. The exit code is 0 only when all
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

QUESTIONS = {"1_general": Q1, "1_general_adapted": Q1_ADAPTED, "2_supply_chain": Q2, "3_custom_game": Q3, "4_four_sectors": Q4}
SECTIONS = list("ABCDEFGHIJKLMNOPQRS")
# the independently validated values: mean drawdown in percent and R², one decimal and three decimals
VALIDATED = {"C10-C12": (5.6, 0.206), "R-S": (9.6, 0.284), "M": (4.1, 0.364), "F": (12.4, 0.707)}
_LEAKS = re.compile(r"\.run\.app|gserviceaccount|\bgs://|storage\.googleapis|AIza[\w-]{10}|x-api-key", re.I)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ checks: (name, passed, what was found)
def _shocks(body: dict[str, Any], key: str) -> dict[str, float]:
    return {i["parameter"]: i["value"] for i in body["coverage"][key]}


def _greece(body: dict[str, Any], add: Callable[..., None]) -> None:
    """Questions 1 and 2 are about Greece: every workflow that ran either gives figures for it or is named as giving none."""
    c = body["coverage"]
    x = (c.get("countries") or [{}])[0]
    add("the country of the question is Greece and every workflow is accounted for", x.get("country") == "GRC" and
        set(x["with_result"]) | set(x["without_result"]) == set(c["executed_workflows"]) and "Χώρα της ερώτησης: Ελλάδα" in body["text"], x)
    add("every workflow that ran gives figures for Greece", x.get("without_result") == [] and bool(x.get("with_result")), x)


def _general(body: dict[str, Any], add: Callable[..., None]) -> None:
    c = body["coverage"]
    _greece(body, add)
    add("not a silent analysis of M alone", set(c["analyzed_sectors"]) == set(SECTIONS), c["analyzed_sectors"])
    add("the question forbids only the silent choice of M", c["forbidden_only_sector"] == "M" and "M" not in c["excluded_sectors"],
        [c["forbidden_only_sector"], c["excluded_sectors"]])
    add("showcase, resilience_all and capital_labour are each accounted for",
        {"showcase", "resilience_all", "capital_labour"} <= set(c["executed_workflows"]) | {m["workflow"] for m in c["not_executed"]},
        c["executed_workflows"])
    add("+20% and +10% are declared as not applied", _shocks(body, "unapplied_scenario_inputs") == {"imported_input_cost": 20.0, "energy_price": 10.0}
        and not c["applied_scenario_inputs"] and "Το σενάριο δεν εφαρμόστηκε" in body["text"], _shocks(body, "unapplied_scenario_inputs"))
    add("the reference sector of the showcase is stated", "showcase" not in c["executed_workflows"] or c["assumed_sectors"] == ["M"], c["assumed_sectors"])
    add("nothing with side effects ran", not {"news", "digital_twin", "twin_montecarlo"} & set(c["executed_workflows"]), c["executed_workflows"])
    add("coverage is partial and the review is not 'sound'", c["coverage_status"] == "partial" and body["router_critic"]["verdict"] == "partial",
        [c["coverage_status"], body["router_critic"]["verdict"]])


def _supply_chain(body: dict[str, Any], add: Callable[..., None]) -> None:
    c = body["coverage"]
    _greece(body, add)
    add("supply_chain_risk ran and nothing replaced it", body["skill_id"] == "supply_chain_risk" and not c["substitutions"], body["skill_id"])
    add("the analysed sector is C10-C12", c["analyzed_sectors"] == ["C10-C12"] == c["requested_sectors"], c["analyzed_sectors"])
    add("the shock is declared as not applied", _shocks(body, "unapplied_scenario_inputs") == {"imported_input_cost": 20.0}
        and "Το σενάριο δεν εφαρμόστηκε" in body["text"], _shocks(body, "unapplied_scenario_inputs"))
    add("upstream exposure is declared as unsupported", ("upstream_exposure", "unsupported") in {(m["workflow"], m["kind"]) for m in c["not_executed"]},
        [m["workflow"] for m in c["not_executed"]])
    add("the review is not 'sound'", body["router_critic"]["verdict"] == "partial", body["router_critic"]["verdict"])


def _custom_game(body: dict[str, Any], add: Callable[..., None]) -> None:
    g, c = body.get("user_game") or {}, body["coverage"]
    add("solved by the deterministic solver", g.get("provenance") == "deterministic_user_game_solver" and g.get("status") == "solved", g.get("status"))
    add("pure equilibria (I,I) and (N,N)", sorted(map(tuple, g.get("pure_nash_equilibria") or [])) == [("I", "I"), ("N", "N")], g.get("pure_nash_equilibria"))
    add("no dominant strategy", [d["strategy"] for d in (g.get("dominant_strategies") or {}).values()] == [None, None], g.get("dominant_strategies"))
    mixed = [(m["p_row_first"], m["q_column_first"], *m["expected_payoffs"]) for m in g.get("mixed_nash_equilibria") or []]
    add("mixed equilibrium p(I)=3/8 with payoff 17/4", mixed == [("3/8", "3/8", "17/4", "17/4")], mixed)
    add("largest joint payoff 16 at (I,I)", g.get("social_optimum") == {"profiles": ["(I,I)"], "joint_payoff": "16"}, g.get("social_optimum"))
    add("no analysis of sector N or any other", c["analyzed_sectors"] == [] and c["requested_sectors"] == [] and body["sector"] is None, c["analyzed_sectors"])
    add("the fixed game and its policy do not appear", not re.search(r"EXPAND|HOLD|EXIT", body["text"]), "text")


def _four_sectors(body: dict[str, Any], add: Callable[..., None]) -> None:
    c = body["coverage"]
    add("resilience_all and capital_labour ran", c["executed_workflows"] == ["resilience_all", "capital_labour"], c["executed_workflows"])
    add("exactly the four sectors, in order", c["analyzed_sectors"] == list(VALIDATED), c["analyzed_sectors"])
    unsupported = {m["workflow"] for m in c["not_executed"] if m["kind"] == "unsupported"}
    add("HC3, leave-one-out and bootstrap are declared as unavailable", {"hc3_standard_errors", "leave_one_out", "bootstrap_checks"} <= unsupported, sorted(unsupported))
    add("coverage is partial and the review is not 'sound'", c["coverage_status"] == "partial" and body["router_critic"]["verdict"] == "partial", c["coverage_status"])
    add("no rank correlation is stated for four sectors", "η συσχέτιση κατάταξης της αύξησης" not in body["text"] and
        body["capital_labour"]["comparison"]["correlation"]["reported_in_text"] is False, "text")
    got, rows = {}, {}
    for s in (body.get("cross_sector") or {}).get("sectors") or []:
        got[s["sector"]] = (round(100 * s["resilience_level"]["mean_drawdown"], 1), s["explanatory_power"]["r2"])
        rows[s["sector"]] = (s["data_coverage"]["source_rows"], s["data_coverage"]["panel_rows"], s["evidence_class"])
    add("mean drawdown and R² equal the validated values", got == VALIDATED, got)
    add("621 of 621 observed rows in each sector", set(rows.values()) == {(621, 621, "observed")} and len(rows) == 4, rows)


CHECKS = {"1_general": _general, "1_general_adapted": _general, "2_supply_chain": _supply_chain, "3_custom_game": _custom_game, "4_four_sectors": _four_sectors}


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
    ok = True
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
