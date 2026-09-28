"""Batch Monte Carlo over twin.py's simulate() — many sampled scenarios
instead of one fixed shock.

twin.simulate() is a PURE function of (twin, shock parameters): the RNG seed
is derived from (sector, quarter, seed_offset), so calling it repeatedly with
the same shock gives the same answer. Genuine Monte Carlo variation needs two
things this module adds: (1) sampling the shock parameters themselves from a
distribution per scenario, and (2) a distinct seed_offset per scenario so the
underlying structural noise varies too, not just the shock inputs.

Kept as its own module rather than growing twin.py further (already 650+
lines of state/sync/diff/simulate) — same "state module" vs "statistical
aggregation module" split as twin.py vs bootstrap_mcs.py. The percentile-CI
summarization below reuses bootstrap_mcs.py's exact idiom
(np.percentile([2.5, 97.5]) -> {point, ci_low, ci_high, n_boot}), even though
these are forward Monte Carlo draws over sampled shocks, not bootstrap
resamples of an observed series — the reporting shape is deliberately
identical.
"""
from __future__ import annotations
from typing import Any
import numpy as np

from .twin import TwinState, simulate, ALERT_THRESHOLD


def _ci(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"point": round(float(arr.mean()), 4), "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4), "n_boot": len(arr)}


def simulate_batch(
    twin: TwinState,
    n_scenarios: int = 300,
    crisis_prob_delta_mean: float = 0.0, crisis_prob_delta_sd: float = 0.1,
    concentration_delta_mean: float = 0.0, concentration_delta_sd: float = 0.0,
    cpi_delta_mean: float = 0.0, cpi_delta_sd: float = 0.0,
    idio_prob: float = 0.0,
    idio_crisis_prob_delta_mean: float = 0.25, idio_crisis_prob_delta_sd: float = 0.1,
    countries: list[str] | None = None,
    seed: int = 0,
    network_diffusion: bool = True,
    diffusion_damping: float = 0.35,
) -> dict[str, Any]:
    """Run `n_scenarios` draws of simulate(), sampling each scenario's shock
    parameters from Normal(mean, sd) (clipped to simulate()'s own valid
    ranges) and giving each a distinct seed_offset so the structural noise
    varies across scenarios too. Summarizes the resulting distribution per
    country and at the macro level with a 95% percentile interval.

    `idio_prob` (default 0.0: off, identical to the pre-existing behavior)
    is the probability that any GIVEN country gets an extra, idiosyncratic
    shock in a GIVEN scenario — independent per country per scenario, on top
    of the shared systemic shock every scenario already applies. Models
    asymmetric events (a single country's political crisis) that a common
    EU-wide shock can't represent: with idio_prob=0.15 and 300 scenarios,
    each country is idiosyncratically hit in ~45 scenarios, each other
    country unaffected in that same scenario — genuinely asymmetric panels,
    not a bigger uniform shock. Size of the hit when it fires is drawn from
    Normal(idio_crisis_prob_delta_mean, idio_crisis_prob_delta_sd).

    `network_diffusion`/`diffusion_damping` pass straight through to each
    scenario's simulate() call (see its docstring): every idiosyncratic hit
    also spreads along cross_country.py's significant Granger links, so a
    country's realized alert probability here reflects both its own draws AND
    whatever its structurally-linked neighbours happened to draw that
    scenario."""
    rng = np.random.default_rng(seed)
    n_scenarios = int(max(1, n_scenarios))
    idio_prob = float(np.clip(idio_prob, 0.0, 1.0))

    cpd = np.clip(rng.normal(crisis_prob_delta_mean, crisis_prob_delta_sd, n_scenarios),
                  -1.0, 1.0)
    ccd = np.clip(rng.normal(concentration_delta_mean, concentration_delta_sd, n_scenarios),
                  -1.0, 1.0)
    cid = np.clip(rng.normal(cpi_delta_mean, cpi_delta_sd, n_scenarios),
                  -100.0, 100.0)

    idio_targets = countries if countries else twin.to_panel()["country"].tolist()

    per_country: dict[str, dict[str, list[float]]] = {}
    per_country_alert_hits: dict[str, int] = {}
    per_country_idio_hits: dict[str, int] = {c: 0 for c in idio_targets}
    macro_shocked: list[float] = []
    n_ok = 0
    for k in range(n_scenarios):
        idio_map = {}
        if idio_prob > 0:
            for c in idio_targets:
                if rng.random() < idio_prob:
                    d = float(np.clip(rng.normal(idio_crisis_prob_delta_mean,
                                                 idio_crisis_prob_delta_sd), -1.0, 1.0))
                    idio_map[c] = d
                    per_country_idio_hits[c] += 1
        r = simulate(twin, crisis_prob_delta=float(cpd[k]),
                    concentration_delta=float(ccd[k]), cpi_delta=float(cid[k]),
                    countries=countries, seed_offset=seed + k + 1,
                    idio_crisis_prob_delta=idio_map or None,
                    network_diffusion=network_diffusion, diffusion_damping=diffusion_damping)
        if "error" in r:
            return r
        n_ok += 1
        macro_shocked.append(r["macro"]["crisis_prob_shocked"])
        for row in r["cells"]:
            c = row["country"]
            slot = per_country.setdefault(c, {"crisis_prob_shocked": [], "growth_shocked": [],
                                              "supply_risk_shocked": []})
            slot["crisis_prob_shocked"].append(row["crisis_prob_shocked"])
            slot["growth_shocked"].append(row["growth_shocked"])
            if row["supply_risk_shocked"] is not None:
                slot["supply_risk_shocked"].append(row["supply_risk_shocked"])
            was_alert = row["crisis_prob"] > ALERT_THRESHOLD
            is_alert = row["crisis_prob_shocked"] > ALERT_THRESHOLD
            if not was_alert and is_alert:
                per_country_alert_hits[c] = per_country_alert_hits.get(c, 0) + 1

    base_cp = float(twin.macro.get("crisis_probability") or 0.0)
    cells_out = {}
    base_crisis_prob = {row["country"]: row["crisis_prob"]
                        for row in simulate(twin, countries=countries)["cells"]}
    for c, slot in per_country.items():
        cells_out[c] = {
            "crisis_prob": base_crisis_prob.get(c),
            "crisis_prob_shocked": _ci(slot["crisis_prob_shocked"]),
            "growth_shocked": _ci(slot["growth_shocked"]),
            "p_newly_on_alert": round(per_country_alert_hits.get(c, 0) / n_ok, 4),
        }
        if slot["supply_risk_shocked"]:
            cells_out[c]["supply_risk_shocked"] = _ci(slot["supply_risk_shocked"])
        if idio_prob > 0:
            cells_out[c]["p_idio_shock_realized"] = round(
                per_country_idio_hits.get(c, 0) / n_ok, 4)

    ranked = sorted(((c, v["p_newly_on_alert"]) for c, v in cells_out.items()),
                    key=lambda kv: -kv[1])

    return {
        "sector": twin.sector, "quarter": twin.quarter, "snapshot_id": twin.snapshot_id,
        "n_scenarios": n_ok,
        "shock_distribution": {
            "crisis_prob_delta": {"mean": crisis_prob_delta_mean, "sd": crisis_prob_delta_sd},
            "concentration_delta": {"mean": concentration_delta_mean,
                                    "sd": concentration_delta_sd},
            "cpi_delta": {"mean": cpi_delta_mean, "sd": cpi_delta_sd},
            "idio": {"prob": idio_prob, "mean": idio_crisis_prob_delta_mean,
                    "sd": idio_crisis_prob_delta_sd} if idio_prob > 0 else None,
        },
        "macro": {"crisis_prob_base": round(base_cp, 3),
                  "crisis_prob_shocked": _ci(macro_shocked)},
        "cells": cells_out,
        "newly_on_alert_probability_ranked": ranked,
        "interpretation": (
            f"Monte Carlo ({n_ok} scenarios) on twin {twin.sector} {twin.quarter} "
            f"({twin.snapshot_id}): crisis prob delta ~N({crisis_prob_delta_mean:.2f},"
            f"{crisis_prob_delta_sd:.2f}). Macro crisis prob shocked to "
            f"{_ci(macro_shocked)['point']:.3f} "
            f"[{_ci(macro_shocked)['ci_low']:.3f}, {_ci(macro_shocked)['ci_high']:.3f}] "
            f"(95% band)."
            + (f" Each country also has a {idio_prob:.0%} chance per scenario of an "
              f"independent idiosyncratic shock ~N({idio_crisis_prob_delta_mean:.2f},"
              f"{idio_crisis_prob_delta_sd:.2f}), on top of the shared systemic one."
              if idio_prob > 0 else "")
            + " The twin itself is unchanged."
        ),
    }
