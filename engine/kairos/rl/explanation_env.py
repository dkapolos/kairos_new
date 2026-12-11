"""Explanation-element selection environment (Agent 7.6, DQN).

A one-shot contextual bandit, not a multi-step MDP: "which evidence elements
are worth including in this answer's narrative" is a single decision made
once xai.py's attribution/counterfactual already exist (this agent runs
AFTER agent_xai and BEFORE agent_output in the pipeline — see graph.py), and
the "usefulness" of the chosen SET is what's being scored, not a sequence of
per-element choices. A 32-way one-shot action (all subsets of 5 elements at
once) keeps the env and reward auditable: reward is a transparent function
of the same numbers the context already contains, not a hidden proxy.

Action: int in [0,31], bit i = include ELEMENTS[i].
Observation (12): |attribution| for each of xai.FEATURES (7, zero-padded if
fewer), surrogate_r2_cv, counterfactual_exists flag, news_ctx_count,
npv_dispersion, is_shap flag (1 if the attribution method was SHAP, 0 if the
permutation-importance fallback).
"""
from __future__ import annotations
import numpy as np

ELEMENTS: list[str] = [
    "shap_top_feature", "counterfactual", "supply_chain_risk",
    "news_context", "peer_comparison",
]
N_ELEMENTS = len(ELEMENTS)
N_FEATURES = 7  # matches kairos.core.xai.FEATURES length


class ExplanationEnv:
    """One case = one set of (attribution, counterfactual_exists, max_risk_score,
    news_ctx_count, npv_dispersion, is_shap) — reset() with a case dict sets
    the context; step(action) scores that ONE decision and ends immediately."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.obs_dim = N_FEATURES + 5
        self.n_actions = 2 ** N_ELEMENTS
        self.case: dict | None = None
        self.reset()

    def reset(self, case: dict | None = None):
        self.case = case or self._random_case()
        return self._obs()

    def _random_case(self) -> dict:
        return {
            "attribution": np.abs(self.rng.normal(0, 0.4, size=N_FEATURES)).clip(0, 1),
            "surrogate_r2_cv": float(np.clip(self.rng.normal(0.5, 0.25), -0.5, 1.0)),
            "counterfactual_exists": bool(self.rng.random() > 0.3),
            "max_risk_score": float(self.rng.uniform(0, 100)),
            "news_ctx_count": int(self.rng.integers(0, 8)),
            "npv_dispersion": float(np.clip(self.rng.uniform(0, 1.2), 0, 1)),
            "is_shap": bool(self.rng.random() > 0.5),
        }

    def _obs(self):
        c = self.case
        attrib = np.zeros(N_FEATURES, dtype=np.float32)
        a = np.asarray(c["attribution"], dtype=np.float32)[:N_FEATURES]
        attrib[:len(a)] = a
        return np.concatenate([
            attrib,
            [c["surrogate_r2_cv"], float(c["counterfactual_exists"]),
             c["news_ctx_count"], c["npv_dispersion"], float(c["is_shap"])],
        ]).astype(np.float32)

    def _element_values(self) -> np.ndarray:
        c = self.case
        max_attrib = float(np.max(np.asarray(c["attribution"], dtype=np.float32))) \
            if len(c["attribution"]) else 0.0
        return np.array([
            min(1.0, max_attrib),                                              # shap_top_feature
            1.0 if c["counterfactual_exists"] else 0.1,                        # counterfactual
            c["max_risk_score"] / 100.0 if c["max_risk_score"] > 55 else 0.2,  # supply_chain_risk
            min(1.0, c["news_ctx_count"] / 5.0),                               # news_context
            min(1.0, c["npv_dispersion"]),                                     # peer_comparison
        ], dtype=np.float32)

    def step(self, action: int):
        bits = [(action >> i) & 1 for i in range(N_ELEMENTS)]
        values = self._element_values()
        n_included = sum(bits)
        included_value = float(sum(v for b, v in zip(bits, values) if b))
        reward = (included_value - 0.05 * n_included
                 - 5.0 * (n_included == 0) - 2.0 * max(0, n_included - 3))
        selected = [ELEMENTS[i] for i in range(N_ELEMENTS) if bits[i]]
        info = {"selected_elements": selected, "n_included": n_included,
                "element_values": values.tolist()}
        return self._obs(), float(reward), True, info
