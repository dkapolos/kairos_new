"""Configuration and device selection (Apple-Silicon aware)."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _bool(v: str | None, default: bool = False) -> bool:
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


# Project root = two levels up from this file (kairos/core/config.py -> repo root).
# Anchoring relative data/output dirs here makes them stable no matter what working
# directory a command (or Streamlit) is launched from, so the trained MADDPG policy
# is always saved to and loaded from the same place.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_dir(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (_PROJECT_ROOT / path).resolve()


@dataclass
class Config:
    ollama_model: str = os.getenv("KAIROS_OLLAMA_MODEL", "qwen3.5:35b-a3b")
    ollama_host: str = os.getenv("KAIROS_OLLAMA_HOST", "http://localhost:11434")
    no_llm: bool = _bool(os.getenv("KAIROS_NO_LLM"), False)
    # Hosted alternatives to Ollama (Kimi/Moonshot, Google Gemini). Both speak
    # the OpenAI-compatible chat API; a provider is only offered in the model
    # picker when its key is set, and its model names are routed to it instead
    # of Ollama (see cloud_providers).
    kimi_api_key: str = os.getenv("KAIROS_KIMI_API_KEY", "")
    kimi_base_url: str = os.getenv("KAIROS_KIMI_BASE_URL", "https://api.moonshot.ai/v1")
    kimi_models: tuple[str, ...] = tuple(
        m.strip() for m in os.getenv("KAIROS_KIMI_MODELS", "kimi-k2-0905-preview,kimi-k2-turbo-preview").split(",")
        if m.strip())
    gemini_api_key: str = os.getenv("KAIROS_GEMINI_API_KEY", "")
    gemini_base_url: str = os.getenv("KAIROS_GEMINI_BASE_URL",
                                     "https://generativelanguage.googleapis.com/v1beta/openai")
    gemini_models: tuple[str, ...] = tuple(
        m.strip() for m in os.getenv("KAIROS_GEMINI_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite").split(",")
        if m.strip())

    # Deployed backend with no Ollama: only the hosted models are offered and
    # KAIROS_CLOUD_DEFAULT_MODEL (else the first hosted model) becomes the server default.
    cloud_only: bool = _bool(os.getenv("KAIROS_CLOUD_ONLY"), False)
    cloud_default_model: str = os.getenv("KAIROS_CLOUD_DEFAULT_MODEL", "")

    @property
    def cloud_providers(self) -> list[tuple[str, str, tuple[str, ...]]]:
        """(api_key, base_url, models) for each hosted provider with a key set."""
        return [p for p in ((self.kimi_api_key, self.kimi_base_url, self.kimi_models),
                            (self.gemini_api_key, self.gemini_base_url, self.gemini_models))
                if p[0]]
    # The default model is a REASONING model: left to its own default, it
    # emits a <think>...</think> block before every answer, even a one-line
    # JSON classification — llm.py's json() docstring documents 200s+ per
    # call observed from this. Most call sites (router classification, chat
    # explanations, critics) leave `think` unset (None = model default) on
    # purpose, trading latency for quality — see each call site's own
    # reasoning. KAIROS_LLM_FAST=1 is a blanket override for anyone who wants
    # every call fast instead (a slower machine, a live demo): it forces
    # think=False wherever a caller didn't explicitly pass think= itself.
    fast_llm: bool = _bool(os.getenv("KAIROS_LLM_FAST"), False)
    device_pref: str = os.getenv("KAIROS_DEVICE", "auto")
    data_dir: Path = _resolve_dir(os.getenv("KAIROS_DATA_DIR", "kairos/data"))
    out_dir: Path = _resolve_dir(os.getenv("KAIROS_OUT_DIR", "outputs"))

    # LangSmith tracing: off unless BOTH a key and the toggle are set, so a
    # half-configured .env never tries to phone home and fails ugly.
    langsmith_tracing: bool = _bool(os.getenv("LANGSMITH_TRACING"), False)
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "kairos")

    # --- Risk-adjusted country scoring (kairos/core/risk_scoring.py) ---
    # CE_NPV = NPV*(1-crisis_prob) - penalties, each bounded as a fraction of
    # |NPV| so no risk term can zero out or flip the sign of a country's value.
    # lambda (downside-VaR aversion) = risk_lambda_max * risk_appetite, so
    # appetite 0 -> pure value maximisation, 1 -> the downside counts
    # risk_lambda_max times over. (Note the parameter's name: here a HIGHER
    # "risk_appetite" means MORE downside aversion, per the spec it was built to.)
    risk_lambda_max: float = float(os.getenv("KAIROS_RISK_LAMBDA_MAX", "2.0"))
    var_penalty_cap: float = float(os.getenv("KAIROS_VAR_PENALTY_CAP", "0.50"))      # of |NPV|
    sc_penalty_cap: float = float(os.getenv("KAIROS_SC_PENALTY_CAP", "0.10"))        # of |NPV|, at sc_risk=100
    nash_penalty_cap: float = float(os.getenv("KAIROS_NASH_PENALTY_CAP", "0.05"))    # of |NPV|, at payoff<=-1
    # Gate (hard exclusion, NOT a ranking key): fail -> RED (one breach) / BLACK
    # (crisis_prob > gate_black_crisis_prob or two+ breaches).
    gate_crisis_prob_max: float = float(os.getenv("KAIROS_GATE_CRISIS_PROB_MAX", "0.5"))
    gate_black_crisis_prob: float = float(os.getenv("KAIROS_GATE_BLACK_CRISIS_PROB", "0.6"))
    gate_resilience_min: float = float(os.getenv("KAIROS_GATE_RESILIENCE_MIN", "20"))
    gate_var5_min: float = float(os.getenv("KAIROS_GATE_VAR5_MIN", "-0.5"))          # annual growth VaR floor
    # Unit/scale consistency check: flag a country whose NPV is more than this
    # factor above/below the cross-country median.
    npv_deviation_factor: float = float(os.getenv("KAIROS_NPV_DEVIATION_FACTOR", "10"))
    npv_normalize_currency: bool = _bool(os.getenv("KAIROS_NPV_NORMALIZE_CURRENCY"), True)

    # --- Home-base awareness + RCA (kairos/core/home_base.py, startup_scaleup path) ---
    # Ranking score = z(RL allocation) + rca_weight * z(RCA)   [unit: 1 SD of that blend].
    # A FOREIGN market is scored  net = score - entry_cost, entry_cost = setup + regulatory
    # + distribution + brand (all in the same SD units; per-country overrides below).
    # The HOME market (STAY & STRENGTHEN) is scored  net = score + home_credit, with NO
    # entry cost. Defaults are judgment calls, not estimates: with the four components
    # below a foreign market starts 0.90 SD behind, and home gets +0.40 SD, i.e. a 1.30 SD
    # structural switching-cost advantage over every foreign option. The output also
    # reports the break-even (how large that advantage must be for STAY to win), so
    # the conclusion does not hinge on these numbers.
    entry_cost_setup: float = float(os.getenv("KAIROS_ENTRY_COST_SETUP", "0.25"))               # legal entity, premises, licences
    entry_cost_regulatory: float = float(os.getenv("KAIROS_ENTRY_COST_REGULATORY", "0.15"))     # product/food-safety/labelling compliance
    entry_cost_distribution: float = float(os.getenv("KAIROS_ENTRY_COST_DISTRIBUTION", "0.35")) # building supplier + retail/logistics network
    entry_cost_brand: float = float(os.getenv("KAIROS_ENTRY_COST_BRAND", "0.15"))               # transferring brand/reputation
    home_credit: float = float(os.getenv("KAIROS_HOME_CREDIT", "0.40"))                         # existing assets, local knowledge, installed base
    # JSON {"DNK": {"regulatory": 0.05}} overrides single components for one country.
    entry_cost_overrides: str = os.getenv("KAIROS_ENTRY_COST_OVERRIDES", "")
    # Product-origin premium (core/origin.py): JSON {"yogurt": {"premium_sd": 0.2, "abroad_discount_sd": 0.1, "rca_boost": 1.5}}
    origin_overrides: str = os.getenv("KAIROS_ORIGIN_OVERRIDES", "")
    # Model used to WRITE non-English narratives (the lite model produced calqued Greek). Empty = the strongest
    # hosted model available (a non-"lite" flash/pro), else the model in effect.
    narrative_model: str = os.getenv("KAIROS_NARRATIVE_MODEL", "")
    rca_weight: float = float(os.getenv("KAIROS_RCA_WEIGHT", "0.5"))
    # Grid for the RCA-weight sensitivity sweep (the switchover scan uses a finer 0..1.5 range).
    rca_weight_grid: tuple[float, ...] = tuple(
        float(x) for x in os.getenv("KAIROS_RCA_WEIGHT_GRID", "0.3,0.5,0.7").split(",") if x.strip())

    @property
    def langsmith_active(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)

    def torch_device(self) -> str:
        """Resolve the best torch device for this machine.

        On an M-series Mac this returns 'mps' (Metal). Falls back to cpu.
        """
        if self.device_pref in {"mps", "cpu", "cuda"}:
            return self.device_pref
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"


CFG = Config()
CFG.out_dir.mkdir(parents=True, exist_ok=True)

# Only export the canonical LangSmith env vars (which the LangChain SDK reads
# automatically) once both the toggle and a key are present.
if CFG.langsmith_active:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = CFG.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = CFG.langsmith_project
else:
    os.environ["LANGSMITH_TRACING"] = "false"
