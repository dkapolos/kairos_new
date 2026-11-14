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
