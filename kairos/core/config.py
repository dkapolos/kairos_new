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
    device_pref: str = os.getenv("KAIROS_DEVICE", "auto")
    data_dir: Path = _resolve_dir(os.getenv("KAIROS_DATA_DIR", "kairos/data"))
    out_dir: Path = _resolve_dir(os.getenv("KAIROS_OUT_DIR", "outputs"))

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
