"""Thin wrapper around Ollama for the Qwen3 reasoning brain.

Design goals:
- Never hard-crash the pipeline if Ollama is down: fall back to a deterministic
  rule-based reasoner so the orchestration still completes.
- Robust JSON extraction (Qwen sometimes wraps JSON in prose or <think> tags).
"""
from __future__ import annotations
import json
import re
from typing import Any

from .config import CFG
from rich.console import Console

console = Console()

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLM:
    """Local LLM via Ollama. If unavailable, `available` is False and callers
    should use their rule-based fallback."""

    def __init__(self) -> None:
        self.model = CFG.ollama_model
        self.available = False
        self._client = None
        if CFG.no_llm:
            console.print("[yellow]KAIROS_NO_LLM=1 → running without the LLM (rule-based mode).[/]")
            return
        try:
            import ollama
            self._client = ollama.Client(host=CFG.ollama_host)
            # cheap ping: list models
            self._client.list()
            self.available = True
            console.print(f"[green]Ollama connected[/] · model = [bold]{self.model}[/]")
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]Ollama not reachable ({e}); using rule-based fallback.[/]")
            self.available = False

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        if not self.available:
            return ""
        try:
            resp = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": temperature},
            )
            return resp["message"]["content"]
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]LLM call failed ({e}); falling back.[/]")
            self.available = False
            return ""

    def json(self, system: str, user: str, temperature: float = 0.1) -> dict[str, Any] | None:
        """Ask the model for JSON and parse it defensively."""
        raw = self.chat(system + "\nRespond ONLY with valid JSON, no prose, no markdown.",
                         user, temperature)
        if not raw:
            return None
        raw = _THINK_RE.sub("", raw).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        m = _JSON_RE.search(raw)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


# module-level singleton
_LLM: LLM | None = None


def get_llm() -> LLM:
    global _LLM
    if _LLM is None:
        _LLM = LLM()
    return _LLM
