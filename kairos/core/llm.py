"""Thin wrapper around Ollama for the Qwen3 reasoning brain.

Design goals:
- Never hard-crash the pipeline if Ollama is down: fall back to a deterministic
  rule-based reasoner so the orchestration still completes.
- Robust JSON extraction (Qwen sometimes wraps JSON in prose or <think> tags).
"""
from __future__ import annotations
import json
import re
import time
from typing import Any

from .config import CFG
from rich.console import Console

console = Console()

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

try:
    from langchain_ollama import ChatOllama
    from langchain_core.messages import SystemMessage, HumanMessage
    _HAS_LANGCHAIN = True
except Exception:  # noqa: BLE001
    _HAS_LANGCHAIN = False


class LLM:
    """Local LLM via Ollama. If unavailable, `available` is False and callers
    should use their rule-based fallback.

    Calls are routed through LangChain's ChatOllama when available so each one
    can be tagged with the calling agent's name — this is what makes individual
    agent decisions inspectable in LangSmith when tracing is on (see
    kairos/core/config.py). If langchain-ollama isn't installed, or a LangChain
    call errors, we transparently fall back to the raw ollama client below so
    behavior is unchanged from before this wrapper existed.
    """

    # After a failed call, don't retry for this long — avoids hammering a
    # genuinely-down Ollama with a full-timeout attempt on every single
    # request, while still recovering automatically instead of staying
    # disabled forever (see chat()).
    _COOLDOWN_S = 30.0

    def __init__(self) -> None:
        self.model = CFG.ollama_model
        self.available = False
        self._client = None
        self._lc = None
        self._last_failure = 0.0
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
            return
        if _HAS_LANGCHAIN:
            try:
                self._lc = ChatOllama(model=self.model, base_url=CFG.ollama_host)
                tracing = " · LangSmith tracing ON" if CFG.langsmith_active else ""
                console.print(f"[green]LangChain ChatOllama ready[/]{tracing}")
            except Exception as e:  # noqa: BLE001
                console.print(f"[yellow]LangChain client init failed ({e}); using raw ollama client.[/]")
                self._lc = None

    def _chat_langchain(self, system: str, user: str, temperature: float, agent: str) -> str | None:
        """Try the tagged LangChain path. Returns None to signal 'fall back'."""
        if self._lc is None:
            return None
        try:
            # NOT self._lc.bind(temperature=...): newer langchain-ollama
            # versions pass a bound `temperature` kwarg straight through to
            # the underlying ollama.Client.chat() call instead of folding it
            # into `options={"temperature": ...}`, which raises
            # "Client.chat() got an unexpected keyword argument 'temperature'"
            # every time — silently falling back to the raw client on every
            # single call, so LangSmith tracing never actually fired. `model_copy`
            # makes a fresh instance per call (self._lc is a shared singleton
            # across concurrent requests — mutating its .temperature in place
            # would race under FastAPI's threadpool); construction is cheap,
            # no network I/O happens until .invoke().
            llm = self._lc.model_copy(update={"temperature": temperature})
            resp = llm.invoke(
                [SystemMessage(content=system), HumanMessage(content=user)],
                config={
                    "tags": ["kairos", f"agent:{agent}"],
                    "metadata": {"agent": agent, "kairos_model": self.model},
                    "run_name": f"kairos:{agent}",
                },
            )
            return resp.content
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]LangChain call failed ({e}); falling back to raw ollama.[/]")
            return None

    def chat(self, system: str, user: str, temperature: float = 0.2, agent: str = "unknown") -> str:
        if not self.available:
            # `available` used to latch False permanently on the first failed
            # call for the life of the process — one transient Ollama hiccup
            # (timeout, cold model load, a brief restart) silently disabled
            # the LLM for every subsequent request from every user, with no
            # recovery short of restarting the server. Retry after a cooldown
            # instead of trusting stale state forever.
            if self._client is None or time.monotonic() - self._last_failure < self._COOLDOWN_S:
                return ""
        out = self._chat_langchain(system, user, temperature, agent)
        if out is not None:
            self.available = True
            return out
        try:
            resp = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": temperature},
            )
            self.available = True
            return resp["message"]["content"]
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]LLM call failed ({e}); falling back.[/]")
            self.available = False
            self._last_failure = time.monotonic()
            return ""

    def json(self, system: str, user: str, temperature: float = 0.1,
              agent: str = "unknown") -> dict[str, Any] | None:
        """Ask the model for JSON and parse it defensively."""
        raw = self.chat(system + "\nRespond ONLY with valid JSON, no prose, no markdown.",
                         user, temperature, agent=agent)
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
