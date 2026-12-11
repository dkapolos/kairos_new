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
from .model_context import get_model_override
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
        if CFG.cloud_only:
            hosted = [m for _, _, models in CFG.cloud_providers for m in models]
            if not hosted:
                console.print("[yellow]KAIROS_CLOUD_ONLY=1 but no Kimi/Gemini key set → rule-based mode.[/]")
                return
            self.model = CFG.cloud_default_model if CFG.cloud_default_model in hosted else hosted[0]
            self.available = True
            console.print(f"[green]Cloud-only[/] · default model = [bold]{self.model}[/]")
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

    def _chat_langchain(self, system: str, user: str, temperature: float, agent: str,
                         model: str, max_tokens: int | None = None,
                         think: bool | str | None = None) -> str | None:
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
            # no network I/O happens until .invoke(). Also overrides `model`
            # here (not just temperature) so a per-request model override
            # (see model_context.py) doesn't need its own ChatOllama instance.
            llm = self._lc.model_copy(update={"temperature": temperature, "model": model,
                                               "num_predict": max_tokens, "reasoning": think})
            resp = llm.invoke(
                [SystemMessage(content=system), HumanMessage(content=user)],
                config={
                    "tags": ["kairos", f"agent:{agent}"],
                    "metadata": {"agent": agent, "kairos_model": model},
                    "run_name": f"kairos:{agent}",
                },
            )
            return resp.content
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]LangChain call failed ({e}); falling back to raw ollama.[/]")
            return None

    @staticmethod
    def _cloud_for(model: str) -> tuple[str, str] | None:
        """(api_key, base_url) of the hosted provider serving `model`, if any."""
        for key, base_url, models in CFG.cloud_providers:
            if model in models:
                return key, base_url
        return None

    def _chat_cloud(self, system: str, user: str, temperature: float, model: str,
                    max_tokens: int | None, key: str, base_url: str) -> str:
        """Hosted model (Kimi, Gemini) via an OpenAI-compatible endpoint (plain
        httpx — no extra dependency). Returns "" on failure so callers use
        their rule-based fallback, same contract as the Ollama path."""
        import httpx
        body: dict[str, Any] = {
            "model": model, "temperature": temperature,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        try:
            r = httpx.post(f"{base_url.rstrip('/')}/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {key}"}, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]{model} call failed ({e}); falling back.[/]")
            return ""

    def chat(self, system: str, user: str, temperature: float = 0.2, agent: str = "unknown",
             max_tokens: int | None = None, think: bool | str | None = None) -> str:
        cloud_model = get_model_override() or (self.model if CFG.cloud_only else "")
        cloud = None if CFG.no_llm else self._cloud_for(cloud_model)
        if cloud:
            return self._chat_cloud(system, user, temperature, cloud_model,
                                    max_tokens, *cloud)
        if not self.available:
            # `available` used to latch False permanently on the first failed
            # call for the life of the process — one transient Ollama hiccup
            # (timeout, cold model load, a brief restart) silently disabled
            # the LLM for every subsequent request from every user, with no
            # recovery short of restarting the server. Retry after a cooldown
            # instead of trusting stale state forever.
            if self._client is None or time.monotonic() - self._last_failure < self._COOLDOWN_S:
                return ""
        # per-request override (UI model picker) beats the server default,
        # so concurrent requests can each pick a different pulled model.
        model = get_model_override() or self.model
        # KAIROS_LLM_FAST=1: force no-reasoning everywhere a caller left
        # think unset (None), instead of each of them trading latency for
        # quality individually — see config.py's fast_llm docstring. A
        # caller that explicitly passed True/False keeps its own choice.
        if think is None and CFG.fast_llm:
            think = False
        out = self._chat_langchain(system, user, temperature, agent, model, max_tokens, think)
        if out is not None:
            self.available = True
            return out
        try:
            options = {"temperature": temperature}
            if max_tokens is not None:
                options["num_predict"] = max_tokens
            resp = self._client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options=options,
                think=think,
            )
            self.available = True
            return resp["message"]["content"]
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]LLM call failed ({e}); falling back.[/]")
            self.available = False
            self._last_failure = time.monotonic()
            return ""

    def list_models(self) -> list[str]:
        """Every model currently pulled in this Ollama install, for a UI
        picker. Falls back to just the configured default if Ollama is
        unreachable or the client's response shape is unrecognized (never
        raises — matches this module's never-crash-on-a-down-Ollama design)."""
        kimi = [m for _, _, models in CFG.cloud_providers for m in models]
        if CFG.cloud_only:
            return kimi
        if self._client is None:
            return [self.model, *kimi]
        try:
            resp = self._client.list()
            models = getattr(resp, "models", None)
            if models is None and isinstance(resp, dict):
                models = resp.get("models", [])
            names = []
            for m in models or []:
                name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
                if name:
                    names.append(name)
            return (names or [self.model]) + kimi
        except Exception:  # noqa: BLE001
            return [self.model, *kimi]

    def json(self, system: str, user: str, temperature: float = 0.1,
              agent: str = "unknown", max_tokens: int | None = None,
              think: bool | str | None = None) -> dict[str, Any] | None:
        """Ask the model for JSON and parse it defensively.

        think=False is worth passing for call sites that fire many json()
        calls in a loop (e.g. dgp_select's benchmark(), 210 calls): a
        reasoning model can otherwise burn thousands of tokens "thinking"
        before emitting a one-line JSON answer (observed: 200s+ per call).
        Left as None (model default) here so existing callers like the
        router — whose classification benefits from actually reasoning over
        a 23-skill catalog — are unaffected; capping tokens instead of
        disabling thinking was tried and rejected: it truncates mid-thought
        before the JSON is ever emitted, silently degrading callers (the
        router fell back to keyword-only matching and misrouted).
        """
        raw = self.chat(system + "\nRespond ONLY with valid JSON, no prose, no markdown.",
                         user, temperature, agent=agent, max_tokens=max_tokens, think=think)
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
