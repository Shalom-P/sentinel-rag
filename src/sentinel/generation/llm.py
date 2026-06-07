"""LLM provider abstraction.

The default is ``extractive`` (no model at all) — see :mod:`sentinel.generation.grounded`
for how a grounded answer is composed deterministically from retrieved context.
That keeps the repo runnable with zero setup. Point ``SENTINEL_LLM_PROVIDER`` at
``ollama`` (local, your differentiator), ``openai`` or ``anthropic`` to use a real
model; the grounding prompt and citation contract are identical either way.
"""

from __future__ import annotations

import abc
import json
from typing import Optional
from urllib import request as _urlrequest

from ..config import Settings, get_settings


class LLM(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    def complete(self, system: str, prompt: str) -> str: ...


class OllamaLLM(LLM):  # pragma: no cover - requires a running Ollama
    """Calls a local Ollama server over its HTTP API (no SDK dependency)."""

    def __init__(self, model: str = "llama3.1", url: str = "http://localhost:11434") -> None:
        self._model = model
        self._url = url.rstrip("/")

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    def complete(self, system: str, prompt: str) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        req = _urlrequest.Request(
            f"{self._url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _urlrequest.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "").strip()


class OpenAILLM(LLM):  # pragma: no cover - requires API key
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pip install '.[llm]' to use the OpenAI provider.") from exc
        self._client = OpenAI()
        self._model = model

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def complete(self, system: str, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


class AnthropicLLM(LLM):  # pragma: no cover - requires API key
    def __init__(self, model: str = "claude-3-5-sonnet-latest") -> None:
        try:
            import anthropic  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pip install '.[llm]' to use the Anthropic provider.") from exc
        self._client = anthropic.Anthropic()
        self._model = model

    @property
    def name(self) -> str:
        return f"anthropic:{self._model}"

    def complete(self, system: str, prompt: str) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            temperature=0.0,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text").strip()


def make_llm(settings: Settings = None) -> Optional[LLM]:
    """Return an LLM, or ``None`` for the extractive (no-model) default."""
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()
    if provider in ("extractive", "none", "offline"):
        return None
    if provider == "ollama":
        return OllamaLLM(model=settings.llm_model, url=settings.ollama_url)
    if provider == "openai":
        return OpenAILLM(model=settings.llm_model)
    if provider == "anthropic":
        return AnthropicLLM(model=settings.llm_model)
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider!r}")
