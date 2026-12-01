"""LLM transport. The analyst depends on :class:`LLMClient`, not on a vendor SDK.

:class:`AnthropicClient` uses the official ``anthropic`` SDK:
    * structured output via ``output_config.format`` (JSON schema) -- current
      models reject forced tool_choice, and the response is still validated
      in code by the analyst;
    * ``output_config.effort`` from config;
    * NO ``temperature`` by default: current Claude models (incl. the pinned
      claude-opus-5-5) reject sampling parameters with a 400. Reproducibility
      comes from the pinned model id plus the response cache keyed by the
      input hash. ``temperature`` is only sent if configured (older models);
    * NO server-side model fallback: it would answer with a different model
      and break model pinning. A refusal is surfaced as an error.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Transport failure, API error or refusal (handled by analyst.on_error)."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    stop_reason: str
    latency_s: float
    request_id: str = ""


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, *, model: str, system: str, messages: list[dict[str, Any]], schema: dict[str, Any],
                 max_tokens: int, effort: str | None = None, temperature: float | None = None) -> LLMResponse: ...


class AnthropicClient:
    def __init__(self, api_key: str, timeout_seconds: float = 60.0, max_retries: int = 2) -> None:
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)

    def __repr__(self) -> str:
        return "AnthropicClient(api_key=***)"

    def complete(self, *, model, system, messages, schema, max_tokens, effort=None, temperature=None) -> LLMResponse:
        a = self._anthropic
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output_config["effort"] = effort
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages, "output_config": output_config}
        if temperature is not None:
            kwargs["temperature"] = temperature
        t0 = time.monotonic()
        try:
            resp = self._client.messages.create(**kwargs)
        except a.RateLimitError as exc:
            raise LLMError(f"rate limited: {exc}") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {getattr(exc, 'type', '')} {exc.message}") from exc
        except a.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc
        latency = time.monotonic() - t0
        if resp.stop_reason == "refusal":
            cat = getattr(getattr(resp, "stop_details", None), "category", None)
            raise LLMError(f"model refused (category {cat}); no fallback by design (model is pinned)")
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        return LLMResponse(text, int(resp.usage.input_tokens), int(resp.usage.output_tokens), resp.model, str(resp.stop_reason), latency, getattr(resp, "id", ""))


@dataclass
class ScriptedClient:
    """Deterministic fake for tests/backtests: ``responder(messages) -> text`` (or a queue of texts)."""

    responder: Callable[[list[dict[str, Any]]], str] | None = None
    queue: list[str] = field(default_factory=list)
    model: str = "claude-opus-5-5"
    calls: list[dict[str, Any]] = field(default_factory=list)
    fail_with: Exception | None = None

    def complete(self, *, model, system, messages, schema, max_tokens, effort=None, temperature=None) -> LLMResponse:
        self.calls.append({"model": model, "system": system, "messages": messages, "schema": schema, "effort": effort, "temperature": temperature})
        if self.fail_with is not None:
            raise self.fail_with
        text = self.queue.pop(0) if self.queue else self.responder(messages)
        inp = sum(len(str(m["content"])) for m in messages) // 4 + len(system) // 4
        return LLMResponse(text, inp, len(text) // 4, model, "end_turn", 0.01, f"fake-{len(self.calls)}")
