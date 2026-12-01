"""The LLM analyst: veto power, downgrade power, NO origination power.

``LLMAnalyst.analyze(context)`` returns an :class:`AnalysisResult`. It
    * sends a fixed, versioned system prompt stating the contract and a JSON
      schema for the output (structured output, not free-text parsing);
    * validates the response in code (types, ranges, sentence count, veto
      reason, exact field set) and retries with the validation errors on a
      mismatch, up to ``max_retries``;
    * serves repeat inputs from a cache keyed by
      sha256(model | prompt version | schema version | context hash) -- a
      backtest replays byte-identical answers with zero API calls;
    * enforces a per-run call budget and cost ceiling;
    * appends EVERY API call (full inputs, raw and parsed outputs, model,
      tokens, cost, latency) and every cache hit to its own audit log.

The prompt states the contract, but the contract is ENFORCED by
:func:`adesk.analyst.contract.apply_analysis`, never trusted to the prompt.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from adesk.analyst.client import LLMClient, LLMError, LLMResponse
from adesk.analyst.context import AnalystContext, estimate_tokens
from adesk.audit import AuditLog
from adesk.logging_setup import get_logger

log = get_logger(__name__)

PROMPT_VERSION = "analyst-v1"
SCHEMA_VERSION = "1"

SYSTEM_PROMPT = """You are a skeptical equity and options analyst reviewing ONE trade candidate that a deterministic quantitative engine has already approved.

Your authority is strictly limited:
- You MAY veto the candidate (veto = true) with a specific reason.
- You MAY downgrade conviction with conviction_multiplier between 0.0 and 1.0 (1.0 = no change).
- You MAY write a short thesis and a list of key risks.
- You may NOT propose other symbols, change strikes, expirations, entries, stops, targets or size, raise conviction, or override risk limits. The trade details are read-only context.

Judge only from the context provided (dated material up to the stated as-of time). Look for what the quant engine cannot see: news, earnings results versus expectations, guidance changes, estimate revisions, scheduled catalysts inside the holding period, sector and macro context. Veto for concrete reasons (for example: an unmodelled binary event inside the trade's life, a fundamental break the price action has not reflected, a data anomaly). Do not veto on vague unease; downgrade instead. If there is little qualitative material, say so and keep the multiplier near 1.0.

Respond with JSON only, matching the schema: echo candidate_id and symbol exactly; catalyst_score and risk_score 0-10; conviction_multiplier 0.0-1.0; veto boolean; veto_reason a string when veto is true, otherwise null; thesis of 2-4 sentences; key_risks a list of 1-6 short strings; confidence 0-1."""

OUTPUT_FIELDS = ("candidate_id", "symbol", "catalyst_score", "risk_score", "conviction_multiplier", "veto", "veto_reason", "thesis", "key_risks", "confidence")

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidate_id": {"type": "string"},
        "symbol": {"type": "string"},
        "catalyst_score": {"type": "number"},
        "risk_score": {"type": "number"},
        "conviction_multiplier": {"type": "number"},
        "veto": {"type": "boolean"},
        "veto_reason": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "thesis": {"type": "string"},
        "key_risks": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": list(OUTPUT_FIELDS),
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AnalystOutput:
    candidate_id: str
    symbol: str
    catalyst_score: float
    risk_score: float
    conviction_multiplier: float
    veto: bool
    veto_reason: str | None
    thesis: str
    key_risks: tuple[str, ...]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["key_risks"] = list(self.key_risks)
        return d


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def validate_output(obj: Any, ctx: AnalystContext) -> tuple[AnalystOutput | None, list[str]]:
    """Schema + semantic validation. Returns (output, []) or (None, errors)."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return None, ["response is not a JSON object"]
    missing = [k for k in OUTPUT_FIELDS if k not in obj]
    extra = [k for k in obj if k not in OUTPUT_FIELDS]
    if missing:
        errs.append(f"missing fields: {missing}")
    if extra:
        errs.append(f"fields not allowed: {extra}")
    if missing:                       # cannot check values that are absent; report everything else below
        return None, errs
    num = lambda k, lo, hi: isinstance(obj[k], (int, float)) and not isinstance(obj[k], bool) and math.isfinite(obj[k]) and lo <= obj[k] <= hi
    if obj["candidate_id"] != ctx.candidate_id:
        errs.append(f"candidate_id must be {ctx.candidate_id!r}")
    if obj["symbol"] != ctx.symbol:
        errs.append(f"symbol must be {ctx.symbol!r}")
    for k, lo, hi in (("catalyst_score", 0, 10), ("risk_score", 0, 10), ("conviction_multiplier", 0, 1), ("confidence", 0, 1)):
        if not num(k, lo, hi):
            errs.append(f"{k} must be a number in [{lo}, {hi}], got {obj[k]!r}")
    if not isinstance(obj["veto"], bool):
        errs.append("veto must be a boolean")
    elif obj["veto"] and not (isinstance(obj["veto_reason"], str) and obj["veto_reason"].strip()):
        errs.append("veto_reason is required when veto is true")
    elif not obj["veto"] and obj["veto_reason"] not in (None, ""):
        errs.append("veto_reason must be null when veto is false")
    if not isinstance(obj["thesis"], str) or not 2 <= _sentences(obj["thesis"]) <= 4:
        errs.append("thesis must be 2-4 sentences")
    if not (isinstance(obj["key_risks"], list) and 1 <= len(obj["key_risks"]) <= 6 and all(isinstance(x, str) and x.strip() for x in obj["key_risks"])):
        errs.append("key_risks must be a list of 1-6 non-empty strings")
    if errs:
        return None, errs
    return AnalystOutput(obj["candidate_id"], obj["symbol"], float(obj["catalyst_score"]), float(obj["risk_score"]), float(obj["conviction_multiplier"]),
                         bool(obj["veto"]), obj["veto_reason"] or None, obj["thesis"].strip(), tuple(obj["key_risks"]), float(obj["confidence"])), []


@dataclass(frozen=True)
class AnalystConfig:
    enabled: bool = True
    model: str = "claude-opus-5-5"
    effort: str | None = "medium"
    temperature: float | None = None
    max_output_tokens: int = 2000
    max_retries: int = 2
    max_calls_per_run: int = 20
    max_cost_usd_per_run: float = 2.0
    input_cost_per_mtok: float = 4.0
    output_cost_per_mtok: float = 20.0
    top_n: int = 10
    veto_min_confidence: float = 0.70
    on_error: str = "veto"                 # veto | pass
    on_budget_exhausted: str = "veto_remaining"   # veto_remaining | pass_remaining
    on_contract_violation: str = "quant_only"     # quant_only | veto
    unreviewed: str = "drop"               # candidates beyond top_n: drop | pass
    max_context_tokens: int = 6000
    news_lookback_days: int = 14
    max_news_items: int = 15
    news_cutoff_time: str = "16:00"

    @classmethod
    def from_config(cls, cfg: Any) -> AnalystConfig:
        a = cfg.section("analyst")
        known = {f for f in cls.__dataclass_fields__}
        ren = {"input_cost_per_mtok_usd": "input_cost_per_mtok", "output_cost_per_mtok_usd": "output_cost_per_mtok"}
        kw = {ren.get(k, k): v for k, v in a.items() if ren.get(k, k) in known}
        return cls(**kw)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_cost_per_mtok + output_tokens * self.output_cost_per_mtok) / 1e6


@dataclass
class AnalysisResult:
    candidate_id: str
    symbol: str
    status: str                          # ok | cache_hit | error | budget_exhausted | disabled
    output: AnalystOutput | None
    error: str | None = None
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""
    cache_key: str = ""


class AnalystCache:
    """DuckDB response cache keyed by sha256(model | prompt | schema | context hash)."""

    def __init__(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute("""CREATE TABLE IF NOT EXISTS analyst_cache (
            key VARCHAR PRIMARY KEY, model VARCHAR, prompt_version VARCHAR, context_hash VARCHAR,
            output_json VARCHAR, input_tokens BIGINT, output_tokens BIGINT, created_at TIMESTAMPTZ)""")

    def get(self, key: str) -> dict[str, Any] | None:
        r = self.con.execute("SELECT output_json, input_tokens, output_tokens, model FROM analyst_cache WHERE key = ?", [key]).fetchone()
        return None if r is None else {"output": json.loads(r[0]), "input_tokens": r[1], "output_tokens": r[2], "model": r[3]}

    def store(self, key: str, model: str, context_hash: str, output: dict[str, Any], in_tok: int, out_tok: int) -> None:
        self.con.execute("INSERT OR REPLACE INTO analyst_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         [key, model, PROMPT_VERSION, context_hash, json.dumps(output, sort_keys=True), in_tok, out_tok, datetime.now(timezone.utc)])

    def close(self) -> None:
        self.con.close()


def cache_key(model: str, context_hash: str) -> str:
    return hashlib.sha256(f"{model}|{PROMPT_VERSION}|{SCHEMA_VERSION}|{context_hash}".encode()).hexdigest()


class LLMAnalyst:
    def __init__(self, config: AnalystConfig, client: LLMClient | None, cache: AnalystCache, audit: AuditLog | None = None) -> None:
        self.cfg = config
        self.client = client
        self.cache = cache
        self.audit = audit
        self.calls_this_run = 0
        self.cost_this_run = 0.0

    def reset_run(self) -> None:
        self.calls_this_run = 0
        self.cost_this_run = 0.0

    def _user_message(self, ctx: AnalystContext) -> str:
        return "Review this candidate. Context (JSON):\n" + ctx.render()

    def _estimate_cost(self, ctx: AnalystContext) -> float:
        return self.cfg.cost(ctx.estimated_tokens + estimate_tokens(SYSTEM_PROMPT) + 50, self.cfg.max_output_tokens)

    def analyze(self, ctx: AnalystContext) -> AnalysisResult:
        cfg = self.cfg
        if not cfg.enabled:
            return AnalysisResult(ctx.candidate_id, ctx.symbol, "disabled", None)
        key = cache_key(cfg.model, ctx.hash)
        hit = self.cache.get(key)
        if hit is not None:
            out, errs = validate_output(hit["output"], ctx)
            if out is not None:
                self._log({"event": "cache_hit", "candidate_id": ctx.candidate_id, "symbol": ctx.symbol, "cache_key": key, "context_hash": ctx.hash,
                           "model": hit["model"], "output": hit["output"]}, kind="analyst_cache_hit")
                return AnalysisResult(ctx.candidate_id, ctx.symbol, "cache_hit", out, model=hit["model"], cache_key=key)
        if self.client is None:
            return AnalysisResult(ctx.candidate_id, ctx.symbol, "error", None, error="no LLM client configured", cache_key=key)

        messages: list[dict[str, Any]] = [{"role": "user", "content": self._user_message(ctx)}]
        res = AnalysisResult(ctx.candidate_id, ctx.symbol, "error", None, cache_key=key)
        for attempt in range(1, cfg.max_retries + 2):
            if self.calls_this_run >= cfg.max_calls_per_run or self.cost_this_run + self._estimate_cost(ctx) > cfg.max_cost_usd_per_run:
                res.status, res.error = "budget_exhausted", (f"budget exhausted: {self.calls_this_run}/{cfg.max_calls_per_run} calls, "
                                                              f"${self.cost_this_run:.3f} of ${cfg.max_cost_usd_per_run:.2f}")
                log.warning("analyst budget exhausted", extra={"ctx": {"symbol": ctx.symbol, "calls": self.calls_this_run, "cost": round(self.cost_this_run, 4)}})
                return res
            self.calls_this_run += 1
            record: dict[str, Any] = {"event": "api_call", "attempt": attempt, "candidate_id": ctx.candidate_id, "symbol": ctx.symbol, "as_of": ctx.as_of,
                                      "cutoff": ctx.cutoff, "context_hash": ctx.hash, "cache_key": key, "context": ctx.document,
                                      "context_estimated_tokens": ctx.estimated_tokens, "prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                                      "messages": messages, "model_requested": cfg.model, "effort": cfg.effort, "temperature": cfg.temperature}
            try:
                r: LLMResponse = self.client.complete(model=cfg.model, system=SYSTEM_PROMPT, messages=messages, schema=OUTPUT_SCHEMA,
                                                      max_tokens=cfg.max_output_tokens, effort=cfg.effort, temperature=cfg.temperature)
            except LLMError as exc:
                record.update({"status": "error", "error": str(exc)})
                self._log(record)
                res.error, res.attempts = str(exc), attempt
                return res
            cost = cfg.cost(r.input_tokens, r.output_tokens)
            self.cost_this_run += cost
            res.input_tokens += r.input_tokens
            res.output_tokens += r.output_tokens
            res.cost_usd += cost
            res.latency_s += r.latency_s
            res.model, res.attempts = r.model, attempt
            try:
                parsed = json.loads(r.text)
            except ValueError:
                parsed = None
            out, errs = validate_output(parsed, ctx) if parsed is not None else (None, ["response is not valid JSON"])
            record.update({"status": "ok" if out else "invalid", "model_returned": r.model, "stop_reason": r.stop_reason, "raw_output": r.text,
                           "parsed_output": parsed, "validation_errors": errs, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                           "cost_usd": round(cost, 6), "latency_s": round(r.latency_s, 3), "request_id": r.request_id})
            self._log(record)
            log.info("analyst call", extra={"ctx": {"symbol": ctx.symbol, "attempt": attempt, "ok": out is not None, "in_tok": r.input_tokens,
                                                    "out_tok": r.output_tokens, "cost": round(cost, 4), "latency_s": round(r.latency_s, 2)}})
            if out is not None:
                self.cache.store(key, r.model, ctx.hash, out.to_dict(), r.input_tokens, r.output_tokens)
                res.status, res.output, res.error = "ok", out, None
                return res
            messages = messages + [{"role": "assistant", "content": r.text},
                                   {"role": "user", "content": "Your previous response failed validation: " + "; ".join(errs) + ". Return corrected JSON only."}]
            res.error = "validation failed: " + "; ".join(errs)
        return res

    def _log(self, record: dict[str, Any], kind: str = "analyst_call") -> None:
        if self.audit is not None:
            self.audit.append(record, kind=kind)
