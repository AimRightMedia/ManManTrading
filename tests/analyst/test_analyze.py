"""Checkpoint 2: structured output, validation + retry, cache, budget, audit of every call."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from adesk.analyst.analyst import OUTPUT_SCHEMA, PROMPT_VERSION, AnalystCache, AnalystConfig, LLMAnalyst, validate_output
from adesk.analyst.client import LLMError, ScriptedClient
from adesk.analyst.context import assemble_context
from adesk.audit import AuditLog
from analyst_fixtures import TODAY, candidates, news, responder
from universe_sim import SimMarket


@pytest.fixture(scope="module")
def contexts():
    m = SimMarket()
    return [assemble_context(c, TODAY, m.adjusted(c.symbol), "bull", {"bull": 0.8, "range": 0.2}, news()) for c in candidates(5)]


@pytest.fixture
def setup(tmp_path):
    client = ScriptedClient(responder)
    audit = AuditLog(tmp_path / "analyst.jsonl")
    an = LLMAnalyst(AnalystConfig(), client, AnalystCache(tmp_path / "cache.duckdb"), audit)
    yield an, client, audit
    an.cache.close()


def test_analyze_five_then_cache_serves_them(setup, contexts):
    an, client, audit = setup
    first = [an.analyze(c) for c in contexts]
    assert [r.status for r in first] == ["ok"] * 5 and len(client.calls) == 5
    for r in first:
        o = r.output
        assert 0 <= o.catalyst_score <= 10 and 0 <= o.conviction_multiplier <= 1 and 2 <= o.thesis.count(".") <= 4 and o.key_risks
        print(f"\n{r.symbol}: {json.dumps(o.to_dict(), indent=1)}  tokens {r.input_tokens}+{r.output_tokens} cost ${r.cost_usd:.4f}")
    assert any(r.output.veto for r in first)                                      # CHOP4: regulatory event
    calls_before = len(client.calls)
    second = [an.analyze(c) for c in contexts]
    assert len(client.calls) == calls_before                                       # zero API calls
    assert [r.status for r in second] == ["cache_hit"] * 5
    assert [r.output for r in second] == [r.output for r in first]                 # identical
    # model pinned, no sampling parameter sent, schema enforced
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["temperature"] is None and call["schema"] is OUTPUT_SCHEMA
    assert OUTPUT_SCHEMA["additionalProperties"] is False


def test_malformed_response_is_caught_and_retried(setup, contexts):
    an, client, audit = setup
    good = responder([{"content": "x\n" + contexts[0].render()}])
    bad = json.loads(good)
    bad["conviction_multiplier"] = 1.7
    bad["strike"] = 590
    client.queue = ["this is not json", json.dumps(bad), good]
    r = an.analyze(contexts[0])
    assert r.status == "ok" and r.attempts == 3 and len(client.calls) == 3
    retry_msg = client.calls[2]["messages"][-1]["content"]
    assert "fields not allowed: ['strike']" in retry_msg and "conviction_multiplier" in retry_msg
    calls = [x["record"] for x in audit.read() if x["kind"] == "analyst_call"]
    assert [c["status"] for c in calls] == ["invalid", "invalid", "ok"]
    assert calls[0]["validation_errors"] == ["response is not valid JSON"]


def test_retries_exhausted_is_an_error(setup, contexts):
    an, client, audit = setup
    client.queue = ["{}", "{}", "{}"]
    r = an.analyze(contexts[1])
    assert r.status == "error" and r.output is None and "validation failed" in r.error and r.attempts == 3


@pytest.mark.parametrize("field,value,needle", [
    ("veto_reason", None, "veto_reason is required"), ("thesis", "One sentence only.", "2-4 sentences"),
    ("key_risks", [], "key_risks"), ("risk_score", 11, "risk_score"), ("symbol", "OTHER", "symbol must be"),
])
def test_validator_rules(contexts, field, value, needle):
    obj = json.loads(responder([{"content": "x\n" + contexts[4].render()}]))   # CHOP4 = a veto
    obj[field] = value
    out, errs = validate_output(obj, contexts[4])
    assert out is None and any(needle in e for e in errs)


def test_budget_and_cost_ceiling(tmp_path, contexts):
    client = ScriptedClient(responder)
    an = LLMAnalyst(AnalystConfig(max_calls_per_run=2), client, AnalystCache(tmp_path / "c.duckdb"))
    res = [an.analyze(c) for c in contexts]
    assert [r.status for r in res] == ["ok", "ok", "budget_exhausted", "budget_exhausted", "budget_exhausted"]
    an2 = LLMAnalyst(AnalystConfig(max_cost_usd_per_run=0.001), ScriptedClient(responder), AnalystCache(tmp_path / "d.duckdb"))
    assert an2.analyze(contexts[0]).status == "budget_exhausted"


def test_transport_error_and_disabled(tmp_path, contexts):
    client = ScriptedClient(responder, fail_with=LLMError("model refused"))
    audit = AuditLog(tmp_path / "a.jsonl")
    an = LLMAnalyst(AnalystConfig(), client, AnalystCache(tmp_path / "c.duckdb"), audit)
    r = an.analyze(contexts[0])
    assert r.status == "error" and "refused" in r.error
    assert list(audit.read())[-1]["record"]["status"] == "error"
    off = LLMAnalyst(AnalystConfig(enabled=False), client, AnalystCache(tmp_path / "e.duckdb"))
    assert off.analyze(contexts[0]).status == "disabled" and len(client.calls) == 1


def test_cache_key_changes_with_model(tmp_path, contexts):
    client = ScriptedClient(responder)
    cache = AnalystCache(tmp_path / "c.duckdb")
    LLMAnalyst(AnalystConfig(), client, cache).analyze(contexts[0])
    LLMAnalyst(AnalystConfig(model="claude-sonnet-5-5"), client, cache).analyze(contexts[0])
    assert len(client.calls) == 2 and PROMPT_VERSION
