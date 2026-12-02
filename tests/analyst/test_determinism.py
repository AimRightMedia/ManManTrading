"""Same input -> same decisions, with or without the cache, across independent runs."""

from __future__ import annotations

from adesk.analyst.analyst import AnalystCache, AnalystConfig, LLMAnalyst
from adesk.analyst.client import ScriptedClient
from adesk.analyst.context import assemble_context
from adesk.analyst.contract import review_candidates
from analyst_fixtures import TODAY, candidates, news, responder
from universe_sim import SimMarket


def _run(tmp_path, name, client):
    m = SimMarket()
    an = LLMAnalyst(AnalystConfig(enabled=True), client, AnalystCache(tmp_path / f"{name}.duckdb"))
    out = review_candidates(candidates(), an, lambda c: assemble_context(c, TODAY, m.adjusted(c.symbol), "bull", {"bull": 0.8, "range": 0.2}, news()))
    return [(d.candidate_id, d.status, d.included, round(d.final_conviction, 12), d.multiplier, d.veto, d.veto_reason, d.thesis) for d in out]


def test_identical_across_runs_and_cache(tmp_path):
    c1, c2 = ScriptedClient(responder=responder), ScriptedClient(responder=responder)
    a = _run(tmp_path, "one", c1)
    b = _run(tmp_path, "two", c2)
    assert a == b and len(c1.calls) == len(c2.calls) > 0
    c3 = ScriptedClient(responder=lambda m: (_ for _ in ()).throw(AssertionError("must be served from cache")))
    assert _run(tmp_path, "one", c3) == a and not c3.calls                     # cached answer -> identical decision, no call
    assert all(call["temperature"] is None for call in c1.calls)                # no sampling parameter sent
