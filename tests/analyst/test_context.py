"""Checkpoint 1: context assembly, point-in-time retrieval, token cap."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from adesk.analyst.context import assemble_context
from adesk.analyst.news import NewsItem, PointInTimeGuard, cutoff_for
from analyst_fixtures import HIST, TODAY, candidates, news, news_items, ts
from universe_sim import SimMarket


@pytest.fixture(scope="module")
def market():
    return SimMarket()


def ctx_for(c, d, market, **kw):
    return assemble_context(c, d, market.adjusted(c.symbol), "bull", {"bull": 0.8, "range": 0.2}, news(), **kw)


def test_assemble_five_current(market):
    for c in candidates(5):
        ctx = ctx_for(c, TODAY, market)
        doc = ctx.document
        assert doc["symbol"] == c.symbol and doc["quant_factor_ranks_0_to_100"] and doc["regime"]["label"] == "bull"
        assert "Last close" in doc["price_action"] and doc["days_to_earnings"] == c.days_to_earnings and doc["iv_rank"] == c.iv_rank
        assert doc["proposed_trade_READ_ONLY"] == c.trade
        assert any(i["kind"] == "macro" for i in doc["qualitative_material"])
        print(f"\n--- {c.symbol} ({ctx.estimated_tokens} est. tokens, hash {ctx.hash[:12]}) ---\n{ctx.render()[:900]}...")


def test_historical_context_is_point_in_time(market):
    cutoff = cutoff_for(HIST)
    for c in candidates(5):
        ctx = ctx_for(c, HIST, market)
        assert ctx.cutoff == cutoff
        for it in ctx.items:
            assert it.published_at <= cutoff, (it.headline, it.published_at)
        heads = [i["headline"] for i in ctx.document["qualitative_material"]]
        assert not any("after-hours" in h or "misses earnings" in h for h in heads)
        # price action also stops at the as-of date
        assert ctx.document["price_action"] == ctx_for(c, HIST, market).document["price_action"]


def test_guard_drops_future_items_from_a_leaky_provider():
    class Leaky:
        def items(self, symbol, cutoff, lookback_days=14):
            return news_items()                                  # ignores the cutoff entirely
    g = PointInTimeGuard(Leaky())
    cutoff = cutoff_for(HIST)
    got = g.items("TRND1", cutoff)
    assert got and all(i.published_at <= cutoff for i in got) and g.dropped
    assert all(i.published_at > cutoff for i in g.dropped)


def test_token_cap_drops_oldest_and_records(market):
    c = candidates(1)[0]
    many = news_items() + [NewsItem(c.symbol, "news", ts(TODAY - timedelta(days=d), 9), f"item {d}", "x" * 500, "Wire") for d in range(1, 13)]
    from adesk.analyst.news import FixtureNewsProvider
    full = assemble_context(c, TODAY, market.adjusted(c.symbol), "bull", {"bull": 1.0}, FixtureNewsProvider(many), max_items=40, max_tokens=100_000)
    capped = assemble_context(c, TODAY, market.adjusted(c.symbol), "bull", {"bull": 1.0}, FixtureNewsProvider(many), max_items=40, max_tokens=1500)
    assert capped.dropped_items > 0 and capped.estimated_tokens <= 1500 < full.estimated_tokens
    assert "omitted for length" in capped.document["qualitative_material_note"]
    kept = [i.published_at for i in capped.items]
    assert min(kept) >= sorted(i.published_at for i in full.items)[capped.dropped_items]   # oldest went first


def test_context_is_deterministic(market):
    c = candidates(1)[0]
    a, b = ctx_for(c, TODAY, market), ctx_for(c, TODAY, market)
    assert a.hash == b.hash and a.render() == b.render()
    other = ctx_for(c, TODAY - timedelta(days=1), market)
    assert other.hash != a.hash
