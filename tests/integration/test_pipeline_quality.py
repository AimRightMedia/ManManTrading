"""Integration: Greeks correctness through the pipeline, the analyst inside the pipeline, and runtime execution
absence (every HTTP request the whole cycle makes is a GET to a read path)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import requests

from adesk.greeks.black_scholes import bs_price
from loop_sim import build_world


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = build_world(tmp_path_factory.mktemp("q"))
    return w, w.pipeline.run_cycle("premarket")


def test_structure_greeks_are_the_sum_of_their_legs(world):
    _, rep = world
    opts = [e for e in rep.outputs["slate"].entries if e.kind == "option"]
    assert opts
    for e in opts:
        legs, net = e.trade["legs"], e.trade["net_greeks"]
        for g in ("delta", "gamma", "theta", "vega"):
            assert net[g] == pytest.approx(sum(int(l["quantity"]) * 100 * float(l[g]) for l in legs), rel=1e-9, abs=1e-9), (e.symbol, g)


def test_chain_iv_round_trip_and_put_call_parity_through_the_pipeline(world):
    w, rep = world
    sym = next(e.symbol for e in rep.outputs["slate"].entries if e.kind == "option")
    chain, spot = w.pipeline._enriched_chain(sym, rep.as_of)
    ok = chain[chain["iv_ok"]]
    assert len(ok) > 20
    re = bs_price(spot, ok["strike"].to_numpy(float), ok["T"].to_numpy(float), ok["r"].to_numpy(float), ok["q"].to_numpy(float), ok["iv"].to_numpy(float),
                  ok["right"].to_numpy(dtype=object))
    assert np.allclose(re, ok["mid"].to_numpy(float), atol=1e-6)                     # IV round-trip on the pipeline's own chain
    calls = ok[ok["right"] == "call"].set_index(["expiration", "strike"])
    puts = ok[ok["right"] == "put"].set_index(["expiration", "strike"])
    both = calls.index.intersection(puts.index)
    assert len(both) > 10
    for k in both:
        c, p = calls.loc[k], puts.loc[k]
        fwd = spot * math.exp(-c["q"] * c["T"]) - k[1] * math.exp(-c["r"] * c["T"])
        tol = (c["ask"] - c["bid"] + p["ask"] - p["bid"]) / 2 + 0.02
        assert abs((c["mid"] - p["mid"]) - fwd) <= tol, k                        # put-call parity on market mids


def test_risk_report_greeks_utilization_matches_portfolio(world):
    _, rep = world
    r = rep.outputs["risk_report"]
    for k in ("delta", "vega", "gamma"):
        u = r.utilization[k]
        assert u["limit"] > 0 and u["pct"] == pytest.approx(round(100 * u["used"] / u["limit"], 2))


def test_analyst_inside_the_pipeline_can_only_veto_or_downgrade(tmp_path):
    from adesk.analyst.client import ScriptedClient
    from adesk.analyst.factory import build_analyst
    from adesk.track.recs import load_history
    from adesk.track.store import TrackStore

    w = build_world(tmp_path, settings_patch={"analyst": {"enabled": True, "news_fixture": "missing.json"}})
    seen = []

    def responder(messages):
        ctx = json.loads(messages[0]["content"].split("\n", 1)[1])
        seen.append(ctx["symbol"])
        veto = len(seen) == 1                                                    # veto the first reviewed candidate, downgrade the rest
        return json.dumps({"candidate_id": ctx["candidate_id"], "symbol": ctx["symbol"], "catalyst_score": 5.0, "risk_score": 9.0 if veto else 3.0,
                           "conviction_multiplier": 0.0 if veto else 0.8, "veto": veto, "veto_reason": "binary event inside the holding period" if veto else None,
                           "thesis": f"{ctx['symbol']} trend intact. Momentum and breadth supportive.", "key_risks": ["market reversal"], "confidence": 0.9})

    w.pipeline.analyst_stack = build_analyst(w.config, client=ScriptedClient(responder=responder))
    rep = w.pipeline.run_cycle("premarket")
    assert rep.ok and "analyst" in rep.steps and seen
    slate = rep.outputs["slate"]
    engine_ids = {d["recommendation_id"] for d in rep.decisions if d.get("recommendation_id")}
    for e in slate.entries:
        assert e.conviction <= e.quant_conviction + 1e-12 and e.analyst_multiplier <= 1.0
        assert e.recommendation_id in engine_ids                                 # nothing originated by the analyst
    ts = TrackStore(w.config.path("paths.track_db"))
    hist = load_history(ts)
    ts.close()
    vetoed = [h for h in hist if h.status == "vetoed"]
    assert len(vetoed) == 1 and vetoed[0].quant_sized_quantity > 0 and vetoed[0].sized_quantity == 0   # quant-only track keeps it


class RecordingSession(requests.Session):
    """A real requests.Session whose transport is replaced: records every request, serves the fake broker for GETs,
    and FAILS THE TEST on any other method."""

    def __init__(self, fake):
        super().__init__()
        self.fake = fake
        self.log = []

    def request(self, method, url, params=None, headers=None, timeout=None, **kw):
        self.log.append((method.upper(), url))
        if method.upper() != "GET":
            raise AssertionError(f"write attempted: {method} {url}")
        return self.fake.get(url, params=params, headers=headers, timeout=timeout)


def test_runtime_execution_absence_every_request_is_a_get(tmp_path, monkeypatch):
    w = build_world(tmp_path)
    rec = RecordingSession(w.broker.api)
    w.broker.client._session = rec
    outbound = []
    for name in ("post", "put", "patch", "delete"):
        monkeypatch.setattr(requests.Session, name, lambda self, *a, _n=name, **k: outbound.append((_n, a)) or (_ for _ in ()).throw(AssertionError(_n)))
    for mode in ("premarket", "intraday", "postclose"):
        assert w.pipeline.run_cycle(mode).ok
    assert rec.log and {m for m, _ in rec.log} == {"GET"} and not outbound
    paths = {u.split("tradestation.com", 1)[1].split("?")[0] for _, u in rec.log}
    assert all(p.startswith(("/v3/brokerage/accounts", "/v3/marketdata/")) for p in paths), paths
    assert not any("order" in p.split("/v3/brokerage/accounts")[-1] and "historicalorders" not in p for p in paths)
