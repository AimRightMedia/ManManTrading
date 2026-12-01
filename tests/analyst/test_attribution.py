"""Checkpoint 4: full cycle audit, both convictions recorded, analyst_report vetoed vs taken."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from adesk.analyst.analyst import AnalystCache, AnalystConfig, LLMAnalyst
from adesk.analyst.attribution import AttributionStore
from adesk.analyst.client import ScriptedClient
from adesk.analyst.context import assemble_context
from adesk.analyst.contract import review_candidates
from adesk.audit import AuditLog
from analyst_fixtures import TODAY, candidates, news, responder
from universe_sim import SimMarket


def test_full_cycle_audit_and_attribution(tmp_path):
    m = SimMarket()
    cs = candidates(5)
    audit = AuditLog(tmp_path / "analyst.jsonl")
    store = AttributionStore(tmp_path / "attr.duckdb")
    an = LLMAnalyst(AnalystConfig(), ScriptedClient(responder), AnalystCache(tmp_path / "c.duckdb"), audit)
    out = review_candidates(cs, an, lambda c: assemble_context(c, TODAY, m.adjusted(c.symbol), "bull", {"bull": 0.8, "range": 0.2}, news()),
                            audit=audit, attribution=store)
    calls = [r["record"] for r in audit.read() if r["kind"] == "analyst_call"]
    assert len(calls) == 5
    for c in calls:
        for k in ("context", "context_hash", "system_prompt", "messages", "raw_output", "parsed_output", "model_requested", "model_returned",
                  "input_tokens", "output_tokens", "cost_usd", "latency_s", "prompt_version", "symbol", "candidate_id"):
            assert k in c and c[k] is not None, k
        assert c["context"]["qualitative_material"] and c["parsed_output"]["symbol"] == c["symbol"]
    df = store.frame()
    assert len(df) == 5 and df["quant_conviction"].notna().all() and df["final_conviction"].notna().all()
    assert (df["final_conviction"] <= df["quant_conviction"] + 1e-12).all()
    vetoed = df[df["veto"]]
    assert list(vetoed["symbol"]) == ["CHOP4"] and vetoed["final_conviction"].iloc[0] == 0.0
    store.close()


def test_analyst_report_vetoed_vs_taken(tmp_path):
    store = AttributionStore(tmp_path / "attr.duckdb")
    rng = np.random.default_rng(3)
    from adesk.analyst.contract import Decision
    decisions, outcomes = [], {}
    d0 = date(2026, 6, 1)
    for i in range(80):
        veto = i % 4 == 0
        q = 0.6
        mult = 0.0 if veto else float(rng.choice([1.0, 0.8, 0.6]))
        decisions.append(Decision(f"c{i}", f"S{i}", "vetoed" if veto else ("kept" if mult == 1 else "downgraded"), not veto, q, 0.0 if veto else q * mult, mult,
                                  veto, "event" if veto else None, "t", ("r",), {}, analysis_status="ok", cost_usd=0.01, diagnostics={"as_of": d0 + timedelta(days=i)}))
        outcomes[f"c{i}"] = float(rng.normal(-0.4, 1.0) if veto else rng.normal(0.3, 1.0))
    store.record(decisions, model="claude-opus-5-5")
    for cid, r in outcomes.items():
        store.record_outcome(cid, date(2026, 9, 1), r * 100, r, shadow=cid in {d.candidate_id for d in decisions if d.veto})
    rep = store.analyst_report()
    veto_r = np.array([outcomes[d.candidate_id] for d in decisions if d.veto])
    take_r = np.array([outcomes[d.candidate_id] for d in decisions if not d.veto])
    assert rep["vetoes"] == 20 and rep["candidates"] == 80 and rep["total_cost_usd"] == pytest.approx(0.8)
    assert rep["vetoed_outcomes"]["n"] == 20 and rep["taken_outcomes"]["n"] == 60
    assert rep["vetoed_outcomes"]["mean_r"] == pytest.approx(veto_r.mean(), abs=1e-4)
    assert rep["taken_outcomes"]["mean_r"] == pytest.approx(take_r.mean(), abs=1e-4)
    assert rep["vetoed_minus_taken_mean_r"] == pytest.approx(veto_r.mean() - take_r.mean(), abs=1e-3)
    assert rep["avg_conviction_multiplier"] == pytest.approx(np.mean([d.multiplier for d in decisions]), abs=1e-4)
    assert "adding value" in rep["verdict"] and rep["welch_t"] < 0
    # flip it: vetoed ideas would have made money -> loud warning
    for cid in outcomes:
        if int(cid[1:]) % 4 == 0:
            store.record_outcome(cid, date(2026, 9, 1), 150.0, 1.5, shadow=True)
    assert "destroying value" in store.analyst_report()["verdict"]
    cf = store.counterfactual()
    assert {"quant_conviction", "final_conviction", "veto", "realized_r"} <= set(cf.columns)
    store.close()
