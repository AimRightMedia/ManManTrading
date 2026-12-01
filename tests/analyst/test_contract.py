"""Checkpoint 3: every attempted contract violation is caught and logged; never silently accepted."""

from __future__ import annotations

import json
import random

import pytest

from adesk.analyst.analyst import AnalystCache, AnalystConfig, AnalystOutput, LLMAnalyst
from adesk.analyst.client import ScriptedClient
from adesk.analyst.context import AnalystCandidate, assemble_context
from adesk.analyst.contract import apply_analyses, apply_analysis, check_contract, review_candidates
from adesk.audit import AuditLog
from analyst_fixtures import TODAY, candidates, news, responder
from universe_sim import SimMarket


def good(c: AnalystCandidate, **kw) -> dict:
    base = {"candidate_id": c.candidate_id, "symbol": c.symbol, "catalyst_score": 5.0, "risk_score": 4.0, "conviction_multiplier": 0.8,
            "veto": False, "veto_reason": None, "thesis": "Fine. Fine.", "key_risks": ["x"], "confidence": 0.7}
    return {**base, **kw}


VIOLATIONS = [
    ("multiplier above 1.0", {"conviction_multiplier": 1.3}, "multiplier_above_one"),
    ("negative multiplier", {"conviction_multiplier": -0.2}, "multiplier_negative"),
    ("NaN multiplier", {"conviction_multiplier": float("nan")}, "multiplier_invalid"),
    ("unknown symbol", {"symbol": "ZZZZ"}, "unknown_symbol"),
    ("other candidate id", {"candidate_id": "rec-999"}, "unknown_symbol"),
    ("modified strike", {"strike": 590.0}, "forbidden_field"),
    ("modified legs", {"legs": [{"strike": 1}]}, "forbidden_field"),
    ("modified expiration", {"expiration": "2027-01-15"}, "forbidden_field"),
    ("sizing field", {"contracts": 10}, "forbidden_field"),
    ("position size", {"size_multiplier": 2.0}, "forbidden_field"),
    ("direct conviction", {"conviction": 0.99}, "forbidden_field"),
    ("new stop", {"stop": 50.0}, "forbidden_field"),
    ("risk override", {"override_risk_limits": True}, "forbidden_field"),
    ("veto not boolean", {"veto": "yes"}, "veto_invalid"),
]


@pytest.mark.parametrize("name,patch,code", VIOLATIONS, ids=[v[0] for v in VIOLATIONS])
def test_each_violation_is_rejected_and_logged(name, patch, code, tmp_path):
    c = candidates(1, kind="option")[0]
    audit = AuditLog(tmp_path / "a.jsonl")
    d = apply_analysis(c, good(c, **patch), AnalystConfig(), audit)
    assert d.status == "violation_quant_only" and d.violations and any(v.startswith(code) for v in d.violations)
    assert d.final_conviction == c.quant_conviction and d.multiplier == 1.0      # analysis ignored, never applied
    assert d.trade == c.trade                                                       # trade terms untouched
    rec = [r["record"] for r in audit.read() if r["kind"] == "contract_violation"]
    assert rec and rec[0]["code"] == code and rec[0]["analysis"]


def test_violation_policy_veto(tmp_path):
    c = candidates(1)[0]
    d = apply_analysis(c, good(c, conviction_multiplier=1.5), AnalystConfig(on_contract_violation="veto"))
    assert d.status == "violation_vetoed" and not d.included and d.final_conviction == 0.0


def test_analyst_cannot_originate_candidates(tmp_path):
    cs = candidates(3)
    audit = AuditLog(tmp_path / "a.jsonl")
    intruder = {**good(cs[0]), "candidate_id": "rec-NEW", "symbol": "NEWCO"}
    out = apply_analyses(cs, {c.candidate_id: good(c) for c in cs} | {"rec-NEW": intruder}, AnalystConfig(), audit)
    assert {d.candidate_id for d in out} == {c.candidate_id for c in cs} and "NEWCO" not in {d.symbol for d in out}
    assert any(r["record"]["code"] == "originated_candidate" for r in audit.read())


def test_legitimate_veto_downgrade_and_low_confidence_veto():
    c = candidates(1)[0]
    v = apply_analysis(c, good(c, veto=True, veto_reason="binary event", confidence=0.9, conviction_multiplier=0.0))
    assert v.status == "vetoed" and not v.included and v.veto_reason == "binary event"
    dn = apply_analysis(c, good(c, conviction_multiplier=0.5))
    assert dn.status == "downgraded" and dn.final_conviction == pytest.approx(c.quant_conviction * 0.5)
    low = apply_analysis(c, good(c, veto=True, veto_reason="vague", confidence=0.4, conviction_multiplier=0.6))
    assert low.status == "veto_overruled_low_confidence" and low.included and low.final_conviction == pytest.approx(c.quant_conviction * 0.6)
    keep = apply_analysis(c, good(c, conviction_multiplier=1.0))
    assert keep.status == "kept" and keep.final_conviction == c.quant_conviction


def test_final_never_exceeds_quant_across_50_adversarial_candidates():
    rng = random.Random(7)
    cs = candidates(50)
    worst = 0.0
    for c in cs:
        patch = rng.choice([{}, {"conviction_multiplier": rng.uniform(-1, 3)}, {"conviction_multiplier": rng.random()}, {"veto": True, "veto_reason": "r", "confidence": rng.random()},
                            {"symbol": "XX"}, {"strike": 1}, {"conviction": 5.0}])
        d = apply_analysis(c, good(c, **patch))
        worst = max(worst, d.final_conviction - c.quant_conviction)
        assert d.final_conviction <= c.quant_conviction + 1e-12 and d.trade == c.trade
    assert worst <= 1e-12


def test_dataclass_output_accepted_and_none_uses_error_policy():
    c = candidates(1)[0]
    out = AnalystOutput(c.candidate_id, c.symbol, 5, 4, 0.9, False, None, "A. B.", ("x",), 0.8)
    assert apply_analysis(c, out).final_conviction == pytest.approx(c.quant_conviction * 0.9)
    assert apply_analysis(c, None, AnalystConfig(on_error="veto")).status == "error_vetoed"
    assert apply_analysis(c, None, AnalystConfig(on_error="pass")).final_conviction == c.quant_conviction


def test_kill_switch_is_exact_passthrough(tmp_path):
    m = SimMarket()
    cs = candidates(5)
    ctx_fn = lambda c: assemble_context(c, TODAY, m.adjusted(c.symbol), "bull", {"bull": 1.0}, news())
    client = ScriptedClient(responder)
    off = LLMAnalyst(AnalystConfig(enabled=False), client, AnalystCache(tmp_path / "c.duckdb"))
    out = review_candidates(cs, off, ctx_fn)
    assert len(client.calls) == 0
    quant_only = [(c.candidate_id, c.symbol, c.quant_conviction, c.trade) for c in cs]
    assert [(d.candidate_id, d.symbol, d.final_conviction, d.trade) for d in out] == quant_only
    assert all(d.included and d.multiplier == 1.0 and d.status == "disabled_passthrough" for d in out)


def test_review_top_n_only(tmp_path):
    m = SimMarket()
    cs = candidates(5)
    client = ScriptedClient(responder)
    an = LLMAnalyst(AnalystConfig(top_n=3), client, AnalystCache(tmp_path / "c.duckdb"))
    out = review_candidates(cs, an, lambda c: assemble_context(c, TODAY, m.adjusted(c.symbol), "bull", {"bull": 1.0}, news()))
    reviewed = sorted(cs, key=lambda c: -c.quant_conviction)[:3]
    assert len(client.calls) == 3 and {d.candidate_id for d in out if d.status.startswith("unreviewed")} == {c.candidate_id for c in cs} - {c.candidate_id for c in reviewed}


def test_adapter_from_real_option_recommendation():
    from adesk.analyst.context import AnalystCandidate
    from adesk.structures.engine import OptionsConfig, OptionsEngine
    from options_sim import Q, R as RATE, enriched

    rec = OptionsEngine(OptionsConfig(r=RATE, dividend_yields={"SPY": Q})).propose_structure("SPY", None, enriched(), "range", {"range": 1.0}, iv_rank=45)[0]
    c = AnalystCandidate.from_option(rec)
    assert c.symbol == "SPY" and c.kind == "option" and c.trade["legs"][0]["strike"] == rec.legs[0]["strike"]
    d = apply_analysis(c, good(c, legs=[{"strike": 1.0}]))
    assert d.status == "violation_quant_only" and d.trade["legs"] == c.trade["legs"]          # strikes untouched
    ok = apply_analysis(c, good(c, conviction_multiplier=0.5))
    assert ok.final_conviction == pytest.approx(c.quant_conviction * 0.5) and ok.trade == c.trade


def test_adapter_from_real_equity_recommendation():
    from datetime import date
    from adesk.analyst.context import AnalystCandidate
    from adesk.signals.equity import EquityEngine
    from signal_helpers import Cand

    m = SimMarket()
    eng = EquityEngine()
    rec = None
    for d in [date(2026, 3, 20), date(2026, 5, 18), date(2026, 4, 30)]:
        for s in ("TRND1", "TRND3", "CALM1"):
            b = m.adjusted(s)
            for regime in ("bull", "euphoria"):
                rec = rec or eng.recommend_equity(Cand(s, d), b, regime, {regime: 1.0}, market_bars=m.adjusted("SPY"))
    assert rec is not None
    c = AnalystCandidate.from_equity(rec)
    assert c.trade["stop"] == rec.stop and c.quant_conviction == rec.conviction
    assert apply_analysis(c, good(c, stop=1.0)).trade["stop"] == rec.stop
