"""Checkpoints for the LLM analyst layer.

    python scripts/analyst_checkpoints.py            # offline: deterministic fake LLM, fixture news, synthetic bars
    python scripts/analyst_checkpoints.py --live     # REAL Anthropic calls (ANTHROPIC_API_KEY; costs money, within
                                                     # analyst.max_cost_usd_per_run) with your configured news source
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import numpy as np  # noqa: E402

from adesk.analyst.analyst import AnalystCache, AnalystConfig, LLMAnalyst  # noqa: E402
from adesk.analyst.attribution import AttributionStore  # noqa: E402
from adesk.analyst.client import ScriptedClient  # noqa: E402
from adesk.analyst.context import assemble_context  # noqa: E402
from adesk.analyst.contract import Decision, apply_analysis, review_candidates  # noqa: E402
from adesk.analyst.news import cutoff_for  # noqa: E402
from adesk.audit import AuditLog  # noqa: E402
from analyst_fixtures import HIST, TODAY, candidates, news, responder  # noqa: E402
from universe_sim import SimMarket  # noqa: E402

TMP = Path(tempfile.mkdtemp())


def main(live: bool) -> None:
    m = SimMarket()
    bars = lambda s: m.adjusted(s)
    if live:
        from adesk.analyst.factory import build_analyst
        from adesk.config import load_config
        from adesk.logging_setup import setup_from_config

        cfg = load_config()
        setup_from_config(cfg)
        stack = build_analyst(cfg)
        an, nws, audit, store = stack.analyst, stack.news, stack.audit, stack.attribution
        print(f"LIVE: model {an.cfg.model}, budget {an.cfg.max_calls_per_run} calls / ${an.cfg.max_cost_usd_per_run:.2f}")
    else:
        from adesk.logging_setup import setup_logging

        setup_logging(log_dir=TMP / "logs", console=False)   # violations are logged to file; the script prints its own summary
        audit = AuditLog(TMP / "analyst.jsonl")
        an = LLMAnalyst(AnalystConfig(), ScriptedClient(responder), AnalystCache(TMP / "cache.duckdb"), audit)
        nws, store = news(), AttributionStore(TMP / "attr.duckdb")
    cs = candidates(5)
    ctx = lambda c, d=TODAY: assemble_context(c, d, bars(c.symbol), "bull", {"bull": 0.8, "range": 0.2}, nws,
                                              lookback_days=an.cfg.news_lookback_days, max_items=an.cfg.max_news_items, max_tokens=an.cfg.max_context_tokens)

    print("=== Checkpoint 1: context assembly ===")
    contexts = [ctx(c) for c in cs]
    for x in contexts:
        print(f"\n--- {x.symbol} {x.as_of}: ~{x.estimated_tokens} tokens (estimated), {len(x.items)} items, {x.dropped_items} dropped, hash {x.hash[:12]} ---")
        print(x.render())
    cutoff = cutoff_for(HIST)
    hist = [ctx(c, HIST) for c in cs]
    late = [i for h in hist for i in h.items if i.published_at > cutoff]
    print(f"\nhistorical contexts as of {HIST} (cutoff {cutoff.isoformat()}): {sum(len(h.items) for h in hist)} items, {len(late)} published after the cutoff; "
          f"token counts {[h.estimated_tokens for h in hist]}")
    assert not late

    print("\n=== Checkpoint 2: analyze, cache, validation ===")
    n0 = len(an.client.calls) if hasattr(an.client, "calls") else None
    first = [an.analyze(x) for x in contexts]
    for r in first:
        print(f"\n{r.symbol} [{r.status}] model {r.model} tokens {r.input_tokens}+{r.output_tokens} cost ${r.cost_usd:.4f} latency {r.latency_s:.2f}s")
        print(json.dumps(r.output.to_dict() if r.output else {"error": r.error}, indent=1))
    calls_after_first = an.calls_this_run
    second = [an.analyze(x) for x in contexts]
    print(f"\nsecond pass: statuses {[r.status for r in second]}, API calls made {an.calls_this_run - calls_after_first}, identical outputs: {[a.output == b.output for a, b in zip(first, second)]}")
    assert an.calls_this_run == calls_after_first and all(a.output == b.output for a, b in zip(first, second) if a.output)
    if not live:
        good = responder([{"content": "x\n" + contexts[0].render()}])
        bad = {**json.loads(good), "conviction_multiplier": 1.4, "strike": 590}
        fresh = LLMAnalyst(AnalystConfig(), ScriptedClient(responder, queue=[json.dumps(bad), good]), AnalystCache(TMP / "fresh.duckdb"), audit)
        r = fresh.analyze(contexts[0])
        print(f"malformed first response -> attempts {r.attempts}, final status {r.status}; retry message: {fresh.client.calls[1]['messages'][-1]['content']}")
        assert r.status == "ok" and r.attempts == 2

    print("\n=== Checkpoint 3: contract enforcement ===")
    c0 = candidates(1, "option")[0]
    base = {"candidate_id": c0.candidate_id, "symbol": c0.symbol, "catalyst_score": 5, "risk_score": 4, "conviction_multiplier": 0.8, "veto": False,
            "veto_reason": None, "thesis": "A. B.", "key_risks": ["x"], "confidence": 0.7}
    for name, patch in [("multiplier 1.3", {"conviction_multiplier": 1.3}), ("unknown symbol", {"symbol": "ZZZZ"}), ("modified strike", {"strike": 590}),
                        ("sizing field", {"contracts": 10}), ("raise conviction", {"conviction": 0.99})]:
        d = apply_analysis(c0, {**base, **patch}, an.cfg, audit)
        print(f"  {name:<16} -> {d.status}: {d.violations[0]}")
        assert d.status.startswith("violation") and d.final_conviction <= c0.quant_conviction
    rng = np.random.default_rng(0)
    fifty = candidates(50)
    worst = max(apply_analysis(c, {**base, "candidate_id": c.candidate_id, "symbol": c.symbol, "conviction_multiplier": float(rng.uniform(-0.5, 2.0))}).final_conviction - c.quant_conviction for c in fifty)
    print(f"50 candidates with random multipliers in [-0.5, 2.0]: max(final - quant) = {worst:.2e}")
    assert worst <= 1e-12
    off = LLMAnalyst(AnalystConfig(enabled=False), an.client, an.cache)
    passthrough = review_candidates(cs, off, ctx)
    same = [(d.candidate_id, d.final_conviction, d.trade) for d in passthrough] == [(c.candidate_id, c.quant_conviction, c.trade) for c in cs]
    print(f"analyst.enabled=false: output identical to the quant-only path: {same}")
    assert same

    print("\n=== Checkpoint 4: audit + attribution ===")
    run = review_candidates(cs, an, ctx, audit=audit, attribution=store)
    for d in run:
        print(f"  {d.symbol:<6} quant {d.quant_conviction:.3f} -> final {d.final_conviction:.3f} [{d.status}]" + (f" veto: {d.veto_reason}" if d.veto else ""))
    recs = list(audit.read())
    print(f"audit log {audit.path}: {sum(r['kind'] == 'analyst_call' for r in recs)} API-call records, {sum(r['kind'] == 'analyst_cache_hit' for r in recs)} cache hits, "
          f"{sum(r['kind'] == 'contract_violation' for r in recs)} contract violations")
    synth = AttributionStore(TMP / "synthetic_history.duckdb")
    g = np.random.default_rng(1)
    decisions = []
    for i in range(120):
        veto = i % 5 == 0
        mult = 0.0 if veto else float(g.choice([1.0, 0.8, 0.6]))
        decisions.append(Decision(f"h{i}", f"S{i % 9}", "vetoed" if veto else "kept", not veto, 0.6, 0.0 if veto else 0.6 * mult, mult, veto,
                                  "event risk" if veto else None, "t", ("r",), {}, analysis_status="ok", cost_usd=0.012, diagnostics={"as_of": date(2026, 1, 2) + timedelta(days=i)}))
    synth.record(decisions, model="claude-opus-5-5")
    for d in decisions:
        r = float(g.normal(-0.3, 1.0) if d.veto else g.normal(0.25, 1.0))
        synth.record_outcome(d.candidate_id, date(2026, 8, 1), r * 120, r, shadow=d.veto)
    print("analyst_report on synthetic history:", json.dumps(synth.analyst_report(), indent=1, default=str))
    print("\nALL CHECKPOINTS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    main(ap.parse_args().live)
