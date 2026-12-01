"""Checkpoints for slate assembly and ranking (synthetic, offline).

    python scripts/slate_checkpoints.py

The real-data path runs inside the end-to-end pipeline (screener -> equity and
option engines -> analyst -> slate), which `adesk.pipeline.run_once` wires up.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import pandas as pd  # noqa: E402

from adesk.audit import AuditLog  # noqa: E402
from adesk.logging_setup import setup_logging  # noqa: E402
from adesk.rank.conflicts import ConflictConfig, resolve_conflicts  # noqa: E402
from adesk.rank.diversify import DiversifyConfig, correlation_matrix  # noqa: E402
from adesk.rank.normalize import NormalizationConfig, normalize_equity, normalize_option  # noqa: E402
from adesk.rank.slate import RankerConfig, Slate, SlateBuilder  # noqa: E402
from rank_fixtures import AS_OF, SECTOR_OF, eq_rec, make_bars, mixed_set, opt_rec  # noqa: E402

pd.set_option("display.width", 230)
TMP = Path(tempfile.mkdtemp())
setup_logging(log_dir=TMP / "logs", console=False)


def main() -> None:
    bars = make_bars()
    N = NormalizationConfig()

    print("=== Checkpoint 1: normalization ===")
    eqs, opts = mixed_set()
    rows = [normalize_equity(r, N) for r in eqs] + [normalize_option(r, N) for r in opts]
    df = pd.DataFrame([{"symbol": s.symbol, "kind": s.kind, "sleeve": s.sleeve, "strategy": s.strategy, "conviction": s.conviction, "R:R": s.reward_to_risk,
                        "p_win(fair)": s.p_win, "normalized_score": s.normalized_score, "ev_per_risk": s.ev_per_risk} for s in rows])
    print(df.sort_values("ev_per_risk", ascending=False).round(4).to_string(index=False))
    k = N.edge_per_conviction
    for s in (rows[0], rows[11], rows[12]):
        print(f"hand check {s.symbol} {s.strategy}: score = {s.conviction} x {s.reward_to_risk:.4f} x {s.p_win:.4f} = {s.conviction * s.reward_to_risk * s.p_win:.4f} "
              f"(table {s.normalized_score:.4f}); ev/risk = {k} x {s.conviction} x {s.p_win:.4f} x (1 + {s.reward_to_risk:.4f}) = {k * s.conviction * s.p_win * (1 + s.reward_to_risk):.4f} (table {s.ev_per_risk:.4f})")
        assert abs(s.conviction * s.reward_to_risk * s.p_win - s.normalized_score) < 1e-12

    print("\n=== Checkpoint 2: conflicts ===")
    cs = [eq_rec("TEC1", 0.7), opt_rec("TEC1", "put_credit_spread", "income", 0.5, 150, 350, 0.7, (95, 90), 3.0), eq_rec("FIN0", 0.8),
          opt_rec("FIN0", "call_credit_spread", "income", 0.6, 150, 350, 0.7, (105, 110), -3.0), eq_rec("TWIN_A", 0.8), eq_rec("TWIN_B", 0.6)]
    sc = [normalize_equity(c, N) if hasattr(c, "symbol") else normalize_option(c, N) for c in cs]
    corr = correlation_matrix(bars, AS_OF, 60)
    print(f"trailing 60d correlation TWIN_A/TWIN_B = {corr.at['TWIN_A', 'TWIN_B']:.3f}")
    kept, events = resolve_conflicts(sc, ConflictConfig(), N, corr)
    for e in events:
        print(f"  [{e.event}] kept {[k.split('-')[1] for k in e.kept]} dropped {[d.split('-')[1] + '/' + d.split('-')[0] for d in e.dropped]}: {e.detail}")
    assert {e.event for e in events} >= {"contradiction", "same_name_equity_option", "correlated_duplicate"}

    print("\n=== Checkpoint 3: diversification on a tech-dominated set ===")
    tech = [eq_rec(f"TEC{i}", round(0.90 - 0.02 * i, 2)) for i in range(6)] + [eq_rec("FIN0", 0.74), eq_rec("HLT0", 0.72), eq_rec("NRG0", 0.70)]
    cfg = RankerConfig(diversify=DiversifyConfig(slate_size=5, sleeve_allocations={"equity": 100.0}))
    s = SlateBuilder(cfg, lambda x: bars[x], sectors=SECTOR_OF).build_slate(AS_OF, tech)
    sym = lambda ids: [i.split("-")[1] for i in ids]
    print("before (by score):", sym(s.diagnostics["order_before_diversification"]))
    print("after (slate):    ", sym(s.diagnostics["order_after_diversification"]))
    print(s.table()[["rank", "symbol", "sector", "cluster", "rank_score", "penalty_factor", "adjusted_score"]].round(4).to_string(index=False))
    print("diversification drops:", [(d["symbol"], d["reason"]) for d in s.dropped if d["stage"] == "diversification"])
    ex = s.diagnostics["exposure"]
    print(f"aggregate beta-weighted delta: net ${ex['beta_weighted_delta_net']:.0f}, gross ${ex['beta_weighted_delta_gross']:.0f}, directional share {ex['directional_share']:.2f}, "
          f"one directional bet: {ex['one_directional_bet']} ({ex['assumption']})")
    assert [e.sector for e in s.entries].count("technology") <= cfg.diversify.max_per_sector

    print("\n=== Checkpoint 4: full slate ===")
    from rank_fixtures import decisions_for, open_positions

    eqs, opts = mixed_set()
    positions, chain = open_positions(bars)
    audit = AuditLog(TMP / "slate.jsonl")
    slate = SlateBuilder(RankerConfig.from_config(_cfg()) if _cfg() else RankerConfig(), lambda x: bars[x], sectors=SECTOR_OF, audit=audit,
                         chain_fn=lambda u, d: chain).build_slate(AS_OF, eqs, opts, decisions_for(eqs, opts), positions)
    print("MANAGEMENT ACTIONS (evaluated first):")
    for a in slate.management_actions:
        print(f"  {a['severity']:<8} {a['action']:<12} {a['symbol']:<5} {a['reason']}")
    print("NEW ENTRIES:")
    for e in slate.entries:
        print(f"  #{e.rank} {e.symbol:<6} {e.kind:<6} {e.sleeve:<10} {e.strategy:<18} dir {e.direction:+d} [{e.selection}] score {e.rank_score:.4f} -> {e.adjusted_score:.4f} "
              f"conviction {e.conviction:.2f} (quant {e.quant_conviction:.2f}, analyst {e.analyst_status}) cluster {e.cluster} {e.sector}")
        t = e.trade
        detail = (f"entry {t['entry_type']} {t['entry']:.2f} stop {t['stop']:.2f} target {t['target']:.2f} R:R {t['reward_to_risk']:.2f}" if e.kind == "equity" else
                  f"{t['structure']} legs {[(l['right'][0].upper() + str(l['strike']), l['quantity']) for l in t['legs']]} max loss ${t['economics']['max_loss']:.0f} "
                  f"max profit ${t['economics']['max_profit']:.0f} POP {t['prob_profit']:.0%}")
        print(f"       {detail}\n       thesis: {e.thesis}  risks: {e.key_risks}")
    d = slate.diagnostics
    print("DIAGNOSTICS: slots", d["sleeve_slots"], "fill", d["sleeve_fill"], "| exposure net", round(d["exposure"]["beta_weighted_delta_net"]),
          "share", round(d["exposure"]["directional_share"], 2), "| sectors", d["sector_breakdown"])
    print("clusters:", d["cluster_breakdown"])
    print("DROPPED by stage:", d["dropped_by_stage"])
    print("DROPPED by reason:", d["dropped_by_reason"])
    rec = [r for r in audit.read() if r["kind"] == "slate"][-1]["record"]
    same = Slate.from_dict(rec) == slate
    print(f"audit record reconstructs the slate exactly: {same}")
    assert same
    print("\nALL CHECKPOINTS PASSED")


def _cfg():
    try:
        from adesk.config import load_config

        return load_config(environ={k: "x" for k in ("TS_CLIENT_ID", "TS_CLIENT_SECRET", "TS_REFRESH_TOKEN", "TS_ACCOUNT_ID", "POLYGON_API_KEY", "ANTHROPIC_API_KEY")})
    except Exception:
        return None


if __name__ == "__main__":
    main()
