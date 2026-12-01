"""Checkpoints for the backtester (synthetic market, offline).

    python scripts/backtest_checkpoints.py            # full: 5y equity run + full-history walk-forward (~30-60 min)
    python scripts/backtest_checkpoints.py --quick    # shorter walk-forward

Real data: `python main.py backtest --start 2019-01-02 --end 2025-12-31` (Polygon cache; backfill first).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "backtest")]

from adesk.logging_setup import setup_logging  # noqa: E402

setup_logging(log_dir=Path(tempfile.mkdtemp()), console=False)

import pandas as pd  # noqa: E402

from adesk.backtest.metrics import sharpe  # noqa: E402
from adesk.backtest.report import build_report  # noqa: E402
from adesk.backtest.strategy import StrategyConfig, StrategyParams, SystemStrategy  # noqa: E402
from adesk.backtest.walkforward import WalkForward, WalkForwardConfig  # noqa: E402
from adesk.regime.hmm_regime import RegimeConfig  # noqa: E402
from adesk.risk.limits import RiskLimits  # noqa: E402
from backtest_helpers import equity_backtest  # noqa: E402
from backtest_sim import BTMarket, build, make_screener  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def check1() -> None:
    print("=== Checkpoint 1: single-sleeve equity backtest, 5 years, full pipeline ===")
    t = time.time()
    bt, res = equity_backtest()
    f = res.fills
    same = int((f["fill_ts"] == f["decision_ts"]).sum())
    assert same == 0 and (f["fill_ts"] > f["decision_ts"]).all()
    print(f"  {len(res.equity_curve)} sessions, {len(res.trades)} trades, final equity {res.equity_curve['equity'].iloc[-1]:,.0f} ({time.time() - t:.0f}s)")
    print(f"  fills with fill_ts == decision_ts: {same}  (asserted 0)")
    print(res.trades[["symbol", "units", "entry_decision_ts", "entry_ts", "entry_price", "exit_ts", "exit_price", "pnl", "exit_reason"]].head(6).to_string(index=False))


def check2() -> None:
    print("\n=== Checkpoint 2: options mechanics (see tests/backtest/test_options.py for the assertions) ===")
    import test_options as T

    m = T.market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)})
    bt, res = T.run_scripted(m, [T.put_spread(short=97.5, long=92.5)], end=date(2024, 4, 12))
    p = next(iter(bt.book.options.values()))
    h = pd.DataFrame(p.mark_history, columns=["date", "value", "theta"])
    print(f"  theta: P&L {h['value'].iloc[0] + p.cash_flows:+.2f} -> {h['value'].iloc[-1] + p.cash_flows:+.2f} over {len(h)} sessions; theta {h['theta'].iloc[0]:.2f} -> {h['theta'].iloc[-1]:.2f} $/day")
    _, res = T.run_scripted(T.market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)}), [T.put_spread()])
    t = res.trades.iloc[0]
    print(f"  all OTM at expiry: credit ${t['premium']:.2f} kept, gross {t['gross_pnl']:.2f}, net {t['pnl']:.2f} (entry commissions only)")
    _, res = T.run_scripted(T.market_with({(date(2024, 1, 2), T.D0): (100, 100), (date(2024, 3, 6), date(2024, 4, 19)): (100, 82)}), [T.put_spread()])
    t = res.trades.iloc[0]
    print(f"  short put ITM, assigned: gross {t['gross_pnl']:.2f} vs defined max loss {-t['max_loss']:.2f}; net {t['pnl']:.2f}")
    out = {}
    for name, c in (("zero", T.CostModel.zero()), ("realistic", T.REAL)):
        mm = T.market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)}, iv=0.30)
        _, r = T.system_run(mm, T.put_spread(contracts=10, short=100.0, long=95.0), costs=c)
        out[name] = r
    z, r = out["zero"], out["realistic"]
    paid = r.fills["commission"].sum() + r.fills["spread_cost"].sum()
    n = int(r.fills.loc[r.fills["kind"] == "option_leg", "units"].sum())
    zr, rr = z.equity_curve["equity"].iloc[-1] / 1e5 - 1, r.equity_curve["equity"].iloc[-1] / 1e5 - 1
    print(f"  costs: ${paid:.2f} paid on {n} contracts; return {zr:+.3%} (zero cost) vs {rr:+.3%} (realistic): {zr - rr:.3%} lost to costs")
    print(f"  exit: {r.trades.iloc[0]['exit_reason']}")


def check34(quick: bool) -> None:
    print("\n=== Checkpoint 3: walk-forward, all three sleeves, full history ===")
    m = BTMarket(n_per_kind=2)
    start, end = (date(2019, 1, 2), date(2022, 12, 30)) if quick else (date(2018, 7, 2), date(2026, 11, 27))
    rc = RegimeConfig(n_fit_restarts=2, train_lookback_days=756, min_train_days=378)
    grid = (StrategyParams(0.20, 0.25, 0.50), StrategyParams(0.35, 0.40, 0.50), StrategyParams(0.20, 0.25, 0.65))
    cfg = StrategyConfig(rebalance_every=5)
    mk = lambda params, regime: build(m, start, end, lambda g: SystemStrategy(make_screener(g, m), regime, cfg, params))
    t = time.time()
    wf = WalkForward(mk, m.bars("SPY"), WalkForwardConfig(252, 126, grid, rc), progress=lambda s: print("  " + s, flush=True)).run(start, end)
    print(f"  ({time.time() - t:.0f}s)")
    oos_days = [d for f in wf.folds for d in pd.Index(f.oos.equity_curve.index)]
    assert list(wf.curve.index) == oos_days
    print(f"  curve = concatenation of {len(wf.folds)} OOS segments only ({len(wf.curve)} sessions); parameters frozen per segment (asserted every bar)")
    is_s, oos_s = sharpe(wf.is_returns), sharpe(wf.oos_returns)
    print(f"\n  {'':<14}{'in-sample':>12}{'out-of-sample':>15}\n  {'Sharpe':<14}{is_s:>12.2f}{oos_s:>15.2f}")
    if is_s - oos_s > 0.5:
        print(f"  GAP {is_s - oos_s:+.2f}: that gap is the overfit measurement. The in-sample number is not a result.")
    print("\n=== Checkpoint 4: out-of-sample report ===")
    print(build_report(wf, m.bars("SPY")["close"], RiskLimits()).text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["1", "2", "34"])
    a = ap.parse_args()
    if a.only in (None, "1"):
        check1()
    if a.only in (None, "2"):
        check2()
    if a.only in (None, "34"):
        check34(a.quick)
