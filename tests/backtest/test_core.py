"""CHECK 1: event-driven core -- no same-bar fills, complete trade log, point-in-time decisions."""

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from adesk.backtest.book import Book, EquityPosition, Fill, SameBarFillError
from adesk.backtest.costs import CostModel
from adesk.backtest.data import LookAheadError
from adesk.backtest.engine import EquityEntry, EquityExit
from adesk.data import calendar as mcal
from backtest_helpers import CHECK1, Scripted, equity_backtest
from backtest_sim import BTMarket, build


@pytest.fixture(scope="module")
def run5():
    return equity_backtest()


def test_five_year_equity_curve(run5):
    bt, res = run5
    curve = res.equity_curve
    sessions = mcal.trading_days(*CHECK1)
    assert list(curve.index) == sessions and len(sessions) > 1200            # every session, in order
    assert curve["equity"].notna().all() and (curve["equity"] > 0).all()
    assert len(res.trades) >= 10
    print(f"\n5y equity sleeve: {len(res.trades)} trades, final equity {curve['equity'].iloc[-1]:,.0f}")


def test_no_fill_on_its_decision_bar(run5):
    bt, res = run5
    f = res.fills
    assert len(f) > 0
    assert (f["fill_ts"] != f["decision_ts"]).all()                         # the checkpoint assertion
    assert (f["fill_ts"] > f["decision_ts"]).all()
    eq = f[f["kind"] == "equity"]
    nxt = {d: mcal.trading_days(d + timedelta(days=1), d + timedelta(days=10))[0] for d in {t.date() for t in eq["decision_ts"]}}
    for _, r in eq.iterrows():                                               # decided at close of d -> filled at OPEN of the next session
        assert r["fill_ts"].date() == nxt[r["decision_ts"].date()]
        assert r["fill_ts"] == mcal.session_open(r["fill_ts"].date())


def test_trade_log_is_complete(run5):
    _, res = run5
    t = res.trades
    for col in ("entry_ts", "exit_ts", "entry_price", "exit_price", "units", "entry_reason", "exit_reason", "entry_decision_ts", "exit_decision_ts", "pnl"):
        assert t[col].notna().all(), col
    assert (t["entry_reason"].str.len() > 10).all() and (t["exit_reason"].str.len() > 5).all()
    assert (t["exit_ts"] > t["entry_ts"]).all()
    assert (t["entry_ts"] > t["entry_decision_ts"]).all() and (t["exit_ts"] > t["exit_decision_ts"]).all()
    assert (t["costs"] > 0).all()                                            # commissions on both sides


def test_equity_reconciles(run5):
    _, res = run5
    end = res.equity_curve.iloc[-1]
    open_pnl = end["equity"] - 100_000 - res.trades["pnl"].sum()
    # whatever is not in closed trades is in positions still open at the end
    assert abs(open_pnl) < 100_000 * 0.2


def test_decisions_cannot_see_the_future():
    m = BTMarket(n_per_kind=1)
    start, end = date(2024, 3, 1), date(2024, 3, 15)

    class Peek(Scripted):
        def decide(self, ctx):
            ctx.provider.chain("SPY", date(2024, 4, 19), ctx.as_of + timedelta(days=1))

    bt = build(m, start, end, lambda g: Peek())
    with pytest.raises(LookAheadError):
        bt.run(start, end)
    # bars requested "to the end of time" are clamped to the decision date
    seen = []

    class Bars(Scripted):
        def decide(self, ctx):
            b = ctx.provider.bars("SPY", date(2020, 1, 1), date(2030, 1, 1))
            seen.append((ctx.as_of, b.index[-1].date()))
            return super().decide(ctx)

    build(m, start, end, lambda g: Bars()).run(start, end)
    assert all(a == b for a, b in seen) and len(seen) > 5


def test_same_bar_fill_is_impossible():
    book = Book(1000)
    t = datetime(2024, 3, 1, 16, 0)
    with pytest.raises(SameBarFillError):
        book.record_fill(Fill("o", "p", t, t, "SPY", "equity", "buy", 1, 1.0, 0.0, 0.0))


def test_scripted_fill_at_next_open_with_costs():
    m = BTMarket(n_per_kind=1)
    d0, d1 = date(2024, 3, 4), date(2024, 3, 5)
    s = Scripted({d0: [EquityEntry("SPY", "long", 10, 1.0, 1e9, reason="test entry")], date(2024, 3, 7): lambda ctx: [EquityExit(next(iter(ctx.book.equities)), "test exit")]})
    bt = build(m, d0, date(2024, 3, 12), lambda g: s, costs=CostModel(equity_slippage_bps=10, equity_per_share=0.01, equity_min_per_order=1.0))
    res = bt.run(d0, date(2024, 3, 12))
    open1 = float(m.bars("SPY").loc[lambda b: b.index.date == d1, "open"].iloc[0])
    tr = res.trades.iloc[0]
    assert tr["entry_price"] == pytest.approx(open1 * 1.001)
    assert tr["entry_ts"] == mcal.session_open(d1) and tr["exit_ts"] == mcal.session_open(date(2024, 3, 8))
    assert tr["costs"] == pytest.approx(2.0)
    assert tr["entry_reason"] == "test entry" and tr["exit_reason"] == "test exit"
