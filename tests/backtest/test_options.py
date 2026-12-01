"""CHECK 2: option fills from real quotes, daily marking/theta, expiration & assignment, exit rules, costs."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from adesk.backtest.costs import CostModel
from adesk.backtest.engine import Decision, EngineSettings, OptionEntry
from adesk.backtest.strategy import FixedRegime, StrategyConfig, SystemStrategy
from adesk.data import calendar as mcal
from backtest_helpers import Scripted
from backtest_sim import BTMarket, build

D0 = date(2024, 3, 4)
EXP = date(2024, 4, 19)           # monthly, 46 DTE at D0
REAL = CostModel()


def market_with(path, iv=0.20, sym="QUIET"):
    m = BTMarket(n_per_kind=1)
    idx = m.index
    close = pd.Series(100.0, index=idx)
    for (a, b), (p0, p1) in path.items():           # linear segments between dates
        sel = (idx.date >= a) & (idx.date <= b)
        close[sel] = np.linspace(p0, p1, sel.sum())
    after = idx.date > max(b for _, b in path)
    close[after] = close[~after].iloc[-1]
    df = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close, "volume": 5e6}, index=idx)
    m.set_bars(sym, df, iv=iv)
    return m


def put_spread(contracts=2, short=95.0, long=90.0, exp=EXP, sym="QUIET"):
    return OptionEntry(sym, "put_credit_spread", "income", contracts,
                       [{"right": "put", "strike": short, "expiration": exp, "quantity": -1}, {"right": "put", "strike": long, "expiration": exp, "quantity": 1}],
                       "credit", None, reason="scripted short put spread")


def run_scripted(m, orders, end=date(2024, 4, 26), costs=REAL, settings=None):
    s = Scripted({D0: orders})
    bt = build(m, D0, end, lambda g: s, costs=costs, settings=settings or EngineSettings(rate=m.rate))
    return bt, bt.run(D0, end)


def test_legs_fill_next_day_at_real_quotes_with_spread_fraction():
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)})
    bt, res = run_scripted(m, [put_spread()])
    legs = res.fills[res.fills["kind"] == "option_leg"].head(2)
    nxt = date(2024, 3, 5)
    assert (legs["fill_ts"] == mcal.snapshot_time(nxt)).all()
    for _, f in legs.iterrows():
        K = float(f["symbol"].split("P")[-1])
        q = bt.m.leg_quote("QUIET", EXP, "put", K, nxt)
        half = (q["ask"] - q["bid"]) / 2
        frac = REAL.spread_fraction(q["bid"], q["ask"])
        expected = q["mid"] - frac * half if f["side"] == "sell" else q["mid"] + frac * half
        assert f["price"] == pytest.approx(expected)
        assert f["commission"] == pytest.approx(0.65 * 2)


def test_quiet_underlying_short_spread_gains_from_theta():
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)})
    bt, res = run_scripted(m, [put_spread(short=97.5, long=92.5)], end=date(2024, 4, 12))
    p = next(iter(bt.book.options.values()))
    hist = pd.DataFrame(p.mark_history, columns=["date", "value", "theta"]).set_index("date")
    pnl = hist["value"] + p.cash_flows
    steps = pnl.diff().dropna()
    assert (steps >= -0.01).all()                                  # never loses with spot/IV unchanged
    assert (steps > 0).mean() > 0.6 and pnl.iloc[-1] > pnl.iloc[0]
    assert (hist["theta"] > 0).all()                               # short premium: positive theta every day, recomputed daily
    print(f"\ntheta P&L: day1 {pnl.iloc[0]:.2f} -> {pnl.iloc[-1]:.2f} over {len(pnl)} sessions; theta day1 {hist['theta'].iloc[0]:.2f}/day, last {hist['theta'].iloc[-1]:.2f}/day")


def test_all_otm_expiration_keeps_full_credit():
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)})
    bt, res = run_scripted(m, [put_spread()])
    t = res.trades.iloc[0]
    assert t["action"] == "expire" and not t["assigned"]
    credit = t["premium"]                                           # $ received at fill prices
    assert t["gross_pnl"] == pytest.approx(credit)
    assert t["pnl"] == pytest.approx(credit - 0.65 * 4)             # entry commissions only; nothing to pay at expiry
    assert set(res.fills[res.fills["kind"] == "settlement"]["side"]) == {"expire"}


def test_itm_assignment_is_exactly_the_defined_max_loss():
    m = market_with({(date(2024, 1, 2), D0): (100, 100), (date(2024, 3, 6), date(2024, 4, 19)): (100, 82)})
    bt, res = run_scripted(m, [put_spread()])
    t = res.trades.iloc[0]
    assert t["assigned"] and t["assigned_legs"] == 1
    width_loss = (5.0 - t["entry_price"]) * 100 * 2
    assert t["gross_pnl"] == pytest.approx(-width_loss)
    assert -t["gross_pnl"] == pytest.approx(t["max_loss"])           # exactly the defined max loss...
    assert t["pnl"] == pytest.approx(-t["max_loss"] - 0.65 * 4)      # ...plus entry commissions, not more
    sides = sorted(res.fills[res.fills["kind"] == "settlement"]["side"])
    assert sides == ["assign", "exercise"]
    assert not bt.book.equities                                     # both legs ITM: shares net to zero


def test_pin_risk_between_strikes_leaves_shares_sold_next_open():
    m = market_with({(date(2024, 1, 2), D0): (100, 100), (date(2024, 3, 6), date(2024, 4, 19)): (100, 92.5), (date(2024, 4, 22), date(2024, 4, 22)): (91.0, 91.0)})
    bt, res = run_scripted(m, [put_spread()])
    t = res.trades[res.trades["kind"] == "option"].iloc[0]
    resid = res.trades[res.trades["kind"] == "equity"].iloc[0]
    assert "assignment_residual_shares" in t["flags"] and resid["units"] == 200
    assert resid["exit_reason"].startswith("sell shares left by assignment")
    assert resid["pnl"] < 0                                         # the weekend gap cost money: pin risk is real, and booked


def test_missing_chain_skip_or_flagged_reprice():
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)})
    m.missing.add(("QUIET", date(2024, 3, 5)))
    bt, res = run_scripted(m, [put_spread()])
    assert res.trades.empty and "no quote on fill day" in res.skipped.iloc[0]["reason"]
    entry = put_spread()
    for l in entry.legs:
        l.update({"iv": 0.2, "bid": 1.0, "ask": 1.06})
    bt, res = run_scripted(m, [entry], settings=EngineSettings(rate=m.rate, missing_chain_policy="reprice"))
    assert "model_fill" in res.trades.iloc[0]["flags"]              # never silent


class _NoScreen:
    def screen(self, *a, **k):
        class R:
            candidates = []
        return R()


class ScriptedSystem(SystemStrategy):
    """Live management rules (structure engine exit plans) + a scripted entry."""

    def __init__(self, orders, regime="range"):
        super().__init__(_NoScreen(), FixedRegime(regime), StrategyConfig(sleeves=("income", "asymmetric")))
        self.orders = orders

    def decide(self, ctx):
        dec = super().decide(ctx)
        dec.orders += self.orders.pop(ctx.as_of, [])
        return dec


def system_run(m, entry, end=date(2024, 4, 19), costs=REAL, regime="range"):
    s = ScriptedSystem({D0: [entry]}, regime)
    bt = build(m, D0, end, lambda g: s, costs=costs)
    return bt, bt.run(D0, end)


def test_21_dte_time_exit_fires():
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)}, iv=0.30)
    bt, res = system_run(m, put_spread(short=100.0, long=95.0))     # at-the-money: premium decays too slowly to hit 50% before 21 DTE
    t = res.trades.iloc[0]
    assert t["exit_reason"].startswith("time_exit_21dte"), t["exit_reason"]
    assert mcal.trading_days(t["exit_decision_ts"].date(), t["exit_decision_ts"].date())
    assert (EXP - t["exit_decision_ts"].date()).days <= 21 < (EXP - mcal.previous_trading_day(t["exit_decision_ts"].date())).days
    assert t["exit_ts"].date() > t["exit_decision_ts"].date()


def test_profit_target_and_stop_rules():
    up = market_with({(date(2024, 1, 2), D0): (100, 100), (date(2024, 3, 6), date(2024, 3, 20)): (100, 112)})
    _, res = system_run(up, put_spread(short=97.5, long=92.5))
    assert res.trades.iloc[0]["exit_reason"].startswith("profit_target")
    down = market_with({(date(2024, 1, 2), D0): (100, 100), (date(2024, 3, 6), date(2024, 3, 20)): (100, 90)})
    _, res = system_run(down, put_spread(short=97.5, long=92.5))
    t = res.trades.iloc[0]
    assert t["exit_reason"].startswith("stop") and -t["gross_pnl"] <= t["max_loss"]


def test_costs_zero_vs_realistic():
    out = {}
    for name, c in (("zero", CostModel.zero()), ("realistic", REAL)):
        m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)}, iv=0.30)
        bt, res = system_run(m, put_spread(contracts=10, short=100.0, long=95.0), costs=c)
        f = res.fills
        out[name] = {"equity": res.equity_curve["equity"].iloc[-1], "commissions": f["commission"].sum(), "spread": f["spread_cost"].sum(),
                     "contracts": int(f.loc[f["kind"] == "option_leg", "units"].sum())}
    z, r = out["zero"], out["realistic"]
    paid = r["commissions"] + r["spread"]
    print(f"\ncosts: commissions ${r['commissions']:.2f} + spread ${r['spread']:.2f} = ${paid:.2f} on {r['contracts']} contracts; "
          f"return zero-cost {z['equity'] / 1e5 - 1:+.4%} vs realistic {r['equity'] / 1e5 - 1:+.4%} (diff {(z['equity'] - r['equity']) / 1e5:.4%})")
    assert z["commissions"] == 0 and z["spread"] == 0 and r["contracts"] == z["contracts"] == 40
    assert r["commissions"] == pytest.approx(0.65 * 40)
    assert z["equity"] - r["equity"] == pytest.approx(paid, rel=1e-6)     # every dollar of cost is in the equity curve


def test_unquoted_position_is_still_managed_on_a_flagged_model_mark():
    """Regression: a structure whose quotes vanish must not ride to expiry unmanaged."""
    m = market_with({(date(2024, 1, 2), date(2024, 12, 31)): (100, 100)}, iv=0.30)
    for d in mcal.trading_days(date(2024, 3, 20), date(2024, 4, 5)):
        m.missing.add(("QUIET", d))
    entry = OptionEntry("QUIET", "call_debit_spread", "asymmetric", 2,
                        [{"right": "call", "strike": 100.0, "expiration": EXP, "quantity": 1}, {"right": "call", "strike": 110.0, "expiration": EXP, "quantity": -1}],
                        "debit", None, reason="scripted debit spread")
    bt, res = system_run(m, entry, regime="bull")
    t = res.trades.iloc[0]
    assert t["exit_reason"].startswith("time_exit") and "[deferred: no quote]" in t["exit_reason"]
    assert "managed_on_model_mark" in t["flags"] and "mark_repriced_missing_quote" in t["flags"]
    assert t["exit_decision_ts"].date() == date(2024, 4, 1)                       # first session <= 21 DTE (Mar 29 2024 was Good Friday)
    assert t["exit_ts"].date() == date(2024, 4, 8) and t["action"] != "expire"     # filled at real quotes the day they return
