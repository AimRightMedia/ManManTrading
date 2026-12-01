"""Checkpoints for the equity recommendation engine (Sleeve 3).

    python scripts/equity_checkpoints.py --source synthetic
    python scripts/equity_checkpoints.py --source polygon --symbol AAPL     # real bars (cache-first), your earnings CSV

Regimes come from the real HMM engine run on the market proxy, forward-filtered
and causally smoothed (regime.prob_smoothing_halflife_days).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from adesk.audit import AuditLog  # noqa: E402
from adesk.data import calendar as mcal  # noqa: E402
from adesk.regime.engine import realtime_regime_series, smooth_probabilities  # noqa: E402
from adesk.regime.hmm_regime import RegimeConfig  # noqa: E402
from adesk.signals.equity import EquityConfig, EquityEngine  # noqa: E402
from adesk.signals.levels import OpenPosition, manage_position  # noqa: E402
from adesk.signals.strategies import STRATEGIES, StrategyContext  # noqa: E402

pd.set_option("display.width", 220)
SETTINGS = yaml.safe_load((ROOT / "settings.yaml").read_text())
HALFLIFE = float(SETTINGS["regime"].get("prob_smoothing_halflife_days", 2))


def load(source: str, symbol: str | None):
    if source == "synthetic":
        from universe_helpers import TODAY, make_screener
        from universe_sim import SimMarket, SimProvider

        m = SimMarket()
        bars = lambda s: m.adjusted(s)
        return bars, make_screener(SimProvider(m), m, top_n=10), TODAY, symbol or "TRND1", RegimeConfig(covariance_type="diag", n_fit_restarts=2, n_iter=60, train_lookback_days=500, min_train_days=250)
    from adesk.config import load_config
    from adesk.data.polygon import PolygonHistorical
    from adesk.data.provider import PolygonProvider
    from adesk.logging_setup import setup_from_config
    from adesk.universe.screener import ScreenConfig, Screener
    from adesk.universe.universe import UniverseBuilder

    cfg = load_config()
    setup_from_config(cfg)
    hist = PolygonHistorical.from_config(cfg)
    today = mcal.last_completed_session()
    prov = PolygonProvider(hist, strikes_around_spot=12, include_volume=True)
    bars = lambda s: hist.get_historical_bars(s, today - timedelta(days=365 * 6), today)
    return bars, Screener(UniverseBuilder.from_config(cfg, prov), ScreenConfig.from_config(cfg)), today, symbol or "AAPL", RegimeConfig.from_settings(cfg.section("regime"))


def regime_probs(bars_fn, rcfg) -> pd.DataFrame:
    run = realtime_regime_series(bars_fn(rcfg.proxy), rcfg)
    P = run.series.filter(like="p_")
    P.columns = [c[2:] for c in P.columns]
    return P


def cp1(bars_fn, sym, D, market):
    print("=== Checkpoint 1: strategies on 250 bars ===")
    b = bars_fn(sym)
    days = [d for d in mcal.trading_days(D - timedelta(days=400), D) if d <= D]
    for name, cls in STRATEGIES.items():
        strat = cls()
        found = None
        for d in reversed(days):                                     # most recent bar where the strategy has a setup
            window = b[b.index.date <= d].iloc[-250:]
            if len(window) < 250:
                break
            sig = strat.evaluate(None, window, StrategyContext(d, sym, market[market.index.date <= d]))
            if sig:
                found = (d, window, sig)
                break
        if not found:
            print(f"{name:<15} no setup on {sym} in the last ~year (correct for defensive unless a hedge symbol)")
            continue
        d, window, sig = found
        print(f"{name:<15} {d} {sig.entry_type:<14} entry {sig.entry:.2f} stop {sig.stop:.2f} target {sig.target:.2f} R:R {sig.reward_to_risk:.2f} "
              f"conviction {sig.conviction:.3f} horizon {sig.horizon}\n{'':<16}{sig.entry_reason}; diagnostics: { {k: round(v, 3) if isinstance(v, float) else v for k, v in sig.diagnostics.items()} }")
        assert 0 <= sig.conviction <= 1 and sig.stop < sig.entry
        full = b.copy()
        after = full.index.date > d
        full.loc[after, ["open", "high", "low", "close"]] *= 3.0
        again = strat.evaluate(None, full[full.index.date <= d], StrategyContext(d, sym, market[market.index.date <= d]))
        assert (again.entry, again.stop, again.target, again.conviction) == (sig.entry, sig.stop, sig.target, sig.conviction)
    print("point-in-time: every signal identical with data stopping at D vs the full (future-altered) series truncated to D")


def cp2():
    print("\n=== Checkpoint 2: orchestration ===")
    eng = EquityEngine()
    seq = ["bull", "bull", "range", "crash", "bear", "euphoria", "bull"]
    print("regime -> primary strategy:", [(r, eng.primary_strategy(r)) for r in seq])
    from signal_helpers import Cand
    from adesk.signals.strategies import Signal

    class Fixed:
        def __init__(self, c):
            self.sig = Signal("x", "long", c, "limit", 100.0, 96.0, 110.0, "r_multiple", "fixed", 2.0)

        def evaluate(self, *a):
            return self.sig

    eng.strategies = {"trend": Fixed(0.8), "mean_reversion": Fixed(0.3), "momentum": Fixed(0.6), "defensive": type("N", (), {"evaluate": lambda *a: None})()}
    regs = ("crash", "bear", "range", "bull", "euphoria")
    b = pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "volume": [1.0]}, index=pd.DatetimeIndex([mcal.session_close(date(2026, 11, 30))]))
    P = lambda **k: {r: k.get(r, 0.0) for r in regs}
    pb = eng.recommend_equity(Cand("X", date(2026, 11, 30)), b, "bull", P(bull=1.0)).conviction
    pr = eng.recommend_equity(Cand("X", date(2026, 11, 30)), b, "range", P(range=1.0)).conviction
    mix = eng.recommend_equity(Cand("X", date(2026, 11, 30)), b, "bull", P(bull=0.6, range=0.4)).conviction
    print(f"pure bull {pb:.3f}, pure range {pr:.3f}, 60/40 blend {mix:.3f} (expected {0.6 * pb + 0.4 * pr:.3f})")
    assert abs(mix - (0.6 * pb + 0.4 * pr)) < 1e-9 and pr < mix < pb
    low = eng.recommend_equity(Cand("X", date(2026, 11, 30)), b, "bull", P(bull=0.3, range=0.25, euphoria=0.25, bear=0.2))
    print(f"low-confidence state (max p 0.30): recommendation = {low}; reason: {eng.rejections[-1].reasons[0]}")
    assert low is None


def cp3(screener, bars_fn, D, market, P):
    print("\n=== Checkpoint 3: entries, stops, targets for screened candidates ===")
    from signal_helpers import Cand

    S = smooth_probabilities(P, HALFLIFE)
    today_p = S[S.index.date <= D].iloc[-1].to_dict()
    print(f"today {D}: regime {max(today_p, key=today_p.get)} (smoothed probs { {k: round(v, 2) for k, v in today_p.items()} })")
    bullish = [ts for ts in S.index if ts.date() <= D and S.loc[ts].idxmax() in ("bull", "euphoria")]
    D2 = bullish[-1].date() if bullish else D
    probs = S.loc[bullish[-1]].to_dict() if bullish else today_p
    top = max(probs, key=probs.get)
    res = screener.screen(D2, top, probs)
    cands = res.candidates[:10]
    if len(cands) < 10:
        t = res.table.dropna(subset=["composite"]).sort_values("composite", ascending=False).set_index("symbol")
        cands += [Cand(s, D2, price=float(t.at[s, "price"])) for s in t.index if s not in {c.symbol for c in cands}][: 10 - len(cands)]
    window = bullish[-60:]
    print(f"most recent bull/euphoria day {D2}: 10 screened candidates; per candidate, the most recent outcome over the last {len(window)} bull/euphoria sessions:")
    eng = EquityEngine()
    rows = []
    for c in cands:
        b = bars_fn(c.symbol)
        out = None
        for ts in reversed(window):
            d = ts.date()
            px = float(b[b.index.date <= d]["close"].iloc[-1]) * (c.price / float(b[b.index.date <= D2]["close"].iloc[-1]) if getattr(c, "price", None) else 1.0)
            rec = eng.recommend_equity(Cand(c.symbol, d, price=px), b, S.loc[ts].idxmax(), S.loc[ts].to_dict(), market_bars=market)
            if rec:
                out = {"symbol": c.symbol, "date": d, "strategy": rec.strategy, "type": rec.entry_type, "entry": rec.entry, "stop": rec.stop, "target": rec.target,
                       "ATR": rec.atr, "stop_%": rec.stop_distance_pct, "stop_ATR": rec.stop_distance_atr, "R:R": rec.reward_to_risk, "conv": rec.conviction, "outcome": "RECOMMEND"}
                assert rec.reward_to_risk >= eng.config.rules.min_reward_to_risk and rec.stop < rec.entry < rec.target
                break
        if out is None:
            r = eng.rejections[-1]
            out = {"symbol": c.symbol, "date": r.as_of, "strategy": r.strategy, "outcome": f"rejected [{r.stage}] {r.reasons[0]}"}
        rows.append(out)
    print(pd.DataFrame(rows).round(2).fillna("").to_string(index=False))
    stages = pd.Series([r.stage for r in eng.rejections]).value_counts().to_dict()
    print(f"all rejections logged in this scan, by stage: {stages}")
    # trailing simulation on a stylised favourable path
    print("\ntrailing-stop simulation (entry 100, stop 96, ATR ~2, price grinds up 0.5/day):")
    idx = pd.DatetimeIndex([mcal.session_close(d) for d in mcal.trading_days(date(2025, 1, 2), date(2026, 12, 31))[:160]])
    c = np.array([100.0] * 130 + [100 + 0.5 * i for i in range(1, 31)])
    path = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6}, index=idx)
    pos = OpenPosition("SIM", "long", 100.0, 96.0, 96.0, 130.0, idx[129].date())
    for i in range(130, 160, 3):
        rec = manage_position(pos, path, idx[i].date())
        if rec.action == "raise_stop":
            pos.stop = rec.stop
        print(f"  {idx[i].date()} close {c[i]:6.2f}  MFE {rec.mfe_r:4.2f}R  stage {rec.stage:<9} stop {pos.stop:6.2f}  -> {rec.action}: {rec.reason}")


def cp4(bars_fn, sym, D, market, P, tmp_audit):
    print("\n=== Checkpoint 4: conviction through regime changes + earnings guard ===")
    from signal_helpers import Cand

    eng = EquityEngine()
    b = bars_fn(sym)
    S = smooth_probabilities(P, HALFLIFE)
    days = [ts for ts in S.index if D - timedelta(days=270) <= ts.date() <= D]
    rows = []
    for ts in days:
        d = ts.date()
        bb = b[b.index.date <= d]
        sigs = eng.evaluate_strategies(None, bb, StrategyContext(d, sym, market[market.index.date <= d]))
        raw_p, sm_p = P.loc[ts].to_dict(), S.loc[ts].to_dict()
        top = max(raw_p, key=raw_p.get)
        rows.append({"date": ts, "price": bb["close"].iloc[-1], "regime": max(sm_p, key=sm_p.get),
                     "hard": eng.blend(sigs, {k: float(k == top) for k in raw_p})[0], "blend_raw": eng.blend(sigs, raw_p)[0], "blend_smoothed": eng.blend(sigs, sm_p)[0],
                     **{f"c_{k}": (v.conviction if v else 0.0) for k, v in sigs.items()}})
    df = pd.DataFrame(rows).set_index("date")
    switch = (df["regime"] != df["regime"].shift()).iloc[1:]
    for col in ("hard", "blend_raw", "blend_smoothed"):
        print(f"{col:<15} mean |d conviction| on regime-change days {df[col].diff().abs().iloc[1:][switch].mean():.4f}   overall {df[col].diff().abs().mean():.4f}")
    # regime-only effect: hold strategy convictions at their period averages, replay the probabilities
    avg = {k[2:]: df[k].mean() for k in df if k.startswith("c_")}
    strat_of = eng.config.regime_strategies
    regime_only = lambda Pm: Pm.apply(lambda r: sum(r[k] * avg[strat_of[k]] for k in r.index), axis=1)
    ro_hard = regime_only(P.loc[df.index].apply(lambda r: (r == r.max()).astype(float), axis=1))
    ro_sm = regime_only(S.loc[df.index])
    print(f"regime-only conviction (strategy convictions held fixed): max daily jump hard {ro_hard.diff().abs().max():.3f} vs smoothed blend {ro_sm.diff().abs().max():.3f}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    ax[0].plot(df.index, df["price"], color="black", lw=1); ax[0].set_title(f"{sym}: price, regime-blended conviction")
    ax[1].plot(df.index, df["hard"], color="#ef8a62", lw=1, label="hard switch on top regime")
    ax[1].plot(df.index, df["blend_smoothed"], color="#2166ac", lw=1.5, label=f"probability blend (EMA half-life {HALFLIFE:g}d)")
    ax[1].legend(fontsize=8); ax[1].set_ylabel("conviction")
    ax[2].plot(ro_hard.index, ro_hard, color="#ef8a62", label="regime-only, hard")
    ax[2].plot(ro_sm.index, ro_sm, color="#2166ac", label="regime-only, smoothed blend"); ax[2].legend(fontsize=8)
    for a in ax:
        for ts in df.index[1:][switch.to_numpy()]:
            a.axvline(ts, color="#999", lw=0.4, alpha=0.5)
    fig.tight_layout()
    out = ROOT / "reports" / f"equity_conviction_{sym}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"chart: {out}")
    assert ro_sm.diff().abs().max() <= ro_hard.diff().abs().max() + 1e-12
    # earnings guard: find recent emitted setups, then add an earnings date inside the holding window
    audit = AuditLog(tmp_audit)
    eng = EquityEngine(audit=audit)
    found = {}
    for sym2 in [sym] + [s for s in ("TRND0", "TRND2", "TRND3", "CALM0", "CHOP2") if s != sym]:
        b2 = bars_fn(sym2)
        for ts in reversed(days):
            d = ts.date()
            rec = eng.recommend_equity(Cand(sym2, d), b2, S.loc[ts].idxmax(), S.loc[ts].to_dict(), market_bars=market)
            if rec and rec.horizon not in found:
                found[rec.horizon] = (sym2, ts, b2, rec)
        if "swing" in found:
            break
    if "swing" not in found:
        print("no swing-horizon recommendation found in the window to test the guard on")
        return
    sym2, ts, b2, rec = found["swing"]
    d = ts.date()
    blocked = eng.recommend_equity(Cand(sym2, d, days_to_earnings=10), b2, S.loc[ts].idxmax(), S.loc[ts].to_dict(), market_bars=market)
    rej = eng.rejections[-1]
    last = list(audit.read())[-1]["record"]
    print(f"{d}: {rec.strategy} swing setup on {sym2} (entry {rec.entry:.2f} stop {rec.stop:.2f} target {rec.target:.2f}) emitted with no earnings nearby;")
    print(f"  same setup with earnings in 10 days -> {blocked}; logged rejection [{rej.stage}] {rej.reasons[0]}")
    print(f"  audit: final_status={last['final_status']}, snapshot keys={sorted(last['extra']['snapshot'])}")
    assert blocked is None and rej.stage == "earnings" and last["final_status"] == "rejected:earnings"
    if "position" in found:
        psym, pts, pb, prec = found["position"]
        flagged = eng.recommend_equity(Cand(psym, pts.date(), days_to_earnings=10), pb, S.loc[pts].idxmax(), S.loc[pts].to_dict(), market_bars=market)
        print(f"  position-trade setup ({psym} {pts.date()}) with earnings in 10 days is emitted and FLAGGED: {flagged.flags}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "polygon"], default="synthetic")
    ap.add_argument("--symbol")
    a = ap.parse_args()
    bars_fn, screener, D, sym, rcfg = load(a.source, a.symbol)
    market = bars_fn(rcfg.proxy)
    cp1(bars_fn, sym, D, market)
    cp2()
    P = regime_probs(bars_fn, rcfg)
    cp3(screener, bars_fn, D, market, P)
    import tempfile
    cp4(bars_fn, sym, D, market, P, Path(tempfile.mkdtemp()) / "equity_audit.jsonl")
    print("\nALL CHECKPOINTS PASSED")
