"""Out-of-sample metrics, attribution and the overfit diagnostic.

Conventions: daily simple returns of the equity curve (costs already inside it),
252 sessions a year, risk-free 0 for Sharpe/Sortino (state it; don't hide it).
A day's return is attributed to the regime the system ACTED on at the previous
close (the regime that chose the positions held through that day).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

ANN = 252
EULER_GAMMA = 0.5772156649


def sharpe(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ANN)) if len(r) > 2 and sd > 0 else math.nan


def sortino(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    dd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    return float(r.mean() / dd * math.sqrt(ANN)) if len(r) > 2 and dd > 0 else math.nan


def drawdown(equity: pd.Series) -> tuple[float, int, Any, Any]:
    """(max drawdown as a positive fraction, longest underwater duration in sessions, peak date, trough date)."""
    peak = equity.cummax()
    dd = 1 - equity / peak
    trough = dd.idxmax()
    under, longest, cur = dd > 1e-12, 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return float(dd.max()), int(longest), equity.loc[:trough].idxmax(), trough


def cagr(equity: pd.Series, start_equity: float) -> float:
    n = len(equity)
    return float((equity.iloc[-1] / start_equity) ** (ANN / n) - 1) if n and start_equity > 0 else math.nan


def performance(curve: pd.DataFrame, trades: pd.DataFrame, start_equity: float) -> dict[str, Any]:
    eq = curve["equity"]
    r = eq.pct_change()
    r.iloc[0] = eq.iloc[0] / start_equity - 1
    mdd, dur, pk, tr = drawdown(pd.concat([pd.Series([start_equity], index=[None]), eq]).reset_index(drop=True))
    t = trades if trades is not None and len(trades) else pd.DataFrame(columns=["pnl"])
    wins, losses = t.loc[t["pnl"] > 0, "pnl"], t.loc[t["pnl"] <= 0, "pnl"]
    invested = (curve.get("n_equity", 0) + curve.get("n_options", 0)) > 0
    return {
        "start": curve.index[0], "end": curve.index[-1], "sessions": len(curve),
        "total_return": float(eq.iloc[-1] / start_equity - 1), "cagr": cagr(eq, start_equity),
        "ann_vol": float(r.std(ddof=1) * math.sqrt(ANN)), "sharpe": sharpe(r), "sortino": sortino(r),
        "max_drawdown": mdd, "max_dd_duration_sessions": dur,
        "trades": int(len(t)), "win_rate": float(len(wins) / len(t)) if len(t) else math.nan,
        "avg_win": float(wins.mean()) if len(wins) else math.nan, "avg_loss": float(losses.mean()) if len(losses) else math.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else math.inf if len(wins) else math.nan,
        "exposure": float(invested.mean()) if hasattr(invested, "mean") else math.nan,
        "costs": float(t["costs"].sum()) if "costs" in t else math.nan,
    }


def worst_trades(trades: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    cols = [c for c in ("symbol", "kind", "sleeve", "structure", "entry_ts", "exit_ts", "units", "pnl", "regime", "exit_reason") if c in trades]
    return trades.nsmallest(n, "pnl")[cols]


def daily_returns(curve: pd.DataFrame, start_equity: float) -> pd.Series:
    r = curve["equity"].pct_change()
    r.iloc[0] = curve["equity"].iloc[0] / start_equity - 1
    return r


def by_regime(curve: pd.DataFrame, trades: pd.DataFrame, start_equity: float) -> pd.DataFrame:
    r = daily_returns(curve, start_equity)
    acted = curve["regime"].shift(1).fillna("unknown").replace("", "unknown")   # regime decided at the previous close
    rows = []
    for g, rr in r.groupby(acted):
        tt = trades[trades["regime"] == g] if trades is not None and len(trades) else pd.DataFrame(columns=["pnl"])
        rows.append({"regime": g, "days": len(rr), "share_of_days": len(rr) / len(r), "compounded_return": float((1 + rr).prod() - 1),
                     "ann_return": float((1 + rr).prod() ** (ANN / len(rr)) - 1), "sharpe": sharpe(rr),
                     "trades_entered": len(tt), "trade_pnl": float(tt["pnl"].sum()) if len(tt) else 0.0,
                     "trade_win_rate": float((tt["pnl"] > 0).mean()) if len(tt) else math.nan})
    return pd.DataFrame(rows).set_index("regime").sort_values("days", ascending=False)


def sleeve_pnl(curve: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in curve.columns if c.startswith("pnl_")]
    return curve[cols].ffill().fillna(0.0).diff().fillna(curve[cols].ffill().fillna(0.0).iloc[0]).rename(columns=lambda c: c[4:])


def by_sleeve(curve: pd.DataFrame, trades: pd.DataFrame, start_equity: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-sleeve $ P&L, return contribution, Sharpe of its daily contribution, and the correlation of sleeves' daily P&L."""
    p = sleeve_pnl(curve)
    prev = curve["equity"].shift(1).fillna(start_equity)
    rows = []
    total = p.sum().sum()
    for s in p.columns:
        contrib = p[s] / prev
        tt = trades[trades["sleeve"] == s] if trades is not None and len(trades) else pd.DataFrame(columns=["pnl"])
        rows.append({"sleeve": s, "pnl": float(p[s].sum()), "share_of_total_pnl": float(p[s].sum() / total) if total else math.nan,
                     "return_contribution": float(contrib.sum()), "sharpe_of_contribution": sharpe(contrib),
                     "worst_day": float(p[s].min()), "trades": len(tt), "win_rate": float((tt["pnl"] > 0).mean()) if len(tt) else math.nan,
                     "profit_factor": float(tt.loc[tt.pnl > 0, "pnl"].sum() / -tt.loc[tt.pnl <= 0, "pnl"].sum()) if len(tt) and (tt.pnl <= 0).any() and tt.loc[tt.pnl <= 0, "pnl"].sum() < 0 else math.nan})
    corr = p.loc[:, (p != 0).any()].corr()
    return pd.DataFrame(rows).set_index("sleeve"), corr


def by_month(curve: pd.DataFrame, start_equity: float) -> pd.DataFrame:
    r = daily_returns(curve, start_equity)
    idx = pd.to_datetime(pd.Index(r.index))
    m = (1 + pd.Series(r.to_numpy(), index=idx)).groupby([idx.year, idx.month]).prod() - 1
    t = m.unstack()
    t.index.name, t.columns.name = "year", "month"
    t["year"] = (1 + t.fillna(0)).prod(axis=1) - 1
    return t


def option_stats(trades: pd.DataFrame) -> dict[str, Any]:
    if trades is None or trades.empty or "kind" not in trades:
        return {}
    o = trades[trades["kind"] == "option"]
    if o.empty:
        return {"option_trades": 0}
    cr, db = o[o["direction"] == "credit"], o[o["direction"] == "debit"]
    held = (o["entry_dte"] - o["exit_dte"]).astype(float)
    return {
        "option_trades": len(o), "credit_trades": len(cr), "debit_trades": len(db),
        "premium_collected": float(cr["premium"].sum()), "premium_kept_gross": float(cr["gross_pnl"].sum()),
        "premium_capture_pct": float(cr["gross_pnl"].sum() / cr["premium"].sum()) if len(cr) and cr["premium"].sum() else math.nan,
        "premium_paid": float(db["premium"].sum()), "debit_gross_pnl": float(db["gross_pnl"].sum()),
        "debit_return_on_premium": float(db["gross_pnl"].sum() / db["premium"].sum()) if len(db) and db["premium"].sum() else math.nan,
        "avg_dte_at_entry": float(o["entry_dte"].mean()), "avg_days_held_dte": float(held.mean()), "avg_dte_at_exit": float(o["exit_dte"].mean()),
        "assignments": int(o["assigned_legs"].sum()), "expired": int((o["action"] == "expire").sum()),
        "avg_pct_of_max_profit": float(o["pct_of_max_profit"].replace([np.inf, -np.inf], np.nan).mean()),
        "exit_reasons": o["exit_reason"].str.split(":").str[0].value_counts().to_dict(),
        "costs": float(o["costs"].sum()),
    }


def benchmark(prices: pd.Series, dates: Sequence, start_equity: float) -> dict[str, Any]:
    """Buy-and-hold over the identical sessions: bought at the close before the first session."""
    p = prices.copy()
    p.index = [ts.date() if hasattr(ts, "date") else ts for ts in p.index]
    first = list(dates)[0]
    base = float(p[[d for d in p.index if d < first][-1]])
    eq = start_equity * p.loc[list(dates)] / base
    curve = pd.DataFrame({"equity": eq, "n_equity": 1, "n_options": 0})
    return performance(curve, None, start_equity)


def deflated_sharpe(returns: pd.Series, trial_sharpes: Sequence[float], n_trials: int) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014). Sharpe ratios are PER PERIOD (daily) inside the formula.
    DSR = P(true SR > SR0), SR0 = expected max of n_trials Sharpes under the null of zero skill."""
    r = pd.Series(returns).dropna()
    T = len(r)
    sr = float(r.mean() / r.std(ddof=1)) if T > 2 and r.std(ddof=1) > 0 else math.nan
    ts = np.array([s / math.sqrt(ANN) for s in trial_sharpes if s is not None and math.isfinite(s)])
    var = float(ts.var(ddof=1)) if len(ts) > 1 else (1.0 / T)
    if n_trials <= 1:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(var) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * math.e)))
    g3, g4 = float(skew(r)), float(kurtosis(r, fisher=False))
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    z = (sr - sr0) * math.sqrt(T - 1) / denom
    psr = norm.cdf(sr * math.sqrt(T - 1) / denom)
    return {"sharpe_daily": sr, "sharpe_annual": sr * math.sqrt(ANN), "sr0_annual": sr0 * math.sqrt(ANN), "n_trials": n_trials,
            "skew": g3, "kurtosis": g4, "psr": float(psr), "dsr": float(norm.cdf(z)), "T": T}
