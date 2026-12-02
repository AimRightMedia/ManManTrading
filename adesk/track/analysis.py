"""What the gaps between the three tracks mean.

* degradation report -- realized win rate, average win / loss and slippage per trade against what the BACKTEST
  assumed (its OOS trade statistics and its fill model). This is the number that says whether the system still works.
* attribution on the actual track -- P&L by sleeve, regime, strategy, symbol and conviction decile. The decile
  table answers whether conviction means anything: if the bottom decile beats the top, the scoring is broken.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest.costs import CostModel
from adesk.track.tracks import TrackSet, trades_frame


@dataclass(frozen=True)
class Expectations:
    """What the backtest said to expect. Slippage assumptions are the backtest's own fill model."""

    win_rate: float
    avg_win: float
    avg_loss: float
    trades: int
    option_spread_fraction: float
    wide_spread_fraction: float
    equity_slippage_bps: float
    source: str

    @classmethod
    def from_backtest(cls, performance: dict[str, Any], costs: CostModel, source: str) -> Expectations:
        return cls(float(performance["win_rate"]), float(performance["avg_win"]), float(performance["avg_loss"]), int(performance["trades"]),
                   costs.option_spread_fraction, costs.wide_spread_fraction, costs.equity_slippage_bps, source)

    @classmethod
    def from_summary(cls, path: Path | str) -> Expectations:
        """``summary.json`` written by ``main.py backtest`` next to report.txt."""
        d = json.loads(Path(path).read_text())
        return cls.from_backtest(d["performance"], CostModel(**d["costs"]), f"backtest summary {path}")

    @classmethod
    def latest(cls, reports_dir: Path | str) -> Expectations | None:
        found = sorted(Path(reports_dir).glob("backtest_*/summary.json"))
        return cls.from_summary(found[-1]) if found else None


def _wr_se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-9) / n) if n else math.nan


def degradation_report(ts: TrackSet, exp: Expectations) -> tuple[pd.DataFrame, list[str]]:
    """Backtest vs recommended (modeled) vs actual. Returns (table, plain-language findings)."""
    rows, findings = {}, []
    rows["backtest (expected)"] = {"trades": exp.trades, "win_rate": exp.win_rate, "avg_win": exp.avg_win, "avg_loss": exp.avg_loss,
                                   "slippage_per_trade": math.nan, "assumed_slippage_per_trade": math.nan, "slippage_vs_assumed": math.nan}
    for k in ("recommended", "quant_only", "actual"):
        t = trades_frame([x for x in ts.trades[k] if not x.open])
        n = len(t)
        wins, losses = (t[t["pnl"] > 0]["pnl"], t[t["pnl"] <= 0]["pnl"]) if n else (pd.Series(dtype=float), pd.Series(dtype=float))
        slip = float(t["slippage"].sum() / n) if n and k == "actual" else math.nan
        assumed = float(t["assumed_slippage"].sum() / n) if n and k == "actual" else math.nan
        rows[k] = {"trades": n, "win_rate": len(wins) / n if n else math.nan, "avg_win": wins.mean() if len(wins) else math.nan,
                   "avg_loss": losses.mean() if len(losses) else math.nan, "slippage_per_trade": slip, "assumed_slippage_per_trade": assumed,
                   "slippage_vs_assumed": slip / assumed if assumed and math.isfinite(assumed) and assumed > 0 else math.nan}
    tab = pd.DataFrame(rows).T
    a, rec = rows["actual"], rows["recommended"]
    for name, row in (("recommended", rec), ("actual", a)):
        n = int(row["trades"])
        if n < 20:
            findings.append(f"{name}: only {n} closed trades -- win rate is not yet measurable against the backtest (need ~20+; ~100 for +/-5%).")
            continue
        se = _wr_se(exp.win_rate, n)
        z = (row["win_rate"] - exp.win_rate) / se
        verdict = "DEGRADED" if z < -2 else ("better than expected" if z > 2 else "consistent with the backtest")
        findings.append(f"{name}: win rate {row['win_rate']:.1%} vs backtest {exp.win_rate:.1%} over {n} trades (z = {z:+.1f}): {verdict}.")
    if math.isfinite(a["slippage_vs_assumed"]):
        r = a["slippage_vs_assumed"]
        findings.append(f"slippage: ${a['slippage_per_trade']:.2f}/trade realized vs ${a['assumed_slippage_per_trade']:.2f} the backtest's fill model "
                        f"would charge on the same fills ({r:.1f}x)" + (" -- fills are WORSE than the backtest assumes; its returns are overstated by the gap."
                                                                        if r > 1.25 else " -- within the backtest's assumption." if r <= 1.0 else " -- slightly worse than assumed."))
    m = ts.metrics()
    gap_exec = m.loc["actual", "total_return"] - m.loc["recommended", "total_return"]
    gap_llm = m.loc["recommended", "total_return"] - m.loc["quant_only", "total_return"]
    findings.append(f"execution gap (actual - recommended): {gap_exec:+.2%} total return -- what you did vs what was said.")
    findings.append(f"analyst value (recommended - quant-only): {gap_llm:+.2%} total return -- "
                    + ("the LLM layer added return." if gap_llm > 0 else "the LLM layer did NOT add return over this history; weigh its cost."))
    return tab, findings


# --------------------------------------------------------------------------- attribution
def _agg(t: pd.DataFrame, by: str) -> pd.DataFrame:
    g = t.groupby(by, dropna=False)
    return pd.DataFrame({"trades": g.size(), "pnl": g["pnl"].sum(), "avg_pnl": g["pnl"].mean(),
                         "win_rate": g["pnl"].apply(lambda s: (s > 0).mean())}).sort_values("pnl", ascending=False)


def attribution(ts: TrackSet, track: str = "actual") -> dict[str, pd.DataFrame]:
    t = trades_frame(ts.trades[track])
    if t.empty:
        return {}
    t["regime"] = t["regime"].fillna("unknown").replace("", "unknown")
    return {k: _agg(t, k) for k in ("sleeve", "regime", "strategy", "symbol")}


def conviction_deciles(ts: TrackSet, track: str = "actual", min_trades: int = 30) -> tuple[pd.DataFrame, dict[str, Any]]:
    """P&L by conviction decile (manual trades have no conviction and are excluded) + a plain verdict."""
    from scipy.stats import spearmanr

    t = trades_frame(ts.trades[track])
    t = t[t["conviction"].notna() & np.isfinite(t["conviction"].astype(float))] if len(t) else t
    if len(t) < 2:
        return pd.DataFrame(), {"n": len(t), "verdict": "no trades with a conviction score yet", "predictive": None}
    t = t.copy()
    t["ror"] = t["pnl"] / t["risk"].where(t["risk"] > 0)
    k = min(10, len(t))
    t["decile"] = pd.qcut(t["conviction"].rank(method="first"), k, labels=[f"D{i + 1}" for i in range(k)])
    g = t.groupby("decile", observed=True)
    tab = pd.DataFrame({"trades": g.size(), "conviction_lo": g["conviction"].min(), "conviction_hi": g["conviction"].max(),
                        "pnl": g["pnl"].sum(), "avg_pnl": g["pnl"].mean(), "avg_return_on_risk": g["ror"].mean(),
                        "win_rate": g["pnl"].apply(lambda s: (s > 0).mean())})
    rho, p = spearmanr(t["conviction"], t["ror"].fillna(0.0))
    top, bot = tab.iloc[-1], tab.iloc[0]
    info: dict[str, Any] = {"n": len(t), "spearman_rho": float(rho), "p_value": float(p), "top_avg_ror": float(top["avg_return_on_risk"]),
                            "bottom_avg_ror": float(bot["avg_return_on_risk"])}
    if len(t) < min_trades:
        info.update(predictive=None, verdict=f"only {len(t)} trades with conviction: too few to judge (need {min_trades}+). rho {rho:+.2f}, p {p:.2f}.")
    elif bot["avg_return_on_risk"] > top["avg_return_on_risk"] and rho < 0:
        info.update(predictive=False, verdict=(f"CONVICTION IS BROKEN: the bottom decile ({bot['avg_return_on_risk']:+.2f} R) beats the top "
                                               f"({top['avg_return_on_risk']:+.2f} R); rank correlation {rho:+.2f} (p {p:.2f}). Fix the scoring before trusting sizing."))
    elif rho > 0 and p < 0.05:
        info.update(predictive=True, verdict=f"conviction IS predictive: rank correlation with return-on-risk {rho:+.2f} (p {p:.3f}); top decile {top['avg_return_on_risk']:+.2f} R vs bottom {bot['avg_return_on_risk']:+.2f} R.")
    else:
        info.update(predictive=False, verdict=(f"conviction is NOT demonstrably predictive: rank correlation {rho:+.2f} (p {p:.2f}); "
                                               f"top decile {top['avg_return_on_risk']:+.2f} R vs bottom {bot['avg_return_on_risk']:+.2f} R. "
                                               "Sizing by conviction is not justified by this data."))
    return tab, info


def performance_summary(performance: dict[str, Any], costs: CostModel) -> dict[str, Any]:
    """What ``main.py backtest`` writes to summary.json for later degradation reports."""
    keep = ("start", "end", "sessions", "total_return", "cagr", "sharpe", "max_drawdown", "trades", "win_rate", "avg_win", "avg_loss", "profit_factor")
    return {"performance": {k: (str(performance[k]) if k in ("start", "end") else performance[k]) for k in keep}, "costs": asdict(costs)}
