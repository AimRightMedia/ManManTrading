"""The honest report: out-of-sample only, underperformers named, overfit measured, leaks suspected."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.backtest.strategy import StrategyParams

DESIGN_CAGR_RANGE = (0.35, 0.60)


@dataclass
class Report:
    performance: dict[str, Any]
    benchmark: dict[str, Any]
    regimes: pd.DataFrame
    sleeves: pd.DataFrame
    sleeve_corr: pd.DataFrame
    months: pd.DataFrame
    options: dict[str, Any]
    worst: pd.DataFrame
    overfit: dict[str, Any]
    risk: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    underperformers: list[str] = field(default_factory=list)

    def text(self) -> str:
        p, b = self.performance, self.benchmark
        pct = lambda x: "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.2%}"
        num = lambda x: "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.2f}"
        L = [f"OUT-OF-SAMPLE RESULTS ONLY  {p['start']} .. {p['end']}  ({p['sessions']} sessions; costs inside the curve; rf = 0)", ""]
        L.append(f"{'metric':<26}{'system':>14}{'SPY buy&hold':>16}")
        for k, f in (("total_return", pct), ("cagr", pct), ("ann_vol", pct), ("sharpe", num), ("sortino", num), ("max_drawdown", pct)):
            L.append(f"{k:<26}{f(p[k]):>14}{f(b[k]):>16}")
        L.append(f"{'max_dd_duration (sess)':<26}{p['max_dd_duration_sessions']:>14}{b['max_dd_duration_sessions']:>16}")
        L += [f"{'trades':<26}{p['trades']:>14}", f"{'win_rate':<26}{pct(p['win_rate']).lstrip('+'):>14}",
              f"{'avg_win $':<26}{num(p['avg_win']):>14}", f"{'avg_loss $':<26}{num(p['avg_loss']):>14}",
              f"{'profit_factor':<26}{num(p['profit_factor']):>14}", f"{'exposure (days invested)':<26}{pct(p['exposure']).lstrip('+'):>14}",
              f"{'costs paid $':<26}{num(p['costs']):>14}"]
        L += ["", "WORST 5 TRADES", self.worst.to_string(index=False) if len(self.worst) else "(none)"]
        L += ["", "BY REGIME (regime the system acted on at the prior close)", self.regimes.to_string(float_format=lambda x: f"{x:.3f}")]
        L += ["", "BY SLEEVE", self.sleeves.to_string(float_format=lambda x: f"{x:.3f}"), "", "sleeve daily P&L correlation",
              self.sleeve_corr.to_string(float_format=lambda x: f"{x:.2f}") if len(self.sleeve_corr) else "(n/a)"]
        L += ["", "BY MONTH (compounded)", self.months.to_string(float_format=lambda x: f"{x:+.1%}" if math.isfinite(x) else "")]
        L += ["", "OPTIONS"] + [f"  {k:<26}{v}" for k, v in self.options.items()]
        L += ["", "RISK LAYER (portfolio-level, all sleeves together)"] + [f"  {k:<26}{v}" for k, v in self.risk.items()]
        L += ["", "OVERFIT DIAGNOSTIC"] + [f"  {k:<26}{v}" for k, v in self.overfit.items()]
        L += ["", "WHERE IT UNDERPERFORMS"] + [f"  - {u}" for u in self.underperformers or ["(nothing flagged)"]]
        if self.warnings:
            L += ["", "WARNINGS"] + [f"  !! {w}" for w in self.warnings]
        return "\n".join(L)


def build_report(wf: Any, spy_close: pd.Series, risk_limits: Any | None = None) -> Report:
    curve, trades, eq0 = wf.curve, wf.trades, wf.start_equity
    perf = M.performance(curve, trades, eq0)
    bench = M.benchmark(spy_close, list(curve.index), eq0)
    regimes = M.by_regime(curve, trades, eq0)
    sleeves, corr = M.by_sleeve(curve, trades, eq0)
    months = M.by_month(curve, eq0)
    opts = M.option_stats(trades)
    worst = M.worst_trades(trades)

    is_s, oos_s = M.sharpe(wf.is_returns), M.sharpe(wf.oos_returns)
    all_is = [s for f in wf.folds for s in f.is_sharpes.values()]
    dsr = M.deflated_sharpe(wf.oos_returns, all_is, max(wf.n_trials, 1))
    fold_gap = [f.is_sharpe_chosen - f.oos_sharpe for f in wf.folds if math.isfinite(f.oos_sharpe) and math.isfinite(f.is_sharpe_chosen)]
    overfit = {
        "tunable_parameters": f"{wf.n_tunable} ({', '.join(StrategyParams.__dataclass_fields__)}) + HMM refit per fold by max likelihood (not selected on returns)",
        "configurations_tried": f"{wf.n_trials} per fold x {len(wf.folds)} folds = {wf.n_trials * len(wf.folds)} in-sample backtests",
        "in_sample_sharpe": f"{is_s:.2f}",
        "out_of_sample_sharpe": f"{oos_s:.2f}",
        "is_to_oos_degradation": f"{is_s - oos_s:+.2f} Sharpe ({(1 - oos_s / is_s):.0%} of IS)" if is_s and math.isfinite(is_s) and is_s > 0 else f"{is_s - oos_s:+.2f} Sharpe",
        "mean_fold_gap": f"{np.mean(fold_gap):+.2f} Sharpe across {len(fold_gap)} folds" if fold_gap else "n/a",
        "deflated_sharpe": f"DSR {dsr['dsr']:.2f} (P[true SR > {dsr['sr0_annual']:.2f} = expected best of {dsr['n_trials']} null trials]); PSR vs 0: {dsr['psr']:.2f}",
        "verdict": _verdict(is_s, oos_s, dsr["dsr"]),
    }
    rl = wf.risk_log
    risk = {}
    if len(rl):
        lim = rl["reason"].str.extract(r"^(?:[a-z_]+: )?([a-z_]+) limit")[0].dropna()
        risk["verdicts"] = rl["verdict"].value_counts().to_dict()
        risk["limits_that_bound"] = lim.value_counts().to_dict()
        risk["rejected_by"] = rl.loc[rl.verdict == "rejected", "reason"].str.split(":").str[0].value_counts().to_dict()
    eqv = curve["equity"]
    if risk_limits is not None:
        risk["max_net_delta_pct_equity"] = f"{(curve['net_delta'].abs() / eqv).max():.1%} (limit {risk_limits.delta_pct:g}%)"
        risk["max_vega_pct_equity"] = f"{(curve['vega'].abs() / eqv).max():.3%} (limit {risk_limits.vega_pct:g}%)"
        risk["max_gross_exposure"] = f"{(curve['gross_exposure'] / eqv).max():.2f}x (limit {risk_limits.gross_leverage:g}x)"
    risk["engine_flags"] = wf.flags

    warnings, under = [], []
    if math.isfinite(perf["cagr"]) and perf["cagr"] > DESIGN_CAGR_RANGE[1]:
        warnings.append(f"OOS CAGR {perf['cagr']:.1%} exceeds the {DESIGN_CAGR_RANGE[1]:.0%} top of the design range: SUSPECTED LEAK -- investigate before believing it")
    if perf["trades"] < 30:
        warnings.append(f"only {perf['trades']} out-of-sample trades: every statistic here is noise-dominated")
    if math.isfinite(is_s) and math.isfinite(oos_s) and is_s - oos_s > 1.0:
        warnings.append(f"large in-sample/out-of-sample gap ({is_s:.2f} -> {oos_s:.2f}): the tuning is fitting noise")
    if bench["sharpe"] > perf["sharpe"]:
        under.append(f"risk-adjusted: system Sharpe {perf['sharpe']:.2f} < SPY buy-and-hold {bench['sharpe']:.2f} over the same sessions")
    if bench["total_return"] > perf["total_return"]:
        under.append(f"return: system {perf['total_return']:+.1%} < SPY {bench['total_return']:+.1%}")
    reg = regimes[regimes["days"] >= 10]
    for g, r in reg.sort_values("ann_return").iterrows():
        if r["compounded_return"] < 0:
            under.append(f"regime '{g}': {r['compounded_return']:+.2%} over {int(r['days'])} days (Sharpe {r['sharpe']:.2f}; {int(r['trades_entered'])} trades entered, P&L ${r['trade_pnl']:,.0f})")
    for s, r in sleeves.sort_values("pnl").iterrows():
        if r["pnl"] < 0:
            under.append(f"sleeve '{s}': P&L ${r['pnl']:,.0f} ({int(r['trades'])} trades, win rate {r['win_rate']:.0%})")
    if len(sleeves) and sleeves["pnl"].abs().sum() > 0:
        top = sleeves["pnl"].abs().idxmax()
        share = abs(sleeves.loc[top, "pnl"]) / sleeves["pnl"].abs().sum()
        if share > 0.7:
            under.append(f"diversification: sleeve '{top}' accounts for {share:.0%} of gross sleeve P&L -- the barbell is not diversifying")
    if opts.get("credit_trades", 0) == 0:
        under.append("income sleeve: no credit structures traded -- the 25% credit/width minimum rejects nearly every vertical at the configured 0.15-0.20 short delta")
    return Report(perf, bench, regimes, sleeves, corr, months, opts, worst, overfit, risk, warnings, under)


def _verdict(is_s: float, oos_s: float, dsr: float) -> str:
    if not math.isfinite(oos_s):
        return "no out-of-sample result"
    if oos_s <= 0:
        return "no demonstrated edge out of sample"
    if dsr < 0.95:
        return f"OOS Sharpe {oos_s:.2f} is not significant after the multiple-testing deflation (DSR {dsr:.2f} < 0.95)"
    return f"OOS Sharpe {oos_s:.2f} survives the deflation (DSR {dsr:.2f})"
