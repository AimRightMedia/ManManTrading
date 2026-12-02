"""Synthetic multi-sector market + real recommendation objects for slate tests."""

from __future__ import annotations

import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd

from adesk.data import calendar as mcal
from adesk.signals.equity import EquityRecommendation
from adesk.structures import rules as R
from adesk.structures.engine import OptionRecommendation

AS_OF = date(2026, 11, 30)
SECTOR_OF = {**{f"TEC{i}": "technology" for i in range(8)}, **{f"FIN{i}": "financials" for i in range(3)},
             **{f"NRG{i}": "energy" for i in range(3)}, **{f"HLT{i}": "health_care" for i in range(3)},
             "TWIN_A": "consumer_staples", "TWIN_B": "consumer_staples", "SPY": "etf", "QQQ": "etf", "IWM": "etf"}


def make_bars(seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = mcal.trading_days(date(2025, 6, 2), AS_OF)
    idx = pd.DatetimeIndex([mcal.session_close(d) for d in days])
    n = len(days)
    mkt = rng.normal(0.0004, 0.009, n)
    factors = {s: rng.normal(0, 0.012, n) for s in sorted(set(SECTOR_OF.values()))}   # sorted: set order varies with PYTHONHASHSEED
    twin = rng.normal(0, 0.012, n)
    out = {}
    for sym, sec in SECTOR_OF.items():
        if sym == "SPY":
            r = mkt
        elif sym in ("QQQ", "IWM"):
            r = mkt * 1.1 + 0.6 * factors["technology"] * (sym == "QQQ") + rng.normal(0, 0.003, n)
        elif sym.startswith("TWIN"):
            r = 0.8 * mkt + twin + rng.normal(0, 0.002, n)         # two near-identical names
        else:
            load = 0.9 if sec == "technology" else 0.7
            r = mkt + load * factors[sec] + rng.normal(0, 0.006, n)
        c = 100 * np.exp(np.cumsum(r))
        out[sym] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    return out


def eq_rec(sym: str, conviction: float, rr: float = 2.5, entry: float = 100.0, risk: float = 4.0, direction: str = "long", strategy: str = "trend") -> EquityRecommendation:
    stop = entry - risk if direction == "long" else entry + risk
    target = entry + rr * risk if direction == "long" else entry - rr * risk
    return EquityRecommendation(
        recommendation_id=f"eq-{sym}-{uuid.uuid4().hex[:6]}", symbol=sym, as_of=AS_OF, direction=direction, conviction=conviction,
        conviction_blended=conviction, entry_type="limit", entry=entry, entry_valid_until=AS_OF + timedelta(days=3), stop=stop, target=target,
        target_method="r_multiple", reward_to_risk=rr, risk_per_share=risk, atr=risk / 1.75, stop_distance_pct=risk / entry * 100, stop_distance_atr=1.75,
        horizon="swing", horizon_days=(5, 30), strategy=strategy, primary_strategy=strategy, regime="bull", regime_probs={"bull": 1.0},
        regime_contributions={"bull": conviction}, days_to_earnings=None, flags=(), management={"breakeven_after_r": 1.0}, entry_reason="test", diagnostics={})


def opt_rec(sym: str, structure: str, sleeve: str, conviction: float, max_profit: float, max_loss: float, pop: float,
            strikes: tuple[float, ...], delta: float, spot: float = 100.0) -> OptionRecommendation:
    exp = AS_OF + timedelta(days=35 if sleeve == "income" else 63)
    credit = structure in ("put_credit_spread", "call_credit_spread", "iron_condor")
    legs = [{"right": "put" if "put" in structure or structure == "iron_condor" and i < 2 else "call", "strike": k, "expiration": exp.isoformat(),
             "quantity": (-1 if i % 2 == 0 else 1) if credit else (1 if i == 0 else -1), "mid": 1.0, "delta": 0.2, "dte": (exp - AS_OF).days, "tradeable": True}
            for i, k in enumerate(strikes)]
    econ = {"net_premium": -max_profit if credit else max_loss, "kind": "credit" if credit else "debit", "net_credit": max_profit if credit else 0.0,
            "net_debit": 0.0 if credit else max_loss, "max_profit": max_profit, "max_loss": max_loss, "breakevens": [strikes[0]], "reward_to_risk": max_profit / max_loss,
            "prob_profit": pop, "sigma_used": 0.2, "defined_risk": True, "net_greeks": {"delta": delta, "gamma": 0.0, "theta": 1.0, "vega": -1.0, "rho": 0.0}}
    plan = R.credit_exit_plan(max_profit / 100, 5.0, 50, 2.0, 21) if credit else R.debit_exit_plan(max_loss / 100, max_profit / 100, 50, 50, 21)
    return OptionRecommendation(
        recommendation_id=f"op-{sym}-{structure}-{uuid.uuid4().hex[:6]}", underlying=sym, as_of=AS_OF, structure=structure, sleeve=sleeve, legs=legs,
        economics=econ, net_greeks=econ["net_greeks"], prob_profit=pop, conviction=conviction, size_multiplier=conviction,
        credit_to_width=(max_profit / 100 / 5.0) if credit else None, exit_plan=plan, iv_rank=45.0, regime="bull", regime_probs={"bull": 1.0},
        flags=(), substitutions=(), diagnostics={"spot": spot})


def mixed_set() -> tuple[list[EquityRecommendation], list[OptionRecommendation]]:
    eq_syms = ["TEC0", "TEC1", "FIN0", "FIN1", "NRG0", "NRG1", "HLT0", "HLT1", "TWIN_A", "QQQ"]
    eqs = [eq_rec(s, conviction=round(0.35 + 0.06 * i, 2), rr=2.0 + 0.3 * (i % 4), risk=3.0 + (i % 3)) for i, s in enumerate(eq_syms)]
    opts = []
    for i, s in enumerate(["SPY", "IWM", "TEC2", "FIN2", "NRG2", "HLT2", "TEC3", "TWIN_B", "TEC4", "SPY"]):
        if i % 2 == 0:
            opts.append(opt_rec(s, "iron_condor" if i % 4 == 0 else "put_credit_spread", "income", round(0.4 + 0.05 * i, 2), 150.0 + 5 * i, 350.0 - 5 * i,
                                0.65 + 0.01 * i, (90.0 + i, 95.0 + i, 105.0 + i, 110.0 + i) if i % 4 == 0 else (95.0 + i, 90.0 + i), 2.0 if i % 4 else -0.5))
        else:
            opts.append(opt_rec(s, "call_debit_spread", "asymmetric", round(0.45 + 0.04 * i, 2), 700.0 + 20 * i, 300.0, 0.28 + 0.005 * i,
                                (100.0 + i, 110.0 + i), 25.0))
    return eqs, opts


def decisions_for(eqs, opts):
    """Analyst decisions: everything kept, one equity vetoed, one option downgraded."""
    from adesk.analyst.contract import Decision

    d = {}
    for r in eqs + opts:
        q = float(min(r.conviction, 1.0))
        d[r.recommendation_id] = Decision(r.recommendation_id, getattr(r, "symbol", None) or r.underlying, "kept", True, q, q, 1.0, False, None,
                                          f"Thesis for {r.recommendation_id}. Constructive.", ("market risk",), {})
    veto = eqs[-1]
    d[veto.recommendation_id] = Decision(veto.recommendation_id, veto.symbol, "vetoed", False, veto.conviction, 0.0, 0.0, True, "binary event", "t", (), {})
    down = opts[3]
    d[down.recommendation_id] = Decision(down.recommendation_id, down.underlying, "downgraded", True, down.conviction, down.conviction * 0.5, 0.5, False, None, "t", ("x",), {})
    return d


def open_positions(bars):
    """One open SPY iron condor and one open FIN1 long, for management actions."""
    from adesk.signals.levels import OpenPosition
    from adesk.structures.engine import OpenStructure, OptionsConfig, OptionsEngine
    from options_sim import Q, R as RATE, enriched

    chain = enriched()
    rec = OptionsEngine(OptionsConfig(r=RATE, dividend_yields={"SPY": Q})).propose_structure("SPY", None, chain, "range", {"range": 1.0}, iv_rank=45)[0]
    struct = OpenStructure.from_recommendation(rec)
    b = bars["FIN1"]
    entry = float(b["close"].iloc[-30])
    eqpos = OpenPosition("FIN1", "long", entry, entry * 0.96, entry * 0.96, entry * 1.2, b.index[-30].date(), "open-eq-1")
    return [struct, eqpos], chain
