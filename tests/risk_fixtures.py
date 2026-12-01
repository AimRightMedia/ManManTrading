"""Slate-entry factories and an isolated state store for risk tests."""

from __future__ import annotations

import itertools
from datetime import date, timedelta

from adesk.risk.engine import RiskEngine
from adesk.risk.limits import RiskLimits
from adesk.state import StateStore

AS_OF = date(2026, 11, 30)
_ids = itertools.count()


def equity_entry(sym="AAA", entry=100.0, stop=96.0, conviction=1.0, sector="technology", beta=1.0, direction=1, sleeve="equity"):
    return {"recommendation_id": f"eq-{sym}-{next(_ids)}", "symbol": sym, "kind": "equity", "sleeve": sleeve, "conviction": conviction,
            "sector": sector, "beta": beta, "direction": direction,
            "trade": {"direction": "long" if direction == 1 else "short", "entry": entry, "stop": stop, "atr": abs(entry - stop) / 2}}


def option_entry(sym="BBB", max_loss=350.0, conviction=1.0, sector="financials", beta=1.0, delta=-20.0, vega=-8.0, gamma=-1.5,
                 sleeve="income", spot=100.0, dte=35, size_multiplier=1.0, structure="put_credit_spread"):
    exp = (AS_OF + timedelta(days=dte)).isoformat()
    legs = [{"right": "put", "strike": spot - 5, "quantity": -1, "expiration": exp, "dte": dte},
            {"right": "put", "strike": spot - 10, "quantity": 1, "expiration": exp, "dte": dte}]
    g = {"delta": delta, "gamma": gamma, "theta": 2.0, "vega": vega}
    return {"recommendation_id": f"op-{sym}-{next(_ids)}", "symbol": sym, "kind": "option", "sleeve": sleeve, "conviction": conviction,
            "sector": sector, "beta": beta, "direction": 1,
            "trade": {"structure": structure, "legs": legs, "economics": {"max_loss": max_loss, "max_profit": 150.0, "defined_risk": True, "net_greeks": g},
                      "net_greeks": g, "size_multiplier": size_multiplier, "spot": spot}}


def store(tmp_path, name="state"):
    return StateStore(tmp_path / f"{name}.json", tmp_path / f"{name}.duckdb")


def engine(tmp_path, limits=None, **kw):
    return RiskEngine(limits or RiskLimits(), store(tmp_path), **kw)
