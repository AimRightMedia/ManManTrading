"""Options engine: point-in-time selection (future bars cannot change a proposal) and per-sleeve exit-rule scoping."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from adesk.structures.engine import OptionsConfig, OptionsEngine
from options_sim import AS_OF, Q, R as RATE, enriched


def P(**k):
    return k


def _bars(garbage: bool) -> pd.DataFrame:
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF) + pd.Timedelta(days=30), periods=320, tz="America/New_York")
    c = 600 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, len(idx))))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    fut = df.index.date > AS_OF
    if garbage:
        df.loc[fut, ["open", "high", "low", "close"]] *= 7.0
    else:
        df = df[~fut]
    return df


def _sig(recs):
    return [(r.structure, r.sleeve, tuple((l["right"], l["strike"], str(l["expiration"]), l["quantity"]) for l in r.legs), round(r.conviction, 12),
             round(r.economics["max_loss"], 9)) for r in recs]


def test_selection_ignores_future_bars():
    eng = OptionsEngine(OptionsConfig(r=RATE, dividend_yields={"SPY": Q}))
    chain = enriched()
    for regime in ("range", "bull", "bear"):
        a = eng.propose_structure("SPY", _bars(False), chain, regime, P(**{regime: 1.0}), iv_rank=45, as_of=AS_OF)
        b = eng.propose_structure("SPY", _bars(True), chain, regime, P(**{regime: 1.0}), iv_rank=45, as_of=AS_OF)
        assert _sig(a) == _sig(b), regime


def test_exit_rules_are_scoped_to_their_sleeve():
    base = OptionsConfig(r=RATE, dividend_yields={"SPY": Q})
    chain = enriched()
    inc2 = dataclasses.replace(base, income=dataclasses.replace(base.income, profit_target_pct=65.0))
    asy2 = dataclasses.replace(base, asymmetric=dataclasses.replace(base.asymmetric, profit_target_pct=80.0))

    def plans(cfg, regime):
        return {r.sleeve: r.exit_plan for r in OptionsEngine(cfg).propose_structure("SPY", None, chain, regime, P(**{regime: 1.0}), iv_rank=45)}

    inc_base, inc_mod, inc_other = plans(base, "range"), plans(inc2, "range"), plans(asy2, "range")
    assert inc_base["income"] != inc_mod["income"] and "65%" in inc_mod["income"].description       # income setting changes income...
    assert inc_other["income"] == inc_base["income"]                                                 # ...an asymmetric setting does not
    bull_base, bull_inc, bull_asy = plans(base, "bull"), plans(inc2, "bull"), plans(asy2, "bull")
    assert "asymmetric" in bull_base, "bull regime should propose a Sleeve 2 debit structure"
    if True:
        assert bull_inc["asymmetric"] == bull_base["asymmetric"] and bull_asy["asymmetric"] != bull_base["asymmetric"]
