"""The safety floor: hardcoded DTE floor, defined risk, per-leg liquidity, exit plans."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from adesk.structures import rules as R

ROOT = Path(__file__).resolve().parents[2]


def test_dte_floors_are_hardcoded_literals():
    assert R.OPEN_DTE_FLOOR == 14 and R.MANAGE_DTE_FLOOR == 14
    tree = ast.parse((ROOT / "adesk" / "structures" / "rules.py").read_text())
    assigns = {t.target.id: t.value for t in ast.walk(tree) if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name)}
    assert isinstance(assigns["OPEN_DTE_FLOOR"], ast.Constant) and assigns["OPEN_DTE_FLOOR"].value == 14


def test_no_config_key_or_code_path_can_change_the_floor():
    text = (ROOT / "settings.yaml").read_text().lower()
    assert "dte_floor" not in text and "open_dte" not in text
    for path in (ROOT / "adesk").rglob("*.py"):
        src = path.read_text()
        for node in ast.walk(ast.parse(src)):
            # nobody may rebind the constant (R.OPEN_DTE_FLOOR = x, setattr(rules, "OPEN_DTE_FLOOR", ...))
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    assert not (isinstance(t, ast.Attribute) and t.attr in ("OPEN_DTE_FLOOR", "MANAGE_DTE_FLOOR")), path
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "setattr":
                assert not any(isinstance(a, ast.Constant) and a.value in ("OPEN_DTE_FLOOR", "MANAGE_DTE_FLOOR") for a in node.args), path
        if path.name != "rules.py":
            assert "OPEN_DTE_FLOOR =" not in src and "OPEN_DTE_FLOOR:" not in src, path


def test_check_dte_floor():
    assert R.check_dte_floor([35, 35]) == []
    v = R.check_dte_floor([35, 13])
    assert v and v[0].code == R.R_DTE_FLOOR and "13" in v[0].message
    assert R.check_dte_floor([14]) == []


def test_leg_liquidity_codes():
    rules = R.LegRules(10, 500, 100)
    good = {"right": "put", "strike": 100, "expiration": "x", "bid": 1.0, "ask": 1.05, "mid": 1.025, "open_interest": 900}
    assert R.check_leg_liquidity([good], rules) == []
    codes = lambda **kw: [v.code for v in R.check_leg_liquidity([{**good, **kw}], rules)]
    assert codes(bid=0.5, ask=1.5, mid=1.0) == [R.R_LEG_SPREAD]
    assert codes(open_interest=10) == [R.R_LEG_OI]
    assert codes(open_interest=float("nan"), volume=5) == [R.R_LEG_OI]
    assert codes(open_interest=float("nan"), volume=500) == []
    assert codes(bid=0.0) == [R.R_LEG_UNPRICED]


def test_earnings_rule():
    assert R.check_earnings("avoid", 10, 35, True)[0][0].code == R.R_EARNINGS
    assert R.check_earnings("after", 10, 35, True) == ([], ["spans_earnings_by_design"])
    assert R.check_earnings("avoid", 60, 35, True) == ([], [])
    assert R.check_earnings("avoid", None, 35, True) == ([], ["earnings_date_unknown"])
    assert R.check_earnings("avoid", 10, 35, False) == ([], [])          # ETFs have no earnings


def test_exit_plans():
    c = R.credit_exit_plan(credit=1.20, width=5.0, profit_pct=50, stop_multiple=2.0, time_exit_dte=21)
    assert c.profit_target_value == pytest.approx(0.60) and c.stop_value == pytest.approx(3.60) and c.time_exit_dte == 21
    assert R.credit_exit_plan(2.0, 5.0, 50, 2.0, 21).stop_value == 5.0                # capped at width
    assert R.credit_exit_plan(1.0, 5.0, 50, 2.0, 7).time_exit_dte == 14              # never below the manage floor
    d = R.debit_exit_plan(debit=2.0, max_profit=8.0, profit_pct=50, stop_pct=50, time_exit_dte=21)
    assert d.profit_target_value == pytest.approx(6.0) and d.stop_value == pytest.approx(1.0) and d.time_exit_leg == "all"
    dg = R.debit_exit_plan(2.0, 3.0, 50, 50, 30, short_leg_governs=True, short_time_exit=21)
    assert dg.time_exit_dte == 21 and dg.time_exit_leg == "short"
