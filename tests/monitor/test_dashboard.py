"""Phase 1 / CHECK 1: the read-only data layer and every dashboard page, against a full session."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from adesk.monitor.data import DashboardData
from adesk.monitor.store import MonitorStore
from adesk.risk.limits import RiskLimits
from monitor_session import NOW
from track_fakes import FakeBroker

PAGES = ["overview", "recommendations", "positions", "risk", "regime", "performance", "audit"]


@pytest.fixture(scope="module")
def data(session):
    b = FakeBroker()
    return DashboardData(session.config, client=b.client, account_id="SIM1234567", now=lambda: NOW)


@pytest.fixture(scope="module")
def app_env(session):
    env = {"ADESK_SETTINGS": str(session.root / "settings.yaml"), "ADESK_ENV_FILE": str(session.root / ".env"), "ADESK_DASHBOARD_NOW": NOW.isoformat(),
           "ADESK_DASHBOARD_CLIENT_FACTORY": "track_fakes:demo_client"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    yield env
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(app_env, page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "adesk" / "monitor" / "app.py"), default_timeout=120)
    at.query_params["page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value.endswith(page.capitalize())
    assert any("cycle" in c.value for c in at.caption)                # the health bar rendered (all-ok line)


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(Path(__file__).resolve().parents[2] / "adesk" / "monitor" / "app.py"), default_timeout=120)


def test_password_gate_hides_every_page_until_signed_in(app_env, monkeypatch):
    monkeypatch.setenv("ADESK_DASHBOARD_PASSWORD", "correct horse battery")
    at = _app()
    at.query_params["page"] = "positions"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "adesk — sign in"
    assert not at.sidebar.radio                                        # no page content leaked
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.title[0].value == "adesk — sign in" and at.error
    at.text_input[0].input("correct horse battery")
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value.endswith("Positions")


def test_overview_has_live_greeks_and_three_curves(data):
    c = data.curves()
    assert set(c.columns) == {"actual", "recommended", "quant_only"} and len(c) > 100
    g = data.net_greeks(data.reviews(live=True))
    assert g["positions_without_greeks"] == 0                          # every structure's IV solved from live quotes
    assert math.isfinite(g["delta"]) and g["theta"] != 0 and g["vega"] != 0
    reg = data.regime_summary()
    assert reg["label"] and abs(sum(reg["probabilities"].values()) - 1) < 1e-6 and reg["transmat"].shape == (5, 5)


def test_positions_show_legs_and_dte(data):
    rv = data.reviews(live=True)
    opts = [r for r in rv if r.kind == "option"]
    assert len(opts) == 5
    for r in opts:
        assert r.dte is not None and r.plan.get("legs")
        assert all("dte" in l and l["dte"] >= r.dte for l in r.plan["legs"])
    ic = next(r for r in opts if r.structure == "iron_condor")
    assert len(ic.plan["legs"]) == 4 and ic.plan["target"] < ic.plan["stop"]
    spy = next(r for r in opts if r.symbol == "SPY")
    assert spy.recommendation_id == "REC-EXACT"                        # matched recommendation shown


def test_risk_utilization_matches_hand_computation(data, session):
    rep = data.risk_report()
    L, eq = RiskLimits(), rep["account_equity"]
    approved = rep["approved"]
    # premium at risk = sum of approved OPTION risk dollars; limit = equity x premium_at_risk_pct
    par = rep["utilization"]["premium_at_risk"]
    assert par["limit"] == pytest.approx(eq * L.premium_at_risk_pct / 100, abs=0.01)
    assert par["used"] == pytest.approx(sum(a["risk_dollars"] for a in approved if a["kind"] == "option"), abs=0.01)
    assert par["pct"] == pytest.approx(round(100 * par["used"] / par["limit"], 2))
    # daily recommendations = approved count vs the hard daily cap
    dr = rep["utilization"]["daily_recs"]
    assert dr["used"] == len(approved) and dr["limit"] == L.max_recommendations_per_day


def test_rejection_log_and_audit_have_reasons(data):
    rl = data.rejection_log()
    assert len(rl) and rl["reason"].notna().all() and {"analyst", "diversification"} <= set(rl["stage"])


def test_data_layer_is_read_only(session):
    m = MonitorStore(session.config.path("paths.monitor_db"), read_only=True)
    with pytest.raises(PermissionError):
        m.heartbeat("intraday")
    import duckdb

    con = duckdb.connect(str(session.config.path("paths.track_db")), read_only=True)
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM fills")
    con.close()
