"""CHECK 3: tiered circuit breakers, persistence across restarts, config cannot loosen them, management still flows."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from adesk.config import ConfigError, load_config
from adesk.risk import limits as C
from adesk.risk.breakers import RESET_PHRASE, CircuitBreakers
from adesk.risk.engine import RiskEngine, filter_management
from adesk.risk.limits import RiskConfigError, RiskLimits
from adesk.risk.portfolio import PortfolioState
from risk_fixtures import AS_OF, equity_entry, store

L = replace(RiskLimits(), max_recommendations_per_day=20)
D0 = date(2026, 11, 2)


def test_constants_are_the_spec():
    assert (C.DAILY_HALVE_DRAWDOWN_PCT, C.DAILY_HALT_DRAWDOWN_PCT, C.PEAK_FULL_STOP_DRAWDOWN_PCT, C.HALVE_SIZE_FACTOR) == (3.0, 5.0, 18.0, 0.5)


def test_tiers_on_a_simulated_day(tmp_path):
    cb = CircuitBreakers(L, store(tmp_path))
    assert cb.update(100_000, D0).level == "normal"
    assert cb.update(97_500, D0).level == "normal"              # -2.5%
    s = cb.update(97_000, D0)                                   # -3.0%
    assert s.level == "halve" and s.size_factor == 0.5 and s.allow_new_entries
    s = cb.update(95_000, D0)                                   # -5.0%
    assert s.level == "halt" and not s.allow_new_entries
    s = cb.update(100_500, D0 + timedelta(days=1))               # next day: start = last equity of prior day
    assert s.level == "normal" and s.day_start_equity == 95_000


def test_halve_halves_sizes_and_halt_rejects(tmp_path):
    eng = RiskEngine(L, store(tmp_path))
    eng.breakers.update(100_000, D0)
    full = eng.approve(equity_entry("A1", 100, 96, sector="a"), PortfolioState(), 100_000, D0)
    half = eng.approve(equity_entry("A2", 100, 96, sector="b"), PortfolioState(), 96_900, D0)
    assert full.units == 150                                       # per-name 15% binds first at 2% / 4%
    assert half.verdict == "modified" and "breaker halve" in half.reason
    assert next(c for c in half.checks if c["check"] == "sizing")["units"] == 242   # floor(96,900 x 2% x 0.5 / 4)
    halted = eng.approve(equity_entry("A3", 100, 96, sector="c"), PortfolioState(), 94_900, D0)
    assert halted.verdict == "rejected" and halted.reason.startswith("breakers") and "no new entries" in halted.reason


def test_full_stop_at_18pct_from_peak_over_several_days(tmp_path):
    cb = CircuitBreakers(L, store(tmp_path))
    eq = 100_000.0
    for i in range(15):                                         # -1.7%/day: never trips the daily tiers
        s = cb.update(eq, D0 + timedelta(days=i))
        assert s.level in ("normal", "full_stop")
        if s.level == "full_stop":
            break
        eq *= 0.983
    assert s.level == "full_stop" and s.peak_drawdown_pct >= 18.0 and not s.allow_new_entries
    # recovery does NOT clear it
    assert cb.update(99_000, D0 + timedelta(days=20)).level == "full_stop"


def test_full_stop_persists_across_restart_and_needs_manual_reset(tmp_path):
    st = store(tmp_path)
    CircuitBreakers(L, st).update(100_000, D0)
    CircuitBreakers(L, st).update(81_900, D0 + timedelta(days=5))            # -18.1%
    # "restart": brand-new store object + engine reading the same files
    st2 = store(tmp_path)
    assert st2.load().drawdown_halt_active is True and st2.load().equity_peak == 100_000
    eng = RiskEngine(L, st2)
    d = eng.approve(equity_entry(), PortfolioState(), 82_000, D0 + timedelta(days=6))
    assert d.verdict == "rejected" and "FULL STOP" in d.reason
    with pytest.raises(PermissionError):
        eng.breakers.manual_reset("yes", 82_000)
    assert store(tmp_path).load().drawdown_halt_active is True
    eng.breakers.manual_reset(RESET_PHRASE, 82_000, who="test")
    after = store(tmp_path).load()
    assert not after.drawdown_halt_active and after.equity_peak == 82_000
    assert [e["event"] for e in after.breaker_events] == ["full_stop", "manual_reset"]
    assert RiskEngine(L, store(tmp_path)).approve(equity_entry(), PortfolioState(), 82_000, D0 + timedelta(days=7)).units > 0


def test_daily_state_persists_across_restart(tmp_path):
    CircuitBreakers(L, store(tmp_path)).update(100_000, D0)
    s = CircuitBreakers(L, store(tmp_path)).update(96_500, D0)      # new process, same day
    assert s.level == "halve" and s.day_start_equity == 100_000


@pytest.mark.parametrize("kw", [{"daily_halve_pct": 3.5}, {"daily_halt_pct": 6.0}, {"peak_full_stop_pct": 20.0},
                                {"daily_halve_pct": 5.0, "daily_halt_pct": 5.0}])
def test_config_cannot_loosen_breakers(kw):
    with pytest.raises(RiskConfigError):
        RiskLimits(**kw)
    RiskLimits(daily_halve_pct=2.0, daily_halt_pct=4.0, peak_full_stop_pct=12.0)          # stricter is fine


def test_settings_file_loosening_is_rejected(tmp_path):
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    s = yaml.safe_load((root / "settings.yaml").read_text())
    s["risk"]["circuit_breakers"]["peak_full_stop_drawdown_pct"] = 25.0
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.safe_dump(s))
    env = {"TS_CLIENT_ID": "x", "TS_CLIENT_SECRET": "x", "TS_REFRESH_TOKEN": "x", "TS_ACCOUNT_ID": "x", "POLYGON_API_KEY": "x", "ANTHROPIC_API_KEY": "x"}
    with pytest.raises(ConfigError, match="peak_full_stop"):
        load_config(p, tmp_path / "none.env", environ=env)


def test_management_flows_while_halted(tmp_path):
    cb = CircuitBreakers(L, store(tmp_path))
    cb.update(100_000, D0)
    halted = cb.update(94_000, D0)
    acts = [{"symbol": "SPY", "action": "close_stop"}, {"symbol": "IWM", "action": "roll"}, {"symbol": "FIN1", "action": "hold"}]
    out = filter_management(acts, halted)
    assert len(out) == 3                                         # nothing dropped
    assert [a["action"] for a in out] == ["close_stop", "close", "hold"]
    assert filter_management(acts, cb.update(100_000, D0 + timedelta(days=1)))[1]["action"] == "roll"
