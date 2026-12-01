"""main.py risk-reset: refuses without the exact phrase, clears the persisted full stop with it."""

from datetime import date

import main
from adesk.config import load_config
from adesk.risk.breakers import RESET_PHRASE, CircuitBreakers
from adesk.risk.limits import RiskLimits
from adesk.state import StateStore


def _trip(tmp_settings, env):
    cfg = load_config(tmp_settings, env)
    st = StateStore(cfg.path("paths.state_snapshot"), cfg.path("paths.history_db"))
    cb = CircuitBreakers(RiskLimits(), st)
    cb.update(100_000, date(2026, 11, 2))
    cb.update(80_000, date(2026, 11, 9))
    return st


def test_reset_requires_phrase(tmp_settings, dummy_env_file, monkeypatch, capsys):
    st = _trip(tmp_settings, dummy_env_file)
    args = ["--settings", str(tmp_settings), "--env-file", str(dummy_env_file), "risk-reset", "--equity", "80000", "--who", "tester"]
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert main.main(args) == 1 and st.load().drawdown_halt_active
    monkeypatch.setattr("builtins.input", lambda _: RESET_PHRASE)
    assert main.main(args) == 0
    s = st.load()
    assert not s.drawdown_halt_active and s.equity_peak == 80_000 and s.breaker_events[-1]["by"] == "tester"
