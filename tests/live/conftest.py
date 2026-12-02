"""Live connectivity tests: READ-ONLY calls against the real APIs, skipped cleanly when credentials are absent.

Credentials come from the environment or the project's .env (the same place the system reads them).
Run them with:  python -m pytest -m live -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DUMMY = ("dummy", "your-", "changeme", "xxx", "<")


def _env() -> dict[str, str]:
    vals = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        from dotenv import dotenv_values

        vals.update({k: v for k, v in dotenv_values(env_file).items() if v})
    vals.update({k: v for k, v in os.environ.items() if k.startswith(("TS_", "POLYGON_"))})
    return vals


def _real(v: str | None) -> bool:
    return bool(v) and not any(v.lower().startswith(d) for d in DUMMY)


@pytest.fixture(scope="session")
def live_env() -> dict[str, str]:
    return _env()


@pytest.fixture(scope="session")
def ts_client(live_env):
    need = ("TS_CLIENT_ID", "TS_CLIENT_SECRET", "TS_REFRESH_TOKEN")
    missing = [k for k in need if not _real(live_env.get(k))]
    if missing:
        pytest.skip(f"TradeStation credentials absent ({', '.join(missing)}): run `python main.py login` and fill .env to enable live tests")
    from adesk.auth.tradestation_oauth import TokenManager
    from adesk.data.tradestation import TradeStationClient

    tm = TokenManager(live_env["TS_CLIENT_ID"], live_env["TS_CLIENT_SECRET"], live_env["TS_REFRESH_TOKEN"])
    return TradeStationClient(tm, environment=live_env.get("TS_ENVIRONMENT", "sim"))


@pytest.fixture(scope="session")
def ts_account(live_env):
    acct = live_env.get("TS_ACCOUNT_ID")
    if not _real(acct):
        pytest.skip("TS_ACCOUNT_ID absent: account read tests skipped")
    return acct


@pytest.fixture(scope="session")
def polygon_key(live_env):
    k = live_env.get("POLYGON_API_KEY")
    if not _real(k):
        pytest.skip("POLYGON_API_KEY absent: Polygon live test skipped")
    return k
