"""Live checkpoints for the TradeStation auth + market-data layer.

Run these on a machine that can reach TradeStation, with TS_CLIENT_ID and
TS_CLIENT_SECRET in .env (and TS_REFRESH_TOKEN after checkpoint 1):

    python scripts/ts_checkpoints.py 1      # login, scope check
    python scripts/ts_checkpoints.py 2      # token manager + background refresh (~25 s)
    python scripts/ts_checkpoints.py 3      # ts_get, env switching, no-write-path audit
    python scripts/ts_checkpoints.py 4      # bars, quotes, SPY chain
    python scripts/ts_checkpoints.py all    # 2, 3, 4

Everything here is read-only. Nothing places, changes or cancels an order.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from adesk.auth.tradestation_oauth import TokenManager  # noqa: E402
from adesk.config import load_config  # noqa: E402
from adesk.data.tradestation import BASE_URLS, TradeStationClient  # noqa: E402
from adesk.logging_setup import setup_from_config  # noqa: E402


def _client():
    config = load_config()
    setup_from_config(config)
    tm = TokenManager.from_config(config, env_path=ROOT / ".env")
    return config, tm, TradeStationClient.from_config(config, tm)


def cp1() -> None:
    rc = subprocess.call([sys.executable, str(ROOT / "main.py"), "login"])
    if rc:
        sys.exit(rc)


def cp2() -> None:
    config, tm, _ = _client()
    t1 = tm.get_token()
    t2 = tm.get_token()
    print(f"call 1 == call 2 (cached): {t1 == t2}   refreshes so far: {tm.refresh_count}")
    assert t1 == t2 and tm.refresh_count == 1
    tm.invalidate()
    t3 = tm.get_token()
    print(f"after force-expire, call 3 minted a new token: {t3 != t1}   refreshes: {tm.refresh_count}")
    assert t3 != t1 and tm.refresh_count == 2
    assert "trade" not in tm.current.scope.lower()

    # Background thread: shorten the schedule so the check takes seconds, not 15 minutes.
    tm.proactive_refresh_after_seconds = 5
    before = tm.refresh_count
    tm.start_background_refresh()
    time.sleep(17)
    tm.stop_background_refresh()
    print(f"background refreshes in 17 s at a 5 s schedule: {tm.refresh_count - before}")
    assert tm.refresh_count - before >= 3
    print("Checkpoint 2 OK")


def cp3() -> None:
    config, tm, client = _client()
    body = client.ts_get("/v3/marketdata/quotes/MSFT")
    print(f"MSFT last: {body['Quotes'][0]['Last']}   (host: {client.base_url})")
    saved = os.environ.get("TS_ENVIRONMENT")
    try:
        for env in ("sim", "live"):
            os.environ["TS_ENVIRONMENT"] = env
            print(f"TS_ENVIRONMENT={env:<4} -> {client.base_url}")
            assert client.base_url == BASE_URLS[env]
    finally:
        if saved is None:
            os.environ.pop("TS_ENVIRONMENT", None)
        else:
            os.environ["TS_ENVIRONMENT"] = saved
    rc = subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / "test_no_write_paths.py")], cwd=ROOT)
    assert rc == 0, "write-path audit failed"
    print("Checkpoint 3 OK")


def cp4() -> None:
    config, tm, client = _client()
    pd.set_option("display.width", 160)
    bars = client.get_bars("MSFT", interval=1, unit="Daily", barsback=250)
    print(f"MSFT daily bars: {len(bars)} rows, index tz={bars.index.tz}, dtypes={set(map(str, bars.dtypes))}")
    print(bars.head(), "\n...\n", bars.tail())

    quotes = client.get_quotes(["MSFT", "AAPL", "SPY"])
    for sym, q in quotes.items():
        print(f"{sym:<5} last={q['last']:<10} bid={q['bid']:<10} ask={q['ask']:<10} vol={q['volume']:.0f}")

    exps = client.list_expirations("SPY")
    print(f"\nSPY expirations: {len(exps)}\n{exps.head(12).to_string(index=False)}")
    monthly = exps[(exps["type"].str.lower() == "monthly") & (exps["dte"] >= 1)].iloc[0]["expiration"]
    print(f"\nnearest monthly: {monthly}   nearest to 30 DTE: {client.nearest_expiration('SPY', 30)}")

    chain = client.build_chain("SPY", monthly, strikes_around_spot=config.get("data.tradestation.chain_strikes_around_spot", 40))
    spot = chain["underlying_price"].iloc[0]
    wide = chain.pivot_table(index="strike", columns="right", values=["mid", "spread_pct_of_mid", "tradeable"], aggfunc="first")
    wide.columns = [f"{r}_{c}" for c, r in wide.columns]
    wide = wide.loc[sorted(wide.index, key=lambda k: abs(k - spot))[:10]].sort_index()
    print(f"\nSPY spot {spot}; 10 strikes nearest spot for {monthly}:")
    print(wide[["call_mid", "call_spread_pct_of_mid", "call_tradeable", "put_mid", "put_spread_pct_of_mid", "put_tradeable"]].round(2).to_string())
    print("Checkpoint 4 OK")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"1": [cp1], "2": [cp2], "3": [cp3], "4": [cp4], "all": [cp2, cp3, cp4]}[which]
    for step in steps:
        step()
