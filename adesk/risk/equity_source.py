"""Where account equity comes from: TradeStation balances (read-only) or a manual override."""

from __future__ import annotations

from typing import Any

from adesk.logging_setup import get_logger

log = get_logger(__name__)


def account_equity(config: Any, client: Any | None = None, override: float | None = None) -> float:
    """Net liquidation value in USD.

    ``override`` (e.g. a CLI flag) wins; then ``account.equity_source``:
    ``manual`` -> ``account.manual_equity``; ``broker`` -> the ``Equity`` field
    of the read-only TradeStation balances call. Never returns a non-positive value.
    """
    if override is not None:
        value, source = float(override), "override"
    elif config.get("account.equity_source", "manual") == "manual":
        value, source = float(config.get("account.manual_equity")), "manual"
    else:
        if client is None:
            raise ValueError("equity_source is broker but no TradeStation client was given")
        acct = config.secrets.ts_account_id
        value, source = float(client.get_balances(acct)["Equity"]), "broker"
    if not value > 0:
        raise ValueError(f"account equity from {source} is not positive: {value}")
    log.info("account equity", extra={"ctx": {"source": source, "equity": round(value, 2)}})
    return value
