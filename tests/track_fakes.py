"""A fake TradeStation brokerage account (positions, balances, historical orders) served through FakeAPI. No network."""

from __future__ import annotations

from datetime import date
from typing import Any

from adesk.auth.tradestation_oauth import TokenManager
from adesk.data.tradestation import TradeStationClient
from ts_fakes import FakeAPI, FakeSignin

ACCOUNT = "SIM1234567"
AS_OF = date(2026, 11, 30)


def opt(sym: str, qty: int, avg: float, bid: float, ask: float, ts: str = "2026-11-02T15:00:00Z") -> dict[str, Any]:
    return {"AccountID": ACCOUNT, "AssetType": "STOCKOPTION", "Symbol": sym, "Quantity": str(abs(qty)), "LongShort": "Long" if qty > 0 else "Short",
            "AveragePrice": str(avg), "Bid": str(bid), "Ask": str(ask), "Last": str((bid + ask) / 2),
            "MarketValue": str(round((bid + ask) / 2 * 100 * qty, 2)), "UnrealizedProfitLoss": str(round(((bid + ask) / 2 - avg) * 100 * qty, 2)),
            "PositionID": sym.replace(" ", "_"), "Timestamp": ts}


def stk(sym: str, qty: int, avg: float, last: float, ts: str = "2026-11-03T15:00:00Z") -> dict[str, Any]:
    return {"AccountID": ACCOUNT, "AssetType": "STOCK", "Symbol": sym, "Quantity": str(abs(qty)), "LongShort": "Long" if qty > 0 else "Short",
            "AveragePrice": str(avg), "Last": str(last), "Bid": str(last - 0.01), "Ask": str(last + 0.01), "MarketValue": str(round(last * qty, 2)),
            "UnrealizedProfitLoss": str(round((last - avg) * qty, 2)), "PositionID": sym, "Timestamp": ts}


def default_positions() -> list[dict[str, Any]]:
    return [
        stk("MSFT", 40, 410.00, 422.50),
        stk("AAPL", 100, 220.00, 231.00),
        # SPY put credit spread, 2 lots: short 560P / long 555P, Dec-31
        opt("SPY 261231P560", -2, 3.10, 1.40, 1.50),
        opt("SPY 261231P555", 2, 2.05, 0.95, 1.05),
        # QQQ iron condor 1 lot, Jan-16
        opt("QQQ 270116P440", 1, 1.80, 1.10, 1.20),
        opt("QQQ 270116P450", -1, 2.90, 1.85, 1.95),
        opt("QQQ 270116C540", -1, 2.60, 1.55, 1.65),
        opt("QQQ 270116C550", 1, 1.40, 0.75, 0.85),
        # NVDA call diagonal: long Feb 180C / short Dec-18 190C
        opt("NVDA 270219C180", 1, 14.20, 15.90, 16.30),
        opt("NVDA 261218C190", -1, 3.50, 2.40, 2.60),
        # AAPL covered call (100 shares above)
        opt("AAPL 261218C240", -1, 2.10, 1.20, 1.30),
        # the dangerous one: a naked short put on TSLA
        opt("TSLA 261218P300", -3, 6.00, 7.40, 7.80),
    ]


def default_orders() -> list[dict[str, Any]]:
    return [
        {"OrderID": "1001", "Status": "FLL", "ClosedDateTime": "2026-11-02T15:00:05Z", "OrderType": "Limit", "FilledPrice": "1.05", "CommissionFee": "2.60",
         "Legs": [{"Symbol": "SPY 261231P560", "BuyOrSell": "SellToOpen", "OpenOrClose": "Open", "ExecQuantity": "2", "ExecutionPrice": "3.10"},
                  {"Symbol": "SPY 261231P555", "BuyOrSell": "BuyToOpen", "OpenOrClose": "Open", "ExecQuantity": "2", "ExecutionPrice": "2.05"}]},
        {"OrderID": "1002", "Status": "FLL", "ClosedDateTime": "2026-11-03T15:00:00Z", "OrderType": "Limit", "FilledPrice": "410.00", "CommissionFee": "0",
         "Legs": [{"Symbol": "MSFT", "BuyOrSell": "Buy", "OpenOrClose": "Open", "ExecQuantity": "40", "ExecutionPrice": "410.00"}]},
        {"OrderID": "1003", "Status": "CAN", "ClosedDateTime": "2026-11-04T15:00:00Z", "Legs": [{"Symbol": "IBM", "BuyOrSell": "Buy", "ExecQuantity": "0"}]},
        {"OrderID": "1004", "Status": "FLL", "ClosedDateTime": "2026-11-10T19:30:00Z", "OrderType": "Market", "FilledPrice": "6.00", "CommissionFee": "1.95",
         "Legs": [{"Symbol": "TSLA 261218P300", "BuyOrSell": "SellToOpen", "OpenOrClose": "Open", "ExecQuantity": "3", "ExecutionPrice": "6.00"}]},
    ]


SPOTS = {"SPY": 590.0, "QQQ": 495.0, "NVDA": 185.0, "AAPL": 231.0, "TSLA": 305.0, "MSFT": 422.5}


class FakeBroker:
    """Routes for one account. Mutate ``positions`` / ``balances`` / ``orders`` between syncs."""

    def __init__(self, positions: list[dict] | None = None, equity: float = 125_000.0, cash: float = 40_000.0, orders: list[dict] | None = None) -> None:
        self.positions = default_positions() if positions is None else positions
        self.balances = {"AccountID": ACCOUNT, "Equity": str(equity), "BuyingPower": str(cash * 2), "CashBalance": str(cash), "MarketValue": "85000"}
        self.orders = default_orders() if orders is None else orders
        self.api = FakeAPI()
        self.api.route(f"/v3/brokerage/accounts/{ACCOUNT}/balances", lambda p, q: {"Balances": [self.balances]})
        self.api.route(f"/v3/brokerage/accounts/{ACCOUNT}/positions", lambda p, q: {"Positions": self.positions})
        self.api.route(f"/v3/brokerage/accounts/{ACCOUNT}/historicalorders", lambda p, q: {"Orders": self.orders})
        self.api.route(f"/v3/brokerage/accounts/{ACCOUNT}/orders", lambda p, q: {"Orders": []})
        self.api.route("/v3/brokerage/accounts", lambda p, q: {"Accounts": [{"AccountID": ACCOUNT, "AccountType": "Margin"}]})
        self.spots = dict(SPOTS)
        self.api.route("/v3/marketdata/quotes/", self._quotes)
        self.signin = FakeSignin()
        self.quote_failures = False
        self.client = TradeStationClient(TokenManager("cid", "cs", "rt", session=self.signin), environment="sim", session=self.api, sleep=lambda s: None)

    def _quotes(self, path: str, q: dict) -> Any:
        from ts_fakes import make_response

        if self.quote_failures:
            return make_response(503, {"Message": "service unavailable"})
        syms = path.rsplit("/", 1)[1].split(",")
        return {"Quotes": [{"Symbol": s, "Last": str(self.spots[s]), "Bid": str(self.spots[s] - 0.01), "Ask": str(self.spots[s] + 0.01)}
                           for s in syms if s in self.spots]}


def demo_client():
    """ADESK_DASHBOARD_CLIENT_FACTORY=track_fakes:demo_client -- the offline demo's GET-only 'broker'."""
    b = FakeBroker()
    return b.client, ACCOUNT
