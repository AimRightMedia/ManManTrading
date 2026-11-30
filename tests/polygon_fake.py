"""A deterministic, stateful fake of the Polygon endpoints adesk uses. No network.

Models what matters for honest backtests:
  * equity daily aggs (adjusted vs unadjusted; NVDA 10:1 split on 2024-06-10)
  * option contracts with LISTING DATES: each monthly expiration is listed
    ~120 days out with strikes around the then-spot; when spot later moves
    outside the listed range, new strikes are listed that day
  * /v3/reference/options/contracts honoring as_of and the expired flag
    (relative to "today"), with cursor pagination
  * /v3/quotes only on sessions between listing and expiration
  * option daily aggs only on sessions with trades
"""

from __future__ import annotations

import math
import random
from datetime import date, datetime, time, timedelta
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from adesk.data import calendar as mcal

NY = mcal.MARKET_TZ
TODAY = date(2026, 11, 30)
SPLITS = {"NVDA": (date(2024, 6, 10), 10.0)}
START_PRICES = {"SPY": 300.0, "QQQ": 250.0, "NVDA": 400.0, "AAPL": 150.0, "MSFT": 250.0}


def _resp(status: int, body: dict) -> requests.Response:
    import json
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(body).encode()
    return r


class FakePolygonMarket:
    def __init__(self, start: date = date(2019, 1, 2), end: date = TODAY, page_size: int = 250, agg_page_size: int = 50000) -> None:
        self.days = mcal.trading_days(start, end)
        self.page_size = page_size
        self.agg_page_size = agg_page_size
        self.calls: list[tuple[str, dict]] = []
        self.fail_after: int | None = None   # raise KeyboardInterrupt after N calls (simulated Ctrl-C)
        self.status_queue: list[int] = []
        self._raw: dict[str, pd.Series] = {}
        self._contracts: dict[str, list[dict]] = {}

    # -- prices --------------------------------------------------------------
    def raw_close(self, sym: str) -> pd.Series:
        if sym not in self._raw:
            rng = np.random.default_rng(abs(hash(sym)) % 2**32 if sym not in START_PRICES else list(START_PRICES).index(sym) + 7)
            rets = rng.normal(0.0004, 0.012, len(self.days))
            # a sharp 2022-style selloff then recovery so new strikes get listed
            for i, d in enumerate(self.days):
                if date(2022, 1, 3) <= d <= date(2022, 6, 15):
                    rets[i] -= 0.0025
            px = START_PRICES.get(sym, 100.0) * np.exp(np.cumsum(rets))
            if sym in SPLITS:
                sd, ratio = SPLITS[sym]
                px = np.where(np.array(self.days) < sd, px * ratio, px)  # pre-split raw prices are higher
            self._raw[sym] = pd.Series(px, index=self.days)
        return self._raw[sym]

    def adj_factor(self, sym: str, d: date) -> float:
        if sym in SPLITS and d < SPLITS[sym][0]:
            return 1.0 / SPLITS[sym][1]
        return 1.0

    # -- contracts with listing dates ---------------------------------------------
    def contracts(self, und: str) -> list[dict]:
        if und in self._contracts:
            return self._contracts[und]
        out: dict[str, dict] = {}
        px = self.raw_close(und)
        for exp in mcal.monthly_expirations(self.days[0] + timedelta(days=30), self.days[-1] + timedelta(days=150)):
            list_day = next((d for d in self.days if d >= exp - timedelta(days=120)), None)
            if list_day is None:
                continue
            lo = hi = None
            for d in [x for x in self.days if list_day <= x <= exp]:
                s = px[d]
                step = 5.0 if s > 100 else 1.0
                want_lo, want_hi = math.floor(s * 0.85 / step) * step, math.ceil(s * 1.15 / step) * step
                if lo is None:
                    lo, hi = want_lo, want_hi
                    new = np.arange(lo, hi + step / 2, step)
                else:
                    new = []
                    if want_lo < lo:
                        new += list(np.arange(want_lo, lo - step / 2, step)); lo = want_lo
                    if want_hi > hi:
                        new += list(np.arange(hi + step, want_hi + step / 2, step)); hi = want_hi
                for k in new:
                    for cp in ("call", "put"):
                        t = f"O:{und}{exp:%y%m%d}{cp[0].upper()}{int(round(k * 1000)):08d}"
                        out.setdefault(t, {"ticker": t, "underlying_ticker": und, "expiration_date": exp.isoformat(),
                                           "strike_price": float(k), "contract_type": cp, "exercise_style": "american",
                                           "shares_per_contract": 100, "primary_exchange": "BATO", "_listed": d})
        self._contracts[und] = sorted(out.values(), key=lambda r: r["ticker"])
        return self._contracts[und]

    def contract(self, ticker: str) -> dict | None:
        und = ticker[2:].rstrip("0123456789")
        und = und[: -7] if len(und) > 7 else und
        for root in START_PRICES:
            if ticker.startswith(f"O:{root}") and ticker[2 + len(root)].isdigit():
                return next((c for c in self.contracts(root) if c["ticker"] == ticker), None)
        return None

    def option_mid(self, c: dict, d: date) -> float:
        s = float(self.raw_close(c["underlying_ticker"])[d])
        k, t = c["strike_price"], max((date.fromisoformat(c["expiration_date"]) - d).days, 0) / 365.0
        if t <= 0:
            return max(s - k, 0.0) if c["contract_type"] == "call" else max(k - s, 0.0)
        sig = 0.2
        d1 = (math.log(s / k) + 0.5 * sig * sig * t) / (sig * math.sqrt(t))
        d2 = d1 - sig * math.sqrt(t)
        if c["contract_type"] == "call":
            return s * norm.cdf(d1) - k * norm.cdf(d2)
        return k * norm.cdf(-d2) - s * norm.cdf(-d1)

    def has_activity(self, ticker: str, d: date, kind: str) -> bool:
        r = random.Random(f"{ticker}|{d}|{kind}").random()
        return r < (0.97 if kind == "quote" else 0.6)

    # -- HTTP --------------------------------------------------------------------
    def get(self, url: str, params: dict | None = None, headers: dict | None = None, timeout: float | None = None) -> requests.Response:
        assert headers and headers.get("Authorization", "").startswith("Bearer "), "api key must be in header"
        u = urlparse(url)
        assert u.netloc == "api.polygon.io"
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        q.update({k: str(v) for k, v in (params or {}).items()})
        path = unquote(u.path)
        self.calls.append((path, q))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise KeyboardInterrupt
        if self.status_queue:
            return _resp(self.status_queue.pop(0), {"status": "ERROR", "error": "throttled"})
        if path.startswith("/v2/aggs/ticker/"):
            return self._aggs(path, q)
        if path == "/v3/reference/options/contracts":
            return self._contracts_ep(q)
        if path.startswith("/v3/quotes/"):
            return self._quotes(path.split("/v3/quotes/")[1], q)
        return _resp(404, {"status": "NOT_FOUND", "message": path})

    def _page(self, path: str, q: dict, items: list, size: int) -> requests.Response:
        cursor = int(q.pop("cursor", 0))
        chunk = items[cursor: cursor + size]
        body = {"status": "OK", "results": chunk, "resultsCount": len(chunk)}
        if cursor + size < len(items):
            body["next_url"] = f"https://api.polygon.io{path}?{urlencode({**q, 'cursor': cursor + size})}"
        return _resp(200, body)

    def _aggs(self, path: str, q: dict) -> requests.Response:
        parts = path.split("/")
        ticker, frm, to = parts[4], date.fromisoformat(parts[8]), date.fromisoformat(parts[9])
        days = [d for d in self.days if frm <= d <= to]
        out = []
        if ticker.startswith("O:"):
            c = self.contract(ticker)
            if c:
                exp = date.fromisoformat(c["expiration_date"])
                for d in days:
                    if c["_listed"] <= d <= exp and self.has_activity(ticker, d, "trade"):
                        m = self.option_mid(c, d)
                        out.append({"t": int(pd.Timestamp(d, tz=NY).value // 10**6), "o": m, "h": m * 1.02, "l": m * 0.98, "c": m, "v": 10 + d.day, "vw": m, "n": 3})
        else:
            px = self.raw_close(ticker)
            adjusted = q.get("adjusted", "true") == "true"
            for d in days:
                c = float(px[d]) * (self.adj_factor(ticker, d) if adjusted else 1.0)
                out.append({"t": int(pd.Timestamp(d, tz=NY).value // 10**6), "o": c * 0.998, "h": c * 1.01, "l": c * 0.99, "c": c,
                            "v": 1e6 / (self.adj_factor(ticker, d) if adjusted else 1.0), "vw": c, "n": 1000})
        return self._page(path, q, out, min(self.agg_page_size, int(q.get("limit", 50000))))

    def _contracts_ep(self, q: dict) -> requests.Response:
        und = q["underlying_ticker"]
        lo, hi = date.fromisoformat(q["expiration_date.gte"]), date.fromisoformat(q["expiration_date.lte"])
        as_of = date.fromisoformat(q["as_of"]) if "as_of" in q else TODAY
        expired = q.get("expired", "false") == "true"
        res = []
        for c in self.contracts(und):
            exp = date.fromisoformat(c["expiration_date"])
            if not lo <= exp <= hi or c["_listed"] > as_of:
                continue
            if "as_of" in q and exp < as_of:      # pinned: only contracts alive on as_of
                continue
            if expired != (exp < TODAY):          # expired flag relative to today
                continue
            res.append({k: v for k, v in c.items() if not k.startswith("_")})
        return self._page("/v3/reference/options/contracts", q, res, min(self.page_size, int(q.get("limit", 1000))))

    def _quotes(self, ticker: str, q: dict) -> requests.Response:
        c = self.contract(ticker)
        gte, lte = int(q["timestamp.gte"]), int(q["timestamp.lte"])
        d = pd.Timestamp(lte, unit="ns", tz="UTC").tz_convert(NY).date()
        if not c or not (c["_listed"] <= d <= date.fromisoformat(c["expiration_date"])) or not self.has_activity(ticker, d, "quote"):
            return _resp(200, {"status": "OK", "results": []})
        m = max(self.option_mid(c, d), 0.05)
        half = max(0.015 * m, 0.01)
        ts = lte - 7 * 10**9
        assert gte <= ts <= lte
        return _resp(200, {"status": "OK", "results": [{"bid_price": round(m - half, 2), "ask_price": round(m + half, 2), "bid_size": 10, "ask_size": 12, "sip_timestamp": ts}]})

    # helpers for assertions
    def count(self, prefix: str) -> int:
        return sum(1 for p, _ in self.calls if p.startswith(prefix))
