"""Option symbol parsing (OSI / TradeStation forms) -> underlying, expiration, right, strike.

TradeStation returns option positions as ``SPY 241220P602.5`` (root, space, YYMMDD, C|P, unpadded strike).
The 21-character OCC OSI form ``SPY   241220P00602500`` (root padded to 6, strike x1000 padded to 8) is
also accepted so fills, Polygon data and positions can all be keyed the same way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from adesk.data.tradestation import format_strike, occ_osi_symbol, ts_option_symbol

_OCC = re.compile(r"^([A-Z0-9.$/]{1,6})\s*(\d{6})([CP])(\d{8})$")
_TS = re.compile(r"^([A-Z0-9.$/]+)\s+(\d{6})([CP])(\d+(?:\.\d+)?)$")


class OSIParseError(ValueError):
    pass


@dataclass(frozen=True, order=True)
class OptionSymbol:
    underlying: str
    expiration: date
    right: str          # "call" | "put"
    strike: float

    @property
    def ts(self) -> str:
        return ts_option_symbol(self.underlying, self.expiration, self.right, self.strike)

    @property
    def occ(self) -> str:
        return occ_osi_symbol(self.underlying, self.expiration, self.right, self.strike)

    def short(self) -> str:
        return f"{self.right[0].upper()}{format_strike(self.strike)} {self.expiration:%Y-%m-%d}"


def _exp(text: str) -> date:
    return date(2000 + int(text[:2]), int(text[2:4]), int(text[4:6]))


def parse_osi(symbol: str) -> OptionSymbol:
    """Parse either form. Raises :class:`OSIParseError` for anything that is not an option symbol."""
    s = (symbol or "").strip().upper()
    m = _OCC.match(s)
    if m and (" " in s or len(s) == 21 or len(m.group(4)) == 8):
        root, ymd, cp, k = m.groups()
        return OptionSymbol(root, _exp(ymd), "call" if cp == "C" else "put", int(k) / 1000.0)
    m = _TS.match(s)
    if m:
        root, ymd, cp, k = m.groups()
        return OptionSymbol(root, _exp(ymd), "call" if cp == "C" else "put", float(k))
    raise OSIParseError(f"not an option symbol: {symbol!r}")


def is_option_symbol(symbol: str) -> bool:
    try:
        parse_osi(symbol)
        return True
    except OSIParseError:
        return False
