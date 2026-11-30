"""Black-Scholes-Merton pricing, greeks and implied volatility.

Future responsibility:
    * European price with continuous dividend yield ``q``.
    * Analytic delta, gamma, theta, vega, rho.
    * Implied volatility via a bracketed root-finder.

Math comes from ``scipy.stats.norm`` (and ``scipy.optimize`` for IV) only.
No external options-pricing library is used, by design.
"""

from __future__ import annotations

from typing import Literal

from adesk.schemas import Greeks

OptionRight = Literal["call", "put"]


def d1_d2(spot: float, strike: float, t_years: float, rate: float, vol: float, div_yield: float = 0.0) -> tuple[float, float]:
    """Return the Black-Scholes d1 and d2 terms."""
    raise NotImplementedError


def price(spot: float, strike: float, t_years: float, rate: float, vol: float, right: OptionRight, div_yield: float = 0.0) -> float:
    """Theoretical option value."""
    raise NotImplementedError


def greeks(spot: float, strike: float, t_years: float, rate: float, vol: float, right: OptionRight, div_yield: float = 0.0) -> Greeks:
    """All first-order greeks plus gamma."""
    raise NotImplementedError


def implied_vol(option_price: float, spot: float, strike: float, t_years: float, rate: float, right: OptionRight, div_yield: float = 0.0, lower: float = 1e-4, upper: float = 5.0) -> float:
    """Solve for the volatility that reproduces ``option_price``."""
    raise NotImplementedError
