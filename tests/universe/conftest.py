from __future__ import annotations

import pytest

from universe_helpers import make_screener
from universe_sim import SimMarket, SimProvider


@pytest.fixture(scope="session")
def market():
    return SimMarket()


@pytest.fixture(scope="session")
def screener(market):
    return make_screener(SimProvider(market), market)
