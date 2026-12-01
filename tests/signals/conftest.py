from __future__ import annotations

import pytest

from universe_sim import SimMarket


@pytest.fixture(scope="session")
def market():
    return SimMarket()
