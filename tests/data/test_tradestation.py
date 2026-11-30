"""Contract test for the adesk.data.tradestation stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.data import tradestation as m

PUBLIC_API = ['TradeStationClient', 'BASE_URLS', 'ReadOnlyViolation']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.TradeStationClient(token_manager=None).get_quotes(['SPY'])", "m.TradeStationClient(token_manager=None).get_positions('X')"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
