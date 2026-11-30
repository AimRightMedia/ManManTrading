"""Contract test for the adesk.backtest.engine stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.backtest import engine as m

PUBLIC_API = ['run_backtest', 'fill_price', 'summarize', 'BacktestResult']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.fill_price(1.0, 1.1, 'buy')"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
