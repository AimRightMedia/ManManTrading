"""Contract test for the adesk.greeks.black_scholes stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.greeks import black_scholes as m

PUBLIC_API = ['d1_d2', 'price', 'greeks', 'implied_vol']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.price(100,100,0.5,0.05,0.2,'call')", "m.implied_vol(5,100,100,0.5,0.05,'put')"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
