"""Contract test for the adesk.data.polygon stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.data import polygon as m

PUBLIC_API = ['PolygonClient', 'BASE_URL']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.PolygonClient('k').get_chain_snapshot('SPY', date(2024,1,2))"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
