"""Contract test for the adesk.universe.screener stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.universe import screener as m

PUBLIC_API = ['build_universe', 'apply_liquidity_filters', 'load_base_universe', 'attach_sectors']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ['m.load_base_universe({})'])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
