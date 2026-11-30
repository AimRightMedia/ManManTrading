"""Contract test for the adesk.monitor.dashboard stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.monitor import dashboard as m

PUBLIC_API = ['render', 'health_check']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ['m.health_check(None)'])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
