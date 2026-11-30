"""Contract test for the adesk.track.tracker stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.track import tracker as m

PUBLIC_API = ['PositionTracker', 'ExitAlert']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ['m.PositionTracker(None, None).check_exits(None)'])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
