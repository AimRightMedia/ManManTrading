"""Contract test for the adesk.report.brief stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.report import brief as m

PUBLIC_API = ['render_brief', 'write_brief', 'send_alert']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.send_alert('hi', {})"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
