"""Contract test for the adesk.auth.tradestation_oauth stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.auth import tradestation_oauth as m

PUBLIC_API = ['TokenManager', 'AccessToken', 'READ_ONLY_SCOPES']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.TokenManager('id','secret','refresh').get_access_token()"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
