"""Contract test for the adesk.regime.hmm_regime stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.regime import hmm_regime as m

PUBLIC_API = ['RegimeModel', 'build_features']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ['m.RegimeModel().fit(None)', 'm.build_features(None, 10)'])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
