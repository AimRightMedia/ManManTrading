"""Contract test for the adesk.risk.engine stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.risk import engine as m

PUBLIC_API = ['RiskEngine', 'PortfolioSnapshot', 'CircuitBreakerStatus']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ['m.RiskEngine({}).check_circuit_breakers(1.0, 1.0, 0.0, 0.0)'])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
