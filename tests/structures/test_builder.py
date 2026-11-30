"""Contract test for the adesk.structures.builder stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.structures import builder as m

PUBLIC_API = ['build_income_candidates', 'build_asymmetric_candidates', 'build_equity_candidate', 'compute_payoff', 'exit_plan']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.build_income_candidates('SPY', 500.0, [], {})"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
