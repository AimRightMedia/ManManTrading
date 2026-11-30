"""Contract test for the adesk.analyst.llm_analyst stub.

Replace with real behavioral tests when the module is implemented.
"""

from datetime import date  # noqa: F401
from pathlib import Path  # noqa: F401

import pytest

from adesk.analyst import llm_analyst as m

PUBLIC_API = ['LLMAnalyst', 'BudgetExceeded']


def test_public_api_exists():
    for name in PUBLIC_API:
        assert hasattr(m, name), name


@pytest.mark.parametrize("call", ["m.LLMAnalyst({'model':'x'}, 'k', Path('a.jsonl')).reset_budget()"])
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        eval(call)
