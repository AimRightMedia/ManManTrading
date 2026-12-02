from __future__ import annotations

import pytest

from monitor_session import build_session


@pytest.fixture(scope="session")
def session(tmp_path_factory):
    return build_session(tmp_path_factory.mktemp("session"))
