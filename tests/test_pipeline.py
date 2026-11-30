import pytest

from adesk import pipeline


def test_run_once_is_stubbed():
    with pytest.raises(NotImplementedError):
        pipeline.run_once(None)


def test_main_validate_and_stub_exit_codes(tmp_settings, dummy_env_file):
    import main

    assert main.main(["--settings", str(tmp_settings), "--env-file", str(dummy_env_file), "validate"]) == 0
    assert main.main(["--settings", str(tmp_settings), "--env-file", str(dummy_env_file), "run"]) == main.NOT_IMPLEMENTED_EXIT
