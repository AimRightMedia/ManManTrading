"""CLI wiring for the run loop (the loop itself is tested in tests/integration)."""

import pytest

from adesk import pipeline


def test_modes_and_bad_mode():
    assert pipeline.MODES == ("premarket", "intraday", "postclose")


def test_main_validate_and_cli_parser(tmp_settings, dummy_env_file):
    import main

    assert main.main(["--settings", str(tmp_settings), "--env-file", str(dummy_env_file), "validate"]) == 0
    p = main.build_parser()
    a = p.parse_args(["run", "--mode", "intraday"])
    assert a.mode == "intraday" and a.func is main._cmd_run
    assert p.parse_args(["loop"]).func is main._cmd_loop
    with pytest.raises(SystemExit):
        p.parse_args(["run", "--mode", "trade"])
