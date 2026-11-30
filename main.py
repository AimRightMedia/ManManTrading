"""adesk command-line entry point.

    python main.py validate          # load settings.yaml + .env and validate
    python main.py run               # one full recommendation cycle (stub)
    python main.py backtest --start 2022-01-03 --end 2024-12-31   (stub)
    streamlit run adesk/monitor/dashboard.py                       (stub)

This program produces recommendations only. It never places orders.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from adesk.config import ConfigError, load_config
from adesk.logging_setup import get_logger, setup_from_config

NOT_IMPLEMENTED_EXIT = 2


def _cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    log = get_logger("main")
    sleeves = config.section("sleeves")
    log.info(
        "configuration valid",
        extra={
            "ctx": {
                "settings": config.source_path,
                "ts_env": config.ts_environment,
                "equity_source": config.get("account.equity_source"),
                "analyst": config.get("analyst.enabled"),
                "sleeves": {k: v["allocation_pct"] for k, v in sleeves.items()},
            }
        },
    )
    print("OK: settings.yaml loaded and validated; secrets present (values hidden).")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from adesk.pipeline import run_once

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    run_once(config)
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from adesk.backtest.engine import run_backtest

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    run_backtest(config, date.fromisoformat(args.start), date.fromisoformat(args.end), args.equity)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adesk", description="Regime-aware recommendation system (recommendations only; never places orders).")
    p.add_argument("--settings", type=Path, default=None, help="path to settings.yaml")
    p.add_argument("--env-file", type=Path, default=None, help="path to .env")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="load and validate configuration").set_defaults(func=_cmd_validate)
    sub.add_parser("run", help="run one recommendation cycle").set_defaults(func=_cmd_run)

    bt = sub.add_parser("backtest", help="walk-forward backtest")
    bt.add_argument("--start", required=True, help="YYYY-MM-DD")
    bt.add_argument("--end", required=True, help="YYYY-MM-DD")
    bt.add_argument("--equity", type=float, default=25000.0, help="initial equity")
    bt.set_defaults(func=_cmd_backtest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1
    except NotImplementedError:
        print(f"'{args.command}' is scaffolded but not implemented yet.", file=sys.stderr)
        return NOT_IMPLEMENTED_EXIT


if __name__ == "__main__":
    sys.exit(main())
