"""adesk command-line entry point.

    python main.py login             # one-time browser login -> TS_REFRESH_TOKEN in .env
    python main.py validate          # load settings.yaml + .env and validate
    python main.py backfill --start 2023-01-03 --end 2025-12-31 --dry-run   # estimate Polygon calls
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

from adesk.config import DEFAULT_ENV_PATH, DEFAULT_SETTINGS_PATH, ConfigError, collect_env, load_config, read_settings
from adesk.auth.tradestation_oauth import AuthError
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


def _cmd_login(args: argparse.Namespace) -> int:
    """One-time login. Needs only TS_CLIENT_ID / TS_CLIENT_SECRET (no refresh token yet)."""
    from adesk.auth.tradestation_oauth import login
    from adesk.logging_setup import setup_logging

    settings = read_settings(args.settings or DEFAULT_SETTINGS_PATH)
    env_path = args.env_file or DEFAULT_ENV_PATH
    env = collect_env(env_path, None)
    auth = settings.get("auth", {})
    setup_logging(log_dir=(args.settings or DEFAULT_SETTINGS_PATH).parent / settings["paths"]["logs_dir"], console=False)
    result = login(
        env.get("TS_CLIENT_ID", ""),
        env.get("TS_CLIENT_SECRET", ""),
        env_path=env_path,
        redirect_uri=auth.get("redirect_uri", "http://localhost:8080"),
        timeout_seconds=float(auth.get("login_timeout_seconds", 300)),
    )
    print(f"Refresh token written to {result.env_path}")
    print(f"Granted scope: {result.scope}")
    assert "trade" not in result.scope.lower(), "Trade scope granted -- refusing"
    print("Login OK \u2014 read-only scopes confirmed")
    return 0


def _cmd_backfill(args: argparse.Namespace) -> int:
    """Warm the historical cache (Polygon) for the backtester. Resumable; dry-run first."""
    from adesk.data.backfill import BackfillOptions, backfill
    from adesk.data.cache import format_cache_stats
    from adesk.data.polygon import PolygonHistorical

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    symbols = args.symbols or list(config.get("universe.tickers", []))
    opts = BackfillOptions.from_config(config)
    if args.equity_only:
        from dataclasses import replace

        opts = replace(opts, options=False)
    hist = PolygonHistorical.from_config(config)
    try:
        report = backfill(hist, symbols, date.fromisoformat(args.start), date.fromisoformat(args.end), opts, dry_run=args.dry_run)
        if not args.dry_run:
            print(format_cache_stats(hist.cache.cache_stats()))
    finally:
        hist.cache.close()
    return 130 if report.interrupted else 0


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

    sub.add_parser("login", help="one-time TradeStation browser login (read-only scopes)").set_defaults(func=_cmd_login)
    sub.add_parser("validate", help="load and validate configuration").set_defaults(func=_cmd_validate)
    sub.add_parser("run", help="run one recommendation cycle").set_defaults(func=_cmd_run)

    bf = sub.add_parser("backfill", help="warm the Polygon historical cache (resumable)")
    bf.add_argument("--start", required=True, help="YYYY-MM-DD")
    bf.add_argument("--end", required=True, help="YYYY-MM-DD")
    bf.add_argument("--symbols", nargs="*", help="default: universe.tickers")
    bf.add_argument("--dry-run", action="store_true", help="estimate API calls; make none")
    bf.add_argument("--equity-only", action="store_true", help="skip option chains")
    bf.set_defaults(func=_cmd_backfill)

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
    except AuthError as exc:
        print(f"AUTH ERROR: {exc}", file=sys.stderr)
        return 1
    except NotImplementedError:
        print(f"'{args.command}' is scaffolded but not implemented yet.", file=sys.stderr)
        return NOT_IMPLEMENTED_EXIT


if __name__ == "__main__":
    sys.exit(main())
