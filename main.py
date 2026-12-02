"""adesk command-line entry point.

    python main.py login             # one-time browser login -> TS_REFRESH_TOKEN in .env
    python main.py validate          # load settings.yaml + .env and validate
    python main.py backfill --start 2023-01-03 --end 2025-12-31 --dry-run   # estimate Polygon calls
    python main.py run               # one full recommendation cycle (stub)
    python main.py risk-status       # circuit-breaker state (persisted)
    python main.py risk-reset        # manual reset after the 18% full stop (asks for confirmation)
    python main.py backtest --start 2022-01-03 --end 2024-12-31   # walk-forward, out-of-sample report
    python main.py optimize --start 2019-01-02 --end 2025-12-31 [--write]   # nested walk-forward optimization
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
    """One cycle now (read-only), then exit."""
    from adesk.pipeline import run_once

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    rep = run_once(config, args.mode)
    print(f"{rep.mode} cycle {rep.cycle_id}: {'ok' if rep.ok else 'FAILED ' + str(rep.error)}; {len(rep.decisions)} decisions, "
          f"{len(rep.errors)} errors; new entries {'allowed' if rep.new_entries_allowed else 'suppressed: ' + '; '.join(rep.suppressed)}")
    for d in rep.decisions:
        print(f"  {d['symbol']:<8} {d['action']:<22} {d['reason']}")
    return 0 if rep.ok else 1


def _cmd_loop(args: argparse.Namespace) -> int:
    """The scheduled loop (pre-market / intraday / post-close on trading days). Ctrl-C or SIGTERM exits cleanly."""
    from adesk.analyst.client import AnthropicClient
    from adesk.data.polygon import PolygonHTTP
    from adesk.data.tradestation import TradeStationClient
    from adesk.pipeline import Pipeline, Scheduler

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    client = TradeStationClient.from_config(config)
    polygon = PolygonHTTP(config.secrets.polygon_api_key) if config.secrets.polygon_api_key else None
    llm = AnthropicClient(config.secrets.anthropic_api_key) if config.get("analyst.enabled") else None
    Scheduler(Pipeline(config, client, polygon=polygon, llm=llm)).run()
    return 0


def _risk_engine(config):
    from adesk.audit import AuditLog
    from adesk.risk.engine import RiskEngine
    from adesk.state import StateStore

    store = StateStore(config.path("paths.state_snapshot"), config.path("paths.history_db"))
    return RiskEngine.from_config(config, store, AuditLog(config.path("paths.audit_log")))


def _cmd_risk_status(args: argparse.Namespace) -> int:
    from adesk.risk.equity_source import account_equity

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    eng = _risk_engine(config)
    st = eng.store.load()
    print(f"full stop active : {st.drawdown_halt_active}  {st.full_stop_reason or ''}")
    print(f"equity peak      : {st.equity_peak}")
    print(f"last equity      : {st.last_equity}")
    if args.equity is not None or config.get("account.equity_source") == "manual":
        s = eng.breakers.update(account_equity(config, override=args.equity), date.today())
        print(f"breaker level    : {s.level}  (day dd {s.daily_drawdown_pct:.2f}%, peak dd {s.peak_drawdown_pct:.2f}%)")
    for e in st.breaker_events[-5:]:
        print(f"event            : {e}")
    return 0


def _cmd_risk_reset(args: argparse.Namespace) -> int:
    from adesk.risk.breakers import RESET_PHRASE
    from adesk.risk.equity_source import account_equity

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    eng = _risk_engine(config)
    st = eng.store.load()
    if not st.drawdown_halt_active:
        print("No full stop is active; nothing to reset.")
        return 0
    print(f"FULL STOP since {st.full_stop_at}: {st.full_stop_reason}")
    print(f"To resume, type exactly:\n  {RESET_PHRASE}")
    typed = input("> ").strip()
    try:
        eng.breakers.manual_reset(typed, account_equity(config, override=args.equity), who=args.who)
    except PermissionError as exc:
        print(str(exc))
        return 1
    print("Full stop cleared; equity peak re-based to current equity. Logged.")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from adesk.backtest.engine import run_backtest

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    run_backtest(config, date.fromisoformat(args.start), date.fromisoformat(args.end), args.equity)
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    from adesk.backtest.runner import run_optimize

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    run_optimize(config, date.fromisoformat(args.start), date.fromisoformat(args.end), args.equity, write=args.write)
    return 0


def _cmd_track_sync(args: argparse.Namespace) -> int:
    from adesk.track.cli import track_sync

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    return track_sync(config)


def _cmd_track_report(args: argparse.Namespace) -> int:
    from adesk.track.cli import track_report

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    return track_report(config, date.fromisoformat(args.start), date.fromisoformat(args.end), args.equity)


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from adesk.monitor.cli import dashboard

    return dashboard(args.settings, args.env_file, args.live)


def _monitor(args: argparse.Namespace, fn_name: str, **kw) -> int:
    from adesk.monitor import cli

    config = load_config(args.settings, args.env_file)
    setup_from_config(config)
    return getattr(cli, fn_name)(config, **kw)


def _cmd_demo(args: argparse.Namespace) -> int:
    """A complete OFFLINE paper session (no credentials, no network): synthetic market + fake read-only broker,
    real regime/screen/engines/slate/risk/brief/alerts/tracks/recap. Shows exactly what a live session produces."""
    import shutil
    from datetime import datetime, timedelta, timezone

    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / "tests"), str(root)]
    from loop_sim import PREMARKET, build_world

    out = Path(args.dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    w = build_world(out)
    for mode, when in (("premarket", PREMARKET), ("intraday", PREMARKET + timedelta(hours=3)),
                       ("postclose", datetime(2026, 11, 25, 21, 20, tzinfo=timezone.utc))):
        w.set_now(when)
        rep = w.pipeline.run_cycle(mode)
        print(f"\n=== {mode} cycle ({when:%Y-%m-%d %H:%M} UTC): {'ok' if rep.ok else 'FAILED'}; steps: {' -> '.join(rep.steps)}")
        for d in rep.decisions:
            print(f"  {d['symbol']:<8} {d['action']:<22} {d['reason'][:110]}")
    w.pipeline.close()
    print(f"\nsession written to {out}")
    print(f"  brief: {out / 'reports' / 'briefs'}   recap: {out / 'reports' / 'recaps'}   decisions: {w.config.path('paths.decision_log')}")
    print("  dashboard on this session:")
    print(f"    ADESK_DASHBOARD_NOW={PREMARKET.isoformat()} ADESK_DASHBOARD_CLIENT_FACTORY=track_fakes:demo_client PYTHONPATH=tests:. "
          f"streamlit run adesk/monitor/app.py -- --settings {out / 'settings.yaml'} --env-file {out / '.env'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adesk", description="Regime-aware recommendation system (recommendations only; never places orders).")
    p.add_argument("--settings", type=Path, default=None, help="path to settings.yaml")
    p.add_argument("--env-file", type=Path, default=None, help="path to .env")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("login", help="one-time TradeStation browser login (read-only scopes)").set_defaults(func=_cmd_login)
    sub.add_parser("validate", help="load and validate configuration").set_defaults(func=_cmd_validate)
    rn = sub.add_parser("run", help="run one cycle now (read-only) and exit")
    rn.add_argument("--mode", choices=["premarket", "intraday", "postclose"], default="premarket")
    rn.set_defaults(func=_cmd_run)
    dm = sub.add_parser("demo", help="offline paper session on synthetic data (no credentials, no network)")
    dm.add_argument("--dir", default="demo_session", help="where to write the session (replaced if it exists)")
    dm.set_defaults(func=_cmd_demo)
    sub.add_parser("loop", help="run the scheduled loop (pre-market, intraday, post-close on trading days); Ctrl-C exits cleanly"
                   ).set_defaults(func=_cmd_loop)

    rs = sub.add_parser("risk-status", help="show persisted circuit-breaker state")
    rs.add_argument("--equity", type=float, default=None, help="override account equity (USD)")
    rs.set_defaults(func=_cmd_risk_status)
    rr = sub.add_parser("risk-reset", help="manual reset of the 18%% full stop (confirmation required)")
    rr.add_argument("--equity", type=float, default=None, help="override account equity (USD)")
    rr.add_argument("--who", default="operator", help="name recorded in the breaker event log")
    rr.set_defaults(func=_cmd_risk_reset)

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

    op = sub.add_parser("optimize", help="nested walk-forward parameter optimization (honest: reports the overfit premium)")
    op.add_argument("--start", required=True, help="YYYY-MM-DD")
    op.add_argument("--end", required=True, help="YYYY-MM-DD")
    op.add_argument("--equity", type=float, default=100000.0, help="initial equity")
    op.add_argument("--write", action="store_true", help="write the chosen values (with provenance) into settings.yaml; a backup is kept")
    op.set_defaults(func=_cmd_optimize)

    sub.add_parser("track-sync", help="read-only: sync positions/balances/fills, match to recommendations, review open positions"
                   ).set_defaults(func=_cmd_track_sync)
    tr = sub.add_parser("track-report", help="recommended vs actual vs quant-only tracks, degradation vs backtest, attribution")
    tr.add_argument("--start", required=True, help="YYYY-MM-DD")
    tr.add_argument("--end", required=True, help="YYYY-MM-DD")
    tr.add_argument("--equity", type=float, default=None, help="starting equity for the curves (default: track.start_equity / first synced equity)")
    tr.set_defaults(func=_cmd_track_report)

    db = sub.add_parser("dashboard", help="launch the read-only Streamlit dashboard")
    db.add_argument("--live", action="store_true", help="read positions/quotes live from the broker (GET only, cached)")
    db.set_defaults(func=_cmd_dashboard)
    br = sub.add_parser("brief", help="generate, archive and deliver the pre-market brief")
    br.add_argument("--date", type=date.fromisoformat, default=None)
    br.add_argument("--no-deliver", action="store_true", help="archive and print only")
    br.set_defaults(func=lambda a: _monitor(a, "brief", day=a.date, deliver=not a.no_deliver))
    sub.add_parser("alerts", help="detect and route alerts once (urgent now, the rest to the digest)").set_defaults(func=lambda a: _monitor(a, "alerts"))
    rc = sub.add_parser("recap", help="end-of-day recap (archive + deliver)")
    rc.add_argument("--date", type=date.fromisoformat, default=None)
    rc.set_defaults(func=lambda a: _monitor(a, "recap", day=a.date))
    sub.add_parser("health", help="print the health report; exit 1 if anything is red").set_defaults(func=lambda a: _monitor(a, "health"))
    sub.add_parser("monitor-tick", help="cron entry point (every ~5 min): alerts incl. the silent-system alarm, digest, brief/recap when due"
                   ).set_defaults(func=lambda a: _monitor(a, "monitor_tick"))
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
