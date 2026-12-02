"""Prompt 14 checkpoints: position sync, recommendation matching, three tracks, open-position monitoring.

Runs OFFLINE against a fake TradeStation account and a synthetic recommendation history (this environment has no
broker access). Against a real account use ``python main.py track-sync`` and ``python main.py track-report``.

    python scripts/track_checkpoints.py [--quick] [--out reports/track_checkpoints]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from adesk.backtest import metrics as M  # noqa: E402
from adesk.backtest.costs import CostModel  # noqa: E402
from adesk.logging_setup import setup_logging  # noqa: E402
from adesk.track.analysis import Expectations  # noqa: E402
from adesk.track.match import MatchConfig, match_all  # noqa: E402
from adesk.track.monitor import evaluate_open_positions  # noqa: E402
from adesk.track.report import changes_text, matches_text, reviews_text, snapshot_text, tracks_text  # noqa: E402
from adesk.track.store import TrackStore  # noqa: E402
from adesk.track.sync import parse_fills, sync_fills, sync_positions  # noqa: E402
from adesk.track.tracks import build_tracks, plot_tracks  # noqa: E402
from track_cases import AS_OF, holdings, monitor_cases, recommendations  # noqa: E402
from track_fakes import FakeBroker  # noqa: E402
from track_sim import synth_history  # noqa: E402


def backtest_expectations(quick: bool) -> Expectations:
    """What the BACKTESTER produced on the synthetic market (its OOS trade stats + its own fill model)."""
    if quick:
        return Expectations(0.50, 300.0, -300.0, 0, CostModel().option_spread_fraction, CostModel().wide_spread_fraction,
                            CostModel().equity_slippage_bps, "placeholder expectations (--quick: no backtest run)")
    from backtest_helpers import WF_RANGE, small_walkforward

    _, wf = small_walkforward()
    perf = M.performance(wf.curve, wf.trades, 100_000.0)
    return Expectations.from_backtest(perf, CostModel(), f"synthetic walk-forward backtest OOS {WF_RANGE[0]}..{WF_RANGE[1]} ({perf['trades']} trades)")


def main(quick: bool, out: Path) -> None:
    setup_logging(log_dir=tempfile.mkdtemp(), console=False)
    logging.getLogger("adesk").setLevel(logging.CRITICAL)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== Checkpoint 1: position sync and structure reassembly (fake TradeStation account) ===")
    b, store = FakeBroker(), TrackStore()
    res = sync_positions(b.client, store, now=datetime(2026, 11, 30, 21, tzinfo=timezone.utc), matcher=lambda h: None)
    print(snapshot_text(res.snapshot))
    print("\nchanges vs last snapshot (first sync: everything new; matcher sees no recommendations, so each is also 'manual'):")
    print(changes_text(res))
    fr = sync_fills(b.client, store, today=AS_OF)
    print(f"\nfills: {fr.fetched} filled legs fetched since {fr.since} (broker window floor {fr.window_floor}), {fr.new} new; persisted to DuckDB")
    print(store.fills()[["order_id", "leg_index", "filled_at", "symbol", "side", "open_close", "quantity", "price", "commission"]].to_string(index=False))
    print(f"broker calls made (all GET): {sorted({c[1] for c in b.api.calls})}")

    print("\n=== Checkpoint 2: recommendation matching ===")
    rep = match_all(holdings(), recommendations(), AS_OF, MatchConfig(), TrackStore())   # fresh store: dates come from the positions
    print(matches_text(rep))
    print("(skipped recommendations keep a shadow position in the recommended track: see checkpoint 3, 'shadow' trades)")

    print("\n=== Checkpoint 3: three tracks over a synthetic history (live history is empty here) ===")
    h = synth_history(start=date(2025, 6, 2) if quick else date(2024, 1, 2), end=date(2026, 11, 27))
    s3 = TrackStore(out / "track.duckdb")
    for t in ("fills", "track_equity", "track_trades"):
        s3.con.execute(f"DELETE FROM {t}")
    s3.upsert_fills(parse_fills(h.orders, "SYNTH"))
    ts = build_tracks(h.recs, s3.fills(), h.marker, h.start, h.end, h.equity, store=s3)
    taken = sum(b_["taken"] for b_ in h.behaviour.values())
    truth = {b_["open_order"]: rid for rid, b_ in h.behaviour.items() if b_.get("taken")}
    act = {t.trade_id: t for t in ts.trades["actual"]}
    acc = sum(act[o].recommendation_id == rid for o, rid in truth.items() if o in act) / max(len(truth), 1)
    n_shadow = sum(t.shadow for t in ts.trades["recommended"])
    print(f"history {h.start}..{h.end}: {len(h.recs)} candidates ({sum(r.status == 'vetoed' for r in h.recs)} analyst-vetoed), "
          f"{taken} taken by the simulated human, {n_shadow} skipped -> shadow-tracked, {sum(t.manual for t in ts.trades['actual'])} manual trades, "
          f"{len(h.orders)} filled orders")
    print(f"matcher accuracy on the actual track (synthetic ground truth): {acc:.1%} of taken trades attributed to the right recommendation")
    exp = backtest_expectations(quick)
    print(tracks_text(ts, exp))
    png = plot_tracks(ts, out / "tracks.png", f"Three tracks, synthetic history {h.start}..{h.end}")
    print(f"\nplot: {png}")

    print("\n=== Checkpoint 4: open-position monitoring ===")
    print("-- the fake account's positions:")
    spots = {"SPY": 590.0, "QQQ": 495.0, "NVDA": 185.0, "AAPL": 231.0, "TSLA": 290.0, "MSFT": 422.5}
    print(reviews_text(evaluate_open_positions(res.snapshot, recommendations(), spot_fn=spots.get)))
    print("\n-- constructed cases (past target, past stop, inside the DTE floor, equity stop/target, naked, manual):")
    snap, recs = monitor_cases()
    print(reviews_text(evaluate_open_positions(snap, recs)))
    print("\n-- read-only assertion test:")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "tests/track/test_read_only.py", "tests/test_no_write_paths.py"],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1])
    print(f"\n(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "track_checkpoints")
    a = ap.parse_args()
    main(a.quick, a.out)
