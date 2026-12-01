"""Checkpoints for the optimization & horizon-selection harness (synthetic market, offline).

    python scripts/optimize_checkpoints.py            # full history (~1 h on 4 cores)
    python scripts/optimize_checkpoints.py --quick    # 2 years, small budget (~10 min)

Real data: `python main.py optimize --start ... --end ... [--write]`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from adesk.logging_setup import setup_logging  # noqa: E402

setup_logging(log_dir=Path(tempfile.mkdtemp()), console=False)

import pandas as pd  # noqa: E402

from adesk.config import load_config  # noqa: E402
from opt_helpers import sim_context  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")
ENV = {"TS_CLIENT_ID": "x", "TS_CLIENT_SECRET": "x", "TS_REFRESH_TOKEN": "x", "TS_ACCOUNT_ID": "x", "POLYGON_API_KEY": "x", "ANTHROPIC_API_KEY": "x"}


def main(quick: bool, out: Path) -> None:
    from adesk.backtest.opt_study import objective_from_settings, run_study
    from adesk.backtest.runner import _components

    cfg = load_config(ROOT / "settings.yaml", ROOT / "nonexistent.env", environ=ENV)
    o = cfg.section("optimize")
    start, end = (date(2019, 1, 2), date(2021, 6, 30)) if quick else (date(2018, 7, 2), date(2026, 11, 27))
    budget, vbudget = (4, 2) if quick else (int(o["budget"]), 4)
    t0 = time.time()
    ctx, m = sim_context(start, end, 252, 126, n_per_kind=1 if quick else 2, rebalance_every=5, objective=objective_from_settings(o))
    print(f"(context: {len(ctx.folds)} folds, HMMs fitted, factor tables warmed in {time.time() - t0:.0f}s)")
    run_study(ctx, m.bars("SPY")["close"], o, out, budget, vbudget, _components(cfg)["strategy"], out / "settings.optimized.yaml",
              ROOT / "settings.yaml", synthetic=True, data_label="SYNTHETIC simulator (tests/backtest_sim.py) -- NOT market data; do not deploy these values",
              env_file=ROOT / "nonexistent.env", environ=ENV, emit=lambda s: print(s, flush=True))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "optimize_checkpoints")
    a = ap.parse_args()
    main(a.quick, a.out)
