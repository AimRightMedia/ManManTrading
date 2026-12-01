"""Value attribution for the analyst layer.

For every candidate the analyst saw (or skipped), record BOTH the quant-only
conviction and the post-analyst conviction plus the veto flag. With realized
outcomes attached (the tracker shadow-tracks vetoed ideas too), this lets the
dashboard draw the counterfactual "analyst never ran" equity curve next to
the real one, and lets :meth:`AttributionStore.analyst_report` answer the
only question that matters: do vetoed candidates do worse than taken ones?
If vetoed trades would have made money on average, the analyst is
destroying value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

DDL = (
    """CREATE TABLE IF NOT EXISTS analyst_attribution (
        candidate_id VARCHAR PRIMARY KEY, symbol VARCHAR, as_of DATE, status VARCHAR, included BOOLEAN,
        quant_conviction DOUBLE, final_conviction DOUBLE, multiplier DOUBLE, veto BOOLEAN, veto_reason VARCHAR,
        analysis_status VARCHAR, cost_usd DOUBLE, model VARCHAR, recorded_at TIMESTAMPTZ)""",
    """CREATE TABLE IF NOT EXISTS candidate_outcomes (
        candidate_id VARCHAR PRIMARY KEY, closed_on DATE, realized_pnl DOUBLE, realized_r DOUBLE, shadow BOOLEAN)""",
)


class AttributionStore:
    def __init__(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        for d in DDL:
            self.con.execute(d)

    def close(self) -> None:
        self.con.close()

    def record(self, decisions: Iterable[Any], model: str, as_of: date | None = None) -> None:
        now = datetime.now(timezone.utc)
        for d in decisions:
            self.con.execute("INSERT OR REPLACE INTO analyst_attribution VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                d.candidate_id, d.symbol, as_of or d.diagnostics.get("as_of") or now.date(), d.status, d.included, d.quant_conviction,
                d.final_conviction, d.multiplier, d.veto, d.veto_reason, d.analysis_status, d.cost_usd, model, now])

    def record_outcome(self, candidate_id: str, closed_on: date, realized_pnl: float, realized_r: float, shadow: bool = False) -> None:
        """Realized result of a taken trade, or the shadow-tracked result of a vetoed one (shadow=True)."""
        self.con.execute("INSERT OR REPLACE INTO candidate_outcomes VALUES (?, ?, ?, ?, ?)", [candidate_id, closed_on, realized_pnl, realized_r, shadow])

    def frame(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        sql = "SELECT a.*, o.closed_on, o.realized_pnl, o.realized_r, o.shadow FROM analyst_attribution a LEFT JOIN candidate_outcomes o USING (candidate_id)"
        cond, params = [], []
        if start:
            cond.append("a.as_of >= ?"); params.append(start)
        if end:
            cond.append("a.as_of <= ?"); params.append(end)
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        return self.con.execute(sql, params).df()

    def analyst_report(self, start: date | None = None, end: date | None = None, min_samples: int = 20) -> dict[str, Any]:
        df = self.frame(start, end)
        reviewed = df[df["analysis_status"].isin(["ok", "cache_hit"])]
        vetoed = df[df["veto"] & df["analysis_status"].isin(["ok", "cache_hit"])]
        taken = df[df["included"]]
        rep: dict[str, Any] = {
            "period": (str(start) if start else "all", str(end) if end else "all"),
            "candidates": int(len(df)),
            "api_reviews": int((df["analysis_status"] == "ok").sum()),
            "cache_hits": int((df["analysis_status"] == "cache_hit").sum()),
            "vetoes": int(len(vetoed)),
            "veto_rate": round(len(vetoed) / len(reviewed), 4) if len(reviewed) else None,
            "avg_conviction_multiplier": round(float(reviewed["multiplier"].mean()), 4) if len(reviewed) else None,
            "total_cost_usd": round(float(df["cost_usd"].fillna(0).sum()), 4),
            "errors": int(df["status"].str.startswith("error").sum()), "violations": int(df["status"].str.startswith("violation").sum()),
        }
        def stats(g: pd.DataFrame) -> dict[str, Any]:
            g = g.dropna(subset=["realized_r"])
            if g.empty:
                return {"n": 0}
            r = g["realized_r"].to_numpy(float)
            return {"n": int(len(g)), "mean_r": round(float(r.mean()), 4), "win_rate": round(float((r > 0).mean()), 4),
                    "mean_pnl": round(float(g["realized_pnl"].mean()), 2), "total_pnl": round(float(g["realized_pnl"].sum()), 2)}
        v, t = stats(vetoed), stats(taken)
        rep["vetoed_outcomes"], rep["taken_outcomes"] = v, t
        if v["n"] and t["n"]:
            a, b = vetoed["realized_r"].dropna().to_numpy(float), taken["realized_r"].dropna().to_numpy(float)
            diff = v["mean_r"] - t["mean_r"]
            se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 1 and len(b) > 1 else float("nan")
            rep["vetoed_minus_taken_mean_r"] = round(diff, 4)
            rep["welch_t"] = round(diff / se, 3) if se and math.isfinite(se) and se > 0 else None
            enough = v["n"] >= min_samples and t["n"] >= min_samples
            if not enough:
                rep["verdict"] = f"insufficient data (need >= {min_samples} closed outcomes per group)"
            elif v["mean_r"] > 0 and diff > 0:
                rep["verdict"] = "WARNING: vetoed candidates made money on average and beat taken ones -- the analyst is destroying value"
            elif diff >= 0:
                rep["verdict"] = "vetoed candidates did no worse than taken ones -- no evidence the analyst adds value"
            else:
                rep["verdict"] = "vetoed candidates underperformed taken ones -- consistent with the analyst adding value"
        else:
            rep["verdict"] = "no closed outcomes yet"
        return rep

    def counterfactual(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        """Per-candidate quant-only vs post-analyst conviction and outcome, for the dashboard's two equity curves."""
        df = self.frame(start, end)
        return df[["candidate_id", "symbol", "as_of", "quant_conviction", "final_conviction", "veto", "included", "realized_pnl", "realized_r", "closed_on"]]
