"""The slate: one ranked, deduplicated, diversified list for the human to act on.

``SlateBuilder.build_slate(as_of, equity_recs, option_recs, decisions, open_positions)``:

    0. management actions on OPEN positions (hold / close / roll / adjust stop),
       evaluated first and listed first -- managing existing risk always
       outranks adding new risk
    1. analyst outcomes applied (vetoed / dropped candidates leave here)
    2. normalization to a common score            (adesk.rank.normalize)
    3. conflicts: contradictions, same-name pairs, overlapping structures,
       per-underlying cap, correlated near-duplicates (adesk.rank.conflicts)
    4. correlation clustering, sector/cluster caps, concentration penalty,
       sleeve slots                                (adesk.rank.diversify)
    5. diagnostics + full audit record (including everything dropped, why, and
       at which stage). ``Slate.from_dict(record)`` reconstructs it exactly.

This layer ranks and diversifies. It does not size and does not veto on risk
limits (the risk layer does both), and it never produces an order.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from adesk.audit import AuditLog
from adesk.logging_setup import get_logger
from adesk.rank.conflicts import ConflictConfig, resolve_conflicts
from adesk.rank.diversify import DiversifyConfig, beta, cluster_symbols, correlation_matrix, select
from adesk.rank.normalize import NormalizationConfig, ScoredRecommendation, normalize_equity, normalize_option

log = get_logger(__name__)
SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


def clean(x: Any) -> Any:
    """JSON-native, NaN-free copy (so a persisted slate reconstructs to an EQUAL object)."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return clean(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if hasattr(x, "isoformat"):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, str):
        try:
            x = x.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


@dataclass(frozen=True)
class RankerConfig:
    normalization: NormalizationConfig = NormalizationConfig()
    conflicts: ConflictConfig = ConflictConfig()
    diversify: DiversifyConfig = DiversifyConfig()

    @classmethod
    def from_config(cls, cfg: Any) -> RankerConfig:
        r, risk = cfg.section("ranker"), cfg.section("risk")
        sleeves = cfg.section("sleeves")
        alloc = {k: float(v["allocation_pct"]) for k, v in sleeves.items() if v.get("enabled", True)}
        p = r.get("penalties", {})
        return cls(
            NormalizationConfig(float(r.get("edge_per_conviction", 0.10)), r.get("edge_model", "relative"), r.get("rank_by", "ev_per_risk")),
            ConflictConfig(bool(r.get("allow_equity_and_option_same_name", False)), float(risk.get("per_trade_equity_risk_pct", 0.5)),
                           float(risk.get("max_loss_per_option_structure_pct", 1.0)), float(risk.get("per_name_cap_pct", 2.0)),
                           int(r.get("max_per_underlying", 2)), float(r.get("near_duplicate_correlation", 0.90))),
            DiversifyConfig(float(risk.get("correlation_threshold", 0.70)), int(risk.get("correlation_lookback_days", 60)), int(r.get("max_per_cluster", 2)),
                            int(r.get("max_per_sector", 2)), float(p.get("cluster", 0.25)), float(p.get("sector", 0.15)), float(p.get("direction", 0.10)),
                            float(r.get("directional_flag", 0.80)), int(r.get("slate_size", risk.get("max_recommendations_per_day", 5))), alloc),
        )


@dataclass
class SlateEntry:
    rank: int
    recommendation_id: str
    symbol: str
    kind: str
    sleeve: str
    strategy: str
    direction: int
    selection: str                       # slot | overflow
    rank_score: float                    # score used for ranking (ranker.rank_by), before penalty
    adjusted_score: float                # after the diversification penalty
    penalty_factor: float
    normalized_score: float
    ev_per_risk: float
    reward_to_risk: float
    p_win: float
    p_win_adjusted: float
    conviction: float                    # post-analyst
    quant_conviction: float              # quant-only, for attribution
    analyst_status: str
    analyst_multiplier: float
    cluster: int
    sector: str
    beta: float
    beta_weighted_delta: float
    trade: dict[str, Any]
    thesis: str | None
    key_risks: list[str]
    flags: list[str]


@dataclass
class Slate:
    as_of: str
    management_actions: list[dict[str, Any]]
    entries: list[SlateEntry]
    diagnostics: dict[str, Any]
    dropped: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return clean(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Slate:
        return cls(d["as_of"], list(d["management_actions"]), [SlateEntry(**e) for e in d["entries"]], dict(d["diagnostics"]),
                   list(d["dropped"]), list(d["conflicts"]))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{k: getattr(e, k) for k in ("rank", "symbol", "kind", "sleeve", "strategy", "direction", "selection", "rank_score",
                                                          "penalty_factor", "adjusted_score", "conviction", "quant_conviction", "cluster", "sector",
                                                          "beta_weighted_delta")} for e in self.entries])


class SlateBuilder:
    def __init__(self, config: RankerConfig, bars_fn: Callable[[str], pd.DataFrame], market_proxy: str = "SPY",
                 sectors: Mapping[str, str] | None = None, audit: AuditLog | None = None,
                 spot_fn: Callable[[str, date], float] | None = None,
                 chain_fn: Callable[[str, date], pd.DataFrame] | None = None) -> None:
        self.cfg = config
        self.bars_fn = bars_fn
        self.market_proxy = market_proxy
        self.sectors = dict(sectors or {})
        self.audit = audit
        self.spot_fn = spot_fn
        self.chain_fn = chain_fn

    # ------------------------------------------------------------------
    def management_actions(self, as_of: date, open_positions: Iterable[Any]) -> list[dict[str, Any]]:
        """Evaluate every tracked position. (Prompt 14 supplies the tracked positions; empty until then.)"""
        from adesk.signals.levels import OpenPosition, manage_position
        from adesk.structures.engine import OpenStructure, evaluate_open_structure

        out = []
        for pos in open_positions:
            if isinstance(pos, OpenStructure):
                if self.chain_fn is None:
                    out.append({"recommendation_id": pos.recommendation_id, "symbol": pos.underlying, "kind": "option", "action": "review", "severity": "critical",
                                "reason": "no chain source configured to mark this structure -- review manually"})
                    continue
                m = evaluate_open_structure(pos, self.chain_fn(pos.underlying, as_of), as_of)
                out.append({"recommendation_id": m.recommendation_id, "symbol": m.underlying, "kind": "option", "action": m.action,
                            "severity": m.severity, "reason": m.reason, "mark": m.mark, "pnl": m.pnl, "min_dte": m.min_dte})
            elif isinstance(pos, OpenPosition):
                m = manage_position(pos, self.bars_fn(pos.symbol), as_of)
                sev = "warning" if m.action == "exit" else ("info" if m.action == "raise_stop" else "info")
                out.append({"recommendation_id": pos.recommendation_id, "symbol": pos.symbol, "kind": "equity", "action": m.action, "severity": sev,
                            "reason": m.reason, "stop": m.stop, "previous_stop": m.previous_stop, "r_multiple": m.r_multiple})
            else:
                raise TypeError(f"unknown position type {type(pos).__name__}")
        order = lambda a: (SEVERITY_ORDER.get(a["severity"], 3), a["action"] == "hold", a["symbol"])
        return [clean(a) for a in sorted(out, key=order)]

    # ------------------------------------------------------------------
    def build_slate(self, as_of: date, equity_recs: Iterable[Any] = (), option_recs: Iterable[Any] = (),
                    decisions: Mapping[str, Any] | None = None, open_positions: Iterable[Any] = ()) -> Slate:
        cfg = self.cfg
        mgmt = self.management_actions(as_of, open_positions)
        eq, op = list(equity_recs), list(option_recs)
        dropped: list[dict[str, Any]] = []

        # 1. analyst outcomes
        def analyst_gate(rec: Any, symbol: str) -> Any | None:
            if decisions is None:
                return None
            d = decisions.get(rec.recommendation_id)
            if d is not None and not d.included:
                dropped.append({"recommendation_id": rec.recommendation_id, "symbol": symbol, "stage": "analyst", "reason": f"{d.status}: {d.veto_reason or ''}".strip()})
                return False
            return d
        scored: list[ScoredRecommendation] = []
        for rec in eq:
            d = analyst_gate(rec, rec.symbol)
            if d is not False:
                scored.append(normalize_equity(rec, cfg.normalization, d))
        for rec in op:
            d = analyst_gate(rec, rec.underlying)
            if d is not False:
                scored.append(normalize_option(rec, cfg.normalization, d))
        # 2. normalization sanity
        ok = []
        for s in scored:
            if s.conviction <= 0 or not math.isfinite(s.score(cfg.normalization)) or s.risk_per_unit <= 0:
                dropped.append({"recommendation_id": s.recommendation_id, "symbol": s.symbol, "stage": "normalization", "reason": "zero conviction or invalid score/risk"})
            else:
                if not math.isfinite(s.spot) and self.spot_fn is not None:
                    s = dataclasses.replace(s, spot=float(self.spot_fn(s.symbol, as_of)))
                elif not math.isfinite(s.spot):
                    b = self.bars_fn(s.symbol)
                    s = dataclasses.replace(s, spot=float(b[b.index.date <= as_of]["close"].iloc[-1]))
                ok.append(s)
        # 3. correlations + conflicts
        syms = sorted({s.symbol for s in ok} | {self.market_proxy})
        bars = {}
        for sym in syms:
            try:
                bars[sym] = self.bars_fn(sym)
            except Exception:  # missing history -> singleton cluster, beta 1
                pass
        corr = correlation_matrix({k: v for k, v in bars.items() if k != self.market_proxy or k in {s.symbol for s in ok}}, as_of,
                                  cfg.diversify.correlation_lookback_days)
        survivors, events = resolve_conflicts(ok, cfg.conflicts, cfg.normalization, corr)
        for e in events:
            for rid in e.dropped:
                s = next(x for x in ok if x.recommendation_id == rid)
                dropped.append({"recommendation_id": rid, "symbol": s.symbol, "stage": "conflicts", "reason": f"{e.event}: {e.detail}"})
        if self.audit is not None:
            for e in events:
                if e.event == "contradiction":
                    self.audit.append(clean(e), kind="slate_contradiction")
        # 4. diversification
        cand_syms = sorted({s.symbol for s in survivors})
        clusters = cluster_symbols(corr.reindex(index=cand_syms, columns=cand_syms), cfg.diversify.correlation_threshold) if cand_syms else {}
        market = bars.get(self.market_proxy)
        betas = {sym: (beta(bars[sym], market, as_of, cfg.diversify.correlation_lookback_days) if sym in bars and market is not None else 1.0) for sym in cand_syms}
        sel = select(survivors, cfg.normalization, cfg.diversify, clusters, self.sectors, betas)
        dropped += sel.dropped
        entries = []
        for i, t in enumerate(sel.selected, start=1):
            r: ScoredRecommendation = t["rec"]
            entries.append(SlateEntry(
                rank=i, recommendation_id=r.recommendation_id, symbol=r.symbol, kind=r.kind, sleeve=r.sleeve, strategy=r.strategy, direction=r.direction,
                selection=t["selection"], rank_score=clean(r.score(cfg.normalization)), adjusted_score=clean(t["adjusted_score"]), penalty_factor=clean(t["penalty_factor"]),
                normalized_score=clean(r.normalized_score), ev_per_risk=clean(r.ev_per_risk), reward_to_risk=clean(r.reward_to_risk), p_win=clean(r.p_win),
                p_win_adjusted=clean(r.p_win_adjusted), conviction=clean(r.conviction), quant_conviction=clean(r.quant_conviction), analyst_status=r.analyst_status,
                analyst_multiplier=clean(r.multiplier), cluster=int(t["cluster"]), sector=t["sector"], beta=clean(t["beta"]),
                beta_weighted_delta=clean(t["beta_weighted_delta"]), trade=clean({**r.trade, "spot": r.spot} if r.kind == "option" else r.trade), thesis=r.thesis, key_risks=list(r.key_risks), flags=list(r.flags),
            ))
        stage_counts = Counter(d["stage"] for d in dropped)
        reason_counts = Counter(f"{d['stage']}:{d['reason'].split(':')[0]}" for d in dropped)
        cluster_breakdown = {}
        for s in survivors:
            cl = str(clusters.get(s.symbol, -1))
            cluster_breakdown.setdefault(cl, {"candidates": [], "selected": []})
            if s.symbol not in cluster_breakdown[cl]["candidates"]:
                cluster_breakdown[cl]["candidates"].append(s.symbol)
        for e in entries:
            cluster_breakdown[str(e.cluster)]["selected"].append(e.symbol)
        diagnostics = clean({
            "inputs": {"equity": len(eq), "option": len(op), "decisions_supplied": decisions is not None, "open_positions": len(mgmt)},
            "rank_by": cfg.normalization.rank_by, "edge_model": cfg.normalization.edge_model, "edge_per_conviction": cfg.normalization.edge_per_conviction,
            "dropped_by_stage": dict(stage_counts), "dropped_by_reason": dict(reason_counts),
            "sleeve_slots": sel.slots, "sleeve_fill": sel.sleeve_fill, "slate_size_limit": cfg.diversify.slate_size,
            "exposure": sel.exposure, "cluster_breakdown": cluster_breakdown,
            "sector_breakdown": dict(Counter(e.sector for e in entries)),
            "order_before_diversification": sel.order_before, "order_after_diversification": sel.order_after,
            "management_note": None if mgmt else "no tracked open positions (position tracking is built in Prompt 14)",
        })
        slate = Slate(as_of.isoformat(), mgmt, entries, diagnostics, clean(dropped), clean([dataclasses.asdict(e) for e in events]))
        if self.audit is not None:
            self.audit.append(slate.to_dict(), kind="slate")
        log.info("slate built", extra={"ctx": {"as_of": as_of, "entries": len(entries), "management": len(mgmt), "dropped": len(dropped)}})
        return slate
