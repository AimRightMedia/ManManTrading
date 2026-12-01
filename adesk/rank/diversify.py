"""Correlation-aware diversification and sleeve slot allocation.

Ten long-tech-momentum recommendations are one bet with ten commissions.
This module turns a scored candidate list into a DIVERSIFIED slate:

1. Correlation: trailing daily log-return correlations of the candidate
   underlyings (bars dated <= as_of), clustered by hierarchical clustering on
   distance 1 - rho (average linkage), cut at 1 - risk.correlation_threshold.
2. Hard caps: at most ``max_per_cluster`` per correlation cluster and
   ``max_per_sector`` per sector.
3. Greedy selection with a concentration PENALTY: each step picks the
   candidate with the best adjusted score
       adj = score x (1 - p_cluster)^k_cluster x (1 - p_sector)^k_sector
                   x (1 - p_direction if it pushes an already one-sided slate further)
   where k_* = names already selected in the same cluster / sector. A slightly
   lower-scoring name that diversifies beats a slightly higher one that
   concentrates.
4. Sleeve slots: the slate size N is split across sleeves by their risk-budget
   percentages (largest remainder). Each sleeve fills up to its slots; only
   then may leftover slots be filled from any sleeve ("overflow"). This
   prevents one sleeve monopolizing the slate BY COUNT; true risk-budget
   enforcement happens in the risk layer, after sizing.
5. Directional exposure: beta-weighted dollar delta of the slate under an
   EQUAL-RISK assumption (every recommendation risks the same $100; sizing is
   decided later) and a flag when the slate is essentially one directional bet.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from adesk.logging_setup import get_logger
from adesk.rank.normalize import NormalizationConfig, ScoredRecommendation

log = get_logger(__name__)
EQUAL_RISK_DOLLARS = 100.0


@dataclass(frozen=True)
class DiversifyConfig:
    correlation_threshold: float = 0.70
    correlation_lookback_days: int = 60
    max_per_cluster: int = 2
    max_per_sector: int = 2
    cluster_penalty: float = 0.25
    sector_penalty: float = 0.15
    direction_penalty: float = 0.10
    directional_flag: float = 0.80          # |net| / gross beta-weighted delta above this = one directional bet
    slate_size: int = 5
    sleeve_allocations: Mapping[str, float] = field(default_factory=lambda: {"income": 45.0, "asymmetric": 35.0, "equity": 20.0})


def returns_frame(bars_by_symbol: Mapping[str, pd.DataFrame], as_of: date, lookback: int) -> pd.DataFrame:
    cols = {}
    for s, b in bars_by_symbol.items():
        if b is None or b.empty:
            continue
        b = b[b.index.date <= as_of]
        r = np.log(b["close"]).diff().iloc[-lookback:]
        r.index = r.index.normalize() if r.index.tz is None else r.index.tz_convert("America/New_York").normalize()
        cols[s] = r
    return pd.DataFrame(cols).dropna(how="all")


def correlation_matrix(bars_by_symbol: Mapping[str, pd.DataFrame], as_of: date, lookback: int = 60, min_overlap: int = 20) -> pd.DataFrame:
    rets = returns_frame(bars_by_symbol, as_of, lookback)
    return rets.corr(min_periods=min_overlap)


def cluster_symbols(corr: pd.DataFrame, threshold: float) -> dict[str, int]:
    """Hierarchical clusters on distance 1 - rho; symbols with missing correlations become singletons."""
    syms = list(corr.index)
    if len(syms) == 1:
        return {syms[0]: 1}
    if not syms:
        return {}
    c = corr.fillna(0.0).clip(-1, 1).to_numpy(copy=True)
    np.fill_diagonal(c, 1.0)
    dist = squareform(1.0 - c, checks=False)
    labels = fcluster(linkage(dist, method="average"), t=1.0 - threshold, criterion="distance")
    return {s: int(l) for s, l in zip(syms, labels)}


def beta(bars: pd.DataFrame, market: pd.DataFrame, as_of: date, lookback: int = 60) -> float:
    rets = returns_frame({"x": bars, "m": market}, as_of, lookback).dropna()
    if len(rets) < 20 or rets["m"].var() == 0:
        return 1.0
    return float(rets["x"].cov(rets["m"]) / rets["m"].var())


def beta_weighted_delta(r: ScoredRecommendation, b: float) -> float:
    """$ delta (market-equivalent) of the recommendation if it risked EQUAL_RISK_DOLLARS."""
    if not (r.risk_per_unit > 0 and math.isfinite(r.spot)):
        return 0.0
    units = EQUAL_RISK_DOLLARS / r.risk_per_unit
    return units * r.net_delta_per_unit * r.spot * b


def sleeve_slots(n: int, allocations: Mapping[str, float]) -> dict[str, int]:
    """Largest-remainder split of n slots by allocation percentages."""
    total = sum(allocations.values())
    raw = {k: n * v / total for k, v in allocations.items()}
    slots = {k: int(math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - slots[k], allocations[k]), reverse=True)[: n - sum(slots.values())]:
        slots[k] += 1
    return slots


@dataclass
class Selection:
    selected: list[dict[str, Any]]                 # in rank order: rec, adjusted score, penalty factor, cluster, sector, slot type
    dropped: list[dict[str, Any]]                  # rec id + reason
    order_before: list[str]                        # ids by raw score
    order_after: list[str]                         # ids by selection
    slots: dict[str, int]
    sleeve_fill: dict[str, int]
    exposure: dict[str, Any]


def select(recs: list[ScoredRecommendation], ncfg: NormalizationConfig, cfg: DiversifyConfig, clusters: Mapping[str, int],
           sectors: Mapping[str, str], betas: Mapping[str, float]) -> Selection:
    score = lambda r: r.score(ncfg)
    pool = sorted(recs, key=lambda r: (-score(r), r.recommendation_id))
    order_before = [r.recommendation_id for r in pool]
    slots = sleeve_slots(cfg.slate_size, cfg.sleeve_allocations)
    fill = {k: 0 for k in slots}
    taken: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    k_cluster: dict[int, int] = {}
    k_sector: dict[str, int] = {}
    net = gross = 0.0
    sec = lambda r: sectors.get(r.symbol) or f"unknown:{r.symbol}"
    bwd = {r.recommendation_id: beta_weighted_delta(r, betas.get(r.symbol, 1.0)) for r in pool}

    def adjusted(r: ScoredRecommendation) -> tuple[float, float, str | None]:
        cl, sc = clusters.get(r.symbol, -1), sec(r)
        if k_cluster.get(cl, 0) >= cfg.max_per_cluster:
            return -math.inf, 0.0, f"cluster_cap: cluster {cl} already has {cfg.max_per_cluster}"
        if k_sector.get(sc, 0) >= cfg.max_per_sector:
            return -math.inf, 0.0, f"sector_cap: {sc} already has {cfg.max_per_sector}"
        f = (1 - cfg.cluster_penalty) ** k_cluster.get(cl, 0) * (1 - cfg.sector_penalty) ** k_sector.get(sc, 0)
        d = bwd[r.recommendation_id]
        if gross > 0 and abs(net) / gross > 0.5 and np.sign(d) == np.sign(net) and d != 0:
            f *= 1 - cfg.direction_penalty
        return score(r) * f, f, None

    def take(r: ScoredRecommendation, adj: float, f: float, kind: str) -> None:
        nonlocal net, gross
        cl, sc = clusters.get(r.symbol, -1), sec(r)
        taken.append({"rec": r, "adjusted_score": adj, "penalty_factor": f, "cluster": cl, "sector": sc, "selection": kind,
                      "beta": betas.get(r.symbol, 1.0), "beta_weighted_delta": bwd[r.recommendation_id]})
        k_cluster[cl] = k_cluster.get(cl, 0) + 1
        k_sector[sc] = k_sector.get(sc, 0) + 1
        fill[r.sleeve] = fill.get(r.sleeve, 0) + 1
        net += bwd[r.recommendation_id]
        gross += abs(bwd[r.recommendation_id])
        pool.remove(r)

    for phase in ("slot", "overflow"):
        while len(taken) < cfg.slate_size and pool:
            best, best_adj, best_f = None, -math.inf, 0.0
            for r in pool:
                if phase == "slot" and fill.get(r.sleeve, 0) >= slots.get(r.sleeve, 0):
                    continue
                adj, f, why = adjusted(r)
                if adj > best_adj:
                    best, best_adj, best_f = r, adj, f
            if best is None:
                break
            take(best, best_adj, best_f, phase)
    for r in pool:
        _, _, why = adjusted(r)
        if why is None:
            why = ("sleeve_slots_full" if fill.get(r.sleeve, 0) >= slots.get(r.sleeve, 0) else "slate_full") + f" (slate size {cfg.slate_size})"
        dropped.append({"recommendation_id": r.recommendation_id, "symbol": r.symbol, "sleeve": r.sleeve, "stage": "diversification", "reason": why})
    dir_share = abs(net) / gross if gross else 0.0
    one_bet = len(taken) >= 3 and dir_share >= cfg.directional_flag
    if one_bet:
        log.warning("slate is one directional bet", extra={"ctx": {"net": round(net, 1), "gross": round(gross, 1), "share": round(dir_share, 2)}})
    exposure = {"beta_weighted_delta_net": net, "beta_weighted_delta_gross": gross, "directional_share": dir_share, "one_directional_bet": one_bet,
                "assumption": f"each recommendation risks ${EQUAL_RISK_DOLLARS:g} (sizing happens in the risk layer)"}
    return Selection(taken, dropped, order_before, [t["rec"].recommendation_id for t in taken], slots, fill, exposure)
