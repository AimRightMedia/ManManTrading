"""Build the analyst stack from settings: client, cache, audit, news provider, attribution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any

from adesk.analyst.analyst import AnalystCache, AnalystConfig, LLMAnalyst
from adesk.analyst.attribution import AttributionStore
from adesk.analyst.client import AnthropicClient
from adesk.analyst.news import FixtureNewsProvider, NewsProvider, PointInTimeGuard
from adesk.audit import AuditLog
from adesk.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class AnalystStack:
    analyst: LLMAnalyst
    news: NewsProvider
    audit: AuditLog
    attribution: AttributionStore
    cutoff_time: time


def build_analyst(cfg: Any, client: Any | None = None, news: NewsProvider | None = None) -> AnalystStack:
    ac = AnalystConfig.from_config(cfg)
    if client is None and ac.enabled:
        client = AnthropicClient(cfg.secrets.anthropic_api_key, float(cfg.get("analyst.request_timeout_seconds", 60)))
    audit = AuditLog(cfg.path("paths.analyst_audit_log"))
    if news is None:
        src = cfg.get("analyst.news_source", "fixture")
        if src == "polygon":
            from adesk.analyst.news import PolygonNewsProvider
            from adesk.data.polygon import PolygonHTTP

            news = PolygonNewsProvider(PolygonHTTP(cfg.secrets.polygon_api_key))
        else:
            path = cfg.root / cfg.get("analyst.news_fixture", "config/news_fixture.json")
            if path.exists():
                news = FixtureNewsProvider.load(path)
            else:
                log.warning("news fixture not found; analyst will see no qualitative material", extra={"ctx": {"path": path}})
                news = FixtureNewsProvider([])
    hh, mm = str(ac.news_cutoff_time).split(":")
    return AnalystStack(LLMAnalyst(ac, client, AnalystCache(cfg.path("paths.analyst_cache")), audit), PointInTimeGuard(news), audit,
                        AttributionStore(cfg.path("paths.analyst_attribution_db")), time(int(hh), int(mm)))
