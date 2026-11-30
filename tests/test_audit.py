from __future__ import annotations

import json
from datetime import datetime, timezone

import adesk.audit as audit_mod
from adesk.audit import AuditLog, AuditRecord
from adesk.schemas import StructureType


def _record(i: int) -> AuditRecord:
    return AuditRecord(
        recommendation_id=f"r{i}", symbol="SPY", sleeve="income",
        structure={"type": StructureType.PUT_CREDIT_SPREAD, "legs": ({"k": 500},)},
        regime={"label": "bull_quiet", "confidence": 0.8, "probabilities": {"bull_quiet": 0.8}},
        features={"iv_rank": 42.0}, quant_score=0.7,
        llm_input={"prompt": "..."}, llm_output={"decision": "pass"},
        risk_verdict={"approved": True}, final_status="recommended",
        extra={"at": datetime(2026, 11, 30, tzinfo=timezone.utc)},
    )


def test_append_only_and_never_overwrites(tmp_path):
    path = tmp_path / "audit" / "recs.jsonl"
    AuditLog(path).append(_record(1))
    # a brand-new instance on the same path must append, not truncate
    log2 = AuditLog(path)
    log2.append(_record(2))
    log2.append({"free": "form"}, kind="note")
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["schema_version"] == audit_mod.SCHEMA_VERSION
    assert first["record"]["recommendation_id"] == "r1"
    assert first["record"]["structure"]["type"] == "put_credit_spread"
    assert [r["kind"] for r in log2] == ["recommendation", "recommendation", "note"]
    assert log2.count() == 3


def test_full_snapshot_fields_present(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.append(_record(1))
    rec = next(log.read())["record"]
    for key in ("regime", "features", "quant_score", "llm_input", "llm_output", "risk_verdict"):
        assert key in rec


def test_no_destructive_api():
    for name in ("truncate", "clear", "delete", "rewrite", "overwrite", "remove"):
        assert not hasattr(AuditLog, name)
