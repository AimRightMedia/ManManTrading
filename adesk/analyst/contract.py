"""Contract enforcement: the analyst may veto or downgrade. Nothing else. Enforced here, in code.

``apply_analysis(candidate, analysis)``:
    * the analysis must reference exactly this candidate (candidate_id, symbol)
    * it may contain ONLY the analyst fields (no strikes, expirations, sizes,
      prices, conviction, symbols lists...); anything else is a violation
    * conviction_multiplier must be a number in [0, 1]
    * final conviction = quant conviction x clamp(multiplier, 0, 1), and is
      ASSERTED never to exceed the quant conviction
    * the trade snapshot is copied from the CANDIDATE, never from the
      analysis, and asserted unchanged
    * a veto drops the candidate (reason logged) if the analyst's confidence
      reaches veto_min_confidence; a low-confidence veto becomes a downgrade

Violations are never silently accepted: each is logged (and audited) as a
contract violation and the configured policy applies -- ``quant_only``
(ignore the analysis; the candidate proceeds at its quant conviction) or
``veto`` (drop the candidate).

``review_candidates`` runs the whole layer for a batch and guarantees the
output is a subset of the input (no origination). With
``analyst.enabled: false`` it is an exact pass-through.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from adesk.analyst.analyst import OUTPUT_FIELDS, AnalysisResult, AnalystConfig, AnalystOutput, LLMAnalyst
from adesk.analyst.context import AnalystCandidate, AnalystContext
from adesk.audit import AuditLog
from adesk.logging_setup import get_logger

log = get_logger(__name__)


class ContractViolation(Exception):
    def __init__(self, code: str, detail: str) -> None:
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class Decision:
    candidate_id: str
    symbol: str
    status: str               # kept | downgraded | vetoed | veto_overruled_low_confidence | violation_quant_only |
                              # violation_vetoed | error_vetoed | error_passed | budget_vetoed | budget_passed |
                              # unreviewed_dropped | unreviewed_passed | disabled_passthrough
    included: bool
    quant_conviction: float
    final_conviction: float
    multiplier: float
    veto: bool
    veto_reason: str | None
    thesis: str | None
    key_risks: tuple[str, ...]
    trade: dict[str, Any]
    violations: tuple[str, ...] = ()
    analysis_status: str = ""
    cost_usd: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _as_mapping(analysis: AnalystOutput | Mapping[str, Any]) -> dict[str, Any]:
    return analysis.to_dict() if isinstance(analysis, AnalystOutput) else dict(analysis)


def check_contract(candidate: AnalystCandidate, analysis: AnalystOutput | Mapping[str, Any]) -> list[ContractViolation]:
    a = _as_mapping(analysis)
    v: list[ContractViolation] = []
    extra = sorted(set(a) - set(OUTPUT_FIELDS))
    for k in extra:
        v.append(ContractViolation("forbidden_field", f"analysis tried to set {k!r} = {a[k]!r}; the analyst may not change trade terms, sizing or conviction directly"))
    if a.get("candidate_id") != candidate.candidate_id or a.get("symbol") != candidate.symbol:
        v.append(ContractViolation("unknown_symbol", f"analysis refers to {a.get('symbol')!r}/{a.get('candidate_id')!r}, not the candidate {candidate.symbol!r}/{candidate.candidate_id!r}"))
    m = a.get("conviction_multiplier")
    if not (isinstance(m, (int, float)) and not isinstance(m, bool) and math.isfinite(m)):
        v.append(ContractViolation("multiplier_invalid", f"conviction_multiplier {m!r} is not a number"))
    elif m > 1.0:
        v.append(ContractViolation("multiplier_above_one", f"conviction_multiplier {m} > 1.0 would RAISE conviction above the quant score"))
    elif m < 0.0:
        v.append(ContractViolation("multiplier_negative", f"conviction_multiplier {m} < 0"))
    if not isinstance(a.get("veto"), bool):
        v.append(ContractViolation("veto_invalid", f"veto {a.get('veto')!r} is not a boolean"))
    return v


def apply_analysis(candidate: AnalystCandidate, analysis: AnalystOutput | Mapping[str, Any] | None, config: AnalystConfig = AnalystConfig(),
                   audit: AuditLog | None = None, result: AnalysisResult | None = None) -> Decision:
    """Final candidate after the analyst. The only function allowed to combine quant and analyst outputs."""
    trade = copy.deepcopy(candidate.trade)
    q = float(candidate.quant_conviction)
    status_in = result.status if result else ("ok" if analysis is not None else "error")
    cost = result.cost_usd if result else 0.0
    base = dict(candidate_id=candidate.candidate_id, symbol=candidate.symbol, quant_conviction=q, trade=trade, analysis_status=status_in, cost_usd=cost)

    if analysis is None:
        reason = (result.error if result else None) or "no analysis"
        if status_in == "budget_exhausted":
            veto = config.on_budget_exhausted == "veto_remaining"
            st = "budget_vetoed" if veto else "budget_passed"
        else:
            veto = config.on_error == "veto"
            st = "error_vetoed" if veto else "error_passed"
        return _finish(Decision(status=st, included=not veto, final_conviction=0.0 if veto else q, multiplier=0.0 if veto else 1.0, veto=veto,
                                veto_reason=f"analyst unavailable ({reason}); policy: {'drop' if veto else 'pass at quant conviction'}" if veto else None,
                                thesis=None, key_risks=(), **base), candidate)

    violations = check_contract(candidate, analysis)
    if violations:
        for cv in violations:
            log.error("ANALYST CONTRACT VIOLATION", extra={"ctx": {"symbol": candidate.symbol, "code": cv.code, "detail": cv.detail}})
            if audit is not None:
                audit.append({"event": "contract_violation", "candidate_id": candidate.candidate_id, "symbol": candidate.symbol, "code": cv.code,
                              "detail": cv.detail, "analysis": _as_mapping(analysis)}, kind="contract_violation")
        veto = config.on_contract_violation == "veto"
        return _finish(Decision(status="violation_vetoed" if veto else "violation_quant_only", included=not veto, final_conviction=0.0 if veto else q,
                                multiplier=0.0 if veto else 1.0, veto=veto, veto_reason="analyst contract violation" if veto else None, thesis=None, key_risks=(),
                                violations=tuple(f"{cv.code}: {cv.detail}" for cv in violations), **base), candidate)

    a = _as_mapping(analysis)
    m = min(max(float(a["conviction_multiplier"]), 0.0), 1.0)
    final = q * m
    if a["veto"] and float(a.get("confidence", 0.0)) >= config.veto_min_confidence:
        log.info("analyst veto", extra={"ctx": {"symbol": candidate.symbol, "reason": a.get("veto_reason")}})
        dec = Decision(status="vetoed", included=False, final_conviction=0.0, multiplier=m, veto=True, veto_reason=a.get("veto_reason"),
                       thesis=a.get("thesis"), key_risks=tuple(a.get("key_risks", ())), **base)
    else:
        st = "veto_overruled_low_confidence" if a["veto"] else ("downgraded" if m < 1.0 else "kept")
        dec = Decision(status=st, included=True, final_conviction=final, multiplier=m, veto=False,
                       veto_reason=(f"low-confidence veto ({a.get('confidence')} < {config.veto_min_confidence}) treated as downgrade: {a.get('veto_reason')}" if a["veto"] else None),
                       thesis=a.get("thesis"), key_risks=tuple(a.get("key_risks", ())), **base)
    return _finish(dec, candidate)


def _finish(dec: Decision, candidate: AnalystCandidate) -> Decision:
    # hard invariants -- if any of these fire, it is a bug in this module, not in the analyst
    assert dec.final_conviction <= candidate.quant_conviction + 1e-12, "final conviction exceeds quant conviction"
    assert 0.0 <= dec.multiplier <= 1.0
    assert dec.trade == candidate.trade, "trade terms changed"
    assert dec.symbol == candidate.symbol and dec.candidate_id == candidate.candidate_id
    return dec


def apply_analyses(candidates: Iterable[AnalystCandidate], analyses: Mapping[str, AnalystOutput | Mapping[str, Any] | None],
                   config: AnalystConfig = AnalystConfig(), audit: AuditLog | None = None) -> list[Decision]:
    """Batch form: analyses keyed by candidate_id. Analyses for ids not in the input are violations and ignored."""
    cands = list(candidates)
    ids = {c.candidate_id for c in cands}
    for k, a in analyses.items():
        if k not in ids:
            sym = _as_mapping(a).get("symbol") if a is not None else None
            log.error("ANALYST CONTRACT VIOLATION", extra={"ctx": {"code": "originated_candidate", "candidate_id": k, "symbol": sym}})
            if audit is not None:
                audit.append({"event": "contract_violation", "code": "originated_candidate", "candidate_id": k, "symbol": sym,
                              "detail": "analysis for a candidate that was not in the input set; ignored"}, kind="contract_violation")
    out = [apply_analysis(c, analyses.get(c.candidate_id), config, audit) for c in cands]
    assert {d.candidate_id for d in out} <= ids
    return out


def review_candidates(
    candidates: Iterable[AnalystCandidate],
    analyst: LLMAnalyst,
    context_fn: Callable[[AnalystCandidate], AnalystContext],
    audit: AuditLog | None = None,
    attribution: Any | None = None,
) -> list[Decision]:
    """Run the analyst layer on a batch. Only the top_n by quant conviction are reviewed."""
    cfg = analyst.cfg
    cands = list(candidates)
    if not cfg.enabled:
        out = [Decision(c.candidate_id, c.symbol, "disabled_passthrough", True, c.quant_conviction, c.quant_conviction, 1.0, False, None, None, (),
                        copy.deepcopy(c.trade), analysis_status="disabled") for c in cands]
    else:
        analyst.reset_run()
        ranked = sorted(cands, key=lambda c: (-c.quant_conviction, c.candidate_id))
        top = {c.candidate_id for c in ranked[: cfg.top_n]}
        out = []
        for c in cands:
            if c.candidate_id not in top:
                keep = cfg.unreviewed == "pass"
                out.append(Decision(c.candidate_id, c.symbol, "unreviewed_passed" if keep else "unreviewed_dropped", keep, c.quant_conviction,
                                    c.quant_conviction if keep else 0.0, 1.0 if keep else 0.0, not keep,
                                    None if keep else f"outside the analyst's top {cfg.top_n}", None, (), copy.deepcopy(c.trade), analysis_status="unreviewed"))
                continue
            ctx = context_fn(c)
            res = analyst.analyze(ctx)
            out.append(apply_analysis(c, res.output, cfg, audit, res))
    assert {d.candidate_id for d in out} <= {c.candidate_id for c in cands}, "analyst layer originated a candidate"
    assert all(d.final_conviction <= next(c for c in cands if c.candidate_id == d.candidate_id).quant_conviction + 1e-12 for d in out)
    if attribution is not None:
        attribution.record(out, model=cfg.model if cfg.enabled else "disabled")
    return out
