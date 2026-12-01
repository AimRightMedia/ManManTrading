"""Option structure engine (Sleeves 1 and 2). Produces proposed trades, NEVER orders.

``OptionsEngine.propose_structure(underlying, bars, chain, regime, regime_probs, iv_rank)``
is the single entry point. It returns a list of :class:`OptionRecommendation`
(a regime may call for one structure per sleeve, e.g. bull = income put
credit spread + asymmetric call debit spread); an empty list means flat.

Path for each configured entry of the regime (settings: options.regime_structures):
  1. regime gate: top-regime probability below the floor -> nothing; conviction
     = sum of P(r) over regimes that call for this structure, scaled when the
     regime is uncertain. Blending decides WHETHER and HOW MUCH, never strikes.
  2. IV-rank gate: credit structures need IV rank >= income.min_iv_rank (40);
     below it (or unknown) the credit structure is suppressed and the entry's
     debit alternative is used instead -- the substitution is logged. Debit
     structures are refused above asymmetric.max_iv_rank.
  3. strike/expiration selection by target delta and DTE (tradeable rows only)
  4. HARD RULES, each with its own reason code (adesk.structures.rules):
     DTE floor (module constant, 14 days, every leg), leg spread, leg OI,
     defined risk (finite max loss), credit/debit sign, credit-to-width
     (credit structures), reward-to-risk (debit structures), earnings.
     A failed entry falls through to its configured alternatives.
  5. exit plan attached at construction; audit of every proposal and rejection.

``evaluate_open_structure(position, chain, as_of)`` manages open structures:
hold / close_profit / close_stop / close_dte_floor / close_time / roll /
close_thesis / review.
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

import pandas as pd

from adesk.audit import AuditLog, AuditRecord
from adesk.data import calendar as mcal
from adesk.greeks.chain import enrich_chain
from adesk.greeks.structure_math import Leg
from adesk.logging_setup import get_logger
from adesk.structures import rules as R
from adesk.structures.library import (
    CREDIT_STRUCTURES, DEBIT_STRUCTURES, STRUCTURE_NAMES, ProposedStructure, SelectionError, StructureContext, build_structure,
)

log = get_logger(__name__)

DEFAULT_REGIME_STRUCTURES: dict[str, list[dict[str, Any]]] = {
    "range": [{"structure": "iron_condor", "sleeve": "income", "target_delta": 0.18, "target_dte": 35,
               "alternatives": ["put_credit_spread"], "debit_alternative": "diagonal"}],
    "bull": [{"structure": "put_credit_spread", "sleeve": "income", "target_delta": 0.18, "target_dte": 35, "debit_alternative": "call_debit_spread"},
             {"structure": "call_debit_spread", "sleeve": "asymmetric", "long_delta": 0.40, "short_delta": 0.15, "target_dte": 60}],
    "euphoria": [{"structure": "call_debit_spread", "sleeve": "asymmetric", "long_delta": 0.40, "short_delta": 0.15, "target_dte": 60, "size_multiplier": 0.5}],
    "bear": [{"structure": "call_credit_spread", "sleeve": "income", "target_delta": 0.18, "target_dte": 35, "debit_alternative": "put_debit_spread"}],
    "crash": [{"structure": "defensive", "sleeve": "asymmetric", "long_delta": 0.40, "short_delta": 0.15, "target_dte": 45}],
}


@dataclass(frozen=True)
class SleeveParams:
    dte_min: int
    dte_max: int
    profit_target_pct: float
    stop_value: float              # income: loss multiple of credit; asymmetric: % of debit lost
    time_exit_dte: int
    min_credit_pct_of_width: float = 25.0
    min_reward_to_risk: float = 2.5
    wing_width_dollars: float = 5.0
    max_wing_width_dollars: float = 10.0


@dataclass(frozen=True)
class OptionsConfig:
    regime_structures: Mapping[str, list[Mapping[str, Any]]] = field(default_factory=lambda: DEFAULT_REGIME_STRUCTURES)
    income: SleeveParams = SleeveParams(30, 45, 50.0, 2.0, 21)
    asymmetric: SleeveParams = SleeveParams(45, 90, 50.0, 50.0, 21)
    iv_rank_sell_min: float = 40.0
    iv_rank_buy_max: float = 50.0          # debit structures refused above this
    iv_rank_buy_preferred_max: float = 30.0
    confidence_threshold: float = 0.5
    confidence_floor: float = 0.35
    min_conviction: float = 0.25
    leg_rules: R.LegRules = R.LegRules()
    earnings_mode: str = "avoid"            # avoid | after
    csp_enabled: bool = False
    csp_allow_list: tuple[str, ...] = ()
    etfs: tuple[str, ...] = ("SPY", "QQQ", "IWM", "DIA")
    r: float = 0.04
    dividend_yields: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for regime, entries in self.regime_structures.items():
            for e in entries:
                for n in [e["structure"], *e.get("alternatives", []), *([e["debit_alternative"]] if e.get("debit_alternative") else [])]:
                    if n not in STRUCTURE_NAMES:
                        raise ValueError(f"unknown structure {n!r} in options.regime_structures.{regime}")
                if e.get("sleeve") not in ("income", "asymmetric"):
                    raise ValueError(f"options.regime_structures.{regime}: sleeve must be income or asymmetric")
        if self.earnings_mode not in ("avoid", "after"):
            raise ValueError("options.earnings_mode must be avoid or after")

    @classmethod
    def from_config(cls, cfg: Any) -> OptionsConfig:
        o, inc, asy, u = cfg.section("options"), cfg.section("income"), cfg.section("asymmetric"), cfg.section("universe")
        income = SleeveParams(int(inc["dte_min"]), int(inc["dte_max"]), float(inc["profit_target_pct_of_max_credit"]), float(inc["stop_loss_multiple_of_credit"]),
                              int(inc["time_exit_dte"]), float(inc["min_credit_pct_of_width"]), wing_width_dollars=float(inc.get("wing_width_dollars", 5)),
                              max_wing_width_dollars=float(inc.get("max_wing_width_dollars", 10)))
        asym = SleeveParams(int(asy["dte_min"]), int(asy["dte_max"]), float(asy["profit_target_pct_of_max_profit"]), float(asy["stop_loss_pct_of_debit"]),
                            int(asy["time_exit_dte"]), min_reward_to_risk=float(asy["min_reward_to_risk"]))
        from adesk.greeks.rates import dividend_yields_from_settings, rate_source_from_settings

        pricing = cfg.section("pricing")
        dy = dividend_yields_from_settings(pricing)
        csp = o.get("cash_secured_puts", {})
        return cls(
            regime_structures=o.get("regime_structures", DEFAULT_REGIME_STRUCTURES), income=income, asymmetric=asym,
            iv_rank_sell_min=float(inc.get("min_iv_rank", 40)), iv_rank_buy_max=float(asy.get("max_iv_rank", 50)),
            iv_rank_buy_preferred_max=float(o.get("iv_rank_buy_preferred_max", 30)),
            confidence_threshold=float(o.get("confidence_threshold", 0.5)), confidence_floor=float(o.get("confidence_floor", 0.35)),
            min_conviction=float(o.get("min_conviction", 0.25)),
            leg_rules=R.LegRules(float(u.get("max_bid_ask_spread_pct_of_mid", 10)), int(u.get("min_option_open_interest", 500)), float(u.get("min_option_volume_proxy", 100))),
            earnings_mode=o.get("earnings_mode", "avoid"), csp_enabled=bool(csp.get("enabled", False)), csp_allow_list=tuple(csp.get("allow_list", ())),
            etfs=tuple(s for s, sec in (u.get("sectors") or {}).items() if sec == "etf") or ("SPY", "QQQ", "IWM", "DIA"),
            r=rate_source_from_settings(pricing).rate(0.1), dividend_yields={**dy.yields, "__default__": dy.default},
        )


@dataclass(frozen=True)
class OptionRecommendation:
    recommendation_id: str
    underlying: str
    as_of: date
    structure: str
    sleeve: str
    legs: list[dict[str, Any]]
    economics: dict[str, Any]
    net_greeks: dict[str, float]
    prob_profit: float
    conviction: float
    size_multiplier: float
    credit_to_width: float | None
    exit_plan: R.ExitPlan
    iv_rank: float | None
    regime: str
    regime_probs: dict[str, float]
    flags: tuple[str, ...]
    substitutions: tuple[str, ...]
    diagnostics: dict[str, Any]

    def summary(self) -> str:
        e = self.economics
        legs = " / ".join(f"{'+' if l['quantity'] > 0 else '-'}{abs(l['quantity'])} {l['right'][0].upper()}{l['strike']:g} {l['expiration']}" for l in self.legs)
        amt = e["net_credit"] if e["kind"] == "credit" else e["net_debit"]
        return (f"{self.underlying} {self.structure} [{self.sleeve}] {legs} | {e['kind']} ${amt:.2f} max loss ${e['max_loss']:.2f} "
                f"max profit ${e['max_profit']:.2f} R:R {e['reward_to_risk']:.2f} POP {self.prob_profit:.1%} conviction {self.conviction:.2f}")


@dataclass(frozen=True)
class OptionRejection:
    underlying: str
    as_of: date
    structure: str | None
    sleeve: str | None
    codes: tuple[str, ...]
    reasons: tuple[str, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {k: _plain(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, str):
        try:
            return x.item()
        except (ValueError, AttributeError):
            return x
    return x


class OptionsEngine:
    def __init__(self, config: OptionsConfig = OptionsConfig(), audit: AuditLog | None = None) -> None:
        self.config = config
        self.audit = audit
        self.rejections: list[OptionRejection] = []
        self.substitutions: list[str] = []

    # ------------------------------------------------------------------
    def structures_for(self, regime: str) -> list[Mapping[str, Any]]:
        return list(self.config.regime_structures.get(regime, []))

    def support(self, structure: str, probs: Mapping[str, float]) -> float:
        """sum of P(regime) over regimes whose configuration includes ``structure``."""
        tot = 0.0
        for regime, p in probs.items():
            names = set()
            for e in self.config.regime_structures.get(regime, []):
                names |= {e["structure"], *e.get("alternatives", []), *([e["debit_alternative"]] if e.get("debit_alternative") else [])}
            if structure in names:
                tot += float(p)
        return tot

    def _sleeve(self, name: str) -> SleeveParams:
        return getattr(self.config, name)

    def _params(self, entry: Mapping[str, Any], name: str, sleeve: str) -> tuple[dict[str, Any], int, int, int]:
        sp = self._sleeve(sleeve)
        p = dict(entry)
        if sleeve == "income":
            p.setdefault("wing_width_dollars", sp.wing_width_dollars)
            p.setdefault("max_wing_width_dollars", sp.max_wing_width_dollars)
        else:
            p.setdefault("long_delta", 0.40)
            p.setdefault("short_delta", 0.15)
        return p, int(p.get("target_dte", (sp.dte_min + sp.dte_max) // 2)), int(p.get("dte_min", sp.dte_min)), int(p.get("dte_max", sp.dte_max))

    # ------------------------------------------------------------------
    def propose_structure(
        self,
        underlying: str,
        bars: pd.DataFrame | None,
        chain: pd.DataFrame,
        regime: str,
        regime_probs: Mapping[str, float],
        iv_rank: float | None,
        as_of: date | None = None,
        spot: float | None = None,
        days_to_earnings: int | None = None,
        valuation_time: datetime | None = None,
    ) -> list[OptionRecommendation]:
        """The single entry point. Returns proposals (possibly empty = flat); rejections are logged and audited."""
        cfg = self.config
        underlying = underlying.upper()
        as_of = as_of or (pd.Timestamp(chain["as_of"].iloc[0]).date() if "as_of" in chain and len(chain) else bars.index[-1].date())
        if spot is None:
            spot = float(chain["underlying_price"].dropna().iloc[0]) if "underlying_price" in chain and chain["underlying_price"].notna().any() else float(bars["close"].iloc[-1])
        q = float(cfg.dividend_yields.get(underlying, cfg.dividend_yields.get("__default__", 0.0)))
        if "iv_ok" not in chain:
            val = valuation_time or (mcal.snapshot_time(as_of) if as_of < datetime.now(mcal.MARKET_TZ).date() else datetime.now(mcal.MARKET_TZ))
            chain = enrich_chain(chain, spot, cfg.r, q, valuation_time=val)
        probs = {k: float(v) for k, v in regime_probs.items()}
        ivr = None if iv_rank is None or (isinstance(iv_rank, float) and math.isnan(iv_rank)) else float(iv_rank)
        base = {"regime": regime, "regime_probs": probs, "iv_rank": ivr, "spot": spot, "days_to_earnings": days_to_earnings}

        max_p = max(probs.values()) if probs else 0.0
        if max_p < cfg.confidence_floor:
            self._reject(underlying, as_of, None, None, [(R.R_REGIME, f"top regime probability {max_p:.2f} < floor {cfg.confidence_floor:g}: no proposal")], base)
            return []
        entries = self.structures_for(regime)
        if not entries:
            self._reject(underlying, as_of, None, None, [(R.R_REGIME, f"regime {regime} is configured flat")], base)
            return []
        scale = min(1.0, max_p / cfg.confidence_threshold)
        out: list[OptionRecommendation] = []
        primaries = {e["structure"] for e in entries}
        for entry in entries:
            rec = self._propose_entry(underlying, chain, entry, regime, probs, ivr, as_of, spot, q, days_to_earnings, scale, base, primaries)
            if rec is not None:
                out.append(rec)
        return out

    def _propose_entry(self, underlying, chain, entry, regime, probs, ivr, as_of, spot, q, dte_earn, scale, base, primaries=frozenset()) -> OptionRecommendation | None:
        cfg = self.config
        sleeve = entry["sleeve"]
        names = [entry["structure"], *entry.get("alternatives", [])]
        subs: list[str] = []
        flags: list[str] = []
        # IV-rank gate on premium direction
        if entry["structure"] in CREDIT_STRUCTURES and (ivr is None or ivr < cfg.iv_rank_sell_min):
            alt = entry.get("debit_alternative")
            why = f"IV rank {'unknown' if ivr is None else f'{ivr:.0f}'} < sell threshold {cfg.iv_rank_sell_min:g}: credit structure suppressed"
            if not alt:
                self._reject(underlying, as_of, entry["structure"], sleeve, [(R.R_IV_GATE, why + "; no debit alternative configured")], base)
                return None
            if alt in primaries:
                self._reject(underlying, as_of, entry["structure"], sleeve, [(R.R_IV_GATE, why + f"; debit alternative {alt} is already proposed by another entry for {regime} (no double exposure)")], base)
                return None
            msg = f"{entry['structure']} -> {alt} ({why})"
            subs.append(msg)
            self.substitutions.append(msg)
            log.info("structure substituted", extra={"ctx": {"underlying": underlying, "from": entry["structure"], "to": alt, "iv_rank": ivr}})
            names, sleeve = [alt], "asymmetric"
            entry = {k: v for k, v in entry.items() if k not in ("target_delta", "target_dte")}
        all_reasons: list[tuple[str, str]] = []
        attempts: list[dict[str, Any]] = []
        for name in names:
            if name in DEBIT_STRUCTURES and ivr is not None and ivr > cfg.iv_rank_buy_max:
                all_reasons.append((R.R_IV_GATE, f"{name}: IV rank {ivr:.0f} > buy maximum {cfg.iv_rank_buy_max:g}: refusing to buy expensive premium"))
                continue
            if name == "cash_secured_put" and not (cfg.csp_enabled and underlying in cfg.csp_allow_list):
                all_reasons.append((R.R_NOT_ALLOWED, f"cash-secured puts disabled or {underlying} not allow-listed"))
                continue
            params, tdte, dmin, dmax = self._params(entry, name, sleeve)
            ctx = StructureContext(as_of, underlying, spot, cfg.r, q, tdte, dmin, dmax, params)
            try:
                ps = build_structure(name, params).propose(None, chain, ctx)
            except SelectionError as exc:
                all_reasons.append((R.R_SELECTION, f"{name}: {exc}"))
                continue
            violations, vflags = self.check_rules(ps, sleeve, as_of, underlying, dte_earn)
            if violations:
                all_reasons += [(v.code, f"{name}: {v.message}") for v in violations]
                attempts.append({**self._describe(ps, as_of), "violations": [dataclasses.asdict(v) for v in violations]})
                continue
            flags += vflags
            if ivr is not None and name in DEBIT_STRUCTURES and ivr > cfg.iv_rank_buy_preferred_max:
                flags.append(f"debit_in_neutral_iv_rank_{ivr:.0f}")
            conviction = self.support(name, probs) * scale
            if conviction < cfg.min_conviction:
                all_reasons.append((R.R_REGIME, f"{name}: conviction {conviction:.2f} < min {cfg.min_conviction:g}"))
                continue
            if scale < 1:
                flags.append(f"regime_uncertain_scaled_{scale:.2f}")
            rec = self._recommendation(ps, underlying, as_of, sleeve, conviction, float(entry.get("size_multiplier", 1.0)), ivr, regime, probs, flags, subs)
            self._audit(rec, base)
            return rec
        # one audited rejection per failed entry, listing every attempted structure and why it failed
        self._reject(underlying, as_of, names[0], sleeve, all_reasons, {**base, "attempts": attempts, "substitutions": subs})
        return None

    # ------------------------------------------------------------------
    def check_rules(self, ps: ProposedStructure, sleeve: str, as_of: date, underlying: str, days_to_earnings: int | None) -> tuple[list[R.Violation], list[str]]:
        cfg = self.config
        v: list[R.Violation] = []
        dtes = ps.dtes(as_of)
        v += R.check_dte_floor(dtes)                                   # hardcoded, every leg
        v += R.check_leg_liquidity(ps.rows, cfg.leg_rules)
        e = ps.economics
        if not (e.defined_risk and math.isfinite(e.max_loss) and e.max_loss > 0):
            v.append(R.Violation(R.R_UNDEFINED_RISK, f"max loss {e.max_loss} is not finite: undefined-risk structures are never proposed"))
        if ps.name in CREDIT_STRUCTURES and e.kind != "credit":
            v.append(R.Violation(R.R_NET_SIGN, f"{ps.name} priced as a net {e.kind}"))
        if ps.name in DEBIT_STRUCTURES and e.kind != "debit":
            v.append(R.Violation(R.R_NET_SIGN, f"{ps.name} priced as a net {e.kind}"))
        sp = self._sleeve(sleeve)
        if ps.name in CREDIT_STRUCTURES and ps.width:
            cw = ps.credit_to_width
            if cw is None or cw * 100 < sp.min_credit_pct_of_width:
                v.append(R.Violation(R.R_CREDIT_WIDTH, f"credit {e.net_credit / 100:.2f} is {0 if cw is None else cw * 100:.1f}% of the {ps.width:g} width < min {sp.min_credit_pct_of_width:g}%"))
        if ps.name in DEBIT_STRUCTURES and e.reward_to_risk < self.config.asymmetric.min_reward_to_risk:
            est = " (model estimate)" if ps.diagnostics.get("estimated") else ""
            v.append(R.Violation(R.R_DEBIT_RR, f"reward:risk {e.reward_to_risk:.2f}{est} < min {self.config.asymmetric.min_reward_to_risk:g}"))
        ev, flags = R.check_earnings(cfg.earnings_mode, days_to_earnings, max(dtes), underlying not in cfg.etfs)
        v += ev
        return v, flags

    # ------------------------------------------------------------------
    def exit_plan(self, ps: ProposedStructure, sleeve: str) -> R.ExitPlan:
        e = ps.economics
        if e.kind == "credit":
            sp = self.config.income
            return R.credit_exit_plan(e.net_credit / 100, ps.width or e.max_loss / 100 + e.net_credit / 100, sp.profit_target_pct, sp.stop_value, sp.time_exit_dte)
        sp = self.config.asymmetric
        return R.debit_exit_plan(e.net_debit / 100, e.max_profit / 100, sp.profit_target_pct, sp.stop_value, sp.time_exit_dte,
                                 short_leg_governs=ps.name == "diagonal", short_time_exit=self.config.income.time_exit_dte)

    def _describe(self, ps: ProposedStructure, as_of: date) -> dict[str, Any]:
        return {"structure": ps.name, "legs": _plain(ps.rows), "economics": _plain(ps.economics), "width": ps.width,
                "credit_to_width": ps.credit_to_width, "dtes": ps.dtes(as_of), "diagnostics": _plain(ps.diagnostics)}

    def _recommendation(self, ps, underlying, as_of, sleeve, conviction, size_mult, ivr, regime, probs, flags, subs) -> OptionRecommendation:
        e = ps.economics
        return OptionRecommendation(
            recommendation_id=uuid.uuid4().hex, underlying=underlying, as_of=as_of, structure=ps.name, sleeve=sleeve,
            legs=_plain(ps.rows), economics=_plain(e), net_greeks=dict(e.net_greeks), prob_profit=float(e.prob_profit),
            conviction=round(conviction, 6), size_multiplier=round(conviction * size_mult, 6), credit_to_width=ps.credit_to_width,
            exit_plan=self.exit_plan(ps, sleeve), iv_rank=ivr, regime=regime, regime_probs=probs, flags=tuple(dict.fromkeys(flags)),
            substitutions=tuple(subs), diagnostics={**_plain(ps.diagnostics), "width": ps.width, "dtes": ps.dtes(as_of)},
        )

    def _reject(self, underlying, as_of, structure, sleeve, reasons, snapshot) -> None:
        rej = OptionRejection(underlying, as_of, structure, sleeve, tuple(c for c, _ in reasons), tuple(m for _, m in reasons), _plain(snapshot))
        self.rejections.append(rej)
        log.info("option structure rejected", extra={"ctx": {"underlying": underlying, "structure": structure, "codes": ",".join(rej.codes), "reason": "; ".join(rej.reasons)[:300]}})
        if self.audit is not None:
            self.audit.append(AuditRecord(
                recommendation_id=f"rej-{uuid.uuid4().hex}", symbol=underlying, sleeve=sleeve or "options", structure={"structure": structure},
                regime={"label": snapshot.get("regime"), "probabilities": snapshot.get("regime_probs")}, features={"iv_rank": snapshot.get("iv_rank")},
                quant_score=None, llm_input=None, llm_output=None, risk_verdict={}, final_status="rejected:" + ",".join(rej.codes),
                extra={"reasons": list(rej.reasons), "snapshot": _plain(snapshot), "as_of": as_of},
            ))

    def _audit(self, rec: OptionRecommendation, snapshot: dict[str, Any]) -> None:
        log.info("option structure proposed", extra={"ctx": {"underlying": rec.underlying, "structure": rec.structure, "sleeve": rec.sleeve,
                                                               "max_loss": round(rec.economics["max_loss"], 2), "pop": round(rec.prob_profit, 3)}})
        if self.audit is not None:
            self.audit.append(AuditRecord(
                recommendation_id=rec.recommendation_id, symbol=rec.underlying, sleeve=rec.sleeve,
                structure={"structure": rec.structure, "legs": rec.legs, "economics": rec.economics, "exit_plan": _plain(rec.exit_plan)},
                regime={"label": rec.regime, "probabilities": rec.regime_probs}, features={"iv_rank": rec.iv_rank},
                quant_score=rec.conviction, llm_input=None, llm_output=None, risk_verdict={}, final_status="recommended",
                extra={"recommendation": _plain(rec), "snapshot": _plain(snapshot)},
            ))


# --------------------------------------------------------------------------
# management of open structures
# --------------------------------------------------------------------------
@dataclass
class OpenStructure:
    recommendation_id: str
    underlying: str
    structure: str
    sleeve: str
    legs: list[Leg]                      # premium = entry fill per share
    entry_date: date
    exit_plan: R.ExitPlan
    regime_at_entry: str = ""

    @property
    def entry_net(self) -> float:
        """Per share: credit received (>0) for credit structures, debit paid (>0) for debit."""
        net = sum(l.quantity * l.premium for l in self.legs)      # >0 debit paid, <0 credit received
        return -net if self.exit_plan.kind == "credit" else net

    @classmethod
    def from_recommendation(cls, rec: OptionRecommendation, entry_date: date | None = None) -> OpenStructure:
        legs = [Leg(l["right"], float(l["strike"]), int(l["quantity"]), float(l["mid"]), l["expiration"], l.get("iv"), symbol=l.get("symbol")) for l in rec.legs]
        return cls(rec.recommendation_id, rec.underlying, rec.structure, rec.sleeve, legs, entry_date or rec.as_of, rec.exit_plan, rec.regime)


@dataclass(frozen=True)
class OptionManagement:
    recommendation_id: str
    underlying: str
    as_of: date
    action: str            # hold | close_profit | close_stop | close_dte_floor | close_time | roll | close_thesis | review
    severity: str          # info | warning | critical
    reason: str
    mark: float            # per share: cost to close (credit) / value (debit), at mids
    pnl: float             # $ per unit
    pct_of_max_profit: float
    min_dte: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _quote(chain: pd.DataFrame, leg: Leg) -> pd.Series | None:
    exp = pd.to_datetime(chain["expiration"]).dt.date
    m = chain[(chain["right"] == leg.right) & (chain["strike"] == leg.strike) & (exp == leg.expiration)]
    return None if m.empty else m.iloc[0]


def evaluate_open_structure(position: OpenStructure, current_chain: pd.DataFrame, as_of: date, current_regime: str | None = None,
                            engine: OptionsEngine | None = None) -> OptionManagement:
    """Management recommendation for an open structure. Evaluate EVERY cycle."""
    plan = position.exit_plan
    marks = {}
    for leg in position.legs:
        row = _quote(current_chain, leg)
        mid = None if row is None else row.get("mid")
        if mid is None or not (isinstance(mid, float) and math.isfinite(mid)) and not isinstance(mid, int):
            return OptionManagement(position.recommendation_id, position.underlying, as_of, "review", "critical",
                                    f"cannot price leg {leg.right} {leg.strike:g} {leg.expiration}: no quote -- review manually before expiry", math.nan, math.nan, math.nan,
                                    min((l.expiration - as_of).days for l in position.legs))
        marks[id(leg)] = float(mid)
    value = sum(l.quantity * marks[id(l)] for l in position.legs)          # long-minus-short value per share
    dtes = [(l.expiration - as_of).days for l in position.legs]
    short_dtes = [(l.expiration - as_of).days for l in position.legs if l.quantity < 0] or dtes
    min_dte = min(dtes)
    entry = position.entry_net
    if plan.kind == "credit":
        mark = -value                                                          # cost to close
        pnl = (entry - mark) * 100
    else:
        mark = value
        pnl = (mark - entry) * 100
    pct = pnl / (entry * 100) if plan.kind == "credit" and entry > 0 else math.nan
    diag = {"leg_marks": {f"{l.right[0]}{l.strike:g}@{l.expiration}": marks[id(l)] for l in position.legs}, "dtes": dtes, "entry_net": entry}

    def out(action, severity, reason):
        return OptionManagement(position.recommendation_id, position.underlying, as_of, action, severity, reason, mark, pnl, pct, min_dte, diag)

    if min_dte <= R.MANAGE_DTE_FLOOR:
        if position.sleeve == "income":
            return out("close_dte_floor", "critical", f"RULE MISSED: Sleeve 1 position at {min_dte} DTE <= {R.MANAGE_DTE_FLOOR}; the {plan.time_exit_dte}-DTE time exit should have closed it. Close now.")
        return out("close_dte_floor", "warning", f"{min_dte} DTE <= management floor {R.MANAGE_DTE_FLOOR}: close (or roll the short leg) now")
    if plan.kind == "credit":
        if mark >= plan.stop_value:
            return out("close_stop", "warning", f"cost to close {mark:.2f} >= stop {plan.stop_value:.2f}")
        if mark <= plan.profit_target_value:
            return out("close_profit", "info", f"cost to close {mark:.2f} <= target {plan.profit_target_value:.2f} ({pct:.0%} of max profit captured)")
        if min_dte <= plan.time_exit_dte:
            regime_ok = current_regime is None or engine is None or engine.support(position.structure, {current_regime: 1.0}) > 0
            if pnl > 0 and regime_ok:
                return out("roll", "warning", f"{min_dte} DTE <= {plan.time_exit_dte}-DTE time exit (short gamma): close and re-open in the next cycle (profitable, regime still supports it)")
            return out("close_time", "warning", f"{min_dte} DTE <= {plan.time_exit_dte}-DTE time exit (short gamma): close")
    else:
        if mark <= plan.stop_value:
            return out("close_stop", "warning", f"value {mark:.2f} <= stop {plan.stop_value:.2f}")
        if mark >= plan.profit_target_value:
            return out("close_profit", "info", f"value {mark:.2f} >= profit target {plan.profit_target_value:.2f}")
        governing = min(short_dtes) if plan.time_exit_leg == "short" else min_dte
        if governing <= plan.time_exit_dte:
            if plan.time_exit_leg == "short":
                return out("roll", "warning", f"short leg at {governing} DTE <= {plan.time_exit_dte}: roll (or close) the short leg -- short premium near expiry")
            return out("close_time", "warning", f"{governing} DTE <= time exit {plan.time_exit_dte}")
        if current_regime is not None and engine is not None and engine.support(position.structure, {current_regime: 1.0}) == 0:
            return out("close_thesis", "warning", f"thesis invalidated: regime is now {current_regime}, which does not call for {position.structure}")
    return out("hold", "info", f"hold: mark {mark:.2f}, P&L ${pnl:.2f}, {min_dte} DTE")
