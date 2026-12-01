"""The full optimization study (checkpoints 1-4), shared by `main.py optimize` and scripts/optimize_checkpoints.py."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.backtest import opt_report as OR
from adesk.backtest.optimize import Context, Objective, Optimizer, SearchSpace, estimate_runtime
from adesk.backtest.variants import HORIZON_VARIANTS, S1_VARIANTS, S2_VARIANTS


def objective_from_settings(o: Mapping[str, Any]) -> Objective:
    ob = o.get("objective", {})
    return Objective(float(ob.get("dd_floor", 0.05)), min_trades=int(ob.get("min_trades", 5)))


def run_study(ctx: Context, proxy_close: pd.Series, o: Mapping[str, Any], out: Path, budget: int, variant_budget: int, base_settings: Any,
              settings_target: Path, live_settings_path: Path, synthetic: bool, data_label: str, env_file: Path | None = None,
              environ: Mapping[str, str] | None = None, processes: int = 4, emit: Callable[[str], None] = print,
              run_variants: bool = True, variant_names: list[str] | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    space = SearchSpace.from_settings(o)
    objective = ctx.objective
    res: dict[str, Any] = {"space": space}
    t0 = time.time()
    opt = Optimizer(ctx, space, budget=budget, seed=int(o.get("seed", 7)), processes=processes, log_path=out / "evaluations.jsonl",
                    progress=lambda s: emit("  " + s))

    # ------------------------------------------------------------ CHECK 1
    emit("\n=== Checkpoint 1: objective and search space ===")
    emit(space.describe())
    f0 = ctx.folds[0]
    hand = [space.default(),
            space.default().with_value("income_delta_range", 0.24).with_value("income_delta_trend", 0.24).with_value("profit_target_pct", 65),
            space.default().with_value("atr_stop_scale", 0.85).with_value("regime_confidence", 0.6).with_value("sleeve_allocation", "35/35/30")]
    t = time.time()
    evs = [ctx.run_segments(p, [(f0.is_start, f0.is_end, f0.k)], window="hand") for p in hand]
    per_is = (time.time() - t) / 3
    t = time.time()
    span = ctx.run_segments(space.default(), opt.oos_segments, window="timing")
    per_span = time.time() - t
    for i, (p, e) in enumerate(zip(hand, evs)):
        mm = e.metrics
        emit(f"  hand #{i}: score {mm['score'] if mm['valid'] else 'INVALID'}  CAGR {mm['cagr']:+.2%}  maxDD {mm['max_drawdown']:.2%}  trades {mm['trades']}  "
              f"{mm['reason']}  [{p.label()}]")
    ranked = sorted([(e.metrics["score"], i) for i, e in enumerate(evs) if e.metrics["valid"]], reverse=True)
    emit("  ranking (valid only): " + " > ".join(f"#{i} ({s:.3f})" for s, i in ranked))
    crash = span.curve.copy()                               # the default run with a 25% crash injected: must be INVALID, not ranked
    crash["equity"] = crash["equity"] * np.where(np.arange(len(crash)) >= len(crash) // 2, 0.75, 1.0)
    ce = objective.score(crash, span.trades, span.start_equity)
    emit(f"  drawdown-ceiling case (default run with a 25% crash injected): valid={ce['valid']} score={ce['score']} -- {ce['reason']}")
    est = estimate_runtime(space, budget, len(ctx.folds), per_is, per_span, processes, n_variants=7, variant_budget=variant_budget)
    emit(f"  measured: {per_is:.1f}s per in-sample evaluation, {per_span:.1f}s per full out-of-sample span")
    emit("  estimated runtime: " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in est.items()))

    # ------------------------------------------------------------ CHECK 2
    emit("\n=== Checkpoint 2: nested walk-forward vs fixed defaults vs leaky global ===")
    cands = opt.candidates()
    nested = opt.nested(cands)
    fixed = opt.fixed()
    leaky, leaky_all = opt.leaky_global(cands)
    tab, cmp_ = OR.compare_baselines(nested, fixed, leaky, len(cands))
    res.update(nested=nested, fixed=fixed, leaky=leaky, baselines=tab, compare=cmp_, hand=evs, crash_eval=ce, runtime=est)
    emit(tab.to_string())
    emit(f"\n  per-fold choices:")
    for c in nested.choices:
        emit(f"    fold {c['fold']} {c['oos']}: {c['params'].label()}  (IS score {c['is_score']}, {c['valid']}/{c['of']} valid)")
    emit(f"\n  OVERFIT PREMIUM (leaky - nested): CAGR {cmp_['overfit_premium_cagr']:+.2%}, Sharpe {cmp_['overfit_premium_sharpe']:+.2f}, "
          + (f"objective {cmp_['overfit_premium_score']:+.3f}" if cmp_['overfit_premium_score'] == cmp_['overfit_premium_score']
             else "objective n/a (a side breaches the drawdown ceiling)"))
    emit(f"  leaky global beats nested: {cmp_['leaky_beats_nested']}  (leaky chose: {cmp_['leaky_params']})")
    b = cmp_["nested_vs_fixed_bootstrap"]
    emit(f"  nested - fixed: CAGR {cmp_['nested_minus_fixed_cagr']:+.2%}, Sharpe {cmp_['nested_minus_fixed_sharpe']:+.2f} "
          f"(90% CI [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}], p = {b['p_value']:.2f})")
    d = cmp_["deflated_sharpe_nested"]
    emit(f"  deflated Sharpe of nested OOS ({len(cands)} trials): DSR {d['dsr']:.2f}, PSR {d['psr']:.2f}")
    emit(f"  VERDICT: {cmp_['verdict']}")
    pd.DataFrame({"nested": nested.oos.curve["equity"], "fixed_default": fixed.curve["equity"], "leaky_global": leaky.curve["equity"]}).to_csv(out / "curves.csv")

    # ------------------------------------------------------------ CHECK 3
    if run_variants:
        emit("\n=== Checkpoint 3: horizon and structure variants (each through the nested harness, same budget) ===")
        vc = opt.candidates(variant_budget)
        results = {}
        ref = opt.nested(vc, variant="regime_selected/blended")
        catalog = {"swing": HORIZON_VARIANTS["swing"], "position": HORIZON_VARIANTS["position"], "put_credit_only": S1_VARIANTS["put_credit_only"],
                   "iron_condor_only": S1_VARIANTS["iron_condor_only"], "debit_verticals_only": S2_VARIANTS["debit_verticals_only"],
                   "diagonals_only": S2_VARIANTS["diagonals_only"]}
        for name, fn in catalog.items():
            if variant_names is not None and name not in variant_names:
                continue
            results[name] = opt.nested(vc, base_cfg=fn(ctx.base_cfg), variant=name)
        results["blended / regime-selected (reference)"] = ref
        vt, vreg, vsig = OR.variant_matrix(results)
        res.update(variants=results, variant_table=vt, variant_regimes=vreg, variant_sig=vsig)
        emit(vt.to_string())
        emit("\n  annualized return by regime (regime acted on):")
        emit(vreg.to_string(float_format=lambda x: f"{x:+.1%}"))
        emit("\n  significance vs the best variant (paired moving-block bootstrap of daily returns, identical sessions):")
        emit(vsig.to_string())
        mds = OR.min_detectable_sharpe_diff(len(ref.oos.curve))
        emit(f"\n  with {len(ref.oos.curve)} sessions, the smallest Sharpe difference detectable at ~95% is about {mds:.2f}")
        emit(f"  RECOMMENDATION: {OR.recommend(vt, vsig, 'blended / regime-selected (reference)')}")

    # ------------------------------------------------------------ CHECK 4
    emit("\n=== Checkpoint 4: robustness of the final configuration ===")
    if cmp_.get("prefer_defaults"):
        final = space.default()
        emit(f"  final configuration: DEFAULTS (checkpoint 2 verdict -- nested did not credibly beat them): {final.label()}")
        emit(f"    (the last fold's in-sample pick, NOT adopted: {nested.final_params.label()})")
    else:
        final = nested.final_params
        emit(f"  final configuration (chosen on the most recent in-sample window): {final.label()}")
    stab = pd.DataFrame([c["params"].as_dict() for c in nested.choices])
    emit("  selection stability across folds (share of folds choosing each value):")
    for col in stab:
        emit(f"    {col:<22}" + "  ".join(f"{v}: {n / len(stab):.0%}" for v, n in stab[col].value_counts().items()))
    sens, flags = OR.sensitivity(opt, final)
    emit("\n  sensitivity (each dimension swept, others at the final values; full OOS span -- diagnostic only):")
    for dim, g in sens.groupby("dimension", sort=False):
        cells = "  ".join(f"{'*' if r.chosen else ''}{r.value}: {('%.3f' % r.score) if r.valid else ('%+.3f(DD>ceil)' % r.raw_score)}" for r in g.itertuples())
        emit(f"    {dim:<22}{cells}    -> {flags[dim]}")
    png = OR.plot_sensitivity(sens, flags, out / "sensitivity.png")
    emit(f"  surface plot: {png}")
    final_ev = opt.fixed(final, variant="final") if final != space.default() else fixed
    st = OR.stress(final_ev, proxy_close, o.get("stress_windows", []))
    emit("\n  stress windows (final configuration):")
    emit(st.to_string())
    mc = OR.monte_carlo(nested.oos, int(o["monte_carlo_runs"]))
    emit(f"\n  Monte Carlo ({mc.get('runs')} resamples of {mc['trades']} out-of-sample trades):")
    if "final_return_p5" in mc:
        emit(f"    final return  p5 {mc['final_return_p5']:+.1%}   p50 {mc['final_return_p50']:+.1%}   p95 {mc['final_return_p95']:+.1%}")
        emit(f"    max drawdown  p5 {mc['max_dd_p5']:.1%}   p50 {mc['max_dd_p50']:.1%}   p95 {mc['max_dd_p95']:.1%}   (observed {mc['observed_trade_sequence_max_dd']:.1%})")
        emit(f"    P(loss) {mc['prob_loss']:.0%}; P(drawdown >= 18% full stop) {mc['prob_dd_beyond_full_stop']:.0%}")
        emit(f"    PLAN AROUND: {mc['plan_around']}")
    pm = M.performance(nested.oos.curve, nested.oos.trades, nested.oos.start_equity)
    prov = {
        "data_source": data_label,
        "method": (f"nested walk-forward, {len(ctx.folds)} folds, {len(cands)} configurations per fold; "
                   + ("defaults kept (optimization did not credibly beat them OOS)" if cmp_.get("prefer_defaults") else "last fold's in-sample choice")),
        "in_sample_span": f"{ctx.folds[0].is_start}..{ctx.folds[-1].is_end}",
        "out_of_sample_span": f"{ctx.folds[0].oos_start}..{ctx.folds[-1].oos_end}",
        "oos_metrics": f"CAGR {pm['cagr']:+.2%}, Sharpe {pm['sharpe']:.2f}, maxDD {pm['max_drawdown']:.1%}, trades {pm['trades']}",
        "overfit_premium": f"leaky - nested Sharpe {cmp_['overfit_premium_sharpe']:+.2f}, CAGR {cmp_['overfit_premium_cagr']:+.2%}",
        "monte_carlo_max_dd": (f"p50 {mc['max_dd_p50']:.1%}, p95 {mc['max_dd_p95']:.1%}" if "max_dd_p50" in mc else "n/a"),
        "fragile_parameters": ", ".join(k for k, v in flags.items() if v.startswith("FRAGILE")) or "none flagged",
    }
    target = Path(settings_target)
    if target.resolve() != Path(live_settings_path).resolve():
        shutil.copy(live_settings_path, target)
    w = OR.write_settings(target, final, prov, base_settings, synthetic=synthetic, live_settings_path=live_settings_path,
                          env_file=env_file, environ=environ)
    emit(f"\n  wrote {w['path']}" + (" (live settings.yaml untouched: SYNTHETIC data)" if synthetic else "") + f"; loads cleanly: {w['loaded']}")
    emit("  provenance header:")
    emit("    " + "\n    ".join(target.read_text().split("\n")[: len(prov) + 4]))
    emit(f"\n(total {time.time() - t0:.0f}s; every evaluation logged to {out / 'evaluations.jsonl'})")
    res.update(final=final, sensitivity=sens, flags=flags, stress=st, monte_carlo=mc, written=w, provenance=prov)
    return res
