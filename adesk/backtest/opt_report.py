"""Optimizer analysis: baselines & overfit premium, variant significance, sensitivity, stress, Monte Carlo, settings writer."""

from __future__ import annotations

import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adesk.backtest import metrics as M
from adesk.backtest.optimize import Evaluation, NestedResult, Objective, Optimizer, ParamSet, SearchSpace


def _row(name: str, ev: Evaluation) -> dict[str, Any]:
    p = M.performance(ev.curve, ev.trades, ev.start_equity)
    yrs = len(ev.curve) / M.ANN
    t = ev.trades
    return {"variant": name, "score": ev.metrics["score"], "valid": ev.metrics["valid"], "total_return": p["total_return"], "cagr": p["cagr"],
            "sharpe": p["sharpe"], "sortino": p["sortino"], "max_drawdown": p["max_drawdown"], "trades": p["trades"],
            "trades_per_year": p["trades"] / yrs if yrs else math.nan, "win_rate": p["win_rate"], "profit_factor": p["profit_factor"],
            "avg_holding_days": float(t["holding_days"].mean()) if len(t) and "holding_days" in t else math.nan,
            "exposure": p["exposure"], "costs": p["costs"]}


# --------------------------------------------------------------------------- phase 2
def compare_baselines(nested: NestedResult, fixed: Evaluation, leaky: Evaluation, n_trials: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    tab = pd.DataFrame([_row("nested (honest)", nested.oos), _row("fixed default", fixed), _row("leaky global (biased)", leaky)]).set_index("variant")
    n, f, lk = tab.loc["nested (honest)"], tab.loc["fixed default"], tab.loc["leaky global (biased)"]
    all_is = [e.metrics["sharpe"] for e in nested.is_evaluations]
    dsr = M.deflated_sharpe(nested.oos.returns, all_is, n_trials)
    gain = (n["cagr"] - f["cagr"], n["sharpe"] - f["sharpe"])
    boot = paired_bootstrap(nested.oos.returns, fixed.returns)
    out = {
        "overfit_premium_cagr": lk["cagr"] - n["cagr"], "overfit_premium_sharpe": lk["sharpe"] - n["sharpe"],
        "overfit_premium_score": (lk["score"] or 0) - (n["score"] or 0) if lk["score"] is not None and n["score"] is not None else math.nan,
        "leaky_beats_nested": bool(lk["sharpe"] > n["sharpe"]),
        "nested_minus_fixed_cagr": gain[0], "nested_minus_fixed_sharpe": gain[1],
        "nested_vs_fixed_bootstrap": boot, "deflated_sharpe_nested": dsr,
        "leaky_params": leaky.params.label(),
    }
    out["prefer_defaults"] = bool(gain[1] <= 0 or not (boot["p_value"] <= 0.10))
    if gain[1] <= 0:
        out["verdict"] = (f"Optimization did NOT beat the never-optimized defaults out of sample (Sharpe {n['sharpe']:.2f} vs {f['sharpe']:.2f}). "
                          "Use the defaults: the search added parameters and removed nothing but confidence.")
    elif boot["p_value"] > 0.10:
        out["verdict"] = (f"Nested beats defaults by only {gain[1]:+.2f} Sharpe ({gain[0]:+.2%} CAGR), and the paired bootstrap cannot tell them apart "
                          f"(p = {boot['p_value']:.2f}). Prefer the simpler default configuration.")
    else:
        out["verdict"] = f"Nested beats defaults by {gain[1]:+.2f} Sharpe (p = {boot['p_value']:.2f}); the improvement is unlikely to be pure noise."
    return tab, out


# --------------------------------------------------------------------------- significance
def paired_bootstrap(a: pd.Series, b: pd.Series, block: int = 10, n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Stationary-ish moving-block bootstrap of the annualized Sharpe DIFFERENCE of two return series on identical sessions.
    p_value = share of resamples where a does not beat b (one-sided)."""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    x = df.to_numpy()
    T = len(x)
    if T < 3 * block:
        return {"diff": math.nan, "ci_low": math.nan, "ci_high": math.nan, "p_value": math.nan, "sessions": T}
    rng = np.random.default_rng(seed)
    sh = lambda m: m.mean(0) / np.where(m.std(0, ddof=1) > 0, m.std(0, ddof=1), np.nan) * math.sqrt(M.ANN)
    obs = sh(x)
    starts = np.arange(T - block + 1)
    k = math.ceil(T / block)
    diffs = np.empty(n)
    for i in range(n):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)).ravel()[:T]
        s = sh(x[idx])
        diffs[i] = s[0] - s[1]
    diffs = diffs[np.isfinite(diffs)]
    return {"diff": float(obs[0] - obs[1]), "ci_low": float(np.percentile(diffs, 5)), "ci_high": float(np.percentile(diffs, 95)),
            "p_value": float((diffs <= 0).mean()), "sessions": T}


def variant_matrix(results: Mapping[str, NestedResult]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(metrics table, per-regime annualized return table, significance vs the best variant)."""
    rows = [_row(k, r.oos) for k, r in results.items()]
    tab = pd.DataFrame(rows).set_index("variant")
    reg = {}
    for k, r in results.items():
        g = M.by_regime(r.oos.curve, r.oos.trades, r.oos.start_equity)
        reg[k] = g["ann_return"]
    regimes = pd.DataFrame(reg).T
    best = tab["sharpe"].idxmax()
    sig = []
    for k, r in results.items():
        if k == best:
            sig.append({"variant": k, "vs": "-", "sharpe_diff": 0.0, "ci90": "-", "p_value": math.nan, "trades": int(tab.loc[k, "trades"]),
                        "distinguishable": "(best)"})
            continue
        b = paired_bootstrap(results[best].oos.returns, r.oos.returns)
        sig.append({"variant": k, "vs": best, "sharpe_diff": b["diff"], "ci90": f"[{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]", "p_value": b["p_value"],
                    "trades": int(tab.loc[k, "trades"]), "distinguishable": "yes" if b["p_value"] < 0.05 else "NO (noise)"})
    return tab, regimes, pd.DataFrame(sig).set_index("variant")


def min_detectable_sharpe_diff(sessions: int, z: float = 1.645) -> float:
    """Approximate smallest annualized Sharpe difference distinguishable at ~95% one-sided with this many sessions
    (independent-returns approximation: SE(SR_ann) ~ sqrt(2 / years) for a difference of two strategies)."""
    years = sessions / M.ANN
    return float(z * math.sqrt(2.0 / years)) if years > 0 else math.inf


def recommend(tab: pd.DataFrame, sig: pd.DataFrame, default_name: str) -> str:
    best = tab["sharpe"].idxmax()
    clear = sig[(sig["distinguishable"] == "yes")]
    if best == default_name or len(clear) == 0:
        return (f"Keep '{default_name}'. " + (f"'{best}' ranks first on Sharpe, but " if best != default_name else "")
                + "no variant is statistically distinguishable from the best, so the ranking is noise; the simplest/default choice wins ties. "
                "Confidence in any ranking among these variants: LOW.")
    return (f"'{best}' ranks first and beats {len(clear)} of {len(sig) - 1} alternatives beyond the bootstrap noise band. "
            f"Confidence: MODERATE (single history, {int(tab.loc[best, 'trades'])} trades).")


# --------------------------------------------------------------------------- phase 4
def sensitivity(opt: Optimizer, chosen: ParamSet) -> tuple[pd.DataFrame, dict[str, str]]:
    """Each dimension swept over its values with the others held at ``chosen``, on the full out-of-sample span.
    DIAGNOSTIC ONLY: this uses the out-of-sample period, so it may inform 'fragile or not', never the choice itself."""
    sweeps = [(d.name, v, chosen.with_value(d.name, v)) for d in opt.space.dims for v in d.values]
    uniq = {p: None for _, _, p in sweeps}
    evs = opt.full_span(list(uniq), kind="sensitivity")
    by = {e.params: e for e in evs}
    rows = [{"dimension": n, "value": v, "chosen": chosen.as_dict()[n] == v, "score": by[p].metrics["score"], "valid": by[p].metrics["valid"],
             "raw_score": by[p].metrics.get("raw_score", math.nan),
             "cagr": by[p].metrics["cagr"], "sharpe": by[p].metrics["sharpe"], "max_drawdown": by[p].metrics["max_drawdown"]} for n, v, p in sweeps]
    tab = pd.DataFrame(rows)
    flags = {}
    for n, g in tab.groupby("dimension", sort=False):
        g = g.reset_index(drop=True)
        i = int(g.index[g["chosen"]][0])
        raw = g["raw_score"].astype(float).to_numpy()
        sc = g["score"].astype(float).fillna(-np.inf).to_numpy()
        c = sc[i]
        nb = [sc[j] for j in (i - 1, i + 1) if 0 <= j < len(sc)]
        if np.all(np.isfinite(raw)) and np.ptp(raw) < 1e-9:
            flags[n] = "INERT: no effect anywhere in its range on this data -- tuning it is pure multiple-testing cost"
        elif not math.isfinite(c):
            nv = int(g["valid"].sum())
            flags[n] = (f"INVALID at the chosen value (drawdown >= ceiling); {nv}/{len(g)} values valid; "
                        f"raw CAGR/DD spread {np.nanmin(raw):+.2f}..{np.nanmax(raw):+.2f}")
        elif c <= 0:
            flags[n] = "no positive plateau (chosen value scores <= 0)"
        elif any(x < 0.5 * c for x in nb):
            flags[n] = "FRAGILE: narrow peak (a neighbouring value loses more than half the score)"
        elif all(x >= 0.75 * c for x in nb):
            flags[n] = "plateau (neighbours within 25%)"
        else:
            flags[n] = "slope (neighbours 50-75% of the chosen score)"
    return tab, flags


def plot_sensitivity(tab: pd.DataFrame, flags: Mapping[str, str], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dims = list(dict.fromkeys(tab["dimension"]))
    fig, axes = plt.subplots(1, len(dims), figsize=(3.2 * len(dims), 3.2), squeeze=False)
    for ax, d in zip(axes[0], dims):
        g = tab[tab["dimension"] == d]
        x = list(range(len(g)))
        y = g["raw_score"].astype(float)   # raw ratio so invalid (DD-breaching) points still show the shape
        ax.plot(x, y, marker="o")
        bad = ~g["valid"].to_numpy(dtype=bool)
        ax.scatter([xi for xi, b in zip(x, bad) if b], y[bad], marker="x", color="grey", zorder=3)
        ch = int(np.where(g["chosen"].to_numpy())[0][0])
        ax.scatter([ch], [y.iloc[ch]], s=120, facecolors="none", edgecolors="red")
        ax.set_xticks(x, [str(v) for v in g["value"]], rotation=30, fontsize=7)
        ax.set_title(f"{d}\n{flags[d].split(':')[0]}", fontsize=8)
        ax.axhline(0, color="grey", lw=0.5)
    axes[0][0].set_ylabel("objective (CAGR / maxDD)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def stress(ev: Evaluation, proxy_close: pd.Series, windows: Sequence[Mapping[str, Any]], vol_window: int = 63) -> pd.DataFrame:
    """Performance of the chosen configuration (continuous out-of-sample run) inside each stress window, next to the proxy."""
    curve = ev.curve
    px = proxy_close.copy()
    px.index = [t.date() for t in px.index]
    px = px.loc[(px.index >= curve.index[0]) & (px.index <= curve.index[-1])]
    rv = np.log(px).diff().rolling(vol_window).std() * math.sqrt(M.ANN)
    found = []
    if rv.notna().any():
        hi, lo = rv.idxmax(), rv.idxmin()
        for name, end in (("vol_spike (max 63d realized vol)", hi), ("low_vol_grind (min 63d realized vol)", lo)):
            i = list(px.index).index(end)
            found.append({"name": name, "start": px.index[max(0, i - vol_window + 1)], "end": end})
    rows = []
    for w in [*windows, *found]:
        s, e = _d(w["start"]), _d(w["end"])
        c = curve.loc[(curve.index >= s) & (curve.index <= e)]
        if len(c) < 5:
            rows.append({"window": w["name"], "start": s, "end": e, "sessions": len(c), "note": "outside the tested period"})
            continue
        prev = curve.loc[curve.index < s, "equity"]
        eq0 = float(prev.iloc[-1]) if len(prev) else ev.start_equity
        p = M.performance(c, ev.trades[(pd.to_datetime(ev.trades["exit_ts"]).dt.date >= s) & (pd.to_datetime(ev.trades["exit_ts"]).dt.date <= e)]
                          if len(ev.trades) else ev.trades, eq0)
        pp = px.loc[(px.index >= s) & (px.index <= e)]
        base = px.loc[px.index < s]
        proxy_ret = float(pp.iloc[-1] / (base.iloc[-1] if len(base) else pp.iloc[0]) - 1)
        rows.append({"window": w["name"], "start": s, "end": e, "sessions": len(c), "system_return": p["total_return"], "system_max_dd": p["max_drawdown"],
                     "system_sharpe": p["sharpe"], "trades_closed": p["trades"], "proxy_return": proxy_ret,
                     "proxy_max_dd": M.drawdown(pp)[0], "note": ""})
    return pd.DataFrame(rows).set_index("window")


def monte_carlo(ev: Evaluation, runs: int = 5000, seed: int = 0) -> dict[str, Any]:
    """Bootstrap the out-of-sample TRADE sequence (with replacement, same count) and compound each trade's return on the
    equity at its entry. Returns percentiles of final return and of max drawdown."""
    t = ev.trades
    if t is None or len(t) < 5:
        return {"trades": 0 if t is None else len(t), "note": "too few trades for a meaningful resample"}
    eq = ev.curve["equity"]
    entry_days = pd.to_datetime(t["entry_ts"]).dt.date
    prior = [eq.loc[eq.index < d].iloc[-1] if (eq.index < d).any() else ev.start_equity for d in entry_days]
    r = (t["pnl"].to_numpy(dtype=float) / np.asarray(prior, dtype=float))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(runs, len(r)))
    paths = np.cumprod(1 + r[idx], axis=1)
    final = paths[:, -1] - 1
    peak = np.maximum.accumulate(np.concatenate([np.ones((runs, 1)), paths], axis=1), axis=1)[:, 1:]
    mdd = (1 - paths / peak).max(axis=1)
    obs_path = np.cumprod(1 + r)
    obs_dd = float((1 - obs_path / np.maximum.accumulate(np.concatenate([[1.0], obs_path]))[1:]).max())
    pct = lambda a, q: float(np.percentile(a, q))
    return {"trades": len(r), "runs": runs, "final_return_p5": pct(final, 5), "final_return_p50": pct(final, 50), "final_return_p95": pct(final, 95),
            "max_dd_p5": pct(mdd, 5), "max_dd_p50": pct(mdd, 50), "max_dd_p95": pct(mdd, 95), "observed_trade_sequence_max_dd": obs_dd,
            "prob_loss": float((final < 0).mean()), "prob_dd_beyond_full_stop": float((mdd >= 0.18).mean()),
            "plan_around": f"max drawdown {pct(mdd, 95):.1%} (exceeded in only 5% of resampled orderings; observed {obs_dd:.1%})"}


# --------------------------------------------------------------------------- settings writer
class SettingsWriteRefused(RuntimeError):
    pass


def _d(x: Any) -> date:
    return x if isinstance(x, date) else date.fromisoformat(str(x)[:10])


_SCALAR = re.compile(r"^(\s*)([A-Za-z0-9_]+):(\s*)([^#\n]*?)(\s*)(#.*)?$")


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


class YamlLines:
    """Minimal comment-preserving editor for settings.yaml: set scalars by dotted path; edit flow maps in list items."""

    def __init__(self, text: str) -> None:
        self.lines = text.split("\n")

    def _paths(self):
        stack: list[tuple[int, str]] = []
        for i, line in enumerate(self.lines):
            if not line.strip() or line.lstrip().startswith("#"):
                yield i, None, line
                continue
            ind = len(line) - len(line.lstrip())
            while stack and stack[-1][0] >= ind:
                stack.pop()
            m = _SCALAR.match(line)
            if m and not line.lstrip().startswith("-"):
                path = ".".join([k for _, k in stack] + [m.group(2)])
                yield i, path, line
                if not m.group(4).strip():
                    stack.append((ind, m.group(2)))
            else:
                yield i, ".".join(k for _, k in stack) + "[]", line

    def get(self, path: str) -> str | None:
        for i, p, line in self._paths():
            if p == path:
                return _SCALAR.match(line).group(4).strip()
        return None

    def set(self, path: str, value: Any) -> tuple[str | None, str]:
        for i, p, line in self._paths():
            if p == path:
                m = _SCALAR.match(line)
                old = m.group(4).strip()
                comment = m.group(6) or ""
                body = f"{m.group(1)}{m.group(2)}:{m.group(3) or ' '}{_fmt(value)}"
                self.lines[i] = body + (("  " + comment) if comment else "")
                return old, _fmt(value)
        raise KeyError(f"settings path not found: {path}")

    def set_in_items(self, parent: str, match: Mapping[str, str], updates: Mapping[str, Any]) -> int:
        """In list items under ``parent`` written as flow maps ``- {k: v, ...}``, set keys on items matching ``match``."""
        n = 0
        for i, p, line in self._paths():
            if p != parent + "[]" or "{" not in line:
                continue
            body = line[line.index("{") + 1: line.rindex("}")]
            if not all(re.search(rf"\b{k}:\s*{re.escape(v)}\b", body) for k, v in match.items()):
                continue
            for k, v in updates.items():
                if re.search(rf"\b{k}:\s*[^,}}]+", body):
                    body = re.sub(rf"\b{k}:\s*[^,}}]+", f"{k}: {_fmt(v)}", body)
                else:
                    body = body.rstrip() + f", {k}: {_fmt(v)}"
            self.lines[i] = line[: line.index("{") + 1] + body + line[line.rindex("}"):]
            n += 1
        return n

    def text(self) -> str:
        return "\n".join(self.lines)


PROVENANCE_BEGIN = "# >>> OPTIMIZED PARAMETERS (written by adesk optimize) >>>"
PROVENANCE_END = "# <<< OPTIMIZED PARAMETERS <<<"


def write_settings(settings_path: Path, params: ParamSet, provenance: Mapping[str, Any], base_cfg: Any, synthetic: bool,
                   live_settings_path: Path | None = None, env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write the chosen values into ``settings_path`` with a provenance header, then prove it loads.
    Refuses to touch the live settings file with parameters optimized on SYNTHETIC data."""
    from adesk.config import load_config

    settings_path = Path(settings_path)
    if synthetic and live_settings_path is not None and settings_path.resolve() == Path(live_settings_path).resolve():
        raise SettingsWriteRefused("refusing to write parameters optimized on SYNTHETIC data into the live settings.yaml")
    y = YamlLines(settings_path.read_text())
    changes = []
    cfg, sp = params.configure(base_cfg)
    dims = {d.name: d for d in params.dims}
    for name, v in params.values:
        d = dims[name]
        if d.kind in ("income_short_delta", "income_target_dte", "asym_target_dte"):
            sleeve = "asymmetric" if d.kind == "asym_target_dte" else "income"
            regimes = d.regimes or tuple(cfg.options.regime_structures)
            for r in regimes:
                for e in cfg.options.regime_structures.get(r, []):
                    if e.get("sleeve") != sleeve:
                        continue
                    upd = {"target_delta": e["target_delta"]} if d.kind == "income_short_delta" else \
                        {"target_dte": e["target_dte"], "dte_min": e["dte_min"], "dte_max": e["dte_max"]}
                    n = y.set_in_items(f"options.regime_structures.{r}", {"structure": e["structure"], "sleeve": sleeve}, upd)
                    changes.append(f"options.regime_structures.{r}[{e['structure']}] {upd}" + ("" if n else " (NOT FOUND)"))
        elif d.kind == "profit_target_pct":
            changes.append(f"income.profit_target_pct_of_max_credit {y.set('income.profit_target_pct_of_max_credit', float(v))}")
        elif d.kind == "atr_stop_scale":
            for sname, sp_ in cfg.equity.strategy_params.items():
                for k in ("stop_atr", "position_stop_atr"):
                    if k in sp_ and y.get(f"equity.strategy_params.{sname}.{k}") is not None:
                        changes.append(f"equity.strategy_params.{sname}.{k} {y.set(f'equity.strategy_params.{sname}.{k}', float(sp_[k]))}")
            base_mult = float(y.get("equity.atr_stop_multiple") or 1.75)
            changes.append(f"equity.atr_stop_multiple {y.set('equity.atr_stop_multiple', round(base_mult * float(v), 4))}")
        elif d.kind == "regime_confidence_threshold":
            for sec in ("equity", "options"):
                changes.append(f"{sec}.confidence_threshold {y.set(f'{sec}.confidence_threshold', float(v))}")
        elif d.kind == "sleeve_allocation":
            for s_, pct in zip(("income", "asymmetric", "equity"), str(v).split("/")):
                changes.append(f"sleeves.{s_}.allocation_pct {y.set(f'sleeves.{s_}.allocation_pct', int(float(pct)))}")
    text = y.text()
    if PROVENANCE_BEGIN in text:
        a, b = text.index(PROVENANCE_BEGIN), text.index(PROVENANCE_END) + len(PROVENANCE_END) + 1
        text = text[:a] + text[b:]
    header = [PROVENANCE_BEGIN, f"# optimized_at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}"]
    header += [f"# {k}: {v}" for k, v in provenance.items()]
    header += ["# values: " + params.label(), PROVENANCE_END, ""]
    backup = settings_path.with_suffix(settings_path.suffix + f".bak-{datetime.now():%Y%m%d%H%M%S}")
    shutil.copy2(settings_path, backup)
    settings_path.write_text("\n".join(header) + text)
    try:
        cfg_loaded = load_config(settings_path, env_file, environ=environ)
    except Exception:
        shutil.copy2(backup, settings_path)                 # never leave a broken settings file behind
        raise
    return {"path": str(settings_path), "backup": str(backup), "changes": changes, "loaded": True, "source": cfg_loaded.source_path}
