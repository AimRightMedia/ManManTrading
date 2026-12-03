"""adesk dashboard (Streamlit). STRICTLY READ-ONLY: it displays state; nothing on it can act on an account.

    streamlit run adesk/monitor/app.py -- --settings settings.yaml [--env-file .env] [--live]

Pages are addressable by query parameter (``?page=positions``) so alert links open the right page on a phone.
The health bar at the top of every page shows anything wrong -- in red -- before any content.

Environment overrides (used by tests and offline demos): ADESK_SETTINGS, ADESK_ENV_FILE, ADESK_DASHBOARD_LIVE=1,
ADESK_DASHBOARD_NOW (ISO timestamp, freezes "now"), ADESK_DASHBOARD_CLIENT_FACTORY ("module:function" returning a
GET-only client and account id -- e.g. the fake broker of the offline demo).
"""

from __future__ import annotations

import argparse
import hmac
import importlib
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PAGES = ["overview", "recommendations", "positions", "risk", "regime", "performance", "audit"]
TITLES = {"overview": "Overview", "recommendations": "Recommendations", "positions": "Positions", "risk": "Risk", "regime": "Regime",
          "performance": "Performance", "audit": "Audit"}
REGIME_COLORS = {"crash": "#b2182b", "bear": "#ef8a62", "range": "#999999", "bull": "#67a9cf", "euphoria": "#2166ac", "unknown": "#cccccc"}


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default=os.environ.get("ADESK_SETTINGS"))
    ap.add_argument("--env-file", default=os.environ.get("ADESK_ENV_FILE"))
    ap.add_argument("--live", action="store_true", default=os.environ.get("ADESK_DASHBOARD_LIVE") == "1")
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a


def _now() -> datetime:
    v = os.environ.get("ADESK_DASHBOARD_NOW")
    return datetime.fromisoformat(v) if v else datetime.now(timezone.utc)


def _client(config: Any, live: bool) -> tuple[Any, str | None]:
    fac = os.environ.get("ADESK_DASHBOARD_CLIENT_FACTORY")
    if fac:
        mod, fn = fac.split(":")
        return getattr(importlib.import_module(mod), fn)()
    if not live:
        return None, None
    from adesk.data.tradestation import TradeStationClient

    return TradeStationClient.from_config(config), config.secrets.ts_account_id


def fmt_money(x: Any) -> str:
    try:
        return "n/a" if x is None or not math.isfinite(float(x)) else f"${float(x):,.2f}"
    except (TypeError, ValueError):
        return "n/a"


def fmt_pct(x: Any, scale: float = 100.0) -> str:
    try:
        return "n/a" if x is None or not math.isfinite(float(x)) else f"{float(x) * scale:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


# ====================================================================================== pieces
def health_bar(st: Any, data: Any, config: Any) -> Any:
    from adesk.monitor.health import BAD, OK, HealthConfig, health_report

    m = data.monitor()
    try:
        state = data.state()
        breaker = None
        rep = data.risk_report()
        if rep:
            breaker = rep.get("breaker")
        if breaker is None and state.drawdown_halt_active:
            breaker = {"level": "full_stop", "reasons": [state.full_stop_reason or "full stop active"]}
        token = getattr(getattr(data.client, "token_manager", None), "current", None) if data.client is not None else None
        h = health_report(m, data.now(), HealthConfig.from_config(config), breaker=breaker, token=token)
    finally:
        m.close()
    bad = [c for c in h.problems if c.status == BAD]
    warn = [c for c in h.problems if c.status != BAD]
    for c in bad:
        st.error(f"**{c.name.upper()}: {c.value}** — {c.detail}" + (f"  \n➜ {c.action}" if c.action else ""))
    for c in warn:
        st.warning(f"**{c.name}: {c.value}** — {c.detail}" + (f"  \n➜ {c.action}" if c.action else ""))
    oks = " · ".join(f"{c.name} {c.value}" for c in h.checks if c.status == OK)
    if oks:
        st.caption(("✅ " if not h.problems else "") + oks)
    return h


def page_overview(st: Any, data: Any, live: bool) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    reg = data.regime_summary()
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Regime")
        st.metric("current regime", (reg.get("label") or "unknown").upper(), f"confidence {fmt_pct(reg.get('confidence'))}", delta_color="off")
        if reg.get("run_days") is not None:
            avg = reg.get("avg_run_days")
            st.caption(f"in this regime {reg['run_days']} sessions" + (f" (historical average {avg:.0f})" if avg else ""))
    with c2:
        probs = reg.get("probabilities") or {}
        if probs:
            df = pd.DataFrame({"regime": list(probs), "probability": list(probs.values())})
            fig = px.bar(df, x="regime", y="probability", color="regime", color_discrete_map=REGIME_COLORS, range_y=[0, 1], height=230)
            fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
    reviews = data.reviews(live)
    g = data.net_greeks(reviews)
    curves = data.curves()
    today_pnl = float(curves["actual"].iloc[-1] - curves["actual"].iloc[-2]) if "actual" in curves and len(curves) > 1 else math.nan
    snap = data.snapshot(live)
    k = st.columns(6)
    k[0].metric("account equity", f"${snap.equity:,.0f}" if snap and math.isfinite(snap.equity) else "n/a")
    k[1].metric("today's P&L (actual track)", fmt_money(today_pnl))
    k[2].metric("open positions", len(reviews))
    k[3].metric("net delta (sh)", f"{g['delta']:+,.0f}")
    k[4].metric("net theta ($/day)", f"{g['theta']:+,.2f}")
    k[5].metric("net vega ($/vol pt)", f"{g['vega']:+,.2f}")
    st.caption(f"net gamma {g['gamma']:+.2f} · positions without Greeks (no quote to solve IV): {g['positions_without_greeks']}"
               + (" · LIVE broker data" if live else " · last synced positions"))
    if len(curves):
        fig = go.Figure()
        style = {"actual": ("#d62728", "solid"), "recommended": ("#1f77b4", "solid"), "quant_only": ("#7f7f7f", "dash")}
        for col in curves.columns:
            fig.add_trace(go.Scatter(x=curves.index, y=curves[col], name=col.replace("_", "-"), line=dict(color=style.get(col, ("#000", "solid"))[0],
                                                                                                         dash=style.get(col, ("#000", "solid"))[1])))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), title="equity: actual vs recommended vs quant-only", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("no performance tracks yet (run `python main.py track-report`)")
    utilization_gauges(st, data, top=6)


def utilization_gauges(st: Any, data: Any, top: int | None = None) -> None:
    rep = data.risk_report()
    if not rep:
        st.info("no risk report yet")
        return
    util = {**{k: v for k, v in rep["utilization"].items()}, **{f"sleeve {k}": v for k, v in rep.get("sleeve_budgets", {}).items()}}
    items = sorted(util.items(), key=lambda kv: -kv[1]["pct"])[:top] if top else list(util.items())
    cols = st.columns(min(len(items), 6) or 1)
    for i, (name, u) in enumerate(items):
        with cols[i % len(cols)]:
            pct = float(u["pct"])
            st.caption(f"{name}: {pct:.1f}%")
            st.progress(min(max(pct / 100, 0.0), 1.0))
            if pct > 100.0 + 1e-6:
                st.error(f"{name} BREACHED")
            elif pct >= 99.99:
                st.warning(f"{name} at its limit")
            elif pct >= 80:
                st.warning(f"{name} {pct:.0f}%")


def page_recommendations(st: Any, data: Any, live: bool) -> None:
    slate = data.slate()
    reviews = data.reviews(live)
    st.subheader("Management actions (open positions) — act on these first")
    acts = [r for r in reviews if r.action != "hold"]
    mgmt = (slate or {}).get("management_actions") or []
    if acts:
        st.dataframe(pd.DataFrame([{"severity": r.severity, "action": r.action, "symbol": r.symbol, "structure": r.structure, "qty": r.quantity,
                                    "dte": r.dte, "P&L": round(r.unrealized_pnl, 2), "reason": r.reason} for r in acts]), width="stretch", hide_index=True)
    elif not mgmt:
        st.success("no management action required")
    if mgmt:
        st.caption("management actions recorded with the slate")
        st.dataframe(pd.DataFrame(mgmt), width="stretch", hide_index=True)
    st.subheader(f"New entries — slate {slate['as_of'] if slate else ''}")
    if not slate or not slate.get("entries"):
        st.info("no slate yet today")
        return
    st.dataframe(slate_table(slate), width="stretch", hide_index=True)
    for e in slate["entries"]:
        t = e["trade"]
        with st.expander(f"#{e['rank']} {e['symbol']} — {e['strategy']} [{e['sleeve']}] conviction {e['conviction']:.2f}"):
            st.markdown(f"**Thesis:** {e.get('thesis') or '—'}")
            st.markdown("**Key risks:** " + (", ".join(e.get("key_risks") or []) or "—"))
            if e["kind"] == "option":
                st.dataframe(pd.DataFrame(t.get("legs", [])), width="stretch", hide_index=True)
                st.caption((t.get("exit_plan") or {}).get("description", "") if isinstance(t.get("exit_plan"), dict) else "")
            else:
                st.json({k: t.get(k) for k in ("direction", "entry", "entry_type", "stop", "target", "reward_to_risk", "horizon_days", "management")})
            if e.get("flags"):
                st.caption("flags: " + ", ".join(e["flags"]))


def slate_table(slate: dict[str, Any], sizes: dict[str, int] | None = None) -> pd.DataFrame:
    rows = []
    for e in slate["entries"]:
        t = e["trade"]
        if e["kind"] == "option":
            legs = t.get("legs", [])
            strikes = "/".join(f"{'+' if l['quantity'] > 0 else '-'}{l['right'][0].upper()}{l['strike']:g}" for l in legs)
            exp = ", ".join(sorted({str(l["expiration"])[:10] for l in legs}))
            econ = t.get("economics", {})
            what, entry, maxloss = t.get("structure"), strikes, econ.get("max_loss")
            pop_rr = f"POP {e['p_win']:.0%}"
        else:
            what = f"{t.get('direction', 'long')} equity"
            entry = f"{t.get('entry_type', '')} {t.get('entry', 0):.2f} stop {t.get('stop', 0):.2f} target {t.get('target', 0):.2f}"
            exp, maxloss = "", t.get("risk_per_share")
            pop_rr = f"R:R {e['reward_to_risk']:.2f}"
        rows.append({"rank": e["rank"], "symbol": e["symbol"], "sleeve": e["sleeve"], "structure/direction": what, "entry / strikes": entry,
                     "expiration": exp, "size": (sizes or {}).get(e["recommendation_id"], e.get("size")), "max loss": maxloss,
                     "POP / R:R": pop_rr, "conviction (quant)": round(e["quant_conviction"], 3), "conviction (post-analyst)": round(e["conviction"], 3),
                     "analyst": e["analyst_status"]})
    return pd.DataFrame(rows)


def page_positions(st: Any, data: Any, live: bool) -> None:
    reviews = data.reviews(live)
    if not reviews:
        st.info("no open positions (or no broker sync yet)")
        return
    rows = []
    for r in reviews:
        p = r.plan or {}
        rows.append({"symbol": r.symbol, "structure": r.structure, "qty": r.quantity, "entry": p.get("entry"), "mark": p.get("mark", r.mark),
                     "unrealized P&L": round(r.unrealized_pnl, 2), "delta": round(r.greeks.get("delta", math.nan), 1) if r.greeks else None,
                     "gamma": round(r.greeks.get("gamma", math.nan), 2) if r.greeks else None, "theta": round(r.greeks.get("theta", math.nan), 2) if r.greeks else None,
                     "vega": round(r.greeks.get("vega", math.nan), 2) if r.greeks else None, "DTE": r.dte, "to target": p.get("to_target"),
                     "to stop": p.get("to_stop"), "action": r.action, "matched rec": r.recommendation_id or "MANUAL"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    for r in reviews:
        p = r.plan or {}
        with st.expander(f"{r.symbol} {r.structure} x{r.quantity} — {r.action.upper()}" + (f" · {r.dte} DTE" if r.dte is not None else "")):
            st.markdown(f"**Recommendation:** {r.recommendation_id or 'none (manual position)'} · plan: {r.plan_source}")
            st.markdown(f"**Exit plan:** {p.get('description') or '—'}")
            if p.get("target") is not None:
                st.markdown(f"target {p['target']:.2f} · stop {p['stop']:.2f} · mark {p.get('mark', math.nan):.2f} · to target {p.get('to_target', math.nan):+.2f} · "
                            f"to stop {p.get('to_stop', math.nan):+.2f}")
            st.markdown(f"**Now:** {r.reason}")
            if p.get("legs"):
                st.dataframe(pd.DataFrame(p["legs"]), width="stretch", hide_index=True)
            for a in r.alerts:
                (st.error if a["severity"] == "critical" else st.warning if a["severity"] == "warning" else st.info)(f"{a['code']}: {a['message']}")


def page_risk(st: Any, data: Any, live: bool) -> None:
    import plotly.express as px

    rep = data.risk_report()
    if not rep:
        st.info("no risk report yet")
        return
    b = rep["breaker"]
    lvl = b["level"]
    (st.success if lvl == "normal" else st.warning if lvl == "halve" else st.error)(
        f"breaker {lvl.upper()} · day drawdown {b['daily_drawdown_pct']:.2f}% · from peak {b['peak_drawdown_pct']:.2f}% · size x{b['size_factor']:g}"
        + (f" · {'; '.join(b.get('reasons') or [])}" if b.get("reasons") else ""))
    rows = [{"limit": k, "used": v["used"], "limit $": v["limit"], "pct": v["pct"]} for k, v in rep["utilization"].items()]
    rows += [{"limit": f"sleeve {k}", "used": v["used"], "limit $": v["limit"], "pct": v["pct"]} for k, v in rep.get("sleeve_budgets", {}).items()]
    df = pd.DataFrame(rows)
    fig = px.bar(df.sort_values("pct"), x="pct", y="limit", orientation="h", text=df.sort_values("pct")["pct"].map(lambda x: f"{x:.1f}%"),
                 range_x=[0, max(110, float(df["pct"].max()) + 10)], height=40 * len(df) + 80,
                 color=df.sort_values("pct")["pct"].map(lambda x: "breach" if x > 100.0 + 1e-6 else ("high" if x >= 80 else "ok")),
                 color_discrete_map={"ok": "#4c9be8", "high": "#f0ad4e", "breach": "#d9534f"})
    fig.add_vline(x=100, line_dash="dash", line_color="red")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, width="stretch", hide_index=True)
    slate = data.slate()
    if slate:
        diag = slate.get("diagnostics", {})
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("correlation clusters")
            cb = diag.get("cluster_breakdown") or {}
            cl = pd.DataFrame([{"cluster": k, "symbol": s, "selected": s in v.get("selected", [])} for k, v in cb.items() for s in v.get("candidates", [])])
            if len(cl):
                fig = px.treemap(cl, path=["cluster", "symbol"], color="selected", color_discrete_map={True: "#2ca02c", False: "#cccccc", "(?)": "#eeeeee"}, height=320)
                fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, width="stretch")
        with c2:
            st.subheader("sector exposure")
            sec = sector_exposure(data, live)
            if len(sec):
                st.plotly_chart(px.bar(sec, x="sector", y="capital", height=320), width="stretch")
            st.caption("slate sector count: " + json.dumps(diag.get("sector_breakdown", {})))
    st.subheader("rejection log (every drop, with its reason)")
    rl = data.rejection_log()
    stages = sorted(rl["stage"].dropna().unique()) if len(rl) else []
    pick = st.multiselect("stage", stages, default=stages)
    st.dataframe(rl[rl["stage"].isin(pick)] if len(rl) else rl, width="stretch", hide_index=True)


def sector_exposure(data: Any, live: bool) -> pd.DataFrame:
    slate = data.slate() or {}
    sectors = {e["symbol"]: e.get("sector") for e in slate.get("entries", [])}
    snap = data.snapshot(live)
    rows = []
    for h in snap.holdings if snap else []:
        cap = abs(h.market_value) if math.isfinite(getattr(h, "market_value", math.nan)) else 0.0
        rows.append({"sector": sectors.get(h.symbol) or "unclassified", "capital": cap})
    for e in slate.get("entries", []):
        rows.append({"sector": e.get("sector") or "unclassified", "capital": 0.0})
    df = pd.DataFrame(rows)
    return df.groupby("sector", as_index=False)["capital"].sum() if len(df) else df


def page_regime(st: Any, data: Any, live: bool) -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    reg = data.regime_summary()
    rl = data.regime_log()
    c = st.columns(4)
    c[0].metric("regime", (reg.get("label") or "?").upper())
    c[1].metric("confidence", fmt_pct(reg.get("confidence")))
    c[2].metric("sessions in regime", reg.get("run_days", "n/a"))
    c[3].metric("historical average run", f"{reg['avg_run_days']:.1f}" if reg.get("avg_run_days") else "n/a")
    if reg.get("previous_label") and reg.get("changed_today"):
        st.warning(f"regime changed today: {reg['previous_label']} → {reg['label']}")
    if len(rl):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rl["ts"], y=rl["proxy_close"], mode="lines", line=dict(color="#444", width=1), name="proxy"))
        for lab, g in rl.groupby("label"):
            fig.add_trace(go.Scatter(x=g["ts"], y=g["proxy_close"], mode="markers", marker=dict(size=5, color=REGIME_COLORS.get(lab, "#000")), name=lab))
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="regime history vs market proxy")
        st.plotly_chart(fig, width="stretch")
        pv = pd.DataFrame(list(rl["probs"])).set_index(rl["ts"])
        st.plotly_chart(px.area(pv, height=220, color_discrete_map=REGIME_COLORS).update_layout(margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
    probs = reg.get("probabilities") or {}
    if probs:
        st.subheader("probability vector")
        st.dataframe(pd.DataFrame([probs]).T.rename(columns={0: "probability"}), width="stretch")
    tm = reg.get("transmat")
    if tm is not None:
        st.subheader("transition matrix (row = today, column = tomorrow)")
        st.plotly_chart(px.imshow(tm, text_auto=".2f", color_continuous_scale="Blues", height=330), width="stretch")
        if reg.get("expected_duration_bars"):
            st.caption("expected duration (bars): " + ", ".join(f"{k} {v:.1f}" for k, v in reg["expected_duration_bars"].items()))
    else:
        st.info("no persisted regime model found")


def page_performance(st: Any, data: Any, live: bool) -> None:
    from adesk.track.analysis import Expectations, attribution, conviction_deciles, degradation_report

    m = data.track_metrics()
    if m.empty:
        st.info("no tracks yet (run `python main.py track-report`)")
        return
    st.subheader("three tracks")
    st.dataframe(m.astype(float).round(4), width="stretch")
    curves = data.curves()
    st.line_chart(curves)
    ts = data.trackset()
    exp = Expectations.latest(data.config.root / "reports")
    st.subheader("backtest vs live degradation")
    if exp is None:
        st.info("no backtest summary.json found (run `python main.py backtest ...`) -- nothing to compare against")
    else:
        tab, findings = degradation_report(ts, exp)
        st.caption(f"expected = {exp.source}")
        st.dataframe(tab, width="stretch")
        for f in findings:
            st.markdown(f"- {f}")
    st.subheader("attribution (actual track)")
    att = attribution(ts)
    cols = st.columns(2)
    for i, k in enumerate(("sleeve", "regime")):
        with cols[i]:
            st.caption(f"by {k}")
            st.dataframe(att.get(k, pd.DataFrame()), width="stretch")
    tab, info = conviction_deciles(ts)
    st.caption("by conviction decile")
    st.dataframe(tab, width="stretch")
    (st.success if info.get("predictive") else st.warning)(info["verdict"])
    st.subheader("analyst value attribution")
    ar = data.analyst_report()
    if ar:
        st.json(ar)
    else:
        st.info("no analyst attribution records yet")
    tm = m
    if {"recommended", "quant_only"} <= set(tm.index):
        d = float(tm.loc["recommended", "total_return"] - tm.loc["quant_only", "total_return"])
        st.markdown(f"recommended − quant-only total return: **{d:+.2%}** (what the analyst layer added or cost)")


def page_audit(st: Any, data: Any, live: bool) -> None:
    q = st.text_input("search (symbol, recommendation id, reason, any text)", "")
    rows = []
    for s in data.slates():
        for e in s.get("entries", []):
            rows.append({"as_of": s["as_of"], "outcome": "slate", "symbol": e["symbol"], "recommendation_id": e["recommendation_id"], "sleeve": e["sleeve"],
                         "strategy": e["strategy"], "conviction": e["conviction"], "detail": e.get("thesis") or ""})
        for d in s.get("dropped", []):
            rows.append({"as_of": s["as_of"], "outcome": f"dropped:{d.get('stage')}", "symbol": d.get("symbol"), "recommendation_id": d.get("recommendation_id"),
                         "sleeve": None, "strategy": None, "conviction": None, "detail": d.get("reason")})
    for r in data.audit_records("risk_report"):
        for d in r["record"].get("rejected", []):
            rows.append({"as_of": r["record"]["as_of"], "outcome": "dropped:risk", "symbol": d["symbol"], "recommendation_id": d["recommendation_id"],
                         "sleeve": d["sleeve"], "strategy": None, "conviction": None, "detail": d["reason"]})
    for r in data.audit_records("recommendation"):
        rec = r["record"]
        rows.append({"as_of": r["logged_at"][:10], "outcome": rec.get("final_status"), "symbol": rec.get("symbol"), "recommendation_id": rec.get("recommendation_id"),
                     "sleeve": rec.get("sleeve"), "strategy": None, "conviction": rec.get("quant_score"), "detail": json.dumps(rec.get("risk_verdict"))[:200]})
    df = pd.DataFrame(rows)
    if len(df) and q:
        mask = df.astype(str).apply(lambda c: c.str.contains(q, case=False, regex=False)).any(axis=1)
        df = df[mask]
    st.caption(f"{len(df)} records")
    st.dataframe(df, width="stretch", hide_index=True)
    ids = list(dict.fromkeys(df["recommendation_id"].dropna())) if len(df) else []
    pick = st.selectbox("full input snapshot for", ids, index=None) if ids else None
    if pick:
        for kind in ("recommendation", "slate", "risk_report", "slate_contradiction"):
            for r in data.audit_records(kind):
                blob = json.dumps(r["record"], default=str)
                if pick in blob:
                    with st.expander(f"{kind} logged {r['logged_at']}"):
                        st.json(r["record"])


def _auto_refresh(st: Any, seconds: int) -> None:
    """Re-run the whole page every ``seconds`` (a fragment ticks on a timer and triggers an app rerun)."""
    import time as _t

    st.session_state.setdefault("_loaded", _t.monotonic())

    @st.fragment(run_every=seconds)
    def _tick() -> None:
        if _t.monotonic() - st.session_state["_loaded"] >= seconds:
            st.session_state["_loaded"] = _t.monotonic()
            st.rerun(scope="app")

    _tick()


def password_gate(st: Any) -> bool:
    """Ask for ``ADESK_DASHBOARD_PASSWORD`` before showing anything; True once signed in.

    With the variable unset the dashboard is open (local use). Anywhere the page is reachable
    from the internet (the Railway deploy), the start script refuses to run without it.
    """
    expected = os.environ.get("ADESK_DASHBOARD_PASSWORD", "")
    if not expected or st.session_state.get("_signed_in"):
        return True
    st.title("adesk — sign in")
    with st.form("sign_in"):
        given = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(given.encode(), expected.encode()):
            st.session_state["_signed_in"] = True
            st.rerun()
        time.sleep(1.0)  # slow down guessing
        st.error("Wrong password.")
    return False


RENDER = {"overview": page_overview, "recommendations": page_recommendations, "positions": page_positions, "risk": page_risk,
          "regime": page_regime, "performance": page_performance, "audit": page_audit}


def main(config: Any | None = None) -> None:
    import streamlit as st

    from adesk.config import load_config
    from adesk.monitor.data import DashboardData

    st.set_page_config(page_title="adesk", layout="wide")
    if not password_gate(st):
        return
    a = _args()
    if config is None:
        config = load_config(Path(a.settings) if a.settings else None, Path(a.env_file) if a.env_file else None)

    @st.cache_resource
    def _data(_cfg_key: str) -> DashboardData:
        client, acct = _client(config, a.live)
        return DashboardData(config, client=client, account_id=acct, now=_now)

    data = _data(str(config.source_path))
    data.now = _now
    page = st.query_params.get("page", "overview")
    if page not in PAGES:
        page = "overview"
    choice = st.sidebar.radio("page", PAGES, index=PAGES.index(page), format_func=lambda p: TITLES[p])
    if choice != page:
        st.query_params["page"] = choice
        page = choice
    live = bool(a.live and data.client is not None) or (data.client is not None and os.environ.get("ADESK_DASHBOARD_CLIENT_FACTORY") is not None)
    st.sidebar.caption("read-only · no order path" + (" · live broker" if live else ""))
    if st.sidebar.button("refresh now"):
        data.cache.clear()
    refresh = int(config.get("delivery.dashboard_refresh_seconds", 60))
    st.sidebar.caption(f"auto-refresh every {refresh}s")
    _auto_refresh(st, refresh)
    st.title(f"adesk — {TITLES[page]}")
    health_bar(st, data, config)
    RENDER[page](st, data, live)
    for n in data.notes.items:
        st.caption(f"note: {n}")


if __name__ == "__main__":
    main()
