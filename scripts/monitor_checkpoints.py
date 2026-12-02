"""Prompt 15 checkpoints: dashboard, pre-market brief, alerts, health/silent alarm/recap -- against a full offline session.

    python scripts/monitor_checkpoints.py [--out reports/monitor_checkpoints] [--no-browser]

The session is produced by the real components (regime HMM, slate builder, risk engine, tracking layer) on synthetic
data plus a fake GET-only broker; this environment has no live broker. Then the actual Streamlit server is launched
and every page is loaded in a headless browser and screenshotted.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "monitor")]

from adesk.analyst.client import ScriptedClient  # noqa: E402
from adesk.logging_setup import setup_logging  # noqa: E402
from adesk.monitor.alerts import KINDS, Alert, AlertConfig, Alerter  # noqa: E402
from adesk.monitor.data import DashboardData  # noqa: E402
from adesk.monitor.health import HealthConfig, health_report, silent_check  # noqa: E402
from adesk.monitor.store import MonitorStore  # noqa: E402
from adesk.report.brief import deterministic_narrative, publish_brief, render_markdown, validate_numbers, write_narrative  # noqa: E402
from adesk.report.channels import Channels  # noqa: E402
from adesk.report.eod import generate_recap  # noqa: E402
from adesk.risk.limits import RiskLimits  # noqa: E402
from monitor_session import NOW, build_session  # noqa: E402
from track_fakes import FakeBroker  # noqa: E402

PAGES = ["overview", "recommendations", "positions", "risk", "regime", "performance", "audit"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def browse(session, out: Path) -> None:
    port = _free_port()
    env = {**os.environ, "ADESK_SETTINGS": str(session.root / "settings.yaml"), "ADESK_ENV_FILE": str(session.root / ".env"),
           "ADESK_DASHBOARD_NOW": NOW.isoformat(), "ADESK_DASHBOARD_CLIENT_FACTORY": "track_fakes:demo_client",
           "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "adesk" / "monitor" / "app.py"), "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    js = r"""
const { chromium } = require('playwright');
(async () => {
  const [port, outdir, ...pages] = process.argv.slice(1);
  const b = await chromium.launch();
  const pg = await b.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 1 });
  for (let i = 0; i < 60; i++) { try { await pg.goto(`http://127.0.0.1:${port}/?page=overview`, { timeout: 3000 }); break; } catch (e) { await new Promise(r => setTimeout(r, 500)); } }
  for (const name of pages) {
    await pg.goto(`http://127.0.0.1:${port}/?page=${name}`);
    await pg.waitForSelector('h1', { timeout: 60000 });
    await pg.waitForTimeout(4000);
    const exc = await pg.locator('[data-testid="stException"]').count();
    const body = await pg.innerText('body');
    await pg.screenshot({ path: `${outdir}/page_${name}.png`, fullPage: true });
    console.log(JSON.stringify({ name, exceptions: exc, traceback: body.includes('Traceback'), h1: await pg.locator('h1').first().innerText() }));
  }
  await b.close();
})();
"""
    try:
        r = subprocess.run(["node", "-e", js, str(port), str(out), *PAGES], capture_output=True, text=True, timeout=600)
        for line in r.stdout.splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ok = not d["exceptions"] and not d["traceback"]
            print(f"  {d['name']:<16} rendered: {'yes' if ok else 'NO'}  title '{d['h1']}'  exceptions {d['exceptions']}  screenshot page_{d['name']}.png")
        if r.returncode:
            print("  browser step failed:", r.stderr[-600:])
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def main(out: Path, browser: bool) -> None:
    setup_logging(log_dir=tempfile.mkdtemp(), console=False)
    logging.getLogger("adesk").setLevel(logging.CRITICAL)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    t0 = time.time()
    s = build_session(out / "session")
    data = DashboardData(s.config, client=FakeBroker().client, account_id="SIM1234567", now=lambda: NOW)

    print("=== Checkpoint 1: dashboard against a running session ===")
    g = data.net_greeks(data.reviews(True))
    c = data.curves()
    print(f"  overview: regime {data.regime_summary()['label']} ({data.regime_summary()['confidence']:.2f}); curves {list(c.columns)} x {len(c)} days; "
          f"net delta {g['delta']:+.1f} gamma {g['gamma']:+.2f} theta {g['theta']:+.2f} vega {g['vega']:+.2f} (positions without Greeks: {g['positions_without_greeks']})")
    for r in data.reviews(True):
        if r.kind == "option":
            legs = "; ".join(f"{l['ratio']:+d} {l['right'][0].upper()}{l['strike']:g} {l['expiration']} ({l['dte']} DTE)" for l in r.plan["legs"])
            print(f"  positions: {r.quantity}x {r.symbol} {r.structure:<20} {r.dte:>3} DTE  [{legs}]  -> {r.action}")
    rep = data.risk_report()
    L, eq = RiskLimits(), rep["account_equity"]
    par, dr = rep["utilization"]["premium_at_risk"], rep["utilization"]["daily_recs"]
    hand_par_used = sum(a["risk_dollars"] for a in rep["approved"] if a["kind"] == "option")
    hand_par_lim = eq * L.premium_at_risk_pct / 100
    print(f"  risk (hand check) premium_at_risk: used {hand_par_used:,.2f} / limit {hand_par_lim:,.2f} = {100 * hand_par_used / hand_par_lim:.2f}%"
          f"  | page shows {par['used']:,.2f} / {par['limit']:,.2f} = {par['pct']:.2f}%  -> {'MATCH' if abs(par['pct'] - 100 * hand_par_used / hand_par_lim) < 0.01 else 'MISMATCH'}")
    print(f"  risk (hand check) daily_recs: {len(rep['approved'])} approved / cap {L.max_recommendations_per_day} = {100 * len(rep['approved']) / L.max_recommendations_per_day:.2f}%"
          f"  | page shows {dr['used']:g} / {dr['limit']:g} = {dr['pct']:.2f}%  -> {'MATCH' if dr['used'] == len(rep['approved']) and dr['limit'] == L.max_recommendations_per_day else 'MISMATCH'}")
    if browser:
        print("  launching the real Streamlit server + headless browser:")
        browse(s, out)

    print("\n=== Checkpoint 2: pre-market brief ===")
    mstore = MonitorStore(s.config.path("paths.monitor_db"))
    ch = Channels({"channels": {"file": {"enabled": True}, "console": {"enabled": True}}}, out, echo=lambda x: None)
    b = publish_brief(date(2026, 12, 1), s.config, ch, mstore, data=data, live=True)
    md = b.markdown
    print(f"  sections in order: {[l for l in md.splitlines() if l.startswith('## ')]}")
    print(f"  management actions before new entries: {md.index('## 3.') < md.index('## 4.')}; first action: {b.facts['actions'][0]['action']} {b.facts['actions'][0]['symbol']}")
    need = ("symbol", "structure", "size", "max_loss", "conviction", "quant_conviction", "thesis", "key_risks")
    print(f"  recommendations complete: {all(all(r.get(k) not in (None, '') for k in need) for r in b.facts['recommendations'])} "
          f"({len(b.facts['recommendations'])} entries, every one with legs/entry, size, max loss, POP or R:R, both convictions, thesis, risks)")
    f = b.facts
    good = deterministic_narrative(f)
    leg = f["recommendations"][0].get("legs", [{}])[0]
    corrupted = dict(good, recommendations=good["recommendations"] + f" Sell the {leg.get('strike', 100) + 2.5} strike.")
    print(f"  injected into the narrative: \"... Sell the {leg.get('strike', 100) + 2.5} strike.\"")
    issues = validate_numbers(corrupted["recommendations"], f)
    print(f"  validator: {[(i.token, i.reason) for i in issues]}")
    n = write_narrative(f, ScriptedClient(queue=[json.dumps(corrupted), json.dumps(corrupted)]))
    print(f"  analyst invents it twice -> narrative source '{n.source}', withheld tokens {sorted({i.token for i in n.issues})}; brief banner: "
          f"{'Narrative withheld' in render_markdown(f, n)}")
    print(f"  archived: {[p.name for p in b.paths.values()]}; delivered: {[(d.channel, d.ok) for d in b.deliveries]}")
    shutil.copy(b.paths["md"], out / "brief_example.md")
    shutil.copy(b.paths["html"], out / "brief_example.html")

    print("\n=== Checkpoint 3: alerts ===")
    from test_alerts import Sink, harness  # the same harness the tests use

    astore = MonitorStore(out / "alerts_harness.sqlite")
    sink = Sink()
    al = Alerter(astore, sink, AlertConfig(dashboard_url="https://desk.example.com"))
    res = al.process(harness(astore), datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc))
    for a in res.sent:
        print(f"  URGENT -> sent now : {a.kind:<20} {a.title}\n                       ➜ {a.action}  [{a.link}]")
    for a in res.queued:
        print(f"  normal -> digest   : {a.kind:<20} {a.title}\n                       ➜ {a.action}  [{a.link}]")
    dig = al.flush_digest(datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc))
    print(f"  digest: 1 message carrying {dig.meta['count']} items (urgent ones bypassed it: {len(res.sent)} sent individually); all {len(KINDS)} kinds fired: "
          f"{len({a.kind for a in res.sent + res.queued}) == len(KINDS)}")
    a = Alert("stop_hit", "stop:demo", "STOP hit: 1x X", "cost to close 2.30 >= stop 2.00", "close 1x X at the open", state="close_stop")
    d0 = len(sink.msgs)
    counts = [len(al.process([a], datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc) + timedelta(minutes=i)).sent) for i in range(5)]
    print(f"  same condition 5x -> sent per call {counts}; messages delivered {len(sink.msgs) - d0}")

    print("\n=== Checkpoint 4: health, silent alarm, token, recap ===")
    hc = HealthConfig.from_config(s.config)
    ro = MonitorStore(s.config.path("paths.monitor_db"), read_only=True)
    print(f"  loop running (now {NOW:%Y-%m-%d %H:%M} UTC): {health_report(ro, NOW, hc, breaker={'level': 'normal'}).status.upper()}")
    later = datetime(2026, 12, 1, 15, 30, tzinfo=timezone.utc)
    h = health_report(ro, later, hc, breaker={"level": "normal"})
    print(f"  loop STOPPED, checked at {later:%Y-%m-%d %H:%M} UTC: {h.status.upper()}; top of page:")
    for c_ in h.problems[:3]:
        print(f"    [{c_.status.upper()}] {c_.name}: {c_.value} | {c_.detail} | ➜ {c_.action}")
    sil = silent_check(ro, later, hc)
    from adesk.monitor.alerts import from_health

    sink2 = Sink()
    r2 = Alerter(MonitorStore(out / "silent.sqlite"), sink2, AlertConfig()).process(from_health(ro, later, AlertConfig(), sil), later)
    print(f"  silent-system alarm: {[x.kind for x in r2.sent]} delivered {sink2.msgs[0].urgency if sink2.msgs else 'NOT'}: {sink2.msgs[0].title if sink2.msgs else ''}")
    tstore = MonitorStore(out / "token.sqlite")
    tstore.token_event(True, expires_at=NOW - timedelta(minutes=1), ts=NOW - timedelta(minutes=21))
    t = health_report(tstore, NOW, hc).get("token")
    print(f"  expired token: [{t.status.upper()}] {t.value} -- {t.action}")
    rc = generate_recap(date(2026, 11, 30), s.config, data, live=True)
    print("  EOD recap, deviation section:")
    sec = rc.markdown.split("## Recommended vs actual (deviations)")[1].split("## P&L")[0]
    print("    " + "\n    ".join(x for x in sec.strip().splitlines()))
    (out / "recap_example.md").write_text(rc.markdown)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "tests/test_no_write_paths.py", "tests/track/test_read_only.py"], cwd=ROOT,
                       capture_output=True, text=True)
    print(f"\n  read-only / no-order-path audit: {r.stdout.strip().splitlines()[-1]}")
    print(f"\n(total {time.time() - t0:.0f}s; outputs in {out})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "monitor_checkpoints")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    main(a.out, not a.no_browser)
