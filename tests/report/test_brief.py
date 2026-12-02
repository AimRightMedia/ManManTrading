"""Phase 2 / CHECK 2: the pre-market brief -- ordering, completeness, number validation, archive + delivery."""

from __future__ import annotations

import json
from datetime import date

import pytest

from adesk.analyst.client import ScriptedClient
from adesk.monitor.data import DashboardData
from adesk.monitor.store import MonitorStore
from adesk.report.brief import (allowed_values, brief_due, deterministic_narrative, generate_brief, publish_brief, validate_numbers,
                                write_narrative)
from adesk.report.channels import Channels
from monitor_session import NOW
from track_fakes import FakeBroker

DAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def data(session):
    return DashboardData(session.config, client=FakeBroker().client, account_id="SIM1234567", now=lambda: NOW)


@pytest.fixture(scope="module")
def brief(session, data):
    return generate_brief(DAY, session.config, data=data, live=True)


def _good(facts):
    """What a well-behaved analyst writes: prose that reuses the facts' numbers verbatim."""
    d = deterministic_narrative(facts)
    r0 = facts["recommendations"][0]
    d["recommendations"] = f"The top idea is {r0['symbol']} with a max loss of ${r0['max_loss']} and conviction {r0['conviction']}."
    return d


def test_actions_come_before_new_entries(brief):
    md = brief.markdown
    assert md.index("## 3. Management actions") < md.index("## 4. New recommendations")
    acts = brief.facts["actions"]
    assert acts and acts[0]["action"] == "close_naked" and all(a["deadline"] for a in acts)      # most urgent first, each with a deadline


def test_every_recommendation_is_complete(brief):
    recs = brief.facts["recommendations"]
    assert [r["rank"] for r in recs] == sorted(r["rank"] for r in recs) and recs
    for r in recs:
        base = ("symbol", "sleeve", "structure", "conviction", "quant_conviction", "thesis", "key_risks", "max_loss")
        assert all(r.get(k) not in (None, "") for k in base), r
        if r["kind"] == "option":
            assert r["legs"] and all(l["strike"] and l["expiration"] for l in r["legs"]) and r["prob_profit"] and r["exit_plan"]
        else:
            assert r["entry"] and r["stop"] and r["target"] and r["reward_to_risk"]
        assert f"#{r['rank']} {r['symbol']}" in brief.markdown


def test_deterministic_narrative_passes_validation(brief):
    assert brief.narrative.source == "deterministic" and brief.validated


def test_validator_catches_injected_wrong_numbers(brief):
    f = brief.facts
    r0 = f["recommendations"][0]
    leg = r0["legs"][0] if r0["kind"] == "option" else None
    bad_strike = (leg["strike"] + 2.5) if leg else r0["entry"] + 1.23
    clean = f"The top idea is {r0['symbol']} at conviction {r0['conviction']}."
    assert validate_numbers(clean, f) == []
    corrupted = clean + f" Sell the {bad_strike} strike."
    issues = validate_numbers(corrupted, f)
    assert [i.token for i in issues] == [str(bad_strike)]
    assert validate_numbers("Expiration is 2027-03-19.", f)[0].reason == "date not in the engine data"
    assert validate_numbers("Confidence is 97%.", f)                                            # a percentage the engine never produced
    assert not validate_numbers(f"Net delta is {f['portfolio']['net_delta']}.", f)


def test_llm_narrative_with_invented_number_is_retried_then_withheld(brief):
    f = brief.facts
    good = _good(f)
    lie = dict(good, recommendations=good["recommendations"] + " Use the 412.5 strike for a better fill.")
    # 1) the analyst lies once, then corrects itself -> analyst prose accepted, the lie is recorded
    c = ScriptedClient(queue=[json.dumps(lie), json.dumps(good)])
    n = write_narrative(f, c)
    assert n.source == "analyst" and n.attempts == 2 and [i.token for i in n.issues] == ["412.5"]
    assert "412.5" in c.calls[1]["messages"][-1]["content"]                                     # the retry names the offending token
    # 2) the analyst keeps lying -> deterministic narrative, and the brief says why
    n2 = write_narrative(f, ScriptedClient(queue=[json.dumps(lie), json.dumps(lie)]))
    assert n2.source == "deterministic" and {i.token for i in n2.issues} == {"412.5"}
    from adesk.report.brief import render_markdown

    md = render_markdown(f, n2)
    assert "Narrative withheld" in md and "412.5" in md.split("## 1.")[0] and "412.5" not in md.split("## 1.")[1]


def test_facts_numbers_include_engine_strings(brief):
    nums, dates = allowed_values(brief.facts)
    assert any(abs(x - 0.53) < 1e-9 for x in nums)              # from the SPY action's engine-written reason text
    assert date(2026, 12, 18) in dates


def test_publish_archives_and_delivers(session, data, tmp_path):
    store = MonitorStore(tmp_path / "m.sqlite")
    sent = []
    cfg = session.config
    ch = Channels({"channels": {"console": {"enabled": True}, "file": {"enabled": True}, "webhook": {"enabled": True, "url_env": "HOOK"}}},
                  tmp_path, session=type("S", (), {"post": lambda self, url, json, timeout: sent.append((url, json)) or type("R", (), {"status_code": 200})()})(),
                  environ={"HOOK": "https://hooks.example.com/abc"}, echo=lambda s: None)
    b = publish_brief(DAY, cfg, ch, store, data=data, live=True)
    assert b.paths["md"].exists() and b.paths["html"].exists() and "<table>" in b.paths["html"].read_text()
    assert json.loads(b.paths["facts"].read_text())["facts"]["day"] == "2026-12-01"
    assert {d.channel for d in b.deliveries if d.ok} == {"console", "file", "webhook"}
    assert sent and sent[0][0] == "https://hooks.example.com/abc" and sent[0][1]["kind"] == "brief"
    idx = store.archive_index("premarket_brief")
    assert list(idx["day"]) == ["2026-12-01"]
    assert len(store.frame("SELECT * FROM deliveries WHERE kind='brief'")) == 3


def test_brief_schedule(session, tmp_path):
    from datetime import datetime, timezone

    store = MonitorStore(tmp_path / "m.sqlite")
    cfg = session.config
    assert brief_due(datetime(2026, 12, 1, 13, 40, tzinfo=timezone.utc), cfg, store) is None          # 08:40 ET: not yet
    assert brief_due(datetime(2026, 12, 1, 13, 50, tzinfo=timezone.utc), cfg, store) == date(2026, 12, 1)
    store.archive("2026-12-01", "premarket_brief", tmp_path / "x.md")
    assert brief_due(datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc), cfg, store) is None           # already archived
    assert brief_due(datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc), cfg, store) is None           # Saturday
