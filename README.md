# adesk — regime-aware stock & options recommendation system

> [!IMPORTANT]
> **This system produces recommendations only. You are the execution layer.**
>
> adesk reads market data and produces a ranked list of trade *ideas* plus a monitoring
> dashboard. It never submits, modifies, or cancels an order, and it never will.
> There is **no `execution/` module**. That is an **architectural guarantee, not an
> omission**. It is enforced in code and in tests:
>
> - The TradeStation client allows only HTTP `GET`, and only on market-data and
>   account-read paths (`adesk/data/tradestation.py`).
> - OAuth asks only for read scopes (`adesk/auth/tradestation_oauth.py`).
> - `tests/test_scaffold.py` fails the build if any module in the package mentions the
>   broker's order-placement endpoint token, or if a module named `execution` appears.
>
> Every trade you place is your decision, placed by you, in your broker's own interface.

**Status:** scaffold only. Infrastructure (config, logging, state, audit) works. Every
trading module is a typed stub that raises `NotImplementedError`.

---

## Architecture

```
                ┌───────────────────────── settings.yaml (every tunable) + .env (secrets)
                ▼
  TradeStation v3 (read-only) ──┐      Polygon.io (historical chains, real bid/ask)
   quotes, bars, chains,        │                 │
   balances, positions          ▼                 ▼
                          ┌──────────── data/ (+ DuckDB cache) ───────────┐
                          ▼                                               ▼
   risk: circuit breakers ──► regime/ (HMM, 5 states) ──► universe/ ──► signals/ + greeks/
                                                                          │
                                                                          ▼
                                                       structures/ (defined-risk only)
                                                                          │
                                       analyst/ (LLM, VETO-ONLY) ◄────────┤
                                                                          ▼
                                                  risk/ (sizing + every limit, final say)
                                                                          │
                                                                          ▼
                                                    rank/ (sleeve budgets, daily cap)
                                                                          │
               audit.jsonl ◄── audit / state ◄────────────────────────────┤
                                                                          ▼
                                           report/ (pre-market brief, alerts)  monitor/ (dashboard)
                                                                          │
                                                                          ▼
                                                           YOU (decide, and place the trade yourself)
                                                                          │
                                         track/ (reads your positions, raises exit *alerts*)
```

**Who has authority over what:**

| Layer | Can create ideas | Can resize | Can block |
|---|---|---|---|
| Deterministic engine (signals → structures) | yes | — | — |
| LLM analyst | **no** | **no** | yes (veto only) |
| Risk engine | no | yes (down only) | yes (final) |
| You | — | — | you decide everything |

**Sleeves** (shares of the risk budget, set in `settings.yaml`): `income` 45% (defined-risk
credit spreads / iron condors), `asymmetric` 35% (debit spreads, reward:risk ≥ 2.5),
`equity` 20% (long stock with ATR stops). Each sleeve only runs in its allowed regimes.

## Directory map

```
.
├── main.py                  CLI: validate | run | backtest
├── settings.yaml            every tunable, commented, conservative defaults
├── .env.example             secret placeholders (copy to .env, never commit)
├── requirements.txt         pinned dependencies (no TradeStation SDK, no pricing library)
├── pytest.ini
├── adesk/
│   ├── __init__.py          package + architectural guarantee
│   ├── config.py            settings.yaml + env overlay, loud validation
│   ├── logging_setup.py     structured, rotating, secret-redacting logs
│   ├── state.py             JSON snapshot + DuckDB recommendation history
│   ├── audit.py             append-only JSONL audit trail
│   ├── schemas.py           shared dataclasses (the contracts between stages)
│   ├── pipeline.py          run orchestration (stub)
│   ├── auth/                TradeStation OAuth2, read scopes only
│   ├── data/                tradestation.py · polygon.py · cache.py
│   ├── regime/              HMM regime classifier
│   ├── greeks/              Black-Scholes on scipy.stats
│   ├── universe/            liquidity screening
│   ├── signals/             per-sleeve signals
│   ├── structures/          defined-risk structure construction
│   ├── analyst/             LLM reviewer, veto-only, own audit log
│   ├── risk/                sizing, limits, circuit breakers
│   ├── rank/                cross-sleeve ranking
│   ├── backtest/            walk-forward on real historical bid/ask
│   ├── track/               position sync + exit alerts
│   ├── report/              pre-market brief + alert delivery
│   └── monitor/             Streamlit dashboard + health checks
└── tests/                   mirrors adesk/ ; test_scaffold.py is the smoke test
```

Runtime output (git-ignored): `logs/`, `state/` (snapshot, history DB, audit logs),
`cache/`, `reports/`.

## Quick start

1. **Clone and enter the project; use Python 3.11+.**
   ```bash
   python -m venv .venv
   ```
   ```bash
   source .venv/bin/activate
   ```
2. **Install the pinned dependencies.**
   ```bash
   pip install -r requirements.txt
   ```
3. **Create your `.env` from the template** and fill in real values (TradeStation app
   credentials and refresh token, account id, Polygon key, Anthropic key). Keep
   `TS_ENVIRONMENT=sim` to start.
   ```bash
   cp .env.example .env
   ```
4. **Review `settings.yaml`.** Defaults are conservative and paper-ready
   (`account.equity_source: manual` with $25k). Change behavior here, not in Python.
5. **Validate the configuration.** This fails loudly and names every missing key or secret.
   ```bash
   python main.py validate
   ```
6. **Run the test suite.** No test makes a network call.
   ```bash
   pytest --cov=adesk
   ```

## Audit trail and state

- `state/audit/recommendations.jsonl` — one JSON line per recommendation ever produced,
  with the full input snapshot: regime and probabilities, features, quant score, LLM input
  and output, risk verdict. Opened in append mode only; there is no API to rewrite it.
  Never edit or delete it.
- `state/audit/analyst.jsonl` — the analyst's own append-only log of prompts and responses.
- `state/state.json` — last regime, tracked positions, equity peak, daily P&L, breaker flags
  (written atomically).
- `state/history.duckdb` — queryable recommendation history.

## Design rules for future work

- Everything tunable goes in `settings.yaml`; add it to `REQUIRED_SETTINGS` in
  `adesk/config.py` if the system cannot run without it.
- Use `adesk.logging_setup.get_logger(__name__)` everywhere.
- Options structures must be defined-risk (`DEFINED_RISK_STRUCTURES` in `adesk/schemas.py`).
- The analyst returns `pass` or `veto`, and nothing else.
- Never add code that places, changes, or cancels orders. The tests will fail, and that is intended.
