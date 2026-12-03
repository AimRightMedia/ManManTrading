# adesk — regime-aware stock & options recommendation system

> [!IMPORTANT]
> **This system produces recommendations for a human to evaluate. It never places, modifies or cancels an order.**
> It is **not investment advice**. Past backtested performance does not predict future results.
> Options trading can lose more than the premium paid in undefined-risk structures (naked short options) —
> **this system does not use them, and that is deliberate**: every options structure it recommends has a known,
> bounded maximum loss at entry, and an unpaired short leg in your account is flagged as a critical alert.
> Read the [go-live protocol](#go-live-protocol) before acting on any recommendation with real money.

There is **no order path**, and that is an architectural guarantee enforced in code and tests:

- The TradeStation client can only issue HTTP `GET`s, and only on market-data and account-read paths.
- OAuth requests `openid offline_access profile MarketData ReadAccount OptionSpreads` and nothing else.
  - Without `Trade`, the token cannot place an order.
  - Every token response is checked, and a granted `Trade` scope is a fatal error.
- The only write-type requests in the whole package are:
  - the OAuth token request to the sign-in host;
  - notifications you configure (a webhook POST or an email). The webhook sender refuses broker hosts.
- `tests/test_no_write_paths.py` (static analysis) and `tests/integration/test_pipeline_quality.py::test_runtime_execution_absence_every_request_is_a_get` (runtime: every request a full set of cycles makes is a GET) keep it that way.

---

## Architecture

```mermaid
flowchart TD
    subgraph sources [Data, read-only]
        TS[TradeStation v3<br/>quotes · bars · chains · balances · positions · fills]
        PG[Polygon<br/>historical chains, real bid/ask<br/>backtests + performance tracks]
    end
    subgraph loop [run_cycle: premarket · intraday · postclose]
        G{stale-data guards<br/>quote age · chain completeness · feed up}
        SYNC[track: sync positions + fills<br/>reassemble structures · match to recs]
        REG[regime: 5-state HMM<br/>forward filter only]
        MAN[MANAGEMENT of open positions<br/>always first]
        BRK[risk: circuit breakers]
        SCR[universe + screener<br/>regime-weighted factors]
        SIG[signals: equity sleeve]
        STR[structures: defined-risk options<br/>OPEN_DTE_FLOOR = 14]
        AN[analyst LLM<br/>VETO / DOWNGRADE ONLY]
        RANK[rank: normalize · dedupe · diversify · sleeve slots]
        RISK[risk: sizing + every limit<br/>final say]
    end
    subgraph out [Outputs]
        BRIEF[pre-market brief<br/>numbers validated]
        ALERT[alerts<br/>urgent now, rest digested]
        DASH[dashboard<br/>read-only]
        TRK[three tracks<br/>recommended · actual · quant-only]
    end
    YOU((YOU decide,<br/>and place trades yourself))
    TS --> G --> SYNC --> REG --> MAN --> BRK --> SCR --> SIG & STR --> AN --> RANK --> RISK
    PG --> TRK
    RISK --> BRIEF & ALERT & DASH
    MAN --> BRIEF & ALERT
    BRIEF & ALERT & DASH --> YOU
    YOU -. your fills .-> TS
    SYNC --> TRK
```

Stale or failed data **suppresses new recommendations** (for one name, or for the whole cycle) and raises an alert.
Management of open positions still runs.

**Who has authority over what:**

| Layer | Can create ideas | Can resize | Can block |
|---|---|---|---|
| Deterministic engine (signals → structures) | yes | — | — |
| LLM analyst | **no** | **down only** (multiplier ≤ 1) | yes (veto) |
| Risk engine | no | yes (down only) | yes (final) |
| You | — | — | you decide everything |

**Sleeves** are shares of the risk budget, set in `settings.yaml`. Each sleeve runs only in its allowed regimes.

| Sleeve | Budget | What it holds |
|---|---|---|
| `income` | 45% | Defined-risk credit spreads and iron condors |
| `asymmetric` | 35% | Debit spreads and diagonals, reward:risk ≥ 2.5 |
| `equity` | 20% | Stock with ATR stops |

## Directory map

```
.
├── main.py                  CLI (see the CLI reference below)
├── settings.yaml            every tunable, commented; hard ceilings live in code and cannot be loosened here
├── .env.example             secret placeholders (copy to .env; .env is git-ignored)
├── requirements.txt         pinned dependencies (no broker SDK, no pricing library)
├── pytest.ini               test config; the `live` marker = real network, skipped without credentials
├── adesk/
│   ├── pipeline.py          run_cycle(mode), stale-data guards, retry/backoff, Scheduler (the loop), graceful shutdown
│   ├── config.py            settings.yaml + .env overlay, loud validation
│   ├── logging_setup.py     structured, rotating, secret-redacting logs
│   ├── state.py · audit.py  JSON snapshot (atomic) · append-only JSONL audit trail
│   ├── auth/                TradeStation OAuth2, read scopes only, background refresh
│   ├── data/                tradestation.py (live, GET-only) · polygon.py (history) · cache.py · provider.py · calendar.py
│   ├── regime/              features · HMM (forward filter) · rolling engine
│   ├── greeks/              Black-Scholes, IV, chain enrichment, probabilities, structure math
│   ├── universe/            hard gates · factors · regime-weighted screener with hysteresis
│   ├── signals/             equity sleeve: strategies, levels (R:R gate, stops), recommend_equity
│   ├── structures/          rules (DTE floors, hard rules, exit plans) · structure library · options engine
│   ├── analyst/             LLM analyst, point-in-time news, contract enforcement (veto/downgrade only), attribution
│   ├── rank/                normalization · conflicts · diversification · slate
│   ├── risk/                hard ceilings · sizing · portfolio limits · circuit breakers · equity source
│   ├── backtest/            event-driven walk-forward backtester, optimizer
│   ├── track/               broker sync, structure reassembly, matching, three tracks, open-position review
│   ├── report/              pre-market brief (validated), EOD recap, delivery channels
│   └── monitor/             dashboard (Streamlit), health, alerts, monitor store, loop probes
├── scripts/                 checkpoint runners (offline unless noted)
└── tests/
    ├── <module>/            unit tests per module (auth, data, regime, greeks, universe, signals, structures,
    │                        analyst, rank, risk, backtest, track, monitor, report)
    ├── integration/         full loop, resilience, pipeline-wide look-ahead, Greeks, risk stress, execution absence
    └── live/                read-only connectivity tests (marker `live`; skipped cleanly without credentials)
```

Runtime output (git-ignored): `logs/`, `state/` (snapshot, DuckDB stores, audit and decision logs), `cache/`, `reports/`.

## Quick start

Python 3.11+ (developed on 3.13). Steps 1–5 need no credentials.

1. **Clone and install.**
   ```bash
   git clone <repository URL> adesk && cd adesk
   ```
   ```bash
   python -m venv .venv && source .venv/bin/activate
   ```
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the offline test suite.** It makes no network calls. Live tests are skipped and say why.
   ```bash
   python -m pytest -q
   ```
3. **See a full session offline.** No credentials needed: a synthetic market and a fake read-only broker drive the
   real pipeline through pre-market, intraday and post-close. It prints every decision and writes the brief, recap
   and decision log to `demo_session/`.
   ```bash
   python main.py demo
   ```
4. **Fill `.env`.** Copy the example, then replace every placeholder (secrets never go in `settings.yaml`).
   `validate` treats the example's `your-…` placeholders as missing.
   - **Required:** `TS_CLIENT_ID`, `TS_CLIENT_SECRET` and `TS_ACCOUNT_ID` from your TradeStation API key. Register
     the callback `http://localhost:8080`, and keep `TS_ENVIRONMENT=sim` for the paper session.
     `TS_REFRESH_TOKEN` is filled in by step 5.
   - **Required:** `POLYGON_API_KEY`, for historical chains (backtests and the performance tracks). The free tier is
     enough to validate and run the loop.
   - **Required while `analyst.enabled: true`** (the shipped default): `ANTHROPIC_API_KEY`. To run fully deterministic
     with no LLM, set `analyst.enabled: false` in `settings.yaml`. The analyst then passes everything through unchanged.
   ```bash
   cp .env.example .env
   ```
5. **Log in to TradeStation once.**
   - A browser opens. Approve, and `TS_REFRESH_TOKEN` is written to `.env`.
   - A token that was granted `Trade` is refused and not saved.
   - Then confirm the read-only wiring against the real API.
   ```bash
   python main.py login
   ```
   ```bash
   python -m pytest -m live -v
   ```
6. **Review `settings.yaml`, validate, and start the paper session.**
   - Keep `account.equity_source: manual` for paper. Sizing is then a percentage of `manual_equity`, not your real balance.
   - `validate` names every missing key or secret.
   - `run` does one pre-market cycle now. `loop` runs the full schedule: pre-market 08:30, intraday every 30 min,
     post-close 16:15 ET, trading days only. Ctrl-C finishes the current cycle, saves state and exits cleanly.
   - In two more terminals, start the dashboard and schedule the watchdog (cron, every 5 minutes on weekdays).
   ```bash
   python main.py validate
   ```
   ```bash
   python main.py run --mode premarket
   ```
   ```bash
   python main.py loop
   ```
   ```bash
   python main.py dashboard
   ```
   ```bash
   (crontab -l 2>/dev/null; echo "*/5 * * * 1-5 cd $PWD && .venv/bin/python main.py monitor-tick >> logs/monitor-tick.log 2>&1") | crontab -
   ```

The watchdog runs outside the loop on purpose. A loop that has died cannot report its own death. The cron tick can:
it fires the **SYSTEM SILENT** alert when a scheduled cycle fails to complete.

## Hosting it online (Railway)

To run the loop, watchdog and dashboard in the cloud and open the dashboard from anywhere, follow
[`deploy/railway/README.md`](deploy/railway/README.md). The dashboard asks for `ADESK_DASHBOARD_PASSWORD` whenever
that variable is set; the Railway start script refuses to run without it.

## How it works

One pre-market cycle, in order (`adesk/pipeline.py`):

1. **Probe and sync.**
   - Token freshness and feed latency are recorded.
   - Positions, balances and fills are read (GET only).
   - Option legs are reassembled into structures. An unpaired short leg is a CRITICAL alert.
   - Positions are matched to the recommendations that produced them; the deviations are recorded.
2. **Regime.** A 5-state Gaussian HMM runs on the market proxy (`regime/`).
   - States: crash, bear, range, bull, euphoria.
   - It uses the **forward-filtered** probability only, refit on schedule on a rolling window.
   - Bars never extend past the last completed session.
3. **Manage open positions first.** Every position is evaluated against its exit plan: target, stop, time exit and
   the 14-DTE management floor. That plan is re-anchored to your actual fill. This runs even when data is stale.
4. **Circuit breakers.**
   - Day drawdown ≥ 3% halves new sizes. Day drawdown ≥ 5% halts new entries.
   - Drawdown of 18% from peak is a full stop, cleared only by manual reset.
   - The thresholds are code constants. Config may only tighten them.
5. **Screen.** Hard universe gates (price, liquidity, history), then factor scores weighted by regime probability,
   with hysteresis so held names are not churned (`universe/`).
6. **Signal → structure.**
   - **Equity sleeve:** a regime-appropriate strategy, explicit entry/stop/target, and an R:R gate (`signals/`).
   - **Options sleeves:** the chain is checked for completeness, enriched with IV and Greeks, and a defined-risk
     structure is chosen (`structures/`).
   - Every leg must be at least 14 DTE (`OPEN_DTE_FLOOR`), every leg must be liquid, and credit spreads must
     collect at least the minimum credit-to-width.
7. **Analyst.** An LLM reads the candidate and point-in-time news, and may **veto or downgrade only**. The contract
   (`analyst/contract.py`) rejects any output that changes a strike, size or level, raises conviction, or names a
   symbol it was not given.
8. **Rank.** Scores are normalized across sleeves. Conflicts (same name, contradictions) are resolved. Correlation
   clusters and sectors are capped, and slots are allocated by sleeve budget (`rank/`).
9. **Risk.** Sizing is a percentage of equity. Every limit is checked in a fixed order: per name, premium at risk,
   sleeve budget, portfolio delta/vega/gamma, cluster, sector, gross leverage and the daily cap. Each approval is
   added to the portfolio before the next one is checked. The risk layer can always say no.
10. **Output.**
    - The slate goes into the recommendation ledger, including analyst-vetoed candidates (for the quant-only track).
    - The **pre-market brief**: management actions first, then new ideas. Every number in the analyst's prose is
      validated against the engine's data.
    - **Alerts.**
    - **One decision line per symbol** in `state/audit/decisions.jsonl`.

Intraday cycles sync, mark, check exits and alert. The post-close cycle syncs fills, rebuilds the three performance
tracks and delivers the recap.

## CLI reference

All commands accept `--settings PATH` and `--env-file PATH` (defaults: `settings.yaml` and `.env` in the project root).

| Command | What it does |
|---|---|
| `validate` | Load and validate settings + secrets; lists every problem |
| `login` | One-time browser OAuth login (read-only scopes) → `TS_REFRESH_TOKEN` in `.env` |
| `run --mode premarket\|intraday\|postclose` | One cycle now, then exit (exit code 1 if the cycle failed) |
| `loop` | The scheduled loop (trading days, early closes respected, background token refresh, clean Ctrl-C) |
| `demo [--dir D]` | Offline paper session on synthetic data (no credentials) |
| `dashboard [--live]` | Read-only Streamlit dashboard; `--live` reads positions/quotes from the broker (cached) |
| `brief [--date D] [--no-deliver]` | Generate, archive (and deliver) the pre-market brief |
| `recap [--date D]` | End-of-day recap |
| `alerts` | One alert pass (urgent now, the rest into the digest) |
| `health` | Print the health report; exit 1 if anything is red |
| `monitor-tick` | Cron entry point: silent-system alarm, alerts, digest, brief/recap when due |
| `track-sync` | Read-only sync of positions/balances/fills + matching + open-position review |
| `track-report --start --end` | Three tracks, degradation vs backtest, attribution |
| `risk-status` · `risk-reset` | Show breaker state · manual reset of the 18% full stop (typed confirmation) |
| `backfill --start --end [--dry-run]` | Warm the Polygon cache (always dry-run first: it estimates API calls) |
| `backtest --start --end` | Walk-forward backtest (out-of-sample only); writes `reports/backtest_*/summary.json` |
| `optimize --start --end [--write]` | Nested walk-forward parameter search; reports the overfit premium |

## Configuration guide (`settings.yaml`)

Every key is commented in the file. Hard limits (DTE floors, risk ceilings, breaker thresholds, the scope list) are
code constants. A setting that tries to loosen one is a load error.

| Section | Controls | Start with |
|---|---|---|
| `account` | `sim`/`live` host, equity source | `equity_source: manual` for paper |
| `universe` | ticker list or point-in-time membership file, liquidity gates, earnings file | defaults |
| `regime` | HMM states, features, retrain cadence, confidence threshold | defaults |
| `screener` | factor weights per regime, top-N, hysteresis | defaults |
| `sleeves` · `income` · `asymmetric` · `options` · `equity` | budgets, allowed regimes, DTE bands, profit/stop rules, credit-to-width, R:R | defaults |
| `ranker` | slate size, diversification penalties, conflict policy | defaults |
| `risk` | per-trade %, portfolio limits, daily cap, Kelly (off) | defaults (already below the ceilings) |
| `analyst` | on/off, pinned model, budget per run, failure policy | `enabled: false` until you have compared tracks |
| `loop` | quote age, chain completeness, retries | defaults |
| `schedule` | pre-market / intraday / post-close times, calendar | defaults (ET) |
| `delivery` | channels, brief/recap times, alert thresholds, `dashboard_url` | set `dashboard_url` to an address your phone can reach |
| `monitor` | health thresholds, Polygon/analyst daily budgets | defaults |
| `track` | matching tolerances, act window | defaults |
| `backtest` · `optimize` | walk-forward windows, costs, search space | defaults |
| `paths` | where state, logs, audit and stores live | defaults |

---

## Testing

```bash
python -m pytest -q                          # offline suite (default): no network, runs anywhere
```
```bash
python -m pytest -m live -v                  # read-only live connectivity (skips cleanly without credentials)
```
```bash
python -m pytest --cov=adesk --cov-report=term
```

- **Per module:** `tests/<module>/` unit tests.
- **Integration:** `tests/integration/` covers:
  - the full loop on a synthetic market with a mocked broker, in all three modes;
  - the scheduler over a holiday week;
  - injected failures, and shutdown/restart;
  - the pipeline-wide look-ahead invariant;
  - Greeks through the pipeline;
  - a risk stress test;
  - runtime execution absence.
- **Live:** `tests/live/` authenticates and asserts read-only scopes, then pulls bars and a chain, reads the account,
  and pulls a Polygon historical chain.

**The four trust anchors.** The system cannot be trusted if any of these is red:

| Anchor | Tests |
|---|---|
| No look-ahead | `tests/integration/test_lookahead_pipeline.py` (same slate whether the future is absent or garbage, plus a negative control that proves the test can fail); `tests/regime/test_lookahead.py`, `tests/universe/test_factors.py`, `tests/signals/test_strategies.py::test_point_in_time_identical`, `tests/risk/test_sizing.py::test_kelly_point_in_time` |
| Risk caps | `tests/risk/` (every ceiling, every breaker, persistence), `tests/integration/test_risk_stress.py` |
| Analyst contract | `tests/analyst/test_contract.py` (every violation code), `tests/analyst/test_determinism.py`, `tests/integration/test_pipeline_quality.py::test_analyst_inside_the_pipeline_can_only_veto_or_downgrade` |
| Execution absence | `tests/test_no_write_paths.py`, `tests/test_scaffold.py`, `tests/track/test_read_only.py`, `tests/integration/test_pipeline_quality.py::test_runtime_execution_absence_every_request_is_a_get` |

## Operating the loop

**One failure never kills the process:**
- Every cycle and every per-symbol step is isolated. A failure is logged with full context (cycle id, mode, step,
  symbol) and the loop continues.
- Transient errors (5xx, 429, timeouts, connection resets) are retried with exponential backoff, by every consumer of
  the data provider.
- An exhausted Polygon quota is **not** retried. It is reported as a feed failure.

**No recommendations from stale data.** New recommendations are suppressed, with an alert, when any of these holds:
- A daily bar is older than the last completed session.
- During the session, a quote is older than `loop.quote_max_age_seconds`. Outside it, a quote predates the last close.
- A chain is missing, malformed or less than half two-sided.
- The broker feed is down.

Management of open positions **still runs**. If the broker sync itself fails, it uses the last persisted snapshot,
and every line says so.

**Shutdown and restart.**
- On SIGINT or SIGTERM the current cycle finishes, then state is persisted and the loop exits. The saved state covers:
  - regime and positions (replaced, never appended);
  - equity peak, daily P&L and breaker status;
  - recommendation history, which already lives in DuckDB.
- On start, the snapshot is reloaded. If the pre-market cycle was missed today, it runs immediately.
- The breaker state survives restarts. A full stop stays a full stop until `risk-reset`.

**Watch it.** Three places show what the loop is doing:
- The dashboard health bar: heartbeat, token, feeds, quotas, sync age, breaker.
- The `monitor-tick` cron, which runs the silent-system alarm.
- `state/audit/decisions.jsonl`: one line per symbol per cycle, with regime, conviction, sleeve, action and reason.

## Go-live protocol

The tests are the gate, not a formality. Do not skip a step, and do not move on while anything is red.

1. **Green offline suite:** `python -m pytest -q` passes, with all four trust anchors present and green.
2. **Passing integration tests:** `python -m pytest tests/integration -q` passes, and `python -m pytest -m live -v`
   passes against your account. Live tests must *run*, not skip, and must prove the token has no `Trade` scope.
3. **A clean paper cycle.** With `TS_ENVIRONMENT=sim` and `equity_source: manual`, run `python main.py run --mode premarket`:
   - exit code 0, no step errors, and a brief that reads correctly;
   - the dashboard health bar fully green.
4. **Two weeks of paper tracking, acting on nothing.**
   - Run `loop`, `monitor-tick` and the dashboard every trading day.
   - Record recommendations; place no trades.
   - At the end, run `track-report` and compare the recommended track's win rate, average win/loss and drawdown with
     the backtest's `summary.json` using the degradation report.
   - Check whether conviction deciles are predictive at all.
   - If live signal quality is clearly worse than the backtest, stop and investigate.
5. **One month at minimum size.**
   - Act on recommendations yourself at the smallest size the broker allows (or `risk_per_trade_pct` cut to a
     fraction).
   - Keep tracking: the actual track and slippage-vs-assumed show whether your execution matches the model.
6. **Scale gradually.** Increase size only while the degradation report stays within tolerance:
   - win rate within ~2 standard errors of the backtest;
   - realized slippage at most ~1.25× the backtest's fill model;
   - drawdown below the Monte Carlo p95 drawdown.

   Size so that the **Monte Carlo p95 drawdown**, not the backtest's observed drawdown, is a loss you can sit through.

## FAQ

**Why forward filtering and not Viterbi?**
- Viterbi (and HMM smoothing) uses the *whole* sequence, including future bars, to decide the state on each day.
  Yesterday's label can change when today's bar arrives.
- That produces beautiful backtests and no live edge.
- The forward filter uses only data up to and including each day: exactly what you would have known.
- Viterbi appears only in offline plots, and a test fails if it is used anywhere else.

**Why walk-forward?**
- A backtest optimized on the period it reports on measures how well you fit the past, not how well you will trade.
- Walk-forward fits on an in-sample window, freezes the parameters (asserted), and trades the next out-of-sample
  window. Only the stitched out-of-sample curve is reported.
- The optimizer goes further. It runs a deliberately leaky global optimization next to the honest one, and reports
  the gap as the **overfit premium**: how much of any backtest is self-deception.

**Why the DTE floor?**
- Close to expiration, gamma explodes: a small move flips a short option from far out of the money to deep in, and
  pin and assignment risk dominate.
- No position may be *opened* with any leg under 14 DTE (`OPEN_DTE_FLOOR`).
- Any open position at or under 14 DTE gets a close-or-roll action (`MANAGE_DTE_FLOOR`).
- Both are hard-coded literals with no config key, and a test checks that.

**Why can't the analyst originate trades?**
- An LLM is good at reading news for reasons *not* to take a trade: a binary event, a guidance cut.
- It is not a calibrated, backtestable signal, and its errors are confident.
- So it sits *after* the deterministic engine and can only veto or reduce conviction (a multiplier ≤ 1).
- Any attempt to change a strike, size or level, raise conviction, or name a symbol it wasn't given is a contract
  violation, rejected and logged.
- Its value is measured, not assumed: compare the recommended track with the quant-only track.

**Why is there no `Trade` scope?**
- The scope list *is* the security model. A token without `Trade` cannot place an order, whatever any code does.
- A bug, a compromised dependency or a malicious prompt cannot turn this into an execution system.
- The scope list is a code constant, not a setting. Every token refresh is re-checked, and a granted `Trade` scope is
  fatal.

**How do I read the three performance tracks?**

| Track | What it is |
|---|---|
| Recommended | Every recommendation at modeled (mid) prices and risk-layer sizes, managed by the live exit rules. Skipped ideas stay in as shadow positions. What the system said. |
| Actual | Your real fills, sizes, commissions and slippage, manual trades included. What you got. |
| Quant-only | The recommended track with every analyst veto reversed and every multiplier at 1.0. |

- **Recommended − backtest:** is the system still working?
- **Actual − recommended:** are you executing it faithfully (timing, size, slippage, manual trades)?
- **Recommended − quant-only:** is the LLM layer worth its cost?

**What does the Monte Carlo drawdown percentile mean for sizing?**
- The observed drawdown is *one* ordering of your trades. Monte Carlo reshuffles the same trades thousands of times.
- The **p95 max drawdown** is the drawdown exceeded in only 5% of those orderings. It is routinely far larger than the
  observed one.
- Size so that the p95 drawdown is survivable financially and emotionally. If p95 is 25% and you can't sit through
  25%, halve your size. Don't hope for the observed 15%.

## Disclaimer

This software produces trade **recommendations for a human to evaluate**. It is **not investment advice**, is
provided as-is with no warranty, and its authors accept no liability for any trading decision or loss.

Past performance does not predict future results, whether backtested, simulated or paper-tracked. Markets change,
models fail, and data can be wrong.

Options involve substantial risk. Undefined-risk options structures (naked short options) can lose far more than the
premium received. **This system deliberately never recommends them**, and it flags any such position it finds in your
account as critical. Even defined-risk structures can lose their entire maximum loss.

You alone decide whether to trade, and you place every order yourself.

---

# Component reference

## Live data layer (TradeStation)

`adesk.data.tradestation.TradeStationClient` (GET-only) provides `get_bars`, `get_quotes`,
`list_expirations`, `get_strikes`, `nearest_expiration`, `build_chain`, and read-only account
views (`get_balances`, `get_positions`, `get_orders`, `get_historical_orders`). The base URL
follows `TS_ENVIRONMENT` (`sim` / `live`) at call time. Every chain row carries
`spread_pct_of_mid` and a `tradeable` flag from the `universe` thresholds; downstream code must
only use tradeable rows. Live checkpoints: `python scripts/ts_checkpoints.py {1,2,3,4}`.

## Historical data (Polygon, backtests only)

TradeStation has no historical option chains, so the backtester uses Polygon through a
DuckDB cache (`adesk/data/polygon.py`, `adesk/data/cache.py`):

- **Real bid/ask:** each contract's NBBO at 15:45 ET (15 min before early closes) per day, with
  the quote timestamp kept. Days without a quote are recorded as such, never interpolated.
- **Survivorship-safe:** contracts are always listed `as_of` the historical date.
  `survivorship_check()` proves the as-of chain excludes later-listed strikes.
- **Bars:** split-adjusted, **not** dividend-adjusted (flagged in `df.attrs`); stamped at session
  close. Option moneyness uses the *unadjusted* close of that day.
- **Cache:** coverage-tracked, so a fetched range is never requested again; partial overlaps fetch
  only the gaps; today is never marked final.
- **Backfill:** always dry-run first; real bid/ask costs one call per contract per day.
  ```bash
  python main.py backfill --start 2023-01-03 --end 2025-12-31 --dry-run
  ```
  Re-running the same command resumes after an interruption.

## Regime engine

`adesk/regime/` fits a 5-state Gaussian HMM (crash, bear, range, bull, euphoria, ordered by
mean return) on SPY features, retrains monthly on a rolling ~5-year window, and classifies each
bar with the **forward-filtered** posterior only. Viterbi/smoothing is used solely for offline
plots, and a test fails if it appears anywhere else. The look-ahead test requires the regime
for a date to be bit-identical whether later data is absent, present, or replaced with garbage.
Fits run single-threaded so results are exactly reproducible. Models whose lowest state isn't
crash-like (no stress episode in the training window) carry a semantic warning.

## Pricing engine

`adesk/greeks/` computes Black-Scholes-Merton prices and Greeks with a continuous dividend
yield, plus implied vol, using only `scipy.stats.norm`. The data providers supply none of these.

- **Units:** theta is per calendar day, vega per vol point, rho per 1% rate. Put-call parity
  holds to about 1e-13.
- **IV solver:** safeguarded Newton with analytic vega and a bisection fallback, bounded to
  1%–500%. A quote whose vol cannot be identified (below intrinsic, no time value,
  vol-insensitive) returns a reason, never a number.
- **Time:** calendar ACT/365 from the quote's valuation time to 16:00 ET on expiration day.
- **Chain enrichment:** adds IV, Greeks and probability ITM. Rows whose IV fails are marked
  untradeable.
- **Structures:** `structure_economics()` gives credit/debit, max profit/loss, breakevens,
  reward:risk and risk-neutral probability of profit.
- **Rates and dividends:** the risk-free rate and dividend yields come from `pricing` in
  `settings.yaml`; a rate curve can replace the constant without code changes.

## Universe and screener

`adesk/universe/` turns the base list into a short list, tradeability first and edge second:

- **Hard gates, in order:**
  1. exclusions
  2. data present on the date
  3. trailing dollar volume
  4. *unadjusted* price
  5. stock spread
  6. then, for options eligibility, ATM open interest at the target DTE (historically a flagged
     volume proxy, since Polygon has no historical OI)
  7. ATM option spread
- **Factors:** 15 point-in-time factors covering trend, momentum, mean reversion, volatility,
  quality, relative strength, flow and IV. Each is computed from a fixed trailing window, is
  scale-invariant (so split re-adjustment can't leak), and is ranked cross-sectionally.
- **Regime blend:** per-regime weights live in `settings.yaml` (`screener.regime_weights`). The
  composite blends regime scores by the regime *probabilities*; a crash policy returns a
  defensive short list or nothing.
- **Hysteresis:** new names need the top 20% to enter; names already recommended stay while
  above the 60th percentile.
- **Audit:** every run logs every symbol, including the ones screened out and why, to
  `state/audit/screener.jsonl`.
- **Backtests need membership history:** a static ticker list is survivorship-biased for past
  dates. Use `universe.source: membership_file` with dated constituents
  (`config/universe_membership.example.csv`).

## Equity recommendations (Sleeve 3)

`EquityEngine.recommend_equity(candidate, bars, regime, regime_probs)` is the single entry point.
It returns an `EquityRecommendation` carrying direction, conviction, entry type and level (with
an expiry), an ATR stop, a target, R:R, horizon, the strategy that fired and the regime
context. Otherwise it returns `None`, and the rejection with its reason goes to the audit log.

- **Strategy by regime:** `equity.regime_strategies`. Conviction is the probability-weighted
  blend across regimes, using causally smoothed regime probabilities
  (`regime.prob_smoothing_halflife_days`). It is scaled down when the regime is uncertain and
  suppressed below a confidence floor.
- **R:R gate:** no setup is emitted without a stop on the losing side, a sane stop distance and
  R:R of at least `equity.min_reward_to_risk` (2.0).
- **Earnings guard:** swing setups spanning earnings are rejected; position trades are flagged.
- **Trailing stops:** `manage_position()` moves the stop to breakeven at 1R, then trails 2 ATR
  under the high from 1.5R. The stop never loosens.
- **No sizing, no orders:** this layer emits recommendations only.

## Option structures (Sleeves 1 and 2)

`OptionsEngine.propose_structure(underlying, bars, chain, regime, regime_probs, iv_rank)` maps the
regime to structures (`options.regime_structures`) and selects real strikes and expirations by
delta and DTE, from tradeable legs only. It returns `OptionRecommendation`s with legs, economics,
net Greeks, POP, conviction, sleeve and a full exit plan.

- **Always defined risk:** max loss is finite and known at entry. Cash-secured puts are off
  unless enabled and allow-listed.
- **Hardcoded 14-day opening floor:** `OPEN_DTE_FLOOR` in `adesk/structures/rules.py` applies to
  every leg. It is not a setting, and a test fails if anything tries to override it.
- **IV-rank gate:** credit structures need IV rank ≥ 40, otherwise they are swapped for a debit
  alternative (logged); debit structures are refused above 50.
- **Hard rules, each with its own rejection code:** leg spread, leg open interest,
  credit-to-width ≥ 25%, debit R:R ≥ 2.5, earnings.
- **Management:** `evaluate_open_structure()` returns hold, close at profit, close at stop,
  close at the DTE floor, close at the time exit, roll, close on thesis invalidation, or review.
  The 21-DTE exit is mandatory for short premium; a Sleeve 1 position reaching 14 DTE raises a
  critical "rule missed" alert.

## LLM analyst (veto-only)

`review_candidates()` sends the top N quant-approved candidates to a pinned Claude model.
Material comes from a point-in-time `NewsProvider`; nothing published after the as-of cutoff
can reach the analyst.

- **What the analyst can do:** veto a candidate, downgrade its conviction (multiplier in
  [0, 1]), and write a thesis and a list of risks. Nothing else.
- **Enforced in code, not by the prompt:** `apply_analysis` rejects and logs any multiplier
  above 1, any unknown symbol, and any field that would touch strikes, levels, size or
  conviction. It asserts the final conviction never exceeds the quant conviction.
- **Reproducibility:** current models reject temperature, so it comes from the pinned model
  plus a response cache keyed by the input hash. Backtests replay with zero API calls.
- **Cost control:** a call budget and cost ceiling per run.
- **Audit:** every call (full context, raw and parsed output, tokens, cost, latency) goes to
  `state/audit/analyst.jsonl`.
- **Kill switch:** `analyst.enabled: false` makes the layer an exact pass-through.
- **Attribution:** quant and post-analyst conviction are stored side by side, and
  `AttributionStore.analyst_report()` warns if vetoed ideas outperform taken ones.

## The slate (ranking and diversification)

`SlateBuilder.build_slate(as_of, equity_recs, option_recs, decisions, open_positions)` merges both
engines' output into one ranked list for you to act on. Management actions on open positions
come first.

- **Normalisation:** documented in `adesk/rank/normalize.py`. The specified score
  (conviction × R:R × P(win)) is shown, but ranking uses expected value per unit of risk by
  default, because the specified score favours convex debit structures.
- **Conflicts:** contradictions on the same name drop both sides and are logged loudly. Also
  resolved: same-name equity/option pairs, overlapping option structures, a per-underlying
  cap, and correlated near-duplicates.
- **Diversification:** correlation clusters, sector and cluster caps, a concentration penalty,
  and sleeve slot allocation (45/35/20 by count). The slate's beta-weighted delta is reported,
  with a warning when the whole slate is one directional bet.
- **Audit:** every slate is persisted in full, including everything dropped and why;
  `Slate.from_dict` reconstructs it exactly.
- **No sizing, no orders:** the risk layer sizes; nothing places orders.

## Risk layer (sizing, limits, circuit breakers)

Every slate entry passes through `RiskEngine.approve(recommendation, portfolio_state, account_equity, as_of)`.
Nothing reaches you any other way. It returns **approved**, **modified** (trimmed or halved) or **rejected**,
with a size and a reason. The risk layer is always allowed to say no.

- **Sizing is a % of equity, never fixed dollars.** For equities: shares = ⌊equity × 2% × conviction ÷ stop distance⌋.
  For options: contracts = ⌊equity × 1.5% × conviction ÷ max loss⌋, capped at 10 per trade.
  Equity comes from read-only TradeStation balances (`account.equity_source: broker`) or `manual_equity`.
- **Fixed check order** (`adesk/risk/engine.py`): validate → circuit breakers → daily rate limit → sizing →
  per-name → option premium at risk → sleeve budget → delta / vega / gamma → cluster / sector → gross leverage.
  Each limit trims to the largest size that fits; a trim to zero is a rejection naming the limit and amounts.
  Greeks are recomputed after every approval, including pending ones.
- **Sleeve risk budgets** are enforced after sizing: total risk budget 20% of equity, split income 45 /
  asymmetric 35 / equity 20.
- **Kelly overlay** (off by default): a quarter-Kelly estimate from trades closed on or before the sizing date.
  It is inactive below 30 closed trades. It can only reduce size, and a negative measured edge sizes the sleeve to zero.
- **Circuit breakers** (persisted in `state/state.json` and checked before every recommendation):
  - 3% daily drawdown: sizes are halved.
  - 5% daily drawdown: no new entries today.
  - 18% from peak: **full stop** until a manual reset.
  Management actions always flow; while entries are blocked, a roll becomes a close.
  - `python main.py risk-status` shows the breaker state.
  - `python main.py risk-reset` clears a full stop. It requires typing an exact confirmation phrase, re-bases the peak, and logs the reset.
- **Hard ceilings live in code** (`adesk/risk/limits.py`), not only in YAML. `settings.yaml` may only make them stricter,
  and a looser value fails `python main.py validate`. Ceilings: risk/trade 4%, option max loss 3%,
  premium at risk 40%, per name 25%, cluster 40%, sector 35%, leverage 1.0× cash / 1.5× margin,
  breakers 3 / 5 / 18%.
- **DTE floor pass:** open structures within 3 days of the 14-day manage floor are flagged, and those at it are flagged to close.
- Each run writes a `RiskReport` that shows utilization against every limit, breaker status and every rejection.
  Every decision is audited.
  Checkpoints: `python scripts/risk_checkpoints.py`.

## Backtester (walk-forward, out-of-sample only)

`python main.py backtest --start 2019-01-02 --end 2025-12-31` replays the whole live pipeline on Polygon history.
Only the stitched **out-of-sample** curve is reported. In-sample numbers are kept only to measure how much they degrade.

- **Event-driven:** decisions are made at each bar's close; equities fill at the next open and option legs at the next
  session's real bid/ask. A fill stamped at or before its decision raises `SameBarFillError`.
- **No look-ahead:** the decision side only sees a guarded provider, and asking it for anything dated after the bar raises `LookAheadError`.
- **Options:**
  - Every leg fills at mid ± 25% of the half-spread against you (50% for spreads wider than 10% of mid), plus commission.
  - Positions are re-marked and Greeks recomputed every day.
  - At expiry, OTM legs expire and ITM legs are exercised or assigned. Leftover shares (pin risk) are sold at the next open, gap included.
  - Exits use the structure engine's own rules, rebuilt from actual fill prices: 50% of credit, 2× credit stop, 21-DTE exit, and Sleeve 2's own time exit.
- **Missing quotes:** an entry with no quote is skipped and logged. Alternatively, `missing_chain_policy: reprice` prices it with Black-Scholes and flags the trade.
  An open position without a quote is managed on a flagged model mark, and its exit waits until real quotes return. Nothing is silently interpolated.
- **Costs** are paid inside the equity curve on every fill (`backtest.costs` in `settings.yaml`).
- **Walk-forward:** each fold fits the HMM on data up to the in-sample end and tries every `walk_forward.grid` configuration in-sample.
  It then trades the best configuration out-of-sample with **frozen** parameters; any change mid-segment raises `ParameterFreezeError`.
  All three sleeves and the risk layer run together on one continuous book.
- **Analyst:** `disabled`, or `fixture` (cached point-in-time decisions dated on the decision day). A live analyst is refused.
- **Report:** `reports/backtest_*/report.txt` contains:
  - out-of-sample metrics vs SPY buy-and-hold over the identical sessions;
  - breakdowns by regime (the regime acted on), by sleeve (with correlation) and by month;
  - options stats (premium captured vs paid, DTE held, assignments, % of max profit);
  - an overfit diagnostic (parameters tuned, IS→OOS degradation, deflated Sharpe);
  - a list of where the system underperforms;
  - a SUSPECTED LEAK warning if OOS CAGR exceeds the 60% top of the design range.
- Checkpoints (synthetic market, offline): `python scripts/backtest_checkpoints.py [--quick]`.

## Optimization (tune as little as possible)

`python main.py optimize --start 2019-01-02 --end 2025-12-31` searches the small space in `optimize.search_space` and reports how much of any improvement is real.
It writes `settings.yaml` only with `--write`, keeping a backup and adding a provenance header.

- **Objective:** CAGR / max(max drawdown, 5%). A configuration whose drawdown reaches the 18% full-stop ceiling, or that has fewer than `min_trades` trades, is **invalid**: it is excluded, not just ranked low.
- **Search space:**
  - At most `max_dimensions`; the code hard cap is 8, and the harness and `validate` refuse a larger space.
  - Each dimension's default equals the live setting, so "defaults" means the never-optimized baseline.
  - `budget` configurations are drawn once, so every fold scores the same set. That count is the trial count in the deflated Sharpe.
  - Every evaluation is logged to `evaluations.jsonl`.
- **Nested walk-forward:** candidates are scored on each in-sample window only, and the winner trades the next out-of-sample window frozen.
  Two baselines run over the identical sessions:
  - fixed defaults, never optimized;
  - the leaky global optimum, chosen on the same data it is scored on.

  **leaky − nested = the overfit premium.** When nested does not clearly beat the defaults (paired block bootstrap), the report recommends the defaults.
- **Variants:** horizons (swing / position / blended) and structures (Sleeve 1: put credit only / condors only / regime-selected;
  Sleeve 2: debit verticals / diagonals / regime-selected). Each goes through the same nested harness. The report shows trade counts, turnover,
  per-regime returns, and whether each difference is distinguishable from noise.
- **Robustness:**
  - A sensitivity surface for every dimension (PNG), flagging narrow peaks and inert parameters.
  - Stress windows: the 2020 crash, 2022, and a vol spike and low-vol grind found in the data.
  - Monte Carlo trade-order resampling. **Plan around the 95th-percentile drawdown, not the observed one.**
- Speed: screener factor tables and enriched chains depend only on point-in-time data, so they are computed once and shared across configurations.
  Rebalancing follows a fixed calendar, and evaluations run in parallel.
- Checkpoints (synthetic data, offline): `python scripts/optimize_checkpoints.py [--quick]`.
  They write `reports/optimize_checkpoints/settings.optimized.yaml` and **never touch the live settings.yaml**.
  Parameters optimized on synthetic data are refused for the live file.

## Position tracking and attribution (read-only)

This layer measures three different things: what the system said, what you did, and what you got.
It only ever calls GET endpoints: balances, positions and historical orders.
It refuses a token that carries the `Trade` scope before reading anything.

- **Sync**: `python main.py track-sync` runs one cycle.
  - Fetches balances and positions and parses the option symbols (both TradeStation and OCC forms).
  - Reassembles the legs into structures: verticals, iron condors, diagonals/calendars, covered calls and cash-secured puts.
  - Flags any unpaired short leg as **CRITICAL** (naked risk). The command exits with code 2 when one exists.
  - Pulls filled orders and reconciles against the last snapshot: new, closed, size change, manual.
  - Reviews every open position.
  - Everything is persisted to `state/track.duckdb`.
- **Fills are kept locally.** The broker only returns about 90 days of order history, so the local DuckDB file is the long-term record.
  Sync at least every 60 days; the sync warns when a gap means some fills can no longer be retrieved.
- **Matching** scores each position against every recommendation on:
  - symbol, direction and structure shape;
  - strike and expiration proximity;
  - timing (a fill can't come before its recommendation and must be within 10 days of it);
  - size similarity, which only breaks ties between near-identical recommendations.

  Each match records its deviation: strike, size versus the risk layer's size, entry price versus the modeled price, and delay.
  A position below the confidence threshold is *manual*. A recommendation never acted on is *skipped* and stays in the recommended track as a shadow position.
  Thresholds are under `track.match` in settings.yaml.
- **Three tracks** (`python main.py track-report --start … --end …`):
  - *recommended*: every recommendation, at modeled prices and risk-layer sizes, managed by the live exit rules.
  - *actual*: built only from the fills, using FIFO lots per instrument. Uses real prices, sizes, commissions and slippage, and includes manual trades.
  - *quant-only*: the recommended track with analyst vetoes reversed and every multiplier set to 1.0.

  All three are marked with the same prices and reported with the backtester's metric set.
- **Degradation report**: realized win rate, average win and loss, and slippage per trade.
  These are compared with the latest backtest's `summary.json` (written by `main.py backtest`) and with its fill model.
  The report also gives the execution gap (actual vs recommended) and the analyst's value (recommended vs quant-only).
- **Attribution** on the actual track: by sleeve, regime, strategy, symbol and conviction decile.
  It states plainly whether conviction predicts return on risk.
- **Open-position review**: hold, close at target, close at stop, close at the DTE floor, roll, adjust the stop, or close a naked leg, each with a reason.
  A matched position's exit plan is re-anchored to your actual fill.
  Alerts fire for: past target, past stop, inside `MANAGE_DTE_FLOOR`, unpaired leg, and unmatched position. Nothing is closed automatically.
- New recommendations enter the ledger through `adesk.track.recs.ingest_slate`: the slate, the risk decisions, and the vetoed candidates with their quant-only size.
- Checkpoints (offline: fake account plus a synthetic history and a simulated imperfect trader): `python scripts/track_checkpoints.py [--quick]`.

## Dashboard, brief, alerts, health (monitoring layer)

Nothing in this layer can trade. The dashboard reads the state snapshot, the audit log, the DuckDB stores (read-only), the SQLite monitor store and, with `--live`, the GET-only broker client. Reads are cached for 30 s by default.

- **Dashboard:** `python main.py dashboard [--live]` (Streamlit). Pages:
  - Overview: regime and probabilities, the three equity curves, today's P&L, net Greeks, and utilization gauges.
  - Recommendations: management actions first, then the ranked slate with full details, thesis and key risks.
  - Positions: legs, DTE, Greeks, exit plan, distance to target and stop, and the matched recommendation.
  - Risk: every limit as a percentage bar, the breaker, cluster map, sector exposure and the full rejection log.
  - Regime: history against the proxy, the probability vector, the transition matrix, and time in regime vs its average.
  - Performance: the three tracks, attribution, degradation vs backtest, and analyst value.
  - Audit: searchable history with full input snapshots and drop reasons.

  Every page starts with the **health bar**, with problems shown first in red:
  - cycle and heartbeat age, token freshness, both feeds;
  - Polygon quota and analyst spend against budget;
  - last broker sync and breaker state.

  Pages are deep-linkable (`/?page=positions`), which is what alert links use.
- **Pre-market brief:** `python main.py brief` (scheduled at `delivery.premarket_brief_time`).
  - The sections are fixed and built from engine output: regime → portfolio → **management actions with deadlines** → new recommendations with full details → risk flags and catalysts → yesterday.
  - The LLM analyst writes only the short narrative paragraphs.
  - **Every number and date in that prose is checked against the engine's data.** An invented value triggers one retry naming it. If it happens again, a deterministic narrative replaces the prose and the brief says so.
  - Each brief is archived under `reports/briefs/` (`.md`, `.html` and `facts.json`) and delivered to the enabled channels.
- **Alerts** only for decisions due today. Each alert carries the action to take and a dashboard link.
  - **Urgent, sent immediately:** stop hit, breaker trip, unpaired leg, limit breach, token failure, system silent.
  - **Batched into one digest** (at most every `digest_interval_minutes`): profit target, DTE floor, high-conviction new idea, feed failure, high-confidence regime change.
  - A condition alerts once per `dedupe_hours`, unless its state worsens.
  - A per-hour cap on urgent sends folds any overflow into the digest.
  - Channels: console, file, Slack, Discord, a generic webhook, and email. URLs and credentials come from env vars.
  - The webhook sender refuses non-HTTPS URLs and any broker host. This is checked by the no-write-path audit test.
- **Recap:** `python main.py recap` covers what was recommended and what you took, P&L by position and sleeve, recommended-vs-actual deviations, and flags for tomorrow.
- **The silent-system alarm must not depend on the loop it watches.** Run `python main.py monitor-tick` from cron every ~5 minutes on trading days. Each tick:
  - computes the latest cycle the schedule expected;
  - fires an urgent alert if no heartbeat covers it;
  - flushes the digest;
  - publishes the brief or recap when they're due.
- **Loop-side:** the main loop calls `adesk.monitor.probes.record_cycle(store, kind, client=…, polygon=…)` after every cycle. It records a heartbeat, token freshness, feed latency and quota use.
- **Checkpoints** (offline; launches the real Streamlit server and screenshots every page): `python scripts/monitor_checkpoints.py`.

## Audit trail and state

- `state/audit/decisions.jsonl` — one structured decision line per symbol per cycle (regime, conviction, sleeve, action, reason).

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
