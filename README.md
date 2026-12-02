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
> - OAuth requests exactly `openid offline_access profile MarketData ReadAccount OptionSpreads`.
>   **The scope list is the security model**: without `Trade`, the issued token is
>   structurally incapable of placing an order. Every token response (login and every
>   20-minute refresh) is checked, and a granted `Trade` scope is a fatal error
>   (`adesk/auth/tradestation_oauth.py`). The scope list is a code constant, not a setting.
> - The only HTTP POST in the package goes to the sign-in host's `/oauth/token`;
>   `tests/test_no_write_paths.py` audits the AST to keep it that way.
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
│   ├── data/                tradestation.py (live) · polygon.py (history) · cache.py (DuckDB)
│   │                        calendar.py · provider.py (DataProvider protocol) · backfill.py
│   ├── regime/              features.py · hmm_regime.py (forward filter) · engine.py (rolling)
│   ├── greeks/              black_scholes.py (price, Greeks, IV) · chain.py (enrich, smile, IV rank)
│   │                        probability.py · structure_math.py (legs, economics, selection) · rates.py
│   ├── universe/            universe.py (hard gates) · factors.py · screener.py (regime blend, hysteresis)
│   │                        sources.py (membership, earnings) · iv_history.py
│   ├── signals/             equity sleeve: strategies.py (trend, mean reversion, momentum, defensive)
│   │                        levels.py (R:R gate, trailing stops) · equity.py (recommend_equity) · indicators.py
│   ├── structures/          rules.py (14-DTE floor constant, hard rules, exit plans) · library.py (structures)
│   │                        engine.py (propose_structure, evaluate_open_structure)
│   ├── analyst/             news.py (point-in-time) · context.py · analyst.py (LLM, cache, validation)
│   │                        contract.py (veto/downgrade-only enforcement) · attribution.py · client.py
│   ├── risk/                sizing, limits, circuit breakers
│   ├── rank/                normalize.py (common score) · conflicts.py · diversify.py (clusters, caps, slots)
│   │                        slate.py (build_slate, management first, audit + exact reconstruction)
│   ├── backtest/            walk-forward on real historical bid/ask
│   ├── track/               position sync + exit alerts
│   ├── report/              pre-market brief + alert delivery
│   └── monitor/             Streamlit dashboard + health checks
├── scripts/                 live checkpoint runners (TradeStation, Polygon, regime)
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
3. **Create your `.env` and log in to TradeStation once.** Fill in `TS_CLIENT_ID`,
   `TS_CLIENT_SECRET`, `TS_ACCOUNT_ID`, `POLYGON_API_KEY`, `ANTHROPIC_API_KEY` (keep
   `TS_ENVIRONMENT=sim`), then run the browser login. It catches the redirect on
   `http://localhost:8080` (register that callback on your API key), writes
   `TS_REFRESH_TOKEN` to `.env`, and refuses any token that was granted `Trade`.
   ```bash
   cp .env.example .env
   ```
   ```bash
   python main.py login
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
