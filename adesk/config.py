"""Configuration loader and validator.

``settings.yaml`` holds every tunable (no secrets). Secrets come from the
process environment, optionally seeded from a ``.env`` file. :func:`load_config`
merges the two, validates everything, and fails loudly with one error that
names *every* missing or invalid item, not just the first.

Precedence for secrets: real environment variables > ``.env`` file.
The ``.env`` file is read without mutating ``os.environ``.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH: Path = PROJECT_ROOT / "settings.yaml"
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"

#: Values copied from .env.example start with this; they count as missing.
PLACEHOLDER_PREFIX = "your-"

#: Secrets that must always be present.
REQUIRED_SECRETS: tuple[str, ...] = (
    "TS_CLIENT_ID",
    "TS_CLIENT_SECRET",
    "TS_REFRESH_TOKEN",
    "TS_ACCOUNT_ID",
    "POLYGON_API_KEY",
)

#: Secrets required only when a feature is enabled: name -> settings flag.
CONDITIONAL_SECRETS: dict[str, str] = {
    "ANTHROPIC_API_KEY": "analyst.enabled",
}

VALID_TS_ENVIRONMENTS: frozenset[str] = frozenset({"sim", "live"})
VALID_EQUITY_SOURCES: frozenset[str] = frozenset({"broker", "manual"})
SLEEVE_NAMES: tuple[str, ...] = ("income", "asymmetric", "equity")

#: Every settings key that must exist (dotted paths into settings.yaml).
REQUIRED_SETTINGS: tuple[str, ...] = (
    "account.environment",
    "account.account_id_env",
    "account.equity_source",
    "account.manual_equity",
    "auth.redirect_uri",
    "auth.refresh_margin_seconds",
    "auth.proactive_refresh_after_seconds",
    "pricing.risk_free.source",
    "pricing.dividend_yields",
    "universe.source",
    "universe.min_avg_dollar_volume",
    "universe.min_price",
    "universe.min_option_open_interest",
    "universe.max_bid_ask_spread_pct_of_mid",
    "universe.max_names_per_sector",
    "universe.max_equity_spread_pct",
    "universe.option_gate_target_dte",
    "screener.top_n",
    "screener.hysteresis.enter_rank",
    "screener.hysteresis.exit_rank",
    "screener.regime_weights",
    "regime.n_states",
    "regime.labels",
    "regime.proxy",
    "regime.features",
    "regime.train_lookback_days",
    "regime.min_train_days",
    "regime.retrain_frequency",
    "regime.min_confidence",
    "sleeves.income.enabled",
    "sleeves.income.allocation_pct",
    "sleeves.asymmetric.enabled",
    "sleeves.asymmetric.allocation_pct",
    "sleeves.equity.enabled",
    "sleeves.equity.allocation_pct",
    "income.short_delta_min",
    "income.short_delta_max",
    "income.dte_min",
    "income.dte_max",
    "income.profit_target_pct_of_max_credit",
    "income.time_exit_dte",
    "income.min_credit_pct_of_width",
    "income.min_iv_rank",
    "asymmetric.long_leg_delta_min",
    "asymmetric.long_leg_delta_max",
    "asymmetric.short_leg_delta_min",
    "asymmetric.short_leg_delta_max",
    "asymmetric.dte_min",
    "asymmetric.dte_max",
    "asymmetric.min_reward_to_risk",
    "asymmetric.time_exit_dte",
    "asymmetric.profit_target_pct_of_max_profit",
    "options.regime_structures",
    "equity.atr_period",
    "equity.atr_stop_multiple",
    "equity.trailing_stop.enabled",
    "equity.regime_strategies",
    "equity.min_reward_to_risk",
    "equity.confidence_threshold",
    "ranker.rank_by",
    "ranker.max_per_cluster",
    "ranker.max_per_sector",
    "risk.per_trade_equity_risk_pct",
    "risk.max_loss_per_option_structure_pct",
    "risk.per_name_cap_pct",
    "risk.total_premium_at_risk_pct",
    "risk.max_portfolio_delta_pct",
    "risk.max_portfolio_vega_pct",
    "risk.max_portfolio_gamma_pct",
    "risk.sector_cap_pct",
    "risk.correlated_cluster_cap_pct",
    "risk.gross_leverage_cap",
    "risk.max_recommendations_per_day",
    "risk.circuit_breakers.daily_halve_drawdown_pct",
    "risk.circuit_breakers.daily_halt_drawdown_pct",
    "risk.circuit_breakers.peak_full_stop_drawdown_pct",
    "risk.account_type",
    "risk.total_risk_budget_pct",
    "risk.max_contracts_per_trade",
    "analyst.enabled",
    "analyst.model",
    "analyst.max_calls_per_run",
    "analyst.max_cost_usd_per_run",
    "analyst.top_n",
    "analyst.on_contract_violation",
    "delivery.premarket_brief_time",
    "delivery.dashboard_refresh_seconds",
    "schedule.timezone",
    "paths.logs_dir",
    "paths.state_dir",
    "paths.state_snapshot",
    "paths.history_db",
    "paths.audit_log",
    "paths.analyst_audit_log",
    "paths.model_dir",
    "paths.screen_audit_log",
    "paths.analyst_cache",
    "paths.analyst_attribution_db",
    "data.cache.db_path",
    "logging.level",
)


class ConfigError(ValueError):
    """Raised when settings or secrets are missing or invalid."""

    def __init__(self, problems: list[str], source: Path | None = None) -> None:
        self.problems = list(problems)
        where = f" ({source})" if source else ""
        bullet = "\n  - ".join(self.problems)
        super().__init__(f"Configuration invalid{where}: {len(self.problems)} problem(s):\n  - {bullet}")


@dataclass(frozen=True)
class Secrets:
    """Secrets overlaid from the environment. ``repr`` never shows values."""

    ts_client_id: str = ""
    ts_client_secret: str = ""
    ts_refresh_token: str = ""
    ts_account_id: str = ""
    polygon_api_key: str = ""
    anthropic_api_key: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        names = [n for n in ("ts_client_id", "ts_client_secret", "ts_refresh_token", "ts_account_id", "polygon_api_key", "anthropic_api_key") if getattr(self, n)]
        return f"Secrets(set={names}, values=***)"

    __str__ = __repr__

    def values(self) -> list[str]:
        """All non-empty secret values (for log redaction)."""
        core = [self.ts_client_id, self.ts_client_secret, self.ts_refresh_token, self.ts_account_id, self.polygon_api_key, self.anthropic_api_key]
        return [v for v in [*core, *self.extra.values()] if v]


@dataclass(frozen=True)
class Config:
    """Validated settings plus secrets."""

    settings: Mapping[str, Any]
    secrets: Secrets
    source_path: Path
    root: Path
    #: The ``.env`` file secrets were read from, when one exists. A rotated
    #: TradeStation refresh token is written back here so a restart keeps working.
    env_file: Path | None = None

    def get(self, dotted: str, default: Any = None) -> Any:
        """Look up a dotted key, e.g. ``config.get("risk.sector_cap_pct")``."""
        found, value = _lookup(self.settings, dotted)
        return value if found else default

    def section(self, name: str) -> dict[str, Any]:
        """A deep copy of a top-level section."""
        return copy.deepcopy(dict(self.settings.get(name, {})))

    def path(self, dotted: str) -> Path:
        """Resolve a ``paths.*`` entry relative to the project root."""
        p = Path(self.get(dotted))
        return p if p.is_absolute() else self.root / p

    @property
    def ts_environment(self) -> str:
        return str(self.get("account.environment"))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
_MISSING = object()


def _lookup(tree: Mapping[str, Any], dotted: str) -> tuple[bool, Any]:
    node: Any = tree
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _is_missing_secret(value: str | None) -> bool:
    return value is None or not str(value).strip() or str(value).strip().startswith(PLACEHOLDER_PREFIX)


def read_settings(path: Path) -> dict[str, Any]:
    """Parse settings.yaml into a dict (no validation)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError([f"settings file not found: {path}"])
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError([f"settings file is not valid YAML: {exc}"], path) from exc
    if not isinstance(data, dict):
        raise ConfigError(["settings file must contain a top-level mapping"], path)
    return data


def collect_env(env_file: Path | None, environ: Mapping[str, str] | None) -> dict[str, str]:
    """Merge ``.env`` values under real environment values without mutating os.environ."""
    merged: dict[str, str] = {}
    if env_file is not None and Path(env_file).is_file():
        merged.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    merged.update(dict(os.environ if environ is None else environ))
    return merged


def validate(settings: Mapping[str, Any], env: Mapping[str, str]) -> list[str]:
    """Return every problem found. Empty list means valid."""
    problems: list[str] = []

    # 1. required settings keys
    for key in REQUIRED_SETTINGS:
        found, _ = _lookup(settings, key)
        if not found:
            problems.append(f"missing setting '{key}' in settings.yaml")

    # 2. required secrets
    for name in REQUIRED_SECRETS:
        if _is_missing_secret(env.get(name)):
            problems.append(f"missing secret '{name}' (set it in the environment or .env)")
    for name, flag in CONDITIONAL_SECRETS.items():
        found, enabled = _lookup(settings, flag)
        if found and enabled is True and _is_missing_secret(env.get(name)):
            problems.append(f"missing secret '{name}' (required because {flag} is true)")

    # 3. enumerations
    env_override = env.get("TS_ENVIRONMENT")
    ts_env = env_override if env_override else _lookup(settings, "account.environment")[1]
    if ts_env is not None and ts_env not in VALID_TS_ENVIRONMENTS:
        problems.append(f"TS environment must be one of {sorted(VALID_TS_ENVIRONMENTS)}, got {ts_env!r}")
    found, source = _lookup(settings, "account.equity_source")
    if found and source not in VALID_EQUITY_SOURCES:
        problems.append(f"account.equity_source must be one of {sorted(VALID_EQUITY_SOURCES)}, got {source!r}")
    if found and source == "manual":
        ok, eq = _lookup(settings, "account.manual_equity")
        if ok and (not isinstance(eq, (int, float)) or eq <= 0):
            problems.append("account.manual_equity must be a positive number when equity_source is 'manual'")

    # 4. sleeve allocation sums to 100
    allocs = [_lookup(settings, f"sleeves.{s}.allocation_pct") for s in SLEEVE_NAMES]
    if all(f for f, _ in allocs):
        total = sum(float(v) for _, v in allocs)
        if abs(total - 100.0) > 1e-6:
            problems.append(f"sleeves allocation_pct must sum to 100, got {total:g}")

    # 5. regime shape and labels
    ok_n, n_states = _lookup(settings, "regime.n_states")
    ok_l, labels = _lookup(settings, "regime.labels")
    if ok_n and (not isinstance(n_states, int) or n_states < 2):
        problems.append("regime.n_states must be an integer >= 2")
    if ok_n and ok_l and isinstance(labels, list) and isinstance(n_states, int) and len(labels) != n_states:
        problems.append(f"regime.labels has {len(labels)} entries but regime.n_states is {n_states}")
    ok_c, conf = _lookup(settings, "regime.min_confidence")
    if ok_c and not (isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0):
        problems.append("regime.min_confidence must be between 0 and 1")
    label_set = set(labels) if ok_l and isinstance(labels, list) else None
    if label_set is not None:
        for sleeve in SLEEVE_NAMES:
            ok_a, allowed = _lookup(settings, f"{sleeve}.allowed_regimes")
            if ok_a:
                unknown = sorted(set(allowed or []) - label_set)
                if unknown:
                    problems.append(f"{sleeve}.allowed_regimes references unknown regime label(s) {unknown}")

    # 5b. screener weights must exist for every regime label
    ok_w, rw = _lookup(settings, "screener.regime_weights")
    if ok_w and label_set is not None and isinstance(rw, Mapping):
        missing_w = sorted(label_set - set(rw))
        if missing_w:
            problems.append(f"screener.regime_weights has no weights for regime(s) {missing_w}")
        ok_e, er = _lookup(settings, "screener.hysteresis.enter_rank")
        ok_x, xr = _lookup(settings, "screener.hysteresis.exit_rank")
        if ok_e and ok_x and xr > er:
            problems.append("screener.hysteresis.exit_rank must be <= enter_rank")

    # 5c. equity strategy map must cover every regime label
    ok_es, es = _lookup(settings, "equity.regime_strategies")
    if ok_es and label_set is not None and isinstance(es, Mapping):
        miss = sorted(label_set - set(es))
        if miss:
            problems.append(f"equity.regime_strategies has no strategy for regime(s) {miss}")

    # 5d. options structure map must cover every regime label ([] = flat)
    ok_os, osm = _lookup(settings, "options.regime_structures")
    if ok_os and label_set is not None and isinstance(osm, Mapping):
        miss = sorted(label_set - set(osm))
        if miss:
            problems.append(f"options.regime_structures has no entry for regime(s) {miss} (use [] for flat)")

    # 5f. optimizer search space within its dimension cap
    if "optimize" in settings:
        try:
            from adesk.backtest.optimize import SearchSpace, SearchSpaceError

            SearchSpace.from_settings(dict(settings["optimize"]))
        except SearchSpaceError as exc:
            problems.append(f"optimize: {exc}")
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"optimize.search_space invalid: {exc}")

    # 5e. risk limits vs hard ceilings in code (config may only tighten)
    try:
        from adesk.risk.limits import RiskConfigError, RiskLimits

        RiskLimits.from_settings(dict(settings.get("risk", {})), dict(settings.get("sleeves", {})))
    except RiskConfigError as exc:
        problems.append(f"risk: {exc}")
    except (TypeError, ValueError) as exc:
        problems.append(f"risk settings invalid: {exc}")

    # 6. ordered ranges
    for lo, hi in (
        ("income.short_delta_min", "income.short_delta_max"),
        ("income.dte_min", "income.dte_max"),
        ("asymmetric.long_leg_delta_min", "asymmetric.long_leg_delta_max"),
        ("asymmetric.short_leg_delta_min", "asymmetric.short_leg_delta_max"),
        ("asymmetric.dte_min", "asymmetric.dte_max"),
    ):
        ok1, v1 = _lookup(settings, lo)
        ok2, v2 = _lookup(settings, hi)
        if ok1 and ok2 and v1 > v2:
            problems.append(f"{lo} ({v1}) must be <= {hi} ({v2})")

    return problems


def load_config(
    settings_path: Path | str | None = None,
    env_file: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Load, overlay secrets, validate, and return a :class:`Config`.

    Args:
        settings_path: Path to settings.yaml (defaults to the project root).
        env_file: Optional ``.env`` file. Defaults to ``<root>/.env`` if present.
        environ: Environment mapping to use instead of ``os.environ`` (tests).

    Raises:
        ConfigError: naming every missing or invalid key/secret.
    """
    spath = Path(settings_path) if settings_path else DEFAULT_SETTINGS_PATH
    efile = Path(env_file) if env_file else DEFAULT_ENV_PATH
    settings = read_settings(spath)
    env = collect_env(efile, environ)

    problems = validate(settings, env)
    if problems:
        raise ConfigError(problems, spath)

    if env.get("TS_ENVIRONMENT"):
        settings["account"]["environment"] = env["TS_ENVIRONMENT"]

    secrets = Secrets(
        ts_client_id=env.get("TS_CLIENT_ID", ""),
        ts_client_secret=env.get("TS_CLIENT_SECRET", ""),
        ts_refresh_token=env.get("TS_REFRESH_TOKEN", ""),
        ts_account_id=env.get(settings["account"]["account_id_env"], ""),
        polygon_api_key=env.get("POLYGON_API_KEY", ""),
        anthropic_api_key=env.get("ANTHROPIC_API_KEY", ""),
        extra={
            name: env[name]
            for name in _webhook_env_names(settings)
            if env.get(name)
        },
    )
    return Config(settings=settings, secrets=secrets, source_path=spath, root=spath.parent,
                  env_file=efile if efile.is_file() else None)


def _webhook_env_names(settings: Mapping[str, Any]) -> list[str]:
    channels = (settings.get("delivery") or {}).get("channels") or {}
    return [c["webhook_url_env"] for c in channels.values() if isinstance(c, Mapping) and c.get("webhook_url_env")]
