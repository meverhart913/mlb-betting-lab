"""Shared Eastern-time, two-sided market pricing, and source diagnostics helpers."""
from __future__ import annotations

from datetime import UTC, date, datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET_ZONE = ZoneInfo("America/New_York")

STATUS_OK = "OK"
STATUS_EMPTY_MARKET_BOARD = "EMPTY_MARKET_BOARD"
STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON = "NO_ELIGIBLE_EVENTS_IN_HORIZON"
STATUS_QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
STATUS_CREDIT_RESERVE_BLOCKED = "CREDIT_RESERVE_BLOCKED"
STATUS_SOURCE_AUTH_ERROR = "SOURCE_AUTH_ERROR"
STATUS_SOURCE_RATE_LIMITED = "SOURCE_RATE_LIMITED"
STATUS_SOURCE_HTTP_ERROR = "SOURCE_HTTP_ERROR"
STATUS_SOURCE_NETWORK_ERROR = "SOURCE_NETWORK_ERROR"
STATUS_SOURCE_UNCONFIGURED = "SOURCE_UNCONFIGURED"
STATUS_SOURCE_SCHEMA_ERROR = "SOURCE_SCHEMA_ERROR"
STATUS_NO_SAME_DAY_QUOTES = "NO_SAME_DAY_QUOTES"

SOURCE_FAILURE_STATUSES = {
    STATUS_SOURCE_AUTH_ERROR,
    STATUS_SOURCE_RATE_LIMITED,
    STATUS_SOURCE_HTTP_ERROR,
    STATUS_SOURCE_NETWORK_ERROR,
    STATUS_SOURCE_UNCONFIGURED,
    STATUS_SOURCE_SCHEMA_ERROR,
}
QUOTA_STATUSES = {
    STATUS_QUOTA_EXHAUSTED,
    STATUS_CREDIT_RESERVE_BLOCKED,
}

EMPTY_LIVE_FANDUEL_COLUMNS = [
    "date",
    "event_id",
    "away_team",
    "home_team",
    "pitcher_name",
    "side",
    "line",
    "price",
    "sportsbook",
    "market_key",
    "commence_time_utc",
    "collected_at_utc",
    "snapshot_time_et",
    "source_last_update",
    "source",
]

EMPTY_PROPS_RAW_COLUMNS = [
    "date",
    "event_id",
    "away_team",
    "home_team",
    "pitcher_name",
    "side",
    "line",
    "price",
    "sportsbook",
    "bookmaker_key",
    "source_last_update",
    "commence_time_utc",
    "collected_at_utc",
    "snapshot_time_et",
    "source",
]

EMPTY_PROPS_CONSENSUS_COLUMNS = [
    "date",
    "event_id",
    "away_team",
    "home_team",
    "pitcher_name",
    "line",
    "market_over_prob_no_vig",
    "market_under_prob_no_vig",
    "best_over_price",
    "best_over_sportsbook",
    "best_under_price",
    "best_under_sportsbook",
    "sportsbook_count",
    "snapshot_time_et",
]


def today_et_date(now_utc: datetime | None = None) -> date:
    """Return the current calendar date in US Eastern time."""
    if now_utc is None:
        ref = datetime.now(UTC)
    elif now_utc.tzinfo is None:
        ref = now_utc.replace(tzinfo=UTC)
    else:
        ref = now_utc.astimezone(UTC)
    return ref.astimezone(ET_ZONE).date()


def today_et(now_utc: datetime | None = None) -> str:
    """Return today's YYYY-MM-DD date string in US Eastern time."""
    return today_et_date(now_utc).isoformat()


def is_valid_american_odds(value: object) -> bool:
    """Return True iff value is finite American odds with |odds| >= 100."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(numeric) and abs(numeric) >= 100.0)


def implied_prob(price: object) -> float:
    """Convert valid American odds to implied probability, or NaN if invalid."""
    if not is_valid_american_odds(price):
        return float("nan")
    x = float(price)
    return 100.0 / (x + 100.0) if x > 0 else -x / (-x + 100.0)


def win_profit(price: object) -> float:
    """Return unit-stake net profit on a winning wager at valid American odds."""
    if not is_valid_american_odds(price):
        return float("nan")
    x = float(price)
    return x / 100.0 if x > 0 else 100.0 / abs(x)


def two_sided_no_vig(over_price: object, under_price: object) -> tuple[float, float]:
    """Compute proportional two-sided no-vig probabilities.

    One-sided quotes or invalid American odds never serve as a vig-removed
    benchmark and always return (nan, nan).
    """
    oi = implied_prob(over_price)
    ui = implied_prob(under_price)
    if not (math.isfinite(oi) and math.isfinite(ui)):
        return float("nan"), float("nan")
    denom = oi + ui
    if not math.isfinite(denom) or denom <= 0.0:
        return float("nan"), float("nan")
    return oi / denom, ui / denom


def write_header_csv(frame: pd.DataFrame, path: Path, columns: list[str]) -> None:
    """Persist a DataFrame cleanly, writing explicit header columns when empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        target_cols = list(frame.columns) if len(frame.columns) > 0 else list(columns)
        pd.DataFrame(columns=target_cols).to_csv(path, index=False)
        return
    frame.to_csv(path, index=False)


def classify_odds_api_fetch(
    *,
    events_on_slate: int,
    eligible_events: int,
    events_checked: int,
    events_skipped_for_quota: int,
    outcome_rows: int,
    credits_remaining_end: int | None,
    reserve: int,
    per_event_cost: int = 1,
    http_status: int | None = None,
    network_error: bool = False,
    schema_error: bool = False,
) -> str:
    """Classify Odds API outcome into distinct source/quota/empty-board states."""
    if schema_error:
        return STATUS_SOURCE_SCHEMA_ERROR
    if network_error:
        return STATUS_SOURCE_NETWORK_ERROR
    if http_status is not None:
        if credits_remaining_end is not None and credits_remaining_end <= 0 and http_status in {401, 429}:
            return STATUS_QUOTA_EXHAUSTED
        if http_status in {401, 403}:
            return STATUS_SOURCE_AUTH_ERROR
        if http_status == 429:
            return STATUS_SOURCE_RATE_LIMITED
        if http_status >= 400:
            return STATUS_SOURCE_HTTP_ERROR

    if outcome_rows > 0:
        return STATUS_OK

    if eligible_events > 0 and events_checked == 0 and events_skipped_for_quota > 0:
        if credits_remaining_end is not None and credits_remaining_end < max(per_event_cost, 1):
            return STATUS_QUOTA_EXHAUSTED
        return STATUS_CREDIT_RESERVE_BLOCKED

    if credits_remaining_end is not None and credits_remaining_end <= 0 and events_on_slate > 0:
        return STATUS_QUOTA_EXHAUSTED

    if eligible_events == 0:
        if events_on_slate == 0:
            return STATUS_EMPTY_MARKET_BOARD
        return STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON

    if events_skipped_for_quota > 0 and credits_remaining_end is not None and credits_remaining_end <= reserve:
        return STATUS_CREDIT_RESERVE_BLOCKED

    return STATUS_EMPTY_MARKET_BOARD


def write_source_diagnostics(path: Path, payload: dict[str, object]) -> Path:
    """Write machine-readable source and quota diagnostics to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "recorded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **payload,
    }
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def read_source_diagnostics(path: Path) -> dict[str, object] | None:
    """Load source diagnostics JSON if present and valid."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None
