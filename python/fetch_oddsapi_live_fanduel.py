"""Fetch current FanDuel MLB pitcher-K main-line markets from The Odds API.

Used only when PropLine does not return a usable same-day FanDuel board.
Alternate-line fetching is discontinued per Phase 2 evidence-integrity remediation;
this fetcher targets main-line `pitcher_strikeouts` only, preserves full source and
credit diagnostics even on quota exhaustion or HTTP errors, and writes header-only
empty CSVs so downstream consumers never hit EmptyDataError.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path

import pandas as pd
import requests

from market_source_diagnostics import (
    EMPTY_LIVE_FANDUEL_COLUMNS,
    QUOTA_STATUSES,
    SOURCE_FAILURE_STATUSES,
    STATUS_SOURCE_UNCONFIGURED,
    classify_odds_api_fetch,
    is_valid_american_odds,
    today_et,
    write_header_csv,
    write_source_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/market/pitcher_k_live_fanduel.csv"
ALL = ROOT / "data/market/pitcher_k_live_fanduel_all_outcomes.csv"
STATUS = ROOT / "data/current/fanduel_oddsapi_status.csv"
DIAG = ROOT / "data/current/fanduel_source_diagnostics.json"
BASE = "https://api.the-odds-api.com/v4/sports/baseball_mlb"
MARKETS = "pitcher_strikeouts"
RESERVE = int(os.getenv("ODDS_API_CREDIT_RESERVE", "30"))
HORIZON_HOURS = float(os.getenv("FANDUEL_ODDS_HORIZON_HOURS", "4.0"))


def ih(resp, name: str) -> int | None:
    try:
        return int(resp.headers.get(name, ""))
    except (TypeError, ValueError):
        return None


def _per_event_cost(markets_spec: str) -> int:
    markets = [item.strip() for item in markets_spec.split(",") if item.strip()]
    return max(len(markets), 1)


def _persist_outputs(
    rows: list[dict[str, object]],
    *,
    collected: str,
    today_str: str,
    slate_events: int,
    eligible_total: int,
    checked: int,
    skipped_quota: int,
    used_total: int,
    remaining_start: int | None,
    last_remaining: int | None,
    reserve: int,
    horizon_hours: float,
    markets: str,
    source_status: str,
    http_status: int | None = None,
    error_message: str | None = None,
) -> pd.DataFrame:
    z = pd.DataFrame(rows)
    if not z.empty:
        z["line"] = pd.to_numeric(z["line"], errors="coerce")
        z["price"] = pd.to_numeric(z["price"], errors="coerce")
        z = z[z["price"].map(is_valid_american_odds)].copy()
        z = z.dropna(subset=["pitcher_name", "line", "price"]).drop_duplicates(
            ["event_id", "pitcher_name", "line", "side", "price"],
            keep="last",
        )
    write_header_csv(z, ALL, EMPTY_LIVE_FANDUEL_COLUMNS)
    write_header_csv(z, OUT, EMPTY_LIVE_FANDUEL_COLUMNS)

    STATUS.parent.mkdir(parents=True, exist_ok=True)
    status_row = {
        "collected_at_utc": collected,
        "date_et": today_str,
        "source": "the_odds_api",
        "source_status": source_status,
        "http_status": http_status,
        "events_on_slate": slate_events,
        "eligible_events": eligible_total,
        "events_checked": checked,
        "events_skipped_for_quota": skipped_quota,
        "markets": markets,
        "fanduel_outcome_rows": int(len(z)),
        "credits_used": used_total,
        "credits_remaining_start": remaining_start,
        "credits_remaining_end": last_remaining,
        "reserve": reserve,
        "horizon_hours": horizon_hours,
        "error": error_message or "",
    }
    pd.DataFrame([status_row]).to_csv(STATUS, index=False)
    write_source_diagnostics(DIAG, status_row)
    return z


def fetch_fanduel_oddsapi(*, allow_quota_exit_zero: bool = False) -> tuple[str, pd.DataFrame]:
    collected = datetime.now(UTC).isoformat(timespec="seconds")
    today_str = today_et()
    cost = _per_event_cost(MARKETS)
    key = os.getenv("THE_ODDS_API_KEY", "").strip()
    if not key:
        _persist_outputs(
            [],
            collected=collected,
            today_str=today_str,
            slate_events=0,
            eligible_total=0,
            checked=0,
            skipped_quota=0,
            used_total=0,
            remaining_start=None,
            last_remaining=None,
            reserve=RESERVE,
            horizon_hours=HORIZON_HOURS,
            markets=MARKETS,
            source_status=STATUS_SOURCE_UNCONFIGURED,
            error_message="THE_ODDS_API_KEY is not configured.",
        )
        raise SystemExit("THE_ODDS_API_KEY is not configured")

    now = pd.Timestamp.now(tz="UTC")
    remaining: int | None = None
    last_remaining: int | None = None
    slate_count = 0
    eligible_total = 0
    checked = 0
    used_total = 0
    rows: list[dict[str, object]] = []
    http_status: int | None = None
    network_error = False
    schema_error = False
    error_message: str | None = None

    try:
        ev = requests.get(
            f"{BASE}/events",
            params={"apiKey": key, "dateFormat": "iso"},
            timeout=30,
        )
        http_status = ev.status_code
        remaining = ih(ev, "x-requests-remaining")
        last_remaining = remaining
        ev.raise_for_status()
        payload_events = ev.json()
        if not isinstance(payload_events, list):
            schema_error = True
            raise ValueError("Unexpected Odds API /events response shape")

        events = []
        for e in payload_events:
            ct = pd.to_datetime(e.get("commence_time"), errors="coerce", utc=True)
            if pd.isna(ct):
                continue
            if ct.tz_convert("America/New_York").date().isoformat() != today_str:
                continue
            slate_count += 1
            hours = (ct - now).total_seconds() / 3600.0
            if -0.25 <= hours <= HORIZON_HOURS:
                events.append((ct, e))
        events.sort(key=lambda x: x[0])
        eligible_total = len(events)

        affordable = eligible_total
        if remaining is not None:
            affordable = max(0, min(eligible_total, (remaining - RESERVE) // cost))
        selected = events[:affordable]
        skipped_quota = max(eligible_total - len(selected), 0)

        for ct, e in selected:
            eid = e.get("id")
            q = requests.get(
                f"{BASE}/events/{eid}/odds",
                params={
                    "apiKey": key,
                    "regions": "us",
                    "markets": MARKETS,
                    "oddsFormat": "american",
                    "dateFormat": "iso",
                    "bookmakers": "fanduel",
                },
                timeout=30,
            )
            checked += 1
            last = ih(q, "x-requests-last")
            if last is not None:
                used_total += last
            rem = ih(q, "x-requests-remaining")
            if rem is not None:
                last_remaining = rem
            if q.status_code in (404, 422):
                print(f"WARN no FanDuel pitcher-K markets for {eid}")
                continue
            http_status = q.status_code
            q.raise_for_status()
            payload = q.json()
            if not isinstance(payload, dict):
                schema_error = True
                raise ValueError(f"Unexpected Odds API event payload shape for {eid}")
            http_status = 200
            for book in payload.get("bookmakers", []):
                if (
                    str(book.get("key") or "").lower() != "fanduel"
                    and str(book.get("title") or "").lower() != "fanduel"
                ):
                    continue
                for market in book.get("markets", []):
                    mk = market.get("key")
                    if mk != "pitcher_strikeouts":
                        continue
                    for o in market.get("outcomes", []):
                        side = str(o.get("name") or "").lower()
                        pitcher = o.get("description")
                        price = o.get("price")
                        if side not in {"over", "under"} or not pitcher or not is_valid_american_odds(price):
                            continue
                        rows.append({
                            "date": ct.tz_convert("America/New_York").date().isoformat(),
                            "event_id": eid,
                            "away_team": payload.get("away_team") or e.get("away_team"),
                            "home_team": payload.get("home_team") or e.get("home_team"),
                            "pitcher_name": pitcher,
                            "side": side,
                            "line": o.get("point"),
                            "price": price,
                            "sportsbook": "FanDuel",
                            "market_key": mk,
                            "commence_time_utc": ct.isoformat(),
                            "collected_at_utc": collected,
                            "snapshot_time_et": pd.Timestamp(collected).tz_convert("America/New_York").isoformat(),
                            "source_last_update": market.get("last_update") or book.get("last_update"),
                            "source": "the_odds_api_fanduel_fallback",
                        })
    except requests.HTTPError as exc:
        if exc.response is not None:
            http_status = exc.response.status_code
            rem = ih(exc.response, "x-requests-remaining")
            if rem is not None:
                last_remaining = rem
        error_message = str(exc)
        skipped_quota = max(eligible_total - checked, 0)
    except requests.RequestException as exc:
        network_error = True
        error_message = str(exc)
        skipped_quota = max(eligible_total - checked, 0)
    except (ValueError, TypeError) as exc:
        schema_error = True
        error_message = str(exc)
        skipped_quota = max(eligible_total - checked, 0)

    source_status = classify_odds_api_fetch(
        events_on_slate=slate_count,
        eligible_events=eligible_total,
        events_checked=checked,
        events_skipped_for_quota=skipped_quota,
        outcome_rows=len(rows),
        credits_remaining_end=last_remaining,
        reserve=RESERVE,
        per_event_cost=cost,
        http_status=http_status,
        network_error=network_error,
        schema_error=schema_error,
    )
    frame = _persist_outputs(
        rows,
        collected=collected,
        today_str=today_str,
        slate_events=slate_count,
        eligible_total=eligible_total,
        checked=checked,
        skipped_quota=skipped_quota,
        used_total=used_total,
        remaining_start=remaining,
        last_remaining=last_remaining,
        reserve=RESERVE,
        horizon_hours=HORIZON_HOURS,
        markets=MARKETS,
        source_status=source_status,
        http_status=http_status if error_message else None,
        error_message=error_message,
    )
    print(
        f"Odds API FanDuel main-line fetch ({source_status}): checked {checked}/{eligible_total} "
        f"eligible events (slate={slate_count}, skipped_quota={skipped_quota}), {len(frame)} outcomes, "
        f"credits used={used_total}, remaining={last_remaining}"
    )
    if source_status in SOURCE_FAILURE_STATUSES:
        raise SystemExit(f"Odds API fetch failed ({source_status}): {error_message}")
    if source_status in QUOTA_STATUSES and not allow_quota_exit_zero:
        raise SystemExit(f"Odds API quota insufficient ({source_status}): remaining={last_remaining}, reserve={RESERVE}")
    return source_status, frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-quota-exit-zero",
        action="store_true",
        help="Persist quota diagnostics and exit 0 so downstream cycle audits record QUOTA_EXHAUSTED cleanly.",
    )
    args = parser.parse_args()
    fetch_fanduel_oddsapi(allow_quota_exit_zero=args.allow_quota_exit_zero)


if __name__ == "__main__":
    main()
