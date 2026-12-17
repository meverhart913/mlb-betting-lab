"""Fetch live/upcoming FanDuel MLB pitcher-strikeout prices from PropLine.

Requires PROPLINE_API_KEY. Captures header-only empty CSVs, structured HTTP/network
and rate-limit diagnostics across both /events and /odds calls, and validates
American odds before saving usable O/U rows.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path
import re

import pandas as pd
import requests

from market_source_diagnostics import (
    EMPTY_LIVE_FANDUEL_COLUMNS,
    SOURCE_FAILURE_STATUSES,
    STATUS_EMPTY_MARKET_BOARD,
    STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON,
    STATUS_OK,
    STATUS_SOURCE_AUTH_ERROR,
    STATUS_SOURCE_HTTP_ERROR,
    STATUS_SOURCE_NETWORK_ERROR,
    STATUS_SOURCE_RATE_LIMITED,
    STATUS_SOURCE_SCHEMA_ERROR,
    STATUS_SOURCE_UNCONFIGURED,
    is_valid_american_odds,
    today_et,
    write_header_csv,
    write_source_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/market/pitcher_k_live_fanduel.csv"
ALL = ROOT / "data/market/pitcher_k_live_fanduel_all_outcomes.csv"
STATUS = ROOT / "data/current/fanduel_propline_status.csv"
DIAG = ROOT / "data/current/fanduel_source_diagnostics.json"
BASE = "https://api.prop-line.com/v1"
SPORT = "baseball_mlb"


def get_json(url: str, key: str, params=None):
    r = requests.get(url, headers={"X-API-Key": key}, params=params or {}, timeout=30)
    r.raise_for_status()
    return r.json(), r.headers


def _extract_rate_limit(headers) -> str | None:
    if not headers:
        return None
    for name in ("X-Daily-Remaining", "X-RateLimit-Remaining", "x-requests-remaining"):
        val = headers.get(name)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return None


def milestone_threshold(name: str):
    s = str(name or "").lower()
    m = re.search(r"(?:^|\s)(\d+)\+", s)
    return int(m.group(1)) if m else None


def _persist_propline(
    all_rows: list[dict[str, object]],
    *,
    collected: str,
    today_str: str,
    total_events: int,
    selected_events: int,
    events_checked: int,
    source_status: str,
    remaining_header: str | None,
    http_status: int | None = None,
    error_message: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = pd.DataFrame(all_rows)
    write_header_csv(z, ALL, EMPTY_LIVE_FANDUEL_COLUMNS)
    usable = (
        z[
            z["side"].isin(["over", "under"])
            & pd.to_numeric(z["line"], errors="coerce").notna()
            & z["price"].map(is_valid_american_odds)
            & z["pitcher_name"].notna()
        ].copy()
        if not z.empty
        else pd.DataFrame(columns=EMPTY_LIVE_FANDUEL_COLUMNS)
    )
    write_header_csv(usable, OUT, EMPTY_LIVE_FANDUEL_COLUMNS)

    milestones = int(z["side"].eq("at_least").sum()) if not z.empty else 0
    status_row = {
        "collected_at_utc": collected,
        "date_et": today_str,
        "source": "propline_live_api",
        "source_status": source_status,
        "http_status": http_status,
        "events_returned": total_events,
        "eligible_events": selected_events,
        "events_checked": events_checked,
        "fanduel_outcome_rows": int(len(z)),
        "usable_ou_rows": int(len(usable)),
        "milestone_rows": milestones,
        "rate_limit_remaining_header": remaining_header or "unknown",
        "error": error_message or "",
    }
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([status_row]).to_csv(STATUS, index=False)
    write_source_diagnostics(DIAG, status_row)
    return z, usable


def fetch_propline_live() -> tuple[str, pd.DataFrame]:
    collected = datetime.now(UTC).isoformat(timespec="seconds")
    today_str = today_et()
    key = os.environ.get("PROPLINE_API_KEY", "").strip()
    if not key:
        _persist_propline(
            [],
            collected=collected,
            today_str=today_str,
            total_events=0,
            selected_events=0,
            events_checked=0,
            source_status=STATUS_SOURCE_UNCONFIGURED,
            remaining_header=None,
            error_message="PROPLINE_API_KEY is not set.",
        )
        raise SystemExit("PROPLINE_API_KEY is not set. Add the free PropLine API key as a GitHub Actions secret.")

    now = pd.Timestamp(datetime.now(UTC))
    events_list: list[dict] = []
    selected: list[dict] = []
    rows: list[dict[str, object]] = []
    checked = 0
    remaining: str | None = None
    http_status: int | None = None
    error_message: str | None = None
    source_status: str | None = None

    try:
        events_payload, ev_headers = get_json(f"{BASE}/sports/{SPORT}/events", key)
        remaining = _extract_rate_limit(ev_headers) or remaining
        if isinstance(events_payload, dict):
            events_payload = events_payload.get("events", events_payload.get("data", []))
        if not isinstance(events_payload, list):
            source_status = STATUS_SOURCE_SCHEMA_ERROR
            raise ValueError("Unexpected PropLine events response shape")
        events_list = events_payload

        for ev in events_list:
            commence = pd.to_datetime(ev.get("commence_time"), errors="coerce", utc=True)
            if pd.isna(commence):
                continue
            minutes = (commence - now).total_seconds() / 60.0
            if minutes < -15 or minutes > 30 * 60:
                continue
            selected.append(ev)

        for ev in selected:
            event_id = str(ev.get("id"))
            payload, h = get_json(
                f"{BASE}/sports/{SPORT}/events/{event_id}/odds",
                key,
                params={"markets": "pitcher_strikeouts", "bookmakers": "fanduel"},
            )
            checked += 1
            remaining = _extract_rate_limit(h) or remaining
            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                if not isinstance(item, dict):
                    continue
                commence = item.get("commence_time") or ev.get("commence_time")
                for book in item.get("bookmakers", []) or []:
                    if str(book.get("key", "")).lower() != "fanduel" and str(book.get("title", "")).lower() != "fanduel":
                        continue
                    for market in book.get("markets", []) or []:
                        if market.get("key") != "pitcher_strikeouts":
                            continue
                        for outcome in market.get("outcomes", []) or []:
                            name = str(outcome.get("name", ""))
                            side = name.lower()
                            if side not in {"over", "under"}:
                                threshold = milestone_threshold(name)
                                side_norm = "at_least" if threshold is not None else "other"
                            else:
                                threshold = None
                                side_norm = side
                            point = outcome.get("point")
                            if point is None and threshold is not None:
                                point = threshold
                            rows.append({
                                "date": pd.to_datetime(commence, utc=True).tz_convert("America/New_York").date() if commence else None,
                                "event_id": event_id,
                                "commence_time_utc": commence,
                                "home_team": item.get("home_team") or ev.get("home_team"),
                                "away_team": item.get("away_team") or ev.get("away_team"),
                                "pitcher_name": outcome.get("description"),
                                "outcome_name": name,
                                "side": side_norm,
                                "line": point,
                                "price": outcome.get("price"),
                                "sportsbook": "fanduel",
                                "market_key": "pitcher_strikeouts",
                                "book_last_update": book.get("last_update"),
                                "market_last_update": market.get("last_update"),
                                "last_change_at": outcome.get("last_change_at"),
                                "collected_at_utc": now.isoformat(),
                                "collected_at_et": now.tz_convert("America/New_York").isoformat(),
                                "snapshot_time_et": now.tz_convert("America/New_York").isoformat(),
                                "source": "propline_live_api",
                            })
    except requests.HTTPError as exc:
        if exc.response is not None:
            http_status = exc.response.status_code
            remaining = _extract_rate_limit(exc.response.headers) or remaining
        if http_status in {401, 403}:
            source_status = STATUS_SOURCE_AUTH_ERROR
        elif http_status == 429:
            source_status = STATUS_SOURCE_RATE_LIMITED
        else:
            source_status = STATUS_SOURCE_HTTP_ERROR
        error_message = str(exc)
    except requests.RequestException as exc:
        source_status = STATUS_SOURCE_NETWORK_ERROR
        error_message = str(exc)
    except (ValueError, TypeError) as exc:
        source_status = STATUS_SOURCE_SCHEMA_ERROR
        error_message = str(exc)

    if source_status is None:
        if rows:
            source_status = STATUS_OK
        elif events_list and not selected:
            source_status = STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON
        else:
            source_status = STATUS_EMPTY_MARKET_BOARD

    z, usable = _persist_propline(
        rows,
        collected=collected,
        today_str=today_str,
        total_events=len(events_list),
        selected_events=len(selected),
        events_checked=checked,
        source_status=source_status,
        remaining_header=remaining,
        http_status=http_status,
        error_message=error_message,
    )
    if source_status in SOURCE_FAILURE_STATUSES:
        raise SystemExit(f"PropLine live fetch failed ({source_status}): {error_message}")
    if len(usable) == 0 and len(z) > 0:
        source_status = STATUS_EMPTY_MARKET_BOARD
    print(
        f"PropLine live ({source_status}): events={len(selected)}/{len(events_list)}, "
        f"FanDuel outcomes={len(z)}, usable O/U rows={len(usable)}, remaining={remaining or 'unknown'}"
    )
    return source_status, usable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    fetch_propline_live()


if __name__ == "__main__":
    main()
