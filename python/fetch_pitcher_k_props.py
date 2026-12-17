"""Fetch current MLB starting-pitcher strikeout props from The Odds API.

Raw sportsbook quotes are retained (validated finite |price| >= 100). Consensus
probability is calculated strictly from two-sided sportsbook quotes by removing
vig within each sportsbook first, then taking the median no-vig probability across
books. Empty/blocked runs write header-only CSVs plus source/credit diagnostics so
API quota exhaustion or source errors are never conflated with an empty market.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from market_source_diagnostics import (
    EMPTY_PROPS_CONSENSUS_COLUMNS,
    EMPTY_PROPS_RAW_COLUMNS,
    QUOTA_STATUSES,
    SOURCE_FAILURE_STATUSES,
    STATUS_SOURCE_UNCONFIGURED,
    classify_odds_api_fetch,
    implied_prob,
    is_valid_american_odds,
    today_et,
    write_header_csv,
    write_source_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "data" / "current"
RAW = CURRENT / "pitcher_k_props_raw.csv"
CONSENSUS = CURRENT / "pitcher_k_props.csv"
RAW_HISTORY = CURRENT / "pitcher_k_props_raw_history.csv"
CONS_HISTORY = CURRENT / "pitcher_k_props_history.csv"
STATUS = CURRENT / "pitcher_k_collection_status.csv"
DIAG = CURRENT / "pitcher_k_props_diagnostics.json"
BASE = "https://api.the-odds-api.com/v4/sports/baseball_mlb"
DEFAULT_RESERVE = 30


def append_history(path: Path, fresh: pd.DataFrame, keys: list[str]) -> None:
    if fresh.empty:
        return
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path, low_memory=False)
        out = pd.concat([old, fresh], ignore_index=True, sort=False)
    else:
        out = fresh.copy()
    out = out.drop_duplicates(keys, keep="last")
    out.to_csv(path, index=False)


def int_header(resp, name: str):
    try:
        return int(resp.headers.get(name, ""))
    except (TypeError, ValueError):
        return None


def main() -> None:
    target = today_et()
    reserve = int(os.getenv("ODDS_API_CREDIT_RESERVE", str(DEFAULT_RESERVE)))
    key = os.getenv("THE_ODDS_API_KEY", "").strip()
    now_utc = datetime.now(UTC)
    collected_at_utc = now_utc.isoformat(timespec="seconds")
    snapshot = now_utc.astimezone(ZoneInfo("America/New_York")).isoformat(timespec="minutes")

    if not key:
        CURRENT.mkdir(parents=True, exist_ok=True)
        write_header_csv(pd.DataFrame(), RAW, EMPTY_PROPS_RAW_COLUMNS)
        write_header_csv(pd.DataFrame(), CONSENSUS, EMPTY_PROPS_CONSENSUS_COLUMNS)
        status_row = {
            "date": target,
            "snapshot_time_et": snapshot,
            "collected_at_utc": collected_at_utc,
            "source_status": STATUS_SOURCE_UNCONFIGURED,
            "http_status": None,
            "events_on_slate": 0,
            "events_checked": 0,
            "events_skipped_for_quota": 0,
            "credit_reserve": reserve,
            "credits_used_event_calls": 0,
            "credits_remaining_start": None,
            "credits_remaining_end": None,
            "raw_quotes": 0,
            "error": "THE_ODDS_API_KEY is not configured.",
        }
        pd.DataFrame([status_row]).to_csv(STATUS, index=False)
        write_source_diagnostics(DIAG, status_row)
        raise SystemExit("THE_ODDS_API_KEY is not configured.")

    events: list[dict] = []
    remaining_start: int | None = None
    last_remaining: int | None = None
    credits = 0
    checked = 0
    skipped_budget = 0
    rows: list[dict[str, object]] = []
    http_status: int | None = None
    network_error = False
    schema_error = False
    error_message: str | None = None

    try:
        r = requests.get(f"{BASE}/events", params={"apiKey": key, "dateFormat": "iso"}, timeout=30)
        http_status = r.status_code
        remaining_start = int_header(r, "x-requests-remaining")
        last_remaining = remaining_start
        r.raise_for_status()
        payload_events = r.json()
        if not isinstance(payload_events, list):
            schema_error = True
            raise TypeError("Unexpected Odds API /events response shape")

        dated_events = []
        for e in payload_events:
            ts = pd.to_datetime(e.get("commence_time"), utc=True, errors="coerce")
            local_date = ts.tz_convert("America/New_York").date().isoformat() if pd.notna(ts) else None
            if local_date == target:
                dated_events.append((ts, e))
        dated_events.sort(key=lambda x: x[0] if pd.notna(x[0]) else pd.Timestamp.max.tz_localize("UTC"))
        events = [e for _, e in dated_events]

        budget_events = len(events)
        if remaining_start is not None:
            budget_events = max(0, min(len(events), remaining_start - reserve))
        selected_events = events[:budget_events]
        skipped_budget = max(len(events) - len(selected_events), 0)

        for event in selected_events:
            eid = event.get("id")
            event_commence = event.get("commence_time")
            q = requests.get(
                f"{BASE}/events/{eid}/odds",
                params={"apiKey": key, "regions": "us", "markets": "pitcher_strikeouts", "oddsFormat": "american", "dateFormat": "iso"},
                timeout=30,
            )
            checked += 1
            used = int_header(q, "x-requests-last")
            if used is not None:
                credits += used
            q_remaining = int_header(q, "x-requests-remaining")
            if q_remaining is not None:
                last_remaining = q_remaining
            if q.status_code in {404, 422}:
                print(f"WARN no pitcher strikeout market for event {eid}")
                continue
            http_status = q.status_code
            q.raise_for_status()
            payload = q.json()
            if not isinstance(payload, dict):
                schema_error = True
                raise TypeError(f"Unexpected Odds API event payload for {eid}")
            http_status = 200
            commence = payload.get("commence_time") or event_commence
            for book in payload.get("bookmakers", []):
                sportsbook = book.get("title") or book.get("key")
                for market in book.get("markets", []):
                    if market.get("key") != "pitcher_strikeouts":
                        continue
                    for o in market.get("outcomes", []):
                        pitcher = o.get("description")
                        side = str(o.get("name") or "").lower()
                        price = o.get("price")
                        if pitcher and side in {"over", "under"} and is_valid_american_odds(price):
                            rows.append({
                                "date": target,
                                "event_id": eid,
                                "away_team": payload.get("away_team"),
                                "home_team": payload.get("home_team"),
                                "pitcher_name": pitcher,
                                "side": side,
                                "line": o.get("point"),
                                "price": price,
                                "sportsbook": sportsbook,
                                "bookmaker_key": book.get("key"),
                                "source_last_update": market.get("last_update") or book.get("last_update"),
                                "commence_time_utc": commence,
                                "collected_at_utc": collected_at_utc,
                                "snapshot_time_et": snapshot,
                                "source": "the-odds-api",
                            })
    except requests.HTTPError as exc:
        if exc.response is not None:
            http_status = exc.response.status_code
            rem = int_header(exc.response, "x-requests-remaining")
            if rem is not None:
                last_remaining = rem
        error_message = str(exc)
        skipped_budget = max(len(events) - checked, 0)
    except requests.RequestException as exc:
        network_error = True
        error_message = str(exc)
        skipped_budget = max(len(events) - checked, 0)
    except (ValueError, TypeError) as exc:
        schema_error = True
        error_message = str(exc)
        skipped_budget = max(len(events) - checked, 0)

    source_status = classify_odds_api_fetch(
        events_on_slate=len(events),
        eligible_events=len(events),
        events_checked=checked,
        events_skipped_for_quota=skipped_budget,
        outcome_rows=len(rows),
        credits_remaining_end=last_remaining,
        reserve=reserve,
        per_event_cost=1,
        http_status=http_status,
        network_error=network_error,
        schema_error=schema_error,
    )

    CURRENT.mkdir(parents=True, exist_ok=True)
    status_row = {
        "date": target,
        "snapshot_time_et": snapshot,
        "collected_at_utc": collected_at_utc,
        "source_status": source_status,
        "http_status": http_status if error_message else None,
        "events_on_slate": len(events),
        "events_checked": checked,
        "events_skipped_for_quota": skipped_budget,
        "credit_reserve": reserve,
        "credits_used_event_calls": credits,
        "credits_remaining_start": remaining_start,
        "credits_remaining_end": last_remaining,
        "raw_quotes": len(rows),
        "error": error_message or "",
    }
    pd.DataFrame([status_row]).to_csv(STATUS, index=False)
    write_source_diagnostics(DIAG, status_row)

    raw = pd.DataFrame(rows)
    if raw.empty:
        write_header_csv(raw, RAW, EMPTY_PROPS_RAW_COLUMNS)
        write_header_csv(pd.DataFrame(), CONSENSUS, EMPTY_PROPS_CONSENSUS_COLUMNS)
        print(f"No pitcher strikeout props returned for {target} ({source_status}); checked {checked}/{len(events)} events.")
        if source_status in SOURCE_FAILURE_STATUSES:
            raise SystemExit(f"Pitcher K props fetch failed ({source_status}): {error_message}")
        if source_status in QUOTA_STATUSES:
            raise SystemExit(f"Pitcher K props fetch blocked ({source_status}): remaining={last_remaining}")
        return

    raw["line"] = pd.to_numeric(raw["line"], errors="coerce")
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw = raw.sort_values(["event_id", "pitcher_name", "line", "sportsbook", "side"])
    raw.to_csv(RAW, index=False)
    append_history(RAW_HISTORY, raw, ["event_id", "pitcher_name", "line", "sportsbook", "side", "snapshot_time_et"])

    wide = raw.pivot_table(
        index=["date", "event_id", "away_team", "home_team", "pitcher_name", "line", "sportsbook", "snapshot_time_et"],
        columns="side",
        values="price",
        aggfunc="last",
    ).reset_index()
    for col in ("over", "under"):
        if col not in wide.columns:
            wide[col] = np.nan
    wide["over_implied"] = wide["over"].map(implied_prob)
    wide["under_implied"] = wide["under"].map(implied_prob)
    two_sided = wide["over_implied"].notna() & wide["under_implied"].notna()
    denom = wide["over_implied"] + wide["under_implied"]
    valid_two_sided = two_sided & denom.gt(0)
    wide["over_prob_no_vig"] = np.where(valid_two_sided, wide["over_implied"] / denom, np.nan)
    wide["under_prob_no_vig"] = np.where(valid_two_sided, wide["under_implied"] / denom, np.nan)

    def _best_side(group_df: pd.DataFrame, col: str):
        x = pd.to_numeric(group_df.get(col), errors="coerce")
        if x.notna().sum() == 0:
            return (float("nan"), None)
        idx = x.idxmax()
        return float(x.loc[idx]), str(group_df.loc[idx, "sportsbook"])

    rows2 = []
    group_cols = ["date", "event_id", "away_team", "home_team", "pitcher_name", "line"]
    for keys, g in wide.groupby(group_cols, dropna=False):
        bo, bob = _best_side(g, "over")
        bu, bub = _best_side(g, "under")
        over_cons = pd.to_numeric(g["over_prob_no_vig"], errors="coerce").median()
        under_cons = pd.to_numeric(g["under_prob_no_vig"], errors="coerce").median()
        if pd.notna(over_cons) and not (0.02 <= over_cons <= 0.98):
            raise ValueError(f"Invalid no-vig Over consensus {over_cons} for {keys[4]} {keys[5]}")
        rows2.append({
            "date": keys[0],
            "event_id": keys[1],
            "away_team": keys[2],
            "home_team": keys[3],
            "pitcher_name": keys[4],
            "line": keys[5],
            "market_over_prob_no_vig": over_cons,
            "market_under_prob_no_vig": under_cons,
            "best_over_price": bo,
            "best_over_sportsbook": bob,
            "best_under_price": bu,
            "best_under_sportsbook": bub,
            "sportsbook_count": int(g["sportsbook"].nunique()),
            "snapshot_time_et": snapshot,
        })
    cons = pd.DataFrame(rows2).sort_values(["event_id", "pitcher_name", "line"])
    cons.to_csv(CONSENSUS, index=False)
    append_history(CONS_HISTORY, cons, ["event_id", "pitcher_name", "line", "snapshot_time_et"])
    print(
        f"Wrote {len(raw):,} raw K quotes and {len(cons):,} no-vig consensus rows "
        f"({source_status}); checked {checked}/{len(events)} events; credits used: {credits}; remaining: {last_remaining}."
    )


if __name__ == "__main__":
    main()
