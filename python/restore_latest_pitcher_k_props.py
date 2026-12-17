"""Restore today's latest cached pitcher-K consensus snapshot to the current file.

Used by V2 so a late-afternoon lineup run can reuse the noon sportsbook snapshot
without spending more Odds API credits. Stale prior-day data is rejected.
"""
from pathlib import Path

import pandas as pd
from market_source_diagnostics import today_et

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "data" / "current"
HISTORY = CURRENT / "pitcher_k_props_history.csv"
OUT = CURRENT / "pitcher_k_props.csv"


def main() -> None:
    if not HISTORY.exists() or HISTORY.stat().st_size == 0:
        raise SystemExit("No cached pitcher_k_props_history.csv is available.")
    try:
        h = pd.read_csv(HISTORY, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise SystemExit("Cached pitcher K prop history is empty.") from exc
    if h.empty:
        raise SystemExit("Cached pitcher K prop history is empty.")
    h["snapshot_time_et"] = pd.to_datetime(h["snapshot_time_et"], errors="coerce")
    h = h[h["snapshot_time_et"].notna()].copy()
    if h.empty:
        raise SystemExit("Cached pitcher K prop history has no valid snapshot timestamps.")

    today = today_et()
    d = h[h["date"].astype(str).eq(today)].copy()
    if d.empty:
        latest_date = str(h.sort_values("snapshot_time_et").iloc[-1]["date"])
        raise SystemExit(
            f"No pitcher-K prop snapshot exists for today ({today}); latest cached date is {latest_date}. "
            "V2 will not score stale sportsbook data."
        )

    latest = d["snapshot_time_et"].max()
    out = d[d["snapshot_time_et"].eq(latest)].copy()
    if out.empty:
        raise SystemExit(f"No valid latest pitcher-K snapshot rows found for {today}.")
    out.to_csv(OUT, index=False)
    print(f"Restored {len(out)} pitcher-K consensus rows from {latest} for {today}; no Odds API call made.")


if __name__ == "__main__":
    main()
