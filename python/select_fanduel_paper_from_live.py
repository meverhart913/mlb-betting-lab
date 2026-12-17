"""Price the current FanDuel board using already-built live projections.

The projections must predate the quote collection. This script enforces that
relationship, rejects one-sided quotes from no-vig market benchmarking,
enforces the V2.2 ledger freeze when active, and persists immutable cycle audit
records distinguishing quota/source failures from genuinely empty market boards.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import run_v22_fanduel_paper as v22
from market_source_diagnostics import (
    QUOTA_STATUSES,
    SOURCE_FAILURE_STATUSES,
    STATUS_EMPTY_MARKET_BOARD,
    STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON,
    STATUS_SOURCE_UNCONFIGURED,
    read_source_diagnostics,
    today_et,
)
from run_v22_fanduel_paper import (
    AUDIT_OUT,
    HISTORY,
    MKT,
    freeze,
    pair_fanduel,
    select_candidates,
)

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT / "outputs/fanduel_pitcher_k_live_projections.csv"
CYCLE_ARCHIVE = ROOT / "data/market/free_archive"
DIAG = ROOT / "data/current/fanduel_source_diagnostics.json"


def write_cycle_audit(day: str, status: str, **fields) -> Path:
    """Persist one immutable machine-readable record for this decision cycle."""
    now = datetime.now(ZoneInfo("America/New_York"))
    folder = CYCLE_ARCHIVE / day
    folder.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%H%M%S-%f")
    out = folder / f"cycle-audit-{stamp}.json"
    payload = {
        "schema_version": 1,
        "cycle_recorded_at_et": now.isoformat(),
        "date": day,
        "status": status,
        **fields,
    }
    with out.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Persisted FanDuel cycle audit -> {rel}")
    return out


def assert_projection_before_quote(projection_times, quote_times) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Batch-level sanity check: every projection must predate every quote in the cycle."""
    p = pd.to_datetime(projection_times, errors="coerce", utc=True)
    q = pd.to_datetime(quote_times, errors="coerce", utc=True)
    latest_projection = p.max()
    earliest_quote = q.min()
    if pd.isna(latest_projection) or pd.isna(earliest_quote):
        raise ValueError("Missing model or quote timestamps; cannot guarantee timing integrity.")
    if latest_projection > earliest_quote:
        raise ValueError(
            f"Timing integrity failure: latest model timestamp {latest_projection} is after "
            f"earliest decision quote {earliest_quote}. Rebuild projections before recollecting market."
        )
    return latest_projection, earliest_quote


def assert_candidate_timing(candidates: pd.DataFrame) -> None:
    """Enforce timing lineage on every priced candidate before it can be frozen."""
    if candidates.empty:
        return
    required = {"model_generated_at_et", "collected_at_utc"}
    missing = sorted(required.difference(candidates.columns))
    if missing:
        raise ValueError(f"Candidate timing integrity failure: missing columns {missing}.")

    p = pd.to_datetime(candidates["model_generated_at_et"], errors="coerce", utc=True)
    q = pd.to_datetime(candidates["collected_at_utc"], errors="coerce", utc=True)
    invalid = p.isna() | q.isna() | p.gt(q)
    if invalid.any():
        sample_cols = [c for c in ["date", "game_id", "pitcher_id", "pitcher_name", "line", "side"] if c in candidates.columns]
        sample = candidates.loc[invalid, sample_cols].head(3).to_dict("records")
        raise ValueError(
            f"Candidate timing integrity failure: {int(invalid.sum())} candidate row(s) have "
            f"missing timestamps or model time after quote time. Sample={sample}"
        )


def mark_paper_eligibility(candidates: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen prospective gate and reject one-sided market quotes."""
    if candidates.empty:
        return candidates
    x = candidates.copy()
    timing = x["timing_eligible"].fillna(False).astype(bool)
    has_two_sided_col = "two_sided_quote" in x.columns
    two_sided = (
        x["two_sided_quote"].fillna(False).astype(bool)
        if has_two_sided_col
        else pd.Series(True, index=x.index, dtype=bool)
    )
    edge = pd.to_numeric(x["model_market_edge"], errors="coerce")
    ev = pd.to_numeric(x["expected_profit_per_unit"], errors="coerce")
    x["paper_eligible"] = timing & two_sided & edge.ge(0.0) & ev.gt(0.0)

    reasons = []
    for ok_timing, ok_two_sided, e, value in zip(timing, two_sided, edge, ev):
        r = []
        if not ok_timing:
            r.append("OUTSIDE_DECISION_WINDOW")
        if not ok_two_sided:
            r.append("ONE_SIDED_MARKET_QUOTE")
        if pd.isna(e):
            if ok_two_sided:
                r.append("MISSING_MARKET_EDGE")
        elif e < 0:
            r.append("NEGATIVE_MARKET_EDGE")
        if pd.isna(value):
            if ok_two_sided:
                r.append("MISSING_EV")
        elif value <= 0:
            r.append("NONPOSITIVE_EV")
        reasons.append("ELIGIBLE" if not r else ",".join(r))
    x["paper_rejection_reason"] = reasons
    return x


def attach_diagnostics(candidates: pd.DataFrame, projections: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    extras = [c for c in [
        "prior_start_count", "statcast_appearance_count", "days_rest_diagnostic",
        "lineup_status", "failure_regime_flags"
    ] if c in projections.columns]
    if not extras:
        return candidates
    d = projections[["game_id", "pitcher_id", *extras]].drop_duplicates(["game_id", "pitcher_id"])
    return candidates.merge(d, on=["game_id", "pitcher_id"], how="left")


def history_rows_for_day(day: str) -> int:
    if not HISTORY.exists() or HISTORY.stat().st_size == 0:
        return 0
    try:
        h = pd.read_csv(HISTORY, low_memory=False)
    except (pd.errors.EmptyDataError, OSError):
        return 0
    if h.empty or "date" not in h.columns:
        return 0
    return int(h["date"].astype(str).eq(day).sum())


def rejection_component_counts(audited: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    if audited.empty or "paper_rejection_reason" not in audited.columns:
        return counts
    rejected = audited.loc[~audited["paper_eligible"], "paper_rejection_reason"].dropna().astype(str)
    for raw in rejected:
        for component in raw.split(","):
            component = component.strip()
            if component and component != "ELIGIBLE":
                counts[component] = counts.get(component, 0) + 1
    return dict(sorted(counts.items()))


def resolve_empty_market_reason(
    default_reason: str,
    *,
    diag_path: Path | None = None,
) -> tuple[str, dict[str, object] | None]:
    """Translate recorded source/quota state into accurate non-conflated NO_PAPER reason."""
    diag = read_source_diagnostics(DIAG if diag_path is None else diag_path)
    if not diag:
        return default_reason, None
    source_status = str(diag.get("source_status") or "").strip().upper()
    if source_status in QUOTA_STATUSES:
        return source_status, diag
    if source_status == STATUS_SOURCE_UNCONFIGURED:
        return STATUS_SOURCE_UNCONFIGURED, diag
    if source_status in SOURCE_FAILURE_STATUSES:
        return "SOURCE_FAILURE", diag
    if source_status in {STATUS_EMPTY_MARKET_BOARD, STATUS_NO_ELIGIBLE_EVENTS_IN_HORIZON}:
        return source_status, diag
    return default_reason, diag


def main() -> None:
    day = today_et()
    source_diag = read_source_diagnostics(DIAG)
    v22_frozen = bool(getattr(v22, "V22_PAPER_FROZEN", True))

    if not PROJ.exists() or PROJ.stat().st_size == 0:
        write_cycle_audit(day, "NO_PAPER", no_paper_reason="NO_PREBUILT_PROJECTIONS", source_diagnostics=source_diag)
        print("No prebuilt live projections; nothing to price.")
        return
    try:
        projections = pd.read_csv(PROJ, low_memory=False)
    except pd.errors.EmptyDataError:
        write_cycle_audit(day, "NO_PAPER", no_paper_reason="EMPTY_PROJECTION_FILE", source_diagnostics=source_diag)
        print("Live projection file is empty; nothing to price.")
        return
    if projections.empty:
        write_cycle_audit(day, "NO_PAPER", no_paper_reason="NO_LIVE_PROJECTIONS", source_diagnostics=source_diag)
        print("No live projections; nothing to price.")
        return

    if not MKT.exists() or MKT.stat().st_size == 0:
        reason, diag = resolve_empty_market_reason("NO_CURRENT_FANDUEL_MARKET")
        write_cycle_audit(day, "NO_PAPER", no_paper_reason=reason, projection_rows=len(projections), source_diagnostics=diag)
        print(f"No current FanDuel market file ({reason}); nothing to price.")
        return
    try:
        raw = pd.read_csv(MKT, low_memory=False)
    except pd.errors.EmptyDataError:
        reason, diag = resolve_empty_market_reason("EMPTY_MARKET_BOARD")
        write_cycle_audit(day, "NO_PAPER", no_paper_reason=reason, projection_rows=len(projections), source_diagnostics=diag)
        print(f"Current FanDuel market file is empty ({reason}); nothing to price.")
        return

    market = pair_fanduel(raw, day)
    if market.empty:
        default_reason = "NO_SAME_DAY_QUOTES" if not raw.empty else "EMPTY_MARKET_BOARD"
        reason, diag = resolve_empty_market_reason(default_reason)
        write_cycle_audit(
            day,
            "NO_PAPER",
            no_paper_reason=reason,
            projection_rows=len(projections),
            raw_market_rows=len(raw),
            raw_sources=sorted(raw["source"].dropna().astype(str).unique().tolist()) if "source" in raw.columns else [],
            source_diagnostics=diag,
        )
        print(f"No FanDuel pitcher-K quotes found for {day} ({reason}).")
        return

    projections["model_generated_at_et"] = pd.to_datetime(
        projections["model_generated_at_et"], errors="coerce", utc=True
    )
    market["collected_at_utc"] = pd.to_datetime(market["collected_at_utc"], errors="coerce", utc=True)
    try:
        latest_projection, earliest_quote = assert_projection_before_quote(
            projections["model_generated_at_et"], market["collected_at_utc"]
        )
    except ValueError as exc:
        write_cycle_audit(
            day,
            "TIMING_INTEGRITY_FAILURE",
            no_paper_reason="BATCH_MODEL_AFTER_QUOTE_OR_MISSING_TIMESTAMP",
            projection_rows=len(projections),
            paired_market_rows=len(market),
            source_diagnostics=source_diag,
            error=str(exc),
        )
        raise

    projections["model_generated_at_et"] = projections["model_generated_at_et"].dt.tz_convert("America/New_York").astype(str)
    candidates = attach_diagnostics(select_candidates(market, projections), projections)
    try:
        assert_candidate_timing(candidates)
    except ValueError as exc:
        write_cycle_audit(
            day,
            "TIMING_INTEGRITY_FAILURE",
            no_paper_reason="PER_CANDIDATE_MODEL_AFTER_QUOTE_OR_MISSING_TIMESTAMP",
            projection_rows=len(projections),
            paired_market_rows=len(market),
            candidate_rows=len(candidates),
            latest_model_timestamp_utc=latest_projection.isoformat(),
            earliest_quote_timestamp_utc=earliest_quote.isoformat(),
            source_diagnostics=source_diag,
            error=str(exc),
        )
        raise

    audited = mark_paper_eligibility(candidates)
    eligible = audited[audited["paper_eligible"]].copy() if not audited.empty else audited
    history_before = history_rows_for_day(day)
    if v22_frozen:
        chosen = pd.DataFrame()
        if not audited.empty:
            AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
            audited.to_csv(AUDIT_OUT, index=False)
        newly_frozen = 0
        history_after = history_before
        status = "V22_FROZEN_AUDIT_ONLY"
        no_paper_reason = "V22_MODEL_FROZEN"
    else:
        chosen = freeze(eligible)
        history_after = history_rows_for_day(day)
        newly_frozen = max(history_after - history_before, 0)
        if not audited.empty:
            AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
            audited.to_csv(AUDIT_OUT, index=False)
            print(
                f"Prospective eligibility: {int(audited.paper_eligible.sum())}/{len(audited)} "
                "line/side candidates passed timing + two-sided + non-negative edge + positive EV."
            )
        if newly_frozen:
            status = "NEW_PAPER_SELECTION"
            no_paper_reason = None
        elif len(chosen):
            status = "EXISTING_FROZEN_SELECTION"
            no_paper_reason = None
        elif candidates.empty:
            status = "NO_PAPER"
            no_paper_reason = "NO_MODEL_MARKET_MATCHED_CANDIDATES"
        elif eligible.empty:
            status = "NO_PAPER"
            no_paper_reason = "NO_ELIGIBLE_CANDIDATES"
        else:
            status = "NO_PAPER"
            no_paper_reason = "NO_NEW_FROZEN_SELECTION"

    rejection_counts = (
        audited.loc[~audited["paper_eligible"], "paper_rejection_reason"].value_counts().sort_index().to_dict()
        if not audited.empty else {}
    )
    write_cycle_audit(
        day,
        status,
        no_paper_reason=no_paper_reason,
        v22_frozen=v22_frozen,
        projection_rows=len(projections),
        paired_market_rows=len(market),
        candidate_rows=len(candidates),
        eligible_candidate_rows=len(eligible),
        one_per_pitcher_selected_rows=len(chosen),
        newly_frozen_rows=newly_frozen,
        frozen_history_rows_before_cycle=history_before,
        frozen_history_rows_for_date=history_after,
        rejection_reason_counts={str(k): int(v) for k, v in rejection_counts.items()},
        rejection_component_counts=rejection_component_counts(audited),
        latest_model_timestamp_utc=latest_projection.isoformat(),
        earliest_quote_timestamp_utc=earliest_quote.isoformat(),
        latest_quote_timestamp_utc=market["collected_at_utc"].max().isoformat(),
        timing_integrity="PASS",
        source_diagnostics=source_diag,
        model_versions=sorted(audited["model_version"].dropna().astype(str).unique().tolist()) if "model_version" in audited.columns else [],
    )


if __name__ == "__main__":
    main()
