"""Read-only integrity audit of the frozen V2.2 FanDuel 115-start ledger and holdout boundary."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from market_source_diagnostics import is_valid_american_odds

FROZEN_SHA256 = {
    "data/current/fanduel_pitcher_k_paper_history.csv": "7a0601a62fc60d76dd5c421f53a5822c40210db5a27e9449d5b42ae9fdc49ca5",
    "data/market/free_pitcher_k_archive_graded.csv": "0053f07689592b6c837baa75aff1fe6029f53e47247de1ebbc7a8617960fcab0",
    "docs/FANDUEL_PROSPECTIVE_PROTOCOL.md": "bfe8ff4310ce2cdd2a3a5e7ce686386ec48e2573efea1741d863a79299315540",
    "docs/pitcher_k_v21_promotion_gate.md": "d38bdd30a4d4e9695b9cf7ffee0e8beb4344797c650ccca32f204ae61bd02177",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_audit(root: Path = ROOT, *, verify_frozen_hashes: bool = True) -> dict[str, object]:
    history_path = root / "data" / "current" / "fanduel_pitcher_k_paper_history.csv"
    archive_path = root / "data" / "market" / "free_pitcher_k_archive_graded.csv"
    logs_path = root / "data" / "mlb_pitcher_game_logs.csv"

    history = pd.read_csv(history_path, low_memory=False)
    archive = pd.read_csv(archive_path, usecols=["date"], low_memory=False)
    logs = pd.read_csv(logs_path, usecols=["date"], low_memory=False)

    side = history["side"].astype(str).str.upper()
    no_vig = pd.to_numeric(history["fanduel_no_vig_prob"], errors="coerce")
    implied = pd.to_numeric(history["fanduel_implied_prob"], errors="coerce")
    profit = pd.to_numeric(history["flat_profit_units"], errors="coerce")
    odds = pd.to_numeric(history["fanduel_price"], errors="coerce")

    # Identify rows where stored fanduel_no_vig_prob == fanduel_implied_prob (one-sided vigged fallback)
    one_sided_eq = no_vig.sub(implied).abs().lt(1e-9)

    side_breakdown: dict[str, dict[str, object]] = {}
    for s_val in sorted(side.unique()):
        sub = history[side.eq(s_val)]
        sub_nv = pd.to_numeric(sub["fanduel_no_vig_prob"], errors="coerce")
        sub_imp = pd.to_numeric(sub["fanduel_implied_prob"], errors="coerce")
        sub_p = pd.to_numeric(sub["flat_profit_units"], errors="coerce")
        side_breakdown[s_val] = {
            "count": len(sub),
            "one_sided_benchmark_rows": int(sub_nv.sub(sub_imp).abs().lt(1e-9).sum()),
            "wins": int(sub["result"].eq("WIN").sum()),
            "losses": int(sub["result"].eq("LOSS").sum()),
            "pushes": int(sub["result"].eq("PUSH").sum()),
            "voids": int(sub["result"].astype(str).str.startswith("VOID").sum()),
            "profit_units": round(float(sub_p.sum()), 4),
            "invalid_odds": int((~pd.to_numeric(sub["fanduel_price"], errors="coerce").map(is_valid_american_odds)).sum()),
        }

    prop_dates = pd.to_datetime(archive["date"], errors="coerce").dropna()
    log_dates = pd.to_datetime(logs["date"], errors="coerce").dropna()
    pre_2026_props = int(prop_dates.dt.year.lt(2026).sum())

    frozen_status: dict[str, dict[str, object]] = {}
    hash_mismatches = 0
    for rel, expected in FROZEN_SHA256.items():
        actual = _sha256(root / rel)
        matches = actual == expected
        if verify_frozen_hashes and not matches:
            hash_mismatches += 1
        frozen_status[rel] = {"expected": expected, "actual": actual, "matches": matches}

    report: dict[str, object] = {
        "v22_ledger_starts": len(history),
        "v22_total_profit_units": round(float(profit.sum()), 4),
        "v22_invalid_odds": int((~odds.map(is_valid_american_odds)).sum()),
        "v22_one_sided_benchmark_rows": int(one_sided_eq.sum()),
        "v22_side_breakdown": side_breakdown,
        "pre_2026_holdout_boundary": {
            "pitcher_game_logs_rows": len(log_dates),
            "pitcher_game_logs_min_date": str(log_dates.min().date()) if not log_dates.empty else None,
            "pitcher_game_logs_max_date": str(log_dates.max().date()) if not log_dates.empty else None,
            "archive_prop_rows": len(prop_dates),
            "archive_prop_min_date": str(prop_dates.min().date()) if not prop_dates.empty else None,
            "archive_prop_max_date": str(prop_dates.max().date()) if not prop_dates.empty else None,
            "pre_2026_prop_rows_available": pre_2026_props,
            "suitable_untouched_pre_2026_matched_holdout_exists": pre_2026_props > 0,
        },
        "frozen_hash_mismatches": hash_mismatches,
        "frozen_hashes": frozen_status,
    }
    if hash_mismatches:
        raise SystemExit("V2.2 frozen artifact hash check FAILED: " + json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only V2.2 frozen ledger and pre-2026 holdout audit.")
    parser.add_argument("--no-verify-hashes", action="store_true")
    args = parser.parse_args()
    report = run_audit(verify_frozen_hashes=not args.no_verify_hashes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
