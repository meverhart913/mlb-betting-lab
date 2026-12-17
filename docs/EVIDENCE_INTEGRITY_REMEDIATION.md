# MLB Betting Lab — Part 1 Evidence-Integrity Remediation

This document records the scope, changes, and verified evidence-integrity guarantees implemented on branch `fix/mlb-evidence-integrity-33` for `mlb-betting-lab#33` (`origin/main` `f1290088783ae4c5ab88c18bcf1955d138d942da`).

## 1. Frozen Evidence & Alternate-Line Discontinuation

- **Frozen 115-start V2.2 ledger preserved unaltered:**
  - `data/current/fanduel_pitcher_k_paper_history.csv` (`115` rows; `61` `OVER` one-sided longshot selections `-24.50u`, `54` `UNDER` two-sided selections `-0.3605u`).
  - `V22_PAPER_FROZEN = True` in `python/run_v22_fanduel_paper.py` and enforced in `python/select_fanduel_paper_from_live.py` (`V22_FROZEN_AUDIT_ONLY`) blocks any new live writes to `data/current/fanduel_pitcher_k_paper_history.csv`.
- **Alternate-line development discontinued:**
  - `python/fetch_oddsapi_live_fanduel.py` targets `pitcher_strikeouts` main lines only (`MARKETS = "pitcher_strikeouts"`).
  - `ALLOW_ALTERNATE_LINES = False` across `python/run_v22_fanduel_paper.py`, `python/backtest_pitcher_k_market.py`, and `python/redteam_pitcher_k_market.py`.

## 2. Source / Credit Exhaustion vs. Empty Board Separation

- Added `python/market_source_diagnostics.py` emitting explicit states (`OK`, `EMPTY_MARKET_BOARD`, `NO_ELIGIBLE_EVENTS_IN_HORIZON`, `QUOTA_EXHAUSTED`, `CREDIT_RESERVE_BLOCKED`, `SOURCE_AUTH_ERROR`, `SOURCE_RATE_LIMITED`, `SOURCE_HTTP_ERROR`, `SOURCE_NETWORK_ERROR`, `SOURCE_UNCONFIGURED`, `SOURCE_SCHEMA_ERROR`).
- `python/fetch_oddsapi_live_fanduel.py` captures `eligible_events` prior to credit-based truncation, tracks `events_skipped_for_quota`, writes header-only CSVs instead of 1-byte `\n` files, writes `data/current/fanduel_oddsapi_status.csv` and `data/current/fanduel_source_diagnostics.json`, and exits nonzero on hard auth/HTTP/network failures or quota exhaustion unless `--allow-quota-exit-zero` is explicitly passed for audit capture.
- `python/fetch_propline_live_fanduel.py` captures `X-Daily-Remaining` / `X-RateLimit-Remaining` across both `/events` and `/odds` requests, writes `data/current/fanduel_propline_status.csv`, updates `data/current/fanduel_source_diagnostics.json`, and emits header-only empty CSVs.
- `python/fetch_pitcher_k_props.py` records `source_status` in `data/current/pitcher_k_collection_status.csv` and writes header-only CSVs cleanly when empty.
- `python/select_fanduel_paper_from_live.py` embeds `source_diagnostics` in immutable `cycle-audit-*.json` records and maps empty feeds to accurate `no_paper_reason` codes (`QUOTA_EXHAUSTED`, `CREDIT_RESERVE_BLOCKED`, `SOURCE_FAILURE`, `SOURCE_UNCONFIGURED`, `NO_ELIGIBLE_EVENTS_IN_HORIZON`, `EMPTY_MARKET_BOARD`).

## 3. Two-Sided Market Probability Benchmarking

- `mlb_lab/core.py`: `fair_implied_probability(odds, opposite_odds)` raises `ValueError` when `opposite_odds is None` or odds are non-finite / `<= 1.0`, and `backtest_market` skips one-sided `Observation` records.
- `python/market_source_diagnostics.py`: `two_sided_no_vig(over_price, under_price)` returns `(nan, nan)` unless both prices are valid finite American odds (`|odds| >= 100`).
- `python/run_v22_fanduel_paper.py`, `python/select_fanduel_paper_from_live.py`, `python/backtest_pitcher_k_market.py`, `python/redteam_pitcher_k_market.py`, and `python/fetch_pitcher_k_props.py`: reject one-sided quotes (`ONE_SIDED_MARKET_QUOTE`) rather than benchmarking against vigged `1 / odds`.

## 4. Eastern Time & Dependency Reproducibility

- Replaced `date.today()` in live fetch/selection scripts with US Eastern time (`today_et()` / `today_et_date()` via `ZoneInfo("America/New_York")`).
- Pinned runtime packages (`pandas`, `numpy`, `scikit-learn`, `requests`, `scipy`, `urllib3`) in `requirements.txt` and QA packages in `requirements-dev.txt`.

## 5. V2.3 Pre-2026 Holdout Data Boundary (Gated Finding)

- V2.3 research/model fitting is **not executed** in Part 1 and remains gated behind independent acceptance of this evidence-integrity PR.
- Audit of committed repository data (`python/audit_v22_frozen_ledger.py`):
  - `data/mlb_pitcher_game_logs.csv` covers `2018-03-29` through `2026-09-27` (`176,024` pitcher logs).
  - `data/market/free_pitcher_k_archive_graded.csv` covers `2026-08-25` through `2026-10-28` (`165,009` prop quotes) and `data/market/propline_free_2026-08-25.csv` covers `2026-08-25`.
  - There are **`0` pre-2026 pitcher-strikeout prop quotes** committed in `data/market/`. When V2.3 is authorized, evaluating against an untouched pre-2026 matched prop holdout will require acquiring pre-2026 historical two-sided main-line prop quotes or formally addressing the market-holdout gap rather than fabricating an independent market holdout.
