from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import audit_v22_frozen_ledger as ledger_audit
import backtest_pitcher_k_market as backtest_k
import fetch_oddsapi_live_fanduel as fd_odds
import fetch_pitcher_k_props as k_props
import fetch_propline_live_fanduel as fd_prop
import market_source_diagnostics as diag_mod
import redteam_pitcher_k_market as redteam_k
import run_v22_fanduel_paper as v22
import select_fanduel_paper_from_live as selector


class _FakeResp:
    def __init__(self, status_code: int, payload, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class EvidenceIntegrityRemediationTests(unittest.TestCase):
    def test_frozen_v22_ledger_and_holdout_boundary_audit(self):
        report = ledger_audit.run_audit(ROOT, verify_frozen_hashes=True)
        self.assertEqual(report["frozen_hash_mismatches"], 0)
        self.assertEqual(report["v22_ledger_starts"], 115)
        self.assertAlmostEqual(report["v22_total_profit_units"], -24.8605, places=4)
        self.assertEqual(report["v22_side_breakdown"]["OVER"]["count"], 61)
        self.assertAlmostEqual(report["v22_side_breakdown"]["OVER"]["profit_units"], -24.5, places=4)
        self.assertEqual(report["v22_side_breakdown"]["UNDER"]["count"], 54)
        self.assertAlmostEqual(report["v22_side_breakdown"]["UNDER"]["profit_units"], -0.3605, places=4)
        boundary = report["pre_2026_holdout_boundary"]
        self.assertEqual(boundary["pre_2026_prop_rows_available"], 0)
        self.assertFalse(boundary["suitable_untouched_pre_2026_matched_holdout_exists"])

    def test_today_et_uses_eastern_date_across_utc_midnight_boundary(self):
        # 2026-08-29 03:30 UTC == 2026-08-28 23:30 EDT
        dt_utc = datetime(2026, 8, 29, 3, 30, tzinfo=UTC)
        self.assertEqual(diag_mod.today_et(dt_utc), "2026-08-28")
        self.assertEqual(diag_mod.today_et_date(dt_utc).isoformat(), "2026-08-28")

    def test_oddsapi_fetcher_distinguishes_quota_auth_error_and_empty_board_with_headers(self):
        et_day = diag_mod.today_et()
        near_future = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)).isoformat()
        events_payload = [{"id": "ev1", "commence_time": near_future}]

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out = t / "live.csv"
            all_out = t / "live_all.csv"
            status_out = t / "status.csv"
            diag_out = t / "diag.json"

            # 1. Quota exhausted (remaining=0) exits nonzero cleanly when allow_quota_exit_zero=False,
            #    writes header-only CSVs + QUOTA_EXHAUSTED diagnostics, and keeps pre-truncation eligible count=1.
            def fake_quota_zero(*args, **kwargs):
                return _FakeResp(200, events_payload, {"x-requests-remaining": "0"})

            with (
                patch.dict("os.environ", {"THE_ODDS_API_KEY": "dummy"}),
                patch.object(fd_odds, "OUT", out),
                patch.object(fd_odds, "ALL", all_out),
                patch.object(fd_odds, "STATUS", status_out),
                patch.object(fd_odds, "DIAG", diag_out),
                patch.object(fd_odds.requests, "get", side_effect=fake_quota_zero),
            ):
                status, df = fd_odds.fetch_fanduel_oddsapi(allow_quota_exit_zero=True)
                self.assertEqual(status, diag_mod.STATUS_QUOTA_EXHAUSTED)
                self.assertTrue(df.empty)
                # Empty CSV must have valid header row readable without EmptyDataError
                self.assertEqual(pd.read_csv(out).shape[0], 0)
                st_row = pd.read_csv(status_out).iloc[0]
                self.assertEqual(st_row["source_status"], diag_mod.STATUS_QUOTA_EXHAUSTED)
                self.assertEqual(int(st_row["eligible_events"]), 1)
                self.assertEqual(int(st_row["events_skipped_for_quota"]), 1)
                with self.assertRaises(SystemExit):
                    fd_odds.fetch_fanduel_oddsapi(allow_quota_exit_zero=False)

            # 2. HTTP 401 -> SOURCE_AUTH_ERROR
            with (
                patch.dict("os.environ", {"THE_ODDS_API_KEY": "dummy"}),
                patch.object(fd_odds, "OUT", out),
                patch.object(fd_odds, "ALL", all_out),
                patch.object(fd_odds, "STATUS", status_out),
                patch.object(fd_odds, "DIAG", diag_out),
                patch.object(fd_odds.requests, "get", return_value=_FakeResp(401, {"message": "Unauthorized"})),
                self.assertRaises(SystemExit),
            ):
                fd_odds.fetch_fanduel_oddsapi(allow_quota_exit_zero=True)
            self.assertEqual(json.loads(diag_out.read_text())["source_status"], diag_mod.STATUS_SOURCE_AUTH_ERROR)

            # 3. Checked event with genuine empty market board -> EMPTY_MARKET_BOARD
            def fake_empty_board(url, **kwargs):
                if url.endswith("/events"):
                    return _FakeResp(200, events_payload, {"x-requests-remaining": "400"})
                return _FakeResp(200, {"id": "ev1", "bookmakers": []}, {"x-requests-last": "1", "x-requests-remaining": "399"})

            with (
                patch.dict("os.environ", {"THE_ODDS_API_KEY": "dummy"}),
                patch.object(fd_odds, "OUT", out),
                patch.object(fd_odds, "ALL", all_out),
                patch.object(fd_odds, "STATUS", status_out),
                patch.object(fd_odds, "DIAG", diag_out),
                patch.object(fd_odds.requests, "get", side_effect=fake_empty_board),
            ):
                status_empty, df_empty = fd_odds.fetch_fanduel_oddsapi()
                self.assertEqual(status_empty, diag_mod.STATUS_EMPTY_MARKET_BOARD)
                self.assertTrue(df_empty.empty)
                self.assertEqual(pd.read_csv(out).shape[0], 0)
                self.assertEqual(int(pd.read_csv(status_out).iloc[0]["events_checked"]), 1)
                self.assertIn(et_day, str(pd.read_csv(status_out).iloc[0]["date_et"]))

    def test_propline_fetcher_rate_limit_headers_and_invalid_odds_filter(self):
        near_future = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=2)).isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out = t / "prop.csv"
            all_out = t / "prop_all.csv"
            status_out = t / "prop_status.csv"
            diag_out = t / "prop_diag.json"

            def fake_propline(url, headers=None, params=None, timeout=30):
                if url.endswith("/events"):
                    return _FakeResp(200, [{"id": "e1", "commence_time": near_future}], {"X-Daily-Remaining": "99"})
                return _FakeResp(
                    200,
                    {
                        "id": "e1",
                        "commence_time": near_future,
                        "home_team": "NYY",
                        "away_team": "BOS",
                        "bookmakers": [{
                            "key": "fanduel",
                            "markets": [{
                                "key": "pitcher_strikeouts",
                                "outcomes": [
                                    {"name": "Over", "description": "Valid Ace", "point": 5.5, "price": -115},
                                    {"name": "Under", "description": "Valid Ace", "point": 5.5, "price": -105},
                                    {"name": "Over", "description": "Bad Odds", "point": 5.5, "price": 50},
                                ],
                            }],
                        }],
                    },
                    {"X-Daily-Remaining": "98"},
                )

            with (
                patch.dict("os.environ", {"PROPLINE_API_KEY": "dummy"}),
                patch.object(fd_prop, "OUT", out),
                patch.object(fd_prop, "ALL", all_out),
                patch.object(fd_prop, "STATUS", status_out),
                patch.object(fd_prop, "DIAG", diag_out),
                patch.object(fd_prop.requests, "get", side_effect=fake_propline),
            ):
                status, usable = fd_prop.fetch_propline_live()
                self.assertEqual(status, diag_mod.STATUS_OK)
                self.assertEqual(len(usable), 2)
                self.assertEqual(str(pd.read_csv(status_out).iloc[0]["rate_limit_remaining_header"]), "98")

    def test_fetch_pitcher_k_props_requires_two_sided_no_vig_and_writes_headers_on_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cur = t / "current"
            raw_p = cur / "raw.csv"
            cons_p = cur / "cons.csv"
            raw_h = cur / "raw_h.csv"
            cons_h = cur / "cons_h.csv"
            st_p = cur / "status.csv"
            diag_p = cur / "diag.json"
            near_future = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)).isoformat()

            def fake_props(url, params=None, timeout=30):
                if url.endswith("/events"):
                    return _FakeResp(200, [{"id": "e1", "commence_time": near_future}], {"x-requests-remaining": "10"})
                raise AssertionError("Should not call /odds when remaining < reserve")

            with (
                patch.dict("os.environ", {"THE_ODDS_API_KEY": "dummy", "ODDS_API_CREDIT_RESERVE": "30"}),
                patch.object(k_props, "CURRENT", cur),
                patch.object(k_props, "RAW", raw_p),
                patch.object(k_props, "CONSENSUS", cons_p),
                patch.object(k_props, "RAW_HISTORY", raw_h),
                patch.object(k_props, "CONS_HISTORY", cons_h),
                patch.object(k_props, "STATUS", st_p),
                patch.object(k_props, "DIAG", diag_p),
                patch.object(k_props.requests, "get", side_effect=fake_props),
                self.assertRaises(SystemExit),
            ):
                k_props.main()
            self.assertEqual(pd.read_csv(raw_p).shape[0], 0)
            self.assertEqual(pd.read_csv(cons_p).shape[0], 0)
            self.assertEqual(pd.read_csv(st_p).iloc[0]["source_status"], diag_mod.STATUS_CREDIT_RESERVE_BLOCKED)

    def test_pair_fanduel_single_side_and_alt_line_discontinuation(self):
        raw = pd.DataFrame([
            {
                "date": "2026-08-28",
                "event_id": "e1",
                "pitcher_name": "One Sided",
                "side": "over",
                "line": 7.5,
                "price": 250,
                "sportsbook": "FanDuel",
                "market_key": "pitcher_strikeouts",
                "commence_time_utc": "2026-08-28T23:00:00Z",
                "collected_at_utc": "2026-08-28T21:00:00Z",
            },
            {
                "date": "2026-08-28",
                "event_id": "e1",
                "pitcher_name": "Alt Line Pitcher",
                "side": "over",
                "line": 8.5,
                "price": 450,
                "sportsbook": "FanDuel",
                "market_key": "pitcher_strikeouts_alternate",
                "commence_time_utc": "2026-08-28T23:00:00Z",
                "collected_at_utc": "2026-08-28T21:00:00Z",
            },
        ])
        paired = v22.pair_fanduel(raw, "2026-08-28")
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired.iloc[0]["pitcher_name"], "One Sided")
        self.assertTrue(pd.isna(paired.iloc[0]["under_price"]))
        self.assertFalse(bool(paired.iloc[0]["two_sided_quote"]))

    def test_select_candidates_and_eligibility_reject_one_sided_benchmark_fallback(self):
        market = pd.DataFrame([{
            "date": "2026-08-28",
            "event_id": "e1",
            "name_key": "testpitcher",
            "pitcher_name": "Test Pitcher",
            "line": 6.5,
            "commence_time_utc": pd.Timestamp("2026-08-28T23:00:00Z"),
            "collected_at_utc": pd.Timestamp("2026-08-28T21:00:00Z"),
            "over_price": 300.0,
            "under_price": np.nan,
        }])
        projection = pd.DataFrame([{
            "game_id": 1,
            "pitcher_id": 10,
            "pitcher_name": "Test Pitcher",
            "name_key": "testpitcher",
            "projected_bf": 24.0,
            "projected_k_rate": 0.25,
            "projected_k": 6.0,
            "lineup_match_coverage": 1.0,
            "model_version": "v22_lineup_all_live",
            "model_generated_at_et": "2026-08-28T16:55:00-04:00",
        }])
        cands = v22.select_candidates(market, projection)
        self.assertEqual(len(cands), 1)
        self.assertFalse(bool(cands.iloc[0]["two_sided_quote"]))
        self.assertTrue(pd.isna(cands.iloc[0]["fanduel_no_vig_prob"]))
        self.assertTrue(pd.isna(cands.iloc[0]["model_market_edge"]))

        audited = selector.mark_paper_eligibility(cands)
        self.assertFalse(bool(audited.iloc[0]["paper_eligible"]))
        self.assertIn("ONE_SIDED_MARKET_QUOTE", str(audited.iloc[0]["paper_rejection_reason"]))

    def test_selector_quota_reason_and_v22_canonical_ledger_freeze(self):
        before_hash = ledger_audit._sha256(ROOT / "data/current/fanduel_pitcher_k_paper_history.csv")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            archive = t / "archive"
            diag_path = t / "diag.json"
            proj_path = t / "proj.csv"
            mkt_path = t / "mkt.csv"
            pd.DataFrame([{"pitcher_name": "A", "model_generated_at_et": "2026-08-28T16:00:00-04:00"}]).to_csv(proj_path, index=False)
            pd.DataFrame(columns=diag_mod.EMPTY_LIVE_FANDUEL_COLUMNS).to_csv(mkt_path, index=False)
            diag_mod.write_source_diagnostics(diag_path, {"source_status": diag_mod.STATUS_QUOTA_EXHAUSTED})

            with (
                patch.object(selector, "today_et", return_value="2026-08-28"),
                patch.object(selector, "CYCLE_ARCHIVE", archive),
                patch.object(selector, "DIAG", diag_path),
                patch.object(selector, "PROJ", proj_path),
                patch.object(selector, "MKT", mkt_path),
            ):
                selector.main()

            audit_files = list((archive / "2026-08-28").glob("cycle-audit-*.json"))
            self.assertEqual(len(audit_files), 1)
            payload = json.loads(audit_files[0].read_text())
            self.assertEqual(payload["status"], "NO_PAPER")
            self.assertEqual(payload["no_paper_reason"], diag_mod.STATUS_QUOTA_EXHAUSTED)

        # Verify v22.freeze refuses writing to the canonical frozen 115-start ledger
        with tempfile.TemporaryDirectory() as tmp2:
            t2 = Path(tmp2)
            with (
                patch.object(v22, "TODAY_OUT", t2 / "today.csv"),
                patch.object(v22, "AUDIT_OUT", t2 / "audit.csv"),
            ):
                res = v22.freeze(pd.DataFrame([{"date": "2026-08-28", "timing_eligible": True}]))
                self.assertTrue(res.empty)
        after_hash = ledger_audit._sha256(ROOT / "data/current/fanduel_pitcher_k_paper_history.csv")
        self.assertEqual(after_hash, before_hash)

    def test_backtest_and_redteam_exclude_one_sided_and_alternate_quotes(self):
        raw = pd.DataFrame([
            # One-sided longshot OVER must be rejected completely
            {"date": "2026-08-28", "pitcher_name": "One Sided", "line": 7.5, "side": "over", "price": 260, "sportsbook": "FanDuel", "market_key": "pitcher_strikeouts"},
            # Alternate line must be rejected by default
            {"date": "2026-08-28", "pitcher_name": "Two Sided", "line": 6.5, "side": "over", "price": 150, "sportsbook": "FanDuel", "market_key": "pitcher_strikeouts_alternate"},
            {"date": "2026-08-28", "pitcher_name": "Two Sided", "line": 6.5, "side": "under", "price": -190, "sportsbook": "FanDuel", "market_key": "pitcher_strikeouts_alternate"},
            # Valid two-sided main line must pass
            {"date": "2026-08-28", "pitcher_name": "Two Sided", "line": 5.5, "side": "over", "price": -115, "sportsbook": "FanDuel", "market_key": "pitcher_strikeouts"},
            {"date": "2026-08-28", "pitcher_name": "Two Sided", "line": 5.5, "side": "under", "price": -105, "sportsbook": "FanDuel", "market_key": "pitcher_strikeouts"},
        ])
        bt = backtest_k.prepare_market(raw)
        self.assertEqual(len(bt), 1)
        self.assertAlmostEqual(float(bt.iloc[0]["line"]), 5.5)

        rt_mkt = redteam_k.build_market(raw, "fanduel")
        self.assertEqual(len(rt_mkt), 1)
        self.assertAlmostEqual(float(rt_mkt.iloc[0]["line"]), 5.5)

        base = pd.DataFrame([{
            "date": pd.Timestamp("2026-08-28"),
            "name_key": "twosided",
            "line": 5.5,
            "pitcher_name": "Two Sided",
            "game_id": 1,
            "projected_k": 6.5,
            "actual_k": 6,
        }])
        ev = redteam_k.evaluate(raw, base, "fanduel")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev.iloc[0]["research_side"], "OVER")
        self.assertEqual(ev.iloc[0]["result"], "WIN")


if __name__ == "__main__":
    unittest.main()
