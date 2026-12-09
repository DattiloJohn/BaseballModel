"""Tests for src/odds/odds_api/close.py: the cutoff, the closing rule, the consensus and the archive.

Every table is built in an in-memory DuckDB from a few hand-written rows; no network, no warehouse.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import duckdb
import pandas as pd

from src.core.duckdb_queries import query_row
from src.odds.odds_api import close as oac
from src.warehouse.warehouse_meta import DataQualityError, Layer, TableBuild, materialize_table
from tests.support import query_int

HOME, AWAY = "San Diego Padres", "Cleveland Guardians"
SCHEDULED = "2025-06-01T17:05:00Z"
FIRST_PITCH = "2025-06-01T17:08:00Z"
BEFORE = "2025-06-01T16:55:38Z"
"""A snapshot 12.4 minutes before first pitch."""
AT_START = "2025-06-01T17:05:38Z"
"""A snapshot after the scheduled time and 2.4 minutes before first pitch."""
IN_PLAY = "2025-06-01T17:10:38Z"

PRICE_DDL = """(
    requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ, event_id VARCHAR, copy_no INTEGER,
    copies_in_snapshot INTEGER, sport_key VARCHAR, commence_ts TIMESTAMPTZ, home_team VARCHAR,
    away_team VARCHAR, bookmaker_key VARCHAR, bookmaker_last_update TIMESTAMPTZ,
    market_last_update TIMESTAMPTZ, outcome_side VARCHAR, outcome_name VARCHAR, price INTEGER"""
GAME_ODDS_DDL = """CREATE TABLE _sbr_game_odds (
    gamePk INTEGER, game_date TIMESTAMP, local_date DATE, home_name VARCHAR, away_name VARCHAR,
    home_score SMALLINT, away_score SMALLINT, home_code VARCHAR, away_code VARCHAR,
    start_utc TIMESTAMPTZ, game_type VARCHAR, n_books DOUBLE, open_home_prob DOUBLE,
    open_home_prob_novig DOUBLE, close_home_prob DOUBLE, close_home_prob_novig DOUBLE,
    close_home_dec DOUBLE, close_away_dec DOUBLE, odds_match_conf VARCHAR)"""
SPREAD_TOTAL_COLUMNS = [
    "match_conf VARCHAR", "n_books DOUBLE", "open_{line} DOUBLE", "n_open_books_at_line DOUBLE",
    "open_{prob} DOUBLE", "close_{line} DOUBLE", "n_books_at_line DOUBLE", "close_{prob} DOUBLE",
    "close_{first}_dec DOUBLE", "close_{second}_dec DOUBLE",
]  # fmt: skip


def _spread_total_ddl() -> str:
    game = (
        "gamePk INTEGER, game_date TIMESTAMP, local_date DATE, home_name VARCHAR, "
        "away_name VARCHAR, home_score SMALLINT, away_score SMALLINT, home_code VARCHAR, "
        "away_code VARCHAR"
    )
    spread = ", ".join(
        "spread_"
        + c.format(line="home_spread", prob="home_cover_prob_novig", first="home", second="away")
        for c in SPREAD_TOTAL_COLUMNS
    )
    total = ", ".join(
        "total_" + c.format(line="total", prob="over_prob_novig", first="over", second="under")
        for c in SPREAD_TOTAL_COLUMNS
    )
    return f"CREATE TABLE _sbr_game_spread_total ({game}, {spread}, {total})"


def first_pitch_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Schedule rows with defaults for one played regular-season game."""
    defaults: dict[str, object] = {
        "game_pk": 1,
        "local_date": "2025-06-01",
        "scheduled_ts": SCHEDULED,
        "first_pitch_ts": FIRST_PITCH,
        "delay_minutes": 0,
        "status": "Final",
        "game_type": "R",
        "home_team": HOME,
        "away_team": AWAY,
    }
    frame = pd.DataFrame([{**defaults, **row} for row in rows])
    for column in ("scheduled_ts", "first_pitch_ts"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["local_date"] = pd.to_datetime(frame["local_date"]).dt.date
    frame["delay_minutes"] = frame["delay_minutes"].astype("Int64")
    return frame


class Warehouse:
    """An in-memory warehouse with the tables the close builder reads."""

    def __init__(
        self,
        schedule: list[dict[str, object]] | None = None,
        events: list[tuple[str, int, str]] | None = None,
    ) -> None:
        self.connection = duckdb.connect(":memory:")
        for schema in ("bronze", "silver", "gold", "platinum"):
            self.connection.execute(f"CREATE SCHEMA {schema}")
        oac.write_first_pitch(self.connection, first_pitch_frame(schedule or [{}]))
        self.connection.execute(
            "CREATE TABLE silver.odds_api_event_games (event_id VARCHAR, game_pk BIGINT, role VARCHAR)"
        )
        for event in events or [("e1", 1, "primary")]:
            self.connection.execute(
                "INSERT INTO silver.odds_api_event_games VALUES (?, ?, ?)", event
            )
        self.connection.execute(f"CREATE TABLE silver.odds_api_h2h_prices {PRICE_DDL})")
        self.connection.execute(
            f"""CREATE TABLE silver.odds_api_spread_total_prices {PRICE_DDL},
                market_key VARCHAR, point DOUBLE, totals_line_disagrees BOOLEAN)"""
        )
        self.connection.execute(
            """CREATE TABLE silver.games (game_pk INTEGER, game_date TIMESTAMP, local_date DATE,
               home_team VARCHAR, away_team VARCHAR, home_score SMALLINT, away_score SMALLINT)"""
        )
        self.connection.execute(
            "INSERT INTO silver.games VALUES (1, '2025-06-01 13:05:00', '2025-06-01', ?, ?, 5, 3)",
            [HOME, AWAY],
        )

    def _outcome(self, table: str, values: dict[str, object]) -> None:
        row: dict[str, object] = {
            "requested_ts": values["snapshot_ts"],
            "copy_no": 0,
            "copies_in_snapshot": 1,
            "sport_key": "baseball_mlb",
            "commence_ts": SCHEDULED,
            "home_team": HOME,
            "away_team": AWAY,
            "bookmaker_last_update": values["snapshot_ts"],
            "market_last_update": values["snapshot_ts"],
            **values,
        }
        columns = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        self.connection.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values())
        )

    def moneyline(
        self, snapshot: str, book: str, home_price: int, away_price: int, **extra: object
    ) -> None:
        """One book's moneyline in one snapshot. ``swap_labels`` mislabels the feed's sides."""
        event = extra.pop("event", "e1")
        home, away = extra.pop("home", HOME), extra.pop("away", AWAY)
        labels = ("away", "home") if extra.pop("swap_labels", False) else ("home", "away")
        for name, side, price in ((home, labels[0], home_price), (away, labels[1], away_price)):
            self._outcome(
                "silver.odds_api_h2h_prices",
                {
                    "snapshot_ts": snapshot,
                    "event_id": event,
                    "bookmaker_key": book,
                    "outcome_name": name,
                    "outcome_side": side,
                    "price": price,
                    **extra,
                },
            )

    def spread(
        self, snapshot: str, book: str, home_point: float, home_price: int, away_price: int
    ) -> None:
        for name, side, point, price in (
            (HOME, "home", home_point, home_price),
            (AWAY, "away", -home_point, away_price),
        ):
            self._outcome(
                "silver.odds_api_spread_total_prices",
                {
                    "snapshot_ts": snapshot,
                    "event_id": "e1",
                    "bookmaker_key": book,
                    "outcome_name": name,
                    "outcome_side": side,
                    "price": price,
                    "market_key": "spreads",
                    "point": point,
                },
            )

    def total(
        self, snapshot: str, book: str, total: float, over_price: int, under_price: int
    ) -> None:
        for name, price in (("Over", over_price), ("Under", under_price)):
            self._outcome(
                "silver.odds_api_spread_total_prices",
                {
                    "snapshot_ts": snapshot,
                    "event_id": "e1",
                    "bookmaker_key": book,
                    "outcome_name": name,
                    "outcome_side": name.lower(),
                    "price": price,
                    "market_key": "totals",
                    "point": total,
                },
            )

    def closes(self, market: oac.Market) -> pd.DataFrame:
        cutoffs = oac.game_cutoffs(self.connection)
        closes, problems = oac.market_closes(self.connection, market, cutoffs)
        assert not any(problems.values()), problems
        return closes.set_index("bookmaker_key")


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_convert("UTC")


class FakeResponse:
    def __init__(self, body: dict[str, object]) -> None:
        self._body = body

    def json(self) -> dict[str, object]:
        return self._body

    def raise_for_status(self) -> None:
        return None


def schedule_payload(
    first_pitch: str | None, game_type: str = "R", game_pk: int = 7
) -> dict[str, object]:
    info = {"firstPitch": first_pitch, "delayDurationMinutes": 0} if first_pitch else {}
    return {
        "dates": [
            {
                "games": [
                    {
                        "gamePk": game_pk,
                        "gameType": game_type,
                        "gameDate": "2025-06-02T02:10:00Z",
                        "status": {"detailedState": "Final"},
                        "teams": {
                            "home": {"team": {"name": HOME}},
                            "away": {"team": {"name": AWAY}},
                        },
                        "gameInfo": info,
                    }
                ]
            }
        ]
    }


class TestFirstPitch(unittest.TestCase):
    def test_the_local_date_is_the_park_date_not_the_utc_date(self) -> None:
        row = oac.parse_first_pitch(schedule_payload("2025-06-02T02:12:00.000Z"))[0]
        self.assertEqual(str(row["local_date"]), "2025-06-01")
        self.assertEqual(row["first_pitch_ts"], pd.Timestamp("2025-06-02T02:12:00Z"))
        self.assertEqual((row["home_team"], row["away_team"]), (HOME, AWAY))

    def test_a_game_without_a_first_pitch_is_kept_with_none(self) -> None:
        row = oac.parse_first_pitch(schedule_payload(None))[0]
        self.assertIs(row["first_pitch_ts"], pd.NaT)

    def test_spring_training_is_left_out(self) -> None:
        self.assertEqual(oac.parse_first_pitch(schedule_payload(FIRST_PITCH, game_type="S")), [])

    def test_each_year_is_requested_with_the_game_info(self) -> None:
        calls: list[dict[str, object]] = []

        def get(url: str, params: dict[str, object], timeout: int) -> FakeResponse:
            calls.append(params)
            return FakeResponse(schedule_payload(FIRST_PITCH))

        frame = oac.fetch_first_pitch(get)
        years = [int(str(c["startDate"])[:4]) for c in calls]
        self.assertEqual(years, list(oac.FIRST_PITCH_YEARS))
        self.assertEqual((years[0], years[-1], 2020 in years), (2000, 2026, False))
        self.assertEqual({c["hydrate"] for c in calls}, {"gameInfo"})
        self.assertEqual(len(frame), 1)  # every year's response is the same game, kept once

    def test_a_game_listed_twice_is_kept_once_and_different_games_are_kept(self) -> None:
        def get(url: str, params: dict[str, object], timeout: int) -> FakeResponse:
            year = int(str(params["startDate"])[:4])
            return FakeResponse(schedule_payload(FIRST_PITCH, game_pk=7 if year < 2010 else year))

        frame = oac.fetch_first_pitch(get)
        years_after_2009 = [year for year in oac.FIRST_PITCH_YEARS if year >= 2010]
        self.assertEqual(sorted(frame["game_pk"]), sorted([7, *years_after_2009]))


class TestCutoff(unittest.TestCase):
    def _cutoff(self, schedule: list[dict[str, object]]) -> pd.Series[Any]:
        cutoff = oac.game_cutoffs(Warehouse(schedule).connection).set_index("game_pk").loc[1]
        assert isinstance(cutoff, pd.Series)
        return cutoff

    def test_the_cutoff_is_the_first_pitch(self) -> None:
        cutoff = self._cutoff([{}])
        self.assertEqual(cutoff["cutoff_ts"], utc(FIRST_PITCH))
        self.assertFalse(cutoff["first_pitch_suspect"])

    def test_a_first_pitch_hours_before_the_scheduled_time_is_not_believed(self) -> None:
        cutoff = self._cutoff([{"first_pitch_ts": "2025-06-01T14:05:00Z"}])
        self.assertTrue(cutoff["first_pitch_suspect"])
        self.assertEqual(cutoff["cutoff_ts"], utc(SCHEDULED))

    def test_a_first_pitch_a_minute_early_is_believed(self) -> None:
        cutoff = self._cutoff([{"first_pitch_ts": "2025-06-01T17:04:00Z"}])
        self.assertFalse(cutoff["first_pitch_suspect"])
        self.assertEqual(cutoff["cutoff_ts"], utc("2025-06-01T17:04:00Z"))

    def test_a_missing_first_pitch_falls_back_to_the_scheduled_time(self) -> None:
        cutoff = self._cutoff([{"first_pitch_ts": None}])
        self.assertTrue(cutoff["first_pitch_suspect"])
        self.assertEqual(cutoff["cutoff_ts"], utc(SCHEDULED))

    def test_a_suspended_game_keeps_its_original_first_pitch(self) -> None:
        resumed: dict[str, object] = {
            "local_date": "2025-06-02",
            "scheduled_ts": "2025-06-02T17:05:00Z",
            "first_pitch_ts": FIRST_PITCH,
        }
        cutoff = self._cutoff([{}, resumed])
        self.assertEqual(cutoff["cutoff_ts"], utc(FIRST_PITCH))
        self.assertEqual(cutoff["scheduled_ts"], utc(SCHEDULED))
        self.assertFalse(cutoff["first_pitch_suspect"])

    def test_a_postponed_listing_does_not_set_the_cutoff(self) -> None:
        postponed: dict[str, object] = {
            "local_date": "2025-05-31",
            "scheduled_ts": "2025-05-31T17:05:00Z",
            "status": "Postponed",
        }
        cutoff = self._cutoff([postponed, {}])
        self.assertEqual(cutoff["scheduled_ts"], utc(SCHEDULED))


class TestMoneylineClose(unittest.TestCase):
    def test_the_last_snapshot_before_first_pitch_is_the_close(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.moneyline(AT_START, "draftkings", -160, 140)
        warehouse.moneyline(IN_PLAY, "draftkings", -400, 300)
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertEqual(close["close_ts"], utc(AT_START))
        self.assertEqual((close["home_price"], close["away_price"]), (-160, 140))
        self.assertTrue(close["usable"])
        self.assertTrue(close["after_scheduled"])
        self.assertAlmostEqual(float(close["lead_minutes"]), 142 / 60)

    def test_a_snapshot_exactly_at_first_pitch_is_not_before_it(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.moneyline(FIRST_PITCH, "draftkings", -400, 300)
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["draftkings", "close_ts"], utc(BEFORE))

    def test_prices_follow_the_teams_not_the_feeds_home_label(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130, swap_labels=True)
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertEqual((close["home_price"], close["away_price"]), (-150, 130))

    def test_an_old_team_name_still_finds_its_team(self) -> None:
        warehouse = Warehouse([{"home_team": "Athletics"}])
        warehouse.moneyline(BEFORE, "draftkings", 120, -140, home="Oakland Athletics")
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["draftkings", "home_price"], 120)

    def test_a_snapshot_returned_by_two_requests_gives_one_row(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130, requested_ts="2025-06-01T17:00:00Z")
        warehouse.moneyline(BEFORE, "draftkings", -150, 130, requested_ts="2025-06-01T17:05:00Z")
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes.loc["draftkings", "requested_ts"], utc("2025-06-01T17:00:00Z"))

    def test_of_two_copies_the_one_updated_later_is_used(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "fanduel", -150, 130, market_last_update="2025-06-01T16:50:00Z")
        warehouse.moneyline(
            BEFORE, "fanduel", -155, 135, copy_no=1, market_last_update="2025-06-01T16:54:00Z"
        )
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["fanduel", "home_price"], -155)

    def test_a_book_missing_from_the_close_snapshot_is_kept_but_not_usable(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.moneyline(BEFORE, "betmgm", -148, 128)
        warehouse.moneyline(AT_START, "draftkings", -152, 132)
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertFalse(closes.loc["betmgm", "at_game_close"])
        self.assertFalse(closes.loc["betmgm", "usable"])
        self.assertTrue(closes.loc["draftkings", "usable"])

    def test_a_price_that_is_not_two_sided_is_invalid(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -10000, -10000)
        warehouse.moneyline(BEFORE, "fanduel", -150, 130)
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertTrue(closes.loc["draftkings", "invalid"])
        self.assertFalse(closes.loc["fanduel", "invalid"])

    def test_a_pair_summing_to_exactly_one_is_a_valid_price(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "hardrockbet", -160, 160)
        self.assertFalse(warehouse.closes(oac.MONEYLINE).loc["hardrockbet", "invalid"])

    def test_a_price_far_from_the_other_books_is_an_outlier(self) -> None:
        warehouse = Warehouse()
        for book, home, away in (
            ("fanduel", -120, 100),
            ("betmgm", -118, 100),
            ("betrivers", -122, 102),
        ):
            warehouse.moneyline(BEFORE, book, home, away)
        warehouse.moneyline(BEFORE, "draftkings", -800, 469)
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertTrue(closes.loc["draftkings", "outlier"])
        self.assertFalse(closes.loc["draftkings", "usable"])
        self.assertEqual(int(closes["usable"].sum()), 3)

    def test_a_snapshot_a_day_early_is_not_a_close(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline("2025-05-31T16:55:38Z", "draftkings", -150, 130)
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertFalse(close["usable"])
        self.assertGreater(close["lead_minutes"], 1000)


class TestEventChoice(unittest.TestCase):
    EVENTS: tuple[tuple[str, int, str], ...] = (("e1", 1, "primary"), ("e2", 1, "secondary"))

    def test_the_primary_event_is_used_when_it_has_a_close(self) -> None:
        warehouse = Warehouse(events=list(self.EVENTS))
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.moneyline(AT_START, "draftkings", -200, 170, event="e2")
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertEqual((close["event_id"], close["home_price"]), ("e1", -150))

    def test_another_event_is_used_when_the_primary_stopped_a_day_early(self) -> None:
        warehouse = Warehouse(events=list(self.EVENTS))
        warehouse.moneyline("2025-05-31T16:55:38Z", "fanduel", -150, 130)
        warehouse.moneyline(AT_START, "draftkings", -153, 129, event="e2")
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertEqual(list(closes.index), ["draftkings"])
        self.assertEqual(closes.loc["draftkings", "event_role"], "secondary")
        self.assertTrue(closes.loc["draftkings", "usable"])

    def test_the_resumption_listing_of_a_suspended_game_supplies_no_close(self) -> None:
        events = [("e1", 1, "primary"), ("e2", 1, "primary")]
        warehouse = Warehouse(events=events)
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.moneyline("2025-06-02T16:55:38Z", "draftkings", -900, 600, event="e2")
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertEqual(closes.loc["draftkings", "event_id"], "e1")
        self.assertEqual(closes.loc["draftkings", "home_price"], -150)


class TestRunLineClose(unittest.TestCase):
    def test_a_live_format_line_falls_back_to_the_last_real_run_line(self) -> None:
        warehouse = Warehouse()
        warehouse.spread(BEFORE, "betrivers", -1.5, 150, -180)
        warehouse.spread(AT_START, "betrivers", -1.0, 105, -125)
        warehouse.spread(AT_START, "draftkings", -1.5, 150, -180)
        closes = warehouse.closes(oac.SPREADS)
        rivers = closes.loc["betrivers"]
        self.assertEqual(rivers["home_spread"], -1.5)
        self.assertEqual(rivers["close_ts"], utc(BEFORE))
        self.assertTrue(rivers["fallback"])
        self.assertFalse(rivers["invalid"])
        self.assertFalse(rivers["usable"], "an earlier row is not priced at the game's close")
        self.assertTrue(closes.loc["draftkings", "usable"])

    def test_a_whole_number_run_line_is_not_a_run_line(self) -> None:
        warehouse = Warehouse()
        warehouse.spread(BEFORE, "betrivers", -2.0, 200, -250)
        close = warehouse.closes(oac.SPREADS).loc["betrivers"]
        self.assertTrue(close["invalid"])
        self.assertFalse(close["fallback"])

    def test_a_fallback_needs_a_real_line_within_the_lead_limit(self) -> None:
        warehouse = Warehouse()
        warehouse.spread("2025-06-01T15:55:38Z", "betrivers", -1.5, 150, -180)
        warehouse.spread(AT_START, "betrivers", -1.0, 105, -125)
        close = warehouse.closes(oac.SPREADS).loc["betrivers"]
        self.assertEqual(close["home_spread"], -1.0)
        self.assertTrue(close["invalid"])

    def test_a_larger_run_line_is_valid(self) -> None:
        warehouse = Warehouse()
        warehouse.spread(BEFORE, "betmgm", 2.5, -150, 125)
        self.assertFalse(warehouse.closes(oac.SPREADS).loc["betmgm", "invalid"])


class TestTotalClose(unittest.TestCase):
    def test_a_high_total_every_book_quotes_is_a_real_total(self) -> None:
        warehouse = Warehouse()
        for book in ("draftkings", "fanduel", "betmgm"):
            warehouse.total(BEFORE, book, 16.5, -110, -110)
        closes = warehouse.closes(oac.TOTALS)
        self.assertFalse(closes["invalid"].any())
        self.assertTrue(closes["usable"].all())

    def test_a_total_far_from_the_other_books_is_an_outlier(self) -> None:
        warehouse = Warehouse()
        for book in ("fanduel", "betmgm", "betrivers"):
            warehouse.total(BEFORE, book, 7.5, -110, -110)
        warehouse.total(BEFORE, "draftkings", 16.5, -110, -110)
        closes = warehouse.closes(oac.TOTALS)
        self.assertTrue(closes.loc["draftkings", "outlier"])
        self.assertFalse(closes.loc["draftkings", "usable"])
        self.assertTrue(closes.loc["fanduel", "usable"])

    def test_a_total_under_five_is_invalid(self) -> None:
        warehouse = Warehouse()
        warehouse.total(BEFORE, "draftkings", 0.5, -110, -110)
        self.assertTrue(warehouse.closes(oac.TOTALS).loc["draftkings", "invalid"])


class TestConsensus(unittest.TestCase):
    def _closes(self, rows: list[dict[str, object]]) -> pd.DataFrame:
        return pd.DataFrame([{"game_pk": 1, "usable": True, **row} for row in rows])

    def test_the_moneyline_consensus_is_the_median_of_the_usable_books(self) -> None:
        closes = self._closes(
            [
                {"bookmaker_key": "a", "home_prob": 0.60, "home_prob_novig": 0.58, "home_dec": 1.6, "away_dec": 2.4},
                {"bookmaker_key": "b", "home_prob": 0.62, "home_prob_novig": 0.60, "home_dec": 1.7, "away_dec": 2.5},
                {"bookmaker_key": "c", "home_prob": 0.90, "home_prob_novig": 0.88, "home_dec": 1.1, "away_dec": 9.0,
                 "usable": False},
            ]
        )  # fmt: skip
        row = oac.moneyline_consensus(closes).iloc[0]
        self.assertEqual(row["h2h_n_books"], 2)
        self.assertAlmostEqual(row["close_home_prob_novig"], 0.59)
        self.assertAlmostEqual(row["close_home_dec"], 1.65)

    def _spread_rows(self, lines: list[tuple[float, float]]) -> pd.DataFrame:
        return self._closes(
            [
                {"bookmaker_key": str(i), "home_spread": line, "home_cover_prob_novig": prob,
                 "home_dec": 2.0, "away_dec": 1.8}
                for i, (line, prob) in enumerate(lines)
            ]
        )  # fmt: skip

    def test_the_line_most_books_quote_is_the_consensus_line(self) -> None:
        closes = self._spread_rows([(-1.5, 0.40), (-1.5, 0.42), (1.5, 0.66)])
        row = oac.line_consensus(closes, oac.SPREADS, oac.SPREAD_NAMES).iloc[0]
        self.assertEqual(row["spread_close_home_spread"], -1.5)
        self.assertEqual((row["spread_n_books"], row["spread_n_books_at_line"]), (3, 2))
        self.assertAlmostEqual(row["spread_close_home_cover_prob_novig"], 0.41)
        self.assertFalse(row["spread_line_tied"])

    def test_a_tie_goes_to_the_line_priced_nearest_even(self) -> None:
        closes = self._spread_rows([(-1.5, 0.36), (1.5, 0.62)])
        row = oac.line_consensus(closes, oac.SPREADS, oac.SPREAD_NAMES).iloc[0]
        self.assertEqual(row["spread_close_home_spread"], 1.5)
        self.assertTrue(row["spread_line_tied"])

    def test_an_exact_tie_goes_to_the_lower_line(self) -> None:
        closes = self._spread_rows([(-1.5, 0.40), (1.5, 0.60)])
        row = oac.line_consensus(closes, oac.SPREADS, oac.SPREAD_NAMES).iloc[0]
        self.assertEqual(row["spread_close_home_spread"], -1.5)

    def test_a_game_with_no_usable_book_has_no_consensus_row(self) -> None:
        closes = self._spread_rows([(-1.5, 0.40)]).assign(usable=False)
        self.assertTrue(oac.line_consensus(closes, oac.SPREADS, oac.SPREAD_NAMES).empty)


def add_sbr_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """The eight SBR odds tables with their build records, as the archive step expects them."""
    connection.execute(GAME_ODDS_DDL)
    connection.execute(
        """INSERT INTO _sbr_game_odds (gamePk, open_home_prob_novig, close_home_prob_novig,
               odds_match_conf) VALUES (1, 0.55, 0.56, 'high')"""
    )
    connection.execute(_spread_total_ddl())
    connection.execute(
        "INSERT INTO _sbr_game_spread_total (gamePk, total_open_total, total_close_total) VALUES (1, 8.5, 9.0)"
    )
    for source in oac.ARCHIVE_TABLES:
        layer, name = source.split(".")
        select = {
            "game_odds": "SELECT * FROM _sbr_game_odds",
            "game_spread_total": "SELECT * FROM _sbr_game_spread_total",
        }.get(name, "SELECT 1 AS game_id, 'sbr' AS source")
        build = TableBuild(
            table=source,
            layer=cast(Layer, layer),
            sources=("src/odds/odds_join.py",),
            builder=oac.SBR_BUILDER,
        )
        materialize_table(connection, build, select)


def columns_of(connection: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, str]]:
    schema, name = table.split(".")
    return connection.execute(
        """SELECT column_name, data_type FROM information_schema.columns
           WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position""",
        [schema, name],
    ).fetchall()


class TestBuild(unittest.TestCase):
    def _warehouse(self) -> Warehouse:
        warehouse = Warehouse()
        warehouse.connection.execute(
            "INSERT INTO silver.games VALUES (2, '2019-06-01 13:05:00', '2019-06-01', ?, ?, 1, 2)",
            [HOME, AWAY],
        )
        for book, home, away in (("draftkings", -150, 130), ("fanduel", -148, 126)):
            warehouse.moneyline(BEFORE, book, home, away)
            warehouse.spread(BEFORE, book, -1.5, 140, -165)
            warehouse.total(BEFORE, book, 8.5, -110, -110)
        add_sbr_tables(warehouse.connection)
        return warehouse

    def test_the_sbr_tables_are_archived_unchanged_before_they_are_replaced(self) -> None:
        connection = self._warehouse().connection
        summary = oac.run(connection)
        self.assertEqual(len(summary.archived_now), 8)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM archive.manifest"), 8)
        archived = connection.execute(
            "SELECT open_home_prob_novig, odds_match_conf FROM archive.platinum_game_odds"
        ).fetchall()
        self.assertEqual(archived, [(0.55, "high")])

    def test_a_second_build_leaves_the_archive_alone(self) -> None:
        connection = self._warehouse().connection
        oac.run(connection)
        before = oac.table_fingerprint(connection, "archive.platinum_game_odds")
        summary = oac.run(connection)
        self.assertEqual(summary.archived_now, [])
        self.assertEqual(oac.table_fingerprint(connection, "archive.platinum_game_odds"), before)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM archive.manifest"), 8)

    def test_a_table_that_is_not_sbr_data_is_never_archived(self) -> None:
        connection = self._warehouse().connection
        connection.execute(
            "UPDATE meta.build_state SET builder = 'something else' WHERE table_name = 'platinum.game_odds'"
        )
        with self.assertRaises(oac.ArchiveError):
            oac.run(connection)
        # nothing was replaced: the table is still the SBR one
        self.assertEqual(
            query_int(connection, "SELECT count(open_home_prob_novig) FROM platinum.game_odds"), 1
        )

    def test_a_platinum_table_without_opening_lines_is_not_archived_as_sbr(self) -> None:
        connection = self._warehouse().connection
        connection.execute("UPDATE platinum.game_odds SET open_home_prob_novig = NULL")
        with self.assertRaises(oac.ArchiveError):
            oac.archive_sbr_odds(connection)

    def test_the_current_table_holds_closes_only_and_one_row_per_game(self) -> None:
        connection = self._warehouse().connection
        oac.run(connection)
        rows = connection.execute(
            """SELECT gamePk, n_books, open_home_prob, open_home_prob_novig, odds_match_conf,
                      close_source, round(close_home_prob_novig, 4)
               FROM platinum.game_odds ORDER BY gamePk"""
        ).fetchall()
        self.assertEqual(rows[0][:6], (1, 2.0, None, None, "schedule", "odds_api"))
        draftkings = 0.6 / (0.6 + 100 / 230)  # -150 / +130
        fanduel = (148 / 248) / (148 / 248 + 100 / 226)  # -148 / +126
        self.assertAlmostEqual(rows[0][6], (draftkings + fanduel) / 2, places=4)
        self.assertEqual(rows[1], (2, None, None, None, "unmatched", None, None))

    def test_the_old_columns_keep_their_names_order_and_types(self) -> None:
        connection = self._warehouse().connection
        oac.run(connection)
        for table, archive in (
            ("platinum.game_odds", "archive.platinum_game_odds"),
            ("platinum.game_spread_total", "archive.platinum_game_spread_total"),
        ):
            old = columns_of(connection, archive)
            self.assertEqual(columns_of(connection, table)[: len(old)], old, table)

    def test_the_run_line_and_total_reach_their_table(self) -> None:
        connection = self._warehouse().connection
        oac.run(connection)
        row = connection.execute(
            """SELECT spread_match_conf, spread_close_home_spread, spread_n_books_at_line,
                      spread_open_home_spread, total_match_conf, total_close_total, total_open_total
               FROM platinum.game_spread_total WHERE gamePk = 1"""
        ).fetchone()
        self.assertEqual(row, ("schedule", -1.5, 2.0, None, "schedule", 8.5, None))

    def test_every_table_is_recorded_as_built_by_this_module(self) -> None:
        connection = self._warehouse().connection
        oac.run(connection)
        builders = dict(
            connection.execute(
                """SELECT table_name, builder FROM meta.build_state
                   WHERE table_name IN ('platinum.game_odds', 'platinum.game_spread_total',
                                        'gold.odds_api_close_by_game', 'silver.odds_api_close_h2h')"""
            ).fetchall()
        )
        self.assertEqual(set(builders.values()), {oac.BUILDER_COMMAND})
        self.assertEqual(len(builders), 4)


class TestBoundaries(unittest.TestCase):
    """Edges of the rule that the real data never reaches, so only these tests cover them."""

    def test_a_snapshot_exactly_thirty_minutes_early_is_still_a_close(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline("2025-06-01T16:38:00Z", "draftkings", -150, 130)
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertAlmostEqual(float(close["lead_minutes"]), 30.0)
        self.assertTrue(close["usable"])

    def test_a_snapshot_a_second_past_thirty_minutes_early_is_not_a_close(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline("2025-06-01T16:37:59Z", "draftkings", -150, 130)
        self.assertFalse(warehouse.closes(oac.MONEYLINE).loc["draftkings", "usable"])

    def test_a_pair_summing_above_the_overround_limit_is_invalid(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, -150)
        close = warehouse.closes(oac.MONEYLINE).loc["draftkings"]
        self.assertAlmostEqual(float(close["overround"]), 1.2)
        self.assertTrue(close["invalid"])

    def test_two_lines_equally_far_from_even_go_to_the_lower_line(self) -> None:
        # 41/77 and 36/77 are the same distance from 0.5, but not as floats: without a tolerance
        # the rounding noise picks the line, and one of these two orders picks the higher total
        for low_prob, high_prob in ((41 / 77, 36 / 77), (36 / 77, 41 / 77)):
            closes = pd.DataFrame(
                [
                    {"game_pk": 1, "usable": True, "bookmaker_key": "a", "total": 7.0,
                     "over_prob_novig": low_prob, "over_dec": 1.9, "under_dec": 1.9},
                    {"game_pk": 1, "usable": True, "bookmaker_key": "b", "total": 7.5,
                     "over_prob_novig": high_prob, "over_dec": 1.9, "under_dec": 1.9},
                ]
            )  # fmt: skip
            row = oac.line_consensus(closes, oac.TOTALS, oac.TOTAL_NAMES).iloc[0]
            self.assertEqual(row["total_close_total"], 7.0, (low_prob, high_prob))
            self.assertTrue(row["total_line_tied"])

    def test_a_game_with_rows_but_no_usable_close_is_unmatched_in_platinum(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline("2025-05-31T16:55:38Z", "draftkings", -150, 130)
        add_sbr_tables(warehouse.connection)
        with mock.patch.object(oac, "MIN_CLOSE_COVERAGE", 0.0):
            oac.run(warehouse.connection)
        gold = warehouse.connection.execute(
            "SELECT h2h_n_books, close_home_prob_novig FROM gold.odds_api_close_by_game"
        ).fetchall()
        self.assertEqual(gold, [(0, None)])
        row = warehouse.connection.execute(
            """SELECT odds_match_conf, n_books, close_home_prob_novig, close_ts, close_source,
                      first_pitch_suspect
               FROM platinum.game_odds WHERE gamePk = 1"""
        ).fetchone()
        self.assertEqual(row, ("unmatched", None, None, None, None, None))

    def test_the_suspect_first_pitch_flag_reaches_the_platinum_tables(self) -> None:
        warehouse = Warehouse([{"first_pitch_ts": "2025-06-01T14:05:00Z"}])
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.spread(BEFORE, "draftkings", -1.5, 140, -165)
        warehouse.total(BEFORE, "draftkings", 8.5, -110, -110)
        add_sbr_tables(warehouse.connection)
        oac.run(warehouse.connection)
        odds = warehouse.connection.execute(
            """SELECT first_pitch_suspect, close_ts < close_cutoff_utc, close_ts > first_pitch_utc
               FROM platinum.game_odds WHERE gamePk = 1"""
        ).fetchone()
        self.assertEqual(odds, (True, True, True))
        lines = warehouse.connection.execute(
            "SELECT first_pitch_suspect FROM platinum.game_spread_total WHERE gamePk = 1"
        ).fetchone()
        self.assertEqual(lines, (True,))


def implied(price: int) -> float:
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def decimal(price: int) -> float:
    return 1 + price / 100 if price > 0 else 1 + 100 / -price


def minutes_before(minutes: float, seconds: float = 0) -> str:
    """A snapshot time that many minutes before the first pitch."""
    return (pd.Timestamp(FIRST_PITCH) - pd.Timedelta(minutes=minutes, seconds=seconds)).isoformat()


def built_warehouse() -> Warehouse:
    """A warehouse with one priced game in all three markets, built once."""
    warehouse = Warehouse()
    warehouse.connection.execute(
        "INSERT INTO silver.games VALUES (2, '2019-06-01 13:05:00', '2019-06-01', ?, ?, 1, 2)",
        [HOME, AWAY],
    )
    for book, home, away in (("draftkings", -150, 130), ("fanduel", -148, 126)):
        warehouse.moneyline(BEFORE, book, home, away)
        warehouse.spread(BEFORE, book, -1.5, 140, -165)
        warehouse.total(BEFORE, book, 8.5, -110, -110)
    add_sbr_tables(warehouse.connection)
    oac.run(warehouse.connection)
    return warehouse


class TestGates(unittest.TestCase):
    """Each gate must fail on the fault it is for, including when the value is simply missing."""

    connection: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.connection = built_warehouse().connection

    def _failed(self, table: str, change: str, rules: str) -> set[str]:
        self.connection.execute(f"CREATE OR REPLACE TEMP TABLE staged AS SELECT * FROM {table}")
        self.connection.execute(f"UPDATE staged SET {change}")
        if rules == "moneyline":
            found = oac.game_odds_rules(self.connection, "staged", max_books=2)
        elif rules == "lines":
            books = {"h2h": 2, "spreads": 2, "totals": 2}
            found = oac.game_spread_total_rules(self.connection, "staged", books)
        else:
            found = oac.close_table_rules(self.connection, "staged", oac.MONEYLINE, {})
        return {rule.check_name for rule in found if not rule.passed}

    def test_the_built_tables_pass_every_gate(self) -> None:
        for table, rules in (
            ("platinum.game_odds", "moneyline"),
            ("platinum.game_spread_total", "lines"),
            ("silver.odds_api_close_h2h", "books"),
        ):
            self.assertEqual(
                self._failed(
                    table, "gamePk = gamePk" if rules != "books" else "game_pk = game_pk", rules
                ),
                set(),
                table,
            )

    def test_moneyline_gates(self) -> None:
        cases = {
            "close_ts = NULL WHERE gamePk = 1": {"close_not_before_cutoff"},
            "close_ts = close_cutoff_utc WHERE gamePk = 1": {"close_not_before_cutoff"},
            "close_cutoff_utc = NULL WHERE gamePk = 1": {"close_not_before_cutoff"},
            "close_lead_minutes = NULL WHERE gamePk = 1": {"close_lead_out_of_range"},
            "close_lead_minutes = 500 WHERE gamePk = 1": {"close_lead_out_of_range"},
            "close_home_prob = NULL WHERE gamePk = 1": {"probability_out_of_range"},
            "close_home_prob_novig = 1.2 WHERE gamePk = 1": {"probability_out_of_range"},
            "close_home_dec = NULL WHERE gamePk = 1": {"decimal_odds_not_above_one"},
            "close_away_dec = 1.0 WHERE gamePk = 1": {"decimal_odds_not_above_one"},
            "n_books = NULL WHERE gamePk = 1": {"book_count_out_of_range"},
            "n_books = 3 WHERE gamePk = 1": {"book_count_out_of_range"},
            "close_source = NULL WHERE gamePk = 1": {"close_source_wrong"},
            "first_pitch_suspect = NULL WHERE gamePk = 1": {"suspect_flag_missing"},
            "open_home_prob = 0.5 WHERE gamePk = 2": {"opening_line_present"},
            "n_books = 3 WHERE gamePk = 2": {"value_without_a_close"},
            "odds_match_conf = NULL WHERE gamePk = 2": {
                "label_not_recognised", "label_disagrees_with_close",
            },
        }  # fmt: skip
        for change, expected in cases.items():
            self.assertEqual(
                self._failed("platinum.game_odds", change, "moneyline"), expected, change
            )

    def test_a_close_under_an_unknown_label_fails_several_gates(self) -> None:
        failed = self._failed(
            "platinum.game_odds", "odds_match_conf = 'high' WHERE gamePk = 1", "moneyline"
        )
        self.assertLessEqual(
            {"label_not_recognised", "label_disagrees_with_close", "moneyline_coverage"}, failed
        )

    def test_a_duplicated_game_fails_the_grain_gate(self) -> None:
        self.connection.execute(
            "CREATE OR REPLACE TEMP TABLE staged AS SELECT * FROM platinum.game_odds"
        )
        self.connection.execute(
            "INSERT INTO staged SELECT * FROM platinum.game_odds WHERE gamePk = 1"
        )
        failed = {
            r.check_name for r in oac.game_odds_rules(self.connection, "staged", 2) if not r.passed
        }
        self.assertEqual(failed, {"rows_differ_from_silver_games", "duplicate_game_pk"})

    def test_run_line_and_total_gates(self) -> None:
        cases = {
            "spread_close_ts = NULL WHERE gamePk = 1": {"spread_close_not_before_cutoff"},
            "total_close_lead_minutes = NULL WHERE gamePk = 1": {"total_close_lead_out_of_range"},
            "spread_close_home_cover_prob_novig = NULL WHERE gamePk = 1": {"spread_probability_out_of_range"},
            "total_close_over_prob_novig = 0 WHERE gamePk = 1": {"total_probability_out_of_range"},
            "total_close_under_dec = NULL WHERE gamePk = 1": {"total_decimal_odds_not_above_one"},
            "spread_close_home_spread = -7.5 WHERE gamePk = 1": {"spread_line_out_of_range"},
            "spread_close_home_spread = -2.0 WHERE gamePk = 1": {"spread_line_out_of_range"},
            "spread_close_home_spread = -0.5 WHERE gamePk = 1": {"spread_line_out_of_range"},
            "total_close_total = 0.5 WHERE gamePk = 1": {"total_line_out_of_range"},
            "spread_n_books = 99 WHERE gamePk = 1": {"spread_book_count_out_of_range"},
            "total_n_books_at_line = 9 WHERE gamePk = 1": {"total_books_at_line_out_of_range"},
            "spread_line_tied = NULL WHERE gamePk = 1": {"spread_tie_flag_missing"},
            "close_source = NULL WHERE gamePk = 1": {"shared_column_missing"},
            "total_open_total = 8.5 WHERE gamePk = 2": {"opening_line_present"},
            "total_n_books = 2 WHERE gamePk = 2": {"total_value_without_a_close"},
            "total_match_conf = 'high' WHERE gamePk = 2": {"total_label_not_recognised"},
        }  # fmt: skip
        for change, expected in cases.items():
            self.assertEqual(
                self._failed("platinum.game_spread_total", change, "lines"), expected, change
            )

    def test_per_book_gates(self) -> None:
        book = "bookmaker_key = 'draftkings'"
        cases = {
            f"close_ts = NULL WHERE {book}": {"close_not_before_cutoff"},
            f"lead_minutes = NULL WHERE {book}": {"flag_or_lead_missing", "usable_but_flagged"},
            f"invalid = TRUE WHERE {book}": {"usable_but_flagged"},
            f"at_game_close = FALSE WHERE {book}": {"usable_but_flagged"},
            f"home_price = NULL WHERE {book}": {"usable_without_a_price"},
            f"home_prob_novig = NULL WHERE {book}": {"usable_without_a_price"},
            "bookmaker_key = 'draftkings'": {"duplicate_game_and_book"},
        }
        for change, expected in cases.items():
            self.assertEqual(
                self._failed("silver.odds_api_close_h2h", change, "books"), expected, change
            )

    def test_a_pairing_problem_is_a_failed_gate(self) -> None:
        self.connection.execute(
            "CREATE OR REPLACE TEMP TABLE staged AS SELECT * FROM silver.odds_api_close_h2h"
        )
        problems = {
            "outcomes_on_neither_side": 0,
            "book_rows_missing_a_side": 2,
            "duplicate_book_rows": 0,
        }
        rules = oac.close_table_rules(self.connection, "staged", oac.MONEYLINE, problems)
        self.assertEqual(
            {r.check_name for r in rules if not r.passed}, {"book_rows_missing_a_side"}
        )

    def test_a_rebuild_may_not_lose_closes_unless_allowed(self) -> None:
        self.connection.execute(
            """CREATE OR REPLACE TEMP TABLE staged AS
               SELECT * REPLACE ('unmatched' AS odds_match_conf) FROM platinum.game_odds"""
        )
        arguments = (
            self.connection,
            "staged",
            "platinum.game_odds",
            "odds_match_conf",
            "not_fewer",
        )
        self.assertFalse(oac.not_fewer_rule(*arguments, allow_fewer=False).passed)
        self.assertTrue(oac.not_fewer_rule(*arguments, allow_fewer=True).passed)


class TestGateEnforcement(unittest.TestCase):
    """A failed gate, or a failure while replacing, must leave every table as it was."""

    def _half_covered(self) -> Warehouse:
        # two MLB games have a matched event, but only game 1 has prices
        second = {"game_pk": 3, "local_date": "2025-06-02", "scheduled_ts": "2025-06-02T17:05:00Z",
                  "first_pitch_ts": "2025-06-02T17:08:00Z"}  # fmt: skip
        warehouse = Warehouse([{}, second], events=[("e1", 1, "primary"), ("e3", 3, "primary")])
        warehouse.connection.execute(
            "INSERT INTO silver.games VALUES (3, '2025-06-02 13:05:00', '2025-06-02', ?, ?, 2, 1)",
            [HOME, AWAY],
        )
        for book in ("draftkings", "fanduel"):
            warehouse.moneyline(BEFORE, book, -150, 130)
            warehouse.spread(BEFORE, book, -1.5, 140, -165)
            warehouse.total(BEFORE, book, 8.5, -110, -110)
        add_sbr_tables(warehouse.connection)
        return warehouse

    def test_too_few_games_with_a_close_stops_the_build_and_replaces_nothing(self) -> None:
        connection = self._half_covered().connection
        with self.assertRaisesRegex(DataQualityError, "moneyline_coverage: 1 of 2"):
            oac.run(connection)
        # the SBR table is still in place and no close table was written
        self.assertEqual(
            query_int(connection, "SELECT count(open_home_prob_novig) FROM platinum.game_odds"), 1
        )
        written = query_int(
            connection,
            "SELECT count(*) FROM information_schema.tables WHERE table_name LIKE 'odds_api_close%'",
        )
        self.assertEqual(written, 0)
        failed = connection.execute(
            "SELECT check_name FROM meta.dq_results WHERE NOT passed ORDER BY check_name"
        ).fetchall()
        self.assertIn(("moneyline_coverage",), failed)

    def test_a_failure_while_replacing_rolls_every_table_back(self) -> None:
        warehouse = Warehouse()
        for book in ("draftkings", "fanduel"):
            warehouse.moneyline(BEFORE, book, -150, 130)
            warehouse.spread(BEFORE, book, -1.5, 140, -165)
            warehouse.total(BEFORE, book, 8.5, -110, -110)
        connection = warehouse.connection
        add_sbr_tables(connection)
        calls = {"n": 0}

        def fail_on_the_fifth(*arguments: object, **keywords: object) -> int:
            calls["n"] += 1
            if calls["n"] == 5:
                raise RuntimeError("disk full")
            return materialize_table(*arguments, **keywords)  # type: ignore[arg-type]

        with (
            mock.patch.object(oac, "materialize_table", side_effect=fail_on_the_fifth),
            self.assertRaisesRegex(RuntimeError, "disk full"),
        ):
            oac.run(connection)
        # four tables had been replaced inside the transaction; none of them is there now
        self.assertEqual(
            query_int(
                connection,
                "SELECT count(*) FROM information_schema.tables WHERE table_name LIKE 'odds_api_close%'",
            ),
            0,
        )
        self.assertEqual(
            query_int(connection, "SELECT count(open_home_prob_novig) FROM platinum.game_odds"), 1
        )
        builder = connection.execute(
            "SELECT builder FROM meta.build_state WHERE table_name = 'platinum.game_odds'"
        ).fetchone()
        self.assertEqual(builder, (oac.SBR_BUILDER,))
        # and a clean rerun completes
        self.assertEqual(oac.run(connection).mlb_games_with_close["moneyline"], 1)


class TestArchiveSafety(unittest.TestCase):
    def test_a_changed_archive_table_stops_the_next_build(self) -> None:
        connection = built_warehouse().connection
        connection.execute("UPDATE archive.platinum_game_odds SET open_home_prob_novig = 0.99")
        with self.assertRaisesRegex(oac.ArchiveError, "no longer matches its manifest row"):
            oac.run(connection)

    def test_an_archive_table_without_a_manifest_row_stops_the_build(self) -> None:
        connection = built_warehouse().connection
        connection.execute(
            "DELETE FROM archive.manifest WHERE archive_table = 'archive.gold_odds_by_game'"
        )
        with self.assertRaisesRegex(oac.ArchiveError, "has 0 manifest rows"):
            oac.run(connection)

    def test_a_failed_copy_leaves_no_archive_table_behind(self) -> None:
        warehouse = Warehouse()
        add_sbr_tables(warehouse.connection)
        real = oac.table_fingerprint
        seen: list[str] = []

        def wrong_for_the_copy(
            connection: duckdb.DuckDBPyConnection, table: str
        ) -> tuple[int, str, str]:
            seen.append(table)
            rows, row_hash, columns = real(connection, table)
            return (
                (rows + 1, row_hash, columns)
                if table.startswith("archive.")
                else (rows, row_hash, columns)
            )

        with (
            mock.patch.object(oac, "table_fingerprint", side_effect=wrong_for_the_copy),
            self.assertRaisesRegex(oac.ArchiveError, "differs from it"),
        ):
            oac.archive_sbr_odds(warehouse.connection)
        tables = query_int(
            warehouse.connection,
            """SELECT count(*) FROM information_schema.tables
               WHERE table_schema = 'archive' AND table_name <> 'manifest'""",
        )
        self.assertEqual(tables, 0)
        self.assertEqual(
            query_int(warehouse.connection, "SELECT count(*) FROM archive.manifest"), 0
        )

    def test_a_warehouse_that_never_had_the_sbr_tables_still_builds(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "draftkings", -150, 130)
        warehouse.spread(BEFORE, "draftkings", -1.5, 140, -165)
        warehouse.total(BEFORE, "draftkings", 8.5, -110, -110)
        summary = oac.run(warehouse.connection)
        self.assertEqual(summary.archived_now, [])
        self.assertEqual(summary.mlb_games_with_close["moneyline"], 1)

    def test_the_archive_is_kept_as_files_and_restored_into_a_rebuilt_warehouse(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "sbr_odds"
            first = Warehouse()
            first.moneyline(BEFORE, "draftkings", -150, 130)
            first.spread(BEFORE, "draftkings", -1.5, 140, -165)
            first.total(BEFORE, "draftkings", 8.5, -110, -110)
            add_sbr_tables(first.connection)
            oac.run(first.connection, archive_dir=directory)
            original = oac.table_fingerprint(first.connection, "archive.platinum_game_odds")
            self.assertEqual(len(list(directory.glob("*.parquet"))), 8)
            self.assertEqual(len(json.loads((directory / "manifest.json").read_text())), 8)

            # a rebuilt warehouse: no SBR platinum tables and no archive schema
            rebuilt = Warehouse()
            rebuilt.moneyline(BEFORE, "draftkings", -150, 130)
            rebuilt.spread(BEFORE, "draftkings", -1.5, 140, -165)
            rebuilt.total(BEFORE, "draftkings", 8.5, -110, -110)
            summary = oac.run(rebuilt.connection, archive_dir=directory)
            self.assertEqual(summary.archived_now, [])
            self.assertEqual(
                oac.table_fingerprint(rebuilt.connection, "archive.platinum_game_odds"), original
            )
            self.assertEqual(
                query_int(rebuilt.connection, "SELECT count(*) FROM archive.manifest"), 8
            )
            self.assertEqual(
                rebuilt.connection.execute(
                    "SELECT open_home_prob_novig FROM archive.platinum_game_odds"
                ).fetchall(),
                [(0.55,)],
            )

    def test_a_missing_archive_file_stops_the_restore(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            first = Warehouse()
            add_sbr_tables(first.connection)
            oac.archive_sbr_odds(first.connection, directory)
            (directory / "platinum_game_odds.parquet").unlink()
            with self.assertRaisesRegex(oac.ArchiveError, "is missing"):
                oac.restore_archive(Warehouse().connection, directory)

    def test_a_tampered_archive_file_is_not_restored(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            first = Warehouse()
            add_sbr_tables(first.connection)
            oac.archive_sbr_odds(first.connection, directory)
            first.connection.execute(
                f"""COPY (SELECT * REPLACE (0.99 AS open_home_prob_novig) FROM archive.platinum_game_odds)
                    TO '{directory / "platinum_game_odds.parquet"}' (FORMAT PARQUET)"""
            )
            rebuilt = Warehouse().connection
            with self.assertRaisesRegex(oac.ArchiveError, "no longer matches the record"):
                oac.restore_archive(rebuilt, directory)
            self.assertEqual(
                query_int(
                    rebuilt,
                    "SELECT count(*) FROM information_schema.tables WHERE table_name = 'platinum_game_odds'",
                ),
                0,
            )


class TestScheduleGuards(unittest.TestCase):
    def test_a_year_with_no_games_stops_the_fetch(self) -> None:
        def get(url: str, params: dict[str, object], timeout: int) -> FakeResponse:
            if params["startDate"] == "2025-01-01":
                return FakeResponse({"dates": []})
            return FakeResponse(schedule_payload(FIRST_PITCH))

        with self.assertRaisesRegex(ValueError, "no games for 2025"):
            oac.fetch_first_pitch(get)

    def test_a_schedule_with_fewer_played_games_does_not_replace_the_stored_one(self) -> None:
        connection = Warehouse([{}, {"game_pk": 2}]).connection
        with self.assertRaisesRegex(ValueError, "1 played games but bronze.mlb_first_pitch has 2"):
            oac.write_first_pitch(connection, first_pitch_frame([{}]))
        self.assertEqual(query_int(connection, "SELECT count(*) FROM bronze.mlb_first_pitch"), 2)

    def test_an_exact_duplicate_in_the_stored_table_is_not_counted_twice(self) -> None:
        connection = Warehouse([{}, {}]).connection  # the same game stored twice
        oac.write_first_pitch(connection, first_pitch_frame([{}]))
        self.assertEqual(query_int(connection, "SELECT count(*) FROM bronze.mlb_first_pitch"), 1)

    def test_a_build_without_first_pitch_times_says_so_before_touching_anything(self) -> None:
        connection = duckdb.connect(":memory:")
        with self.assertRaisesRegex(ValueError, "build once without --no-fetch"):
            oac.run(connection)
        self.assertEqual(
            query_int(
                connection,
                "SELECT count(*) FROM information_schema.schemata WHERE schema_name = 'archive'",
            ),
            0,
        )

    def test_a_shortened_game_is_a_played_game(self) -> None:
        cutoffs = oac.game_cutoffs(Warehouse([{"status": "Completed Early"}]).connection)
        self.assertEqual(list(cutoffs["game_pk"]), [1])

    def test_a_first_pitch_exactly_five_minutes_early_is_believed(self) -> None:
        cutoff = oac.game_cutoffs(
            Warehouse([{"first_pitch_ts": "2025-06-01T17:00:00Z"}]).connection
        ).iloc[0]
        self.assertFalse(cutoff["first_pitch_suspect"])
        late = oac.game_cutoffs(
            Warehouse([{"first_pitch_ts": "2025-06-01T16:59:59Z"}]).connection
        ).iloc[0]
        self.assertTrue(late["first_pitch_suspect"])


class TestRuleDetails(unittest.TestCase):
    """Cases of the written rule that no real game reaches."""

    def test_the_primary_with_the_later_snapshot_supplies_the_close(self) -> None:
        warehouse = Warehouse(events=[("e2", 1, "primary"), ("e1", 1, "primary")])
        warehouse.moneyline(minutes_before(20), "dk", -150, 130, event="e1")
        warehouse.moneyline(minutes_before(10), "dk", -170, 150, event="e2")
        close = warehouse.closes(oac.MONEYLINE).loc["dk"]
        self.assertEqual((close["event_id"], close["home_price"]), ("e2", -170))

    def test_primaries_tied_on_the_snapshot_go_to_the_lower_event_id(self) -> None:
        warehouse = Warehouse(events=[("e2", 1, "primary"), ("e1", 1, "primary")])
        warehouse.moneyline(minutes_before(10), "dk", -150, 130, event="e1")
        warehouse.moneyline(minutes_before(10), "dk", -170, 150, event="e2")
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["dk", "event_id"], "e1")

    def test_a_primary_exactly_at_the_lead_limit_keeps_the_close(self) -> None:
        events = [("e1", 1, "primary"), ("e2", 1, "secondary")]
        on_time = Warehouse(events=events)
        on_time.moneyline(minutes_before(30), "dk", -150, 130, event="e1")
        on_time.moneyline(minutes_before(5), "dk", -170, 150, event="e2")
        self.assertEqual(on_time.closes(oac.MONEYLINE).loc["dk", "event_id"], "e1")
        late = Warehouse(events=events)
        late.moneyline(minutes_before(30, 1), "dk", -150, 130, event="e1")
        late.moneyline(minutes_before(5), "dk", -170, 150, event="e2")
        close = late.closes(oac.MONEYLINE).loc["dk"]
        self.assertEqual((close["event_id"], bool(close["usable"])), ("e2", True))

    def test_with_no_primary_in_time_ties_go_to_the_primary_then_the_lower_event_id(self) -> None:
        events = [("e1", 1, "primary"), ("e2", 1, "secondary"), ("e0", 1, "secondary")]
        tied = Warehouse(events=events)
        for event in ("e1", "e2", "e0"):
            tied.moneyline(minutes_before(45), "dk", -150, 130, event=event)
        self.assertEqual(tied.closes(oac.MONEYLINE).loc["dk", "event_id"], "e1")
        later = Warehouse(events=events)
        later.moneyline(minutes_before(50), "dk", -150, 130, event="e1")
        later.moneyline(minutes_before(45), "dk", -150, 130, event="e2")
        later.moneyline(minutes_before(45), "dk", -150, 130, event="e0")
        self.assertEqual(later.closes(oac.MONEYLINE).loc["dk", "event_id"], "e0")

    def test_the_fallback_is_the_latest_valid_row_not_the_earliest(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(minutes_before(25), "dk", -150, 130)
        warehouse.moneyline(minutes_before(15), "dk", -155, 135)
        warehouse.moneyline(minutes_before(5), "dk", -10000, -10000)
        warehouse.moneyline(minutes_before(5), "fd", -152, 132)
        close = warehouse.closes(oac.MONEYLINE).loc["dk"]
        self.assertEqual(
            (close["home_price"], bool(close["fallback"]), bool(close["usable"])),
            (-155, True, False),
        )

    def test_a_total_falls_back_too(self) -> None:
        warehouse = Warehouse()
        warehouse.total(minutes_before(15), "dk", 8.5, -110, -110)
        warehouse.total(minutes_before(5), "dk", 2.5, -110, -110)
        close = warehouse.closes(oac.TOTALS).loc["dk"]
        self.assertEqual((close["total"], bool(close["fallback"])), (8.5, True))

    def test_two_books_far_apart_are_both_outliers(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "a", -150, 130)
        warehouse.moneyline(BEFORE, "b", 130, -150)
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertTrue(closes["outlier"].all())
        self.assertFalse(closes["usable"].any())

    def test_the_outlier_median_leaves_out_invalid_and_absent_books(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "a", -150, 130)
        warehouse.moneyline(BEFORE, "b", -152, 132)
        warehouse.moneyline(BEFORE, "c", -10000, -10000)
        warehouse.moneyline(minutes_before(25), "d", 400, -500)
        closes = warehouse.closes(oac.MONEYLINE)
        self.assertFalse(closes["outlier"].any())
        self.assertEqual(int(closes["usable"].sum()), 2)

    def test_a_price_just_inside_the_outlier_limit_is_kept_and_one_outside_is_not(self) -> None:
        # the other two books are at 0.5; a book 0.04 away stays, a book 0.06 away goes
        for price, outlier in ((-117, False), (-127, True)):
            warehouse = Warehouse()
            warehouse.moneyline(BEFORE, "a", -105, -105)
            warehouse.moneyline(BEFORE, "b", -105, -105)
            warehouse.moneyline(BEFORE, "c", price, -price)
            close = warehouse.closes(oac.MONEYLINE).loc["c"]
            self.assertEqual(bool(close["outlier"]), outlier, (price, close["home_prob_novig"]))

    def test_a_total_exactly_two_runs_from_the_other_book_is_not_an_outlier(self) -> None:
        warehouse = Warehouse()
        warehouse.total(BEFORE, "a", 8.5, -110, -110)
        warehouse.total(BEFORE, "b", 10.5, -110, -110)
        self.assertFalse(warehouse.closes(oac.TOTALS)["outlier"].any())

    def test_run_lines_are_never_outliers(self) -> None:
        warehouse = Warehouse()
        warehouse.spread(BEFORE, "a", -1.5, 150, -180)
        warehouse.spread(BEFORE, "b", 1.5, -180, 150)
        warehouse.spread(BEFORE, "c", -1.5, 150, -180)
        closes = warehouse.closes(oac.SPREADS)
        self.assertFalse(closes["outlier"].any())
        self.assertTrue(closes["usable"].all())

    def _raw_spread(self, warehouse: Warehouse, book: str, home: float, away: float) -> None:
        for name, side, point, price in ((HOME, "home", home, 150), (AWAY, "away", away, -180)):
            warehouse._outcome(
                "silver.odds_api_spread_total_prices",
                {"snapshot_ts": BEFORE, "event_id": "e1", "bookmaker_key": book, "outcome_name": name,
                 "outcome_side": side, "price": price, "market_key": "spreads", "point": point},
            )  # fmt: skip

    def test_each_run_line_rule(self) -> None:
        warehouse = Warehouse()
        self._raw_spread(warehouse, "not_mirrored", -1.5, 2.5)
        self._raw_spread(warehouse, "too_big", -7.5, 7.5)
        self._raw_spread(warehouse, "too_small", -0.5, 0.5)
        self._raw_spread(warehouse, "largest", -6.5, 6.5)
        invalid = warehouse.closes(oac.SPREADS)["invalid"]
        self.assertEqual(
            invalid.to_dict(),
            {"largest": False, "not_mirrored": True, "too_big": True, "too_small": True},
        )

    def test_a_total_whose_two_sides_name_different_lines_is_invalid(self) -> None:
        warehouse = Warehouse()
        for name, point in (("Over", 8.5), ("Under", 9.0)):
            warehouse._outcome(
                "silver.odds_api_spread_total_prices",
                {"snapshot_ts": BEFORE, "event_id": "e1", "bookmaker_key": "x", "outcome_name": name,
                 "outcome_side": name.lower(), "price": -110, "market_key": "totals", "point": point},
            )  # fmt: skip
        warehouse.total(BEFORE, "five", 5.0, -110, -110)
        closes = warehouse.closes(oac.TOTALS)
        self.assertTrue(closes.loc["x", "invalid"])
        self.assertTrue(closes.loc["x", "line_disagrees"])
        self.assertFalse(closes.loc["five", "invalid"])

    def test_each_price_rule(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "under_100", -90, 110)
        warehouse.moneyline(BEFORE, "sums_below_one", 120, 110)
        warehouse.moneyline(BEFORE, "sums_above_limit", -150, -150)
        warehouse.moneyline(BEFORE, "real", -150, 130)
        invalid = warehouse.closes(oac.MONEYLINE)["invalid"]
        self.assertEqual(
            invalid.to_dict(),
            {"real": False, "sums_above_limit": True, "sums_below_one": True, "under_100": True},
        )

    def test_a_missing_price_is_not_a_valid_price(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "dk", -150, 130)
        warehouse.connection.execute(
            "UPDATE silver.odds_api_h2h_prices SET price = NULL WHERE outcome_name = ?", [HOME]
        )
        close = warehouse.closes(oac.MONEYLINE).loc["dk"]
        self.assertTrue(close["invalid"])
        self.assertFalse(close["usable"])

    def test_with_equal_update_times_the_lower_copy_is_used(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "dk", -150, 130, copy_no=1)
        warehouse.moneyline(BEFORE, "dk", -160, 140, copy_no=0)
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["dk", "home_price"], -160)

    def test_the_all_star_sides_pair_with_the_schedules_names(self) -> None:
        warehouse = Warehouse(
            [
                {
                    "home_team": "American League All-Stars",
                    "away_team": "National League All-Stars",
                    "game_type": "A",
                }
            ]
        )
        warehouse.moneyline(BEFORE, "dk", -120, 100, home="American League", away="National League")
        self.assertEqual(warehouse.closes(oac.MONEYLINE).loc["dk", "home_price"], -120)

    def test_run_line_sides_follow_the_teams_when_the_feed_swaps_its_labels(self) -> None:
        warehouse = Warehouse()
        for name, side, point, price in ((HOME, "away", -1.5, 150), (AWAY, "home", 1.5, -180)):
            warehouse._outcome(
                "silver.odds_api_spread_total_prices",
                {"snapshot_ts": BEFORE, "event_id": "e1", "bookmaker_key": "dk", "outcome_name": name,
                 "outcome_side": side, "price": price, "market_key": "spreads", "point": point},
            )  # fmt: skip
        close = warehouse.closes(oac.SPREADS).loc["dk"]
        self.assertEqual(
            (close["home_spread"], close["home_price"], close["away_price"]), (-1.5, 150, -180)
        )

    def test_an_outcome_that_is_neither_team_is_reported(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "dk", -150, 130, home="Boston Red Sox")
        cutoffs = oac.game_cutoffs(warehouse.connection)
        _, problems = oac.market_closes(warehouse.connection, oac.MONEYLINE, cutoffs)
        self.assertEqual(problems["outcomes_on_neither_side"], 1)
        self.assertEqual(problems["book_rows_missing_a_side"], 1)


class TestThreeBookConsensus(unittest.TestCase):
    """Three books with different values, so a median cannot be mistaken for a mean."""

    def test_the_moneyline_consensus_is_a_median(self) -> None:
        closes = pd.DataFrame(
            [
                {"game_pk": 1, "usable": True, "bookmaker_key": book, "home_prob": prob + 0.02,
                 "home_prob_novig": prob, "home_dec": home_dec, "away_dec": away_dec}
                for book, prob, home_dec, away_dec in (
                    ("a", 0.50, 2.00, 1.70), ("b", 0.52, 2.20, 1.80), ("c", 0.60, 2.60, 1.95),
                )
            ]
        )  # fmt: skip
        row = oac.moneyline_consensus(closes).iloc[0]
        self.assertEqual(row["h2h_n_books"], 3)
        self.assertAlmostEqual(row["close_home_prob"], 0.54)
        self.assertAlmostEqual(row["close_home_prob_novig"], 0.52)
        self.assertAlmostEqual(row["close_home_dec"], 2.20)
        self.assertAlmostEqual(row["close_away_dec"], 1.80)

    def test_the_line_consensus_is_a_median_over_the_books_at_the_line(self) -> None:
        closes = pd.DataFrame(
            [
                {"game_pk": 1, "usable": True, "bookmaker_key": book, "total": total,
                 "over_prob_novig": prob, "over_dec": over_dec, "under_dec": under_dec}
                for book, total, prob, over_dec, under_dec in (
                    ("a", 8.5, 0.40, 2.00, 1.70), ("b", 8.5, 0.42, 2.20, 1.80),
                    ("c", 8.5, 0.50, 2.60, 1.95), ("d", 9.0, 0.90, 9.00, 1.05),
                )
            ]
        )  # fmt: skip
        row = oac.line_consensus(closes, oac.TOTALS, oac.TOTAL_NAMES).iloc[0]
        self.assertEqual(
            (row["total_close_total"], row["total_n_books"], row["total_n_books_at_line"]),
            (8.5, 4, 3),
        )
        self.assertAlmostEqual(row["total_close_over_prob_novig"], 0.42)
        self.assertAlmostEqual(row["total_close_over_dec"], 2.20)
        self.assertAlmostEqual(row["total_close_under_dec"], 1.80)


class TestPlatinumValues(unittest.TestCase):
    """Every value column of the two platinum tables, from three books with different prices."""

    MONEYLINES = (("a", -150, 130), ("b", -140, 122), ("c", -170, 145))
    RUN_LINES = (("a", 140, -165), ("b", 150, -175), ("c", 135, -160))
    TOTALS = (("a", -112, -108), ("b", -105, -115), ("c", -120, 100))
    connection: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        warehouse = Warehouse()
        for book, home, away in cls.MONEYLINES:
            warehouse.moneyline(BEFORE, book, home, away)
        for book, home, away in cls.RUN_LINES:
            warehouse.spread(BEFORE, book, -1.5, home, away)
        for book, over, under in cls.TOTALS:
            warehouse.total(BEFORE, book, 8.5, over, under)
        add_sbr_tables(warehouse.connection)
        oac.run(warehouse.connection)
        cls.connection = warehouse.connection

    @staticmethod
    def _middle(values: list[float]) -> float:
        return sorted(values)[1]

    def test_the_moneyline_columns(self) -> None:
        row = query_row(
            self.connection,
            """SELECT n_books, close_home_prob, close_home_prob_novig, close_home_dec, close_away_dec,
                      close_lead_minutes, close_ts = TIMESTAMPTZ '2025-06-01 16:55:38+00',
                      first_pitch_utc = TIMESTAMPTZ '2025-06-01 17:08:00+00',
                      close_cutoff_utc = first_pitch_utc, start_utc = TIMESTAMPTZ '2025-06-01 17:05:00+00',
                      game_type, first_pitch_suspect
               FROM platinum.game_odds WHERE gamePk = 1""",
        )
        pairs = [(home, away) for _, home, away in self.MONEYLINES]
        self.assertEqual(row[0], 3.0)
        self.assertAlmostEqual(row[1], self._middle([implied(h) for h, _ in pairs]))
        self.assertAlmostEqual(
            row[2], self._middle([implied(h) / (implied(h) + implied(a)) for h, a in pairs])
        )
        self.assertAlmostEqual(row[3], self._middle([decimal(h) for h, _ in pairs]))
        self.assertAlmostEqual(row[4], self._middle([decimal(a) for _, a in pairs]))
        self.assertNotAlmostEqual(row[3], row[4])
        self.assertAlmostEqual(row[5], 742 / 60)
        self.assertEqual(row[6:], (True, True, True, True, "R", False))

    def test_the_run_line_and_total_columns(self) -> None:
        row = query_row(
            self.connection,
            """SELECT spread_n_books, spread_close_home_spread, spread_n_books_at_line,
                      spread_close_home_cover_prob_novig, spread_close_home_dec, spread_close_away_dec,
                      total_n_books, total_close_total, total_n_books_at_line,
                      total_close_over_prob_novig, total_close_over_dec, total_close_under_dec,
                      spread_line_tied, total_line_tied, spread_close_lead_minutes, total_close_lead_minutes
               FROM platinum.game_spread_total WHERE gamePk = 1""",
        )
        runs = [(home, away) for _, home, away in self.RUN_LINES]
        totals = [(over, under) for _, over, under in self.TOTALS]
        self.assertEqual(row[:3], (3.0, -1.5, 3.0))
        self.assertAlmostEqual(
            row[3], self._middle([implied(h) / (implied(h) + implied(a)) for h, a in runs])
        )
        self.assertAlmostEqual(row[4], self._middle([decimal(h) for h, _ in runs]))
        self.assertAlmostEqual(row[5], self._middle([decimal(a) for _, a in runs]))
        self.assertEqual(row[6:9], (3.0, 8.5, 3.0))
        self.assertAlmostEqual(
            row[9], self._middle([implied(o) / (implied(o) + implied(u)) for o, u in totals])
        )
        self.assertAlmostEqual(row[10], self._middle([decimal(o) for o, _ in totals]))
        self.assertAlmostEqual(row[11], self._middle([decimal(u) for _, u in totals]))
        self.assertEqual(row[12:14], (False, False))
        self.assertAlmostEqual(row[14], 742 / 60)
        self.assertAlmostEqual(row[15], 742 / 60)
        # the four payouts are all different, so a swapped column cannot pass
        self.assertEqual(len({round(value, 6) for value in (row[4], row[5], row[10], row[11])}), 4)

    def test_a_market_with_no_close_is_unmatched_while_the_others_are_not(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "a", -150, 130)
        warehouse.spread(BEFORE, "a", -1.5, 140, -165)
        add_sbr_tables(warehouse.connection)
        with mock.patch.object(oac, "MIN_CLOSE_COVERAGE", 0.0):
            oac.run(warehouse.connection)
        row = warehouse.connection.execute(
            """SELECT spread_match_conf, spread_close_home_spread, total_match_conf, total_close_total,
                      total_n_books, close_source
               FROM platinum.game_spread_total WHERE gamePk = 1"""
        ).fetchone()
        self.assertEqual(row, ("schedule", -1.5, "unmatched", None, None, "odds_api"))


class TestRemainingRuleCases(unittest.TestCase):
    """Cases a mutation run showed no other test pinned down."""

    def test_the_cutoff_is_the_earliest_first_pitch_and_the_first_listing_names_the_teams(
        self,
    ) -> None:
        resumed: dict[str, object] = {
            "local_date": "2025-06-02",
            "scheduled_ts": "2025-06-02T17:05:00Z",
            "first_pitch_ts": "2025-06-02T17:09:00Z",
            "home_team": AWAY,
            "away_team": HOME,
        }
        cutoff = oac.game_cutoffs(Warehouse([{}, resumed]).connection).iloc[0]
        self.assertEqual(cutoff["first_pitch_ts"], utc(FIRST_PITCH))
        self.assertEqual((cutoff["home_team"], cutoff["away_team"]), (HOME, AWAY))

    def test_an_unplayed_listing_supplies_the_close_when_it_is_the_only_one(self) -> None:
        warehouse = Warehouse(events=[("e1", 1, "unplayed")])
        warehouse.moneyline(BEFORE, "dk", -150, 130)
        close = warehouse.closes(oac.MONEYLINE).loc["dk"]
        self.assertEqual((close["event_role"], bool(close["usable"])), ("unplayed", True))

    def test_a_book_rows_update_time_is_the_later_of_its_two_sides(self) -> None:
        early, late = "2025-06-01T16:50:00Z", "2025-06-01T16:54:00Z"
        for home_updated, away_updated in ((early, late), (late, early)):
            warehouse = Warehouse()
            for name, side, price, updated in (
                (HOME, "home", -150, home_updated),
                (AWAY, "away", 130, away_updated),
            ):
                warehouse._outcome(
                    "silver.odds_api_h2h_prices",
                    {"snapshot_ts": BEFORE, "event_id": "e1", "bookmaker_key": "dk", "outcome_name": name,
                     "outcome_side": side, "price": price, "market_last_update": updated},
                )  # fmt: skip
            close = warehouse.closes(oac.MONEYLINE).loc["dk"]
            self.assertEqual(close["market_last_update"], utc(late), (home_updated, away_updated))

    def test_the_total_is_the_over_sides_line(self) -> None:
        warehouse = Warehouse()
        for name, point in (("Over", 8.5), ("Under", 9.0)):
            warehouse._outcome(
                "silver.odds_api_spread_total_prices",
                {"snapshot_ts": BEFORE, "event_id": "e1", "bookmaker_key": "x", "outcome_name": name,
                 "outcome_side": name.lower(), "price": -110, "market_key": "totals", "point": point},
            )  # fmt: skip
        self.assertEqual(warehouse.closes(oac.TOTALS).loc["x", "total"], 8.5)

    def test_a_pair_just_inside_the_upper_overround_limit_is_valid(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "dk", -130, -110)
        close = warehouse.closes(oac.MONEYLINE).loc["dk"]
        self.assertTrue(1.08 < close["overround"] < 1.10)
        self.assertFalse(close["invalid"])

    def test_after_scheduled_is_true_from_the_scheduled_time_on_and_false_before(self) -> None:
        for snapshot, expected in ((BEFORE, False), (SCHEDULED, True), (AT_START, True)):
            warehouse = Warehouse()
            warehouse.moneyline(snapshot, "dk", -150, 130)
            self.assertEqual(
                bool(warehouse.closes(oac.MONEYLINE).loc["dk", "after_scheduled"]),
                expected,
                snapshot,
            )

    def test_a_total_three_and_a_half_runs_from_the_others_is_an_outlier(self) -> None:
        warehouse = Warehouse()
        for book in ("a", "b", "c"):
            warehouse.total(BEFORE, book, 7.5, -110, -110)
        warehouse.total(BEFORE, "d", 11.0, -110, -110)
        closes = warehouse.closes(oac.TOTALS)
        self.assertEqual(
            closes["outlier"].to_dict(), {"a": False, "b": False, "c": False, "d": True}
        )

    def test_the_outlier_distance_is_measured_from_the_other_books_only(self) -> None:
        # two books 0.06 apart: each is 0.06 from the other, but only 0.03 from the median of both
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "a", -105, -105)
        warehouse.moneyline(BEFORE, "b", -127, 127)
        closes = warehouse.closes(oac.MONEYLINE)
        novig = closes["home_prob_novig"].astype(float)
        gap = abs(novig["a"] - novig["b"])
        self.assertTrue(0.05 < gap < 0.10)
        self.assertTrue(closes["outlier"].all())

    def test_each_market_keeps_its_own_close_time_and_the_feeds_start_time(self) -> None:
        warehouse = Warehouse()
        for book in ("a", "b"):
            warehouse.moneyline(BEFORE, book, -150, 130, commence_ts="2025-06-01T17:07:00Z")
            warehouse.spread(minutes_before(20), book, -1.5, 140, -165)
            warehouse.total(minutes_before(25), book, 8.5, -110, -110)
        add_sbr_tables(warehouse.connection)
        oac.run(warehouse.connection)
        odds = query_row(
            warehouse.connection,
            """SELECT close_lead_minutes, start_utc = TIMESTAMPTZ '2025-06-01 17:07:00+00'
               FROM platinum.game_odds WHERE gamePk = 1""",
        )
        self.assertAlmostEqual(odds[0], 742 / 60)
        self.assertTrue(odds[1])
        lines = query_row(
            warehouse.connection,
            """SELECT spread_close_lead_minutes, total_close_lead_minutes
               FROM platinum.game_spread_total WHERE gamePk = 1""",
        )
        self.assertEqual([round(value, 6) for value in lines], [20.0, 25.0])

    def test_a_failed_per_book_gate_stops_the_build(self) -> None:
        warehouse = Warehouse()
        warehouse.moneyline(BEFORE, "dk", -150, 130, home="Boston Red Sox")
        warehouse.moneyline(BEFORE, "fd", -150, 130)
        add_sbr_tables(warehouse.connection)
        with self.assertRaisesRegex(DataQualityError, "outcomes_on_neither_side = 1"):
            oac.run(warehouse.connection)
        self.assertEqual(
            query_int(
                warehouse.connection, "SELECT count(open_home_prob_novig) FROM platinum.game_odds"
            ),
            1,
        )

    def test_each_build_record_names_what_the_table_was_built_from(self) -> None:
        connection = built_warehouse().connection
        depends = dict(
            connection.execute("SELECT table_name, depends_on FROM meta.build_state").fetchall()
        )
        self.assertEqual(
            sorted(depends["silver.odds_api_close_h2h"]),
            ["bronze.mlb_first_pitch", "silver.odds_api_event_games", "silver.odds_api_h2h_prices"],
        )
        self.assertEqual(
            sorted(depends["silver.odds_api_close_totals"]),
            [
                "bronze.mlb_first_pitch",
                "silver.odds_api_event_games",
                "silver.odds_api_spread_total_prices",
            ],
        )
        self.assertEqual(
            sorted(depends["gold.odds_api_close_by_game"]),
            [
                "silver.odds_api_close_h2h",
                "silver.odds_api_close_spreads",
                "silver.odds_api_close_totals",
            ],
        )
        for table in ("platinum.game_odds", "platinum.game_spread_total"):
            self.assertEqual(
                sorted(depends[table]), ["gold.odds_api_close_by_game", "silver.games"], table
            )


if __name__ == "__main__":
    unittest.main()
