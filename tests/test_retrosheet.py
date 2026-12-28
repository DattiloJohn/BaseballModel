"""Unit tests for the Retrosheet game-log ETL, event files and the MLB crosswalk.

Synthetic in-memory fixtures only — no network and no large files.
"""

from __future__ import annotations

import contextlib
import datetime
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.core.teams import RETRO_TO_FULLNAME, fullname_to_retro, retro_franchise_code
from src.retrosheet import (
    download,
    events,
    match,
    parse,
    pipeline,
    report,
    validate,
    verify_crosswalk,
)
from src.retrosheet.verify_crosswalk import verify
from src.warehouse import warehouse
from tests.support import create_table

GAMELOG_FIELD_COUNT = 161


def _gamelog_row(
    date: str = "20210401",
    doubleheader: str = "0",
    away: str = "PIT",
    home: str = "CHN",
    away_score: str = "5",
    home_score: str = "3",
    outs: str = "54",
) -> list[str]:
    """A structurally real 161-field game-log row with the fields the parser reads."""
    row = [""] * GAMELOG_FIELD_COUNT
    row[0], row[1], row[2] = date, doubleheader, "Thu"
    row[3], row[4], row[6], row[7] = away, "NL", home, "NL"
    row[9], row[10], row[11], row[12] = away_score, home_score, outs, "D"
    row[16], row[17], row[18] = "CHI11", "10343", "180"
    row[77], row[78] = "ump001", "Umpire One"  # home-plate umpire
    row[93], row[94] = "pitw01", "Winner Pitcher"
    row[105], row[106], row[107] = "bata01", "Batter A", "7"  # away lineup, slot 1
    return row


def _games(rows: list[list[str]], season: int = 2021) -> pd.DataFrame:
    return parse.build_games(pd.DataFrame(rows).astype(str), season)


class TestTeamMapping(unittest.TestCase):
    def test_code_to_name_round_trip(self) -> None:
        self.assertEqual(RETRO_TO_FULLNAME["NYA"], "New York Yankees")
        self.assertEqual(fullname_to_retro("New York Yankees"), "NYA")

    def test_cleveland_rename_maps_both_names_to_cle(self) -> None:
        self.assertEqual(fullname_to_retro("Cleveland Indians"), "CLE")
        self.assertEqual(fullname_to_retro("Cleveland Guardians"), "CLE")

    def test_unknown_name_returns_none(self) -> None:
        self.assertIsNone(fullname_to_retro("Brooklyn Dodgers"))

    def test_names_used_before_2016_share_the_franchise_key(self) -> None:
        for old, current in (
            ("Anaheim Angels", "Los Angeles Angels"),
            ("Montreal Expos", "Washington Nationals"),
            ("Tampa Bay Devil Rays", "Tampa Bay Rays"),
            ("Florida Marlins", "Miami Marlins"),
        ):
            self.assertEqual(fullname_to_retro(old), fullname_to_retro(current))
            self.assertIsNotNone(fullname_to_retro(old))

    def test_both_athletics_names_and_codes_share_one_franchise_key(self) -> None:
        self.assertEqual(fullname_to_retro("Athletics"), "OAK")
        self.assertEqual(fullname_to_retro("Oakland Athletics"), "OAK")
        self.assertEqual(retro_franchise_code("ATH"), "OAK")
        self.assertEqual(retro_franchise_code("NYA"), "NYA")


class TestParsing(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = pd.DataFrame(
            [
                _gamelog_row(date="20210401", away="PIT", home="CHN", away_score="5", home_score="3"),
                _gamelog_row(
                    date="20210610", doubleheader="1", away="LAN", home="PIT",
                    away_score="2", home_score="7",
                ),
            ]
        ).astype(str)  # fmt: skip
        self.games = parse.build_games(self.raw, 2021)

    def test_retrosheet_game_id_is_home_date_doubleheader(self) -> None:
        self.assertEqual(
            self.games["retrosheet_game_id"].tolist(), ["CHN202104010", "PIT202106101"]
        )

    def test_scores_and_winner(self) -> None:
        self.assertEqual(self.games["home_score"].tolist(), [3, 7])
        self.assertEqual(self.games["winning_team"].tolist(), ["PIT", "PIT"])

    def test_innings_from_outs(self) -> None:
        self.assertEqual(self.games["length_outs"].tolist()[0], 54)
        self.assertEqual(self.games["innings_played"].tolist()[0], 9.0)

    def test_season_broadcasts_to_every_row(self) -> None:
        self.assertTrue((self.games["season"] == 2021).all())

    def test_umpires_long_table(self) -> None:
        umpires = parse.build_umpires(self.raw, self.games)
        home_plate = umpires[umpires["position"] == "HP"]
        self.assertEqual(len(home_plate), 2)
        self.assertEqual(home_plate["umpire_id"].tolist()[0], "ump001")

    def test_lineups_extracted(self) -> None:
        lineups = parse.build_lineups(self.raw, self.games)
        self.assertIn("bata01", set(lineups["player_id"]))
        self.assertTrue((lineups["batting_order"] == 1).all())

    def test_team_box_uses_the_stat_family_prefix(self) -> None:
        batting = parse.build_team_box(self.raw, self.games, "bat")
        self.assertIn("AB", batting.columns)
        self.assertEqual(set(batting["team_side"]), {"away", "home"})


class TestValidation(unittest.TestCase):
    def test_clean_data_passes(self) -> None:
        games = _games([_gamelog_row(date="20210401"), _gamelog_row(date="20210402")])
        result = validate.validate_games(games)
        self.assertTrue(result.passed)
        self.assertEqual(result.stats.games_by_season, {2021: 2})
        self.assertEqual(result.stats.incomplete_seasons[2021].expected, 2430)

    def test_duplicate_game_id_fails(self) -> None:
        result = validate.validate_games(_games([_gamelog_row(), _gamelog_row()]))
        self.assertFalse(result.passed)
        self.assertTrue(any("duplicate" in error.lower() for error in result.errors))

    def test_unknown_team_fails(self) -> None:
        result = validate.validate_games(_games([_gamelog_row(away="XXX")]))
        self.assertFalse(result.passed)
        self.assertEqual(result.stats.unknown_teams, 1)

    def test_report_lists_errors(self) -> None:
        result = validate.validate_games(_games([_gamelog_row(away="XXX")]))
        self.assertIn("unknown team codes", validate.validation_report_markdown(result))


def _mlb_games() -> pd.DataFrame:
    """Three MLB games, including a doubleheader, with the keys ``load_mlb_games`` derives."""
    games = pd.DataFrame(
        {
            "gamePk": [1001, 1002, 1003],
            "game_date": ["2021-04-01T17:05:00Z", "2021-08-10T22:05:00Z", "2021-08-11T01:05:00Z"],
            "home_name": ["Chicago Cubs", "Los Angeles Angels", "Los Angeles Angels"],
            "away_name": ["Pittsburgh Pirates", "Toronto Blue Jays", "Toronto Blue Jays"],
            "home_score": [3, 6, 0],
            "away_score": [5, 3, 4],
            "season": [2021, 2021, 2021],
        }
    )
    start = pd.to_datetime(games["game_date"], utc=True)
    games["local_date"] = start.dt.tz_convert("America/New_York").dt.date
    games["home_code"] = games["home_name"].map(fullname_to_retro)
    games["away_code"] = games["away_name"].map(fullname_to_retro)
    for column in ("home_score", "away_score", "season"):
        games[column] = games[column].astype("Int64")
    games["winning_code"] = np.where(
        games["home_score"] > games["away_score"], games["home_code"], games["away_code"]
    )
    return match.derive_doubleheader(games)


class TestMatching(unittest.TestCase):
    def test_doubleheader_numbers_follow_start_time_not_game_pk(self) -> None:
        games = _mlb_games()
        angels = games[games["home_code"] == "ANA"].sort_values("gamePk")
        self.assertEqual(angels["doubleheader"].tolist(), [1, 2])
        self.assertEqual(games[games["home_code"] == "CHN"]["doubleheader"].tolist(), [0])
        # the later game has the smaller id (as in about half of real doubleheaders)
        swapped = _mlb_games().assign(gamePk=np.array([1001, 1003, 1002]))
        swapped = match.derive_doubleheader(swapped.drop(columns="doubleheader"))
        angels = swapped[swapped["home_code"] == "ANA"].sort_values("game_date")
        self.assertEqual(angels["gamePk"].tolist(), [1003, 1002])
        self.assertEqual(angels["doubleheader"].tolist(), [1, 2])

    def test_exact_match_has_confidence_100(self) -> None:
        crosswalk = match.build_crosswalk(_games([_gamelog_row()]), _mlb_games())
        self.assertEqual(crosswalk["confidence_score"].tolist(), [100])
        self.assertEqual(crosswalk["mlb_gamepk"].tolist(), [1001])
        self.assertEqual(crosswalk["validation_status"].tolist(), ["matched"])

    def test_no_game_pk_is_assigned_twice(self) -> None:
        retro = _games(
            [
                _gamelog_row(date="20210810", doubleheader="1", away="TOR", home="ANA",
                             away_score="3", home_score="6"),
                _gamelog_row(date="20210810", doubleheader="2", away="TOR", home="ANA",
                             away_score="4", home_score="0"),
            ]
        )  # fmt: skip
        crosswalk = match.build_crosswalk(retro, _mlb_games())
        matched = crosswalk[crosswalk["mlb_gamepk"].notna()]
        self.assertEqual(matched["mlb_gamepk"].nunique(), len(matched))
        self.assertEqual(report.matching_stats(crosswalk).duplicate_matches, 0)

    def test_2025_athletics_code_matches_the_mlb_athletics_name(self) -> None:
        mlb = _mlb_games()
        mlb.loc[mlb["gamePk"] == 1001, "home_name"] = "Athletics"
        mlb["home_code"] = mlb["home_name"].map(fullname_to_retro)
        mlb["winning_code"] = np.where(
            mlb["home_score"] > mlb["away_score"], mlb["home_code"], mlb["away_code"]
        )
        crosswalk = match.build_crosswalk(_games([_gamelog_row(home="ATH")]), mlb)
        self.assertEqual(crosswalk["mlb_gamepk"].tolist(), [1001])
        self.assertEqual(crosswalk["validation_status"].tolist(), ["matched"])

    def test_season_without_mlb_games_is_no_mlb_data(self) -> None:
        crosswalk = match.build_crosswalk(
            _games([_gamelog_row(date="20150401")], 2015), _mlb_games()
        )
        self.assertEqual(crosswalk["validation_status"].tolist(), ["no_mlb_data"])

    def test_a_game_with_home_and_away_exchanged_is_matched(self) -> None:
        # Retrosheet lists the park's team as home; MLB listed the other side
        retro = _games([_gamelog_row(away="CHN", home="PIT", away_score="3", home_score="5")])
        crosswalk = match.build_crosswalk(retro, _mlb_games())
        self.assertEqual(crosswalk["mlb_gamepk"].tolist(), [1001])
        self.assertEqual(crosswalk["matching_method"].tolist(), ["sides_swapped"])
        self.assertEqual(crosswalk["validation_status"].tolist(), ["matched"])

    def test_classification_tiers(self) -> None:
        self.assertEqual(match.classify_candidate(True, True, True, same_date=True).confidence, 100)
        self.assertEqual(match.classify_candidate(False, True, True, same_date=True).confidence, 95)
        self.assertEqual(
            match.classify_candidate(False, False, False, same_date=True).confidence, 80
        )


class TestCrosswalkVerification(unittest.TestCase):
    def test_matched_pairs_are_round_tripped(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        retro = _games([_gamelog_row()])
        create_table(connection, "bronze.retro_games", retro)
        crosswalk = match.build_crosswalk(retro, _mlb_games())
        create_table(connection, "silver.game_crosswalk", crosswalk)
        silver_games = pd.DataFrame(
            {
                "game_pk": [1001], "game_date": ["2021-04-01T17:05:00Z"], "local_date": ["2021-04-01"],
                "home_team": ["Chicago Cubs"], "away_team": ["Pittsburgh Pirates"],
                "home_score": [3], "away_score": [5], "season": [2021],
            }
        )  # fmt: skip
        create_table(connection, "silver.games", silver_games)
        verification = verify(connection)
        connection.close()
        self.assertTrue(verification.passed)
        self.assertEqual((verification.matched, verification.exact_matches), (1, 1))

    def test_the_athletics_new_code_is_the_same_club(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        pair = {"retrosheet_game_id": ["ATH202504010"], "mlb_gamepk": [2001],
                "matching_method": ["exact"], "confidence_score": [100]}  # fmt: skip
        create_table(connection, "bronze.retro_games", _games([_gamelog_row()]).assign(
            retrosheet_game_id="ATH202504010", home_team="ATH", season=2025))  # fmt: skip
        create_table(connection, "silver.game_crosswalk", pd.DataFrame(pair))
        create_table(connection, "silver.games", pd.DataFrame({
            "game_pk": [2001], "game_date": ["2021-04-01T17:05:00Z"], "local_date": ["2021-04-01"],
            "home_team": ["Athletics"], "away_team": ["Pittsburgh Pirates"],
            "home_score": [3], "away_score": [5], "season": [2025],
        }))  # fmt: skip
        verification = verify(connection)
        self.assertEqual(verification.teams_disagree, 0)
        connection.execute("UPDATE bronze.retro_games SET home_team = 'SEA'")
        rejected = Path(tempfile.mkdtemp()) / "disagreements.csv"
        with mock.patch.object(verify_crosswalk, "DISAGREEMENTS_CSV", rejected):
            self.assertEqual(verify(connection).teams_disagree, 1)  # a wrong club still counts
        connection.close()


class TestStoredSeasons(unittest.TestCase):
    """A run never replaces a table with fewer seasons than it holds."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.warehouse = self.folder / "warehouse.duckdb"
        with duckdb.connect(str(self.warehouse)) as connection:
            connection.execute("CREATE SCHEMA bronze")
            for table in ("retro_events", "retro_games"):
                connection.execute(
                    f"CREATE TABLE bronze.{table} AS SELECT unnest([2020, 2021]) AS season"
                )
        self.connect = lambda read_only=False: duckdb.connect(
            str(self.warehouse), read_only=read_only
        )

    def stored(self, table: str) -> list[tuple[int]]:
        with duckdb.connect(str(self.warehouse)) as connection:
            return connection.execute(
                f"SELECT DISTINCT season FROM bronze.{table} ORDER BY 1"
            ).fetchall()

    def run_events(self, *seasons: int) -> int:
        with (
            mock.patch.object(events, "EVENTS_DIR", self.folder),
            mock.patch.object(events, "connect", self.connect),
            mock.patch.object(events, "download_season_events", return_value=None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return events.main(["--seasons", *map(str, seasons)])

    def add_event_file(self, season: int) -> None:
        (self.folder / str(season)).mkdir()
        text = TestEventFiles.EVENT_FILE.replace("2021", str(season))
        (self.folder / str(season) / f"{season}CHN.EVN").write_text(text, encoding="latin-1")

    def test_a_subset_of_the_stored_seasons_is_refused(self) -> None:
        self.add_event_file(2021)
        self.assertEqual(self.run_events(2021), 1)
        self.assertEqual(self.stored("retro_events"), [(2020,), (2021,)])

    def test_a_season_that_failed_to_download_stops_the_load(self) -> None:
        for season in (2020, 2021):
            self.add_event_file(season)
        self.assertEqual(self.run_events(2020, 2021, 2022), 1)  # 2022 has no files
        self.assertEqual(self.stored("retro_events"), [(2020,), (2021,)])
        self.add_event_file(2022)
        self.assertEqual(self.run_events(2020, 2021, 2022), 0)
        self.assertEqual(self.stored("retro_events"), [(2020,), (2021,), (2022,)])

    def test_only_seasons_without_event_files_are_downloaded(self) -> None:
        self.add_event_file(2021)
        with (
            mock.patch.object(events, "EVENTS_DIR", self.folder),
            mock.patch.object(events, "download_season_events") as download,
        ):
            events.download_events((2021, 2022))
        download.assert_called_once_with(2022)

    def test_the_crosswalk_file_is_not_loaded_as_a_raw_table(self) -> None:
        for name in ("game_crosswalk", "parks"):
            pd.DataFrame({"park_id": ["CHI11"]}).to_parquet(self.folder / f"{name}.parquet")
        settings = mock.Mock()
        settings.paths.retrosheet_processed_dir = self.folder
        with (
            mock.patch.object(warehouse, "get_settings", return_value=settings),
            mock.patch.object(warehouse, "_materialise") as materialise,
        ):
            warehouse.load_retrosheet_parquet(duckdb.connect(":memory:"), run_id=1)
        tables = [call.args[2].table for call in materialise.call_args_list]
        self.assertEqual(tables, ["bronze.retro_parks"])

    def test_the_game_log_pipeline_refuses_a_subset_before_it_downloads(self) -> None:
        with (
            mock.patch.object(pipeline, "ensure_dirs"),
            mock.patch.object(pipeline, "connect", self.connect),
            mock.patch.object(pipeline, "_download") as download_step,
        ):
            self.assertEqual(pipeline.main(["--seasons", "2021"]), pipeline.EXIT_ERROR)
        download_step.assert_not_called()

    def test_games_that_fail_validation_are_not_written(self) -> None:
        with (
            mock.patch.object(pipeline, "ensure_dirs"),
            mock.patch.object(pipeline, "connect", self.connect),
            mock.patch.object(parse, "parse_all", return_value={"games": pd.DataFrame()}),
            mock.patch.object(
                pipeline, "_validate", side_effect=pipeline.ValidationFailedError("bad")
            ),
            mock.patch.object(parse, "write_tables") as write,
        ):
            code = pipeline.main(["--seasons", "2020", "2021", "--skip-download"])
        self.assertEqual(code, pipeline.EXIT_VALIDATION_FAILED)
        write.assert_not_called()


class TestEventFiles(unittest.TestCase):
    EVENT_FILE = "\n".join(
        [
            "id,CHN202104010",
            "info,temp,61",
            "info,windspeed,-1",
            'start,homep001,"Home Pitcher",1,0,1',
            'start,awayb001,"Away Batter",0,1,7',
            "play,1,0,awayb001,12,CBFX,S8/G.1-2",
            'sub,homep002,"Reliever",1,0,1',
            'sub,awayb002,"Pinch Hitter",0,1,11',
            "play,2,0,awayb002,00,X,K",
        ]
    )

    def setUp(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.path = directory / "2021CHN.EVN"
        self.path.write_text(self.EVENT_FILE, encoding="latin-1")
        self.records = events.parse_event_file(self.path, 2021)

    def test_plays_carry_the_pitcher_of_record(self) -> None:
        plays = self.records["events"]
        self.assertEqual([play["pitcher_id"] for play in plays], ["homep001", "homep002"])
        self.assertEqual(plays[0]["event_type"], "S8")

    def test_substitution_types(self) -> None:
        types = [substitution["sub_type"] for substitution in self.records["substitutions"]]
        self.assertEqual(types, ["defensive", "offensive"])

    def test_weather_unknown_codes_become_missing(self) -> None:
        weather = pd.DataFrame(self.records["weather"])
        events._clean_weather(weather)
        self.assertEqual(weather["temperature_f"].tolist(), [61])
        self.assertTrue(weather["wind_speed_mph"].isna().all())

    def test_empty_tables_are_not_loaded(self) -> None:
        connection = duckdb.connect(":memory:")
        connection.execute("CREATE SCHEMA bronze")
        events.load_into(
            connection, {"events": pd.DataFrame(self.records["events"]), "weather": pd.DataFrame()}
        )
        tables = connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'bronze'"
        ).fetchall()
        connection.close()
        self.assertEqual(tables, [("retro_events",)])


class TestDownloadAndPipelineHelpers(unittest.TestCase):
    def test_zip_validity(self) -> None:
        directory = Path(tempfile.mkdtemp())
        good = directory / "good.zip"
        with zipfile.ZipFile(good, "w") as archive:
            archive.writestr("GL2021.TXT", "a,b,c\n")
        bad = directory / "bad.zip"
        bad.write_bytes(b"not a zip")
        self.assertTrue(download.is_valid_zip(good))
        self.assertFalse(download.is_valid_zip(bad))
        self.assertFalse(download.is_valid_zip(directory / "missing.zip"))

    def test_season_resolution(self) -> None:
        self.assertEqual(pipeline.resolve_seasons([2021, 2023]), (2021, 2022, 2023))
        self.assertEqual(pipeline.resolve_seasons([2024, 2021]), (2024, 2021))
        self.assertEqual(pipeline.resolve_seasons(None)[0], 2015)


class TestCrosswalkFromWarehouse(unittest.TestCase):
    def test_stored_games_get_the_parser_types(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            "CREATE TABLE bronze.retro_games AS SELECT TIMESTAMP '2021-08-10 00:00:00' AS game_date,"
            " 2021 AS season, 1 AS doubleheader, 6 AS home_score, 3 AS away_score"
        )
        games = pipeline.games_from_warehouse(connection)
        self.assertEqual(games["game_date"].tolist(), [datetime.date(2021, 8, 10)])
        self.assertEqual(
            [str(games[column].dtype) for column in ("doubleheader", "home_score", "away_score")],
            ["Int64", "Int64", "Int64"],
        )
        connection.close()
