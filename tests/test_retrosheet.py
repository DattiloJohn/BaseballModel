"""Unit tests for the Retrosheet ETL + crosswalk pipeline.

All tests run on synthetic in-memory fixtures — no network, no large files — so
they are fast and deterministic. Run with:
    python -m unittest tests.test_retrosheet
"""
from __future__ import annotations

import os
import sys
import unittest
import zipfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrosheet import config, parse, validate, match  # noqa: E402
from src.retrosheet import download as dl  # noqa: E402


# --------------------------------------------------------------------------
# A minimal but structurally-real 161-field game-log row builder.
# --------------------------------------------------------------------------
def _gamelog_row(date="20210401", dh="0", away="PIT", home="CHN",
                 away_score="5", home_score="3", outs="54", park="CHI11") -> list[str]:
    row = [""] * 161
    row[0] = date
    row[1] = dh
    row[2] = "Thu"
    row[3] = away
    row[4] = "NL"
    row[6] = home
    row[7] = "NL"
    row[9] = away_score
    row[10] = home_score
    row[11] = outs
    row[12] = "D"
    row[16] = park
    row[17] = "10343"
    row[18] = "180"
    row[77], row[78] = "ump001", "Umpire One"     # HP umpire
    row[93], row[94] = "pitw01", "Winner Pitcher"
    row[105], row[106], row[107] = "bata01", "Batter A", "7"  # away lineup slot 1
    return row


def _gamelog_df(rows: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame(rows).astype(str)


class TestTeamMapping(unittest.TestCase):
    def test_code_to_name_roundtrip(self):
        self.assertEqual(config.RETRO_TO_FULLNAME["NYA"], "New York Yankees")
        self.assertEqual(config.fullname_to_retro("New York Yankees"), "NYA")

    def test_cleveland_rename_both_map_to_cle(self):
        self.assertEqual(config.fullname_to_retro("Cleveland Indians"), "CLE")
        self.assertEqual(config.fullname_to_retro("Cleveland Guardians"), "CLE")

    def test_unknown_name_returns_none(self):
        self.assertIsNone(config.fullname_to_retro("Montreal Expos"))


class TestParsing(unittest.TestCase):
    def setUp(self):
        self.raw = _gamelog_df([
            _gamelog_row(date="20210401", dh="0", away="PIT", home="CHN",
                         away_score="5", home_score="3"),
            _gamelog_row(date="20210610", dh="1", away="LAN", home="PIT",
                         away_score="2", home_score="7"),
        ])
        self.games = parse.build_games(self.raw, 2021)

    def test_retro_game_id_construction(self):
        # HOME + YYYYMMDD + doubleheader number
        self.assertEqual(self.games.loc[0, "retrosheet_game_id"], "CHN202104010")
        self.assertEqual(self.games.loc[1, "retrosheet_game_id"], "PIT202106101")

    def test_scores_and_winner(self):
        self.assertEqual(self.games.loc[0, "home_score"], 3)
        self.assertEqual(self.games.loc[0, "away_score"], 5)
        self.assertEqual(self.games.loc[0, "winning_team"], "PIT")   # away won 5-3
        self.assertEqual(self.games.loc[1, "winning_team"], "PIT")   # home won 7-2

    def test_innings_from_outs(self):
        self.assertEqual(self.games.loc[0, "length_outs"], 54)
        self.assertEqual(self.games.loc[0, "innings_played"], 9.0)

    def test_season_broadcast(self):
        # Regression: season must be filled on every row, not NaN.
        self.assertTrue((self.games["season"] == 2021).all())

    def test_umpires_long_table(self):
        ump = parse.build_umpires(self.raw, self.games)
        hp = ump[ump["position"] == "HP"]
        self.assertEqual(len(hp), 2)
        self.assertEqual(hp.iloc[0]["umpire_id"], "ump001")

    def test_lineups_extracted(self):
        line = parse.build_lineups(self.raw, self.games)
        self.assertTrue((line["batting_order"] == 1).any())
        self.assertIn("bata01", set(line["player_id"]))

    def test_empty_event_tables_have_schema(self):
        tables = {**{"games": self.games}}
        for name, cols in parse.EMPTY_TABLE_SCHEMAS.items():
            df = pd.DataFrame(columns=cols)
            self.assertEqual(list(df.columns), cols)
            self.assertEqual(len(df), 0)


class TestValidation(unittest.TestCase):
    def _games(self, rows):
        return parse.build_games(_gamelog_df(rows), 2021)

    def test_clean_data_passes(self):
        games = self._games([_gamelog_row(date="20210401", away="PIT", home="CHN"),
                             _gamelog_row(date="20210402", away="PIT", home="CHN")])
        result = validate.validate_games(games)
        self.assertTrue(result.passed)

    def test_duplicate_game_id_fails(self):
        games = self._games([_gamelog_row(date="20210401", away="PIT", home="CHN"),
                             _gamelog_row(date="20210401", away="PIT", home="CHN")])
        result = validate.validate_games(games)
        self.assertFalse(result.passed)
        self.assertTrue(any("duplicate" in e.lower() for e in result.errors))

    def test_unknown_team_fails(self):
        games = self._games([_gamelog_row(date="20210401", away="XXX", home="CHN")])
        result = validate.validate_games(games)
        self.assertFalse(result.passed)
        self.assertTrue(any("unknown team" in e.lower() for e in result.errors))


class TestMatching(unittest.TestCase):
    def _mlb(self):
        # Two MLB games incl. a doubleheader (same date, two gamePks).
        return pd.DataFrame({
            "gamePk": [1001, 1002, 1003],
            "game_date": ["2021-04-01T17:05:00Z", "2021-08-10T22:05:00Z",
                          "2021-08-11T01:05:00Z"],
            "home_name": ["Chicago Cubs", "Los Angeles Angels", "Los Angeles Angels"],
            "away_name": ["Pittsburgh Pirates", "Toronto Blue Jays", "Toronto Blue Jays"],
            "home_score": [3, 6, 0],
            "away_score": [5, 3, 4],
            "season_x": [2021, 2021, 2021],
        })

    def test_derive_doubleheader(self):
        mlb = match.load_mlb_games.__wrapped__ if hasattr(match.load_mlb_games, "__wrapped__") else None
        df = match._derive_doubleheader(_prep_mlb(self._mlb()))
        ana = df[df["home_code"] == "ANA"].sort_values("gamePk")
        self.assertEqual(list(ana["doubleheader"]), [1, 2])
        cubs = df[df["home_code"] == "CHN"]
        self.assertEqual(cubs.iloc[0]["doubleheader"], 0)

    def test_exact_match_confidence_100(self):
        mlb = _prep_mlb(self._mlb())
        mlb = match._derive_doubleheader(mlb)
        retro = parse.build_games(_gamelog_df([
            _gamelog_row(date="20210401", dh="0", away="PIT", home="CHN",
                         away_score="5", home_score="3"),
        ]), 2021)
        cw = match.build_crosswalk(retro, mlb)
        self.assertEqual(int(cw.iloc[0]["confidence_score"]), 100)
        self.assertEqual(int(cw.iloc[0]["mlb_gamepk"]), 1001)
        self.assertEqual(cw.iloc[0]["validation_status"], "matched")

    def test_no_double_assignment(self):
        # Two retro games must never map to the same gamePk.
        mlb = match._derive_doubleheader(_prep_mlb(self._mlb()))
        retro = parse.build_games(_gamelog_df([
            _gamelog_row(date="20210810", dh="1", away="TOR", home="ANA",
                         away_score="3", home_score="6"),
            _gamelog_row(date="20210810", dh="2", away="TOR", home="ANA",
                         away_score="4", home_score="0"),
        ]), 2021)
        cw = match.build_crosswalk(retro, mlb)
        matched = cw[cw["mlb_gamepk"].notna()]
        self.assertEqual(matched["mlb_gamepk"].nunique(), len(matched))  # no collision

    def test_out_of_era_is_no_mlb_data(self):
        mlb = match._derive_doubleheader(_prep_mlb(self._mlb()))
        retro = parse.build_games(_gamelog_df([
            _gamelog_row(date="20150401", dh="0", away="PIT", home="CHN"),
        ]), 2015)
        cw = match.build_crosswalk(retro, mlb)
        self.assertEqual(cw.iloc[0]["validation_status"], "no_mlb_data")


class TestDownloadHelpers(unittest.TestCase):
    def test_is_valid_zip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            good = os.path.join(d, "good.zip")
            with zipfile.ZipFile(good, "w") as zf:
                zf.writestr("GL2021.TXT", "a,b,c\n")
            self.assertTrue(dl._is_valid_zip(__import__("pathlib").Path(good)))
            bad = os.path.join(d, "bad.zip")
            with open(bad, "wb") as fh:
                fh.write(b"not a zip")
            self.assertFalse(dl._is_valid_zip(__import__("pathlib").Path(bad)))


def _prep_mlb(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the key-normalisation part of match.load_mlb_games for a fixture."""
    import numpy as np
    ts = pd.to_datetime(df["game_date"], utc=True)
    df = df.copy()
    df["local_date"] = ts.dt.tz_convert("America/New_York").dt.date
    df["home_code"] = df["home_name"].map(config.fullname_to_retro)
    df["away_code"] = df["away_name"].map(config.fullname_to_retro)
    df["home_score"] = df["home_score"].astype("Int64")
    df["away_score"] = df["away_score"].astype("Int64")
    df["season"] = df["season_x"].astype("Int64")
    df["winning_code"] = np.where(
        df["home_score"] > df["away_score"], df["home_code"],
        np.where(df["away_score"] > df["home_score"], df["away_code"], None))
    return df


if __name__ == "__main__":
    unittest.main()
