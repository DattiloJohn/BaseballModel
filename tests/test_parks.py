"""Tests for src/core/parks.py: which ballpark each game was played in.

Hand-made games only — no warehouse file.
"""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.core import parks
from src.players import defense
from tests.support import create_table


def games(rows: list[tuple[int, int | None, str | None]]) -> pd.DataFrame:
    """``(season, venue, park)`` rows as :func:`parks.park_keys` reads them."""
    frame = pd.DataFrame(rows, columns=["season", "venue_id", "park_id"])
    frame["venue_id"] = frame["venue_id"].astype("Int32")
    return frame


class TestParkKeys(unittest.TestCase):
    def test_retrosheets_park_wins(self) -> None:
        keys = parks.park_keys(games([(2025, 1, "AAA01"), (2025, 2, "BBB01")]))
        self.assertEqual(list(keys), ["AAA01", "BBB01"])

    def test_an_uncovered_game_takes_its_venues_park(self) -> None:
        # the home team plays no part: a neutral-site game lands at the site's park
        keys = parks.park_keys(
            games([(2024, 1, "HOME1"), (2024, 2, "MEX02"), (2026, 2, None), (2026, 1, None)])
        )
        self.assertEqual(list(keys), ["HOME1", "MEX02", "MEX02", "HOME1"])

    def test_the_venues_latest_covered_season_decides(self) -> None:
        keys = parks.park_keys(games([(2025, 1, "NEW02"), (2016, 1, "OLD01"), (2026, 1, None)]))
        self.assertEqual(keys.iloc[2], "NEW02")

    def test_a_venue_never_covered_has_a_key_of_its_own(self) -> None:
        keys = parks.park_keys(
            games([(2025, 1, "AAA01"), (2026, 5355, None), (2026, 5355, None), (2026, 9, None)])
        )
        self.assertEqual(list(keys), ["AAA01", "venue-5355", "venue-5355", "venue-9"])

    def test_no_covered_game_at_all(self) -> None:
        self.assertEqual(list(parks.park_keys(games([(2026, 7, None)]))), ["venue-7"])

    def test_a_covered_game_needs_no_venue(self) -> None:
        self.assertEqual(list(parks.park_keys(games([(2025, None, "AAA01")]))), ["AAA01"])

    def test_a_game_with_neither_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "1 games have neither"):
            parks.park_keys(games([(2025, 1, "AAA01"), (2026, None, None)]))

    def test_the_index_is_kept(self) -> None:
        frame = games([(2025, 1, "AAA01"), (2026, 1, None)]).set_axis([40, 7], axis=0)
        self.assertEqual(dict(parks.park_keys(frame)), {40: "AAA01", 7: "AAA01"})


class TestDefenseParkQuery(unittest.TestCase):
    def test_every_game_comes_with_its_venue_matched_or_not(self) -> None:
        connection = duckdb.connect()
        try:
            connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
            create_table(
                connection,
                "silver.games",
                pd.DataFrame({"game_pk": [1, 2], "season": [2025, 2026]}),
            )
            create_table(
                connection,
                "silver.game_crosswalk",
                pd.DataFrame({"mlb_gamepk": [1], "retrosheet_game_id": ["r1"]}),
            )
            create_table(
                connection,
                "bronze.retro_games",
                pd.DataFrame({"retrosheet_game_id": ["r1"], "park_id": ["AAA01"]}),
            )
            create_table(
                connection,
                parks.SCHEDULE_TABLE,
                pd.DataFrame({"game_pk": [1, 2], "venue_id": [3, 3]}),
            )
            rows = connection.execute(defense.park_sql()).df().sort_values("game_pk")
        finally:
            connection.close()
        self.assertEqual(list(parks.park_keys(rows)), ["AAA01", "AAA01"])


if __name__ == "__main__":
    unittest.main()
