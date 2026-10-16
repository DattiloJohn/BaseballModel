"""Simulated baseball for the win-explainer tests: whole games, pitch by pitch.

The simulator plays strikeouts, walks, hits, outs, double plays and steals behind a starter and
a bullpen, with walk-offs and extra innings, so every score is the true result of the states
the pitch rows show. :func:`warehouse` loads the result into an in-memory DuckDB.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

SEASONS = (2021, 2022)
GAMES_PER_SEASON = 150
STARTER_BATTERS = 20
OUTCOME_ODDS = {
    "strikeout": 0.22,
    "field_out": 0.42,
    "walk": 0.08,
    "hit_by_pitch": 0.01,
    "single": 0.15,
    "double": 0.05,
    "home_run": 0.04,
    "catcher_interf": 0.01,
    "grounded_into_double_play": 0.02,
}
EXPECTED_WOBA = {"field_out": 0.25, "grounded_into_double_play": 0.2, "single": 0.6}
EXPECTED_WOBA.update({"double": 0.9, "home_run": 1.6})


class _HalfInning:
    """One team's turn at bat: tracks outs, runners and the score, and writes pitch rows."""

    def __init__(
        self, rng: np.random.Generator, rows: list[dict[str, object]], base: dict[str, object]
    ) -> None:
        self.rng, self.rows, self.base = rng, rows, base
        self.outs = 0
        self.runners: list[int | None] = [None, None, None]

    def _row(self, pitch_number: int, event: str | None, score: int, post_score: int) -> None:
        xwoba = None
        if event in EXPECTED_WOBA and self.rng.random() > 0.05:
            xwoba = float(max(0.0, self.rng.normal(EXPECTED_WOBA[event], 0.15)))
        self.rows.append(
            {
                **self.base,
                "pitch_number": pitch_number,
                "events": event,
                "estimated_woba_using_speedangle": xwoba,
                "outs_when_up": self.outs,
                "on_1b": self.runners[0],
                "on_2b": self.runners[1],
                "on_3b": self.runners[2],
                "bat_score": score,
                "post_bat_score": post_score,
            }
        )

    def _advance(self, bases: int, batter: int) -> int:
        """Move every runner and the batter ``bases`` bases; return the runs that score."""
        runs = 0
        moved: list[int | None] = [None, None, None]
        for position in (2, 1, 0):
            runner = self.runners[position]
            if runner is None:
                continue
            if position + bases >= 3:
                runs += 1
            else:
                moved[position + bases] = runner
        if bases >= 4:
            runs += 1
        else:
            moved[bases - 1] = batter
        self.runners = moved
        return runs

    def _walk(self, batter: int) -> int:
        """Batter to first; only forced runners move."""
        first, second, third = self.runners
        runs = 0
        if first is not None and second is not None and third is not None:
            runs = 1
        if first is not None and second is not None:
            third = second
        if first is not None:
            second = first
        self.runners = [batter, second, third]
        return runs

    def play(self, batter: int, score: int) -> int:
        """One plate appearance; returns the score after it."""
        pitch_number = 1
        if self.runners[0] is not None and self.runners[1] is None and self.rng.random() < 0.15:
            self._row(pitch_number, None, score, score)  # a steal of second on this pitch
            self.runners[1], self.runners[0] = self.runners[0], None
            pitch_number += 1
        event = str(self.rng.choice(list(OUTCOME_ODDS), p=list(OUTCOME_ODDS.values())))
        if event == "grounded_into_double_play" and (self.runners[0] is None or self.outs == 2):
            event = "field_out"
        before = (self.outs, list(self.runners))
        runs = 0
        if event in ("strikeout", "field_out"):
            self.outs += 1
        elif event == "grounded_into_double_play":
            self.outs += 2
            self.runners[0] = None
        elif event in ("walk", "hit_by_pitch", "catcher_interf"):
            runs = self._walk(batter)
        else:
            runs = self._advance({"single": 1, "double": 2, "home_run": 4}[event], batter)
        after = (self.outs, list(self.runners))
        self.outs, self.runners = before  # the row shows the state before the pitch
        self._row(pitch_number, event, score, score + runs)
        self.outs, self.runners = after
        return score + runs


def number(value: object) -> float:
    """A single cell of a frame as a float."""
    return float(np.asarray(value, dtype=float))


def bumped(frame: pd.DataFrame, column: str, amount: float) -> pd.DataFrame:
    """A copy of ``frame`` with ``amount`` added to the first row of ``column``."""
    values = frame[column].to_numpy(float).copy()
    values[0] += amount
    return frame.assign(**{column: values})


def _play_game(
    rng: np.random.Generator,
    pitches: list[dict[str, object]],
    identity: dict[str, object],
    starters: dict[str, int],
) -> dict[str, int]:
    """Play one game to a decision, appending its pitch rows; return each half's runs."""
    score = {"Top": 0, "Bot": 0}
    faced = {"Top": 0, "Bot": 0}
    at_bat, inning = 0, 1
    while inning < 9 or score["Top"] == score["Bot"] or at_bat == 0:
        for half in ("Top", "Bot"):
            if half == "Bot" and inning >= 9 and score["Bot"] > score["Top"]:
                break  # the home team leads and does not bat
            turn = _HalfInning(rng, pitches, {})
            walked_off = False
            while turn.outs < 3 and not walked_off:
                at_bat += 1
                faced[half] += 1
                starter = faced[half] <= STARTER_BATTERS
                turn.base = {
                    **identity,
                    "inning": inning,
                    "inning_topbot": half,
                    "at_bat_number": at_bat,
                    "pitcher": starters[half] if starter else 900 + (half == "Top"),
                }
                score[half] = turn.play(at_bat, score[half])
                walked_off = half == "Bot" and inning >= 9 and score["Bot"] > score["Top"]
        if inning >= 9 and score["Top"] != score["Bot"]:
            break
        inning += 1
    return score


def simulate(
    seed: int = 0, seasons: tuple[int, ...] = SEASONS, games_per_season: int = GAMES_PER_SEASON
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pitches, games and box scores of a few short seasons."""
    rng = np.random.default_rng(seed)
    pitches: list[dict[str, object]] = []
    games, boxscores = [], []
    for season in seasons:
        for number in range(games_per_season):
            game_pk = season * 1000 + number
            home_team, away_team = number % 6, (number + 1 + number // 6) % 6
            if home_team == away_team:
                away_team = (away_team + 1) % 6
            starters = {"Top": 100 + home_team * 10 + number % 3, "Bot": 100 + away_team * 10}
            score = _play_game(rng, pitches, {"game_pk": game_pk, "game_year": season}, starters)
            date = pd.Timestamp(f"{season}-04-01") + pd.Timedelta(days=number)
            games.append(
                {
                    "game_pk": game_pk,
                    "season": season,
                    "game_date": date + pd.Timedelta(hours=19),
                    "local_date": date.date(),
                    "home_team": f"Team {home_team}",
                    "away_team": f"Team {away_team}",
                    "home_team_id": home_team,
                    "away_team_id": away_team,
                    "home_score": score["Bot"],
                    "away_score": score["Top"],
                }
            )
            boxscores.append(
                {
                    "game_pk": game_pk,
                    "homeSP_ID": starters["Top"],
                    "awaySP_ID": starters["Bot"],
                    "homeSP_name": f"Starter {starters['Top']}",
                    "awaySP_name": f"Starter {starters['Bot']}",
                }
            )
    frame = pd.DataFrame(pitches)
    for column in ("on_1b", "on_2b", "on_3b"):
        frame[column] = frame[column].astype("Int64")
    return frame, pd.DataFrame(games), pd.DataFrame(boxscores)


def warehouse(
    pitches: pd.DataFrame, games: pd.DataFrame, boxscores: pd.DataFrame
) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse holding the three tables the explainer reads."""
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE SCHEMA silver")
    for name, frame in (("pitches", pitches), ("games", games), ("game_boxscore", boxscores)):
        connection.register("_frame", frame)
        connection.execute(f"CREATE TABLE silver.{name} AS SELECT * FROM _frame")
        connection.unregister("_frame")
    return connection
