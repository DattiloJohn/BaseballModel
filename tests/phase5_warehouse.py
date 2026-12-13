"""A synthetic warehouse holding every table the Phase 5 bundle builders read.

:class:`SyntheticWarehouse` collects games, plate appearances and pitches and loads them into an
in-memory DuckDB; :func:`league` fills one with four seeded seasons of four teams.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.features import umpire
from src.modeling.bundles import base, calendar_spots

WALLS: Final[tuple[str, ...]] = tuple(
    f"{field}_ft" for field in ("left_line", "left_center", "center", "right_center", "right_line")
)
SCHEMAS: Final[dict[str, str]] = {
    "silver.games": "game_pk BIGINT, season INTEGER, game_date TIMESTAMP, local_date DATE, "
    "home_team_id BIGINT, away_team_id BIGINT, home_score BIGINT, away_score BIGINT",
    "silver.game_boxscore": "game_pk BIGINT, homeSP_ID BIGINT, awaySP_ID BIGINT",
    "silver.finished_later": "game_pk BIGINT",
    "silver.lineup_actual": "game_pk BIGINT, is_home BOOLEAN, batting_order INTEGER, "
    "mlbam_id BIGINT",
    "silver.pitches": "game_pk BIGINT, pitcher BIGINT, batter BIGINT, pitch_type VARCHAR, "
    "release_speed DOUBLE, pfx_x DOUBLE, p_throws VARCHAR, release_pos_x DOUBLE, "
    "release_pos_z DOUBLE, release_extension DOUBLE, woba_denom DOUBLE, "
    "estimated_woba_using_speedangle DOUBLE, woba_value DOUBLE, launch_speed DOUBLE, "
    "launch_angle DOUBLE, hc_x DOUBLE, hc_y DOUBLE, description VARCHAR, inning_topbot VARCHAR, "
    "plate_x DOUBLE, plate_z DOUBLE, sz_bot DOUBLE, sz_top DOUBLE, stand VARCHAR, "
    "balls INTEGER, strikes INTEGER, at_bat_number INTEGER, pitch_number INTEGER",
    "silver.player_xwalk": "mlbam_id BIGINT, birth_year INTEGER",
    "silver.game_crosswalk": "mlb_gamepk BIGINT, retrosheet_game_id VARCHAR",
    "bronze.retro_umpires": "retrosheet_game_id VARCHAR, position VARCHAR, umpire_id VARCHAR, "
    "umpire_name VARCHAR",
    "bronze.mlb_schedule_info": "game_pk BIGINT, venue_id BIGINT, venue_name VARCHAR, "
    "day_night VARCHAR, " + ", ".join(f"{wall} DOUBLE" for wall in WALLS),
    "bronze.mlb_pbp_plays": "game_pk BIGINT, at_bat_index INTEGER, inning INTEGER, "
    "half_inning VARCHAR, is_top_inning BOOLEAN, batter_id BIGINT, pitcher_id BIGINT, "
    "pitch_hand VARCHAR, event_type VARCHAR, description VARCHAR, is_complete BOOLEAN, "
    "outs INTEGER, home_score INTEGER, away_score INTEGER",
    "bronze.mlb_pbp_events": "game_pk BIGINT, at_bat_index INTEGER, event_type VARCHAR, "
    "player_id BIGINT",
    "gold.air_weather": "game_pk BIGINT, air_temp_f_pre DOUBLE",
    "gold.team_strength": "game_pk BIGINT, home_elo_pre DOUBLE, away_elo_pre DOUBLE, "
    "elo_prob_home DOUBLE",
    "gold.fielder_defense_game": "game_pk BIGINT, is_home BOOLEAN, fielding_pos INTEGER, "
    "fielder_rating DOUBLE, is_starter BOOLEAN",
}
OUTS_MADE: Final[dict[str, int]] = {
    "strikeout": 1,
    "field_out": 1,
    "sac_bunt": 1,
    "sac_fly": 1,
    "grounded_into_double_play": 2,
}
NOT_AT_BATS: Final[frozenset[str]] = frozenset(
    {"walk", "intent_walk", "hit_by_pitch", "sac_bunt", "catcher_interf"}
)
IN_PLAY: Final[frozenset[str]] = frozenset(
    {"field_out", "grounded_into_double_play", "sac_fly", "single", "double", "triple", "home_run"}
)
WOBA_VALUE: Final[dict[str, float]] = {
    "walk": 0.69,
    "hit_by_pitch": 0.72,
    "single": 0.89,
    "double": 1.27,
    "triple": 1.62,
    "home_run": 2.10,
}


def default_nine(team: int) -> list[int]:
    """The team's usual starting nine."""
    return [team * 100 + slot for slot in range(1, 10)]


class SyntheticWarehouse:
    """Rows of every table, loaded into DuckDB by :meth:`connect`."""

    def __init__(self) -> None:
        self.rows: dict[str, list[tuple[object, ...]]] = {table: [] for table in SCHEMAS}
        self.games: dict[int, dict[str, object]] = {}
        self._score: dict[int, list[int]] = {}
        self._outs: dict[tuple[int, int, bool], int] = {}
        self._plays: dict[int, int] = {}

    def game(
        self,
        day: str,
        home: int = 1,
        away: int = 2,
        *,
        hour: int = 19,
        starters: tuple[int, int] | None = None,
        lineups: tuple[list[int], list[int]] | None = None,
        venue: tuple[int, str] | None = None,
        night: bool = True,
        temperature: float = 70.0,
        elo: tuple[float, float] = (1500.0, 1500.0),
        walls: tuple[float, ...] = (330.0, 375.0, 400.0, 375.0, 330.0),
        umpire: str = "ump1",
        finished_later: bool = False,
    ) -> int:
        """Add a game and everything known before first pitch; returns its ``game_pk``.

        ``starters`` and ``lineups`` are (home, away); ``elo`` likewise.
        """
        key = len(self.games) + 1
        start = dt.datetime.fromisoformat(day).replace(hour=hour)
        home_sp, away_sp = starters or (home * 100 + 50, away * 100 + 50)
        venue_id, venue_name = venue or (home, f"Park {home}")
        self.games[key] = {
            "season": start.year,
            "start": start,
            "teams": (home, away),
            "starters": (home_sp, away_sp),
        }
        self._score[key] = [0, 0]
        self._plays[key] = 0
        probability = 1 / (1 + 10 ** ((elo[1] - elo[0] - 24) / 400))
        self.rows["silver.game_boxscore"].append((key, home_sp, away_sp))
        self.rows["bronze.mlb_schedule_info"].append(
            (key, venue_id, venue_name, "night" if night else "day", *walls)
        )
        self.rows["gold.air_weather"].append((key, temperature))
        self.rows["gold.team_strength"].append((key, *elo, probability))
        self.rows["silver.game_crosswalk"].append((key, f"R{key}"))
        self.rows["bronze.retro_umpires"].append((f"R{key}", "HP", umpire, umpire))
        if finished_later:
            self.rows["silver.finished_later"].append((key,))
        nines = lineups or (default_nine(home), default_nine(away))
        for is_home, nine in zip((True, False), nines, strict=True):
            self.rows["silver.lineup_actual"].extend(
                (key, is_home, slot, player) for slot, player in enumerate(nine, 1)
            )
        return key

    def play(
        self,
        game: int,
        batter: int,
        pitcher: int,
        event: str,
        *,
        inning: int = 1,
        top: bool = True,
        runs: int = 0,
        hand: str = "R",
        text: str = "",
    ) -> int:
        """Add a completed play; returns its ``at_bat_index``. ``top`` means the away side bats."""
        index = self._plays[game]
        self._plays[game] += 1
        half = (game, inning, top)
        self._outs[half] = self._outs.get(half, 0) + OUTS_MADE.get(event, 0)
        self._score[game][1 if top else 0] += runs
        self.rows["bronze.mlb_pbp_plays"].append(
            (
                game,
                index,
                inning,
                "top" if top else "bottom",
                top,
                batter,
                pitcher,
                hand,
                event,
                text,
                True,
                self._outs[half],
                *self._score[game],
            )
        )
        return index

    def pitch(
        self,
        game: int,
        pitcher: int,
        batter: int,
        *,
        kind: str = "FF",
        speed: float = 93.0,
        movement: float = -0.5,
        release: tuple[float, float, float] = (-1.8, 5.8, 6.3),
        description: str = "ball",
        top: bool = True,
        event: str | None = None,
        contact: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Add a pitch; ``event`` marks the last of a plate appearance.

        ``contact`` is (exit speed, launch angle, hit x, hit y) of a batted ball.
        """
        value = None if event is None else WOBA_VALUE.get(event, 0.0)
        counts = event is not None and event not in {"intent_walk", "sac_bunt", "catcher_interf"}
        ball = contact or (None, None, None, None)
        self.rows["silver.pitches"].append(
            (
                game,
                pitcher,
                batter,
                kind,
                speed,
                movement,
                "R",
                *release,
                1.0 if counts else None,
                None,
                value,
                *ball,
                description,
                "Top" if top else "Bot",
                0.2,
                2.4,
                1.6,
                3.4,
                "R",
                0,
                0,
                self._plays[game],
                1,
            )
        )

    def substitution(
        self, game: int, at_bat_index: int, player: int, kind: str = "offensive_substitution"
    ) -> None:
        """Add ``player`` coming in during that plate appearance."""
        self.rows["bronze.mlb_pbp_events"].append((game, at_bat_index, kind, player))

    def rating(self, game: int, is_home: bool, position: int, value: float) -> None:
        """Add a starting fielder's pre-game rating."""
        self.rows["gold.fielder_defense_game"].append((game, is_home, position, value, True))

    def birth(self, player: int, year: int) -> None:
        """Add a player's birth year."""
        self.rows["silver.player_xwalk"].append((player, year))

    def connect(self) -> duckdb.DuckDBPyConnection:
        """A new in-memory database holding the rows."""
        games = [
            (key, game["season"], start, start.date(), *teams, *self._score[key])
            for key, game in self.games.items()
            if isinstance(start := game["start"], dt.datetime)
            and isinstance(teams := game["teams"], tuple)
        ]
        connection = duckdb.connect()
        for schema in ("bronze", "silver", "gold"):
            connection.execute(f"CREATE SCHEMA {schema}")
        for table, columns in SCHEMAS.items():
            connection.execute(f"CREATE TABLE {table} ({columns})")
            rows = games if table == "silver.games" else self.rows[table]
            if not rows:
                continue
            names = [column.split()[0] for column in columns.split(", ")]
            connection.register("incoming", pd.DataFrame(rows, columns=names))
            connection.execute(f"INSERT INTO {table} SELECT * FROM incoming")
            connection.unregister("incoming")
        return connection


@contextmanager
def stubbed_builders(rescheduled: frozenset[int] = frozenset()) -> Iterator[None]:
    """Keep the builders off ``data/raw`` and give every taken pitch a 0.5 strike chance.

    The loaders are cached by connection, so their caches are cleared on the way in and out.
    """

    def half(pitches: pd.DataFrame) -> pd.Series[float]:
        return pd.Series(0.5, index=pitches.index)

    base.load_context.cache_clear()
    base.load_lines.cache_clear()
    with (
        mock.patch.object(calendar_spots, "rescheduled_games", return_value=rescheduled),
        mock.patch.object(umpire, "expected_strikes", half),
    ):
        yield
    base.load_context.cache_clear()
    base.load_lines.cache_clear()


# ---------------------------------------------------------------------------
# A seeded league
# ---------------------------------------------------------------------------
SEASONS: Final[tuple[int, ...]] = (2014, 2015, 2016, 2017)
TEAMS: Final[tuple[int, ...]] = (115, 111, 147, 119)
VENUES: Final[dict[int, tuple[int, str]]] = {
    115: (19, "Coors Field"),
    111: (3, "Fenway Park"),
    147: (3313, "Yankee Stadium"),
    119: (22, "Dodger Stadium"),
}
OVERSEAS: Final[tuple[int, str]] = (5000, "London Stadium")
EVENTS: Final[tuple[str, ...]] = (
    "strikeout", "field_out", "walk", "intent_walk", "hit_by_pitch", "single", "double",
    "triple", "home_run", "sac_bunt", "sac_fly", "catcher_interf", "grounded_into_double_play",
)  # fmt: skip
EVENT_SHARES: Final[tuple[float, ...]] = (
    0.22, 0.38, 0.08, 0.01, 0.015, 0.15, 0.05, 0.008, 0.032, 0.015, 0.015, 0.01, 0.015,
)  # fmt: skip
PAIRINGS: Final[tuple[tuple[tuple[int, int], tuple[int, int]], ...]] = (
    ((0, 1), (2, 3)),
    ((2, 0), (3, 1)),
    ((0, 3), (1, 2)),
)
DOUBLEHEADER_DAY: Final[str] = "2017-04-10"
"""Teams ``TEAMS[0]`` and ``TEAMS[1]`` or their pairing play twice this day."""


def season_days(season: int) -> list[dt.date]:
    """Six weeks from April, then July around a four-day break."""
    spans = ((4, 1, 42), (7, 1, 12), (7, 17, 6))
    return [
        dt.date(season, month, first) + dt.timedelta(days=offset)
        for month, first, length in spans
        for offset in range(length)
    ]


class League:
    """Plays one seeded game at a time into a :class:`SyntheticWarehouse`."""

    def __init__(self, seed: int = 7) -> None:
        self.warehouse = SyntheticWarehouse()
        self.random = np.random.default_rng(seed)
        self.skill: dict[int, float] = {}
        self.arm: dict[int, float] = {}
        self.turn = dict(zip(TEAMS, (0, 7, 14, 21), strict=True))  # spot starts apart
        self.doubleheader: tuple[int, int] = (0, 0)
        self.finished_later = 0
        self.rescheduled: set[int] = set()
        for team in TEAMS:
            for player in [*default_nine(team), *(team * 100 + bench for bench in (10, 11, 12))]:
                self.warehouse.birth(player, int(self.random.integers(1984, 1996)))

    def talent(self, player: int) -> float:
        """A lasting multiplier on the player's hit and walk chances."""
        return self.skill.setdefault(player, float(self.random.uniform(0.7, 1.35)))

    def speed(self, pitcher: int) -> float:
        """A pitcher's usual fastball: the three speed bands of the builders."""
        return self.arm.setdefault(pitcher, float(self.random.choice([90.0, 93.5, 97.0])))

    def nine(self, team: int, day: dt.date) -> list[int]:
        """Mostly the usual nine; sometimes reordered, benched, traded or called up."""
        nine = default_nine(team)
        if self.random.random() < 0.3:
            first, second = self.random.choice(9, size=2, replace=False)
            nine[first], nine[second] = nine[second], nine[first]
        if self.random.random() < 0.15:
            nine[int(self.random.integers(9))] = team * 100 + 10
        if day >= dt.date(2017, 5, 1):
            nine[8] = team * 100 + 11
        if day >= dt.date(2016, 5, 1):  # a hitter moves from 111 to 147
            moves = {14707: 11107} if team == 147 else {11107: 11112}
            nine = [moves.get(player, player) for player in nine]
        return nine

    def starter(self, team: int, day: dt.date) -> int:
        """A five-man turn, a sixth man every 35th team game, and one traded arm."""
        self.turn[team] += 1
        if self.turn[team] % 35 == 0:
            return team * 100 + 56
        number = 50 + self.turn[team] % 5
        if day >= dt.date(2016, 5, 15) and (team, number) in {(111, 52), (119, 52)}:
            return (230 - team) * 100 + 52
        return team * 100 + number

    def plate_appearance(
        self, game: int, batter: int, pitcher: int, inning: int, top: bool, day: dt.date
    ) -> str:
        """One play with its pitches."""
        random, warehouse = self.random, self.warehouse
        shares = np.array(EVENT_SHARES)
        boost = self.talent(batter)
        if batter == TEAMS[0] * 100 + 3 and day >= dt.date(2017, 4, 25):
            boost = 3.0
        shares[5:9] *= boost
        shares[0] *= 2.0 - min(self.talent(pitcher), 1.5)
        event = str(random.choice(EVENTS, p=shares / shares.sum()))
        scores = {"home_run": 1.0, "sac_fly": 1.0, "triple": 0.5, "double": 0.35, "single": 0.15}
        weakness = (2.0 - min(self.talent(pitcher), 1.5)) ** -2  # some arms give up more runs
        runs = int(random.random() < scores.get(event, 0.0) * weakness)
        text = str(random.choice(["grounds out", "flies out", "lines out", "pops out"]))
        hand = "L" if pitcher % 3 == 0 else "R"
        index = warehouse.play(
            game, batter, pitcher, event, inning=inning, top=top, runs=runs, hand=hand, text=text
        )
        for last in (False, True):
            kind = str(random.choice(["FF", "SI", "SL", "CU", "CH", "FC"]))
            contact = None
            if last and event in IN_PLAY:
                description = "hit_into_play"
                contact = (
                    float(random.normal(88 + 6 * boost, 9)),
                    float(random.normal(12, 20)),
                    float(random.uniform(40, 210)),
                    float(random.uniform(40, 180)),
                )
            else:
                description = str(random.choice(["ball", "called_strike", "swinging_strike"]))
            release = (
                float(random.normal(-1.8 + 0.001 * day.timetuple().tm_yday, 0.1)),
                float(random.normal(5.8, 0.1)),
                float(random.normal(6.3, 0.1)),
            )
            warehouse.pitch(
                game,
                pitcher,
                batter,
                kind=kind,
                speed=self.speed(pitcher) + float(random.normal(0, 0.8))
                - (8.0 if kind in {"SL", "CU", "CH"} else 0.0),
                movement=float(random.normal(0, 0.7)),
                release=release,
                description=description,
                top=top,
                event=event if last else None,
                contact=contact,
            )  # fmt: skip
        if random.random() < 0.01:
            warehouse.substitution(game, index, batter)
        return event

    def pitching_plan(self, starter: int, team: int) -> list[int]:
        """The pitcher of each of the nine innings."""
        length = int(self.random.integers(4, 8))
        relievers = self.random.choice(np.arange(60, 66), size=9 - length, replace=False)
        return [starter] * length + [team * 100 + int(number) for number in relievers]

    def play_game(
        self, day: dt.date, home: int, away: int, hour: int, *, finished_later: bool = False
    ) -> int:
        """A whole game: setting, lineups, nine innings and fielder ratings."""
        random = self.random
        starters = (self.starter(home, day), self.starter(away, day))
        venue = VENUES[home]
        if home == 111 and dt.date(day.year, 4, 16) <= day <= dt.date(day.year, 4, 18):
            venue = OVERSEAS
        walls = (330.0, 375.0, 400.0, 375.0, 330.0)
        if home == 119 and day.year >= 2016:
            walls = (330.0, 385.0, 395.0, 385.0, 330.0)
        nines = (self.nine(home, day), self.nine(away, day))
        game = self.warehouse.game(
            day.isoformat(),
            home,
            away,
            hour=hour,
            starters=starters,
            lineups=nines,
            venue=venue,
            night=bool(random.random() < 0.6),
            temperature=float(random.uniform(40, 90)),
            elo=(float(random.normal(1500, 30)), float(random.normal(1500, 30))),
            walls=walls,
            umpire=f"ump{int(random.integers(4))}",
            finished_later=finished_later,
        )
        for is_home in (True, False):
            for position in range(2, 10):
                self.warehouse.rating(game, is_home, position, float(random.normal(0, 3)))
        plans = {True: self.pitching_plan(starters[1], away), False: []}
        plans[False] = self.pitching_plan(starters[0], home)
        up = {True: 0, False: 0}
        for inning in range(1, 10):
            for top in (True, False):
                batting = nines[1] if top else nines[0]
                pitcher = plans[not top][inning - 1]
                outs = 0
                while outs < 3:
                    batter = batting[up[top] % 9]
                    event = self.plate_appearance(game, batter, pitcher, inning, top, day)
                    outs += OUTS_MADE.get(event, 0)
                    up[top] += 1
        return game

    def play_season(self, season: int) -> None:
        """Three-game series; the last one of each season is at Coors."""
        days = season_days(season)
        for number, day in enumerate(days):
            pairing = PAIRINGS[(number // 3) % 3]
            if number >= len(days) - 3:
                pairing = PAIRINGS[0]
            for first, second in pairing:
                home, away = TEAMS[first], TEAMS[second]
                later = day == dt.date(2017, 4, 20) and first == 0
                game = self.play_game(day, home, away, 13, finished_later=later)
                if later:
                    self.finished_later = game
                if day.isoformat() == DOUBLEHEADER_DAY and not self.doubleheader[0]:
                    self.doubleheader = (game, self.play_game(day, home, away, 19))
                if number % 17 == 5 and first == 0:
                    self.rescheduled.add(game)


def league(seed: int = 7) -> League:
    """Four seasons of four teams with the rare cases planted."""
    built = League(seed)
    for season in SEASONS:
        built.play_season(season)
    return built
