"""B8: make-up games, the break, overseas trips, the season series and the last opponent.

In plain words: tested ideas about the schedule, such as make-up games and long trips. None made the
predictions better.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.config import PROJECT_ROOT
from src.modeling.bundles import base

SCHEDULE_FOLDER: Final[Path] = PROJECT_ROOT / "data" / "raw" / "mlb_schedule_info"
RESCHEDULE_KEYS: Final[tuple[str, ...]] = (
    "rescheduledFrom",
    "rescheduledFromDate",
    "rescheduleDate",
    "rescheduleGameDate",
)
OVERSEAS_VENUES: Final[tuple[str, ...]] = (
    "Tokyo Dome",
    "London Stadium",
    "Gocheok Sky Dome",
    "Estadio de Beisbol Monterrey",
    "Estadio Alfredo Harp Helu",
    "Sydney Cricket Ground",
)
OVERSEAS_DAYS: Final[int] = 10
BREAK_DAYS: Final[int] = 4
OPENING_DAYS: Final[int] = 7
SERIES_PRIOR_GAMES: Final[int] = 10


def rescheduled_games(folder: Path = SCHEDULE_FOLDER) -> frozenset[int]:
    """``game_pk`` of every game the downloaded schedules list as rescheduled.

    Raises:
        FileNotFoundError: If ``folder`` holds no schedule.
    """
    files = sorted(folder.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no schedule downloads in {folder}")
    found: set[int] = set()
    for path in files:
        content: dict[str, Any] = json.loads(path.read_text())
        for day in content["dates"]:
            for game in day["games"]:
                if any(key in game for key in RESCHEDULE_KEYS):
                    found.add(int(game["gamePk"]))
    return frozenset(found)


def after_break(games: pd.DataFrame) -> NDArray[np.float64]:
    """1 in the first days after each season's longest July gap without games (N105)."""
    result = np.zeros(len(games))
    for _, rows in games.groupby("season"):
        days = pd.Series(rows["day"].unique()).sort_values()
        july = days[(days.dt.month == 7) | ((days.dt.month == 8) & (days.dt.day <= 7))]
        gaps = july.diff().dt.days
        if not (gaps > 1).any():
            continue
        resume = july.loc[gaps.idxmax()]
        chosen = (games["season"] == rows["season"].iat[0]) & (games["day"] >= resume)
        chosen &= games["day"] < resume + pd.Timedelta(days=BREAK_DAYS)
        result[chosen.to_numpy()] = 1.0
    return result


def team_order(sides: pd.DataFrame) -> pd.DataFrame:
    """Counted sides by team and time."""
    held = sides[sides["counted"]]
    return held.sort_values(["team_id", "start_time", "game_pk"], kind="mergesort")


def from_overseas(context: base.Context) -> NDArray[np.float64]:
    """1 where the team's previous game, within 10 days, was overseas at another venue (N106)."""
    names = context.games.set_index("game_pk")["venue_name"]
    sides = context.sides.assign(venue_name=context.sides["game_pk"].map(names))
    held = team_order(sides).assign(venue_seen=lambda rows: rows["venue_id"])
    held["overseas"] = held["venue_name"].isin(OVERSEAS_VENUES).astype(float)
    last = base.latest_before(
        held, sides, "team_id", ["overseas", "venue_seen"], within_days=OVERSEAS_DAYS
    )
    elsewhere = last["venue_seen"].to_numpy() != sides["venue_id"].to_numpy()
    value: NDArray[np.float64] = np.where(elsewhere, last["overseas"].fillna(0.0), 0.0)
    return value


def season_series(context: base.Context) -> NDArray[np.float64]:
    """Home team's wins minus losses over games plus 10 against tonight's opponent (N113)."""
    sides = context.sides.assign(
        margin=np.sign(context.sides["score"] - context.sides["opp_score"]), one=1
    )
    home = sides[sides["is_home"]]
    totals = base.prior_sums(sides, home, ["team_id", "opp_id", "season"], ["margin", "one"])
    by_game = pd.Series(totals[:, 0] / (totals[:, 1] + SERIES_PRIOR_GAMES), index=home["game_pk"])
    result: NDArray[np.float64] = by_game.reindex(context.games["game_pk"]).to_numpy()
    return result


def previous_opponent(context: base.Context) -> NDArray[np.float64]:
    """Elo of the team's last different opponent before tonight, over 100 (N149)."""
    elo = context.games.set_index("game_pk")
    sides = context.sides
    other = np.where(
        sides["is_home"],
        sides["game_pk"].map(elo["away_elo_pre"]),
        sides["game_pk"].map(elo["home_elo_pre"]),
    )
    frame = sides.assign(opp_elo=other)
    held = team_order(frame)
    history = {
        team: (base.day_number(rows["day"]), rows["opp_id"].to_numpy(), rows["opp_elo"].to_numpy(),
               rows["season"].to_numpy())
        for team, rows in held.groupby("team_id", sort=False)
    }  # fmt: skip
    days = base.day_number(frame["day"])
    result = np.zeros(len(frame))
    for row, (team, opponent, season) in enumerate(
        zip(frame["team_id"], frame["opp_id"], frame["season"], strict=True)
    ):
        past_days, opponents, ratings, seasons = history[team]
        position = int(np.searchsorted(past_days, days[row], side="left")) - 1
        while position >= 0 and seasons[position] == season:
            if opponents[position] != opponent:
                result[row] = (ratings[position] - 1500) / 100
                break
            position -= 1
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The six B8 columns."""
    context = base.load_context(connection, last_season)
    games = context.games
    opening = games.groupby("season")["day"].transform("min")
    game_values = {
        "makeup": games["game_pk"].isin(rescheduled_games()).astype(float).to_numpy(),
        "post_break": after_break(games),
        "season_series": season_series(context),
        "opening_week": ((games["day"] - opening).dt.days < OPENING_DAYS).astype(float).to_numpy(),
    }
    columns = {name: base.game_column(context, value) for name, value in game_values.items()}
    columns["overseas_diff"] = base.home_minus_away(context.sides, from_overseas(context))
    columns["prev_opp_diff"] = base.home_minus_away(context.sides, previous_opponent(context))
    return base.finish(context, columns)
