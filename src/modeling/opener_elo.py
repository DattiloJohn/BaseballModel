"""Openers in Elo's starter adjustment (README §9 item 51; experiments only, builds no table).

In plain words: a tested change to the team ratings for games where a relief pitcher starts.

A flag from the starter's earlier appearances says tonight's start is likely an opener's, and
three changes to the rolling Game Score are run through the copy of the Elo pass in
:mod:`~src.modeling.rating_systems`. The engine itself is not touched.
"""

from __future__ import annotations

import math
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.features.team_strength import ELO, EloSettings
from src.modeling import player_lines, rating_inputs
from src.modeling.rating_systems import GameScoreStarters, elo_with_starters

OPENER_BATTERS: Final[float] = 9.0
"""A starter averaging this many batters or fewer (once through the order) is flagged."""
RECENT_APPEARANCES: Final[int] = 10
RECENT_DAYS: Final[int] = 365
REFERENCE_SEASONS: Final[tuple[int, int]] = (2001, 2015)
SIDES: Final[tuple[str, str]] = ("home", "away")


def recent_batters(queries: pd.DataFrame, lines: pd.DataFrame) -> NDArray[np.float64]:
    """Mean batters faced over each pitcher's last appearances before the query's day.

    ``queries`` has ``player_id`` and ``day``. The window is the last
    :data:`RECENT_APPEARANCES` appearances on earlier days within :data:`RECENT_DAYS`; NaN with
    none. Games finished on a later day count in no window.
    """
    history = lines[lines["counted"]].sort_values(["player_id", "day"], kind="mergesort")
    groups = {
        player: (group["day"].to_numpy(), group["pa"].to_numpy(dtype=float))
        for player, group in history.groupby("player_id", sort=False)
    }
    output = np.full(len(queries), np.nan)
    window = np.timedelta64(RECENT_DAYS, "D")
    pairs = zip(queries["player_id"].to_numpy(), queries["day"].to_numpy(), strict=True)
    for row, (player, day) in enumerate(pairs):
        if player not in groups:
            continue
        days, batters = groups[player]
        end = np.searchsorted(days, day, side="left")
        start = max(np.searchsorted(days, day - window, side="left"), end - RECENT_APPEARANCES)
        if end > start:
            output[row] = batters[start:end].mean()
    return output


def opener_flags(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """``home_opener`` and ``away_opener`` per ``game_pk``, from appearances before the day."""
    flags = pd.DataFrame(index=pd.Index(games["game_pk"], name="game_pk"))
    for side in SIDES:
        queries = games[[f"{side}_sp_id", "day"]].rename(columns={f"{side}_sp_id": "player_id"})
        flags[f"{side}_opener"] = recent_batters(queries, lines) <= OPENER_BATTERS
    return flags


def game_scores(lines: pd.DataFrame) -> pd.Series[float]:
    """Game Score v2 of a play-by-play line (runs while on the mound)."""
    hits = lines[["singles", "doubles", "triples", "hr"]].sum(axis=1)
    score: pd.Series[float] = (
        40
        + 2 * lines["outs"]
        + lines["k"]
        - 2 * (lines["bb"] + lines["ibb"])
        - 2 * hits
        - 3 * lines["runs"]
        - 6 * lines["hr"]
    ).astype(float)
    return score


def bulk_lines(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Per game and side, the reliever who faced most batters: ``bulk_id``, ``bulk_score``."""
    out = pd.DataFrame(index=pd.Index(games["game_pk"], name="game_pk"))
    scored = lines.assign(score=game_scores(lines))
    for side, is_home in (("home", True), ("away", False)):
        starters = games[["game_pk", f"{side}_sp_id"]]
        relief = scored[scored["is_home"] == is_home].merge(starters, on="game_pk")
        relief = relief[relief["player_id"] != relief[f"{side}_sp_id"]]
        order = ["game_pk", "pa", "player_id"]
        most = relief.sort_values(order, ascending=[True, False, True], kind="mergesort")
        most = most.drop_duplicates("game_pk").set_index("game_pk")
        out[f"{side}_bulk_id"] = most["player_id"].reindex(out.index)
        out[f"{side}_bulk_score"] = most["score"].reindex(out.index)
    return out


class BulkLineStarters(GameScoreStarters):
    """A negative pitcher id: no adjustment tonight, the bulk pitcher's line afterwards."""

    def adjustment(self, team: int, pitcher: float) -> float:
        """Nothing for a flagged opener day."""
        return 0.0 if pitcher < 0 else super().adjustment(team, pitcher)

    def update(self, team: int, pitcher: float, game: Any) -> None:
        """Credit the (bulk) pitcher whose Game Score is in ``game``."""
        super().update(team, abs(pitcher), game)


class PerBatterStarters(GameScoreStarters):
    """Game Score rescaled to a full start and weighted by the batters faced."""

    def __init__(self, reference: float, settings: EloSettings = ELO) -> None:
        """``reference`` is the mean batters faced by a starter."""
        super().__init__(settings)
        self.reference = reference

    def update(self, team: int, pitcher: float, game: Any) -> None:
        """Move both rolling scores by the start's score per batter, in proportion to its size."""
        score, batters = float(game[0]), float(game[2])
        if math.isnan(pitcher) or math.isnan(score) or not batters > 0:
            return
        weight = batters / self.reference
        decay, league = self.settings.game_score_decay * weight, self.settings.league_game_score
        per_start = 40 + (score - 40) / weight
        key = int(pitcher)
        self.pitchers[key] = (1 - decay) * self.pitchers.get(key, league) + decay * per_start
        self.teams[team] = (1 - decay) * self.teams.get(team, league) + decay * per_start


def neutral_games(games: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """``games`` with flagged starters removed: no adjustment, no rolling-score update."""
    frame = games.copy()
    for side in SIDES:
        flagged = _flagged(frame, flags, side)
        frame.loc[flagged, [f"{side}_sp_id", f"{side}_sp_game_score"]] = np.nan
    return frame


def bulk_games(games: pd.DataFrame, flags: pd.DataFrame, bulk: pd.DataFrame) -> pd.DataFrame:
    """``games`` for :class:`BulkLineStarters`: a flagged start carries the bulk pitcher."""
    frame = games.copy()
    for side in SIDES:
        flagged = _flagged(frame, flags, side)
        keys = frame.loc[flagged, "game_pk"].astype("int64")
        frame.loc[flagged, f"{side}_sp_id"] = -bulk.loc[keys, f"{side}_bulk_id"].to_numpy()
        frame.loc[flagged, f"{side}_sp_game_score"] = bulk.loc[
            keys, f"{side}_bulk_score"
        ].to_numpy()
    return frame


def _flagged(games: pd.DataFrame, flags: pd.DataFrame, side: str) -> NDArray[np.bool_]:
    """Rows of ``games`` whose ``side`` starter is flagged (games without an id never are)."""
    values = flags[f"{side}_opener"].reindex(games["game_pk"]).fillna(False)
    flagged: NDArray[np.bool_] = values.to_numpy(dtype=bool)
    return flagged


def starter_batters(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """``games`` with each listed starter's plate appearances as ``*_sp_bf``."""
    frame = games.copy()
    faced = lines.set_index(["game_pk", "player_id"])["pa"]
    for side in SIDES:
        keys = pd.MultiIndex.from_frame(frame[["game_pk", f"{side}_sp_id"]])
        frame[f"{side}_sp_bf"] = faced.reindex(keys).to_numpy(dtype=float)
    return frame


def reference_batters(games: pd.DataFrame) -> float:
    """Mean batters faced by a starter over :data:`REFERENCE_SEASONS`."""
    rows = games[games["season"].between(*REFERENCE_SEASONS) & games["game_pk"].notna()]
    return float(rows[["home_sp_bf", "away_sp_bf"]].stack().mean())


def opener_ratings(games: pd.DataFrame, lines: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per ``game_pk``: the three variants' home log-odds and the two flags.

    ``games`` is :func:`~src.modeling.rating_inputs.load_rating_games`; ``meta`` and ``lines``
    are :func:`~src.modeling.player_lines.load_games` and the pitcher lines.
    """
    flags, bulk = opener_flags(meta, lines), bulk_lines(meta, lines)
    games = starter_batters(games, lines)
    ratings = {
        "opener_neutral": elo_with_starters(neutral_games(games, flags), GameScoreStarters()),
        "opener_bulk": elo_with_starters(bulk_games(games, flags, bulk), BulkLineStarters()),
        "per_batter": elo_with_starters(games, PerBatterStarters(reference_batters(games))),
    }
    known = games["game_pk"].notna().to_numpy()
    index = pd.Index(games["game_pk"].to_numpy()[known].astype("int64"), name="game_pk")
    table = pd.DataFrame({name: values[known] for name, values in ratings.items()}, index=index)
    return table.join(flags)


def opener_table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """:func:`opener_ratings` from the warehouse through ``last_season``."""
    meta = player_lines.load_games(connection)
    meta = meta[meta["season"] <= last_season].reset_index(drop=True)
    lines = player_lines.load_lines(connection, "pitcher", player_lines.load_games(connection))
    lines = lines[lines["season"] <= last_season]
    games = rating_inputs.load_rating_games(connection, last_season)
    return opener_ratings(games, lines, meta)
