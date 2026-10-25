"""Match the pitcher names in the prop odds to MLB player ids.

The books name a pitcher in their own spelling (``silver.odds_api_pitcher_prop_prices``
``player_name``). Each (game, name) is matched to an MLBAM id within the game it was offered
for, so two pitchers with one name (there are two Luis Castillos) are told apart by who could
have pitched in that game. The candidate pools, tried in order until one gives an answer:

1. ``pitched_in_game``: the pitchers who threw a pitch in the game (``silver.pitches``).
2. ``team_season``: the pitchers who pitched for either team that season. This covers a
   scratched starter and the postseason games, which have no Statcast pitches. Two pitchers
   of one name on those teams are settled by starts (``team_season_starts``): the one with the
   most starts for those teams that season, when he has at least ``MIN_DECIDING_STARTS`` and
   strictly more than the other.
3. ``pitched_in_game_loose`` and ``team_season_loose``: pools 1 and 2 again with a loose match.
4. ``league_season``: every pitcher who pitched in the majors that season, by exact match.
   All-Star games, whose teams are leagues, use only this pool.

Names are compared after removing accents, punctuation, suffixes (Jr., II) and the middle
initials some books add ("Carlos F. Rodriguez"). Each pitcher is known by his Statcast name and
his Chadwick register names (usage first name and the first given name). A loose match is the
same last name and first initial (Zach / Zac, Jake / Jacob), or first and last name swapped (a
book's "Daniel Davis" for Davis Daniel). It is tried only in the game's and the two teams'
pools, before the league, so a different pitcher with the book's exact spelling elsewhere in
the league cannot win over the right one.

A name more than one pitcher fits in the first pool with any match is left unmatched
(``ambiguous``), and so is a name no pool matches (``unmatched``); neither gets an id.

    silver.odds_api_pitcher_prop_players   one row per (game_pk, player_name) in the prop prices

    python -m src.odds.odds_api.props_players
"""

from __future__ import annotations

import collections
import sys
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

PRICES_TABLE: Final[str] = "silver.odds_api_pitcher_prop_prices"
CLOSE_TABLE: Final[str] = "gold.odds_api_close_by_game"
PLAYERS_TABLE: Final[str] = "silver.odds_api_pitcher_prop_players"
MIN_DECIDING_STARTS: Final[int] = 5
"""Starts a same-named pitcher needs for the team that season to settle a tie by starts."""
SUFFIXES: Final[frozenset[str]] = frozenset({"jr", "sr", "ii", "iii", "iv"})

PLAYERS_BUILD: Final[TableBuild] = TableBuild(
    table=PLAYERS_TABLE,
    layer="silver",
    sources=("src/odds/odds_api/props_players.py",),
    depends_on=(
        PRICES_TABLE,
        CLOSE_TABLE,
        "silver.pitches",
        "silver.team_game",
        "silver.teams",
        "silver.game_boxscore",
        "bronze.chadwick_register",
    ),
    builder="python -m src.odds.odds_api.props_players",
)
OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "game_pk",
    "player_name",
    "season",
    "game_type",
    "mlbam_id",
    "match_method",
    "n_candidates",
    "team_id",
    "started_game",
)


def normalize(name: str | None) -> str:
    """Lower-case ASCII words: accents, periods, apostrophes and suffixes removed, hyphens split."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    text = text.replace("-", " ").replace(".", "").replace("'", "")
    return " ".join(word for word in text.split() if word not in SUFFIXES)


def name_keys(name: str | None) -> frozenset[str]:
    """The normalized name, and the same without one-letter words (middle initials)."""
    full = normalize(name)
    without_initials = " ".join(word for word in full.split() if len(word) > 1)
    return frozenset(key for key in (full, without_initials) if key)


def statcast_full_name(name: str) -> str:
    """Statcast's ``Last, First`` as ``First Last``."""
    last, _, first = name.partition(", ")
    return f"{first} {last}".strip()


@dataclass(frozen=True)
class Pools:
    """Who could have pitched: per game, per (season, team) and per season, with names."""

    names: Mapping[int, frozenset[str]]
    in_game: Mapping[int, frozenset[int]]
    team_season: Mapping[tuple[int, int], frozenset[int]]
    season: Mapping[int, frozenset[int]]
    team_in_game: Mapping[tuple[int, int], int]
    starts: Mapping[tuple[int, int, int], int]
    """Starts per (season, team, pitcher)."""


@dataclass(frozen=True)
class Match:
    """The answer for one (game, name)."""

    mlbam_id: int | None
    method: str
    n_candidates: int


def exact(name: str, pool: Iterable[int], names: Mapping[int, frozenset[str]]) -> set[int]:
    """Pitchers in ``pool`` one of whose names shares a key with ``name``."""
    keys = name_keys(name)
    return {pitcher for pitcher in pool if keys & names.get(pitcher, frozenset())}


def _words(key: str) -> tuple[str, str] | None:
    words = key.split()
    return (words[0], words[-1]) if len(words) >= 2 else None


def loose(name: str, pool: Iterable[int], names: Mapping[int, frozenset[str]]) -> set[int]:
    """Pitchers whose name has the same last name and first initial, or the two names swapped."""
    wanted = [words for key in name_keys(name) if (words := _words(key))]
    found: set[int] = set()
    for pitcher in pool:
        for key in names.get(pitcher, frozenset()):
            theirs = _words(key)
            if theirs is None:
                continue
            for first, last in wanted:
                same_last = last == theirs[1] and first[0] == theirs[0][0]
                swapped = first == theirs[1] and last == theirs[0]
                if same_last or swapped:
                    found.add(pitcher)
    return found


def most_starts(
    candidates: set[int],
    season: int,
    teams: Sequence[int],
    starts: Mapping[tuple[int, int, int], int],
) -> int | None:
    """The candidate with the most starts for ``teams`` in ``season``, if that settles it."""
    counts = sorted(
        (
            (sum(starts.get((season, team, pitcher), 0) for team in teams), pitcher)
            for pitcher in candidates
        ),
        reverse=True,
    )
    (best, pitcher), (runner_up, _) = counts[0], counts[1]
    return pitcher if best >= MIN_DECIDING_STARTS and best > runner_up else None


Finder = Callable[[str, Iterable[int], Mapping[int, frozenset[str]]], set[int]]


def match_name(name: str, game_pk: int, season: int, teams: Sequence[int], pools: Pools) -> Match:
    """Match one book name in one game; see the module docstring for the order of the pools."""
    team_pool = frozenset().union(
        *(pools.team_season.get((season, team), frozenset()) for team in teams)
    )
    steps: list[tuple[str, frozenset[int], Finder]] = [
        ("pitched_in_game", pools.in_game.get(game_pk, frozenset()), exact),
        ("team_season", team_pool, exact),
        ("pitched_in_game_loose", pools.in_game.get(game_pk, frozenset()), loose),
        ("team_season_loose", team_pool, loose),
        ("league_season", pools.season.get(season, frozenset()), exact),
    ]
    for method, pool, finder in steps:
        found = finder(name, pool, pools.names)
        if len(found) == 1:
            return Match(next(iter(found)), method, 1)
        if len(found) > 1 and method == "team_season":
            settled = most_starts(found, season, teams, pools.starts)
            if settled is not None:
                return Match(settled, "team_season_starts", len(found))
        if len(found) > 1:
            return Match(None, "ambiguous", len(found))
    return Match(None, "unmatched", 0)


class Appearance(NamedTuple):
    """A pitcher who threw a pitch in a game, and the team he pitched for."""

    game_pk: int
    pitcher: int
    statcast_name: str
    season: int
    team_id: int


class RegisterName(NamedTuple):
    """A Chadwick register entry's names."""

    mlbam_id: int
    name_first: str | None
    name_last: str | None
    name_given: str | None


class Start(NamedTuple):
    """A game's starting pitcher for one team."""

    game_pk: int
    season: int
    team_id: int
    pitcher: int


class Prop(NamedTuple):
    """One (game, book name) to match, with the game's season, type and team ids."""

    game_pk: int
    player_name: str
    season: int
    game_type: str
    home_id: int | None
    away_id: int | None


def pitcher_names(
    appearances: Iterable[Appearance], register: Iterable[RegisterName]
) -> dict[int, frozenset[str]]:
    """Every name key each pitcher is known by: his Statcast name and his Chadwick names."""
    keys: dict[int, set[str]] = collections.defaultdict(set)
    for seen in appearances:
        keys[seen.pitcher] |= name_keys(statcast_full_name(seen.statcast_name))
    for entry in register:
        if entry.mlbam_id not in keys:
            continue
        keys[entry.mlbam_id] |= name_keys(f"{entry.name_first} {entry.name_last}")
        if entry.name_given and entry.name_given.strip():
            keys[entry.mlbam_id] |= name_keys(f"{entry.name_given.split()[0]} {entry.name_last}")
    return {pitcher: frozenset(names) for pitcher, names in keys.items()}


def build_pools(
    appearances: Sequence[Appearance], register: Iterable[RegisterName], starts: Iterable[Start]
) -> Pools:
    """The candidate pools, pitcher names, teams in each game and starts per team season."""
    in_game: dict[int, set[int]] = collections.defaultdict(set)
    team_season: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
    season: dict[int, set[int]] = collections.defaultdict(set)
    for seen in appearances:
        in_game[seen.game_pk].add(seen.pitcher)
        team_season[(seen.season, seen.team_id)].add(seen.pitcher)
        season[seen.season].add(seen.pitcher)
    return Pools(
        names=pitcher_names(appearances, register),
        in_game={key: frozenset(value) for key, value in in_game.items()},
        team_season={key: frozenset(value) for key, value in team_season.items()},
        season={key: frozenset(value) for key, value in season.items()},
        team_in_game={(seen.game_pk, seen.pitcher): seen.team_id for seen in appearances},
        starts=dict(collections.Counter((s.season, s.team_id, s.pitcher) for s in starts)),
    )


def match_prop(
    prop: Prop, pools: Pools, game_starters: Mapping[int, frozenset[int]]
) -> dict[str, object]:
    """The output row for one prop."""
    teams = [team for team in (prop.home_id, prop.away_id) if team is not None]
    found = match_name(prop.player_name, prop.game_pk, prop.season, teams, pools)
    pitcher = found.mlbam_id
    starters = game_starters.get(prop.game_pk)
    return {
        "game_pk": prop.game_pk,
        "player_name": prop.player_name,
        "season": prop.season,
        "game_type": prop.game_type,
        "mlbam_id": pitcher,
        "match_method": found.method,
        "n_candidates": found.n_candidates,
        "team_id": pools.team_in_game.get((prop.game_pk, pitcher)) if pitcher else None,
        "started_game": (pitcher in starters) if pitcher and starters is not None else None,
    }


def match_all(
    props: Iterable[Prop], pools: Pools, game_starters: Mapping[int, frozenset[int]]
) -> pd.DataFrame:
    """One typed output row per prop."""
    frame = pd.DataFrame(
        [match_prop(prop, pools, game_starters) for prop in props], columns=list(OUTPUT_COLUMNS)
    )
    for column in ("mlbam_id", "team_id"):
        frame[column] = frame[column].astype("Int64")
    frame["started_game"] = frame["started_game"].astype("boolean")
    return frame


PROPS_SQL: Final[str] = f"""
    SELECT DISTINCT p.game_pk, p.player_name,
           year(g.cutoff_ts AT TIME ZONE 'America/New_York') AS season, g.game_type,
           home.team_id AS home_id, away.team_id AS away_id
    FROM {PRICES_TABLE} p
    JOIN {CLOSE_TABLE} g USING (game_pk)
    LEFT JOIN silver.teams home ON home.team_name = g.home_team
    LEFT JOIN silver.teams away ON away.team_name = g.away_team
    ORDER BY p.game_pk, p.player_name
"""
APPEARANCES_SQL: Final[str] = """
    SELECT DISTINCT s.game_pk, s.pitcher, s.player_name, s.game_year, tg.team_id
    FROM silver.pitches s
    JOIN silver.team_game tg ON tg.game_pk = s.game_pk AND tg.is_home = (s.inning_topbot = 'Top')
    WHERE s.game_year >= ?
"""
"""The pitching team is the home team in the top of an inning."""
REGISTER_SQL: Final[str] = """
    SELECT try_cast(key_mlbam AS BIGINT), name_first, name_last, name_given
    FROM bronze.chadwick_register WHERE try_cast(key_mlbam AS BIGINT) IS NOT NULL
"""
STARTS_SQL: Final[str] = """
    SELECT b.game_pk, tg.season, tg.team_id,
           CASE WHEN tg.is_home THEN b."homeSP_ID" ELSE b."awaySP_ID" END AS pitcher
    FROM silver.game_boxscore b JOIN silver.team_game tg USING (game_pk)
    WHERE tg.season >= ? AND pitcher IS NOT NULL
"""


@dataclass(frozen=True)
class Inputs:
    """Everything the match reads from the warehouse."""

    props: list[Prop]
    pools: Pools
    game_starters: dict[int, frozenset[int]]


def load_inputs(connection: duckdb.DuckDBPyConnection) -> Inputs:
    """The props to match, the candidate pools, and each game's two starters."""
    props = [Prop(*row) for row in connection.execute(PROPS_SQL).fetchall()]
    first = min(prop.season for prop in props)
    appearances = [
        Appearance(*row) for row in connection.execute(APPEARANCES_SQL, [first]).fetchall()
    ]
    register = [RegisterName(*row) for row in connection.execute(REGISTER_SQL).fetchall()]
    starts = [Start(*row) for row in connection.execute(STARTS_SQL, [first]).fetchall()]
    game_starters: dict[int, set[int]] = collections.defaultdict(set)
    for start in starts:
        game_starters[start.game_pk].add(start.pitcher)
    return Inputs(
        props=props,
        pools=build_pools(appearances, register, starts),
        game_starters={game: frozenset(pitchers) for game, pitchers in game_starters.items()},
    )


def build(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Match every prop name and write the players table. Returns the matches."""
    inputs = load_inputs(connection)
    missing = [p for p in inputs.props if p.game_type != "A" and None in (p.home_id, p.away_id)]
    if missing:
        raise RuntimeError(f"{len(missing)} props have a team name not in silver.teams")
    matches = match_all(inputs.props, inputs.pools, inputs.game_starters)
    connection.register("_prop_players", matches)
    try:
        materialize_table(
            connection, PLAYERS_BUILD, "SELECT * FROM _prop_players ORDER BY game_pk, player_name"
        )
    finally:
        connection.unregister("_prop_players")
    return matches


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild ``silver.odds_api_pitcher_prop_players`` and log how each name was matched."""
    del argv
    with connect() as connection:
        matches = build(connection)
    for method, count in matches["match_method"].value_counts().items():
        logger.info("%-24s %6d", method, count)
    matched = int(matches["mlbam_id"].notna().sum())
    logger.info("matched %d of %d (game, name) pairs", matched, len(matches))
    return 0


if __name__ == "__main__":
    sys.exit(main())
