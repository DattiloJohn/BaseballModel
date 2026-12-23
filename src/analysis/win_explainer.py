"""Why a team won: each game's run margin split into pieces that add up exactly.

In plain words: explains a finished game: how many runs of the winning margin came from hitting,
pitching and the rest.

**Analysis only.** Everything here describes the finished game, so none of it may feed a
pre-game model. Nothing is written to the warehouse and no column produced here is in the
feature allowlist. The histories in the second half stop at the previous game and exist only
to screen for signal the current inputs miss; a feature taken from that screen has to be built
by the feature pipeline under the leakage rules and pass the pre-registered test.

The accounting
--------------
*Run expectancy* is the average number of runs a team scores from a base-out state to the end
of the half-inning: one table of 24 states per season, from innings 1-8. Every pitch is valued
by ``runs scored + expectancy after - expectancy before``. That telescopes, so a half-inning's
values sum to its runs minus the expectancy it started with, and for every team in every game

    runs = starting expectancy of its half-innings + the value of every pitch.

Each plate appearance's value is then split:

* its **event value**: the season's average value of that outcome (a strikeout, a walk, a
  single ...), whatever the base-out state it came in;
* for a batted ball the event value is split again, into **contact** (the average event value
  of balls hit that well, from Statcast's expected wOBA) and **results** (what it became, less
  that: defense, park, speed and luck);
* **sequencing**: the actual value less the event value, i.e. the same events worth more or
  less because of when they came.

Pitches that change the base-out state without ending a plate appearance (steals, pickoffs,
wild pitches, balks) are **running**. Strikeouts, walks, contact and results are kept apart for
the opposing **starter** and **bullpen**, and each is measured against the league rate for the
same number of batters, so a long start is not mistaken for a good one.

From the home team's side a game is 24 pieces (:data:`PIECES`): what its hitters did, what its
pitchers and fielders prevented (the away hitters' pieces with the sign turned), the last
at-bat rule and any runs the pitch data does not show. They sum to the final margin exactly;
:func:`check_identity` enforces it.

CLI
---
    python -m src.analysis.win_explainer --game 745804          # the top reasons for one game
    python -m src.analysis.win_explainer --summary              # what decides games overall
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, sql_in_list, sql_string_literal
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

Phase: TypeAlias = Literal["starter", "bullpen"]
Nature: TypeAlias = Literal["skill", "mixed", "timing", "rule"]

PHASES: Final[tuple[Phase, ...]] = ("starter", "bullpen")
PHASED_COMPONENTS: Final[tuple[str, ...]] = ("strikeouts", "walks", "contact", "results")
"""Kept apart for the starter's and the bullpen's batters, and measured per batter faced."""
WHOLE_GAME_COMPONENTS: Final[tuple[str, ...]] = ("other", "sequencing", "running")
PHASED_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{component}_{phase}" for phase in PHASES for component in PHASED_COMPONENTS
)
BATTING_COLUMNS: Final[tuple[str, ...]] = (*PHASED_COLUMNS, *WHOLE_GAME_COMPONENTS)
"""One batting side's pieces in one game, as :func:`load_team_games` returns them."""

OUTCOMES: Final[dict[str, tuple[str, ...]]] = {
    "strikeout": ("strikeout", "strikeout_double_play"),
    "walk": ("walk",),
    "intent_walk": ("intent_walk",),
    "hit_by_pitch": ("hit_by_pitch",),
    "single": ("single",),
    "double": ("double",),
    "triple": ("triple",),
    "home_run": ("home_run",),
    "reached": ("field_error", "fielders_choice"),
    "out_in_play": (
        "field_out",
        "force_out",
        "grounded_into_double_play",
        "double_play",
        "fielders_choice_out",
        "sac_fly",
        "sac_bunt",
        "sac_fly_double_play",
        "sac_bunt_double_play",
        "triple_play",
        "game_advisory",
    ),
    "running": ("truncated_pa",),
}
"""Statcast events grouped into outcomes that share one event value; any other event is
``other``. A double play is an out in play: the second out is sequencing, since it needs a
runner. ``truncated_pa`` is a plate appearance ended by a runner being put out."""
STRIKEOUT_OUTCOMES: Final[tuple[str, ...]] = ("strikeout",)
WALK_OUTCOMES: Final[tuple[str, ...]] = ("walk", "intent_walk", "hit_by_pitch")
BATTED_OUTCOMES: Final[tuple[str, ...]] = (
    "single",
    "double",
    "triple",
    "home_run",
    "reached",
    "out_in_play",
)
EXPECTANCY_LAST_INNING: Final[int] = 8
"""Run expectancy comes from innings 1-8: the ninth is cut short when the home team leads and
extra innings start with a runner on second."""
CONTACT_BINS: Final[int] = 100
"""Batted balls are grouped by expected wOBA into this many equal groups per season."""
IDENTITY_TOLERANCE: Final[float] = 1e-6

STRUCTURAL_PIECES: Final[tuple[str, ...]] = ("last_at_bat", "untracked")
MARGIN: Final[str] = "margin"


class WinExplainerError(RuntimeError):
    """The pieces do not add up to the score, or a game cannot be explained."""


class Piece(NamedTuple):
    """One of the 24 pieces of a game's margin, from one team's side."""

    name: str
    group: str
    """Who it belongs to: ``Hitters``, ``Starter``, ``Bullpen``, ``Pitching`` or ``Game``."""
    label: str
    definition: str
    nature: Nature
    """``skill`` what players did, ``mixed`` defense, park, speed and luck together, ``timing``
    when it happened, ``rule`` bookkeeping the rules force."""


_COMPONENT_DEFINITIONS: Final[dict[str, str]] = {
    "strikeouts": (
        "Strikeouts, each valued at the season's average run value of a strikeout, against the "
        "league rate for the same number of batters."
    ),
    "walks": (
        "Walks, intentional walks and hit batters, each valued at its season average, against "
        "the league rate for the same number of batters."
    ),
    "contact": (
        "Quality of contact: every batted ball valued by the average result of balls hit that "
        "hard and at that angle (Statcast expected wOBA), against the league average for the "
        "same number of batters."
    ),
    "results": (
        "What the batted balls became, less what their contact quality was worth: defense, "
        "ballpark, runner speed and luck."
    ),
    "other": "Catcher's interference and other rare plate appearances.",
    "sequencing": (
        "The same events worth more or less than usual because of the base-out state they came "
        "in: hits bunched together or scattered, double plays, sacrifice flies, runners taking "
        "an extra base."
    ),
    "running": (
        "Stolen bases, caught stealing, pickoffs, wild pitches, passed balls and balks, against "
        "the league average per game."
    ),
}
_COMPONENT_NATURE: Final[dict[str, Nature]] = {
    "strikeouts": "skill",
    "walks": "skill",
    "contact": "skill",
    "results": "mixed",
    "other": "mixed",
    "sequencing": "timing",
    "running": "skill",
}
_HITTER_LABELS: Final[dict[str, str]] = {
    "strikeouts": "strikeouts",
    "walks": "walks",
    "contact": "contact quality",
    "results": "results on contact",
    "other": "Hitters: other plays",
    "sequencing": "Hitters: sequencing",
    "running": "Baserunning",
}
_PITCHING_LABELS: Final[dict[str, str]] = {
    "strikeouts": "strikeouts",
    "walks": "walks",
    "contact": "contact allowed",
    "results": "results on contact",
    "other": "Pitching: other plays",
    "sequencing": "Pitching: stranding runners",
    "running": "Holding runners",
}


def piece_name(side: Literal["hit", "pit"], component: str, phase: Phase | None = None) -> str:
    """Column name of a piece, e.g. ``hit_contact_starter`` or ``pit_sequencing``."""
    return f"{side}_{component}" if phase is None else f"{side}_{component}_{phase}"


def _side_pieces(side: Literal["hit", "pit"]) -> list[Piece]:
    hitters = side == "hit"
    labels = _HITTER_LABELS if hitters else _PITCHING_LABELS
    pieces = []
    for phase in PHASES:
        group = "Hitters" if hitters else phase.capitalize()
        prefix = f"Hitters vs {phase}" if hitters else phase.capitalize()
        who = (
            f"The team's hitters against the opposing {phase}. "
            if hitters
            else f"With the team's {phase} pitching; positive means runs saved. "
        )
        for component in PHASED_COMPONENTS:
            pieces.append(
                Piece(
                    piece_name(side, component, phase),
                    group,
                    f"{prefix}: {labels[component]}",
                    who + _COMPONENT_DEFINITIONS[component],
                    _COMPONENT_NATURE[component],
                )
            )
    who = (
        "The team's hitters. " if hitters else "The team in the field; positive means runs saved. "
    )
    for component in WHOLE_GAME_COMPONENTS:
        pieces.append(
            Piece(
                piece_name(side, component),
                "Hitters" if hitters else "Pitching",
                labels[component],
                who + _COMPONENT_DEFINITIONS[component],
                _COMPONENT_NATURE[component],
            )
        )
    return pieces


PIECES: Final[tuple[Piece, ...]] = (
    *_side_pieces("hit"),
    *_side_pieces("pit"),
    Piece(
        "last_at_bat",
        "Game",
        "Last at-bat rule",
        "The home team bats one inning fewer when it leads after the top of the ninth, and stops "
        "at the winning run in a walk-off. Each half-inning starts with about half a run of "
        "expectation (more in extra innings, which start with a runner on second), so the team "
        "that bats less gives that up. Includes the game-ending play's own sequencing.",
        "rule",
    ),
    Piece(
        "untracked",
        "Game",
        "Untracked runs",
        "Runs in the official score that the pitch data does not show.",
        "rule",
    ),
)
"""Every piece of a game's margin from one team's side, in display order."""
PIECE_NAMES: Final[tuple[str, ...]] = tuple(piece.name for piece in PIECES)
PLAY_PIECES: Final[tuple[str, ...]] = tuple(
    name for name in PIECE_NAMES if name not in STRUCTURAL_PIECES
)
"""The pieces that come from play, i.e. everything a model could hope to anticipate."""


# ---------------------------------------------------------------------------
# The accounting
# ---------------------------------------------------------------------------
def outcome_case_sql() -> SqlText:
    """SQL ``CASE`` mapping ``events`` to an outcome of :data:`OUTCOMES` (``other`` otherwise)."""
    branches = " ".join(
        f"WHEN events IN {sql_in_list(events)} THEN {sql_string_literal(outcome)}"
        for outcome, events in OUTCOMES.items()
    )
    return f"CASE WHEN events IS NULL THEN NULL {branches} ELSE 'other' END"


def _phased_sums_sql() -> SqlText:
    """One ``sum(...) FILTER`` per column of :data:`PHASED_COLUMNS`."""
    expressions = {
        "strikeouts": ("event_value", f"outcome IN {sql_in_list(STRIKEOUT_OUTCOMES)}"),
        "walks": ("event_value", f"outcome IN {sql_in_list(WALK_OUTCOMES)}"),
        "contact": ("contact_value", "contact_bin IS NOT NULL"),
        "results": ("event_value - contact_value", "contact_bin IS NOT NULL"),
    }
    columns = []
    for phase in PHASES:
        for component in PHASED_COMPONENTS:
            value, condition = expressions[component]
            columns.append(
                f"coalesce(sum({value}) FILTER (WHERE {condition} AND phase = '{phase}'), 0) "
                f"AS {component}_{phase}"
            )
    return ",\n               ".join(columns)


def valued_pitches_sql() -> SqlText:
    """The ``WITH`` clause that values every pitch: ``run_expectancy``, ``valued``, ``event_values``."""
    return f"""
        WITH states AS (
            SELECT game_pk, CAST(game_year AS INTEGER) AS season, inning, inning_topbot AS half,
                   at_bat_number, pitch_number, pitcher, {outcome_case_sql()} AS outcome,
                   estimated_woba_using_speedangle AS xwoba, outs_when_up AS outs,
                   (on_1b IS NOT NULL)::INTEGER + 2 * (on_2b IS NOT NULL)::INTEGER
                       + 4 * (on_3b IS NOT NULL)::INTEGER AS bases,
                   bat_score, post_bat_score
            FROM silver.pitches
        ),
        ordered AS (
            SELECT *,
                   lead(outs) OVER half_inning AS next_outs,
                   lead(bases) OVER half_inning AS next_bases,
                   lead(bat_score) OVER half_inning AS next_score,
                   (row_number() OVER half_inning) = 1 AS starts_half,
                   (row_number() OVER (
                       PARTITION BY game_pk, at_bat_number ORDER BY pitch_number
                   )) = 1 AS starts_plate_appearance,
                   max(post_bat_score) OVER (PARTITION BY game_pk, inning, half) AS half_final_score,
                   max(at_bat_number) OVER (PARTITION BY game_pk) AS last_plate_appearance
            FROM states
            WINDOW half_inning AS (
                PARTITION BY game_pk, inning, half ORDER BY at_bat_number, pitch_number
            )
        ),
        run_expectancy AS (
            SELECT season, outs, bases, avg(half_final_score - bat_score) AS expected_runs
            FROM ordered
            WHERE starts_plate_appearance AND inning <= {EXPECTANCY_LAST_INNING}
            GROUP BY season, outs, bases
        ),
        valued AS (
            SELECT o.game_pk, o.season, o.half, o.at_bat_number, o.outcome, o.xwoba, o.starts_half,
                   coalesce(o.next_score, o.post_bat_score) - o.bat_score AS runs_scored,
                   pre.expected_runs AS expectancy_before,
                   coalesce(o.next_score, o.post_bat_score) - o.bat_score
                       + coalesce(post.expected_runs, 0) - pre.expected_runs AS value,
                   (o.half = 'Bot' AND o.at_bat_number = o.last_plate_appearance
                       AND g.home_score > g.away_score) AS ends_game,
                   CASE WHEN o.pitcher = CASE WHEN o.half = 'Top' THEN b."homeSP_ID"
                                              ELSE b."awaySP_ID" END
                        THEN 'starter' ELSE 'bullpen' END AS phase
            FROM ordered o
            JOIN run_expectancy pre
              ON pre.season = o.season AND pre.outs = o.outs AND pre.bases = o.bases
            LEFT JOIN run_expectancy post
              ON post.season = o.season AND post.outs = o.next_outs AND post.bases = o.next_bases
            JOIN silver.games g ON g.game_pk = o.game_pk
            JOIN silver.game_boxscore b ON b.game_pk = o.game_pk
        ),
        event_values AS (
            SELECT season, outcome, avg(value) AS event_value, count(*) AS plate_appearances
            FROM valued
            WHERE outcome IS NOT NULL AND outcome <> 'running' AND NOT ends_game
            GROUP BY season, outcome
        )
    """


def run_expectancy_sql() -> SqlText:
    """Each season's run expectancy by outs and bases (1 = first, 2 = second, 4 = third)."""
    return valued_pitches_sql() + "SELECT * FROM run_expectancy ORDER BY season, outs, bases"


def event_value_sql() -> SqlText:
    """Each season's average value of every outcome: the event values the pieces are built on."""
    return valued_pitches_sql() + "SELECT * FROM event_values ORDER BY season, outcome"


def team_game_sql() -> SqlText:
    """One row per (game, batting side): its runs and the pieces they split into."""
    batted = sql_in_list(BATTED_OUTCOMES)
    return f"""{valued_pitches_sql()},
        plate_appearances AS (
            SELECT v.*, e.event_value,
                   CASE WHEN v.outcome IN {batted} AND v.xwoba IS NOT NULL
                        THEN ntile({CONTACT_BINS}) OVER (
                            PARTITION BY v.season, (v.outcome IN {batted} AND v.xwoba IS NOT NULL)
                            ORDER BY v.xwoba, v.game_pk, v.at_bat_number
                        )
                        WHEN v.outcome IN {batted} THEN 0 END AS contact_bin
            FROM valued v JOIN event_values e ON e.season = v.season AND e.outcome = v.outcome
            WHERE v.outcome IS NOT NULL AND v.outcome <> 'running'
        ),
        expected AS (
            SELECT *,
                   CASE WHEN contact_bin IS NOT NULL
                        THEN avg(event_value) OVER (PARTITION BY season, contact_bin)
                   END AS contact_value
            FROM plate_appearances
        ),
        event_totals AS (
            SELECT game_pk, half,
                   count(*) FILTER (WHERE phase = 'starter') AS pa_starter,
                   count(*) FILTER (WHERE phase = 'bullpen') AS pa_bullpen,
               {_phased_sums_sql()},
                   coalesce(sum(event_value) FILTER (WHERE outcome = 'other'), 0) AS other,
                   coalesce(sum(value - event_value) FILTER (WHERE NOT ends_game), 0) AS sequencing,
                   coalesce(sum(value - event_value) FILTER (WHERE ends_game), 0) AS game_end
            FROM expected GROUP BY game_pk, half
        ),
        pitch_totals AS (
            SELECT game_pk, any_value(season) AS season, half,
                   sum(runs_scored) AS runs,
                   sum(expectancy_before) FILTER (WHERE starts_half) AS start_expectancy,
                   coalesce(
                       sum(value) FILTER (WHERE outcome IS NULL OR outcome = 'running'), 0
                   ) AS running
            FROM valued GROUP BY game_pk, half
        )
        SELECT p.game_pk, p.season, p.half, p.runs, p.start_expectancy, p.running,
               coalesce(e.pa_starter, 0) AS pa_starter, coalesce(e.pa_bullpen, 0) AS pa_bullpen,
               {", ".join(f"coalesce(e.{column}, 0) AS {column}" for column in PHASED_COLUMNS)},
               coalesce(e.other, 0) AS other, coalesce(e.sequencing, 0) AS sequencing,
               coalesce(e.game_end, 0) AS game_end
        FROM pitch_totals p LEFT JOIN event_totals e USING (game_pk, half)
        ORDER BY p.game_pk, p.half
    """


def load_team_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every (game, batting side) with its runs split into pieces; ``half`` is ``Top`` or ``Bot``.

    Raises:
        WinExplainerError: If a side's pieces do not sum to the runs the pitch data shows.
    """
    team_games = connection.execute(team_game_sql()).df()
    explained = team_games[
        ["start_expectancy", "running", "game_end", *PHASED_COLUMNS, "other", "sequencing"]
    ].sum(axis=1)
    worst = float((team_games["runs"] - explained).abs().max())
    if not worst <= IDENTITY_TOLERANCE:
        raise WinExplainerError(f"a side's pieces miss its runs by up to {worst:.6f}")
    return team_games


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every game's teams, starters and final score, in the order played."""
    return connection.execute("""
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date, g.local_date,
               g.home_team, g.away_team, g.home_team_id, g.away_team_id,
               CAST(g.home_score AS INTEGER) AS home_score,
               CAST(g.away_score AS INTEGER) AS away_score,
               b."homeSP_ID" AS home_starter_id, b."awaySP_ID" AS away_starter_id,
               b."homeSP_name" AS home_starter, b."awaySP_name" AS away_starter
        FROM silver.games g JOIN silver.game_boxscore b USING (game_pk)
        ORDER BY g.game_date, g.game_pk
    """).df()


def league_rates(team_games: pd.DataFrame) -> pd.DataFrame:
    """Each season's league average of every batting column, indexed by season.

    The starter and bullpen columns are per batter of that phase, ``other`` is per batter
    overall and ``running`` is per team per game. Sequencing has no rate: its event values
    are the season averages, so it is already measured against the league.
    """
    counts = ["pa_starter", "pa_bullpen"]
    totals = team_games.groupby("season")[[*PHASED_COLUMNS, "other", "running", *counts]].sum()
    rates = pd.DataFrame(index=totals.index)
    for phase in PHASES:
        for component in PHASED_COMPONENTS:
            rates[f"{component}_{phase}"] = totals[f"{component}_{phase}"] / totals[f"pa_{phase}"]
    rates["other"] = totals["other"] / totals[counts].sum(axis=1)
    rates["running"] = totals["running"] / team_games.groupby("season").size()
    return rates


def centred_team_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """Each side's pieces measured against the league, indexed by ``(game_pk, half)``.

    Every column of :func:`league_rates` loses the league average for the batters the side
    had (or, for ``running``, for one game). ``leftover`` is everything subtracted, so a
    side's centred pieces plus its leftover still sum to the uncentred ones.
    """
    centred = team_games.set_index(["game_pk", "half"]).copy()
    rates = league_rates(team_games).loc[centred["season"]].set_index(centred.index)
    leftover = pd.Series(0.0, index=centred.index)
    for phase in PHASES:
        for component in PHASED_COMPONENTS:
            column = f"{component}_{phase}"
            expected = rates[column] * centred[f"pa_{phase}"]
            centred[column] = centred[column] - expected
            leftover += expected
    for column, units in (("other", centred["pa_starter"] + centred["pa_bullpen"]), ("running", 1)):
        expected = rates[column] * units
        centred[column] = centred[column] - expected
        leftover += expected
    centred["leftover"] = leftover
    return centred


def batting_side(centred: pd.DataFrame, half: Literal["Top", "Bot"]) -> pd.DataFrame:
    """One batting side's rows of a ``(game_pk, half)`` frame, indexed by ``game_pk``."""
    return centred[centred.index.get_level_values("half") == half].droplevel("half")


def game_pieces(team_games: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Every game's margin as the 24 :data:`PIECES`, from the home team's side.

    Args:
        team_games: :func:`load_team_games` output.
        games: :func:`load_games` output.

    Returns:
        One row per game with pitch data for both sides, indexed by ``game_pk``: the
        ``games`` columns, ``margin`` (home minus away runs) and one column per piece.
    """
    centred = centred_team_games(team_games)
    home, away = batting_side(centred, "Bot"), batting_side(centred, "Top")
    pieces = games.set_index("game_pk")
    pieces = pieces[pieces.index.isin(home.index) & pieces.index.isin(away.index)].copy()
    home, away = home.loc[pieces.index], away.loc[pieces.index]
    for column in BATTING_COLUMNS:
        pieces[f"hit_{column}"] = home[column]
        pieces[f"pit_{column}"] = -away[column]
    structural = ["start_expectancy", "game_end", "leftover"]
    pieces["last_at_bat"] = home[structural].sum(axis=1) - away[structural].sum(axis=1)
    pieces["untracked"] = (pieces["home_score"] - home["runs"]) - (
        pieces["away_score"] - away["runs"]
    )
    pieces[MARGIN] = pieces["home_score"] - pieces["away_score"]
    return pieces[[*games.columns.drop("game_pk"), MARGIN, *PIECE_NAMES]]


def check_identity(pieces: pd.DataFrame) -> float:
    """The largest gap between a game's margin and the sum of its pieces, in runs.

    Raises:
        WinExplainerError: If it exceeds :data:`IDENTITY_TOLERANCE`.
    """
    worst = float((pieces[MARGIN] - pieces[list(PIECE_NAMES)].sum(axis=1)).abs().max())
    if not worst <= IDENTITY_TOLERANCE:
        raise WinExplainerError(f"pieces miss the margin by up to {worst:.6f} runs")
    return worst


def load_pieces(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """:func:`game_pieces` for the whole warehouse, checked against the official scores."""
    pieces = game_pieces(load_team_games(connection), load_games(connection))
    check_identity(pieces)
    return pieces


# ---------------------------------------------------------------------------
# Explaining a game, and games overall
# ---------------------------------------------------------------------------
def winner_perspective(pieces: pd.DataFrame) -> pd.DataFrame:
    """The pieces of every decided game from the winner's side (so each row sums to > 0).

    For a home win they are unchanged. For an away win every piece changes sign and hitters
    swap with pitching: the away hitters' strikeouts are the home pitchers' with the sign
    turned.
    """
    decided = pieces[pieces[MARGIN] != 0]
    home_won = (decided[MARGIN] > 0).to_numpy()[:, None]
    values = decided[list(PIECE_NAMES)]
    swapped = pd.DataFrame(index=decided.index, columns=list(PIECE_NAMES), dtype=float)
    for name in PIECE_NAMES:
        if name.startswith("hit_"):
            swapped[name] = -values["pit_" + name.removeprefix("hit_")]
        elif name.startswith("pit_"):
            swapped[name] = -values["hit_" + name.removeprefix("pit_")]
        else:
            swapped[name] = -values[name]
    return pd.DataFrame(
        np.where(home_won, values.to_numpy(float), swapped.to_numpy(float)),
        index=decided.index,
        columns=list(PIECE_NAMES),
    )


class Reason(NamedTuple):
    """One line of a game's explanation: a piece and the runs it was worth to the winner."""

    name: str
    label: str
    runs: float


EVERYTHING_ELSE: Final[str] = "everything_else"
_LABELS: Final[dict[str, str]] = {piece.name: piece.label for piece in PIECES}


def top_reasons(values: Mapping[str, float], count: int) -> list[Reason]:
    """The ``count`` largest pieces by size, then everything else as one line.

    Args:
        values: One game's pieces from the winner's side (a :func:`winner_perspective` row).
        count: How many pieces to name.

    Returns:
        The named pieces, largest first, and a final ``everything_else`` line when other
        pieces remain. The runs always sum to the winning margin.

    Raises:
        ValueError: If ``count`` is not positive.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    ordered = sorted(PIECE_NAMES, key=lambda name: -abs(float(values[name])))
    reasons = [Reason(name, _LABELS[name], float(values[name])) for name in ordered[:count]]
    if len(ordered) > count:
        rest = float(sum(float(values[name]) for name in ordered[count:]))
        reasons.append(Reason(EVERYTHING_ELSE, "Everything else", rest))
    return reasons


def importance(pieces: pd.DataFrame) -> pd.DataFrame:
    """How much each piece decides games.

    Returns:
        One row per piece: ``variance_share`` (its covariance with the margin over the
        margin's variance; the shares sum to 1 because the pieces sum to the margin),
        ``mean_absolute_runs`` and ``top_reason_share`` (how often it is the winner's largest
        piece).
    """
    values = pieces[list(PIECE_NAMES)]
    margin = pieces[MARGIN].astype(float)
    centred = values - values.mean()
    covariance = centred.mul(margin - margin.mean(), axis=0).sum() / (len(pieces) - 1)
    winners = winner_perspective(pieces)
    top = winners.idxmax(axis=1).value_counts(normalize=True)
    return pd.DataFrame(
        {
            "variance_share": covariance / float(np.var(margin.to_numpy(float), ddof=1)),
            "mean_absolute_runs": values.abs().mean(),
            "top_reason_share": top.reindex(list(PIECE_NAMES)).fillna(0.0),
        }
    )


# ---------------------------------------------------------------------------
# What the pieces' own past says about the next game (a screen, not a feature build)
# ---------------------------------------------------------------------------
class HistoryWindows(BaseModel):
    """How far back each lag-1 history looks."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    team_games: int = 30
    """A team's previous games, within the season."""
    team_minimum: int = 10
    starter_starts: int = 10
    """A starter's previous starts, across seasons."""
    starter_minimum: int = 3


WINDOWS: Final[HistoryWindows] = HistoryWindows()


def team_sides(team_games: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, one per team, in the order played.

    Each row carries the team's hitting pieces (``off_*``) and what it prevented in the field
    (``def_*``, the opponent's hitting pieces with the sign turned), with the batters behind
    each, and the team's own starter.
    """
    centred = centred_team_games(team_games)
    sides = []
    halves: tuple[tuple[bool, Literal["Top", "Bot"], Literal["Top", "Bot"]], ...] = (
        (True, "Bot", "Top"),
        (False, "Top", "Bot"),
    )
    for is_home, batting, fielding in halves:
        own, opponent = batting_side(centred, batting), batting_side(centred, fielding)
        prefix = "home" if is_home else "away"
        side = games.set_index("game_pk")[["season", "game_date"]].copy()
        side = side[side.index.isin(own.index) & side.index.isin(opponent.index)]
        side["team_id"] = games.set_index("game_pk")[f"{prefix}_team_id"]
        side["starter_id"] = games.set_index("game_pk")[f"{prefix}_starter_id"]
        side["is_home"] = is_home
        own, opponent = own.loc[side.index], opponent.loc[side.index]
        for column in BATTING_COLUMNS:
            side[f"off_{column}"] = own[column]
            side[f"def_{column}"] = -opponent[column]
        for phase in PHASES:
            side[f"off_pa_{phase}"] = own[f"pa_{phase}"]
            side[f"def_pa_{phase}"] = opponent[f"pa_{phase}"]
        side["off_pa"] = own["pa_starter"] + own["pa_bullpen"]
        side["def_pa"] = opponent["pa_starter"] + opponent["pa_bullpen"]
        sides.append(side.reset_index())
    return (
        pd.concat(sides, ignore_index=True)
        .sort_values(["game_date", "game_pk", "is_home"])
        .reset_index(drop=True)
    )


def lagged_rate(
    frame: pd.DataFrame,
    group: Sequence[str],
    numerator: str,
    denominator: str | None,
    window: int,
    minimum: int,
) -> pd.Series[float]:
    """A rate over each row's previous ``window`` rows of its group, never the row itself.

    Args:
        frame: Rows in the order played.
        group: Columns naming the entity (and season) whose rows form one history.
        numerator: Column summed over the previous rows.
        denominator: Column the sum is divided by; ``None`` for a plain mean.
        window: Rows looked back.
        minimum: Previous rows needed before a value is given.

    Returns:
        The lagged rate, aligned to ``frame``; missing until ``minimum`` earlier rows exist.
    """

    def previous_sum(column: str) -> pd.Series[float]:
        shifted = frame.groupby(list(group))[column].shift(1)
        rolled: pd.Series[float] = (
            shifted.groupby([frame[key] for key in group])
            .rolling(window, min_periods=minimum)
            .sum()
            .reset_index(level=list(range(len(group))), drop=True)
        )
        return rolled.reindex(frame.index)

    if denominator is None:
        counted = frame.groupby(list(group))[numerator].shift(1).notna().astype(float)
        seen = (
            counted.groupby([frame[key] for key in group])
            .rolling(window, min_periods=1)
            .sum()
            .reset_index(level=list(range(len(group))), drop=True)
            .reindex(frame.index)
        )
        return previous_sum(numerator) / seen
    total = previous_sum(denominator)
    return previous_sum(numerator) / total.where(total > 0)


def history_columns() -> list[str]:
    """The per-team history names, before the ``home_`` / ``away_`` prefix."""
    team = [f"{role}_{column}" for role in ("off", "def") for column in BATTING_COLUMNS]
    return [*team, *(f"sp_{component}" for component in PHASED_COMPONENTS)]


def history_features(
    team_games: pd.DataFrame, games: pd.DataFrame, windows: HistoryWindows = WINDOWS
) -> pd.DataFrame:
    """Each game's lag-1 histories of the pieces, for both teams, indexed by ``game_pk``.

    A team's hitting and fielding pieces are rates per batter over its previous games of the
    season (sequencing and running per game); a starter's are rates per batter over his own
    previous starts. Every value stops at the previous game.
    """
    sides = team_sides(team_games, games)
    team = ["team_id", "season"]
    histories = sides[["game_pk", "is_home"]].copy()
    for role in ("off", "def"):
        for phase in PHASES:
            for component in PHASED_COMPONENTS:
                column = f"{role}_{component}_{phase}"
                histories[column] = lagged_rate(
                    sides, team, column, f"{role}_pa_{phase}",
                    windows.team_games, windows.team_minimum,
                )  # fmt: skip
        histories[f"{role}_other"] = lagged_rate(
            sides, team, f"{role}_other", f"{role}_pa", windows.team_games, windows.team_minimum
        )
        for component in ("sequencing", "running"):
            histories[f"{role}_{component}"] = lagged_rate(
                sides, team, f"{role}_{component}", None, windows.team_games, windows.team_minimum
            )
    for component in PHASED_COMPONENTS:
        histories[f"sp_{component}"] = lagged_rate(
            sides, ["starter_id"], f"def_{component}_starter", "def_pa_starter",
            windows.starter_starts, windows.starter_minimum,
        )  # fmt: skip
    names = history_columns()
    home = histories[histories["is_home"]].set_index("game_pk")[names].add_prefix("home_")
    away = histories[~histories["is_home"]].set_index("game_pk")[names].add_prefix("away_")
    return home.join(away)


RIDGE_STRENGTHS: Final[tuple[float, ...]] = tuple(float(v) for v in np.logspace(0, 5, 11))


def walk_forward_ridge(
    features: pd.DataFrame, targets: pd.DataFrame, seasons: pd.Series[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict every target season by season from earlier seasons only.

    Missing inputs take the training seasons' medians. The ridge strength is chosen per target
    inside the training seasons.

    Returns:
        ``(predictions, reference)``, shaped like ``targets``: the out-of-sample predictions
        and the training seasons' mean of each target (the no-skill prediction). Both are
        missing for the first season, which has nothing earlier to train on.
    """
    predictions = pd.DataFrame(np.nan, index=targets.index, columns=targets.columns)
    reference = predictions.copy()
    for test_season in sorted(seasons.unique())[1:]:
        train, test = (seasons < test_season).to_numpy(), (seasons == test_season).to_numpy()
        medians = features[train].median()
        model = make_pipeline(
            StandardScaler(), RidgeCV(alphas=RIDGE_STRENGTHS, alpha_per_target=True)
        )
        model.fit(features[train].fillna(medians).fillna(0.0), targets[train])
        predicted = model.predict(features[test].fillna(medians).fillna(0.0))
        # one target comes back flat; keep one column per target
        predictions.loc[test] = np.asarray(predicted).reshape(int(test.sum()), -1)
        reference.loc[test] = np.tile(targets[train].mean().to_numpy(), (int(test.sum()), 1))
    return predictions, reference


def out_of_sample_r2(
    targets: pd.DataFrame, predictions: pd.DataFrame, reference: pd.DataFrame
) -> pd.Series[float]:
    """Share of each target's out-of-sample variation the predictions explain.

    ``1 - sum((y - prediction)^2) / sum((y - reference)^2)`` over the predicted rows; negative
    when the predictions do worse than the training mean.
    """
    scored = predictions.notna().all(axis=1)
    errors = ((targets[scored] - predictions[scored]) ** 2).sum()
    total = ((targets[scored] - reference[scored]) ** 2).sum()
    result: pd.Series[float] = 1 - errors / total
    return result


def day_bootstrap(
    numerators: pd.DataFrame,
    denominators: pd.DataFrame,
    dates: pd.Series[pd.Timestamp],
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """``sum(numerators) / sum(denominators)`` per column, with a 95% interval.

    The interval resamples calendar days with replacement, since a day's games share
    conditions.

    Returns:
        One row per column: ``value``, ``ci_low`` and ``ci_high``.
    """
    days = pd.to_datetime(dates).dt.normalize().to_numpy()
    daily_numerators = numerators.groupby(days).sum().to_numpy(float)
    daily_denominators = denominators.groupby(days).sum().to_numpy(float)
    day_count = len(daily_numerators)
    counts = (
        np.random.default_rng(seed)
        .multinomial(day_count, np.full(day_count, 1 / day_count), size=resamples)
        .astype(float)
    )
    draws = (counts @ daily_numerators) / (counts @ daily_denominators)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {
            "value": daily_numerators.sum(axis=0) / daily_denominators.sum(axis=0),
            "ci_low": low,
            "ci_high": high,
        },
        index=numerators.columns,
    )


def paired_gain(
    targets: pd.DataFrame,
    base: pd.DataFrame,
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    dates: pd.Series[pd.Timestamp],
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """The gain in out-of-sample R² from ``base`` to ``candidate`` on the rows both predict.

    Returns:
        One row per target: ``value`` (candidate R² minus base R²), ``ci_low``, ``ci_high``.
    """
    scored = (base.notna().all(axis=1) & candidate.notna().all(axis=1)).to_numpy()
    improvement = ((targets - base) ** 2 - (targets - candidate) ** 2)[scored]
    total = ((targets - reference) ** 2)[scored]
    return day_bootstrap(improvement, total, dates[scored], resamples, seed)


def margin_share(
    predictions: pd.DataFrame,
    reference: pd.DataFrame,
    margin: pd.Series[float],
    margin_reference: pd.Series[float],
) -> pd.Series[float]:
    """How much of the margin's out-of-sample variation each prediction moves with.

    ``sum((prediction - reference) * (margin - its reference)) / sum((margin - its
    reference)^2)``. Applied to a piece's prediction it is the part of the margin a model
    anticipates through that piece; over pieces that sum to the margin, the shares add up to
    the share the summed predictions anticipate.
    """
    scored = predictions.notna().all(axis=1)
    surprise = (margin - margin_reference)[scored]
    moved = (predictions - reference)[scored].mul(surprise, axis=0).sum()
    result: pd.Series[float] = moved / float((surprise**2).sum())
    return result


def margin_share_gain(
    base: pd.DataFrame,
    candidate: pd.DataFrame,
    margin: pd.Series[float],
    margin_reference: pd.Series[float],
    dates: pd.Series[pd.Timestamp],
    resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """The gain in :func:`margin_share` from ``base`` to ``candidate``, with a 95% interval.

    Returns:
        One row per column: ``value``, ``ci_low`` and ``ci_high``.
    """
    scored = (base.notna().all(axis=1) & candidate.notna().all(axis=1)).to_numpy()
    surprise = (margin - margin_reference)[scored]
    moved = (candidate - base)[scored].mul(surprise, axis=0)
    total = pd.DataFrame(
        np.repeat((surprise**2).to_numpy(float)[:, None], moved.shape[1], axis=1),
        index=moved.index,
        columns=moved.columns,
    )
    return day_bootstrap(moved, total, dates[scored], resamples, seed)


def surprise_shares(pieces: pd.DataFrame, probability: pd.Series[float]) -> pd.DataFrame:
    """How much of what a model did not see coming each piece accounts for.

    The margin is regressed on the log-odds of the model's home-win probability; what is left
    over is the surprise. A piece's share is its covariance with the surprise over the
    surprise's variance, and because the pieces sum to the margin the shares sum to 1.

    Args:
        pieces: :func:`game_pieces` output.
        probability: A model's pre-game home-win probability, indexed by ``game_pk``.

    Returns:
        One row per piece, over the games that have a probability: ``surprise_share`` and,
        for comparison on the same games, ``variance_share``.
    """
    known = pieces.index.intersection(probability.dropna().index)
    values = pieces.loc[known, list(PIECE_NAMES)].astype(float)
    margin = pieces.loc[known, MARGIN].to_numpy(float)
    clipped = probability.loc[known].clip(1e-6, 1 - 1e-6).to_numpy(float)
    log_odds = np.log(clipped / (1 - clipped))
    spread = log_odds - log_odds.mean()
    # a model that gives every game the same probability explains nothing: slope 0
    slope = float(spread @ (margin - margin.mean()) / (spread @ spread)) if spread.any() else 0.0
    surprise = (margin - margin.mean()) - slope * spread
    centred = (values - values.mean()).to_numpy(float)
    return pd.DataFrame(
        {
            "surprise_share": centred.T
            @ (surprise - surprise.mean())
            / float(((surprise - surprise.mean()) ** 2).sum()),
            "variance_share": centred.T
            @ (margin - margin.mean())
            / float(((margin - margin.mean()) ** 2).sum()),
        },
        index=list(PIECE_NAMES),
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def format_game(pieces: pd.DataFrame, game_pk: int, count: int) -> str:
    """A game's score and its top reasons, as text.

    Raises:
        WinExplainerError: If the game is unknown or ended level.
    """
    if game_pk not in pieces.index:
        raise WinExplainerError(f"no pitch data for game {game_pk}")
    game = pieces.loc[game_pk]
    if game[MARGIN] == 0:
        raise WinExplainerError(f"game {game_pk} ended level")
    winner = "home" if game[MARGIN] > 0 else "away"
    lines = [
        f"{game['away_team']} {game['away_score']} at {game['home_team']} {game['home_score']} "
        f"({str(game['local_date'])[:10]}): the {winner} team won by "
        f"{abs(int(game[MARGIN]))}"
    ]
    for reason in top_reasons(winner_perspective(pieces.loc[[game_pk]]).iloc[0].to_dict(), count):
        lines.append(f"  {reason.runs:+6.2f}  {reason.label}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print one game's run margin in pieces, or a summary over every game.

    ``--game`` picks the game, ``--top`` the number of pieces shown, ``--summary`` the
    all-games view.
    """
    parser = argparse.ArgumentParser(description="Why a team won: the run margin in pieces")
    parser.add_argument("--game", type=int, help="explain this game_pk")
    parser.add_argument("--top", type=int, default=5, help="pieces to name (default 5)")
    parser.add_argument("--summary", action="store_true", help="what decides games overall")
    arguments = parser.parse_args(argv)
    if arguments.game is None and not arguments.summary:
        parser.error("nothing to do: pass --game or --summary")
    with connect(read_only=True) as connection:
        pieces = load_pieces(connection)
    if arguments.game is not None:
        print(format_game(pieces, arguments.game, arguments.top))
    if arguments.summary:
        table = importance(pieces).sort_values("variance_share", ascending=False)
        table.insert(0, "piece", [_LABELS[name] for name in table.index])
        print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
