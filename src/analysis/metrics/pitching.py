"""Pitching metrics from pitch-level Statcast data, for any grouping.

In plain words: works out pitching statistics, such as strikeout rate, from individual pitches.

Rates allowed (AVG, wOBA, xwOBA, K%, BB%, whiff, hard-hit ...) are the hitting and discipline
functions grouped by ``pitcher``; this module adds what needs innings and runs:

* **Outs and innings** come from the out count Statcast shows on the next pitch, so outs on the
  bases (caught stealing, pickoffs) count; they are credited to the pitcher of the pitch before
  the out. Innings are still labelled ``estimated`` (no official box score behind them).
* **Runs allowed** are all runs (earned and unearned), from the batting team's score on the next
  pitch of the half inning. Earned runs, and so ERA, are not in the pitch
  data (see :func:`earned_run_average`).
* **Context columns** (starter or reliever, times through the order, pitch count, runners) are
  added once by :func:`add_pitching_context` and then used as ``by`` columns like any other.

Call :func:`add_pitching_context` on **every pitch of the games** (load with
``PitchQuery(whole_games=True)``) and filter to the pitchers afterwards: outs and runs come
from the next pitch and the plate appearance's first pitch, which a pitcher filter would drop.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd

from src.analysis.analytics_schemas import (
    Column,
    DataUnavailableError,
    MetricInfo,
    metric_table,
    require_columns,
)
from src.analysis.metrics.hitting import group_counts
from src.analysis.metrics.pitch_flags import FLAG_COLUMNS, VALUE_COLUMNS
from src.core.functions import safe_ratio
from src.players.player_features import LEAGUE_SEASON_CONSTANTS

OUTS_BY_EVENT: Final[dict[str, int]] = {
    "field_out": 1,
    "strikeout": 1,
    "force_out": 1,
    "sac_fly": 1,
    "sac_bunt": 1,
    "fielders_choice_out": 1,
    "grounded_into_double_play": 2,
    "double_play": 2,
    "strikeout_double_play": 2,
    "sac_fly_double_play": 2,
    "sac_bunt_double_play": 2,
    "triple_play": 3,
}
"""Outs recorded by a plate appearance's final event. A ``fielders_choice`` is an out only when
Statcast says ``fielders_choice_out``; ``field_error`` and ``catcher_interf`` record none."""
REGULATION_INNINGS: Final[int] = 9
"""A game whose last half inning is earlier than this ended early (rain, or a 7-inning game)."""
PITCH_COUNT_BUCKETS: Final[tuple[int, ...]] = (25, 50, 75, 100)
"""Upper edges of the pitch-count buckets: 1-25, 26-50, 51-75, 76-100 and 101+."""
_CONTEXT_INPUTS: Final[tuple[str, ...]] = (
    "game_pk", "at_bat_number", "pitch_number", "pitcher", "events", "inning", "inning_topbot",
    "outs_when_up", "fld_score", "post_fld_score",
    "bat_score", "post_bat_score", "n_thruorder_pitcher", "on_1b", "on_2b", "on_3b",
)  # fmt: skip


def _bucket_label(index: int) -> str:
    if index == 0:
        return f"1-{PITCH_COUNT_BUCKETS[0]}"
    if index == len(PITCH_COUNT_BUCKETS):
        return f"{PITCH_COUNT_BUCKETS[-1] + 1}+"
    return f"{PITCH_COUNT_BUCKETS[index - 1] + 1}-{PITCH_COUNT_BUCKETS[index]}"


def _outs_after_each_pitch(frame: pd.DataFrame) -> Column:
    """Outs made between each pitch and the next one of its half inning.

    The out count Statcast shows on the next pitch includes outs on the bases during a plate
    appearance (caught stealing, pickoffs), which the plate appearance's own outcome does not. A
    half inning's last pitch records the outs left to three: a single can still end the inning
    with a runner thrown out, and a play can end it with no plate-appearance event at all. The one
    exception is the game's last half inning when the inning did not reach three outs: a walk-off
    (the home team went ahead in the bottom half) or a game ended before the ninth inning (rain,
    the 7-inning doubleheaders of 2021). There the play's own outs count, which is exact except
    where the batter is safe on an error on a sacrifice bunt or a strikeout, a case the pitch data
    does not flag (31 of 48,590 team-games in 2016-2026; see the README).
    """
    half = frame.groupby(["game_pk", "inning", "inning_topbot"], sort=False)
    next_outs = half["outs_when_up"].shift(-1)
    event_outs = frame["events"].map(OUTS_BY_EVENT).fillna(0)
    rank = frame["inning"] * 2 + (frame["inning_topbot"] == "Bot")
    in_last_half = rank == rank.groupby(frame["game_pk"]).transform("max")
    after_bat = frame["post_bat_score"].fillna(frame["bat_score"])
    after_field = frame["post_fld_score"].fillna(frame["fld_score"])
    walk_off = (frame["inning_topbot"] == "Bot") & (after_bat > after_field)
    called_early = frame["inning"] < REGULATION_INNINGS
    unfinished = in_last_half & (walk_off | called_early)
    to_three = (3 - frame["outs_when_up"]).where(~unfinished, event_outs)
    gained = (next_outs - frame["outs_when_up"]).where(next_outs.notna(), to_three)
    return gained.fillna(0).clip(lower=0).astype("int64")


def _runs_after_each_pitch(frame: pd.DataFrame) -> Column:
    """Runs scored between each pitch and the next one of its half inning (all runs).

    The batting team's score on the next pitch, minus its score now. A half inning's last pitch
    takes the larger of its own score after the pitch and the team's score at the start of its
    next half inning: on a few plays that end an inning, Statcast posts a run that scored on
    the play only on the following half inning's first pitch. A run on a wild pitch or a steal
    of home belongs to the pitcher of the pitch before it, wherever in the plate appearance it
    happens.
    """
    half = frame.groupby(["game_pk", "inning", "inning_topbot"], sort=False)
    next_score = half["bat_score"].shift(-1)
    starts = half["bat_score"].first().rename("start").reset_index()
    starts["next_start"] = starts.groupby(["game_pk", "inning_topbot"])["start"].shift(-1)
    frame_keys = frame[["game_pk", "inning", "inning_topbot"]]
    next_start = frame_keys.merge(starts, on=["game_pk", "inning", "inning_topbot"], how="left")[
        "next_start"
    ]
    next_start.index = frame.index
    own = frame["post_bat_score"].fillna(frame["bat_score"])
    after = np.maximum(own, next_start.fillna(own))
    gained = (next_score - frame["bat_score"]).where(next_score.notna(), after - frame["bat_score"])
    return gained.fillna(0).clip(lower=0).astype("int64")


def incomplete_games(pitches: pd.DataFrame) -> list[int]:
    """Games whose posted score is tied at the last pitch in the data.

    No regular-season game ends tied, so Statcast is missing the closing plate appearance of such a
    game (6 games in 2016-2026). Its last inning's outs and runs are short; exclude it from innings
    and runs. Needs every pitch of the games (``PitchQuery(whole_games=True)``).
    """
    require_columns(
        pitches,
        ["game_pk", "at_bat_number", "pitch_number", "post_home_score", "post_away_score"],
        "incomplete_games",
    )
    order = pitches.sort_values(["game_pk", "at_bat_number", "pitch_number"], kind="stable")
    last = order.groupby("game_pk").tail(1)
    tied = last["post_home_score"] == last["post_away_score"]
    return sorted(int(game) for game in last.loc[tied, "game_pk"])


def add_pitching_context(pitches: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``pitches`` (in play order) with the columns pitching splits and rates use.

    Adds ``outs`` and ``runs_allowed`` (made after each pitch, before the next),
    ``role`` (``SP`` for the pitcher who threw his team's first pitch of the game, else ``RP``),
    ``times_through_order`` (Statcast's count, 1-4+), ``pitch_in_game`` and ``pitch_count_bucket``,
    ``runners`` (``empty`` / ``on`` before the pitch), ``risp`` (a runner on second or third),
    and ``pitching_home`` (1 when the pitcher is the home team's: the visitors bat in the top half).

    Raises:
        MissingColumnsError: A needed column is absent.
    """
    require_columns(pitches, _CONTEXT_INPUTS, "add_pitching_context")
    frame = pitches.copy()
    frame["outs"] = _outs_after_each_pitch(frame)
    frame["runs_allowed"] = _runs_after_each_pitch(frame)

    side = frame["inning_topbot"]
    first_pitch = frame.groupby(["game_pk", side])["at_bat_number"].transform("min")
    first_row = frame["at_bat_number"] == first_pitch
    starter = frame["pitcher"].where(first_row).groupby([frame["game_pk"], side]).transform("first")
    frame["role"] = np.where(frame["pitcher"] == starter, "SP", "RP")
    frame["times_through_order"] = frame["n_thruorder_pitcher"].clip(upper=4)
    frame["pitch_in_game"] = frame.groupby(["game_pk", "pitcher"]).cumcount() + 1
    edges = [0, *PITCH_COUNT_BUCKETS, np.inf]
    labels = [_bucket_label(i) for i in range(len(edges) - 1)]
    frame["pitch_count_bucket"] = pd.cut(frame["pitch_in_game"], edges, labels=labels).astype(str)
    frame["risp"] = (frame["on_2b"].notna() | frame["on_3b"].notna()).astype("int64")
    frame["runners"] = np.where(
        frame["on_1b"].notna() | frame["on_2b"].notna() | frame["on_3b"].notna(), "on", "empty"
    )
    frame["pitching_home"] = (side == "Top").astype("int64")
    return frame


def group_pitching_counts(flagged: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """:func:`group_counts` including the pitching counts ``outs`` and ``runs_allowed``."""
    require_columns(flagged, ["outs", "runs_allowed"], "group_pitching_counts")
    return group_counts(flagged, by)


def _by_season(counts: pd.DataFrame, value: float | Mapping[int, float], what: str) -> Column:
    """A number for every row, or each row's ``game_year`` looked up in a ``{season: number}`` mapping."""
    if isinstance(value, float | int):
        return pd.Series(float(value), index=counts.index)
    require_columns(counts, ["game_year"], f"{what} by season")
    mapped = counts["game_year"].map(dict(value)).astype("float64")
    if mapped.isna().any():
        missing = sorted(set(counts.loc[mapped.isna(), "game_year"]))
        raise ValueError(f"no {what} for seasons {missing}")
    return mapped


def fip_constant_for(counts: pd.DataFrame, constant: float | Mapping[int, float] | None) -> Column:
    """The FIP constant of each row (``None``: the project's per-season constants)."""
    table = (
        constant
        if constant is not None
        else {season: values.fip_constant for season, values in LEAGUE_SEASON_CONSTANTS.items()}
    )
    return _by_season(counts, table, "FIP constant")


def league_hr_per_fly_ball(league_counts: pd.DataFrame) -> float | dict[int, float]:
    """Home runs per fly ball (fly balls + pop-ups) in ``league_counts``, the rate xFIP needs.

    Pass every pitcher's counts (:func:`group_pitching_counts` over the whole league). With a
    ``game_year`` column the result is one rate per season, otherwise a single rate. It is computed
    here, from the same ball-type labels the pitcher's fly balls use, because the rate depends on
    how fly balls are counted (about 0.13-0.17 with Statcast's labels; FanGraphs' own count differs).
    """
    require_columns(league_counts, ["home_run", "fb", "pu"], "league_hr_per_fly_ball")
    if "game_year" in league_counts.columns:
        by_season = league_counts.groupby("game_year")[["home_run", "fb", "pu"]].sum()
        rate = by_season["home_run"] / (by_season["fb"] + by_season["pu"])
        return {int(str(year)): float(value) for year, value in rate.items()}
    totals = league_counts[["home_run", "fb", "pu"]].sum()
    return float(totals["home_run"] / (totals["fb"] + totals["pu"]))


def pitching_rates(
    counts: pd.DataFrame,
    fip_constant: float | Mapping[int, float] | None = None,
    league_hr_fb: float | Mapping[int, float] | None = None,
) -> pd.DataFrame:
    """Innings-based pitching rates from ``counts`` (:func:`group_pitching_counts`).

    Args:
        counts: Summed flags with ``outs`` and ``runs_allowed``.
        fip_constant: FIP's constant: one number, a ``{season: constant}`` mapping (the rows then
            need ``game_year``), or ``None`` for the project's per-season constants.
        league_hr_fb: The league's home runs per fly ball for xFIP, one number or a per-season
            mapping, from :func:`league_hr_per_fly_ball`. Without it the ``xfip`` column is left out.

    Returns:
        The key columns, ``ip`` (true decimal innings), counts, ``k_pct``, ``bb_pct``, ``k_bb_ratio``,
        ``k9``, ``bb9``, ``hr9``, ``h9``, ``whip``, ``ra9``, ``lob_pct``, ``fip`` and, when
        ``league_hr_fb`` is given, ``xfip``. A rate with no innings or batters is NaN.
        FIP counts every walk, intentional ones too: that is the convention behind the project's
        constants, which reproduce league ERA from Retrosheet's totals to within 0.011 (2016-2025).
    """
    require_columns(counts, ["outs", "runs_allowed", "pa", "hit", "home_run"], "pitching_rates")
    c = counts
    keys = [
        col
        for col in c.columns
        if col not in {*FLAG_COLUMNS, *VALUE_COLUMNS, "outs", "runs_allowed"}
    ]
    out = c[keys].copy()
    innings = c["outs"] / 3
    walks = c["ubb"] + c["ibb"]
    out["ip"], out["batters_faced"], out["runs_allowed"] = innings, c["pa"], c["runs_allowed"]
    out["hits"], out["home_runs"], out["walks"] = c["hit"], c["home_run"], walks
    out["strikeouts"] = c["strikeout"]
    out["k_pct"] = safe_ratio(c["strikeout"], c["pa"])
    out["bb_pct"] = safe_ratio(walks, c["pa"])
    out["k_bb_ratio"] = safe_ratio(c["strikeout"], walks)
    out["k9"] = safe_ratio(c["strikeout"], innings) * 9
    out["bb9"] = safe_ratio(walks, innings) * 9
    out["hr9"] = safe_ratio(c["home_run"], innings) * 9
    out["h9"] = safe_ratio(c["hit"], innings) * 9
    out["whip"] = safe_ratio(walks + c["hit"], innings)
    out["ra9"] = safe_ratio(c["runs_allowed"], innings) * 9
    on_base = c["hit"] + walks + c["hbp"]
    out["lob_pct"] = safe_ratio(on_base - c["runs_allowed"], on_base - 1.4 * c["home_run"])
    constant = fip_constant_for(c, fip_constant)
    walks_hbp = walks + c["hbp"]
    out["fip"] = (
        safe_ratio(13 * c["home_run"] + 3 * walks_hbp - 2 * c["strikeout"], innings) + constant
    )
    if league_hr_fb is not None:
        fly_balls = (c["fb"] + c["pu"]) * _by_season(c, league_hr_fb, "league HR/FB")
        out["xfip"] = (
            safe_ratio(13 * fly_balls + 3 * walks_hbp - 2 * c["strikeout"], innings) + constant
        )
    return out


def earned_run_average(*_: object, **__: object) -> Column:
    """ERA is not computable from pitch data.

    Raises:
        DataUnavailableError: Always; earned runs need the official scorer's decisions.
    """
    raise DataUnavailableError(
        "ERA needs earned runs, which the pitch data does not hold (it has all runs: use ra9). "
        "A starter's earned runs are in bronze.mlb_boxscore (homeSP_ER / awaySP_ER); relievers' "
        "need the MLB Stats API player box scores, which are not loaded."
    )


def siera(*_: object, **__: object) -> Column:
    """SIERA is not implemented.

    Raises:
        DataUnavailableError: Always; the published coefficients and the sign rule of the squared
            net-ground-ball term could not be confirmed from a primary source.
    """
    raise DataUnavailableError(
        "SIERA is not built: FanGraphs links to Matt Swartz's article for the formula and the "
        "coefficients (and the sign rule of the squared net-ground-ball term) could not be "
        "confirmed from it. Add it once the primary source is read."
    )


def game_log_volatility(game_rates: pd.DataFrame, column: str, by: Sequence[str]) -> pd.DataFrame:
    """Mean, standard deviation and coefficient of variation of a per-game ``column`` per pitcher.

    Args:
        game_rates: One row per pitcher-game (rates from :func:`pitching_rates` grouped by pitcher
            and ``game_pk``).
        column: The per-game rate whose consistency is measured.
        by: The group (normally ``["pitcher"]``).
    """
    require_columns(game_rates, [column, *by], "game_log_volatility")
    grouped = game_rates.groupby(list(by), dropna=False)[column]
    out = grouped.agg(games="count", mean="mean", sd="std").reset_index()
    out["cv"] = safe_ratio(out["sd"], out["mean"].abs())
    return out


PITCHING_METRICS: Final[tuple[MetricInfo, ...]] = metric_table(
    [
        ("ip", "IP", "estimated", "Outs between pitches / 3, from Statcast's out count."),
        ("k_pct", "K%", "official", "Strikeouts per batter faced."),
        ("bb_pct", "BB%", "official", "Walks (incl. intentional) per batter faced."),
        ("k9", "K/9", "estimated", "Strikeouts per nine innings (innings estimated)."),
        ("whip", "WHIP", "estimated", "(BB + H) / IP (innings estimated)."),
        ("ra9", "RA9", "estimated", "All runs (earned and unearned) per nine innings."),
        ("lob_pct", "LOB%", "estimated", "(H + BB + HBP - R) / (H + BB + HBP - 1.4 HR), all runs."),
        (
            "fip", "FIP", "independent",
            "(13 HR + 3 (BB + HBP) - 2 K) / IP + the season's constant; all walks, as the constant is derived.",
        ),
        (
            "xfip", "xFIP", "estimated",
            "FIP with home runs replaced by (fly balls + pop-ups) x the league HR/FB computed from the same "
            "labels; FanGraphs' own fly-ball count is not reproduced.",
        ),
    ]
)  # fmt: skip
"""Labels for the innings-based metrics (ERA, xERA and SIERA are not built: see their functions)."""
