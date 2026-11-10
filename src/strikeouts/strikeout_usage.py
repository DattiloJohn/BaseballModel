"""Starter usage, workload and health inputs of the strikeout model (the ``usage`` group).

Items 21-29 of the research list "100 potential datapoints" (section 2), built only from data
already in the warehouse: every appearance in ``gold.pitcher_appearance`` (starts and relief, with
pitches and batters faced from Statcast) and birth dates from ``bronze.chadwick_register``.

* **Recent pitches** (item 21): ``pitches_7d`` and ``pitches_14d``, the pitches he threw in every
  appearance dated within the 7 and 14 days before this game.
* **Season workload against his high** (item 22): ``season_batters`` (batters faced this season so
  far, all appearances) and ``season_batters_vs_high`` (that over his most batters faced in an
  earlier season). Batters faced stand in for innings, which the warehouse has for starts only.
* **Layoff** (item 23, a proxy: the warehouse has no injured-list transactions):
  ``days_since_last_appearance`` (any role) and ``starts_since_layoff``, the starts since he came
  back from a gap of at least :attr:`UsageSettings.layoff_days` between two appearances of the
  same season (0 on the start that ends the gap; missing when he had no such gap this season).
* **Leash** (item 25): ``pitches_max_season`` (his most pitches in an earlier start this season)
  and ``hundred_pitch_share_r10`` (the share of his last 10 starts of 100 or more pitches).
* **Rest against his usual** (item 26): ``rest_vs_usual``, days since his previous start this
  season minus the median of his last 10 such in-season gaps.
* **Age** (item 27): ``age`` on game day and ``age_sq``, its square around 28.
* **Last season's workload** (item 28): ``prior_season_batters`` and ``prior_season_jump`` (that
  minus his most batters faced in any season before it: a Verducci-style jump).
* **Openers and bulk days** (item 29): ``team_short_start_share_r20`` (the share of his team's last
  20 starts under :attr:`UsageSettings.short_start_pitches` pitches) and ``bulk_relief_share_r10``
  (the share of his last 10 appearances that were relief of at least that many pitches).

Three unbounded values are capped (:class:`UsageSettings`): days since the last appearance at
60, rest against his usual at -10 to +30 days and the season-to-high ratio at 2.

Not built (no source in the warehouse): rehab-start pitch counts (item 24), minor-league rates
(item 31) and projection systems (item 32); item 30 (position players pitching) is a totals idea.

Leakage (README §4). Every value uses appearances that began before this one (first-pitch order,
``game_start`` then ``game_pk``); the game's own pitches and batters never enter. An appearance in
a game finished on a later day keeps its slot and adds nothing (no pitches, batters, start or date).
Season totals come from earlier seasons only. 2015 and 2020 are not in the main tables (2020 lives
in schema ``isolated``), so a value that needs either season is missing, and a career high counts
seasons from 2016 on.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.strikeouts.strikeout_windows import lagged_window_sums

GAME_ID_COLUMN: Final[str] = "game_pk"
PITCHER_COLUMN: Final[str] = "pitcher_id"
SEASON_COLUMN: Final[str] = "season"
KEYS: Final[list[str]] = [GAME_ID_COLUMN, PITCHER_COLUMN]
REGISTER_TABLE: Final[str] = "bronze.chadwick_register"


class UsageSettings(BaseModel):
    """Windows and thresholds of the usage inputs (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    recent_days: tuple[int, int] = (7, 14)
    """Days before the game whose appearances count in ``pitches_7d`` and ``pitches_14d``."""
    layoff_days: int = 30
    """A gap of at least this many days between two appearances of a season is a layoff."""
    leash_pitches: int = 100
    """A start of at least this many pitches counts in ``hundred_pitch_share_r10``."""
    short_start_pitches: int = 50
    """A start under this many pitches is an opener's; relief of at least this many is a bulk day
    (the strikeout model's short-start threshold)."""
    start_window: int = 10
    """Earlier starts (or appearances) in the ``_r10`` windows and the usual-rest median."""
    team_window: int = 20
    """The team's earlier starts in ``team_short_start_share_r20``."""
    age_center: float = 28.0
    """``age_sq`` is the squared distance from this age."""
    max_days_since_appearance: float = 60.0
    """``days_since_last_appearance`` is capped here: beyond two months a gap means the same
    thing (a long layoff or the off-season), and uncapped gaps of 300-2,400 days, which a model
    trained on 2016 alone never sees (2015 is not in the data), sent the walk-forward GLM's
    2017 predictions to hundreds of strikeouts."""
    rest_vs_usual_bounds: tuple[float, float] = (-10.0, 30.0)
    """``rest_vs_usual`` is clipped to these days (the same reason: in-season injured-list gaps
    reach 175 days)."""
    max_season_vs_high: float = 2.0
    """``season_batters_vs_high`` is capped here (a tiny earlier high, such as one relief outing,
    makes the ratio reach 120)."""


USAGE_SETTINGS: Final[UsageSettings] = UsageSettings()
USAGE_COLUMNS: Final[tuple[str, ...]] = (
    "pitches_7d", "pitches_14d", "season_batters", "season_batters_vs_high",
    "days_since_last_appearance", "starts_since_layoff", "pitches_max_season",
    "hundred_pitch_share_r10", "rest_vs_usual", "age", "age_sq", "prior_season_batters",
    "prior_season_jump", "team_short_start_share_r20", "bulk_relief_share_r10",
)  # fmt: skip
USAGE_ITEMS: Final[dict[int, tuple[str, ...]]] = {
    21: ("pitches_7d", "pitches_14d"),
    22: ("season_batters", "season_batters_vs_high"),
    23: ("days_since_last_appearance", "starts_since_layoff"),
    25: ("pitches_max_season", "hundred_pitch_share_r10"),
    26: ("rest_vs_usual",),
    27: ("age", "age_sq"),
    28: ("prior_season_batters", "prior_season_jump"),
    29: ("team_short_start_share_r20", "bulk_relief_share_r10"),
}
"""The research list's item numbers and the columns built for each."""
USAGE_MODEL_COLUMNS: Final[tuple[str, ...]] = USAGE_ITEMS[21]
"""The usage columns in the strikeout model: item 21 only. The user trimmed the group on
2026-10-25 after the walk-forward test: item 21 was the only one to help in both periods (-0.0088
on 2017-2021, 95% interval below 0, and -0.0037 on 2022-2026), while all 15 columns together cost
+0.0275 on 2017-2021. The other columns are still built (and verified) for experiments."""


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def usage_appearances_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Every appearance with its team, season, Eastern date, role, pitches and batters faced.

    ``counted`` is a condition on ``a.game_pk``: False for a game finished on a later day.
    """
    return f"""
        SELECT a.game_pk, a.pitcher_id, a.team_id, CAST(a.season AS INTEGER) AS season,
               a.game_date, a.game_start, a.is_starter, a.pitches, a.batters,
               {counted} AS counted
        FROM gold.pitcher_appearance a
        ORDER BY a.game_start, a.game_pk, a.pitcher_id
    """


def birth_dates_sql() -> SqlText:
    """``pitcher_id, birth_date`` from the Chadwick register (MLBAM id; missing if rows disagree).

    A missing month or day is taken as July 1 (the middle of the year).
    """
    return f"""
        WITH parsed AS (
            SELECT TRY_CAST(key_mlbam AS BIGINT) AS pitcher_id,
                   TRY_CAST(birth_year AS INTEGER) AS year,
                   coalesce(TRY_CAST(birth_month AS INTEGER), 7) AS month,
                   coalesce(TRY_CAST(birth_day AS INTEGER), 1) AS day
            FROM {REGISTER_TABLE}
        ),
        dated AS (
            SELECT pitcher_id, make_date(year, month, day) AS birth_date
            FROM parsed WHERE pitcher_id IS NOT NULL AND year IS NOT NULL
        )
        SELECT pitcher_id,
               CASE WHEN count(DISTINCT birth_date) = 1 THEN min(birth_date) END AS birth_date
        FROM dated GROUP BY pitcher_id
    """


# ---------------------------------------------------------------------------
# Built inputs
# ---------------------------------------------------------------------------
def order_appearances(appearances: pd.DataFrame) -> pd.DataFrame:
    """Appearances in first-pitch order, with ``date`` (Eastern) and boolean ``counted``."""
    rows = appearances.copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"], utc=True)
    rows["date"] = pd.to_datetime(rows["game_date"]).dt.normalize()
    rows["counted"] = rows["counted"].fillna(True).astype(bool)
    rows["is_starter"] = rows["is_starter"].astype(bool)
    return rows.sort_values(["game_start", GAME_ID_COLUMN, PITCHER_COLUMN]).reset_index(drop=True)


def _ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    """``numerator / denominator``, missing where the denominator is not positive."""
    ratio: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return ratio


def _day_numbers(dates: pd.Series[pd.Timestamp]) -> pd.Series[int]:
    """Whole days since 1970-01-01."""
    days: pd.Series[int] = (dates - pd.Timestamp("1970-01-01")).dt.days
    return days


def recent_pitches(rows: pd.DataFrame, days: int) -> pd.Series[float]:
    """Pitches in his earlier counted appearances dated within ``days`` days before each one."""
    day = _day_numbers(rows["date"]).to_numpy()
    pitches = np.where(rows["counted"], rows["pitches"].astype(float), 0.0)
    result = np.zeros(len(rows))
    for positions in rows.groupby(PITCHER_COLUMN, sort=False).indices.values():
        own_days = day[positions]
        before = np.concatenate([[0.0], np.cumsum(pitches[positions])])
        first = np.searchsorted(own_days, own_days - days, side="left")
        # earlier rows only: the window ends just before the row itself
        result[positions] = before[np.arange(len(positions))] - before[first]
    return pd.Series(result, index=rows.index)


def _previous_counted_date(rows: pd.DataFrame, by: list[str]) -> pd.Series[pd.Timestamp]:
    """The date of the previous counted row of the same group (``NaT`` if none)."""
    counted_dates = rows["date"].where(rows["counted"])
    previous: pd.Series[pd.Timestamp] = counted_dates.groupby(
        [rows[column] for column in by], sort=False
    ).transform(lambda values: values.shift(1).ffill())
    return previous


def layoff_features(rows: pd.DataFrame, settings: UsageSettings) -> pd.DataFrame:
    """``days_since_last_appearance`` and ``starts_since_layoff`` of every appearance."""
    last_any = _previous_counted_date(rows, [PITCHER_COLUMN])
    days_since = (rows["date"] - last_any).dt.days.astype(float)
    in_season_gap = rows["date"] - _previous_counted_date(rows, [PITCHER_COLUMN, SEASON_COLUMN])
    returned = in_season_gap.dt.days >= settings.layoff_days
    group = [rows[PITCHER_COLUMN], rows[SEASON_COLUMN]]
    position = pd.Series(np.arange(len(rows), dtype=float), index=rows.index)
    last_return = position.where(returned).groupby(group, sort=False).ffill()
    start_values = pd.DataFrame({"starts": (rows["is_starter"] & rows["counted"]).astype(float)})
    starts_before = lagged_window_sums(start_values, group, None)["starts"].to_numpy()
    since = np.full(len(rows), np.nan)
    known = last_return.notna().to_numpy()
    since[known] = starts_before[known] - starts_before[last_return[known].to_numpy().astype(int)]
    return pd.DataFrame(
        {"days_since_last_appearance": days_since, "starts_since_layoff": since}, index=rows.index
    )


def season_workload(rows: pd.DataFrame) -> pd.DataFrame:
    """Batters faced this season so far, against his earlier high, and last season's jump."""
    batters = pd.Series(np.where(rows["counted"], rows["batters"].astype(float), 0.0))
    group = [rows[PITCHER_COLUMN], rows[SEASON_COLUMN]]
    season_so_far = lagged_window_sums(pd.DataFrame({"b": batters}), group, None)["b"]
    totals = batters.groupby(group).sum()
    data_seasons = sorted(int(season) for season in rows[SEASON_COLUMN].unique())
    pairs = rows[[PITCHER_COLUMN, SEASON_COLUMN]].drop_duplicates()
    high, prior, jump = [], [], []
    for pitcher, season in pairs.itertuples(index=False):
        own = totals.loc[pitcher]
        earlier = [s for s in data_seasons if s < season]
        high.append(max((float(own.get(s, 0.0)) for s in earlier), default=np.nan))
        if season - 1 not in data_seasons:
            prior.append(np.nan)
            jump.append(np.nan)
            continue
        last = float(own.get(season - 1, 0.0))
        before = [s for s in data_seasons if s < season - 1]
        prior.append(last)
        jump.append(last - max((float(own.get(s, 0.0)) for s in before), default=np.nan))
    per_season = pairs.assign(
        high=np.array(high), prior_season_batters=np.array(prior), prior_season_jump=np.array(jump)
    )
    merged = rows[[PITCHER_COLUMN, SEASON_COLUMN]].merge(
        per_season, on=[PITCHER_COLUMN, SEASON_COLUMN], how="left", validate="many_to_one"
    )
    return pd.DataFrame(
        {
            "season_batters": season_so_far.to_numpy(),
            "season_batters_vs_high": _ratio(season_so_far, merged["high"]).to_numpy(),
            "prior_season_batters": merged["prior_season_batters"].to_numpy(),
            "prior_season_jump": merged["prior_season_jump"].to_numpy(),
        },
        index=rows.index,
    )


def start_leash(starts: pd.DataFrame, settings: UsageSettings) -> pd.DataFrame:
    """Season-high pitches, the 100-pitch share, rest against his usual and the team's opener share.

    ``starts`` are the starting appearances in first-pitch order.
    """
    counted = starts["counted"]
    pitches = starts["pitches"].astype(float)
    pitcher, season = starts[PITCHER_COLUMN], starts[SEASON_COLUMN]
    earlier = pitches.where(counted).groupby([pitcher, season], sort=False).shift(1)
    season_max = earlier.groupby([pitcher, season], sort=False).cummax()
    season_max = season_max.groupby([pitcher, season], sort=False).ffill()
    values = pd.DataFrame(
        {
            "hundred": ((pitches >= settings.leash_pitches) & counted).astype(float),
            "short": ((pitches < settings.short_start_pitches) & counted).astype(float),
            "starts": counted.astype(float),
        }
    )
    own = lagged_window_sums(values, pitcher, settings.start_window)
    team = lagged_window_sums(values, starts["team_id"], settings.team_window)
    previous_start = _previous_counted_date(starts, [PITCHER_COLUMN, SEASON_COLUMN])
    gap = (starts["date"] - previous_start).dt.days.astype(float)
    usual = (
        gap.where(counted)
        .groupby(pitcher, sort=False)
        .transform(
            lambda values: values.shift(1).rolling(settings.start_window, min_periods=1).median()
        )
    )
    return pd.DataFrame(
        {
            "pitches_max_season": season_max,
            "hundred_pitch_share_r10": _ratio(own["hundred"], own["starts"]),
            "rest_vs_usual": gap - usual,
            "team_short_start_share_r20": _ratio(team["short"], team["starts"]),
        },
        index=starts.index,
    )


def bulk_relief_shares(rows: pd.DataFrame, settings: UsageSettings) -> pd.Series[float]:
    """The share of his previous appearances that were relief of at least the short-start pitches."""
    values = pd.DataFrame(
        {
            "bulk": (
                ~rows["is_starter"]
                & (rows["pitches"] >= settings.short_start_pitches)
                & rows["counted"]
            ).astype(float),
            "appearances": rows["counted"].astype(float),
        }
    )
    sums = lagged_window_sums(values, rows[PITCHER_COLUMN], settings.start_window)
    return _ratio(sums["bulk"], sums["appearances"])


def usage_features(
    appearances: pd.DataFrame, births: pd.DataFrame, settings: UsageSettings = USAGE_SETTINGS
) -> pd.DataFrame:
    """The ``usage`` inputs of every start (module docstring).

    Args:
        appearances: :func:`usage_appearances_sql` rows (every appearance, starts and relief).
        births: :func:`birth_dates_sql` rows.
        settings: Windows and thresholds.

    Returns:
        ``game_pk``, ``pitcher_id`` and :data:`USAGE_COLUMNS`, one row per starting appearance.
    """
    rows = order_appearances(appearances)
    first, second = settings.recent_days
    built = pd.concat(
        [
            pd.DataFrame(
                {
                    "pitches_7d": recent_pitches(rows, first),
                    "pitches_14d": recent_pitches(rows, second),
                    "bulk_relief_share_r10": bulk_relief_shares(rows, settings),
                }
            ),
            layoff_features(rows, settings),
            season_workload(rows),
        ],
        axis=1,
    )
    starting = rows["is_starter"].to_numpy()
    starts = rows[starting].reset_index(drop=True)
    leash = start_leash(starts, settings)
    birth = starts[[PITCHER_COLUMN]].merge(
        births, on=PITCHER_COLUMN, how="left", validate="many_to_one"
    )["birth_date"]
    age = (starts["date"] - pd.to_datetime(birth).to_numpy()).dt.days / 365.25
    result = pd.concat(
        [starts[KEYS], built[starting].reset_index(drop=True), leash], axis=1
    ).assign(age=age.to_numpy(), age_sq=((age - settings.age_center) ** 2).to_numpy())
    result["days_since_last_appearance"] = result["days_since_last_appearance"].clip(
        upper=settings.max_days_since_appearance
    )
    low, high = settings.rest_vs_usual_bounds
    result["rest_vs_usual"] = result["rest_vs_usual"].clip(lower=low, upper=high)
    result["season_batters_vs_high"] = result["season_batters_vs_high"].clip(
        upper=settings.max_season_vs_high
    )
    return result[[*KEYS, *USAGE_COLUMNS]]
