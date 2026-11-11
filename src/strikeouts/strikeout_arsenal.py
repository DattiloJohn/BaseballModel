"""The starter's arsenal and the opposing hitters' plate discipline, lag-1, for the strikeout model.

Two input groups of :mod:`src.strikeouts.strikeout_features`:

``arsenal`` (the starter, over his last :attr:`ArsenalSettings.pitcher_starts` starts, across
seasons)
    Fastball spin (four-seamers and sinkers) and breaking-ball spin; the four-seamer's induced
    vertical break and the fastballs' horizontal run, in inches; the breaking balls' total break;
    the speed gap between his fastballs and his breaking and off-speed pitches; release extension;
    CSW% over ten starts; contact allowed on swings out of and in the zone; and for each pitch
    family (:data:`FAMILIES`: hard, breaking, off-speed) its whiff rate per swing, its strikeout
    rate per plate appearance ending on that family (Baseball Savant's pitch-arsenal K%) and its
    put-away rate (strikeouts per two-strike pitch of that family), each shrunk toward the
    previous season's league rate for starters.
``lineup_discipline`` (tonight's hitters, each over his last :attr:`ArsenalSettings.batter_games`
games, weighted by batting slot as the lineup inputs are)
    The share of pitches he sees in the zone, his contact rate on swings out of and in the zone
    and overall, his whiff rate against each pitch family (shrunk toward the league), and
    ``matchup_whiff``: those family whiff rates weighted by the starter's own pitch mix
    (``gold.starter_pitch_mix``, his previous starts), the whiff rate this lineup should have
    against this arsenal.

Leakage: every window holds only earlier starts or games in first-pitch order, a game finished on
a later day keeps its slot and adds nothing, and the league rates are those of the previous
season. Swing, whiff and zone follow :mod:`src.statcast.statcast_sql`; a contact is a swing that
is not a whiff.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import ALL_COUNTED, SqlText, sql_in_list
from src.statcast.statcast_sql import IN_ZONE, OUT_OF_ZONE, SWING, WHIFF
from src.strikeouts.strikeout_windows import lagged_window_sums


class Family(NamedTuple):
    """A pitch family and its Statcast pitch-type codes."""

    name: str
    codes: tuple[str, ...]


FAMILIES: Final[tuple[Family, ...]] = (
    Family("hard", ("FF", "SI", "FC")),
    Family("breaking", ("SL", "ST", "SV", "CU", "KC", "CS")),
    Family("offspeed", ("CH", "FS", "FO", "SC")),
)
"""The swing-timing classes (:mod:`src.pitch_metrics.swing_timing`); other codes join none."""
FASTBALLS: Final[tuple[str, ...]] = ("FF", "SI")
MIX_SHARES: Final[dict[str, tuple[str, ...]]] = {
    "hard": ("share_four_seam", "share_sinker", "share_cutter"),
    "breaking": ("share_slider", "share_curveball"),
    "offspeed": ("share_offspeed",),
}
"""``gold.starter_pitch_mix`` shares making up each family (the same codes as :data:`FAMILIES`)."""

PA_END: Final[SqlText] = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
STRIKEOUT_EVENT: Final[SqlText] = "events IN ('strikeout', 'strikeout_double_play')"
CONTACT: Final[SqlText] = f"({SWING}) AND NOT ({WHIFF})"


class ArsenalSettings(BaseModel):
    """Windows and shrinkage of the arsenal and discipline inputs (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    pitcher_starts: int = 10
    batter_games: int = 120
    """About a season of games: contact and zone rates stabilise within a few hundred pitches."""
    family_rate_prior: float = 40.0
    """Plate appearances (or two-strike pitches) of league rate mixed into a family's K%."""
    family_whiff_prior: float = 50.0
    """Swings of league rate mixed into a family's whiff rate (pitcher or hitter)."""
    contact_prior: float = 100.0
    """Swings of league rate mixed into a hitter's contact rates."""
    zone_prior: float = 200.0
    """Pitches of league rate mixed into a hitter's zone share."""
    first_season_rates: dict[str, float] = {
        "k_hard": 0.18, "k_breaking": 0.30, "k_offspeed": 0.25,
        "putaway_hard": 0.15, "putaway_breaking": 0.24, "putaway_offspeed": 0.22,
        "whiff_hard": 0.18, "whiff_breaking": 0.33, "whiff_offspeed": 0.31,
        "o_contact": 0.62, "z_contact": 0.86, "contact": 0.78, "zone_seen": 0.48,
    }  # fmt: skip
    """League rates assumed before the first season in the data (2016 has no earlier season)."""


ARSENAL_SETTINGS: Final[ArsenalSettings] = ArsenalSettings()

ARSENAL_COLUMNS: Final[tuple[str, ...]] = (
    "fastball_spin_r10", "breaking_spin_r10", "fastball_ivb_r10", "fastball_run_r10",
    "breaking_break_r10", "velo_gap_r10", "extension_r10", "csw_rate_r10",
    "o_contact_allowed_r10", "z_contact_allowed_r10",
    *(f"{kind}_{family.name}_r10" for kind in ("whiff", "k_pct", "putaway") for family in FAMILIES),
)  # fmt: skip
DISCIPLINE_COLUMNS: Final[tuple[str, ...]] = (
    "lineup_zone_seen", "lineup_o_contact", "lineup_z_contact", "lineup_contact",
    *(f"lineup_whiff_{family.name}" for family in FAMILIES), "matchup_whiff",
)  # fmt: skip


def _family(family: Family) -> SqlText:
    return f"pitch_type IN {sql_in_list(family.codes)}"


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def _family_counts() -> list[str]:
    counts: list[str] = []
    for family in FAMILIES:
        name, is_family = family.name, _family(family)
        counts += [
            f"count(*) FILTER (WHERE {is_family} AND {SWING}) AS swings_{name}",
            f"count(*) FILTER (WHERE {is_family} AND {WHIFF}) AS whiffs_{name}",
        ]
    return counts


def pitcher_arsenal_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, pitcher, fielding side): his arsenal and results by pitch family.

    ``counted`` is a condition on ``g.game_pk``. Movement is in inches (``pfx`` is in feet).
    """
    fastball = f"pitch_type IN {sql_in_list(FASTBALLS)}"
    breaking = _family(FAMILIES[1])
    slower = f"({breaking} OR {_family(FAMILIES[2])})"
    per_family: list[str] = _family_counts()
    for family in FAMILIES:
        name, is_family = family.name, _family(family)
        per_family += [
            f"count(*) FILTER (WHERE {is_family} AND {PA_END}) AS pa_end_{name}",
            f"count(*) FILTER (WHERE {is_family} AND {STRIKEOUT_EVENT}) AS k_{name}",
            f"count(*) FILTER (WHERE {is_family} AND strikes = 2) AS two_strike_{name}",
        ]
    sums = {
        "fastball_spin": (fastball, "release_spin_rate"),
        "breaking_spin": (breaking, "release_spin_rate"),
        "fastball_ivb": ("pitch_type = 'FF'", "pfx_z * 12"),
        "fastball_run": (fastball, "abs(pfx_x) * 12"),
        "breaking_break": (breaking, "sqrt(pfx_x * pfx_x + pfx_z * pfx_z) * 12"),
        "fastball_speed": (fastball, "release_speed"),
        "slower_speed": (slower, "release_speed"),
        "extension": ("TRUE", "release_extension"),
    }
    measured = [
        f"coalesce(sum({value}) FILTER (WHERE {where} AND {value} IS NOT NULL), 0) AS {name}_sum, "
        f"count({value}) FILTER (WHERE {where}) AS {name}_n"
        for name, (where, value) in sums.items()
    ]
    zone = [
        f"count(*) FILTER (WHERE {OUT_OF_ZONE} AND {SWING}) AS o_swings",
        f"count(*) FILTER (WHERE {OUT_OF_ZONE} AND {CONTACT}) AS o_contacts",
        f"count(*) FILTER (WHERE {IN_ZONE} AND {SWING}) AS z_swings",
        f"count(*) FILTER (WHERE {IN_ZONE} AND {CONTACT}) AS z_contacts",
    ]
    columns = ",\n               ".join([*per_family, *measured, *zone])
    return f"""
        SELECT p.game_pk, p.pitcher AS pitcher_id, (p.inning_topbot = 'Top') AS is_home,
               {columns},
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        GROUP BY p.game_pk, p.pitcher, (p.inning_topbot = 'Top'), g.game_pk
    """


def batter_discipline_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, batter): pitches seen in and out of the zone, swings, contact, whiffs.

    ``counted`` is a condition on ``g.game_pk``.
    """
    columns = ",\n               ".join(
        [
            f"count(*) FILTER (WHERE {IN_ZONE} OR {OUT_OF_ZONE}) AS located",
            f"count(*) FILTER (WHERE {IN_ZONE}) AS in_zone",
            f"count(*) FILTER (WHERE {SWING}) AS swings",
            f"count(*) FILTER (WHERE {CONTACT}) AS contacts",
            f"count(*) FILTER (WHERE {OUT_OF_ZONE} AND {SWING}) AS o_swings",
            f"count(*) FILTER (WHERE {OUT_OF_ZONE} AND {CONTACT}) AS o_contacts",
            f"count(*) FILTER (WHERE {IN_ZONE} AND {SWING}) AS z_swings",
            f"count(*) FILTER (WHERE {IN_ZONE} AND {CONTACT}) AS z_contacts",
            *_family_counts(),
        ]
    )
    return f"""
        SELECT p.game_pk, p.batter AS batter_id, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start,
               {columns},
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        GROUP BY p.game_pk, p.batter, g.season, g.game_date, g.game_pk
        ORDER BY g.game_date, p.game_pk, p.batter
    """


# ---------------------------------------------------------------------------
# Built inputs
# ---------------------------------------------------------------------------
def _ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    result: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return result


def _shrunk(
    numerator: pd.Series[float],
    denominator: pd.Series[float],
    prior: pd.Series[float],
    weight: float,
) -> pd.Series[float]:
    result: pd.Series[float] = (numerator.fillna(0) + weight * prior) / (
        denominator.fillna(0) + weight
    )
    return result


def previous_season_rates(
    counts: pd.DataFrame,
    seasons: pd.Series[int],
    counted: pd.Series[bool],
    pairs: dict[str, tuple[str, str]],
    settings: ArsenalSettings = ARSENAL_SETTINGS,
) -> pd.DataFrame:
    """Each rate of ``pairs`` (``name: (numerator, denominator)``) over the previous season.

    One value per row of ``counts``: the league rate over the counted rows of the previous season
    present (2019 for 2021), or :attr:`ArsenalSettings.first_season_rates` for the first season.
    """
    kept = counts[counted.to_numpy()]
    by_season = kept.groupby(seasons[counted.to_numpy()].to_numpy()).sum(numeric_only=True)
    ordered = sorted(int(season) for season in seasons.unique())
    previous = dict(zip(ordered[1:], ordered[:-1], strict=True))
    columns: dict[str, pd.Series[float]] = {}
    for name, (numerator, denominator) in pairs.items():
        rates = (by_season[numerator] / by_season[denominator]).to_dict()
        lookup = {
            season: float(rates[previous[season]])
            if season in previous
            else settings.first_season_rates[name]
            for season in ordered
        }
        columns[name] = seasons.map(lookup).astype(float)
    return pd.DataFrame(columns, index=counts.index)


def _family_pairs(kind: str) -> dict[str, tuple[str, str]]:
    denominators = {"k": "pa_end", "putaway": "two_strike", "whiff": "swings"}
    numerators = {"k": "k", "putaway": "k", "whiff": "whiffs"}
    return {
        f"{kind}_{family.name}": (
            f"{numerators[kind]}_{family.name}",
            f"{denominators[kind]}_{family.name}",
        )
        for family in FAMILIES
    }


def pitcher_arsenal_features(
    starts: pd.DataFrame,
    arsenal_lines: pd.DataFrame,
    settings: ArsenalSettings = ARSENAL_SETTINGS,
) -> pd.DataFrame:
    """The ``arsenal`` inputs of every start (``starts`` in first-pitch order, with the counts).

    Args:
        starts: :func:`src.strikeouts.strikeout_features.order_starts` rows (``game_pk``,
            ``pitcher_id``, ``is_home``, ``season``, ``counted`` and the start counts).
        arsenal_lines: :func:`pitcher_arsenal_lines_sql` rows.
        settings: The window and the shrinkage.

    Returns:
        :data:`ARSENAL_COLUMNS`, indexed like ``starts``.
    """
    keys = ["game_pk", "pitcher_id", "is_home"]
    lines = starts[[*keys, "season", "counted", "whiffs", "called_strikes", "statcast_pitches"]]
    lines = lines.merge(
        arsenal_lines.drop(columns="counted"), on=keys, how="left", validate="one_to_one"
    )
    counts = lines.drop(columns=[*keys, "season", "counted"]).astype(float).fillna(0.0)
    counts.loc[~lines["counted"].to_numpy()] = 0.0
    sums = lagged_window_sums(counts, lines["pitcher_id"], settings.pitcher_starts)
    built = pd.DataFrame(index=starts.index)
    for name in ("fastball_spin", "breaking_spin", "fastball_ivb", "fastball_run",
                 "breaking_break", "extension"):  # fmt: skip
        built[f"{name}_r10"] = _ratio(sums[f"{name}_sum"], sums[f"{name}_n"]).to_numpy()
    built["velo_gap_r10"] = (
        _ratio(sums["fastball_speed_sum"], sums["fastball_speed_n"])
        - _ratio(sums["slower_speed_sum"], sums["slower_speed_n"])
    ).to_numpy()
    built["csw_rate_r10"] = _ratio(
        sums["whiffs"] + sums["called_strikes"], sums["statcast_pitches"]
    ).to_numpy()
    built["o_contact_allowed_r10"] = _ratio(sums["o_contacts"], sums["o_swings"]).to_numpy()
    built["z_contact_allowed_r10"] = _ratio(sums["z_contacts"], sums["z_swings"]).to_numpy()
    pairs = {**_family_pairs("whiff"), **_family_pairs("k"), **_family_pairs("putaway")}
    league = previous_season_rates(counts, lines["season"], lines["counted"], pairs, settings)
    weights = {"whiff": settings.family_whiff_prior, "k": settings.family_rate_prior,
               "putaway": settings.family_rate_prior}  # fmt: skip
    for name, (numerator, denominator) in pairs.items():
        kind, family = name.split("_", 1)
        column = f"{'k_pct' if kind == 'k' else kind}_{family}_r10"
        built[column] = _shrunk(
            sums[numerator], sums[denominator], league[name], weights[kind]
        ).to_numpy()
    return built[list(ARSENAL_COLUMNS)]


def batter_discipline_rates(
    batter_lines: pd.DataFrame, settings: ArsenalSettings = ARSENAL_SETTINGS
) -> pd.DataFrame:
    """Each hitter's discipline rates over his previous games, before each game he played.

    Returns:
        ``game_pk``, ``batter_id`` and ``zone_seen``, ``o_contact``, ``z_contact``,
        ``contact`` and ``whiff_<family>``, one row per (game, hitter).
    """
    lines = batter_lines.copy()
    lines["game_start"] = pd.to_datetime(lines["game_start"], utc=True)
    lines["counted"] = lines["counted"].fillna(True).astype(bool)
    lines = lines.sort_values(["game_start", "game_pk", "batter_id"]).reset_index(drop=True)
    counts = lines.drop(columns=["game_pk", "batter_id", "season", "game_start", "counted"])
    counts = counts.astype(float)
    counts.loc[~lines["counted"].to_numpy()] = 0.0
    sums = lagged_window_sums(counts, lines["batter_id"], settings.batter_games)
    pairs = {
        "zone_seen": ("in_zone", "located"),
        "o_contact": ("o_contacts", "o_swings"),
        "z_contact": ("z_contacts", "z_swings"),
        "contact": ("contacts", "swings"),
        **_family_pairs("whiff"),
    }
    league = previous_season_rates(counts, lines["season"], lines["counted"], pairs, settings)
    priors = {"zone_seen": settings.zone_prior, "o_contact": settings.contact_prior,
              "z_contact": settings.contact_prior, "contact": settings.contact_prior}  # fmt: skip
    rates = lines[["game_pk", "batter_id"]].copy()
    for name, (numerator, denominator) in pairs.items():
        weight = priors.get(name, settings.family_whiff_prior)
        rates[name] = _shrunk(sums[numerator], sums[denominator], league[name], weight).to_numpy()
    return rates


def lineup_discipline(
    lineup_batters: pd.DataFrame,
    batter_rates: pd.DataFrame,
    starts: pd.DataFrame,
    slot_weights: tuple[float, ...],
) -> pd.DataFrame:
    """The slot-weighted discipline of the hitters each starter faces, and the mix matchup.

    Args:
        lineup_batters: ``game_pk``, ``pitcher_id``, ``batting_order``, ``batter_id``.
        batter_rates: :func:`batter_discipline_rates`.
        starts: ``game_pk``, ``pitcher_id`` and the starter's mix shares (:data:`MIX_SHARES`).
        slot_weights: Plate appearances against the starter by slot (1-9).

    Returns:
        :data:`DISCIPLINE_COLUMNS`, indexed like ``starts`` (NaN where no hitter has a value).
        A hitter without earlier games takes the league rate (his window is empty).
    """
    hitters = lineup_batters.merge(
        batter_rates, on=["game_pk", "batter_id"], how="left", validate="many_to_one"
    )
    weight = hitters["batting_order"].map(dict(enumerate(slot_weights, start=1))).fillna(0.0)
    names = ["zone_seen", "o_contact", "z_contact", "contact",
             *(f"whiff_{family.name}" for family in FAMILIES)]  # fmt: skip
    keyed = starts[["game_pk", "pitcher_id"]].assign(row=np.arange(len(starts)))
    hitters = hitters.merge(keyed, on=["game_pk", "pitcher_id"], how="inner")
    built = pd.DataFrame(index=range(len(starts)))
    for name in names:
        known = hitters[name].notna()
        frame = pd.DataFrame(
            {"row": hitters["row"][known], "value": (hitters[name] * weight)[known],
             "weight": weight[known]}
        )  # fmt: skip
        summed = frame.groupby("row")[["value", "weight"]].sum()
        built[f"lineup_{name}"] = _ratio(summed["value"], summed["weight"]).reindex(built.index)
    mix = pd.DataFrame(
        {
            family: starts[list(columns)].sum(axis=1, min_count=1).to_numpy()
            for family, columns in MIX_SHARES.items()
        }
    )
    whiffs = built[[f"lineup_whiff_{family}" for family in MIX_SHARES]].to_numpy()
    shares = mix.to_numpy()
    built["matchup_whiff"] = np.nansum(shares * whiffs, axis=1) / np.where(
        np.isnan(shares * whiffs), 0.0, shares
    ).sum(axis=1)
    built.loc[np.isnan(shares * whiffs).all(axis=1), "matchup_whiff"] = np.nan
    built.index = starts.index
    return built[list(DISCIPLINE_COLUMNS)]
