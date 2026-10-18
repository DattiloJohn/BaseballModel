"""Registry of the player-level features in ``platinum.lineup_features``.

Two blocks, both one row per game and both lag-1 by construction:

**Batting-order slots.** For each side and each batting slot 1-9 (from ``silver.lineup_actual``),
the hitter's own pre-game value of each :class:`SlotFeature`. Names follow the batter table:
``home_batter_3_xwoba_eb`` is the home side's third hitter's empirical-Bayes xwOBA.

**Starters.** The existing ``home_SP_*`` block stays. :class:`StarterFeature` adds extension
columns to it (``home_SP_k_pct_eb``, ``SP_k_pct_eb_diff``, ...), as absolute home and away values
and as the home-minus-away difference.

Every name is generated here. The lineup pivot, the feature-set groups and the experiment
variants all read this module, so no list is maintained by hand in another file.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from src.core.sql_helpers import SqlText

Side = Literal["home", "away"]
SIDES: Final[tuple[Side, ...]] = get_args(Side)

BATTING_SLOTS: Final[tuple[int, ...]] = tuple(range(1, 10))
"""Batting-order slots, 1 (leadoff) to 9."""

SlotGroup = Literal[
    "batter_expected", "batter_discipline", "batter_contact", "batter_decision", "batter_matchup"
]
SlotSource = Literal["batter", "decision", "matchup"]
Window = Literal["eb", "r30", "season", "matchup"]

StarterGroup = Literal["starter_rates", "starter_stuff", "starter_recent", "starter_contact"]

LEFT_SPLIT_MARKER: Final[str] = "_vs_L_"
RIGHT_SPLIT_MARKER: Final[str] = "_vs_R_"
"""A hitter's platoon splits are a pair of batter columns that differ only in this marker."""


class SlotFeature(BaseModel):
    """One hitter-level value carried into a batting slot."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    """Output stem, e.g. ``xwoba_eb`` gives ``home_batter_3_xwoba_eb``."""
    group: SlotGroup
    source: SlotSource
    """``batter``: ``gold.batter_game_stats``; ``decision``: ``gold.swing_decision_rolling``;
    ``matchup``: computed from the hitter's split against the opposing starter's hand."""
    column: str
    """Column of the source. For ``matchup`` it is the split against left-handed starters; the
    split against right-handers is the same name with ``_vs_R_`` (:func:`matchup_split_columns`)."""
    window: Window
    description: str

    @field_validator("name")
    @classmethod
    def _name_is_lower_snake_case(cls, name: str) -> str:
        if not name or name != name.lower() or not name.replace("_", "").isalnum():
            raise ValueError(f"slot feature name must be lower snake_case: {name!r}")
        return name

    @model_validator(mode="after")
    def _group_source_and_window_agree(self) -> SlotFeature:
        """Each group takes its own source and window; a decision feature cannot read batter rates."""
        if self.group == "batter_decision":
            required_source, required_window = "decision", "season"
        elif self.group == "batter_matchup":
            required_source, required_window = "matchup", "matchup"
        else:
            required_source, required_window = "batter", None
        if self.source != required_source:
            raise ValueError(f"{self.name}: group {self.group} needs source {required_source}")
        if required_window is not None and self.window != required_window:
            raise ValueError(f"{self.name}: group {self.group} needs window {required_window}")
        if required_window is None and self.window not in ("eb", "r30"):
            raise ValueError(f"{self.name}: batter rates use the eb or r30 window")
        if self.source == "matchup" and LEFT_SPLIT_MARKER not in self.column:
            raise ValueError(
                f"{self.name}: a matchup column names the split against left-handers "
                f"(it must contain {LEFT_SPLIT_MARKER!r}), got {self.column!r}"
            )
        return self


class StarterFeature(BaseModel):
    """A starter-level extension column, alongside the existing ``home_SP_*`` block."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    group: StarterGroup
    expression: str
    """SQL over ``gold.pitcher_game_stats`` (alias ``p``), lag-1 by construction."""
    description: str

    @field_validator("name")
    @classmethod
    def _name_is_lower_snake_case(cls, name: str) -> str:
        if not name or name != name.lower() or not name.replace("_", "").isalnum():
            raise ValueError(f"starter feature name must be lower snake_case: {name!r}")
        return name


SLOT_FEATURES: Final[tuple[SlotFeature, ...]] = (
    SlotFeature(
        name="xwoba_eb",
        group="batter_expected",
        source="batter",
        column="xwoba_eb",
        window="eb",
        description="expected wOBA, empirical Bayes",
    ),
    SlotFeature(
        name="xwoba_r30",
        group="batter_expected",
        source="batter",
        column="xwoba_r30",
        window="r30",
        description="expected wOBA over the last 30 games this season (NULL in the first game of the season)",
    ),
    SlotFeature(
        name="xba_eb",
        group="batter_expected",
        source="batter",
        column="xba_eb",
        window="eb",
        description="expected batting average, empirical Bayes",
    ),
    SlotFeature(
        name="k_pct_eb",
        group="batter_discipline",
        source="batter",
        column="k_pct_eb",
        window="eb",
        description="strikeout rate, empirical Bayes",
    ),
    SlotFeature(
        name="bb_pct_eb",
        group="batter_discipline",
        source="batter",
        column="bb_pct_eb",
        window="eb",
        description="walk rate, empirical Bayes",
    ),
    SlotFeature(
        name="chase_pct_eb",
        group="batter_discipline",
        source="batter",
        column="chase_pct_eb",
        window="eb",
        description="swings at out-of-zone pitches, empirical Bayes",
    ),
    SlotFeature(
        name="zswing_pct_eb",
        group="batter_discipline",
        source="batter",
        column="zswing_pct_eb",
        window="eb",
        description="swings at in-zone pitches, empirical Bayes",
    ),
    SlotFeature(
        name="whiff_pct_eb",
        group="batter_discipline",
        source="batter",
        column="whiff_pct_eb",
        window="eb",
        description="whiffs per swing, empirical Bayes",
    ),
    SlotFeature(
        name="barrel_pct_eb",
        group="batter_contact",
        source="batter",
        column="barrel_pct_eb",
        window="eb",
        description="barrels per batted ball, empirical Bayes",
    ),
    SlotFeature(
        name="hardhit_pct_eb",
        group="batter_contact",
        source="batter",
        column="hardhit_pct_eb",
        window="eb",
        description="hard-hit rate, empirical Bayes",
    ),
    SlotFeature(
        name="exit_velocity_eb",
        group="batter_contact",
        source="batter",
        column="exit_velocity_eb",
        window="eb",
        description="mean exit velocity (mph), empirical Bayes",
    ),
    SlotFeature(
        name="sweet_spot_pct_eb",
        group="batter_contact",
        source="batter",
        column="sweet_spot_pct_eb",
        window="eb",
        description="sweet-spot rate, empirical Bayes",
    ),
    SlotFeature(
        name="pull_air_pct_eb",
        group="batter_contact",
        source="batter",
        column="pull_air_pct_eb",
        window="eb",
        description="pulled fly balls and line drives, empirical Bayes",
    ),
    SlotFeature(
        name="decision_quality_plus_season",
        group="batter_decision",
        source="decision",
        column="rolling_decision_quality_plus_season",
        window="season",
        description="Swing Decision+ over the season to date",
    ),
    SlotFeature(
        name="chase_decision_plus_season",
        group="batter_decision",
        source="decision",
        column="rolling_chase_decision_plus_season",
        window="season",
        description="Chase Decision+ over the season to date",
    ),
    SlotFeature(
        name="two_strike_decision_plus_season",
        group="batter_decision",
        source="decision",
        column="rolling_two_strike_decision_plus_season",
        window="season",
        description="Two-Strike Decision+ over the season to date",
    ),
    SlotFeature(
        name="take_quality_plus_season",
        group="batter_decision",
        source="decision",
        column="rolling_take_quality_plus_season",
        window="season",
        description="Take Quality+ over the season to date",
    ),
    SlotFeature(
        name="woba_vs_sp_eb",
        group="batter_matchup",
        source="matchup",
        column="woba_vs_L_eb",
        window="matchup",
        description="the hitter's wOBA against the opposing starter's hand, empirical Bayes",
    ),
)
"""Every hitter-level slot feature. ``column`` for ``matchup`` is the left-handed split of the pair."""

STARTER_FEATURES: Final[tuple[StarterFeature, ...]] = (
    StarterFeature(
        name="k_pct_eb",
        group="starter_rates",
        expression="p.k_pct_eb",
        description="strikeout rate, empirical Bayes",
    ),
    StarterFeature(
        name="bb_pct_eb",
        group="starter_rates",
        expression="p.bb_pct_eb",
        description="walk rate, empirical Bayes",
    ),
    StarterFeature(
        name="k_minus_bb_eb",
        group="starter_rates",
        expression="p.k_pct_eb - p.bb_pct_eb",
        description="strikeout rate minus walk rate, empirical Bayes",
    ),
    StarterFeature(
        name="ip_per_start",
        group="starter_rates",
        expression="p.ip_std / NULLIF(p.starts_std, 0)",
        description="innings per start this season (lag-1)",
    ),
    StarterFeature(
        name="xwoba_allowed_eb_stuff",
        group="starter_stuff",
        expression="p.xwoba_allowed_eb_stuff",
        description="expected wOBA allowed, prior moved by career Stuff+",
    ),
    StarterFeature(
        name="k_pct_eb_stuff",
        group="starter_stuff",
        expression="p.k_pct_eb_stuff",
        description="strikeout rate, prior moved by career Stuff+",
    ),
    StarterFeature(
        name="bb_pct_eb_stuff",
        group="starter_stuff",
        expression="p.bb_pct_eb_stuff",
        description="walk rate, prior moved by career Stuff+",
    ),
    StarterFeature(
        name="fip_r10",
        group="starter_recent",
        expression="p.fip_r10",
        description="FIP over the last 10 starts",
    ),
    StarterFeature(
        name="xwoba_allowed_r10",
        group="starter_recent",
        expression="p.xwoba_allowed_r10",
        description="expected wOBA allowed over the last 10 starts",
    ),
    StarterFeature(
        name="barrel_pct_allowed",
        group="starter_contact",
        expression="p.barrel_pct_allowed_std",
        description="barrels per batted ball allowed this season",
    ),
)
"""Starter extension columns. Each gets home and away values and a ``SP_<name>_diff``."""


def _validate_registry(slots: Sequence[SlotFeature], starters: Sequence[StarterFeature]) -> None:
    """Names unique within each block; every slot window matches the suffix of its name."""
    slot_names = [slot.name for slot in slots]
    if len(set(slot_names)) != len(slot_names):
        raise ValueError(f"duplicate slot feature names: {sorted(slot_names)}")
    starter_names = [starter.name for starter in starters]
    if len(set(starter_names)) != len(starter_names):
        raise ValueError(f"duplicate starter feature names: {sorted(starter_names)}")
    suffixes = {"eb": "_eb", "r30": "_r30", "season": "_season"}
    for slot in slots:
        expected = suffixes.get(slot.window)
        if expected is not None and not slot.name.endswith(expected):
            raise ValueError(
                f"{slot.name} is a {slot.window} window but lacks the {expected} suffix"
            )


_validate_registry(SLOT_FEATURES, STARTER_FEATURES)


def slot_column(side: Side, slot: int, feature: SlotFeature) -> str:
    """The platinum column for ``feature`` in ``slot`` on ``side``."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if slot not in BATTING_SLOTS:
        raise ValueError(f"batting slot must be 1-9, got {slot}")
    return f"{side}_batter_{slot}_{feature.name}"


def matchup_split_columns(feature: SlotFeature) -> tuple[str, str]:
    """The batter columns of a matchup feature: the split against left- and right-handed starters."""
    if feature.source != "matchup":
        raise ValueError(f"{feature.name} is not a matchup feature")
    return feature.column, feature.column.replace(LEFT_SPLIT_MARKER, RIGHT_SPLIT_MARKER)


def starter_column(side: Side, feature: StarterFeature) -> str:
    """The platinum column for a starter extension on ``side``."""
    return f"{side}_SP_{feature.name}"


def starter_difference_column(feature: StarterFeature) -> str:
    """The home-minus-away column for a starter extension."""
    return f"SP_{feature.name}_diff"


def slot_columns(groups: Sequence[SlotGroup]) -> tuple[str, ...]:
    """Every slot column of the given groups, side by side, slot by slot."""
    unknown = sorted(set(groups) - set(get_args(SlotGroup)))
    if unknown:
        raise ValueError(f"unknown slot groups: {unknown}")
    features = [feature for feature in SLOT_FEATURES if feature.group in groups]
    return tuple(
        slot_column(side, slot, feature)
        for side in SIDES
        for slot in BATTING_SLOTS
        for feature in features
    )


def starter_columns(groups: Sequence[StarterGroup]) -> tuple[str, ...]:
    """Every starter-extension column of the given groups: home, away and difference."""
    columns: list[str] = []
    for feature in STARTER_FEATURES:
        if feature.group not in groups:
            continue
        columns.extend([starter_column("home", feature), starter_column("away", feature)])
        columns.append(starter_difference_column(feature))
    return tuple(columns)


def all_slot_columns() -> tuple[str, ...]:
    """Every batting-slot column in the registry."""
    return slot_columns(tuple(dict.fromkeys(feature.group for feature in SLOT_FEATURES)))


def all_starter_columns() -> tuple[str, ...]:
    """Every starter-extension column in the registry."""
    return starter_columns(tuple(dict.fromkeys(feature.group for feature in STARTER_FEATURES)))


def registry_columns() -> frozenset[str]:
    """Every column the registry owns: the slot and starter-extension columns."""
    return frozenset((*all_slot_columns(), *all_starter_columns()))


def slot_pivot_sql(features: Sequence[SlotFeature]) -> SqlText:
    """Select items pivoting per-(game, side, slot) rows into one column per slot feature.

    The slot rows must carry one column per feature, named ``feature.name``, plus ``is_home``
    and ``batting_order``. ``max`` returns the single value a (game, side, slot) has. It would
    also hide a duplicate row, so the build's quality gate counts the rows of every game.
    """
    items = []
    for side in SIDES:
        side_is_home = "TRUE" if side == "home" else "FALSE"
        for slot in BATTING_SLOTS:
            for feature in features:
                items.append(
                    f"max(CASE WHEN slot_rows.is_home = {side_is_home} "
                    f"AND slot_rows.batting_order = {slot} "
                    f"THEN slot_rows.{feature.name} END) AS {slot_column(side, slot, feature)}"
                )
    return ",\n               ".join(items)
