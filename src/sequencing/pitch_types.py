"""The one pitch-class and pitch-result vocabulary the sequencing package uses.

Five other groupings of Statcast ``pitch_type`` already exist in the repository (README §5):
Stuff+'s three groups, Swing Decision+'s lists, the tunnel pairs' secondary pitches, the swing-
timing families and the strikeout arsenal groups. Each answers a different question, so none is
changed. This module is the grouping for *sequencing*: fine enough that a sweeper is not a
slider, coarse enough that every class has thousands of pitches a season.

**Classes** (what the next-pitch model predicts): ``FF`` four-seam (and unspecified ``FA``),
``SI`` sinker, ``FC`` cutter, ``SL`` slider, ``ST`` sweeper, ``CU`` curve (curveball, knuckle
curve, slow curve and slurve), ``CH`` changeup, ``FS`` splitter (and forkball), ``OTHER``
(knuckleball, eephus, screwball, pitchouts and unknown codes).

**Drift.** Statcast split the sweeper out of the slider in 2023 and relabelled earlier seasons
only in part (``ST`` is 0.2% of 2016 pitches and 8% of 2026's), so a class's meaning moves with
the season. Models therefore see the season and a pitcher's own recent mix, never a league-wide
class share across seasons.

**Families** (fastball, breaking, offspeed, other) group classes for sequence counts; the
cutter counts as a fastball as Baseball Savant does.

**Results** (what happened to a pitch): ``ball``, ``called_strike``, ``whiff``, ``foul``,
``in_play``. Whiff follows Baseball Savant (a foul tip is a swinging strike). Pitch-clock
automatic balls and strikes are not pitches and are dropped before sequencing.
"""

from __future__ import annotations

from typing import Final

from src.analysis.analytics_schemas import Column
from src.analysis.stat_stability import SAVANT_SWING_DESCRIPTIONS, SAVANT_WHIFF_DESCRIPTIONS
from src.core.sql_helpers import SqlText, sql_in_list

PITCH_CLASSES: Final[tuple[str, ...]] = ("FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS", "OTHER")
"""The classes, in the fixed order every array and model uses."""
OTHER: Final[str] = "OTHER"
CLASS_INDEX: Final[dict[str, int]] = {name: index for index, name in enumerate(PITCH_CLASSES)}

CLASS_BY_PITCH_TYPE: Final[dict[str, str]] = {
    "FF": "FF", "FA": "FF",
    "SI": "SI",
    "FC": "FC",
    "SL": "SL",
    "ST": "ST",
    "CU": "CU", "KC": "CU", "CS": "CU", "SV": "CU",
    "CH": "CH",
    "FS": "FS", "FO": "FS",
}  # fmt: skip
"""Statcast ``pitch_type`` to class. Any other non-null code is :data:`OTHER`."""

FAMILIES: Final[tuple[str, ...]] = ("fastball", "breaking", "offspeed", "other")
FAMILY_BY_CLASS: Final[dict[str, str]] = {
    "FF": "fastball", "SI": "fastball", "FC": "fastball",
    "SL": "breaking", "ST": "breaking", "CU": "breaking",
    "CH": "offspeed", "FS": "offspeed",
    "OTHER": "other",
}  # fmt: skip

RESULT_CLASSES: Final[tuple[str, ...]] = ("ball", "called_strike", "whiff", "foul", "in_play")
NOT_PITCHES: Final[tuple[str, ...]] = ("automatic_ball", "automatic_strike")
"""Pitch-clock violations: a count change with no pitch thrown."""
BALL_DESCRIPTIONS: Final[tuple[str, ...]] = (
    "ball", "blocked_ball", "intent_ball", "pitchout", "hit_by_pitch",
)  # fmt: skip
CALLED_STRIKE_DESCRIPTIONS: Final[tuple[str, ...]] = ("called_strike",)
IN_PLAY_DESCRIPTIONS: Final[tuple[str, ...]] = (
    "hit_into_play", "hit_into_play_no_out", "hit_into_play_score",
)  # fmt: skip
FOUL_DESCRIPTIONS: Final[tuple[str, ...]] = ("foul", "foul_bunt", "foul_pitchout")
"""Fouls that are not whiffs. ``foul_tip`` and ``bunt_foul_tip`` are whiffs (Savant)."""


def pitch_class_sql(column: str) -> SqlText:
    """SQL expression: the class of the Statcast ``pitch_type`` in ``column`` (NULL stays NULL)."""
    branches = " ".join(
        f"WHEN {column} = '{code}' THEN '{name}'" for code, name in CLASS_BY_PITCH_TYPE.items()
    )
    return f"(CASE WHEN {column} IS NULL THEN NULL {branches} ELSE '{OTHER}' END)"


def pitch_family_sql(class_column: str) -> SqlText:
    """SQL expression: the family of the class in ``class_column`` (NULL stays NULL)."""
    branches = " ".join(
        f"WHEN {class_column} = '{name}' THEN '{family}'"
        for name, family in FAMILY_BY_CLASS.items()
    )
    return f"(CASE WHEN {class_column} IS NULL THEN NULL {branches} END)"


def pitch_result_sql(description: str) -> SqlText:
    """SQL expression: the result class of the pitch whose ``description`` is given."""
    return (
        f"(CASE WHEN {description} IN {sql_in_list(sorted(SAVANT_WHIFF_DESCRIPTIONS))} "
        f"THEN 'whiff' "
        f"WHEN {description} IN {sql_in_list(BALL_DESCRIPTIONS)} THEN 'ball' "
        f"WHEN {description} IN {sql_in_list(CALLED_STRIKE_DESCRIPTIONS)} THEN 'called_strike' "
        f"WHEN {description} IN {sql_in_list(IN_PLAY_DESCRIPTIONS)} THEN 'in_play' "
        f"WHEN {description} IN {sql_in_list(FOUL_DESCRIPTIONS)} THEN 'foul' END)"
    )


def swing_sql(description: str) -> SqlText:
    """SQL boolean: the pitch was swung at (Savant's set)."""
    return f"({description} IN {sql_in_list(sorted(SAVANT_SWING_DESCRIPTIONS))})"


def pitch_class(pitch_type: Column) -> Column:
    """Vectorised :func:`pitch_class_sql`: classes as strings, missing types stay missing."""
    mapped = pitch_type.map(CLASS_BY_PITCH_TYPE)
    return mapped.where(mapped.notna() | pitch_type.isna(), OTHER)


def count_group_sql(balls: str, strikes: str) -> SqlText:
    """SQL expression: the count's situation from the pitcher's side.

    ``first`` is 0-0; ``two_strikes`` any two-strike count; ``ahead`` more strikes than balls
    with fewer than two strikes; ``behind`` more balls than strikes; ``even`` the rest (1-1).
    """
    return (
        f"(CASE WHEN {balls} = 0 AND {strikes} = 0 THEN 'first' "
        f"WHEN {strikes} = 2 THEN 'two_strikes' "
        f"WHEN {strikes} > {balls} THEN 'ahead' "
        f"WHEN {balls} > {strikes} THEN 'behind' ELSE 'even' END)"
    )


COUNT_GROUPS: Final[tuple[str, ...]] = ("first", "ahead", "even", "behind", "two_strikes")
