"""The datapoint families of the research list, and the test matrix fixed before any result.

In plain words: the list of ideas to test and how each would be judged, written down before seeing
any results.

``data/research/reports/100 potential datapoints 2026-10-25.md`` lists 100 ideas. Items 1-23,
25-29, 33-34 and 89 were built for the strikeout model on 2026-10-24..26, and 45/93, 47, 57, 64
and 92 on 2026-10-30. This module covers the rest:

* :data:`FAMILY_ITEMS`: the 46 items built as eight gold-table families (2026-10-30 plan);
* :data:`NOT_BUILT`: every other item, with the reason it is not built;
* :data:`PREREGISTERED`: which families are tested on which models, and how they are judged.
  It was written before any family was built or tested, so a test cannot be added or dropped
  after its result is seen (README §9 items 15-16 on picking a result after the fact).

:func:`load_specs` returns the :class:`~src.features.datapoint_common.FamilySpec` of every family
whose module exists yet.
"""

from __future__ import annotations

import importlib
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

from src.features.datapoint_common import FamilySpec

FamilyName: TypeAlias = Literal[
    "schedule_travel",
    "game_setting",
    "air_weather",
    "park_ball",
    "lineup_context",
    "team_roles",
    "starter_extras",
    "transactions",
]
ModelName: TypeAlias = Literal["home_compact", "home_v2", "totals", "spread", "strikeouts"]

FAMILY_ITEMS: Final[dict[FamilyName, tuple[int, ...]]] = {
    "schedule_travel": (50, 52, 53, 54, 58, 59, 60, 61, 62, 63, 67),
    "game_setting": (45, 57, 64, 66, 68, 92, 93),
    "air_weather": (69, 70, 72, 73),
    "park_ball": (44, 71, 74, 75, 76),
    "lineup_context": (36, 37, 38, 39, 40, 41, 42, 43, 46, 97),
    "team_roles": (30, 47, 48, 49, 55),
    "starter_extras": (35, 56, 100),
    "transactions": (51, 94),
}
"""Items per family. 45/93, 57, 64, 92 and 47 exist for the strikeout model only
(``gold.strikeout_context_inputs``); here they become game-level columns for all four models."""

FAMILY_MODULES: Final[dict[FamilyName, str]] = {
    "schedule_travel": "src.features.schedule_travel",
    "game_setting": "src.features.game_setting",
    "air_weather": "src.features.air_weather",
    "park_ball": "src.features.park_ball",
    "lineup_context": "src.features.lineup_context",
    "team_roles": "src.features.team_roles",
    "starter_extras": "src.features.starter_extras",
    "transactions": "src.features.transactions",
}
"""Where each family's ``SPEC`` lives."""

DONE_BEFORE: Final[tuple[int, ...]] = (
    *range(1, 24), *range(25, 30), 33, 34, 89,
)  # fmt: skip
"""Built for the strikeout model before this batch (see the research report)."""

NOT_BUILT: Final[dict[int, str]] = {
    24: "needs minor-league box scores: per-player scraping breaks the MLB API non-bulk terms",
    31: "needs minor-league rates: per-player scraping breaks the MLB API non-bulk terms",
    32: "projection systems are paid or archived",
    65: "a rain delay before first pitch is only known after the game starts: it would leak",
    77: "Retrosheet field condition is empty from 2020",
    78: "rare, and the EPA AirNow archive needs an API key",
    79: "market data: ignored by the user's choice (2026-10-30)",
    80: "market data: ignored by the user's choice (2026-10-30)",
    81: "market data: ignored by the user's choice (2026-10-30)",
    82: "market data: ignored by the user's choice (2026-10-30)",
    83: "market data: ignored by the user's choice (2026-10-30)",
    84: "market data: ignored by the user's choice (2026-10-30)",
    85: "market data: ignored by the user's choice (2026-10-30)",
    86: "market data: ignored by the user's choice (2026-10-30)",
    87: "market data: ignored by the user's choice (2026-10-30)",
    88: "market data: ignored by the user's choice (2026-10-30)",
    90: "2026 only, so it cannot be tested walk-forward",
    91: "no crew-chief data; the game feed would be scraped game by game",
    95: "announced starters are held only for 2024-2026",
    96: "needs a poller that does not exist yet (future data only)",
    98: "no plausible signal",
    99: "weak evidence, and the free sources forbid scraping",
}
"""Items left out, each with the reason."""


UNBUILT: Final[dict[int, str]] = {
    51: "transactions (the MLB Stats API serves them with an announcement date apart from the "
    "back-dated effective date, so a leak-free build is possible) were not built in this batch",
    72: "forecasts as issued are served by IEM's MOS archive, but about 30 MB per station-year "
    "(over 300 requests, about 1 GB) for a B-priority idea: not pulled without the user's go-ahead",
    73: "same source and volume as item 72",
    94: "injured-list counts: needs the transactions of item 51; WAR lost to the list also needs "
    "player WAR, which is not held",
}
"""Items in :data:`FAMILY_ITEMS` that were registered but not built, each with the reason. None was
dropped because of a result: the test matrix was fixed before any family existed."""


class Protocol(BaseModel):
    """How a family is judged on one model (the project's adoption rule, README §4)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    choose_seasons: tuple[int, int] = (2017, 2021)
    confirm_seasons: tuple[int, int] = (2022, 2026)
    rule: str = (
        "adopt only if the paired difference against the baseline favours the family in BOTH "
        "periods by the project's adoption rule (PairedBrierComparison.meets_adoption_rule for "
        "the home-win models; the paired squared-error interval for totals, spread and "
        "strikeouts), then again in a joint run with the other adopted families"
    )
    baseline: str = "the same model without the family, on the same games"


class PreRegistered(BaseModel):
    """Every test of the batch, fixed before any result."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    registered_on: str
    models: tuple[ModelName, ...]
    families: tuple[FamilyName, ...]
    protocol: Protocol

    @property
    def tests(self) -> int:
        """Family-by-model tests (the everything-in run of each model is one more per model)."""
        return len(self.models) * len(self.families)


PREREGISTERED: Final[PreRegistered] = PreRegistered(
    registered_on="2026-10-30",
    models=("home_compact", "home_v2", "totals", "spread", "strikeouts"),
    families=tuple(FAMILY_ITEMS),
    protocol=Protocol(),
)


def load_specs() -> dict[FamilyName, FamilySpec]:
    """The :class:`FamilySpec` of every family whose module exists."""
    specs: dict[FamilyName, FamilySpec] = {}
    for name, module_name in FAMILY_MODULES.items():
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            continue
        spec = module.SPEC
        if not isinstance(spec, FamilySpec) or spec.name != name:
            raise TypeError(f"{module_name}.SPEC must be the FamilySpec named {name!r}")
        undeclared = {item for item in spec.items if item not in FAMILY_ITEMS[name]}
        if undeclared:
            raise ValueError(f"{name} builds items it was not registered for: {sorted(undeclared)}")
        specs[name] = spec
    return specs
