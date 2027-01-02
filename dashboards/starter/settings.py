"""Reads settings.toml and checks it.

In plain words: a typing mistake in settings.toml is reported here, by name, before anything is built.
"""

from __future__ import annotations

import contextlib
import datetime
import tomllib
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

DASHBOARD_FOLDER: Final[Path] = Path(__file__).resolve().parent
PROJECT_FOLDER: Final[Path] = DASHBOARD_FOLDER.parents[1]
SHORT_NAME: Final[str] = DASHBOARD_FOLDER.name
"""The folder's name: it starts the name of every file the build makes."""

ThemeName = Literal[
    "system", "light", "dark", "scorebook", "workstation", "contact-sheet",
    "parchment", "parchment-dark", "ember", "solarized-light",
    "github-light", "gruvbox-light", "catppuccin-latte", "high-contrast-light", "solarized-dark",
    "nord", "dracula", "monokai", "one-dark", "github-dark", "gruvbox-dark", "tokyo-night",
    "catppuccin-mocha", "high-contrast-dark",
]  # fmt: skip
SchemaName = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]*$")]
Color = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
RESERVED_SCHEMAS: Final[frozenset[str]] = frozenset({"query", "model"})
"""The page's own names, for a query's result and for joined tables."""
PLAIN_WORDS: Final[dict[str, str]] = {
    "extra_forbidden": "is not a setting here. Is it misspelled, or under the wrong [heading]?",
    "missing": "is missing",
    "string_pattern_mismatch": (
        'cannot be used. A color looks like "#1d428a"; a schema has only small letters, digits and _'
    ),
}
"""Clearer words for the most likely mistakes; the others keep the checker's own."""


def checked_date(value: str) -> str:
    """``value``, if it is a real date written as the page reads it."""
    with contextlib.suppress(ValueError):
        if datetime.date.fromisoformat(value).isoformat() == value:
            return value
    raise ValueError("write a real date like 2020-03-11")


class _Section(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class LatestDate(_Section):
    """The date shown under the title: the latest value of one column."""

    label: str = "Data through"
    table: str = ""
    column: str = ""
    only_where: str = ""


class FirstChart(_Section):
    """The chart a first-time visitor sees."""

    table: str = ""
    across: str = ""
    up: str = ""


class Compared(_Section):
    """The table behind one half of the Compare tab: one row per player (or team) and season."""

    table: str = ""
    name: str = ""
    id: str = ""
    season: str = ""
    statistics: list[str] = []
    lower_is_better: list[str] = []

    @model_validator(mode="after")
    def a_table_needs_its_names(self) -> Self:
        """A table without the column that holds the names cannot be compared."""
        if self.table and not self.name:
            raise ValueError("name is empty: write the column that holds the names")
        return self

    def columns(self) -> list[str]:
        """Every column these settings name."""
        named = (self.name, self.id, self.season, *self.statistics, *self.lower_is_better)
        return [column for column in named if column]


class SeasonNote(_Section):
    """A labelled line on charts over seasons, or at one date (``YYYY-MM-DD``) on charts over days."""

    season: int
    label: str
    date: Annotated[str, AfterValidator(checked_date)] | None = None


class DashboardSettings(_Section):
    """Everything settings.toml can say."""

    title: str = Field(min_length=1)
    warehouse: str = Field(min_length=1)
    schemas: list[SchemaName] = Field(min_length=1)
    port: int = Field(ge=1024, le=65535)
    theme: ThemeName = "parchment"
    text_size: int = Field(default=110, ge=70, le=200, multiple_of=5)
    show_my_section: bool = True
    show_compare: bool = True
    stability_page: str = ""
    first_query: str = ""
    ai_background: str = ""
    latest_date: LatestDate = LatestDate()
    first_chart: FirstChart = FirstChart()
    compare_players: Compared = Compared()
    compare_teams: Compared = Compared()
    leave_out: dict[str, str] = {}
    table_notes: dict[str, str] = {}
    team_colors: dict[str, Annotated[list[Color], Field(min_length=2, max_length=2)]] = {}
    season_notes: list[SeasonNote] = []

    def for_export(self) -> dict[str, Any]:
        """The settings that decide which data is copied: a change needs the full build."""
        return self.model_dump(include={"warehouse", "schemas", "leave_out", "latest_date"})

    def for_page(self) -> dict[str, Any]:
        """The settings the page itself reads."""
        wanted = {
            "first_query", "first_chart", "season_notes", "team_colors",
            "ai_background", "table_notes", "show_my_section",
            "show_compare", "compare_players", "compare_teams",
        }  # fmt: skip
        return self.model_dump(include=wanted)


def parse_settings(text: str, source: str = "settings.toml") -> DashboardSettings:
    """The settings written in ``text``, or a plain message saying what to correct in ``source``.

    Raises:
        SystemExit: If a setting is missing, misspelled or has the wrong kind of value.
    """
    try:
        settings = DashboardSettings.model_validate(tomllib.loads(text))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(
            f"Please correct {source}: {error}. Is a quotation mark missing, or curly instead of straight?"
        ) from error
    except ValidationError as error:
        problems = []
        for problem in error.errors():
            message = PLAIN_WORDS.get(problem["type"], problem["msg"])
            place = " > ".join(map(str, problem["loc"]))
            problems.append(f"  {place}: {message.removeprefix('Value error, ')}")
        raise SystemExit("\n".join([f"Please correct {source}:", *problems])) from error
    if reserved := RESERVED_SCHEMAS.intersection(settings.schemas):
        raise SystemExit(
            f"Please correct {source}: schemas: the page keeps the name {min(reserved)!r} for itself"
        )
    return settings


def load_settings() -> DashboardSettings:
    """The settings of this dashboard."""
    try:
        text = (DASHBOARD_FOLDER / "settings.toml").read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit(f"settings.toml cannot be read: {error}") from error
    return parse_settings(text)
