"""Compute the stat-stability results and build ``stat_stability_dashboard.html``.

In plain words: builds the page showing how many games it takes before a statistic can be trusted.

Reads the warehouse through ``src.analysis.stat_stability`` (the same calls the StatStability
notebook makes) and puts the results in the page every dashboard shares
(``sports_core.dashboard_page.stability_page``) with this sport's settings
(``stat_stability_settings.js``). The result is one self-contained page. Takes about 20 minutes:
every stat's reliability curve and its predictive power are computed.

    python -m dashboards.build_stat_stability_dashboard            # compute and build
    python -m dashboards.build_stat_stability_dashboard --reuse    # rebuild from the last data
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, NamedTuple

import duckdb
import pandas as pd
from sports_core.dashboard_page import stability_page

from dashboards.page_builder import (
    DASHBOARD_DIRECTORY,
    DashboardData,
    dashboard_files,
    json_records,
    json_safe,
    page_data,
    read_saved_data,
    refresh_time,
    reuse_argument_parser,
    save_data,
)
from src.analysis import stat_stability
from src.warehouse.warehouse import connect

FILES = dashboard_files("stat_stability")
SETTINGS = DASHBOARD_DIRECTORY / "stat_stability_settings.js"
"""What the shared page needs to know about baseball."""
DECIMALS = 4
"""Decimals every correlation and reliability on the page is rounded to."""
CORRELATION_FIELDS: tuple[str, ...] = ("r", "ci_low", "ci_high", "players")
"""A correlation as the page stores it: r, its 95% interval and the players behind it."""


class NextGames(NamedTuple):
    """The next-games view of one entity: the games predicted and the windows that predict them."""

    horizon: int
    """Games predicted: the player's next ``horizon`` games after the window."""
    windows: tuple[int, ...]
    """Window lengths: the player's first K games of the season, for each K."""


NEXT_GAMES: dict[stat_stability.Entity, NextGames] = {
    "batter": NextGames(horizon=50, windows=(5, 10, 20, 40, 60, 81)),
    # a pitcher's games are his appearances, so the windows are shorter
    "pitcher": NextGames(horizon=10, windows=(3, 5, 10, 15, 20)),
}
SEASON_TARGET = "xwoba"
"""The second next-season target, beside each stat itself."""
SEASON_TARGET_MIN_PA = 300
"""Plate appearances the next season needs for its xwOBA to count."""


def rounded(value: object) -> Any:
    """``value`` made JSON-safe and rounded to the page's :data:`DECIMALS`."""
    return json_safe(value, DECIMALS)


def stat_names(entity: stat_stability.Entity) -> list[str]:
    """Every registered stat defined for ``entity``, in registry order."""
    names: list[str] = stat_stability.available_stats(entity)["name"].tolist()
    return names


def reliability(entity: stat_stability.Entity) -> tuple[dict[str, Any], dict[str, Any]]:
    """Each stat's reliability curves, and the sample sizes where they reach 0.5 and 0.7.

    Returns:
        The curves by stat (sample sizes, Cronbach's alpha, split-half reliability and the
        players at each size), and by stat the sample size where each method first reaches
        each level (keys such as ``alpha_0.5``).
    """
    curves = stat_stability.stabilization(stat_names(entity), entity, method="both")
    curves_by_stat = {
        str(stat): {
            "n": stat_curve["n"].astype(int).tolist(),
            "alpha": [rounded(alpha) for alpha in stat_curve["alpha"]],
            "split_half": [rounded(split_half) for split_half in stat_curve["split_half"]],
            "players": stat_curve["players"].astype(int).tolist(),
        }
        for stat, stat_curve in curves.groupby("stat", sort=False)
    }
    crossing_points: dict[str, dict[str, object]] = {}
    methods: tuple[Literal["alpha", "split_half"], ...] = ("alpha", "split_half")
    for method in methods:
        for level in (0.5, 0.7):
            crossings = stat_stability.stabilization_point(curves, level, method=method)
            for stat, sample_size in crossings.items():
                crossing_points.setdefault(str(stat), {})[f"{method}_{level}"] = rounded(
                    sample_size
                )
    return curves_by_stat, crossing_points


def next_games(
    entity: stat_stability.Entity, connection: duckdb.DuckDBPyConnection
) -> dict[str, Any]:
    """Each stat over a player's first K games against the same stat over his next N games."""
    settings = NEXT_GAMES[entity]
    predictions = stat_stability.predictive_power(
        stat_names(entity), entity, horizon=settings.horizon, window_games=settings.windows,
        connection=connection,
    )  # fmt: skip
    fields = ["window", *CORRELATION_FIELDS]
    return {
        str(stat): json_records(stat_rows.dropna(subset=["r"]), fields, DECIMALS)
        for stat, stat_rows in predictions.groupby("stat", sort=False)
    }


def next_season(
    entity: stat_stability.Entity, connection: duckdb.DuckDBPyConnection
) -> dict[str, Any]:
    """Each stat over a full season against next season's same stat and next season's xwOBA.

    Every stat records its full-season minimum (``minimum``, in its own unit); ``same`` and
    ``xwoba`` hold the correlation when enough players qualify.
    """
    names = stat_names(entity)
    results: dict[str, dict[str, object]] = {
        name: {"minimum": stat_stability.season_minimum_events(name, entity)} for name in names
    }
    correlations_by_target = {
        "same": stat_stability.season_to_season(names, entity, connection=connection),
        "xwoba": stat_stability.season_to_season(
            names,
            entity,
            target=SEASON_TARGET,
            min_target_events=SEASON_TARGET_MIN_PA,
            connection=connection,
        ),
    }
    for target_key, correlations in correlations_by_target.items():
        qualified = correlations.dropna(subset=["r"])
        for record in json_records(qualified, ["stat", *CORRELATION_FIELDS], DECIMALS):
            results[str(record["stat"])][target_key] = {
                field: record[field] for field in CORRELATION_FIELDS
            }
    return results


def full_season_values(
    name: str, entity: stat_stability.Entity, connection: duckdb.DuckDBPyConnection
) -> pd.DataFrame:
    """Each player-season's value of ``name``, for seasons with its full-season minimum."""
    keys = ["player_id", "season"]
    events = stat_stability.load_events(name, entity, connection=connection)
    per_season = stat_stability.summarize(events, "mean", keys)
    minimum = stat_stability.season_minimum_events(name, entity)
    full_seasons: pd.DataFrame = per_season[per_season["events"] >= minimum]
    return full_seasons[["value"]]


def season_pairs(
    entity: stat_stability.Entity, connection: duckdb.DuckDBPyConnection
) -> dict[str, Any]:
    """Every stat over a full season against every stat the next season.

    The same pairing as ``stat_stability.season_to_season``, for all targets at once: a
    predictor needs its full-season minimum in season s, the target its own minimum in season
    s + 1, and a correlation is reported for ``stat_stability.MIN_PLAYERS`` pairs or more.
    ``r[i][j]`` is predictor ``stats[i]`` against target ``stats[j]``.
    """
    names = stat_names(entity)
    this_season: dict[str, pd.DataFrame] = {}
    next_season_values: dict[str, pd.DataFrame] = {}
    for name in names:
        values = full_season_values(name, entity, connection)
        this_season[name] = values.rename(columns={"value": "x"})
        shifted = values.rename(columns={"value": "y"}).reset_index()
        shifted["season"] -= 1  # season s + 1 lines up with season s
        next_season_values[name] = shifted.set_index(["player_id", "season"])
    matrix: dict[str, list[list[object]]] = {field: [] for field in CORRELATION_FIELDS}
    for predictor in names:
        matrix_row: dict[str, list[object]] = {field: [] for field in CORRELATION_FIELDS}
        for target in names:
            pairs = this_season[predictor].join(next_season_values[target], how="inner")
            correlation, interval_low, interval_high = stat_stability.correlation_with_interval(
                pairs["x"].to_numpy(float), pairs["y"].to_numpy(float)
            )
            enough_players = len(pairs) >= stat_stability.MIN_PLAYERS
            matrix_row["r"].append(rounded(correlation) if enough_players else None)
            matrix_row["ci_low"].append(rounded(interval_low) if enough_players else None)
            matrix_row["ci_high"].append(rounded(interval_high) if enough_players else None)
            matrix_row["players"].append(len(pairs))
        for field in CORRELATION_FIELDS:
            matrix[field].append(matrix_row[field])
    return {"stats": names, **matrix}


def check_pairs_against_library(data: DashboardData) -> None:
    """Fail unless the pair matrix reproduces ``season_to_season`` (same stat and xwOBA targets).

    Raises:
        AssertionError: If any same-stat or xwOBA cell differs from the library's result.
    """
    for entity, pairs in data["season_pairs"].items():
        position_of = {name: position for position, name in enumerate(pairs["stats"])}
        for stat, result in data["next_season"][entity].items():
            for target_key, target in (("same", stat), ("xwoba", SEASON_TARGET)):
                row, column = position_of[stat], position_of[target]
                cell = {field: pairs[field][row][column] for field in CORRELATION_FIELDS}
                expected = result.get(target_key)
                if expected is None:
                    assert cell["r"] is None, (entity, stat, target_key, cell)
                else:
                    assert cell == expected, (entity, stat, target_key, cell, expected)
    print("season pairs reproduce the library's same-stat and xwOBA results")


def compute() -> DashboardData:
    """Compute every number the page shows, from the warehouse."""
    registry = stat_stability.available_stats()
    data: DashboardData = {
        "stats": {
            entry["name"]: {"label": entry["label"], "unit": entry["unit"]}
            for entry in registry.to_dict("records")
        },
        "curves": {},
        "points": {},
        "next_games": {},
        "next_season": {},
        "season_pairs": {},
        "next_games_settings": {
            entity: {"horizon": settings.horizon, "windows": list(settings.windows)}
            for entity, settings in NEXT_GAMES.items()
        },
        "season_target": {"stat": SEASON_TARGET, "min_pa": SEASON_TARGET_MIN_PA},
        "built": refresh_time(),
    }
    with connect(read_only=True) as connection:
        data["seasons"] = [
            int(season)
            for (season,) in connection.execute(
                "SELECT DISTINCT game_year FROM silver.pitches ORDER BY 1"  # the seasons the stats read
            ).fetchall()
        ]
        for entity in stat_stability.BOTH:
            data["curves"][entity], data["points"][entity] = reliability(entity)
            print(entity, "reliability done", flush=True)
            data["next_games"][entity] = next_games(entity, connection)
            print(entity, "next games done", flush=True)
            data["next_season"][entity] = next_season(entity, connection)
            print(entity, "next season done", flush=True)
            data["season_pairs"][entity] = season_pairs(entity, connection)
            print(entity, "season pairs done", flush=True)
    return data


def with_definitions(data: DashboardData) -> DashboardData:
    """``data`` with each stat's plain-English definition added, for the page's hover text."""
    for name, stat in data["stats"].items():
        stat["definition"] = stat_stability.STAT_DEFINITIONS[name]
    return data


def main() -> None:
    """Command-line entry point: compute (or reuse) the data, check it and write the page."""
    parser = reuse_argument_parser(__doc__)
    parser.add_argument(
        "--add-season-pairs", action="store_true", help="recompute only the season-pair matrix"
    )
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    if arguments.add_season_pairs:
        data = read_saved_data(FILES)
        with connect(read_only=True) as connection:
            data["season_pairs"] = {
                entity: season_pairs(entity, connection) for entity in stat_stability.BOTH
            }
        save_data(FILES, data)
    elif arguments.reuse:
        data = read_saved_data(FILES)
    else:
        data = compute()
        save_data(FILES, data)
    check_pairs_against_library(data)
    settings = SETTINGS.read_text(encoding="utf-8")
    page = stability_page("Stat Stability", settings, page_data(with_definitions(data)))
    FILES.page.write_text(page, encoding="utf-8")
    print(f"wrote {FILES.page} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
