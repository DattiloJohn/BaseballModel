"""Compute the stat-stability results and build ``stat_stability_dashboard.html``.

Reads the warehouse through ``src.stat_stability`` (the same calls the StatStability
notebook makes), embeds the results in ``stat_stability_template.html`` and writes one
self-contained page. Takes about 20 minutes: every stat's reliability curve and its
predictive power are computed.

    python -m dashboards.build_stat_stability_dashboard            # compute and build
    python -m dashboards.build_stat_stability_dashboard --reuse    # rebuild from the last data
"""

from __future__ import annotations

import argparse
import datetime
import json
import warnings
from pathlib import Path
from typing import Any, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src import stat_stability as ss
from src.warehouse import connect

HERE = Path(__file__).parent
TEMPLATE = HERE / "stat_stability_template.html"
OUTPUT = HERE / "stat_stability_dashboard.html"
DATA_FILE = HERE / "stat_stability_data.json"


class NextGames(NamedTuple):
    """The next-games view of one entity: the games predicted and the windows that predict them."""

    horizon: int
    windows: tuple[int, ...]


NEXT_GAMES: dict[ss.Entity, NextGames] = {
    "batter": NextGames(horizon=50, windows=(5, 10, 20, 40, 60, 81)),
    # a pitcher's games are his appearances, so the windows are shorter
    "pitcher": NextGames(horizon=10, windows=(3, 5, 10, 15, 20)),
}
SEASON_TARGET = "xwoba"
SEASON_TARGET_MIN_PA = 300


def clean(value: object) -> object:
    """JSON-safe scalar: NaN -> None, floats rounded to 4 decimals."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, np.floating | float):
        return round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    return value


def records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    """The frame's rows as JSON-safe dictionaries of ``columns``."""
    return [{key: clean(row[key]) for key in columns} for row in frame.to_dict("records")]


def reliability(entity: ss.Entity) -> tuple[dict[str, Any], dict[str, Any]]:
    """Each stat's reliability curves, and the sample sizes where they reach 0.5 and 0.7."""
    names = ss.available_stats(entity)["name"].tolist()
    curves = ss.stabilization(names, entity, method="both")
    by_stat = {
        str(stat): {
            "n": group["n"].astype(int).tolist(),
            "alpha": [clean(v) for v in group["alpha"]],
            "split_half": [clean(v) for v in group["split_half"]],
            "players": group["players"].astype(int).tolist(),
        }
        for stat, group in curves.groupby("stat", sort=False)
    }
    points: dict[str, dict[str, object]] = {}
    methods: tuple[Literal["alpha", "split_half"], ...] = ("alpha", "split_half")
    for method in methods:
        for level in (0.5, 0.7):
            for stat, value in ss.stabilization_point(curves, level, method=method).items():
                points.setdefault(str(stat), {})[f"{method}_{level}"] = clean(value)
    return by_stat, points


def next_games(entity: ss.Entity, connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Each stat over the first K games against itself over the next N."""
    settings = NEXT_GAMES[entity]
    names = ss.available_stats(entity)["name"].tolist()
    frame = ss.predictive_power(
        names, entity, horizon=settings.horizon, window_games=settings.windows,
        connection=connection,
    )  # fmt: skip
    columns = ["window", "r", "ci_low", "ci_high", "players"]
    return {
        str(stat): records(group.dropna(subset=["r"]), columns)
        for stat, group in frame.groupby("stat", sort=False)
    }


def next_season(entity: ss.Entity, connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Each stat over a full season against next season's same stat and next season's xwOBA."""
    names = ss.available_stats(entity)["name"].tolist()
    columns = ["r", "ci_low", "ci_high", "players"]
    results: dict[str, dict[str, object]] = {
        name: {"minimum": ss.season_minimum_events(name, entity)} for name in names
    }
    frames = {
        "same": ss.season_to_season(names, entity, connection=connection),
        "xwoba": ss.season_to_season(
            names,
            entity,
            target=SEASON_TARGET,
            min_target_events=SEASON_TARGET_MIN_PA,
            connection=connection,
        ),
    }
    for key, frame in frames.items():
        for row in records(frame.dropna(subset=["r"]), ["stat", *columns]):
            results[str(row["stat"])][key] = {column: row[column] for column in columns}
    return results


def season_pairs(entity: ss.Entity, connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Every stat over a full season against every stat the next season.

    The same pairing as ``ss.season_to_season``, for all targets at once: a predictor needs
    its full-season minimum in season s, the target its own minimum in season s + 1, and a
    correlation is reported for ``ss.MIN_PLAYERS`` pairs or more. ``r[i][j]`` is predictor
    ``stats[i]`` against target ``stats[j]``.
    """
    names = ss.available_stats(entity)["name"].tolist()
    keys = ["player_id", "season"]
    now: dict[str, pd.DataFrame] = {}
    following: dict[str, pd.DataFrame] = {}
    for name in names:
        summary = ss.summarize(ss.load_events(name, entity, connection=connection), "mean", keys)
        full: pd.DataFrame = summary[summary["events"] >= ss.season_minimum_events(name, entity)]
        now[name] = full[["value"]].rename(columns={"value": "x"})
        later = full[["value"]].rename(columns={"value": "y"}).reset_index()
        later["season"] -= 1
        following[name] = later.set_index(keys)
    matrix: dict[str, list[list[object]]] = {
        key: [] for key in ("r", "ci_low", "ci_high", "players")
    }
    for predictor in names:
        row: dict[str, list[object]] = {key: [] for key in matrix}
        for target in names:
            pairs = now[predictor].join(following[target], how="inner")
            r, low, high = ss.correlation_with_interval(
                pairs["x"].to_numpy(float), pairs["y"].to_numpy(float)
            )
            enough = len(pairs) >= ss.MIN_PLAYERS
            row["r"].append(clean(r) if enough else None)
            row["ci_low"].append(clean(low) if enough else None)
            row["ci_high"].append(clean(high) if enough else None)
            row["players"].append(len(pairs))
        for key in matrix:
            matrix[key].append(row[key])
    return {"stats": names, **matrix}


def check_pairs_against_library(data: dict[str, Any]) -> None:
    """The pair matrix must reproduce ``ss.season_to_season`` (same stat and xwOBA targets)."""
    for entity, pairs in data["season_pairs"].items():
        index = {name: position for position, name in enumerate(pairs["stats"])}
        for stat, result in data["next_season"][entity].items():
            for key, target in (("same", stat), ("xwoba", SEASON_TARGET)):
                i, j = index[stat], index[target]
                cell = {k: pairs[k][i][j] for k in ("r", "ci_low", "ci_high", "players")}
                expected = result.get(key)
                if expected is None:
                    assert cell["r"] is None, (entity, stat, key, cell)
                else:
                    assert cell == expected, (entity, stat, key, cell, expected)
    print("season pairs reproduce the library's same-stat and xwOBA results")


def compute() -> dict[str, Any]:
    """Compute every number the page shows, from the warehouse."""
    registry = ss.available_stats()
    data: dict[str, Any] = {
        "stats": {
            row["name"]: {"label": row["label"], "unit": row["unit"]}
            for row in registry.to_dict("records")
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
        "built": datetime.date.today().isoformat(),
    }
    with connect(read_only=True) as connection:
        data["seasons"] = [
            int(row[0])
            for row in connection.execute(
                "SELECT DISTINCT season FROM silver.games ORDER BY 1"
            ).fetchall()
        ]
        for entity in ss.BOTH:
            data["curves"][entity], data["points"][entity] = reliability(entity)
            print(entity, "reliability done", flush=True)
            data["next_games"][entity] = next_games(entity, connection)
            print(entity, "next games done", flush=True)
            data["next_season"][entity] = next_season(entity, connection)
            print(entity, "next season done", flush=True)
            data["season_pairs"][entity] = season_pairs(entity, connection)
            print(entity, "season pairs done", flush=True)
    return data


def build(data: dict[str, Any]) -> None:
    """Add each stat's definition and write the page from the template."""
    for name, stat in data["stats"].items():
        stat["definition"] = ss.STAT_DEFINITIONS[name]
    page = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    OUTPUT.write_text(page)
    print(f"wrote {OUTPUT} ({len(page) // 1024} KB)")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    parser.add_argument(
        "--add-season-pairs", action="store_true", help="recompute only the season-pair matrix"
    )
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    if arguments.add_season_pairs:
        data = json.loads(DATA_FILE.read_text())
        with connect(read_only=True) as connection:
            data["season_pairs"] = {entity: season_pairs(entity, connection) for entity in ss.BOTH}
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")))
    elif arguments.reuse:
        data = json.loads(DATA_FILE.read_text())
    else:
        data = compute()
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")))
    check_pairs_against_library(data)
    build(data)


if __name__ == "__main__":
    main()
