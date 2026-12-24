"""Baseball Analysis: a free-form explorer over a Parquet snapshot of the warehouse.

In plain words: builds the page where anyone can explore the data without writing code.

The page lets the viewer pick any exported table, a chart type (histogram, scatter, trend,
bars, box plot, correlation matrix or rows) and its columns, with filters and a summary of the
columns in use. It reads the Parquet files in the browser (hyparquet, only the columns a chart
needs) and aggregates in JavaScript; it also shows the DuckDB query that gives the same numbers
from the warehouse.

The builder exports each table of the bronze, silver, gold and platinum schemas to one
compressed Parquet file in ``baseball_analysis_parquet/`` (next to this file, gitignored) and
embeds a manifest of them (tables, row counts, columns and their types, file names) in the page.
Every column carries a plain-English definition from
``dashboards.baseball_analysis_definitions``, shown on hover; the build stops if a column has none.
The new files are written to ``baseball_analysis_parquet.staging/`` and replace the old folder only
when every table has succeeded, so a build that stops leaves the previous snapshot in place.
The page is local only: it fetches the files from beside itself, so open it through
:mod:`dashboards.serve` (the ``dashboards`` launch configuration, ``python -m dashboards.serve``)
at http://localhost:8765/baseball_analysis_dashboard.html. It is not published as an artifact,
because artifacts do not serve Parquet files.

A file over :data:`RANGE_READ_BYTES` (pitch and play-by-play tables) is marked ``range_read`` in the
manifest: the page then reads only the parts of it a chart or query needs, through byte-range
requests, instead of loading the whole file. ``http.server`` does not answer those, which is why
the page needs :mod:`dashboards.serve`.

Left out of the snapshot:

* the columns in ``DROPPED_COLUMNS`` (raw JSON responses);
* views (the platinum views repeat rows of the platinum tables), except those in
  ``UNION_VIEWS``;
* the schemas ``meta`` and ``archive``.

The 2020 season is exported as the warehouse keeps it: apart, in the schema ``isolated``, never in a
bronze, silver, gold or platinum file. Each isolated table is typed like the main table it copies
(``ISOLATED_COUNTERPARTS``). The views in ``UNION_VIEWS`` (``isolated.games_all``,
``pitches_all``, ``batter_card_all`` and the rest: a main table plus its 2020 rows) get no file of
their own: their manifest entry lists the two files they union, so the page reads them as the
warehouse does.

The page itself is the one every dashboard shares (``sports_core.dashboard_page``); what only Baseball
Analysis has, such as the player cards, is in ``baseball_analysis_page/``.

Two facts from outside the snapshot ride in the manifest for the game views: the pre-game
allowlist of ``platinum.game_features`` (``meta.feature_columns``, so the pre-game view shows only
what the model may see) and the division of each team (``src.features.schedule_travel.DIVISIONS``,
for the standings).

    python -m dashboards.build_baseball_analysis_dashboard            # export and build
    python -m dashboards.build_baseball_analysis_dashboard --reuse    # rebuild the page only

Either way the data health facts (:mod:`dashboards.data_health`) are read from the warehouse anew.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
from sports_core.dashboard_page import PageLook, fill, page_template, script_safe_json

from dashboards.baseball_analysis_definitions import table_definitions
from dashboards.data_health import read_health
from dashboards.page_builder import (
    DASHBOARD_DIRECTORY,
    DashboardData,
    compute_or_reuse,
    dashboard_files,
    refresh_time,
    refreshed_label,
    reuse_argument_parser,
)
from src.features.schedule_travel import DIVISIONS
from src.warehouse.warehouse import connect

FILES = dashboard_files("baseball_analysis")
LOOK: Final[PageLook] = PageLook(
    short_name="baseball-analysis",
    title="Baseball Analysis",
    theme="parchment-dark",
    text_size=125,
    past_first_themes=("system ember", "system ember", "parchment"),
)
OWN_PAGE_FILES: Final[Path] = DASHBOARD_DIRECTORY / "baseball_analysis_page"
"""What the page has besides the shared one."""
PARQUET_FOLDER: Final[str] = "baseball_analysis_parquet"
"""The folder, next to the page, that holds the snapshot; the page reads files under this path."""
PARQUET_DIRECTORY: Final[Path] = DASHBOARD_DIRECTORY / PARQUET_FOLDER

SCHEMAS: Final[tuple[str, ...]] = ("platinum", "gold", "silver", "bronze", "isolated")
"""The exported schemas, in the order the page lists them."""
ISOLATED_COUNTERPARTS: Final[Mapping[str, str]] = {
    "isolated.games": "silver.games",
    "isolated.team_game": "silver.team_game",
    "isolated.game_boxscore": "silver.game_boxscore",
    "isolated.pitches": "silver.pitches",
    "isolated.mlb_boxscore": "bronze.mlb_boxscore",
    "isolated.mlb_lineups": "bronze.mlb_lineups",
    "isolated.statcast_pitches": "bronze.statcast_pitches",
    "isolated.batter_card": "gold.batter_card",
    "isolated.batter_card_splits": "gold.batter_card_splits",
    "isolated.pitcher_card": "gold.pitcher_card",
    "isolated.pitcher_card_splits": "gold.pitcher_card_splits",
    "isolated.pitcher_pitch_usage": "gold.pitcher_pitch_usage",
}
"""Each isolated table and the main table whose columns, types and definitions it shares."""
UNION_VIEWS: Final[Mapping[str, tuple[str, str]]] = {
    "isolated.games_all": ("silver.games", "isolated.games"),
    "isolated.team_game_all": ("silver.team_game", "isolated.team_game"),
    "isolated.game_boxscore_all": ("silver.game_boxscore", "isolated.game_boxscore"),
    "isolated.pitches_all": ("silver.pitches", "isolated.pitches"),
    **{
        f"isolated.{name}_all": (f"gold.{name}", f"isolated.{name}")
        for name in (
            "batter_card",
            "batter_card_splits",
            "pitcher_card",
            "pitcher_card_splits",
            "pitcher_pitch_usage",
        )
    },
}
"""The warehouse views that union a main table with its isolated copy (``UNION ALL BY NAME``)."""
RANGE_READ_BYTES: Final[int] = 95_000_000
"""Files larger than this are read by the page in byte ranges, never loaded whole."""
DROPPED_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "bronze.odds_api_snapshots": ("snapshot",),
    "bronze.odds_api_spread_total_snapshots": ("snapshot",),
    "bronze.odds_api_pitcher_prop_snapshots": ("snapshot",),
}
"""Columns not exported: the raw Odds API JSON responses, unchartable and most of the bytes."""
ZSTD_LEVEL: Final[int] = 9

Role = Literal["numeric", "date", "category"]
NUMERIC_TYPES: Final[frozenset[str]] = frozenset(
    {
        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
        "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
        "FLOAT", "DOUBLE", "REAL",
    }
)  # fmt: skip


def column_role(column_type: str) -> Role:
    """How the page offers a column: as a number, a date or time, or a category."""
    if column_type in NUMERIC_TYPES or column_type.startswith("DECIMAL"):
        return "numeric"
    if column_type.startswith(("DATE", "TIMESTAMP")):
        return "date"
    return "category"


def quoted(name: str) -> str:
    """``name`` as a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def export_type(column_type: str) -> str | None:
    """The type a column is exported as, or ``None`` to keep it.

    HUGEINT and unsigned 64-bit columns are exported as DOUBLE (Parquet has no 128-bit integer
    the browser reader turns into a number); TIME and INTERVAL become text.
    """
    if column_type in ("HUGEINT", "UHUGEINT", "UBIGINT"):
        return "DOUBLE"
    if column_type.startswith(("TIME ", "INTERVAL")) or column_type == "TIME":
        return "VARCHAR"
    return None


def export_columns(
    columns: Sequence[tuple[str, str]], dropped: Sequence[str]
) -> list[tuple[str, str]]:
    """The exported columns and their exported types, without the ``dropped`` ones."""
    kept = []
    for name, column_type in columns:
        if name in dropped:
            continue
        kept.append((name, export_type(column_type) or column_type))
    return kept


def aligned_columns(
    columns: Sequence[tuple[str, str]], counterpart: Mapping[str, str]
) -> list[tuple[str, str]]:
    """``columns`` exported with their ``counterpart`` table's types where it has the column.

    ``isolated.pitches.miss_distance`` is VARCHAR (2020 has no bat tracking, so it is empty) while
    ``silver.pitches`` holds DOUBLE; exported alike, the two files union without turning it to text.
    """
    return [(name, counterpart.get(name, column_type)) for name, column_type in columns]


def select_sql(table: str, columns: Sequence[tuple[str, str]], original: Mapping[str, str]) -> str:
    """The query that exports ``table``'s ``columns`` (cast where the exported type differs)."""
    parts = []
    for name, column_type in columns:
        if original[name] == column_type:
            parts.append(quoted(name))
        else:
            parts.append(f"CAST({quoted(name)} AS {column_type}) AS {quoted(name)}")
    schema, name = table.split(".")
    return f"SELECT {', '.join(parts)} FROM {quoted(schema)}.{quoted(name)}"


def parquet_rows(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    """The number of rows in the Parquet file at ``path``, from its footer."""
    row = connection.execute(
        "SELECT coalesce(sum(num_rows), 0) FROM parquet_file_metadata(?)", [str(path)]
    ).fetchone()
    assert row is not None
    return int(row[0])


def write_table(
    connection: duckdb.DuckDBPyConnection, table: str, query: str, directory: Path
) -> Path:
    """Write ``query``'s rows to ``<directory>/<table>.parquet`` and return the file."""
    path = directory / f"{table}.parquet"
    connection.execute(
        f"COPY ({query}) TO '{path}' (FORMAT parquet, COMPRESSION zstd, "
        f"COMPRESSION_LEVEL {ZSTD_LEVEL})"
    )
    return path


def snapshot_tables(connection: duckdb.DuckDBPyConnection) -> list[tuple[str, int]]:
    """Every base table in the exported schemas, with its exact row count, in page order."""
    listed = connection.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() WHERE schema_name IN "
        f"({', '.join('?' for _ in SCHEMAS)})",
        list(SCHEMAS),
    ).fetchall()
    order = {schema: index for index, schema in enumerate(SCHEMAS)}
    tables = []
    for schema, name in sorted(listed, key=lambda row: (order[row[0]], row[1])):
        row = connection.execute(f"SELECT count(*) FROM {quoted(schema)}.{quoted(name)}").fetchone()
        assert row is not None
        tables.append((f"{schema}.{name}", int(row[0])))
    return tables


@contextmanager
def staged_directory(target: Path) -> Iterator[Path]:
    """An empty folder beside ``target`` that replaces it only when the block succeeds.

    When the block raises, ``target`` is left as it was and the new folder is removed. A folder
    left behind by a build that was killed is cleared first.
    """
    staging = target.with_name(f"{target.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        yield staging
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


STATCAST_CODES_SQL = """
SELECT DISTINCT team_id, code FROM (
    SELECT g.home_team_id AS team_id, p.home_team AS code
    FROM silver.pitches AS p JOIN silver.games AS g USING (game_pk)
    UNION ALL
    SELECT g.away_team_id, p.away_team
    FROM silver.pitches AS p JOIN silver.games AS g USING (game_pk))
ORDER BY team_id
"""


def statcast_codes(connection: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Each team's abbreviation in ``silver.pitches`` (``SF``), keyed by MLB team id.

    ``silver.games`` names teams in full, so the page needs these to filter pitches by team.
    A team with two abbreviations stops the build: the page would miss its other pitches.
    """
    codes: dict[str, str] = {}
    for team_id, code in connection.execute(STATCAST_CODES_SQL).fetchall():
        key = str(team_id)
        if key in codes:
            raise RuntimeError(f"team {key} has two Statcast codes: {codes[key]} and {code}")
        codes[key] = str(code)
    return codes


def page_facts(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """The pre-game column allowlist, team divisions and Statcast codes, for the game views.

    ``meta.feature_columns`` is the provenance allowlist the models are held to
    (``feature_sets.require_pre_game_features``); the ``meta`` schema itself is not exported.
    """
    allowed = connection.execute(
        "SELECT column_name FROM meta.feature_columns ORDER BY column_name"
    ).fetchall()
    if not allowed:
        raise RuntimeError("meta.feature_columns is empty: build it before the snapshot")
    return {
        "pre_game_columns": [str(row[0]) for row in allowed],
        "divisions": {str(team_id): division for team_id, division in DIVISIONS.items()},
        "statcast_codes": statcast_codes(connection),
    }


def described(connection: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """``table``'s columns and their DuckDB types, in order."""
    schema, name = table.split(".")
    rows = connection.execute(f"DESCRIBE {quoted(schema)}.{quoted(name)}").fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def table_entry(
    connection: duckdb.DuckDBPyConnection, table: str, rows: int, directory: Path
) -> dict[str, Any]:
    """Export ``table`` to ``directory`` and return its manifest entry.

    An isolated table takes its counterpart's exported types and column definitions. The build
    stops if the file's rows differ from the table's.
    """
    original = described(connection, table)
    dropped = DROPPED_COLUMNS.get(table, ())
    columns = export_columns(list(original.items()), dropped)
    counterpart = ISOLATED_COUNTERPARTS.get(table)
    if counterpart is not None:
        main_types = dict(export_columns(list(described(connection, counterpart).items()), ()))
        columns = aligned_columns(columns, main_types)
    definitions = table_definitions(counterpart or table, [column for column, _ in columns])
    path = write_table(connection, table, select_sql(table, columns, original), directory)
    written_rows = parquet_rows(connection, path)
    if written_rows != rows:
        raise RuntimeError(f"{table}: wrote {written_rows:,} rows of {rows:,}")
    size = path.stat().st_size
    return {
        "table": table,
        "schema": table.split(".")[0],
        "rows": rows,
        "bytes": size,
        "range_read": size > RANGE_READ_BYTES,
        "files": [path.name],
        "columns": [
            {
                "name": column,
                "type": column_type,
                "role": column_role(column_type),
                "definition": definitions[column],
            }
            for column, column_type in columns
        ],
        "dropped": list(dropped),
    }


def union_entry(view: str, parts: Sequence[Mapping[str, Any]], rows: int) -> dict[str, Any]:
    """The manifest entry of a union view: its parts' files, each with its own size.

    ``rows`` is the view's count in the warehouse; the build stops if it is not the parts' sum, or
    if the parts' columns differ (the page reads the files with ``union_by_name``).
    """
    if sum(int(part["rows"]) for part in parts) != rows:
        raise RuntimeError(f"{view}: {rows:,} rows, not the sum of {[p['table'] for p in parts]}")
    shapes = [[(c["name"], c["type"]) for c in part["columns"]] for part in parts]
    if any(shape != shapes[0] for shape in shapes):
        raise RuntimeError(f"{view}: its parts' columns differ")
    return {
        "table": view,
        "schema": view.split(".")[0],
        "rows": rows,
        "bytes": sum(int(part["bytes"]) for part in parts),
        "range_read": any(part["range_read"] for part in parts),
        "files": [file for part in parts for file in part["files"]],
        "parts": [
            {"file": part["files"][0], "bytes": part["bytes"], "range_read": part["range_read"]}
            for part in parts
        ],
        "union_of": [part["table"] for part in parts],
        "columns": parts[0]["columns"],
        "dropped": [],
    }


def union_entries(
    connection: duckdb.DuckDBPyConnection, exported: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """An entry for each view in ``UNION_VIEWS`` whose two parts were both exported."""
    entries = []
    for view, parts in UNION_VIEWS.items():
        if not all(part in exported for part in parts):
            continue
        schema, name = view.split(".")
        row = connection.execute(f"SELECT count(*) FROM {quoted(schema)}.{quoted(name)}").fetchone()
        assert row is not None
        entries.append(union_entry(view, [exported[part] for part in parts], int(row[0])))
    return entries


def games_through(connection: duckdb.DuckDBPyConnection) -> str:
    """The latest game's Eastern date as the page shows it (``09/27/2026``)."""
    row = connection.execute("SELECT max(CAST(game_date AS DATE)) FROM silver.games").fetchone()
    if row is None or row[0] is None:
        raise RuntimeError("silver.games holds no game: build the warehouse before the snapshot")
    return refreshed_label(row[0].isoformat())


def compute() -> DashboardData:
    """Export the snapshot and return its manifest.

    The previous snapshot is replaced only after every table has been exported and checked.
    """
    tables: list[dict[str, Any]] = []
    with staged_directory(PARQUET_DIRECTORY) as directory, connect(read_only=True) as connection:
        connection.execute("SET enable_progress_bar = false")
        for table, rows in snapshot_tables(connection):
            entry = table_entry(connection, table, rows, directory)
            tables.append(entry)
            print(f"{table}: {rows:,} rows, {entry['bytes'] / 1e6:.1f} MB")
        tables += union_entries(connection, {entry["table"]: entry for entry in tables})
        facts = {**page_facts(connection), "games_through": games_through(connection)}
    total = sum(table["bytes"] for table in tables if "union_of" not in table)
    print(f"snapshot: {len(tables)} tables, {total / 1e6:.1f} MB")
    return {
        "built": refresh_time(),
        "folder": PARQUET_FOLDER,
        "tables": tables,
        "left_out": [],
        "total_bytes": total,
        **facts,
    }


STABILITY_PAGE: Final = DASHBOARD_DIRECTORY / "stat_stability_dashboard.html"
"""The stability dashboard's built page, which the "Stat stability" tab shows in a frame."""


def stability_json(path: Path = STABILITY_PAGE) -> str:
    """The stability dashboard's page as a JSON string that is safe inside a ``<script>`` element.

    Raises:
        FileNotFoundError: If the stability dashboard has not been built.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is missing: python -m dashboards.build_stat_stability_dashboard builds it"
        )
    return script_safe_json(path.read_text(encoding="utf-8"))


def template() -> str:
    """The page without its data: the shared one with this dashboard's own files."""
    return page_template(LOOK, OWN_PAGE_FILES)


def page_html(data: DashboardData, embedded: str) -> str:
    """The finished page, with the stability dashboard (``embedded``: see :func:`stability_json`) in its tab."""
    return fill(template(), {"DATA": script_safe_json(data), "STABILITY_PAGE": embedded})


def save_page(data: DashboardData, embedded: str) -> None:
    """Write the finished page, with the health facts read from the warehouse anew."""
    data["health"] = read_health(data["tables"]).model_dump(mode="json")
    page = page_html(data, embedded)
    FILES.page.write_text(page, encoding="utf-8")
    print(f"wrote {FILES.page} ({len(page) // 1024} KB)")


def main() -> None:
    """Build the page from the warehouse, or from the saved data with ``--reuse``."""
    arguments = reuse_argument_parser(__doc__).parse_args()
    embedded = stability_json()  # first: a missing stability page must not cost a snapshot export
    save_page(compute_or_reuse(FILES, arguments.reuse, compute), embedded)


if __name__ == "__main__":
    main()
