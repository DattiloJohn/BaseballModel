"""Layered DuckDB warehouse — the single source of truth for the pipeline.

Replaces the old ``build_warehouse.py`` mirror (which copied files into DuckDB
one-way and silently drifted out of sync). Here DuckDB *is* the store: external
files are ingested once into ``bronze``, and every downstream layer is derived
inside the database.

Layers
------
bronze    Raw, as-received, immutable. Only type coercion needed to load.
silver    Cleaned/standardised/deduplicated. Conformed keys. No feature logic.
gold      Aggregated baseball analytics. No lag/leakage semantics yet.
platinum  Model-ready features — pre-first-pitch only, leakage-free.
meta      Run history, ingest log, data-quality results (the freshness contract).

CLI
---
    python -m src.warehouse --layers bronze silver gold
    python -m src.warehouse --layers all
    python -m src.warehouse --list
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

LANDING_STATCAST = DATA_DIR / "raw" / "statcast" / "*.csv"
RETRO_DIR = DATA_DIR / "processed" / "retrosheet"

# Where each bronze table is (re)populated from — no CSV intermediates remain:
#   bronze.statcast_pitches   Savant landing files (this module, below)
#   bronze.mlb_boxscore       python -m src.fetch_mlb_games   (MLB Stats API)
#   bronze.retro_*            python -m src.retrosheet.pipeline / .events
# Odds come from the SBR scraper feed via src/odds_join.py -> silver.odds_book_lines
# and gold.odds_by_game; there is no separate raw-odds bronze table.

SCHEMAS = ("bronze", "silver", "gold", "platinum", "meta")

# Layer dependency order — each layer is derived from the one before it.
LAYER_ORDER = ("bronze", "silver", "gold", "platinum")

# Source files whose contents define how silver/gold/platinum are computed. If any
# of these changes, every derived layer is stale even though the raw data did not
# move. This is what makes "a function changed" a rebuild trigger, not just "new
# data arrived".
_CODE_FILES = ("warehouse.py", "data_pipeline.py", "functions.py", "teams.py")

# Which sources actually determine each layer. Scoped per layer so that editing a
# sabermetric formula invalidates gold/platinum but NOT bronze — bronze is a raw
# load and does not depend on functions.py. Over-triggering would force pointless
# rebuilds of the 6.8M-row pitch table.
_LAYER_CODE_FILES = {
    "bronze":   ("warehouse.py",),
    "silver":   ("warehouse.py",),
    "gold":     ("warehouse.py", "data_pipeline.py", "functions.py", "teams.py"),
    "platinum": ("warehouse.py", "data_pipeline.py", "functions.py", "teams.py"),
}


def code_fingerprint(layer: str | None = None) -> str:
    """Short hash over the sources that determine ``layer`` (all of them if None)."""
    import hashlib
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in sorted(_LAYER_CODE_FILES.get(layer, _CODE_FILES)):
        p = here / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Connection & bootstrap
# ---------------------------------------------------------------------------
def connect(read_only: bool = False, path: Path = WAREHOUSE_PATH) -> duckdb.DuckDBPyConnection:
    """Open the warehouse. ``read_only=True`` for consumers (never blocks writers)."""
    if read_only and not path.exists():
        raise FileNotFoundError(f"warehouse not built yet: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def bootstrap(con: duckdb.DuckDBPyConnection) -> None:
    """Create schemas, reusable macros, and the meta (contract) tables."""
    for s in SCHEMAS:
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")

    # Macros replace helpers previously scattered across Python modules.
    con.execute("CREATE OR REPLACE MACRO safe_div(n, d) AS "
                "CASE WHEN d IS NULL OR d = 0 THEN NULL ELSE n / d END")
    con.execute("CREATE OR REPLACE MACRO american_to_prob(o) AS "
                "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 100.0/(o+100.0) "
                "ELSE (-o)/((-o)+100.0) END")
    con.execute("CREATE OR REPLACE MACRO american_to_decimal(o) AS "
                "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 1 + o/100.0 "
                "ELSE 1 + 100.0/(-o) END")
    # Statcast spray angle: negative = left field, positive = right field.
    con.execute("CREATE OR REPLACE MACRO spray_angle(hc_x, hc_y) AS "
                "degrees(atan2(hc_x - 125.42, 198.27 - hc_y))")
    # Innings pitched are recorded in thirds (5.1 = 5 1/3, 5.2 = 5 2/3), so the
    # raw float is not a decimal. SQL mirror of functions.ip_to_decimal.
    con.execute("CREATE OR REPLACE MACRO ip_to_decimal(ip) AS "
                "CASE WHEN ip IS NULL THEN NULL "
                "ELSE floor(ip) + round(ip - floor(ip), 1) * 10.0 / 3.0 END")

    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.pipeline_run (
            run_id BIGINT, layer VARCHAR, table_name VARCHAR,
            rows_out BIGINT, max_game_date DATE,
            started_at TIMESTAMP, ended_at TIMESTAMP,
            status VARCHAR, error VARCHAR
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.ingest_log (
            source VARCHAR, detail VARCHAR, rows BIGINT, loaded_at TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.dq_results (
            run_id BIGINT, table_name VARCHAR, check_name VARCHAR,
            passed BOOLEAN, detail VARCHAR, checked_at TIMESTAMP
        )""")
    # One row per table: what it holds and which code version produced it.
    # This is the freshness contract — see freshness_report() / ensure_fresh().
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.build_state (
            table_name VARCHAR PRIMARY KEY,
            layer VARCHAR,
            rows BIGINT,
            code_fingerprint VARCHAR,
            built_at TIMESTAMP
        )""")


def record_build(con, layer: str, table: str) -> None:
    """Upsert this table's row count, code fingerprint and build time."""
    con.execute("CREATE SCHEMA IF NOT EXISTS meta")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.build_state (
            table_name VARCHAR PRIMARY KEY, layer VARCHAR, rows BIGINT,
            code_fingerprint VARCHAR, built_at TIMESTAMP)""")
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    con.execute("DELETE FROM meta.build_state WHERE table_name = ?", [table])
    con.execute("INSERT INTO meta.build_state VALUES (?,?,?,?,now())",
                [table, layer, n, code_fingerprint(layer)])


def freshness_report(con) -> list[dict]:
    """Return one row per layer describing whether it is up to date.

    A layer is stale when it has never been built, when the transform code has
    changed since it was built, or when an upstream layer was rebuilt after it.
    """
    has_state = con.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema='meta' AND table_name='build_state'").fetchone()[0]
    if not has_state:
        return [{"layer": l, "status": "MISSING",
                 "reason": "build tracking not initialised — run a full build"}
                for l in LAYER_ORDER]
    state = {}
    for layer in LAYER_ORDER:
        row = con.execute(
            "SELECT min(built_at), max(built_at), "
            "       count(*) FILTER (WHERE code_fingerprint <> ?) "
            "FROM meta.build_state WHERE layer = ?",
            [code_fingerprint(layer), layer]).fetchone()
        if row and row[0] is not None:
            state[layer] = (layer, row[0], row[1], row[2])
    out, newest_upstream = [], None
    for layer in LAYER_ORDER:
        row = state.get(layer)
        if row is None:
            out.append({"layer": layer, "status": "MISSING",
                        "reason": "never built (or built before tracking existed)"})
            continue
        _, oldest, newest, stale_code = row
        reason, status = "", "ok"
        if stale_code:
            status, reason = "STALE", f"{stale_code} table(s) built with different code"
        elif newest_upstream is not None and oldest < newest_upstream:
            status, reason = "STALE", "upstream layer rebuilt more recently"
        out.append({"layer": layer, "status": status, "reason": reason,
                    "built_at": newest})
        newest_upstream = newest if newest_upstream is None else max(newest_upstream, newest)
    return out


def stale_layers(con) -> list[str]:
    """Layers that need rebuilding, in dependency order."""
    rep = {r["layer"]: r["status"] for r in freshness_report(con)}
    stale, seen_stale = [], False
    for layer in LAYER_ORDER:
        if rep.get(layer) in ("STALE", "MISSING") or seen_stale:
            # once a layer is stale, everything downstream of it is too
            seen_stale = True
            stale.append(layer)
    return stale


def _record(con, run_id: int, layer: str, table: str, started: float,
            date_col: str | None = "game_date") -> None:
    """Write a row to meta.pipeline_run — the freshness contract."""
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    maxd = None
    if date_col:
        try:
            maxd = con.execute(
                f"SELECT max(CAST({date_col} AS DATE)) FROM {table}").fetchone()[0]
        except duckdb.Error:
            maxd = None
    con.execute(
        "INSERT INTO meta.pipeline_run VALUES (?,?,?,?,?,?,?,?,?)",
        [run_id, layer, table, n, maxd,
         __import__("datetime").datetime.fromtimestamp(started),
         __import__("datetime").datetime.now(), "success", None])
    record_build(con, layer, table)
    print(f"  {table:38} {n:>10,} rows  ({time.time()-started:.1f}s)")


# ---------------------------------------------------------------------------
# BRONZE — raw, as received, ingested once
# ---------------------------------------------------------------------------
def build_bronze(con: duckdb.DuckDBPyConnection, run_id: int) -> None:
    print("\nBRONZE (raw, as-received)")

    # Statcast landing files are disposable once ingested, so their absence means
    # "already loaded", not "broken" — skip rather than clobber a populated table.
    files = glob.glob(str(LANDING_STATCAST))
    if files:
        t = time.time()
        con.execute(f"""
            CREATE OR REPLACE TABLE bronze.statcast_pitches AS
            SELECT *, CAST(game_date AS DATE) AS _game_date, now() AS _ingested_at
            FROM read_csv_auto('{LANDING_STATCAST}', union_by_name=true, sample_size=-1)
            ORDER BY CAST(game_date AS DATE), game_pk, at_bat_number, pitch_number
        """)
        _record(con, run_id, "bronze", "bronze.statcast_pitches", t)
        con.execute("INSERT INTO meta.ingest_log SELECT 'statcast', ?, "
                    "(SELECT COUNT(*) FROM bronze.statcast_pitches), now()",
                    [f"{len(files)} landing files"])
    else:
        print(f"  (no Statcast landing files at {LANDING_STATCAST} — keeping existing table)")
        # Landing files are disposable; an already-ingested bronze is *current*,
        # so track it rather than leaving it permanently "never built".
        for t in ("statcast_pitches", "mlb_boxscore"):
            if con.execute("SELECT count(*) FROM information_schema.tables "
                           "WHERE table_schema='bronze' AND table_name=?", [t]).fetchone()[0]:
                record_build(con, "bronze", f"bronze.{t}")
        for (t,) in con.execute("SELECT table_name FROM information_schema.tables "
                                "WHERE table_schema='bronze' AND table_name LIKE 'retro_%'").fetchall():
            record_build(con, "bronze", f"bronze.{t}")

    # bronze.mlb_boxscore is loaded by `python -m src.fetch_mlb_games` straight from
    # the MLB Stats API (idempotent upsert), not rebuilt from a CSV here.

    # Retrosheet parquet -> bronze (parse step stays in Python; ZIP/txt is its input)
    for p in sorted(glob.glob(str(RETRO_DIR / "*.parquet"))):
        stem = Path(p).stem
        if stem in {"retrosheet_games", "retrosheet_events"}:
            continue  # duplicate aliases of games/events
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]
        if n == 0:
            print(f"  (skipping empty retrosheet table: {stem})")
            continue
        t = time.time()
        con.execute(f"CREATE OR REPLACE TABLE bronze.retro_{stem} AS "
                    f"SELECT * FROM read_parquet('{p}')")
        _record(con, run_id, "bronze", f"bronze.retro_{stem}", t, date_col=None)


# ---------------------------------------------------------------------------
# SILVER — cleaned, conformed, deduplicated. No feature logic.
# ---------------------------------------------------------------------------
def build_silver(con: duckdb.DuckDBPyConnection, run_id: int) -> None:
    print("\nSILVER (cleaned / conformed)")

    # Canonical game spine. game_pk is THE key every source maps to.
    t = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE silver.games (
            game_pk INTEGER PRIMARY KEY,
            game_date TIMESTAMP,
            local_date DATE,
            season SMALLINT,
            home_team VARCHAR, away_team VARCHAR,
            home_team_id INTEGER, away_team_id INTEGER,
            home_score SMALLINT, away_score SMALLINT,
            is_tie BOOLEAN
        )""")
    con.execute("""
        INSERT INTO silver.games
        SELECT game_pk,
               CAST(game_date AS TIMESTAMP)                         AS game_date,
               -- Park-local calendar date: every MLB park is behind UTC, so the
               -- US-Eastern date reproduces it (a 00:37Z start is the prior day).
               CAST(CAST(game_date AS TIMESTAMPTZ)
                    AT TIME ZONE 'America/New_York' AS DATE)        AS local_date,
               CAST(season_x AS SMALLINT)                           AS season,
               home_name, away_name,
               CAST(home_id AS INTEGER), CAST(away_id AS INTEGER),
               CAST(home_score AS SMALLINT), CAST(away_score AS SMALLINT),
               home_score = away_score                              AS is_tie
        FROM (
            SELECT *, row_number() OVER (PARTITION BY game_pk ORDER BY game_date) rn
            FROM bronze.mlb_boxscore
        ) WHERE rn = 1
        ORDER BY game_date, game_pk
    """)
    _record(con, run_id, "silver", "silver.games", t)

    # Team dimension derived from the spine (franchise renames appear as rows).
    t = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE silver.teams AS
        SELECT team_id, team_name, min(season) AS first_season, max(season) AS last_season
        FROM (
            SELECT home_team_id AS team_id, home_team AS team_name, season FROM silver.games
            UNION ALL
            SELECT away_team_id, away_team, season FROM silver.games
        ) GROUP BY 1, 2 ORDER BY 1, 3
    """)
    _record(con, run_id, "silver", "silver.teams", t, date_col=None)

    # One row per team-game — the grain every team-level aggregate joins on.
    t = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE silver.team_game AS
        SELECT game_pk, local_date, season, home_team_id AS team_id, away_team_id AS opponent_id,
               home_team AS team_name, away_team AS opponent_name, TRUE AS is_home,
               home_score AS runs_scored, away_score AS runs_allowed
        FROM silver.games
        UNION ALL
        SELECT game_pk, local_date, season, away_team_id, home_team_id,
               away_team, home_team, FALSE,
               away_score, home_score
        FROM silver.games
        ORDER BY team_id, local_date, game_pk
    """)
    _record(con, run_id, "silver", "silver.team_game", t, date_col="local_date")

    # Boxscore facts kept separate from the spine (wide, source-shaped).
    t = time.time()
    cols = [r[0] for r in con.execute("DESCRIBE bronze.mlb_boxscore").fetchall()]
    keep = [c for c in cols if c.startswith(("homeSP_", "awaySP_", "homeBatting", "awayBatting",
                                             "homePitching", "awayPitching"))]
    # Innings pitched land in baseball .1/.2 notation; silver is the cleaned layer,
    # so it publishes true decimal innings. Conversion is a silver concern —
    # bronze keeps the source value verbatim.
    from src.functions import IP_COLUMNS
    sel = ", ".join(f'ip_to_decimal("{c}") AS "{c}"' if c in IP_COLUMNS else f'"{c}"'
                    for c in keep)
    con.execute(f"""
        CREATE OR REPLACE TABLE silver.game_boxscore AS
        SELECT game_pk, {sel}
        FROM (SELECT *, row_number() OVER (PARTITION BY game_pk ORDER BY game_date) rn
              FROM bronze.mlb_boxscore) WHERE rn = 1
    """)
    _record(con, run_id, "silver", "silver.game_boxscore", t, date_col=None)

    # Statcast pitches conformed to the spine; drops spring training / postseason
    # and any pitch whose game is not a regular-season game in silver.games.
    t = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE silver.pitches AS
        SELECT p.*
        FROM bronze.statcast_pitches p
        JOIN silver.games g USING (game_pk)
        ORDER BY p._game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """)
    _record(con, run_id, "silver", "silver.pitches", t, date_col="_game_date")

    # Retrosheet crosswalk (single copy — the old warehouse held two).
    cw = RETRO_DIR / "game_crosswalk.parquet"
    if cw.exists():
        t = time.time()
        con.execute(f"CREATE OR REPLACE TABLE silver.game_crosswalk AS "
                    f"SELECT * FROM read_parquet('{cw}')")
        _record(con, run_id, "silver", "silver.game_crosswalk", t, date_col=None)

    # silver.odds_book_lines is written directly by src/odds_join.py
    # (together with gold.odds_by_game and platinum.game_odds).


# ---------------------------------------------------------------------------
# GOLD — aggregated analytics (no lag semantics)
# ---------------------------------------------------------------------------
def build_gold(con: duckdb.DuckDBPyConnection, run_id: int) -> None:
    print("\nGOLD (aggregated analytics)")

    # Derived in SQL from bronze — no longer ingested from agg_game_team.csv.
    from src import data_pipeline as dp
    t = time.time()
    df = dp.build_team_game_statcast(con=con)
    con.register("_tgs", df)
    con.execute("CREATE OR REPLACE TABLE gold.team_game_statcast AS SELECT * FROM _tgs")
    con.unregister("_tgs")
    _record(con, run_id, "gold", "gold.team_game_statcast", t)

    # team_batting_statcast / sp_game_statcast / sp_platoon are materialised on
    # demand by data_pipeline._load_gold (SQL over bronze) during the platinum
    # build — they are no longer read from parquet.

# ---------------------------------------------------------------------------
# PLATINUM — model features (pre-first-pitch only) + serving views
# ---------------------------------------------------------------------------
# Identifiers and scheduling facts that are known before first pitch. Everything
# else inherited from the box score describes how the game actually went.
SAFE_ID_COLUMNS = (
    "game_pk", "game_id", "gamePk", "game_date", "season_x",
    "home_id", "away_id", "home_name", "away_name",
    "homeSP_ID", "awaySP_ID", "homeSP_name", "awaySP_name",
)


def feature_columns(mlb_columns, raw_columns) -> list[str]:
    """Split the feature frame into pre-first-pitch columns, by provenance.

    Every column the feature pipeline *creates* is lagged by construction (the
    rolling blocks shift by one game, rest/bullpen/pythagorean/SP blocks all
    lag their inputs). Every column it *inherits* from ``bronze.mlb_boxscore``
    describes the completed game — final scores, box-score lines, and the
    per-game Statcast aggregates (``home_barrel_count``, ``away_total_launch_speed``
    and ~60 siblings).

    Deriving the allowlist from that provenance rule, rather than blocklisting
    known-bad names, means a new raw column added upstream is excluded by
    default instead of silently becoming available as a perfect predictor.
    """
    raw = set(raw_columns)
    engineered = [c for c in mlb_columns if c not in raw]
    ids = [c for c in SAFE_ID_COLUMNS if c in mlb_columns]
    return ids + engineered



def build_platinum(con: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Materialise the engineered feature frame and publish serving views.

    The feature maths still lives in ``data_pipeline`` (pandas); this persists
    its output so the modelling dataset is inspectable, diffable and servable
    instead of existing only in memory.
    """
    print("\nPLATINUM (model features)")
    from src import data_pipeline as dp  # local import: heavy, builds the frame

    t = time.time()
    # Pass our connection down: DuckDB rejects a second handle to the same file
    # with a different config, so the feature build must reuse this one.
    arts = dp.build_dataset(con=con)
    mlb, mlb_raw = arts["MLB"], arts["MLB_raw"]
    con.register("_mlb_features", mlb)
    con.execute("CREATE OR REPLACE TABLE platinum.game_features AS "
                "SELECT *, now() AS _built_at FROM _mlb_features")
    con.unregister("_mlb_features")
    _record(con, run_id, "platinum", "platinum.game_features", t)

    # platinum.game_features stays wide on purpose — it is the inspectable,
    # diffable artefact, and debugging a feature means comparing it against what
    # actually happened. The *serving* views below are the leakage boundary.
    feats = feature_columns(list(mlb.columns), list(mlb_raw.columns))
    feat_sql = ", ".join(f'f."{c}"' for c in feats)

    # Publish the contract so it is queryable, testable, and diffable across builds
    # instead of living only inside this function.
    con.execute("CREATE OR REPLACE TABLE meta.feature_columns AS "
                "SELECT * FROM (VALUES " +
                ", ".join(f"('{c}')" for c in feats) + ") AS t(column_name)")

    # Features only: no final scores, no box-score lines, no completed-game
    # Statcast aggregates. Safe to hand to select_dtypes(np.number).
    con.execute(f"""
        CREATE OR REPLACE VIEW platinum.training_features AS
        SELECT {feat_sql}
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE NOT g.is_tie
          AND month(g.local_date) NOT IN (3, 4, 5)
    """)
    # Outcomes live here, joined on game_pk when you need them.
    con.execute("""
        CREATE OR REPLACE VIEW platinum.training_labels AS
        SELECT g.game_pk,
               CAST(g.home_score > g.away_score AS TINYINT) AS is_win_home,
               g.home_score, g.away_score, g.local_date, g.season
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE NOT g.is_tie
          AND month(g.local_date) NOT IN (3, 4, 5)
    """)
    # Kept for callers that want one frame: features + the binary label only.
    con.execute("""
        CREATE OR REPLACE VIEW platinum.training_set AS
        SELECT f.*, l.is_win_home
        FROM platinum.training_features f
        JOIN platinum.training_labels l USING (game_pk)
    """)
    con.execute(f"""
        CREATE OR REPLACE VIEW platinum.inference_set AS
        SELECT {feat_sql}
        FROM platinum.game_features f
        JOIN silver.games g USING (game_pk)
        WHERE g.local_date >= current_date
    """)
    n = con.execute("SELECT COUNT(*) FROM platinum.training_set").fetchone()[0]
    dropped = len(mlb.columns) - len(feats)
    print(f"  platinum.training_features (view)       {n:>10,} rows  "
          f"({len(feats)} cols; {dropped} post-game cols withheld)")
    print(f"  platinum.training_labels (view)         {n:>10,} rows")
    print(f"  platinum.training_set (view)            {n:>10,} rows")
    print(f"  platinum.inference_set (view)           (date-filtered)")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
BUILDERS = {"bronze": build_bronze, "silver": build_silver,
            "gold": build_gold, "platinum": build_platinum}


def build(layers=("bronze", "silver", "gold"), path: Path = WAREHOUSE_PATH,
          auto: bool = False) -> None:
    """Build the given layers. With ``auto=True`` only stale layers are rebuilt."""
    con = connect(path=path)
    bootstrap(con)
    run_id = int(time.time())
    if auto:
        layers = tuple(l for l in stale_layers(con) if l in layers or True)
        if not layers:
            print("warehouse is up to date — nothing to rebuild")
            summarise(con); con.close(); return
        print(f"stale layers detected: {', '.join(layers)}")
    print(f"Building warehouse -> {path}  (run_id={run_id})  code={code_fingerprint()}")
    for layer in layers:
        BUILDERS[layer](con, run_id)
    summarise(con)
    con.close()


def ensure_fresh(path: Path = WAREHOUSE_PATH) -> list[str]:
    """Rebuild whatever is stale. Safe to call before training/inference."""
    con = connect(read_only=True, path=path)
    try:
        stale = stale_layers(con)
    finally:
        con.close()
    if stale:
        build(tuple(stale), path=path)
    return stale


def summarise(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute("""
        SELECT table_schema, count(*) AS tables
        FROM information_schema.tables
        WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    print("\nlayers:", ", ".join(f"{s}={n}" for s, n in rows))


def list_tables(path: Path = WAREHOUSE_PATH) -> None:
    con = connect(read_only=True, path=path)
    for schema, name, ttype in con.execute("""
            SELECT table_schema, table_name, table_type FROM information_schema.tables
            WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
            ORDER BY 1, 2""").fetchall():
        n = con.execute(f'SELECT COUNT(*) FROM "{schema}"."{name}"').fetchone()[0]
        kind = "view" if ttype == "VIEW" else ""
        print(f"  {schema+'.'+name:44} {n:>10,} {kind}")
    con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the layered DuckDB warehouse")
    ap.add_argument("--layers", nargs="+", default=["bronze", "silver", "gold"],
                    choices=["bronze", "silver", "gold", "platinum", "all"])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="report which layers are stale and exit")
    ap.add_argument("--auto", action="store_true",
                    help="rebuild only the layers that are stale")
    args = ap.parse_args(argv)
    if args.list:
        list_tables()
        return 0
    if args.check:
        con = connect(read_only=True)
        try:
            print(f"code fingerprint: {code_fingerprint()}\n")
            rows = freshness_report(con)
        finally:
            con.close()
        for r in rows:
            mark = " OK  " if r["status"] == "ok" else "STALE"
            print(f"  [{mark}] {r['layer']:9} {r.get('reason','')}")
        stale = [r["layer"] for r in rows if r["status"] != "ok"]
        print("\nup to date" if not stale
              else f"\nrebuild with: python -m src.warehouse --auto")
        return 1 if stale else 0
    if args.auto:
        build(tuple(LAYER_ORDER), auto=True)
        return 0
    layers = ["bronze", "silver", "gold", "platinum"] if "all" in args.layers else args.layers
    build(tuple(layers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
