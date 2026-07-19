"""Build a DuckDB warehouse from every project data file.

Materialises all source and derived data (the game-level CSVs, the 45 raw
Statcast files as one ``statcast`` table, the Statcast aggregate caches, and the
Retrosheet tables) into a single ``data/baseball.duckdb`` database, so the whole
dataset is queryable from one place with SQL.

Idempotent: re-running replaces the tables. The underlying Parquet/CSV files
remain the source of truth — this warehouse is a query layer built from them.

    python -m src.build_warehouse           # build / rebuild everything
    python -m src.build_warehouse --list    # just list existing tables
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import duckdb

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DB_PATH = DATA_DIR / "baseball.duckdb"

# Retrosheet parquet aliases that duplicate a canonical table — skip them.
_RS_SKIP = {"retrosheet_games", "retrosheet_events"}


def _load(con: duckdb.DuckDBPyConnection, table: str, select_sql: str) -> None:
    """Create-or-replace ``table`` from a SELECT and print its row count."""
    con.execute(f'CREATE OR REPLACE TABLE "{table}" AS {select_sql}')
    n = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    print(f"  {table:34} {n:>10,} rows")


def build(data_dir: Path = DATA_DIR, db_path: Path = DB_PATH) -> None:
    """Load every data file into the DuckDB warehouse."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))

    print(f"Building warehouse -> {db_path}\n")

    print("game-level CSV sources:")
    _load(con, "mlb_games", f"SELECT * FROM read_csv_auto('{data_dir}/MLB2021_2024New.csv')")
    _load(con, "mlb_games_v1", f"SELECT * FROM read_csv_auto('{data_dir}/MLB2021_2024.csv')")
    _load(con, "odds", f"SELECT * FROM read_csv_auto('{data_dir}/2024Test.csv')")
    _load(con, "agg_game_team", f"SELECT * FROM read_csv_auto('{data_dir}/agg_game_team.csv')")
    _load(con, "player_batted_ball_2024",
          f"SELECT * FROM read_csv_auto('{data_dir}/player_batted_ball_stats_2024.csv')")

    print("\nraw Statcast (45 files -> one table, streamed out-of-core):")
    _load(con, "statcast",
          f"SELECT * FROM read_csv_auto('{data_dir}/raw/statcast/*.csv', "
          f"union_by_name=true, sample_size=-1)")

    print("\nStatcast aggregate caches:")
    for p in sorted(glob.glob(f"{data_dir}/processed/*.parquet")):
        _load(con, Path(p).stem, f"SELECT * FROM read_parquet('{p}')")

    print("\nRetrosheet tables (prefixed rs_):")
    for p in sorted(glob.glob(f"{data_dir}/processed/retrosheet/*.parquet")):
        stem = Path(p).stem
        if stem in _RS_SKIP:
            continue
        _load(con, f"rs_{stem}", f"SELECT * FROM read_parquet('{p}')")
    _load(con, "game_crosswalk",
          f"SELECT * FROM read_csv_auto('{data_dir}/processed/retrosheet/game_crosswalk.csv')")

    odds_dir = data_dir / "processed" / "odds"
    if odds_dir.exists():
        print("\nBetting odds (built by src.odds_join):")
        for stem in ("odds_long", "odds_by_game", "mlb_with_odds"):
            p = odds_dir / f"{stem}.parquet"
            if p.exists():
                _load(con, stem, f"SELECT * FROM read_parquet('{p}')")

    _summary(con)
    con.close()


def _summary(con: duckdb.DuckDBPyConnection) -> None:
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    total = sum(con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables)
    print(f"\n{len(tables)} tables, {total:,} total rows")
    if DB_PATH.exists():
        print(f"warehouse size: {DB_PATH.stat().st_size / 1e6:.1f} MB  ({DB_PATH})")


def list_tables(db_path: Path = DB_PATH) -> None:
    if not db_path.exists():
        print("no warehouse yet — run `python -m src.build_warehouse` first")
        return
    con = duckdb.connect(str(db_path), read_only=True)
    for (t,) in con.execute("SHOW TABLES").fetchall():
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        print(f"  {t:34} {n:>10,} rows")
    con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the DuckDB warehouse from project data files")
    ap.add_argument("--list", action="store_true", help="list existing tables and exit")
    args = ap.parse_args(argv)
    if args.list:
        list_tables()
    else:
        build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
