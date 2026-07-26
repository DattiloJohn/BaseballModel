"""Canonical player-identity crosswalk — the single source of truth for player IDs.

The player analog of ``teams.py``. Three player-ID namespaces have to be
reconciled across this project:

===============  ==========================  ==========================
namespace        example                     used by
===============  ==========================  ==========================
MLBAM id         ``545361`` (int)            Statcast (``batter``/``pitcher``),
                                             MLB Stats API (``personId``)
Retrosheet id    ``troutmi01`` -> ``troum001`` Retrosheet lineups/events
FanGraphs id     ``10155``                   FanGraphs (optional, §6 of the redesign)
===============  ==========================  ==========================

MLBAM is the key every downstream table joins on (Statcast and the MLB API both
already speak it). Retrosheet is the odd one out — its ``player_id`` (e.g.
``troum001``) does not join to anything until it passes through here. This module
ingests the Chadwick Bureau *register* (the same public crosswalk
``pybaseball.chadwick_register`` wraps) once into ``bronze.chadwick_register`` and
conforms it to ``silver.player_xwalk``, keyed and uniqueness-enforced on
``mlbam_id``.

Chadwick carries **no handedness** (``bats``/``throws``); those are derived later
from Statcast's ``stand``/``p_throws`` in silver, not here.

CLI
---
    python -m src.player_xwalk            # ingest bronze + build silver.player_xwalk
    python -m src.player_xwalk --refresh  # re-download the register (weekly cadence)
    python -m src.player_xwalk --check     # print row counts + uniqueness, no writes
"""
from __future__ import annotations

import argparse
import ssl
import sys
import time
import urllib.request

import pandas as pd

from src.warehouse import connect, record_build

# The register is sharded into 16 files people-0.csv … people-f.csv, by the first
# hex character of key_uuid. We only keep the id/bio columns the pipeline needs.
_REGISTER_BASE = "https://raw.githubusercontent.com/chadwickbureau/register/master/data"
_SHARDS = "0123456789abcdef"

# Source column -> conformed silver column. Order defines silver.player_xwalk.
_XWALK_COLUMNS = {
    "key_mlbam": "mlbam_id",
    "key_retro": "retro_id",
    "key_fangraphs": "fangraphs_id",
    "key_bbref": "bbref_id",
    "name_first": "name_first",
    "name_last": "name_last",
    "birth_year": "birth_year",
    "mlb_played_first": "mlb_first_year",
    "mlb_played_last": "mlb_last_year",
}


def _ssl_context() -> ssl.SSLContext:
    """CA context that works on macOS framework Python (which lacks system CAs).

    Prefer certifi's bundle; fall back to the platform default if certifi is
    absent. Mirrors why pybaseball can reach the same host while a bare urllib
    call fails with CERTIFICATE_VERIFY_FAILED.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ModuleNotFoundError:
        return ssl.create_default_context()


def download_register(timeout: int = 90) -> pd.DataFrame:
    """Download and concatenate the 16 Chadwick register shards.

    Returns the raw, as-received frame (all 40 source columns) so the bronze
    load stays faithful to the source; column selection happens in silver.
    """
    ctx = _ssl_context()
    frames = []
    for shard in _SHARDS:
        url = f"{_REGISTER_BASE}/people-{shard}.csv"
        with urllib.request.urlopen(url, timeout=timeout, context=ctx) as resp:
            # low_memory=False: the register mixes ints and blanks in id columns,
            # so let pandas infer per-column once over the whole shard.
            frames.append(pd.read_csv(resp, dtype=str, low_memory=False))
    reg = pd.concat(frames, ignore_index=True)
    return reg


def ingest_chadwick(con, refresh: bool = False) -> int:
    """Load the register into ``bronze.chadwick_register`` (idempotent).

    Skips the download when the table already exists unless ``refresh=True`` —
    the register only changes when players debut, so a weekly refresh is plenty
    and re-running is otherwise a no-op (matching fetch_mlb_games' contract).
    """
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    exists = con.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema='bronze' AND table_name='chadwick_register'"
    ).fetchone()[0]
    if exists and not refresh:
        n = con.execute("SELECT count(*) FROM bronze.chadwick_register").fetchone()[0]
        print(f"  bronze.chadwick_register already present ({n:,} rows) — "
              f"use --refresh to re-download")
        return n

    t = time.time()
    reg = download_register()
    con.register("_reg", reg)
    con.execute("CREATE OR REPLACE TABLE bronze.chadwick_register AS "
                "SELECT *, now() AS _ingested_at FROM _reg")
    con.unregister("_reg")
    n = con.execute("SELECT count(*) FROM bronze.chadwick_register").fetchone()[0]
    record_build(con, "bronze", "bronze.chadwick_register")
    con.execute("CREATE TABLE IF NOT EXISTS meta.ingest_log "
                "(source VARCHAR, detail VARCHAR, rows BIGINT, loaded_at TIMESTAMP)")
    con.execute("INSERT INTO meta.ingest_log VALUES ('chadwick_register', ?, ?, now())",
                [f"{len(_SHARDS)} shards", n])
    print(f"  bronze.chadwick_register {n:>10,} rows  ({time.time()-t:.1f}s)")
    return n


def build_player_xwalk(con) -> int:
    """Conform the register to ``silver.player_xwalk``, keyed on ``mlbam_id``.

    Keeps only rows that carry an MLBAM id (everything downstream joins on it) and
    that appear in an MLB context (``mlb_played_last`` present) — that drops
    minor-league-only and non-MLB people, keeping the crosswalk to the ~23K
    players who can actually appear in a game. Deduplicates defensively so the
    PRIMARY KEY on ``mlbam_id`` always holds.
    """
    sel = ",\n               ".join(
        # ids stay text except mlbam_id, which is the integer key Statcast/MLB use
        (f"TRY_CAST(key_mlbam AS BIGINT) AS mlbam_id" if src == "key_mlbam"
         else f"CAST({src} AS INTEGER) AS {dst}" if dst in ("birth_year", "mlb_first_year", "mlb_last_year")
         else f"NULLIF(CAST({src} AS VARCHAR), '') AS {dst}")
        for src, dst in _XWALK_COLUMNS.items()
    )
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.execute(f"""
        CREATE OR REPLACE TABLE silver.player_xwalk (
            mlbam_id BIGINT PRIMARY KEY,
            retro_id VARCHAR, fangraphs_id VARCHAR, bbref_id VARCHAR,
            name_first VARCHAR, name_last VARCHAR,
            birth_year INTEGER, mlb_first_year INTEGER, mlb_last_year INTEGER
        )""")
    xwalk_cols = ", ".join(_XWALK_COLUMNS.values())
    con.execute(f"""
        INSERT INTO silver.player_xwalk
        WITH conformed AS (
            SELECT {sel}
            FROM bronze.chadwick_register
            WHERE key_mlbam IS NOT NULL AND key_mlbam <> ''
              AND mlb_played_last IS NOT NULL AND mlb_played_last <> ''
        )
        SELECT {xwalk_cols} FROM (
            -- one row per mlbam_id; on the rare duplicate keep the most complete
            SELECT *, row_number() OVER (
                PARTITION BY mlbam_id
                ORDER BY (retro_id IS NOT NULL) DESC, mlb_last_year DESC NULLS LAST
            ) AS rn
            FROM conformed
            WHERE mlbam_id IS NOT NULL
        ) WHERE rn = 1
    """)
    n = con.execute("SELECT count(*) FROM silver.player_xwalk").fetchone()[0]
    record_build(con, "silver", "silver.player_xwalk")
    print(f"  silver.player_xwalk      {n:>10,} rows")
    return n


def check_uniqueness(con) -> dict:
    """Data-quality checks on the crosswalk. Returns a dict of results.

    P0: mlbam_id is unique (the PK guarantees it, but we assert anyway so a
    regression surfaces as a failed check, not a silent PK swallow).
    P1: retro_id collisions — two MLBAM ids sharing one retro_id would corrupt
    every Retrosheet join, so surface (don't hard-fail: a handful exist upstream).
    """
    total = con.execute("SELECT count(*) FROM silver.player_xwalk").fetchone()[0]
    dup_mlbam = con.execute(
        "SELECT count(*) FROM (SELECT mlbam_id FROM silver.player_xwalk "
        "GROUP BY mlbam_id HAVING count(*) > 1)").fetchone()[0]
    dup_retro = con.execute(
        "SELECT count(*) FROM (SELECT retro_id FROM silver.player_xwalk "
        "WHERE retro_id IS NOT NULL GROUP BY retro_id HAVING count(*) > 1)").fetchone()[0]
    have_retro = con.execute(
        "SELECT count(*) FROM silver.player_xwalk WHERE retro_id IS NOT NULL").fetchone()[0]
    return {"rows": total, "dup_mlbam_id": dup_mlbam,
            "dup_retro_id": dup_retro, "with_retro_id": have_retro}


def coverage_report(con) -> dict:
    """How many players the pipeline actually references resolve via the crosswalk.

    The real test of the crosswalk is join coverage, not row count: every
    ``batter``/``pitcher`` in silver.pitches and every ``player_id`` in
    retro_lineups should resolve. Reports the gap so unresolved ids are visible.
    """
    out = {}
    def _has(schema, tbl):
        return con.execute("SELECT count(*) FROM information_schema.tables "
                           "WHERE table_schema=? AND table_name=?",
                           [schema, tbl]).fetchone()[0]
    if _has("silver", "pitches"):
        out["statcast_batters_total"] = con.execute(
            "SELECT count(DISTINCT batter) FROM silver.pitches").fetchone()[0]
        out["statcast_batters_unmatched"] = con.execute(
            "SELECT count(DISTINCT p.batter) FROM silver.pitches p "
            "LEFT JOIN silver.player_xwalk x ON p.batter = x.mlbam_id "
            "WHERE x.mlbam_id IS NULL").fetchone()[0]
    if _has("bronze", "retro_lineups"):
        out["retro_players_total"] = con.execute(
            "SELECT count(DISTINCT player_id) FROM bronze.retro_lineups").fetchone()[0]
        out["retro_players_unmatched"] = con.execute(
            "SELECT count(DISTINCT l.player_id) FROM bronze.retro_lineups l "
            "LEFT JOIN silver.player_xwalk x ON l.player_id = x.retro_id "
            "WHERE x.retro_id IS NULL").fetchone()[0]
    return out


def build(refresh: bool = False) -> None:
    """Full build: ingest register -> conform crosswalk -> report checks."""
    con = connect()
    try:
        print("Player-ID crosswalk build")
        ingest_chadwick(con, refresh=refresh)
        build_player_xwalk(con)
        checks = check_uniqueness(con)
        cov = coverage_report(con)
        print("\n  uniqueness:", checks)
        print("  coverage:  ", cov)
        assert checks["dup_mlbam_id"] == 0, "mlbam_id is not unique in silver.player_xwalk"
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the player-ID crosswalk")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download the Chadwick register (else reuse bronze)")
    ap.add_argument("--check", action="store_true",
                    help="print row counts + uniqueness/coverage, no writes")
    args = ap.parse_args(argv)
    if args.check:
        con = connect(read_only=True)
        try:
            print("uniqueness:", check_uniqueness(con))
            print("coverage:  ", coverage_report(con))
        finally:
            con.close()
        return 0
    build(refresh=args.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
