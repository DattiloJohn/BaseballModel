"""Fetch MLB Stats API schedule + boxscore rows for one or more seasons.

Reproduces the boxscore half of ``data/MLB2021_2024New.csv`` (the half the
feature pipeline actually consumes: team batting/pitching lines and both
starting pitchers). The Statcast half of that CSV is dead weight — the pipeline
sources Statcast from ``agg_game_team.csv`` and from raw-Statcast DuckDB
queries — so it is deliberately not rebuilt here; appended rows simply carry
NaN in those columns.

    python -m src.fetch_mlb_games --seasons 2016 2017 2018 2019
    python -m src.fetch_mlb_games --seasons 2016 --out /tmp/probe.csv --no-append

Only regular-season games with a Final status are kept, matching the original
notebook's filter.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MLB_CSV = PROJECT_ROOT / "data" / "MLB2021_2024New.csv"

SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
GAME_URL = "https://statsapi.mlb.com/api/v1/game/{pk}/{endpoint}"

MAX_RETRIES = 3
TIMEOUT = 15

_local = threading.local()


def _session() -> requests.Session:
    """One persistent Session per worker thread."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        _local.session = s
    return s


def _get_json(url: str) -> dict | None:
    """GET with retry + exponential backoff; None if it never succeeds."""
    for attempt in range(MAX_RETRIES):
        try:
            r = _session().get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == MAX_RETRIES - 1:
                return None
            time.sleep(2 ** attempt)
    return None


def fetch_schedule(season: int) -> pd.DataFrame:
    """Return one row per Final regular-season game for ``season``."""
    url = (f"{SCHEDULE_URL}?sportId=1"
           f"&startDate={season}-01-01&endDate={season}-12-31")
    data = _get_json(url)
    if data is None:
        raise RuntimeError(f"schedule fetch failed for {season}")
    rows = []
    for date in data.get("dates", []):
        for g in date.get("games", []):
            if g["status"]["detailedState"] == "Final" and g["gameType"] == "R":
                rows.append({
                    "game_id": g["gamePk"],
                    "game_date": g["gameDate"],
                    "away_id": g["teams"]["away"]["team"]["id"],
                    "home_id": g["teams"]["home"]["team"]["id"],
                    "away_name": g["teams"]["away"]["team"]["name"],
                    "home_name": g["teams"]["home"]["team"]["name"],
                    "season": season,
                })
    return pd.DataFrame(rows)


def _starter(team: dict) -> tuple[str | None, str | None, dict]:
    """Identify a team's starting pitcher, mirroring the original 3 strategies."""
    players = team.get("players", {})
    # 1) explicit isStarter flag with pitching stats
    for pid, pdata in players.items():
        if pdata.get("gameStatus", {}).get("isStarter") is True \
                and pdata.get("stats", {}).get("pitching", {}):
            return pid[2:], pdata.get("person", {}).get("fullName"), pdata["stats"]["pitching"]
    # 2) pitcher with the most innings pitched
    pitchers = []
    for pid, pdata in players.items():
        stats = pdata.get("stats", {}).get("pitching", {})
        if pdata.get("position", {}).get("code") in ("1", "P") and stats.get("inningsPitched"):
            try:
                pitchers.append((float(stats["inningsPitched"]), pid[2:],
                                 pdata.get("person", {}).get("fullName"), stats))
            except (ValueError, TypeError):
                continue
    if pitchers:
        pitchers.sort(reverse=True, key=lambda x: x[0])
        _, pid, name, stats = pitchers[0]
        return pid, name, stats
    # 3) first id in the team's pitcher list
    ids = team.get("pitchers", [])
    if ids and f"ID{ids[0]}" in players:
        p = players[f"ID{ids[0]}"]
        return str(ids[0]), p.get("person", {}).get("fullName"), p.get("stats", {}).get("pitching", {})
    return None, None, {}


_SP_FIELDS = {"IP": "inningsPitched", "H": "hits", "R": "runs", "ER": "earnedRuns",
              "BB": "baseOnBalls", "K": "strikeOuts", "HR": "homeRuns",
              "PC": "numberOfPitches", "STR": "strikes"}
_BAT_FIELDS = {"AB": "atBats", "R": "runs", "H": "hits", "K": "strikeOuts",
               "BB": "baseOnBalls", "2B": "doubles", "3B": "triples", "HR": "homeRuns"}
_PIT_FIELDS = {"H": "hits", "BB": "baseOnBalls", "K": "strikeOuts",
               "HR": "homeRuns", "IP": "inningsPitched"}


def fetch_boxscore(game_pk: int) -> dict | None:
    """Return the flat boxscore row for one game (None if it can't be fetched)."""
    box = _get_json(GAME_URL.format(pk=game_pk, endpoint="boxscore"))
    line = _get_json(GAME_URL.format(pk=game_pk, endpoint="linescore"))
    if box is None or line is None:
        return None
    try:
        away, home = box["teams"]["away"], box["teams"]["home"]
        row: dict = {
            "gamePk": game_pk,
            "awayID": away["team"]["id"], "homeID": home["team"]["id"],
            "away_score": line["teams"]["away"].get("runs"),
            "home_score": line["teams"]["home"].get("runs"),
        }
        for side, team in (("away", away), ("home", home)):
            sp_id, sp_name, sp = _starter(team)
            row[f"{side}SP_ID"] = sp_id
            row[f"{side}SP_name"] = sp_name
            for short, key in _SP_FIELDS.items():
                row[f"{side}SP_{short}"] = sp.get(key)
            bat = team["teamStats"]["batting"]
            for short, key in _BAT_FIELDS.items():
                row[f"{side}Batting{short}"] = bat.get(key)
            pit = team["teamStats"]["pitching"]
            for short, key in _PIT_FIELDS.items():
                row[f"{side}Pitching{short}"] = pit.get(key)
        return row
    except (KeyError, TypeError):
        return None


def fetch_seasons(seasons: list[int], max_workers: int = 24) -> pd.DataFrame:
    """Schedule + boxscore for every Final regular-season game in ``seasons``."""
    frames = []
    for season in seasons:
        sched = fetch_schedule(season)
        print(f"{season}: {len(sched)} scheduled Final regular-season games")
        rows, failed = [], 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(fetch_boxscore, pk): pk for pk in sched["game_id"]}
            for i, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                if res:
                    rows.append(res)
                else:
                    failed += 1
                if i % 500 == 0:
                    print(f"  {season}: {i}/{len(futures)} boxscores")
        box = pd.DataFrame(rows)
        print(f"  {season}: {len(box)} boxscores fetched, {failed} failed")
        merged = sched.merge(box, left_on="game_id", right_on="gamePk", how="inner")
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True)
    # Column aliases the feature pipeline expects.
    out["season_x"] = out["season"]
    out["season_y"] = out["season"]
    out["game_pk"] = out["game_id"]
    return out.drop(columns=["season"])


def append_to_csv(new_rows: pd.DataFrame, csv_path: Path = MLB_CSV) -> pd.DataFrame:
    """Concat ``new_rows`` onto the existing MLB CSV, aligned to its schema.

    Retained for one-off exports only — the pipeline no longer reads this CSV.
    Prefer :func:`load_to_warehouse`.
    """
    existing = pd.read_csv(csv_path, low_memory=False)
    combined = pd.concat([existing, new_rows.reindex(columns=new_rows.columns)],
                         ignore_index=True)
    combined = combined.reindex(columns=existing.columns.union(new_rows.columns, sort=False))
    combined = combined.drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    return combined


def load_to_warehouse(new_rows: pd.DataFrame, con=None, replace: bool = False) -> int:
    """Upsert fetched games into ``bronze.mlb_boxscore`` (DuckDB is the store).

    Idempotent: rows whose ``game_pk`` already exists are skipped, so re-running a
    season or a day is a no-op rather than a duplicate. Returns rows inserted.
    """
    from .warehouse import connect
    owned = con is None
    if owned:
        con = connect()
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema='bronze' AND table_name='mlb_boxscore'").fetchone()[0]
        con.register("_mlb_new", new_rows)
        if replace or not exists:
            con.execute("CREATE OR REPLACE TABLE bronze.mlb_boxscore AS SELECT * FROM _mlb_new")
            inserted = len(new_rows)
        else:
            # align to the existing schema, then insert only unseen game_pks
            cols = [r[0] for r in con.execute("DESCRIBE bronze.mlb_boxscore").fetchall()]
            sel = ", ".join(
                f'"{c}"' if c in new_rows.columns else f'NULL AS "{c}"' for c in cols)
            before = con.execute("SELECT COUNT(*) FROM bronze.mlb_boxscore").fetchone()[0]
            con.execute(f"""
                INSERT INTO bronze.mlb_boxscore
                SELECT {sel} FROM _mlb_new
                WHERE game_pk NOT IN (SELECT game_pk FROM bronze.mlb_boxscore)
            """)
            inserted = con.execute(
                "SELECT COUNT(*) FROM bronze.mlb_boxscore").fetchone()[0] - before
        con.unregister("_mlb_new")
        con.execute("INSERT INTO meta.ingest_log VALUES ('mlb_api', ?, ?, now())",
                    [f"fetch_mlb_games ({len(new_rows)} fetched)", inserted])
        return inserted
    finally:
        if owned:
            con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch MLB Stats API game rows for seasons")
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=MLB_CSV)
    ap.add_argument("--to-csv", action="store_true",
                    help="legacy: write a CSV instead of loading into DuckDB")
    ap.add_argument("--no-append", action="store_true",
                    help="with --to-csv, write only the fetched rows")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args(argv)

    new_rows = fetch_seasons(args.seasons, max_workers=args.workers)
    print(f"\nfetched {len(new_rows)} games across {args.seasons}")

    if not args.to_csv:
        # Default: DuckDB is the store. Idempotent — existing game_pks are skipped.
        inserted = load_to_warehouse(new_rows)
        print(f"bronze.mlb_boxscore: inserted {inserted} new games "
              f"({len(new_rows) - inserted} already present)")
    elif args.no_append:
        new_rows.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(new_rows)} rows)")
    else:
        combined = append_to_csv(new_rows, args.out)
        combined.to_csv(args.out, index=False)
        print(f"wrote {args.out}: {len(combined)} rows total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
