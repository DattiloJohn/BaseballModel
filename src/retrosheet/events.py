"""Retrosheet **event files** — play-by-play, substitutions, and weather.

The gamelog pipeline (:mod:`src.retrosheet.parse`) is game-level, so it emits
``events``/``substitutions``/``weather`` empty-with-schema. Those three need
Retrosheet's *event* files (``{season}eve.zip`` → per-team ``.EVA``/``.EVN``),
which this module downloads, parses, and loads straight into the DuckDB
warehouse — no parquet/CSV intermediates.

Event-file record types used here::

    id,ANA201904040                                  new game
    info,temp,61                                     game metadata (weather)
    start,pid,"Name",team,batting_order,position     starting lineup
    sub,pid,"Name",team,batting_order,position       substitution
    play,inning,team,batter,count,pitches,event      one plate appearance

``team`` is 0 for the visiting side and 1 for the home side; ``position`` 1 is
the pitcher, which is how the current pitcher is tracked for each play.

CLI::

    python -m src.retrosheet.events --seasons 2016 2017 2018 2019
    python -m src.retrosheet.events --seasons all
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from .config import SEASONS, RAW_DIR, get_logger

logger = get_logger("retrosheet.events")

EVENTS_URL = "https://www.retrosheet.org/events/{season}eve.zip"
EVENTS_DIR = RAW_DIR / "events"

# info keys that make up the weather table (schema mirrors parse.EMPTY_TABLE_SCHEMAS)
_WEATHER_KEYS = {"temp": "temperature_f", "windspeed": "wind_speed_mph",
                 "winddir": "wind_direction", "sky": "sky",
                 "precip": "precipitation", "fieldcond": "field_condition"}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_events(seasons=SEASONS, force: bool = False,
                    max_retries: int = 4) -> list[Path]:
    """Download and extract ``{season}eve.zip`` for each season. Idempotent."""
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for season in seasons:
        season_dir = EVENTS_DIR / str(season)
        if season_dir.exists() and any(season_dir.glob("*.EV*")) and not force:
            out.append(season_dir)
            continue
        url = EVENTS_URL.format(season=season)
        for attempt in range(max_retries):
            try:
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                season_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    z.extractall(season_dir)
                n = len(list(season_dir.glob("*.EV*")))
                logger.info("%s: downloaded %d event files", season, n)
                out.append(season_dir)
                break
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.warning("%s: event download failed (%s)", season, exc)
                else:
                    time.sleep(2 ** attempt)
    return out


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------
def _parse_file(path: Path, season: int) -> dict[str, list]:
    """Parse one ``.EVA``/``.EVN`` file into the four record collections."""
    events, subs, weather, starts = [], [], [], []
    game_id = None
    info: dict[str, str] = {}
    inning = 0
    event_no = 0
    pitcher = {0: None, 1: None}   # current pitcher per team (0=away, 1=home)

    def _flush_weather():
        if game_id is None:
            return
        weather.append({"retrosheet_game_id": game_id,
                        **{col: info.get(k) for k, col in _WEATHER_KEYS.items()}})

    with path.open(newline="", encoding="latin-1") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            kind = row[0]

            if kind == "id":
                _flush_weather()
                game_id, info, inning, event_no = row[1], {}, 0, 0
                pitcher = {0: None, 1: None}
            elif kind == "info" and len(row) >= 3:
                info[row[1]] = row[2]
            elif kind in ("start", "sub") and len(row) >= 6:
                pid, name, team, order, pos = row[1], row[2], row[3], row[4], row[5]
                try:
                    team_i, order_i, pos_i = int(team), int(order), int(pos)
                except ValueError:
                    continue
                if pos_i == 1:                      # pitcher change
                    pitcher[team_i] = pid
                rec = {"retrosheet_game_id": game_id, "inning": inning,
                       "team": team_i, "player_id": pid, "player_name": name,
                       "position": pos_i, "batting_order": order_i}
                if kind == "start":
                    starts.append(rec)
                else:
                    subs.append({**rec, "sub_type": "offensive" if pos_i in (11, 12) else "defensive"})
            elif kind == "play" and len(row) >= 7:
                try:
                    inning = int(row[1])
                    bat_team = int(row[2])
                except ValueError:
                    continue
                event_no += 1
                desc = row[6]
                events.append({
                    "retrosheet_game_id": game_id, "event_number": event_no,
                    "inning": inning, "batting_team": bat_team,
                    "batter_id": row[3],
                    "pitcher_id": pitcher[1 - bat_team],
                    "count": row[4], "pitch_sequence": row[5],
                    # leading token before any modifier ("/" ) or advance (".")
                    "event_type": desc.split("/")[0].split(".")[0],
                    "description": desc,
                    "season": season,
                })
    _flush_weather()
    return {"events": events, "substitutions": subs,
            "weather": weather, "event_starts": starts}


def parse_events(seasons=SEASONS) -> dict[str, pd.DataFrame]:
    """Parse every downloaded event file for ``seasons`` into DataFrames."""
    acc: dict[str, list] = {"events": [], "substitutions": [],
                            "weather": [], "event_starts": []}
    for season in seasons:
        season_dir = EVENTS_DIR / str(season)
        files = sorted(season_dir.glob("*.EV*")) if season_dir.exists() else []
        if not files:
            logger.warning("%s: no event files (download first)", season)
            continue
        for f in files:
            for k, v in _parse_file(f, season).items():
                acc[k].extend(v)
        logger.info("%s: parsed %d files", season, len(files))

    tables = {k: pd.DataFrame(v) for k, v in acc.items()}
    # numeric coercion for the weather columns Retrosheet leaves as text
    w = tables["weather"]
    if not w.empty:
        for c in ("temperature_f", "wind_speed_mph"):
            w[c] = pd.to_numeric(w[c], errors="coerce")
        # Retrosheet encodes "unknown" as 0 for temp and -1 for wind speed
        w.loc[w["temperature_f"] == 0, "temperature_f"] = pd.NA
        w.loc[w["wind_speed_mph"] < 0, "wind_speed_mph"] = pd.NA
    return tables


# ---------------------------------------------------------------------------
# Load into the warehouse
# ---------------------------------------------------------------------------
def load_to_warehouse(tables: dict[str, pd.DataFrame], con=None) -> None:
    """Materialise the parsed tables as ``bronze.retro_*`` (DuckDB is the store)."""
    from ..warehouse import connect
    owned = con is None
    if owned:
        con = connect()
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        for name, df in tables.items():
            if df.empty:
                logger.warning("%s: no rows parsed, skipping", name)
                continue
            con.register("_ev_tmp", df)
            con.execute(f"CREATE OR REPLACE TABLE bronze.retro_{name} AS "
                        f"SELECT * FROM _ev_tmp")
            con.unregister("_ev_tmp")
            logger.info("bronze.retro_%s: %d rows", name, len(df))
    finally:
        if owned:
            con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest Retrosheet event files into DuckDB")
    ap.add_argument("--seasons", nargs="+", default=["all"])
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args(argv)
    seasons = SEASONS if args.seasons == ["all"] else tuple(int(s) for s in args.seasons)

    if not args.skip_download:
        download_events(seasons)
    tables = parse_events(seasons)
    for k, v in tables.items():
        print(f"  {k:16} {len(v):>9,} rows")
    load_to_warehouse(tables)
    return 0


if __name__ == "__main__":
    sys.exit(main())
