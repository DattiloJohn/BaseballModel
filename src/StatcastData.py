# src/statcast.py
import logging
from pathlib import Path
from datetime import datetime, timedelta
import time
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from pybaseball import statcast
import warnings
warnings.filterwarnings("ignore")

# Canonical swing/whiff/CSW event sets — shared with the rest of the project so
# every whiff/CSW rate is computed identically. Works whether this file is run
# as `python src/StatcastData.py` or imported as `src.StatcastData`.
try:
    from src.functions import SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS, CALLED_STRIKE_DESCRIPTION
except ImportError:
    from functions import SWING_DESCRIPTIONS, WHIFF_DESCRIPTIONS, CALLED_STRIKE_DESCRIPTION

# -----------------------
# Config
# -----------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "statcast"
PROCESSED_DIR = ROOT / "data" / "processed" / "statcast"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

START_YEAR = 2021
END_YEAR = 2025
CHUNK_DAYS = 30
HARD_HIT_THRESHOLD = 95.0
# Write the aggregate straight to the file the feature pipeline reads
# (src/data_pipeline.py loads data/agg_game_team.csv), so a regeneration
# updates the pipeline's input in one step instead of a hidden processed/ copy.
FINAL_CSV_NAME = ROOT / "data" / "agg_game_team.csv"

# -----------------------
# Team mapping (abbr -> full name)
# -----------------------
# DEFAULT_TEAM_FULLNAME moved to src/teams.py (single source of truth).
try:
    from src.teams import DEFAULT_TEAM_FULLNAME  # noqa: F401
except ImportError:  # pragma: no cover - direct-module import path
    from teams import DEFAULT_TEAM_FULLNAME  # noqa: F401

def _map_team_value(val, mapping=DEFAULT_TEAM_FULLNAME):
    if pd.isna(val):
        return val
    s = str(val).strip()
    if " " in s and len(s) > 3:
        return s
    return mapping.get(s.upper(), s)

# -----------------------
# Utilities
# -----------------------
def _daterange(start_date: datetime, end_date: datetime, step_days: int = 30):
    cur = start_date
    while cur <= end_date:
        nxt = cur + timedelta(days=step_days - 1)
        if nxt > end_date:
            nxt = end_date
        yield cur, nxt
        cur = nxt + timedelta(days=1)

def _safe_statcast_fetch(start_dt: str, end_dt: str, max_retries: int = 5, backoff: float = 5.0):
    attempt = 0
    while attempt < max_retries:
        try:
            df = statcast(start_dt, end_dt)
            return df
        except Exception as e:
            attempt += 1
            wait = backoff * attempt
            logging.warning(f"statcast fetch failed for {start_dt} -> {end_dt} (attempt {attempt}/{max_retries}): {e}. Retrying in {wait}s.")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch statcast for {start_dt} -> {end_dt} after {max_retries} attempts.")

# -----------------------
# Download / cache as CSV
# -----------------------
def download_statcast_range(start_year=START_YEAR, end_year=END_YEAR, chunk_days=CHUNK_DAYS, force_redownload=False):
    """
    Download statcast in CSV chunks and skip saving empty or malformed results.
    Returns list of saved CSV Path objects.
    """
    saved_files = []
    for year in range(start_year, end_year + 1):
        start_date = datetime(year, 1, 1)
        end_date = datetime(year, 12, 31)
        for s, e in _daterange(start_date, end_date, step_days=chunk_days):
            fname = RAW_DIR / f"statcast_{s.strftime('%Y%m%d')}_{e.strftime('%Y%m%d')}.csv"

            if fname.exists() and not force_redownload:
                saved_files.append(fname)
                continue

            logging.info(f"Downloading statcast {s.date()} -> {e.date()}")
            df = _safe_statcast_fetch(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d"))

            if df is None:
                logging.warning(f"No DataFrame returned for {s.date()} -> {e.date()}, skipping.")
                continue

            if 'game_date' in df.columns:
                try:
                    df['game_date'] = pd.to_datetime(df['game_date']).dt.date
                except Exception:
                    logging.debug(f"Could not convert game_date for chunk {s.date()} -> {e.date()}")

            if df.empty or df.shape[1] == 0:
                logging.info(f"No rows/columns for {s.date()} -> {e.date()}, skipping save.")
                continue

            fname.parent.mkdir(parents=True, exist_ok=True)
            try:
                df.to_csv(fname, index=False)
                saved_files.append(fname)
                logging.info(f"Saved chunk to {fname.name}")
            except Exception as ex:
                logging.warning(f"Failed to save CSV {fname}: {ex}")
                try:
                    if fname.exists() and fname.stat().st_size == 0:
                        fname.unlink(missing_ok=True)
                except Exception:
                    pass

            time.sleep(1.0)

    return saved_files

# -----------------------
# Aggregation helpers
# -----------------------
def _agg_dict_for_numeric(cols):
    agg = {}
    for c in cols:
        agg[c] = ['count', 'mean', 'std', 'min', 'max', 'sum', 'median']
    return agg

def _assign_batting_team(df):
    # Prefer explicit flags if present
    if 'bat_home_id' in df.columns:
        df['is_batter_home'] = df['bat_home_id'].fillna(0).astype(int)
        df['team'] = np.where(df['is_batter_home'] == 1, df.get('home_team', np.nan), df.get('away_team', np.nan))
        df['opponent'] = np.where(df['is_batter_home'] == 1, df.get('away_team', np.nan), df.get('home_team', np.nan))
        df['is_home'] = df['is_batter_home']
        df.drop(columns=['is_batter_home'], inplace=True, errors='ignore')
        return df
    if 'bat_team' in df.columns:
        df['team'] = df['bat_team']
        if 'home_team' in df.columns:
            df['is_home'] = (df['team'] == df['home_team']).astype(int)
            df['opponent'] = np.where(df['is_home'] == 1, df['away_team'], df['home_team'])
        else:
            df['is_home'] = np.nan
            df['opponent'] = np.nan
        return df
    if 'batting_team' in df.columns:
        df['team'] = df['batting_team']
        if 'home_team' in df.columns:
            df['is_home'] = (df['team'] == df['home_team']).astype(int)
            df['opponent'] = np.where(df['is_home'] == 1, df['away_team'], df['home_team'])
        else:
            df['is_home'] = np.nan
            df['opponent'] = np.nan
        return df
    if 'inning_topbot' in df.columns and 'home_team' in df.columns and 'away_team' in df.columns:
        df['is_home'] = (df['inning_topbot'].str.lower() == 'bot').astype(int)
        df['team'] = np.where(df['is_home'] == 1, df['home_team'], df['away_team'])
        df['opponent'] = np.where(df['is_home'] == 1, df['away_team'], df['home_team'])
        return df
    df['team'] = np.nan
    df['opponent'] = np.nan
    df['is_home'] = np.nan
    return df

# -----------------------
# Aggregation: raw counts and sums only
# -----------------------
def aggregate_statcast_to_game_team(csv_files, save_outputs=True, mapping=DEFAULT_TEAM_FULLNAME):
    """Aggregate raw Statcast chunks to one row per (game, team).

    Chunks are aggregated **one file at a time** and the small per-file results
    are combined at the end, so the full multi-season pitch corpus (~4GB of CSV
    across 2016-2025) never sits in memory at once. Every game_date falls in
    exactly one chunk, but the results are re-grouped and summed at the end
    anyway so a game straddling a chunk boundary still aggregates correctly.
    """
    part_aggs = []
    skipped = []
    for p in tqdm(csv_files, desc="Aggregating statcast chunks"):
        try:
            if not p.exists() or p.stat().st_size == 0:
                skipped.append(p)
                continue
            part = pd.read_csv(p, low_memory=False)
            if part is None or part.empty or part.shape[1] == 0:
                skipped.append(p)
                continue
        except Exception as ex:
            logging.warning(f"Skipping file {p} due to read error: {ex}")
            skipped.append(p)
            continue
        try:
            part_aggs.append(_aggregate_one_chunk(part))
        except Exception as ex:
            logging.warning(f"Failed aggregating {p}: {ex}")
            skipped.append(p)
        del part

    if not part_aggs:
        raise RuntimeError("No valid statcast CSV chunks found. Re-run download with force_redownload=True.")

    agg_df = _combine_chunk_aggs(part_aggs)
    return _finalise_agg(agg_df, skipped, save_outputs, mapping)


def _aggregate_one_chunk(df, mapping=DEFAULT_TEAM_FULLNAME):
    """Aggregate a single raw Statcast chunk to (game, team) sums/counts."""
    df.columns = [c.strip() for c in df.columns]

    # Normalize names
    if 'launch_speed' in df.columns and 'exit_velocity' not in df.columns:
        df = df.rename(columns={'launch_speed': 'exit_velocity'})

    # Ensure minimal columns exist
    for c in ('bat_speed', 'swing_length'):
        if c not in df.columns:
            df[c] = np.nan

    # --------------------------------------------------
    # Pitch-level flags — computed on ALL pitches
    # before filtering to batted balls
    # --------------------------------------------------
    _desc = df['description'].fillna('')
    df['is_swing']         = _desc.isin(SWING_DESCRIPTIONS).astype(int)
    df['is_whiff']         = _desc.isin(WHIFF_DESCRIPTIONS).astype(int)
    df['is_called_strike'] = (_desc == CALLED_STRIKE_DESCRIPTION).astype(int)
    df['is_csw']           = (df['is_whiff'] | df['is_called_strike']).astype(int)

    # Sweet spot on all pitches where launch_angle exists
    # Use -999 sentinel so .between() returns False for missing values
    df['is_sweet_spot'] = df['launch_angle'].fillna(-999).between(8, 32).astype(int)

    # --------------------------------------------------
    # Assign batting team on ALL pitches
    # --------------------------------------------------
    df = _assign_batting_team(df)

    # --------------------------------------------------
    # Aggregate pitch-level metrics on ALL pitches
    # --------------------------------------------------
    group_cols = [c for c in ['game_date', 'game_pk', 'team', 'opponent', 'is_home'] if c in df.columns]

    pitch_agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            pitch_count      = ('pitch_number',  'count'),
            swing_count      = ('is_swing',      'sum'),
            whiff_count      = ('is_whiff',      'sum'),
            csw_count        = ('is_csw',        'sum'),
            sweet_spot_count = ('is_sweet_spot', 'sum'),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Filter to batted ball events for exit velo metrics
    # --------------------------------------------------
    batted = df[~df['exit_velocity'].isna() & (df.get('description', '') != 'foul')].copy()

    batted['is_hard_hit']    = (batted['exit_velocity'] >= HARD_HIT_THRESHOLD).astype(int)
    # Barrel = Statcast launch_speed_angle classification code 6. Modern pybaseball
    # no longer ships a boolean 'barrel' column, so derive it from launch_speed_angle
    # (fall back to the legacy 'barrel' column if it happens to be present).
    if 'launch_speed_angle' in batted.columns:
        batted['is_barrel'] = (batted['launch_speed_angle'] == 6).astype(int)
    elif 'barrel' in batted.columns:
        batted['is_barrel'] = batted['barrel'].fillna(0).astype(int)
    else:
        batted['is_barrel'] = 0
    batted['is_hr']          = batted.get('events', '').str.contains('home_run', case=False, na=False).astype(int)
    batted['is_in_play']     = batted.get('type', '').str.contains('X', na=False).astype(int)

    if 'bb_type' in batted.columns:
        batted['is_ground_ball'] = (batted['bb_type'] == 'ground_ball').astype(int)
        batted['is_line_drive']  = (batted['bb_type'] == 'line_drive').astype(int)
        batted['is_fly_ball']    = (batted['bb_type'] == 'fly_ball').astype(int)
        batted['is_popup']       = (batted['bb_type'] == 'popup').astype(int)
    else:
        for c in ['is_ground_ball', 'is_line_drive', 'is_fly_ball', 'is_popup']:
            batted[c] = 0

    # Sum fields for batted ball metrics
    sum_candidates = [
        'exit_velocity', 'launch_angle', 'hit_distance_sc',
        'bat_speed', 'swing_length', 'hit_spin_rate', 'hc_x', 'hc_y',
        'plate_x', 'plate_z', 'release_speed'
    ]
    sum_fields  = [c for c in sum_candidates if c in batted.columns]
    flag_fields = [
        'is_hard_hit', 'is_barrel', 'is_hr', 'is_in_play',
        'is_ground_ball', 'is_line_drive', 'is_fly_ball', 'is_popup'
    ]

    agg_dict = {}
    for c in sum_fields:
        agg_dict[c + '_sum']          = (c, 'sum')
        agg_dict[c + '_nonnull_count'] = (c, lambda s: int(s.notna().sum()))
    for f in flag_fields:
        agg_dict[f + '_sum'] = (f, 'sum')
    agg_dict['batted_events_count'] = ('exit_velocity', 'count')

    batted_agg = (
        batted.groupby(group_cols, dropna=False)
        .agg(**agg_dict)
        .reset_index()
    )

    # Round numeric sums
    for col in [c for c in batted_agg.columns if c.endswith('_sum')]:
        if batted_agg[col].dtype.kind in 'f':
            batted_agg[col] = batted_agg[col].round(3)

    # --------------------------------------------------
    # Join pitch-level and batted-ball aggregations
    # --------------------------------------------------
    agg_df = pitch_agg.merge(batted_agg, on=group_cols, how='left')
    return agg_df


def _combine_chunk_aggs(part_aggs):
    """Concat per-chunk aggregates and re-group so no (game, team) is split."""
    combined = pd.concat(part_aggs, ignore_index=True)
    group_cols = [c for c in ['game_date', 'game_pk', 'team', 'opponent', 'is_home']
                  if c in combined.columns]
    value_cols = [c for c in combined.columns if c not in group_cols]
    combined = combined.groupby(group_cols, dropna=False, as_index=False)[value_cols].sum(min_count=1)
    return combined


def _finalise_agg(agg_df, skipped, save_outputs=True, mapping=DEFAULT_TEAM_FULLNAME):
    """Map team abbreviations to full names, optionally save, and return."""
    # Map team/opponent abbreviations to full names
    if 'team' in agg_df.columns:
        agg_df['team']     = agg_df['team'].apply(lambda v: _map_team_value(v, mapping))
    if 'opponent' in agg_df.columns:
        agg_df['opponent'] = agg_df['opponent'].apply(lambda v: _map_team_value(v, mapping))

    if save_outputs:
        FINAL_CSV_NAME.parent.mkdir(parents=True, exist_ok=True)
        agg_df.to_csv(FINAL_CSV_NAME, index=False)
        logging.info(f"Saved to: {FINAL_CSV_NAME}")

    if skipped:
        logging.info(f"Skipped {len(skipped)} chunk files: {skipped[:5]}")

    return agg_df

# -----------------------
# Convenience runner
# -----------------------
def run_statcast_pipeline(start_year=START_YEAR, end_year=END_YEAR, chunk_days=CHUNK_DAYS, force_redownload=False):
    files = download_statcast_range(start_year=start_year, end_year=end_year, chunk_days=chunk_days, force_redownload=force_redownload)
    return aggregate_statcast_to_game_team(files)

# -----------------------
# If run as script
# -----------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agg_game_team = run_statcast_pipeline(START_YEAR, END_YEAR, chunk_days=CHUNK_DAYS, force_redownload=False)
    print("Done. Aggregated rows (game x team):", len(agg_game_team))
