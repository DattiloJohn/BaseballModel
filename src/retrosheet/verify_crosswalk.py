"""Independent verification of ``silver.game_crosswalk`` against both source datasets.

In plain words: double-checks that each game was matched to the right game in the other source.

Does not trust the pipeline's own reporting: it re-reads the Retrosheet games
(``bronze.retro_games``) and the MLB games (``silver.games``) from the warehouse, joins
them through the crosswalk and checks that every matched pair agrees on teams, score and
date. Run:

    python -m src.retrosheet.verify_crosswalk
"""

from __future__ import annotations

import sys
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.teams import retro_franchise_code
from src.retrosheet.config import PROCESSED_DIR, SIDES_SWAPPED_METHOD
from src.retrosheet.match import (
    CONFIDENCE_EXACT,
    SUSPENDED_GAME_MAX_GAP_DAYS,
    load_mlb_games,
)
from src.warehouse.warehouse import connect

logger = get_logger("retrosheet.verify", timestamped=True)

DISAGREEMENTS_CSV: Final = PROCESSED_DIR / "crosswalk_disagreements.csv"


class CrosswalkVerification(BaseModel):
    """Round-trip checks of every matched crosswalk row."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    retro_ids_unique: bool
    null_retro_ids: int
    matched: int
    game_pk_collisions: int
    game_pk_not_in_mlb: int
    teams_disagree: int
    scores_disagree: int
    date_gap_beyond_window: int
    exact_matches: int
    exact_with_any_disagreement: int
    mlb_games: int
    mlb_games_covered: int
    mlb_games_uncovered: int

    @property
    def passed(self) -> bool:
        """Whether every integrity check holds."""
        return (
            self.retro_ids_unique
            and self.null_retro_ids == 0
            and self.game_pk_collisions == 0
            and self.game_pk_not_in_mlb == 0
            and self.teams_disagree == 0
            and self.scores_disagree == 0
            and self.date_gap_beyond_window == 0
            and self.exact_with_any_disagreement == 0
        )


def _round_trip(
    matched: pd.DataFrame, retro_games: pd.DataFrame, mlb_games: pd.DataFrame
) -> pd.DataFrame:
    """Matched crosswalk rows with the Retrosheet (``r_*``) and MLB (``m_*``) facts alongside."""
    retro_facts = retro_games.rename(
        columns={"home_team": "r_home", "away_team": "r_away", "home_score": "r_hs",
                 "away_score": "r_as", "game_date": "r_date"}
    )[["retrosheet_game_id", "r_home", "r_away", "r_hs", "r_as", "r_date"]]  # fmt: skip
    # MLB names collapse to franchise keys (both Athletics spellings are OAK); so must ATH
    for column in ("r_home", "r_away"):
        retro_facts[column] = retro_facts[column].map(retro_franchise_code)
    mlb_facts = mlb_games.rename(
        columns={"gamePk": "mlb_gamepk", "home_code": "m_home", "away_code": "m_away",
                 "home_score": "m_hs", "away_score": "m_as", "local_date": "m_date"}
    )[["mlb_gamepk", "m_home", "m_away", "m_hs", "m_as", "m_date"]]  # fmt: skip
    return matched.merge(retro_facts, on="retrosheet_game_id", how="left").merge(
        mlb_facts, on="mlb_gamepk", how="left"
    )


def verify(connection: duckdb.DuckDBPyConnection) -> CrosswalkVerification:
    """Round-trip every matched crosswalk row back to both sources.

    Disagreeing rows are written to ``crosswalk_disagreements.csv`` for inspection.
    """
    crosswalk = connection.execute("SELECT * FROM silver.game_crosswalk").df()
    retro_games = connection.execute("SELECT * FROM bronze.retro_games").df()
    mlb_games = load_mlb_games(connection)

    matched = crosswalk[crosswalk["mlb_gamepk"].notna()].copy()
    matched["mlb_gamepk"] = matched["mlb_gamepk"].astype(int)
    mlb_game_pks = set(mlb_games["gamePk"])

    round_trip = _round_trip(matched, retro_games, mlb_games)
    # where the sources list the sides the other way round, compare Retrosheet's home with MLB's away
    swapped = round_trip["matching_method"] == SIDES_SWAPPED_METHOD
    teams_agree = (
        round_trip["r_home"] == round_trip["m_home"].where(~swapped, round_trip["m_away"])
    ) & (round_trip["r_away"] == round_trip["m_away"].where(~swapped, round_trip["m_home"]))
    scores_agree = (
        round_trip["r_hs"] == round_trip["m_hs"].where(~swapped, round_trip["m_as"])
    ) & (round_trip["r_as"] == round_trip["m_as"].where(~swapped, round_trip["m_hs"]))
    date_gap = (
        pd.to_datetime(round_trip["m_date"]) - pd.to_datetime(round_trip["r_date"])
    ).dt.days.abs()
    exact = round_trip["confidence_score"] == CONFIDENCE_EXACT
    beyond_window = date_gap > SUSPENDED_GAME_MAX_GAP_DAYS

    problems = round_trip[~teams_agree | ~scores_agree | beyond_window]
    if len(problems):
        problems.to_csv(DISAGREEMENTS_CSV, index=False)
        logger.warning("wrote %d disagreeing rows to %s", len(problems), DISAGREEMENTS_CSV)

    covered = set(matched["mlb_gamepk"])
    return CrosswalkVerification(
        rows=len(crosswalk),
        retro_ids_unique=bool(crosswalk["retrosheet_game_id"].is_unique),
        null_retro_ids=int(crosswalk["retrosheet_game_id"].isna().sum()),
        matched=len(matched),
        game_pk_collisions=int(matched["mlb_gamepk"].duplicated().sum()),
        game_pk_not_in_mlb=int((~matched["mlb_gamepk"].isin(mlb_game_pks)).sum()),
        teams_disagree=int((~teams_agree).sum()),
        scores_disagree=int((~scores_agree).sum()),
        date_gap_beyond_window=int(beyond_window.sum()),
        exact_matches=int(exact.sum()),
        exact_with_any_disagreement=int((exact & ~(teams_agree & scores_agree)).sum()),
        mlb_games=len(mlb_game_pks),
        mlb_games_covered=len(covered & mlb_game_pks),
        mlb_games_uncovered=len(mlb_game_pks - covered),
    )


def main() -> int:
    """Command-line entry point: print the checks; exit 1 if any fails."""
    with connect(read_only=True) as connection:
        verification = verify(connection)
    print("\n=== CROSSWALK VERIFICATION ===")
    for name, value in verification.model_dump().items():
        print(f"  {name}: {value}")
    print(f"\n  RESULT: {'✅ PASS' if verification.passed else '❌ FAIL'}")
    return 0 if verification.passed else 1


if __name__ == "__main__":
    sys.exit(main())
