"""A player missing from the register must give an empty age, not stop the build."""

from __future__ import annotations

import pandas as pd

from src.features.lineup_context import birth_dates


def test_birth_dates_leaves_an_unregistered_player_empty() -> None:
    people = pd.DataFrame(
        {
            "birth_year": pd.array([1990, 1995, None], dtype="Int32"),
            "birth_month": pd.array([3, None, None], dtype="Int32"),
            "birth_day": pd.array([5, None, None], dtype="Int32"),
        }
    )
    born = birth_dates(people)
    assert born.iloc[:2].tolist() == [pd.Timestamp("1990-03-05"), pd.Timestamp("1995-07-01")]
    assert pd.isna(born.iloc[2])
