"""Tests for src/strikeouts/strikeout_store.py: the record of which data a model was built on."""

from __future__ import annotations

from src.strikeouts.strikeout_features import REQUIRED_TABLES
from src.strikeouts.strikeout_store import DATA_TABLES


def test_every_table_the_model_reads_is_recorded_once() -> None:
    assert set(REQUIRED_TABLES) <= set(DATA_TABLES)
    assert len(DATA_TABLES) == len(set(DATA_TABLES))
