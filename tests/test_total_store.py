"""Tests for src/totals/total_store.py: what a saved totals model records about its data."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from src.core.parks import SCHEDULE_TABLE
from src.totals import total_features, total_store
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE


class TestDataTables(unittest.TestCase):
    def test_every_table_the_inputs_read_is_recorded(self) -> None:
        text = Path(total_features.__file__).read_text()
        read = set(re.findall(r"(?:FROM|JOIN) ((?:platinum|gold|silver|bronze)\.\w+)", text))
        read |= {FINISHED_LATER_TABLE, SCHEDULE_TABLE}
        self.assertGreater(len(read), 8)
        self.assertEqual(read - set(total_store.DATA_TABLES), set())


if __name__ == "__main__":
    unittest.main()
