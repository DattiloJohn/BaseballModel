"""Build the sequencing tables in dependency order.

In plain words: builds the pitch-order tables in the right order.

    python -m src.sequencing.pipeline            # sequence table, then the two history tables

Run it against a copy first (``BASEBALL_WAREHOUSE``), diff the copy against the live file and
check ``meta.dq_results`` (README §1): a failed quality gate still records a table as fresh.
"""

from __future__ import annotations

import sys

from src.core.config import get_logger
from src.sequencing import pitcher_history, sequence_table

logger = get_logger(__name__)


def build_pitch_sequences() -> None:
    """Materialise ``gold.pitch_sequence`` and the pitcher and batter history tables.

    The history tables read the sequence table, so it is built first; each step enforces its own
    data-quality gates and raises if one fails.
    """
    sequence_table.build()
    pitcher_history.build()


def main() -> int:
    """Run :func:`build_pitch_sequences`."""
    build_pitch_sequences()
    logger.info("pitch sequencing tables are built")
    return 0


if __name__ == "__main__":
    sys.exit(main())
