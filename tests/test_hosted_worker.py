"""Run the Node tests of dashboards/hosted/worker.js (skipped when node is not installed)."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

NODE = shutil.which("node")
TESTS = Path(__file__).parent / "hosted_worker.test.mjs"


@unittest.skipIf(NODE is None, "node is not installed")
class TestHostedWorker(unittest.TestCase):
    def test_the_worker_serves_ranges_read_only_and_fails_closed(self) -> None:
        result = subprocess.run(
            [str(NODE), "--test", str(TESTS)], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("fail 0", result.stdout)


if __name__ == "__main__":
    unittest.main()
