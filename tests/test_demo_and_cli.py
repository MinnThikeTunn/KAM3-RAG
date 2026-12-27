"""Contract tests for the zero-GPU demo and `kam3-rag` CLI subcommands."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kam3_rag.cli.main import main as cli_main


class TestDemoAndCLI(unittest.TestCase):
    def test_demo_check_and_dry_runs(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "demo"
            self.assertEqual(cli_main(["demo", "--output", str(out), "--seed", "42"]), 0)
            self.assertTrue((out / "demo_summary.json").is_file())
            self.assertTrue((out / "registry_snapshot.json").is_file())

        self.assertEqual(cli_main(["check"]), 0)
        self.assertEqual(cli_main(["run", "--dataset", "hotpotqa", "--dry-run"]), 0)
        self.assertEqual(cli_main(["updates", "--dataset", "hotpotqa", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
