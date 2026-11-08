"""Installer selection regression: mock pip, never install or import engines."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class InstallSelectionTests(unittest.TestCase):
    def command(self, *args):
        with patch.object(sys, "argv", ["install.py", *args]), patch("subprocess.run") as run:
            runpy.run_path(str(ROOT / "install.py"), run_name="__main__")
        return run.call_args.args[0]

    def test_source_install_does_not_silently_select_old_wheels(self):
        with patch.object(Path, "exists", return_value=True):
            command = self.command()
        self.assertIn(str(ROOT / "packages/matrix-gfn2"), command)
        self.assertIn(str(ROOT), command)
        self.assertNotIn("--find-links", command)

    def test_explicit_offline_selects_wheels(self):
        with patch.object(Path, "is_dir", return_value=True):
            command = self.command("--offline")
        self.assertIn("--no-index", command)
        self.assertIn(str(ROOT / "dist/wheels"), command)
        self.assertNotIn(str(ROOT / "packages/matrix-gfn2"), command)

    def test_build_checks_provenance_before_pip(self):
        # Abort at preflight; neither mkdir nor pip should execute.
        with patch.object(sys, "argv", ["build_wheels.py"]), patch("subprocess.run", side_effect=RuntimeError("preflight")) as run:
            with self.assertRaisesRegex(RuntimeError, "preflight"):
                runpy.run_path(str(ROOT / "tools/build_wheels.py"), run_name="__main__")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][-2:], [str(ROOT / "tools/source_provenance.py"), "check"])


if __name__ == "__main__":
    unittest.main()
