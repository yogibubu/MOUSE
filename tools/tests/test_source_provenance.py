"""Synthetic filesystem regressions only; no scientific imports or calculations.

Run on MAC-STUDIO: python3 -m unittest discover -s tools/tests -v
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("source_provenance", Path(__file__).parents[1] / "source_provenance.py")
sp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sp)


class SourceProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "bundle"
        self.reference = Path(self.tmp.name) / "reference"
        self.path = "packages/matrix-demo/src/demo.py"
        for root in (self.root, self.reference):
            (root / self.path).parent.mkdir(parents=True)
            (root / self.path).write_text("value = 1\n")
            (root / "packages/matrix-demo/pyproject.toml").write_text('[project]\nname = "matrix-demo"\n')
        (self.root / "SOURCE_RECORD.json").write_text('{"historical": true}\n')
        self.git = patch.object(sp, "git_metadata", return_value={"head": "1" * 40, "packages_dirty": True})
        self.git_mock = self.git.start()
        self.addCleanup(self.git.stop)
        self.record = self.root / "SELECTIVE_SOURCE_RECORD.json"

    def call(self, command, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            status = sp.main([command, "--root", str(self.root), *map(str, args)])
        return status, out.getvalue(), err.getvalue()

    def capture(self):
        self.assertEqual(self.call("capture", "--reference", self.reference)[0], 0)

    def test_capture_is_portable_and_deterministic(self):
        one = sp.snapshot(self.root, self.reference)
        self.assertEqual(one, sp.snapshot(self.root, self.reference))
        self.assertNotIn(self.tmp.name, json.dumps(one))
        self.assertTrue(one["local"]["git"]["packages_dirty"])

    def test_check_works_without_reference_or_git(self):
        self.capture()
        self.git_mock.side_effect = AssertionError("offline check must not need git")
        self.assertEqual(self.call("check")[0], 0)

    def test_detects_added_removed_and_modified_sources(self):
        self.capture()
        (self.root / self.path).write_text("value = 2\n")
        (self.root / "packages/matrix-demo/new.py").write_text("# local feature\n")
        (self.root / "packages/matrix-demo/pyproject.toml").unlink()
        self.assertNotEqual(self.call("check")[0], 0)
        # Keep metadata so all three source change classes can be reported.
        (self.root / "packages/matrix-demo/pyproject.toml").write_text('[project]\nname = "matrix-demo"\n')
        before = sp.load_record(self.record)["local"]["files"]
        after = sp.inventory(self.root, ["matrix-demo"])
        change = sp.changes(before, after)
        self.assertEqual(change["modified"], [self.path])
        self.assertEqual(change["added"], ["packages/matrix-demo/new.py"])
        (self.root / self.path).unlink()
        self.assertEqual(sp.changes(before, sp.inventory(self.root, ["matrix-demo"]))["removed"], [self.path])

    def test_reference_drift_is_optional_and_detected(self):
        self.capture()
        (self.reference / self.path).write_text("value = 3\n")
        self.assertEqual(self.call("check")[0], 0)
        self.assertEqual(self.call("check", "--reference", self.reference)[0], 1)

    def test_comparison_preserves_local_only_features(self):
        local = {"same": "a", "changed": "b", "mouse_only": "c"}
        reference = {"same": "a", "changed": "d", "main_only": "e"}
        rows = sp.comparison(local, reference)
        self.assertEqual([rows[p]["relation"] for p in ("same", "changed", "mouse_only", "main_only")],
                         ["identical", "diverged", "local_only", "reference_only"])
        self.assertEqual(list(sp.comparison(local, reference, ["changed"])), ["changed"])
        with self.assertRaises(ValueError):
            sp.comparison(local, reference, ["../private"])

    def test_capture_never_overwrites_existing_baseline(self):
        self.capture()
        before = self.record.read_bytes()
        self.assertEqual(self.call("capture", "--reference", self.reference)[0], 2)
        self.assertEqual(self.record.read_bytes(), before)

    def test_historical_record_is_preserved_and_checked(self):
        before = (self.root / "SOURCE_RECORD.json").read_bytes()
        self.capture()
        self.assertEqual(before, (self.root / "SOURCE_RECORD.json").read_bytes())
        (self.root / "SOURCE_RECORD.json").write_text("{}")
        self.assertEqual(self.call("check")[0], 1)

    def test_build_artifacts_ignored_but_runtime_data_included(self):
        base = self.root / "packages/matrix-demo"
        for rel in ("build/temp.cpp", "src/__pycache__/demo.pyc", "src/native.so", "src/data/runtime.npz"):
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        files = sp.inventory(self.root, ["matrix-demo"])
        self.assertIn("packages/matrix-demo/src/data/runtime.npz", files)
        self.assertEqual(len(files), 3)

    def test_symlink_is_rejected(self):
        (self.root / "packages/matrix-demo/linked.py").symlink_to(self.reference / self.path)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            sp.inventory(self.root, ["matrix-demo"])

    def test_manifest_tamper_and_traversal_rejected(self):
        self.capture()
        original = json.loads(self.record.read_text())
        for name in (self.path, "packages/matrix-demo/../../private"):
            record = json.loads(json.dumps(original))
            record["local"]["files"][name] = "0" * 64
            self.record.write_text(json.dumps(record))
            self.assertEqual(self.call("check")[0], 2)

    def test_component_addition_fails_check(self):
        self.capture()
        base = self.root / "packages/matrix-extra"
        base.mkdir()
        (base / "pyproject.toml").write_text('[project]\nname="matrix-extra"\n')
        self.assertEqual(self.call("check")[0], 1)

    def test_selected_review_never_mutates_sources(self):
        self.capture()
        before = sp.inventory(self.root, ["matrix-demo"])
        result, out, _ = self.call("compare", "--select", self.path)
        self.assertEqual(result, 0)
        self.assertEqual(list(json.loads(out)["files"]), [self.path])
        self.assertEqual(before, sp.inventory(self.root, ["matrix-demo"]))

    def test_status_rejects_fabricated_source_or_freeze(self):
        status = {"schema": "selective-distribution-status.v1", "kind": "manuscript_project",
                  "standalone_source_present": False, "current_source_freeze_qualified": False,
                  "remaining_requirements": ["Packaging pending"]}
        path = self.root / "DISTRIBUTION_STATUS.json"
        path.write_text(json.dumps(status))
        self.assertEqual(self.call("status")[0], 0)
        for field in ("standalone_source_present", "current_source_freeze_qualified"):
            path.write_text(json.dumps({**status, field: True}))
            self.assertEqual(self.call("status")[0], 2)


if __name__ == "__main__":
    unittest.main()
