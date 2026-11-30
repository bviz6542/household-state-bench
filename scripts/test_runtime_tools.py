"""CPU integrity-tool boundary checks; never import or launch native code."""
import importlib.util
from pathlib import Path
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location("runtime_preflight", Path(__file__).with_name("runtime_preflight.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RuntimeIntegrityTests(unittest.TestCase):
    def test_checked_in_source_integrity(self):
        result = module.inspect_vendor()
        self.assertEqual(result["status"], "SOURCE_INTEGRITY_PASS")
        self.assertEqual(result["files_checked"], 356)

    def test_unsafe_paths_rejected(self):
        for path in ("/etc/passwd", "../x", "x/../y", "C:/file", "x\\file", "a//b", "./x", ""):
            with self.subTest(path=path), self.assertRaises(ValueError):
                module.relative_path(path)

    def test_missing_external_root_not_ready(self):
        with mock.patch.object(Path, "exists", return_value=False), mock.patch.object(Path, "is_file", return_value=False):
            result = module.inspect_external("missing-external-snapshot")
            self.assertEqual(result["status"], "EXTERNAL_INPUTS_MISSING_OR_DIFFERENT")
            self.assertFalse(any(row["exists"] for row in result["checks"]))

    def test_changed_source_detected(self):
        with mock.patch.object(module, "sha256", return_value="0" * 64):
            result = module.inspect_vendor()
            self.assertEqual(result["status"], "SOURCE_INTEGRITY_FAIL")
            self.assertEqual(result["files_checked"], len(result["failures"]))


if __name__ == "__main__":
    unittest.main()
