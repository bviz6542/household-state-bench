from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
import uuid

from household_state_bench.assets import safe_path, verify_assets
from household_state_bench.cli import main
from household_state_bench.suite import (
    INPUT_FILES, build_bundle, definitions_path, file_sha256,
    inspect_case, validate_definitions,
)


@contextmanager
def temporary_directory():
    # Mode0700 from tempfile is inaccessible under this Windows sandbox ACL.
    # Use an exclusive normal-inheritance directory within this checkout.
    base = Path(__file__).resolve().parents[1] / "build" / "test-scratch"
    base.mkdir(parents=True, exist_ok=True)
    path = base / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        target = path.resolve()
        if not target.is_relative_to(base.resolve()) or target == base.resolve():
            raise RuntimeError("Refusing cleanup outside the test scratch directory")
        shutil.rmtree(target)


class PortableReleaseTests(unittest.TestCase):
    def test_actual_five_refined_designs_reproduce_checked_in_definitions(self):
        result = validate_definitions()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual([row["options"] for row in result["cases"]], [262, 250, 250, 238, 250])
        self.assertFalse(result["native_geometry_verified"])
        self.assertFalse(result["models_executed"])

    def test_package_resource_data_equals_checkout_definitions(self):
        resource = Path(__import__("household_state_bench").__file__).parent / "data"
        checkout = definitions_path()
        for filename in INPUT_FILES:
            self.assertEqual(file_sha256(resource / filename), file_sha256(checkout / filename))
        self.assertEqual(validate_definitions(resource)["status"], "PASS")

    def test_fresh_build_is_deterministic_and_never_overwrites_old_results(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            left, right = root / "left", root / "right"
            build_bundle(left)
            build_bundle(right)
            self.assertEqual((left / "manifest.json").read_bytes(), (right / "manifest.json").read_bytes())
            manifest = json.loads((left / "manifest.json").read_text(encoding="utf-8"))
            for row in manifest["files"]:
                self.assertEqual(file_sha256(left / row["path"]), row["sha256"])
            self.assertFalse(manifest["native_ready"])
            self.assertFalse(manifest["seeds_reserved"])
            self.assertEqual(list(left.rglob("*.gz")), [])
            with self.assertRaises(FileExistsError):
                build_bundle(left)

    def test_inspect_is_public_by_default_and_run_blocks_before_any_native_import(self):
        public = inspect_case("9501")
        self.assertNotIn("human_plan", public)
        self.assertIn("human_plan", inspect_case("9501", private=True))
        output, error = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            status = main(["run", "9501", "--policy", "qwen"])
        self.assertEqual(status, 2)
        self.assertIn("not a native episode", error.getvalue())
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("habitat", sys.modules)

    def test_protocol_lock_mutation_fails_closed(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            for filename in INPUT_FILES:
                shutil.copyfile(definitions_path() / filename, root / filename)
            lock = json.loads((root / "protocol_lock.json").read_text(encoding="utf-8"))
            lock["protocol"]["robot_choice_cap"] = 1
            (root / "protocol_lock.json").write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Protocol lock"):
                validate_definitions(root)

    def test_inspect_rejects_tampered_nested_private_data_in_public_snapshot(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            for filename in INPUT_FILES:
                shutil.copyfile(definitions_path() / filename, root / filename)
            public = json.loads((root / "public_tasks.json").read_text(encoding="utf-8"))
            public[0]["complexity"]["human_plan"] = ["SECRET_FUTURE_ACTION"]
            public[0]["object_catalog"][0]["goal_flags"] = [True] * 15
            (root / "public_tasks.json").write_text(json.dumps(public), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Checked-in task JSON"):
                inspect_case("9501", root)

    def test_metadata_only_and_payload_bytes_are_separate_checks(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            assets = root / "assets"
            assets.mkdir()
            metadata = assets / "bindings.json"
            metadata.write_text("{}", encoding="utf-8")
            external = root / "external"
            external.mkdir()
            model = external / "prop.glb"
            model.write_bytes(b"fake test bytes, not an actual mesh")
            manifest = assets / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1,
                "files": [{"path": "assets/bindings.json", "size_bytes": metadata.stat().st_size, "sha256": file_sha256(metadata)}],
                "external_files": [{"path": "prop.glb", "size_bytes": model.stat().st_size, "sha256": file_sha256(model)}],
            }), encoding="utf-8")
            self.assertEqual(verify_assets(manifest)["status"], "METADATA_ONLY")
            result = verify_assets(manifest, external)
            self.assertEqual(result["status"], "PAYLOAD_BYTES_VERIFIED")
            self.assertFalse(result["native_fit_support_reach_or_inside_verified"])
            model.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Size/SHA256"):
                verify_assets(manifest, external)

    def test_inventory_paths_cannot_escape_selected_root(self):
        for value in ("../escape.glb", "/outside", "C:/secret", "folder\\escape", ""):
            with self.assertRaises(ValueError):
                safe_path(Path.cwd(), value)


if __name__ == "__main__":
    unittest.main()
