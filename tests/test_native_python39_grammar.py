import ast
from pathlib import Path
import unittest


class NativePython39Grammar(unittest.TestCase):
    def test_native_source_import_closure_uses_python39_grammar(self):
        root = Path(__file__).resolve().parents[1]
        sources = [
            "scripts/launch_native_survey.py", "scripts/native_scene_survey.py",
            "src/household_state_bench/__init__.py", "src/household_state_bench/suite.py",
            "src/household_state_bench/compiler.py", "src/household_state_bench/native_authoring.py",
            "src/household_state_bench/native_runtime_adapter.py",
            "scripts/launch_native_placement_probe.py", "scripts/native_placement_probe.py",
            "src/household_state_bench/native_placement_probe.py",
            "src/household_state_bench/placement_authoring.py",
        ]
        for relative in sources:
            with self.subTest(source=relative):
                ast.parse((root / relative).read_text(encoding="utf-8"),
                          filename=relative, feature_version=(3, 9))
        # Parsing with a feature version is not an actual Native3.9 import,
        # dependency/API check, EnvironmentInterface initialization or run.


if __name__ == "__main__":
    unittest.main()
