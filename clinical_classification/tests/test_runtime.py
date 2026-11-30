from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

from clinical_benchmark.engine import load_runtime_config as engine_loader
from clinical_benchmark.runtime import load_runtime_config as runtime_loader


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RuntimeIsolationTests(unittest.TestCase):
    def test_engine_reexports_neutral_loader(self) -> None:
        self.assertIs(engine_loader, runtime_loader)

    def test_classical_feature_import_does_not_require_abmil_or_comet(
        self,
    ) -> None:
        script = """
import importlib.abc
import sys


class BlockOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("abmil", "comet_ml")
        if any(
            fullname == name or fullname.startswith(name + ".")
            for name in blocked
        ):
            raise ImportError(f"{fullname} is unavailable in this test")
        return None


sys.meta_path.insert(0, BlockOptionalDependencies())
import clinical_benchmark.classical.features
loaded = {
    name for name in sys.modules
    if name == "abmil"
    or name.startswith("abmil.")
    or name == "comet_ml"
    or name.startswith("comet_ml.")
}
if loaded:
    raise AssertionError(sorted(loaded))
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=completed.stderr or completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
