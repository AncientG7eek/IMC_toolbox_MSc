from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from clinical_benchmark.config import BenchmarkConfig
from edoctor.analyze_paths import (
    _collapse_external,
    _macro_f1,
    _with_path_columns,
)
from edoctor.profiles import load_profiles
from edoctor.schema import EdoctorSchema


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PathAnalysisTests(unittest.TestCase):
    def test_edoctor_dummy_profile_fixture_loads(self) -> None:
        config = BenchmarkConfig.load(
            PROJECT_ROOT / "configs/examples/edoctor_dummy.yaml"
        )
        schema_value = config.edoctor["schema"]
        schema_path = Path(schema_value)
        if not schema_path.is_absolute():
            schema_path = config.config_path.parent / schema_path
        schema = EdoctorSchema.load(schema_path.resolve())
        profiles = load_profiles(config, schema)
        self.assertEqual(len(profiles), 4)
        self.assertEqual(
            {profile.dataset for profile in profiles.profiles},
            {"demo"},
        )

    def test_known_tissue_uses_observed_tissue_in_complete_path(self) -> None:
        frame = pd.DataFrame(
            {
                "sample_id": ["jackson-basel:patient:1"],
                "actual_tissue_type": ["breast"],
                "predicted_tissue_type": ["lung"],
                "actual_disease_type": ["HR+HER2-"],
                "predicted_disease_type": ["HR+HER2-"],
                "actual_grade": ["high"],
                "predicted_grade": ["high"],
            }
        )
        known = _with_path_columns(frame, use_known_tissue=True)
        inferred = _with_path_columns(frame, use_known_tissue=False)
        self.assertTrue(bool(known.iloc[0]["path_correct"]))
        self.assertFalse(bool(inferred.iloc[0]["path_correct"]))

    def test_external_majority_path_is_one_observed_path(self) -> None:
        rows = []
        for fold in range(3):
            rows.append(
                {
                    "sample_id": "jackson-basel:patient:1",
                    "fold": fold,
                    "actual_tissue_type": "breast",
                    "predicted_tissue_type": "breast",
                    "actual_disease_type": "HR+HER2-",
                    "predicted_disease_type": (
                        "HR+HER2-" if fold < 2 else "lung_squamous"
                    ),
                    "actual_grade": "high",
                    "predicted_grade": "high",
                    "path_correct": fold < 2,
                }
            )
        collapsed = _collapse_external(pd.DataFrame(rows))
        self.assertEqual(
            collapsed.iloc[0]["predicted_disease_type"],
            "HR+HER2-",
        )
        self.assertTrue(bool(collapsed.iloc[0]["path_correct"]))

    def test_disease_macro_f1_handles_missing_class_in_bootstrap_shape(
        self,
    ) -> None:
        actual = pd.Series(["A", "A", "B", "B"])
        predicted = pd.Series(["A", "A", "B", "A"])
        score = _macro_f1(actual, predicted)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
