from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from clinical_benchmark.analysis.input_representation_statistics import (
    paired_fold_comparisons,
)
from clinical_benchmark.analysis.plot_input_triplets import (
    INPUT_SPECS,
    load_input_triplets,
    plot_input_triplets,
    summarize_input_triplets,
    task_display_label,
)


def _example_fold_metrics() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fold in range(10):
        for spec_index, spec in enumerate(INPUT_SPECS):
            base = 0.50 + 0.05 * spec_index + 0.002 * fold
            rows.append(
                {
                    "dataset": "demo",
                    "feature": "Grade",
                    "representation": spec.representation,
                    "pooling": spec.pooling,
                    "model": "logistic_l2",
                    "fold": fold,
                    "accuracy": base,
                    "macro_f1": base - 0.02,
                    "auc": base + 0.10,
                    "average_precision": base - 0.05,
                }
            )
    return pd.DataFrame(rows)


class InputTripletAnalysisTests(unittest.TestCase):
    def test_maps_internal_names_to_publication_labels(self) -> None:
        self.assertEqual(
            task_display_label("cords", "DX.name"),
            "Cords\nDiagnosis",
        )
        self.assertEqual(
            task_display_label("danenberg", "ERBB2_pos"),
            "Danenberg\nERBB2",
        )
        self.assertEqual(
            task_display_label("danenberg", "ERStatus"),
            "Danenberg\nER status",
        )
        self.assertEqual(
            task_display_label("new_cohort", "disease_type"),
            "New Cohort\nDisease Type",
        )
        self.assertEqual(
            next(spec.label for spec in INPUT_SPECS if spec.input_id == "embeddings"),
            "Foundation embeddings",
        )

    def test_loads_summarizes_plots_and_tests_complete_triplets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metrics_path = root / "fold_metrics.csv"
            _example_fold_metrics().to_csv(metrics_path, index=False)

            loaded = load_input_triplets(metrics_path)
            self.assertEqual(set(loaded["input"]), {"handcrafted", "embeddings", "joined"})

            summary = summarize_input_triplets(loaded)
            self.assertEqual(len(summary), 3)
            handcrafted = summary[summary["input"].eq("handcrafted")].iloc[0]
            self.assertAlmostEqual(
                handcrafted["mean_macro_f1"],
                0.489,
                places=6,
            )
            self.assertAlmostEqual(handcrafted["n_folds"], 10)

            plot_path, data_path = plot_input_triplets(
                loaded,
                root / "triplets.png",
            )
            self.assertTrue(plot_path.is_file())
            self.assertTrue(data_path.is_file())
            self.assertEqual(len(pd.read_csv(data_path)), 3)

            statistics = paired_fold_comparisons(loaded)
            self.assertEqual(len(statistics), 12)
            self.assertEqual(
                set(statistics["metric"]),
                {"accuracy", "macro_f1", "auc", "average_precision"},
            )
            self.assertTrue(
                statistics["p_holm_within_task_metric"].between(0.0, 1.0).all()
            )
            primary = statistics[statistics["metric"].eq("macro_f1")]
            self.assertTrue(
                primary["p_holm_primary_macro_f1"].between(0.0, 1.0).all()
            )

    def test_rejects_incomplete_joined_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metrics_path = root / "fold_metrics.csv"
            frame = _example_fold_metrics()
            frame = frame[
                frame["representation"].ne("frozen_embeddings_handcrafted")
            ]
            frame.to_csv(metrics_path, index=False)
            with self.assertRaisesRegex(ValueError, "Joined"):
                load_input_triplets(metrics_path)


if __name__ == "__main__":
    unittest.main()
