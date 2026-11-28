from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from clinical_benchmark.results.experiment_summary import (
    AGGREGATE_METRICS,
    _backbone_from_experiment,
    build_aggregate_summaries,
    _write_aggregate_summaries,
)


class ExperimentSummaryTests(unittest.TestCase):
    def _registry(self) -> pd.DataFrame:
        rows = [
            {
                "experiment": "610_ViT_logreg",
                "mode": "frozen",
                "head": "logistic_regression",
                "dataset": "cords",
                "feature": "Grade",
                "mean_macro_f1": 0.5,
            },
            {
                "experiment": "610_ViT_logreg",
                "mode": "frozen",
                "head": "logistic_regression",
                "dataset": "danenberg",
                "feature": "ERStatus",
                "mean_macro_f1": 0.7,
            },
            {
                "experiment": "610_ViT_abmil",
                "mode": "frozen",
                "head": "gated_abmil",
                "dataset": "cords",
                "feature": "Grade",
                "mean_macro_f1": 0.6,
            },
            {
                "experiment": "610_ViT_abmil",
                "mode": "frozen",
                "head": "gated_abmil",
                "dataset": "danenberg",
                "feature": "ERStatus",
                "mean_macro_f1": 0.8,
            },
            {
                "experiment": "603_Conv_logreg",
                "mode": "frozen",
                "head": "logistic_regression",
                "dataset": "cords",
                "feature": "Grade",
                "mean_macro_f1": 0.4,
            },
            {
                "experiment": "603_Conv_logreg",
                "mode": "frozen",
                "head": "logistic_regression",
                "dataset": "danenberg",
                "feature": "ERStatus",
                "mean_macro_f1": 0.6,
            },
        ]
        frame = pd.DataFrame(rows)
        for metric in AGGREGATE_METRICS:
            if metric == "mean_macro_f1":
                continue
            frame[metric] = 0.0
        return frame

    def test_backbone_extraction(self) -> None:
        self.assertEqual(
            _backbone_from_experiment("610_ViT_logreg"),
            "610_ViT",
        )
        self.assertEqual(
            _backbone_from_experiment("614_Swin_abmil"),
            "614_Swin",
        )

    def test_aggregate_summaries_average_features_and_sort(self) -> None:
        experiment, backbone, backbone_head = build_aggregate_summaries(
            self._registry()
        )
        self.assertEqual(
            experiment["experiment"].tolist(),
            ["610_ViT_abmil", "610_ViT_logreg", "603_Conv_logreg"],
        )
        self.assertEqual(
            experiment["avg_mean_macro_f1"].tolist(),
            [0.7, 0.6, 0.5],
        )
        self.assertEqual(
            backbone["backbone"].tolist(),
            ["610_ViT", "603_Conv"],
        )
        self.assertEqual(
            backbone["avg_mean_macro_f1"].tolist(),
            [0.65, 0.5],
        )
        self.assertEqual(len(backbone_head), 3)

    def test_writes_three_summary_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = _write_aggregate_summaries(
                self._registry(),
                Path(temp_dir),
            )
            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertTrue(path.exists())
                self.assertEqual(
                    pd.read_csv(path)["avg_mean_macro_f1"].is_monotonic_decreasing,
                    True,
                )

    def test_backbone_is_none_for_backbone_independent_modes(self) -> None:
        registry = self._registry()
        extra_rows = []
        for mode, head, score in (
            ("handcrafted_crop__source", "pca_rbf_svm", 0.65),
            ("class_prior", "prior", 0.30),
        ):
            row = {
                "experiment": "603_Conv_classical",
                "mode": mode,
                "head": head,
                "dataset": "cords",
                "feature": "Grade",
                "mean_macro_f1": score,
            }
            for metric in AGGREGATE_METRICS:
                row.setdefault(metric, 0.0)
            extra_rows.append(row)
        _, _, backbone_head = build_aggregate_summaries(
            pd.concat([registry, pd.DataFrame(extra_rows)], ignore_index=True)
        )
        independent = backbone_head[
            backbone_head["mode"].isin(
                {"handcrafted_crop__source", "class_prior"}
            )
        ]
        self.assertEqual(len(independent), 2)
        self.assertTrue(independent["backbone"].isna().all())


if __name__ == "__main__":
    unittest.main()
