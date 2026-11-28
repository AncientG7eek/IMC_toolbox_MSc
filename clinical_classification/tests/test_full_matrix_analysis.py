from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from edoctor.analyze_full_matrix import (
    build_model_summary,
    build_transfer_table,
    plot_forest,
    plot_heatmap,
)
from edoctor.compare_grade_control import (
    CONTROL_EXPERIMENTS,
    INTERNAL_SCOPES,
)
from edoctor.compare_zeroshot import MODELS, _experiment_name


def _write_internal_run(
    root: Path,
    experiment: str,
    target: str,
    datasets: tuple[str, ...],
) -> None:
    mode_dir = root / "results" / experiment / "frozen"
    mode_dir.mkdir(parents=True)
    folds = pd.DataFrame(
        {
            "fold": range(10),
            "accuracy": [0.6] * 10,
            "macro_f1": [0.5 + 0.01 * fold for fold in range(10)],
            "auc": [0.7] * 10,
            "average_precision": [0.65] * 10,
        }
    )
    folds.to_csv(mode_dir / "fold_metrics.csv", index=False)
    labels = (
        ["low_or_intermediate", "high"]
        if target == "binary"
        else ["grade_1", "grade_2", "grade_3"]
    )
    rows = []
    for dataset in datasets:
        for fold in range(10):
            actual = labels[fold % len(labels)]
            rows.append(
                {
                    "sample_id": f"{dataset}:patient:{fold}",
                    "actual_grade": actual,
                    "predicted_grade": labels[(fold + 1) % len(labels)],
                    "fold": fold,
                }
            )
    pd.DataFrame(rows).to_csv(mode_dir / "oof_predictions.csv", index=False)


def _write_external_run(
    root: Path,
    experiment: str,
    target: str,
) -> None:
    mode_dir = root / "results" / experiment
    mode_dir.mkdir(parents=True)
    folds = pd.DataFrame(
        {
            "fold": range(10),
            "accuracy": [0.6] * 10,
            "macro_f1": [0.5 + 0.01 * fold for fold in range(10)],
            "auc": [0.7] * 10,
            "average_precision": [0.65] * 10,
        }
    )
    folds.to_csv(mode_dir / "external_fold_metrics.csv", index=False)
    labels = (
        ["low_or_intermediate", "high"]
        if target == "binary"
        else ["grade_1", "grade_2", "grade_3"]
    )
    rows = []
    for fold in range(10):
        for patient in range(12):
            actual = labels[patient % len(labels)]
            rows.append(
                {
                    "sample_id": f"jackson-basel:patient:{patient}",
                    "actual_grade": actual,
                    "predicted_grade": labels[
                        (patient + fold + 1) % len(labels)
                    ],
                    "training_fold": fold,
                }
            )
    pd.DataFrame(rows).to_csv(
        mode_dir / "external_predictions.csv",
        index=False,
    )


class FullMatrixAnalysisTests(unittest.TestCase):
    def test_end_to_end_tables_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            internal = root / "internal"
            control = root / "control"
            external = root / "external"
            output = root / "analysis"

            for target, scopes in INTERNAL_SCOPES.items():
                for tissue in ("danenberg", "cords"):
                    for experiment in scopes[tissue].values():
                        _write_internal_run(
                            internal,
                            experiment,
                            target,
                            (tissue,),
                        )
                for scope, experiments in CONTROL_EXPERIMENTS[target].items():
                    for experiment in experiments.values():
                        datasets = (
                            ("danenberg", "cords")
                            if scope == "all"
                            else (scope,)
                        )
                        _write_internal_run(
                            control,
                            experiment,
                            target,
                            datasets,
                        )
                for scope in ("pooled", "danenberg"):
                    for model in MODELS:
                        _write_external_run(
                            external,
                            _experiment_name(scope, target, model),
                            target,
                        )

            transfer = build_transfer_table(
                internal_suite=internal,
                control_suite=control,
                external_suite=external,
                seed=42,
                permutations=19,
                bootstrap=19,
            )
            summary = build_model_summary(
                internal_suite=internal,
                control_suite=control,
                external_suite=external,
            )
            self.assertEqual(len(transfer), 64)
            self.assertFalse(transfer["patient_p_holm"].isna().any())
            self.assertFalse(summary.empty)
            plot_forest(transfer, output / "forest.png")
            plot_heatmap(summary, output / "heatmap.png")
            self.assertTrue((output / "forest.png").is_file())
            self.assertTrue((output / "heatmap.png").is_file())


if __name__ == "__main__":
    unittest.main()
