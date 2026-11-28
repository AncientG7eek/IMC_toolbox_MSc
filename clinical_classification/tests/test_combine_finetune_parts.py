from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class CombineFinetunePartsTests(unittest.TestCase):
    def test_combines_seven_endpoint_outputs(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        script = repository / "scripts/combine_finetune_parts.py"
        tasks = [
            ("danenberg", "Grade"),
            ("danenberg", "ERStatus"),
            ("danenberg", "ERBB2_pos"),
            ("danenberg", "PAM50"),
            ("cords", "Grade"),
            ("cords", "Relapse"),
            ("cords", "DX.name"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parts = root / "parts"
            for fold, (dataset, feature) in enumerate(tasks):
                mode_dir = parts / f"{dataset}__{feature}" / "finetune"
                task_dir = mode_dir / f"{dataset}__{feature}"
                task_dir.mkdir(parents=True)
                (task_dir / "oof_prediction.csv").write_text("ok\n")
                pd.DataFrame(
                    [
                        {
                            "mode": "finetune",
                            "head": "gated_abmil",
                            "dataset": dataset,
                            "feature": feature,
                            "fold": fold,
                            "macro_f1": 0.5,
                        }
                    ]
                ).to_csv(mode_dir / "fold_metrics.csv", index=False)

            output = root / "combined"
            process = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--parts-root",
                    str(parts),
                    "--output-dir",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            combined = pd.read_csv(output / "finetune/fold_metrics.csv")
            self.assertEqual(len(combined), 7)
            self.assertEqual(
                set(zip(combined.dataset, combined.feature)),
                set(tasks),
            )


if __name__ == "__main__":
    unittest.main()
