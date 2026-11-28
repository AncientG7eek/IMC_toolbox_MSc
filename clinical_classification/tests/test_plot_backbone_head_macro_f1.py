from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from clinical_benchmark.analysis.plot_backbone_head_macro_f1 import (
    FINETUNED_BACKGROUND,
    FROZEN_BACKGROUND,
    build_comparison_table,
    plot_comparison,
)


class BackboneHeadPlotTests(unittest.TestCase):
    def test_combines_sorts_colors_and_saves_plot(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            classical = root / "classical.csv"
            neural = root / "neural.csv"
            pd.DataFrame(
                [
                    {
                        "backbone": "603_Conv",
                        "mode": "handcrafted_crop__source",
                        "head": "lda",
                        "avg_mean_macro_f1": 0.40,
                        "avg_macro_f1_std": 0.05,
                    },
                    {
                        "backbone": "603_Conv",
                        "mode": "frozen_embeddings__mean",
                        "head": "logistic_l2",
                        "avg_mean_macro_f1": 0.55,
                        "avg_macro_f1_std": 0.04,
                    }
                ]
            ).to_csv(classical, index=False)
            pd.DataFrame(
                [
                    {
                        "backbone": "610_ViT",
                        "mode": "finetune",
                        "head": "abmil",
                        "avg_mean_macro_f1": 0.72,
                        "avg_macro_f1_std": 0.03,
                    },
                    {
                        "backbone": "603_Conv",
                        "mode": "frozen",
                        "head": "logistic_regression",
                        "avg_mean_macro_f1": 0.60,
                        "avg_macro_f1_std": 0.04,
                    },
                ]
            ).to_csv(neural, index=False)

            table = build_comparison_table(classical, neural)
            self.assertEqual(
                table["avg_mean_macro_f1"].tolist(),
                [0.72, 0.60, 0.55, 0.40],
            )
            self.assertEqual(
                table["background_color"].tolist(),
                [
                    FINETUNED_BACKGROUND,
                    FROZEN_BACKGROUND,
                    FROZEN_BACKGROUND,
                    None,
                ],
            )
            handcrafted = table[
                table["mode"].eq("handcrafted_crop__source")
            ].iloc[0]
            self.assertTrue(pd.isna(handcrafted["backbone"]))
            self.assertNotIn("603_Conv", handcrafted["plot_label"])

            output = root / "plot.png"
            plot_path, data_path = plot_comparison(table, output)
            self.assertTrue(plot_path.is_file())
            self.assertTrue(data_path.is_file())
            saved = pd.read_csv(data_path)
            self.assertEqual(
                saved["avg_mean_macro_f1"].tolist(),
                [0.72, 0.6, 0.55, 0.4],
            )


if __name__ == "__main__":
    unittest.main()
