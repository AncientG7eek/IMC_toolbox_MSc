from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class BuildClinicalPatchTablesTests(unittest.TestCase):
    def test_builds_filtered_train_and_test_tables(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        script = repository / "scripts/build_clinical_patch_tables.py"

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embeddings_dir = root / "embeddings"
            embeddings_dir.mkdir()
            clinical_path = root / "melted_table.csv"
            pd.DataFrame(
                [
                    {
                        "dataset": "danenberg",
                        "img_name": "101",
                        "feature": "Grade",
                        "value": "2",
                    },
                    {
                        "dataset": "danenberg",
                        "img_name": "102",
                        "feature": "Grade",
                        "value": "3",
                    },
                    {
                        "dataset": "cords",
                        "img_name": "201",
                        "feature": "Grade",
                        "value": "1",
                    },
                    {
                        "dataset": "danenberg",
                        "img_name": "101",
                        "feature": "subject_key",
                        "value": "patient-1",
                    },
                    {
                        "dataset": "danenberg",
                        "img_name": "102",
                        "feature": "subject_key",
                        "value": "patient-2",
                    },
                    {
                        "dataset": "cords",
                        "img_name": "201",
                        "feature": "subject_key",
                        "value": "patient-3",
                    },
                ]
            ).to_csv(clinical_path, index=False)
            patient_config = root / "patient_features.yaml"
            patient_config.write_text(
                "danenberg: subject_key\ncords: subject_key\n",
                encoding="utf-8",
            )

            train_rows = [
                {
                    "img_path": "/images/101.tiff",
                    "panel": "danenberg",
                    "coords0": "(0, 0)",
                    "coords1": "(128, 128)",
                },
                {
                    "img_path": "/images/102.tiff",
                    "panel": "danenberg",
                    "coords0": "(0, 0)",
                    "coords1": "(128, 128)",
                },
            ]
            np.save(
                embeddings_dir
                / "model-a_train_image_patches_embeddings_batch_0.npy",
                np.zeros((2, 4, 2, 2), dtype=np.float32),
            )
            pd.DataFrame(train_rows).to_csv(
                embeddings_dir
                / "model-a_train_image_patches_metadata_batch_0.csv",
                index=False,
            )

            np.save(
                embeddings_dir
                / "model-a_train_image_patches_embeddings_batch_1.npy",
                np.zeros((1, 4, 2, 2), dtype=np.float32),
            )
            pd.DataFrame([train_rows[0]]).to_csv(
                embeddings_dir
                / "model-a_train_image_patches_metadata_batch_1.csv",
                index=False,
            )

            test_row = {
                "img_path": "/images/102.tiff",
                "panel": "danenberg",
                "coords0": "(0, 128)",
                "coords1": "(128, 256)",
            }
            np.save(
                embeddings_dir
                / "model-a_test_image_patches_embeddings_batch_0.npy",
                np.zeros((1, 4, 2, 2), dtype=np.float32),
            )
            pd.DataFrame([test_row]).to_csv(
                embeddings_dir
                / "model-a_test_image_patches_metadata_batch_0.csv",
                index=False,
            )

            output_dir = root / "output"
            process = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--embeddings-dir",
                    str(embeddings_dir),
                    "--clinical-table",
                    str(clinical_path),
                    "--patient-config",
                    str(patient_config),
                    "--model",
                    "model-a",
                    "--dataset",
                    "danenberg",
                    "--feature",
                    "Grade",
                    "--output-dir",
                    str(output_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)

            train = pd.read_csv(
                output_dir / "model-a/train_meta_table.csv",
                dtype=str,
                keep_default_na=False,
            )
            test = pd.read_csv(
                output_dir / "model-a/test_meta_table.csv",
                dtype=str,
                keep_default_na=False,
            )

            self.assertEqual(
                train.columns.tolist(),
                [
                    "dataset",
                    "feature",
                    "patient",
                    "img_path",
                    "feature_value",
                    "coords0",
                    "coords1",
                    "embeddings_file",
                    "embedding_idx",
                ],
            )
            self.assertEqual(len(train), 3)
            self.assertEqual(train["dataset"].unique().tolist(), ["danenberg"])
            self.assertEqual(train["feature"].unique().tolist(), ["Grade"])
            self.assertEqual(
                train["patient"].tolist(),
                ["patient-1", "patient-2", "patient-1"],
            )
            self.assertEqual(
                train["embeddings_file"].unique().tolist(),
                [
                    str(
                        embeddings_dir
                        / "model-a_train_image_patches_embeddings_batch_0.npy"
                    ),
                    str(
                        embeddings_dir
                        / "model-a_train_image_patches_embeddings_batch_1.npy"
                    ),
                ],
            )
            self.assertEqual(
                train["embedding_idx"].tolist(),
                ["0", "1", "0"],
            )
            self.assertEqual(len(test), 1)
            self.assertEqual(test["feature_value"].tolist(), ["3"])
            self.assertTrue((output_dir / "build_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
