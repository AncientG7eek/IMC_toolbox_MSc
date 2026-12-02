from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from imc_curator.errors import CuratorUserError
from imc_curator.services.curation.finalize.finalize import (
    _validate_project_name_conflicts,
)
from imc_curator.services.curation.finalize.image_registry import (
    update_global_image_register,
)


class FinalizePreprocessedMigrationTests(unittest.TestCase):
    def test_own_existing_names_are_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            curated = root / "curated"
            curated.mkdir()
            pd.DataFrame(
                [
                    {
                        "global_path": "1.tiff",
                        "relative_path": "demo/data/processed/a.tiff",
                        "shape": "[1, 2, 2]",
                        "panel_name": "demo",
                        "cohort_name": "demo",
                        "project_name": "demo",
                    }
                ]
            ).to_csv(
                curated / "global_register_of_images.csv",
                index=False,
            )
            pd.DataFrame(
                [
                    {
                        "Standardized Feature": "Indication",
                        "Standardized Value": "CRC",
                        "Cohort": "demo",
                        "Original Feature": "Indication",
                        "Original Value": "CRC",
                    }
                ]
            ).to_csv(
                curated / "global_clinical_values.csv",
                index=False,
            )
            pd.DataFrame(
                [{"Marker Name": "CD3", "demo": "0"}]
            ).to_csv(
                curated / "global_marker_channels.csv",
                index=False,
            )
            config = {
                "curation": {
                    "curated_database_dir": str(curated),
                    "global_image_register_file": (
                        "global_register_of_images.csv"
                    ),
                    "global_clinical_values_file": (
                        "global_clinical_values.csv"
                    ),
                    "global_marker_channels_file": (
                        "global_marker_channels.csv"
                    ),
                }
            }

            _validate_project_name_conflicts(
                config,
                "demo",
                {"demo"},
                {"demo"},
            )

    def test_name_owned_by_other_project_blocks_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            curated = root / "curated"
            curated.mkdir()
            pd.DataFrame(
                [
                    {
                        "global_path": "1.tiff",
                        "relative_path": "other/data/processed/a.tiff",
                        "shape": "[1, 2, 2]",
                        "panel_name": "shared",
                        "cohort_name": "shared",
                        "project_name": "other",
                    }
                ]
            ).to_csv(
                curated / "global_register_of_images.csv",
                index=False,
            )
            pd.DataFrame(
                [
                    {
                        "Standardized Feature": "Indication",
                        "Standardized Value": "CRC",
                        "Cohort": "shared",
                        "Original Feature": "Indication",
                        "Original Value": "CRC",
                    }
                ]
            ).to_csv(
                curated / "global_clinical_values.csv",
                index=False,
            )
            pd.DataFrame(
                [{"Marker Name": "CD3", "shared": "0"}]
            ).to_csv(
                curated / "global_marker_channels.csv",
                index=False,
            )
            config = {
                "curation": {
                    "curated_database_dir": str(curated),
                    "global_image_register_file": (
                        "global_register_of_images.csv"
                    ),
                    "global_clinical_values_file": (
                        "global_clinical_values.csv"
                    ),
                    "global_marker_channels_file": (
                        "global_marker_channels.csv"
                    ),
                }
            }

            with self.assertRaisesRegex(
                CuratorUserError,
                "conflict with another project",
            ):
                _validate_project_name_conflicts(
                    config,
                    "demo",
                    {"shared"},
                    {"shared"},
                )

    def test_raw_register_row_and_symlink_move_to_processed_image(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "projects/demo"
            raw = project / "data/raw/selected/image.tiff"
            processed = project / "data/processed/image.tiff"
            raw.parent.mkdir(parents=True)
            processed.parent.mkdir(parents=True)
            for path in (raw, processed):
                tifffile.imwrite(
                    path,
                    np.zeros((2, 4, 4), dtype=np.uint16),
                    photometric="minisblack",
                    planarconfig="separate",
                )

            curated = root / "curated"
            all_images = curated / "all_images"
            all_images.mkdir(parents=True)
            register_path = curated / "global_register_of_images.csv"
            pd.DataFrame(
                [
                    {
                        "global_path": str(all_images / "1.tiff"),
                        "relative_path": (
                            "demo/data/raw/selected/image.tiff"
                        ),
                        "shape": "[2, 4, 4]",
                        "panel_name": "demo",
                        "cohort_name": "demo",
                        "project_name": "demo",
                    }
                ]
            ).to_csv(register_path, index=False)
            (all_images / "1.tiff").symlink_to(raw)

            panel_map = (
                project
                / "curation_manifests/extract/image_panel_map.csv"
            )
            panel_map.parent.mkdir(parents=True)
            with panel_map.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "tiff_file",
                        "panel_id",
                        "panel_signature",
                        "panel_file",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "tiff_file": (
                            "data/processed/image.tiff"
                        ),
                        "panel_id": "panel_demo",
                        "panel_signature": "cd3",
                        "panel_file": (
                            "metadata/markers/selected/demo.csv"
                        ),
                    }
                )

            image_clinical = curated / "global_image_clinical.csv"
            pd.DataFrame(columns=[
                "global_path",
                "relative_path",
                "Cohort",
                "Standardized Feature",
                "Standardized Value",
            ]).to_csv(image_clinical, index=False)

            update_global_image_register(
                register_path,
                all_images,
                project,
                processed.parent,
                panel_map,
                image_clinical,
                project_name="demo",
                relative_images_dir="data/processed",
                preprocessing_by_image={
                    "data/processed/image.tiff": "none",
                },
                preprocessing_manifest=(
                    "curation_manifests/extract/preprocessing.toml"
                ),
            )

            rows = pd.read_csv(register_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(
                rows.iloc[0]["relative_path"],
                "demo/data/processed/image.tiff",
            )
            self.assertEqual(
                rows.iloc[0]["preprocessing_signature"],
                "none",
            )
            self.assertEqual(
                (all_images / "1.tiff").resolve(),
                processed.resolve(),
            )


if __name__ == "__main__":
    unittest.main()
