from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from imc_curator.commands.delete_dataset import delete_dataset


class DeleteDatasetTests(unittest.TestCase):
    def test_removes_orphaned_panels_and_empty_split_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            projects_dir = root / "projects"
            curated_dir = root / "curated"
            project_dir = projects_dir / "deleted_project"
            project_dir.mkdir(parents=True)
            curated_dir.mkdir()

            register_path = curated_dir / "global_register_of_images.csv"
            pd.DataFrame(
                [
                    {
                        "global_path": str(
                            curated_dir / "all_images" / "1.tiff"
                        ),
                        "relative_path": "active_project/data/image.tiff",
                        "shape": "10,10,1",
                        "panel_name": "active_panel",
                        "cohort_name": "active_cohort",
                        "project_name": "active_project",
                    },
                    {
                        "global_path": str(
                            curated_dir / "all_images" / "2.tiff"
                        ),
                        "relative_path": "deleted_project/data/image.tiff",
                        "shape": "10,10,1",
                        "panel_name": "deleted_panel",
                        "cohort_name": "deleted_cohort",
                        "project_name": "deleted_project",
                    },
                ]
            ).to_csv(register_path, index=False)

            image_clinical_path = curated_dir / "global_image_clinical.csv"
            pd.DataFrame(
                [
                    {
                        "global_path": "1.tiff",
                        "relative_path": "active_project/data/image.tiff",
                        "Cohort": "active_cohort",
                        "Standardized Feature": "Grade",
                        "Standardized Value": "high",
                    },
                    {
                        "global_path": "2.tiff",
                        "relative_path": "deleted_project/data/image.tiff",
                        "Cohort": "deleted_cohort",
                        "Standardized Feature": "Grade",
                        "Standardized Value": "low",
                    },
                ]
            ).to_csv(image_clinical_path, index=False)

            clinical_values_path = curated_dir / "global_clinical_values.csv"
            pd.DataFrame(
                [
                    {
                        "Standardized Feature": "Grade",
                        "Standardized Value": "high",
                        "Cohort": "active_cohort",
                        "Original Feature": "Grade",
                        "Original Value": "high",
                    },
                    {
                        "Standardized Feature": "Grade",
                        "Standardized Value": "low",
                        "Cohort": "deleted_cohort",
                        "Original Feature": "Grade",
                        "Original Value": "low",
                    },
                ]
            ).to_csv(clinical_values_path, index=False)

            marker_channels_path = curated_dir / "global_marker_channels.csv"
            pd.DataFrame(
                [
                    {
                        "Marker Name": "CD3",
                        "active_panel": "1.0",
                        "deleted_panel": "2.0",
                        "orphaned_panel": "3.0",
                    },
                    {
                        "Marker Name": "orphan_marker",
                        "active_panel": "",
                        "deleted_panel": "4.0",
                        "orphaned_panel": "",
                    },
                ]
            ).to_csv(marker_channels_path, index=False)

            all_images_dir = curated_dir / "all_images"
            all_images_dir.mkdir()
            empty_target = root / "image.tiff"
            empty_target.touch()
            (all_images_dir / "1.tiff").symlink_to(empty_target)
            (all_images_dir / "2.tiff").symlink_to(empty_target)

            split_dir = curated_dir / "split"
            for subset, panel, global_name in (
                ("train", "active_panel", "1.tiff"),
                ("test", "deleted_panel", "2.tiff"),
                ("test", "orphaned_panel", "3.tiff"),
            ):
                destination = split_dir / subset / panel / global_name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(empty_target)

            config = {
                "curation": {
                    "curated_database_dir": str(curated_dir),
                    "global_image_register_file": register_path.name,
                    "global_image_clinical_file": image_clinical_path.name,
                    "global_clinical_values_file": clinical_values_path.name,
                    "global_marker_channels_file": marker_channels_path.name,
                    "global_images_subdir": all_images_dir.name,
                    "global_split_subdir": split_dir.name,
                }
            }

            with (
                patch(
                    "imc_curator.commands.delete_dataset.get_projects_dir",
                    return_value=projects_dir,
                ),
                patch(
                    "imc_curator.commands.delete_dataset.load_config",
                    return_value=config,
                ),
                patch(
                    "imc_curator.commands.delete_dataset.typer.confirm",
                    return_value=True,
                ),
            ):
                delete_dataset("deleted_project")

            self.assertFalse(project_dir.exists())
            register = pd.read_csv(register_path)
            self.assertEqual(register["project_name"].tolist(), ["active_project"])

            markers = pd.read_csv(marker_channels_path)
            self.assertEqual(
                list(markers.columns),
                ["Marker Name", "active_panel"],
            )
            self.assertEqual(markers["Marker Name"].tolist(), ["CD3"])
            self.assertTrue((all_images_dir / "1.tiff").is_symlink())
            self.assertFalse((all_images_dir / "2.tiff").exists())
            self.assertTrue(
                (split_dir / "train" / "active_panel" / "1.tiff").is_symlink()
            )
            self.assertFalse((split_dir / "test").exists())


if __name__ == "__main__":
    unittest.main()
