from __future__ import annotations

import csv
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import tifffile
from typer.testing import CliRunner

from imc_curator.cli import app
from imc_curator.errors import CuratorUserError
from imc_curator.services.processing.project_preprocessing import (
    ensure_project_preprocessed,
    preprocess_project_images,
)


class ProjectPreprocessingTests(unittest.TestCase):
    def _build_project(self, root: Path) -> tuple[Path, dict]:
        project = root / "projects/demo"
        curated = root / "curated"
        selected = project / "data/raw/selected"
        selected.mkdir(parents=True)
        curated.mkdir()

        image_path = selected / "image.tiff"
        tifffile.imwrite(
            image_path,
            np.arange(2 * 4 * 4, dtype=np.uint16).reshape(2, 4, 4),
            metadata={"axes": "CYX"},
            photometric="minisblack",
            planarconfig="separate",
        )

        panel_path = project / "metadata/markers/selected/demo.csv"
        panel_path.parent.mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "biological_marker": "CD3",
                    "channel_number": 0,
                    "metal_isotope": "Nd143",
                },
                {
                    "biological_marker": "SMA",
                    "channel_number": 1,
                    "metal_isotope": "In115",
                },
            ]
        ).to_csv(panel_path, index=False)

        info_path = (
            project
            / "curation_manifests/extract/markers/demo.toml"
        )
        info_path.parent.mkdir(parents=True)
        info_path.write_text(
            'name = "demo"\nhash_id = "demo"\n',
            encoding="utf-8",
        )

        panel_map = (
            project
            / "curation_manifests/extract/image_panel_map.csv"
        )
        with panel_map.open("w", encoding="utf-8", newline="") as file:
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
                    "tiff_file": "data/raw/selected/image.tiff",
                    "panel_id": "panel_demo",
                    "panel_signature": "cd3;sma",
                    "panel_file": (
                        "metadata/markers/selected/demo.csv"
                    ),
                }
            )

        config = {
            "project_file_system": {
                "selected_images_dir": "data/raw/selected",
                "unpacked_images_dir": "data/raw/unpacked",
                "processed_images_dir": "data/processed",
            },
            "curation": {
                "curated_database_dir": str(curated),
                "preprocessing_config_file": "preprocessing.toml",
            },
        }
        return project, config

    def test_creates_preprocessed_images_manifest_and_panel_map(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project, config = self._build_project(root)

            result = preprocess_project_images(project, config)

            self.assertEqual(result.processed, 1)
            self.assertEqual(result.failed, 0)
            output = project / "data/processed/image.tiff"
            changed = project / "data/raw/selected/image.tiff"
            self.assertTrue(output.is_file())
            self.assertTrue(changed.is_file())

            with result.manifest_path.open("rb") as file:
                manifest = tomllib.load(file)
            self.assertTrue(manifest["complete"])
            self.assertTrue(manifest["applied"])
            self.assertEqual(
                manifest["images"][0]["output"],
                "data/processed/image.tiff",
            )

            panel_map = pd.read_csv(
                project
                / "curation_manifests/extract/image_panel_map.csv"
            )
            self.assertEqual(
                panel_map.iloc[0]["tiff_file"],
                "data/processed/image.tiff",
            )
            ensure_project_preprocessed(project, config)

    def test_missing_manifest_is_a_user_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project, config = self._build_project(root)

            with self.assertRaisesRegex(
                CuratorUserError,
                "Project images have not been preprocessed",
            ):
                ensure_project_preprocessed(project, config)

    def test_changed_global_pipeline_requires_reprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project, config = self._build_project(root)
            preprocess_project_images(project, config)

            config_path = (
                root / "curated/preprocessing.toml"
            )
            config_path.write_text(
                """
[preprocessing]
method = "none"

[denoising]
method = "none"
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                CuratorUserError,
                "does not match the current",
            ):
                ensure_project_preprocessed(project, config)

    def test_preprocess_all_discovers_projects_with_selected_images(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project, _config = self._build_project(root)

            with mock.patch.dict(
                os.environ,
                {
                    "IMC_CURATOR_PROJECTS_DIR": str(root / "projects"),
                    "IMC_CURATOR_CURATED_DATABASE_DIR": str(
                        root / "curated"
                    ),
                },
                clear=False,
            ):
                result = CliRunner().invoke(
                    app,
                    ["preprocess", "--all"],
                )

            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn(
                "Preprocessing project: demo",
                result.output,
            )
            self.assertTrue(
                (
                    project
                    / "curation_manifests/extract/preprocessing.toml"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
