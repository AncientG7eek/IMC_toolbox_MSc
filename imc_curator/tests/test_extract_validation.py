from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from imc_curator.cli import app
from imc_curator.errors import CuratorUserError
from imc_curator.services.discovery.extract.validation import (
    validate_extract_regexes,
)


class ExtractValidationTests(unittest.TestCase):
    def test_reports_all_invalid_marker_and_clinical_regexes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            examine_dir = Path(temp_dir) / "examine"
            marker_form = (
                examine_dir
                / "markers"
                / "panel"
                / "markers_form_panel.toml"
            )
            marker_form.parent.mkdir(parents=True)
            marker_form.write_text(
                "[marker_parsing]\n"
                'biological_marker_regex = "*"\n'
                'metal_isotope_regex = "("\n',
                encoding="utf-8",
            )
            clinical_form = (
                examine_dir
                / "clinical"
                / "cohort"
                / "clinical_form_cohort.toml"
            )
            clinical_form.parent.mkdir(parents=True)
            clinical_form.write_text(
                "[clinical_matching]\n"
                'image_name_regex = "[abc"\n'
                'id_value_regex = ""\n',
                encoding="utf-8",
            )

            with self.assertRaises(CuratorUserError) as context:
                validate_extract_regexes(examine_dir)

        message = str(context.exception)
        self.assertIn("biological_marker_regex", message)
        self.assertIn("metal_isotope_regex", message)
        self.assertIn("image_name_regex", message)
        self.assertIn(str(marker_form), message)
        self.assertIn(str(clinical_form), message)

    def test_extract_validates_regexes_before_creating_selected_images(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            projects_dir = Path(temp_dir) / "projects"
            project_dir = projects_dir / "baker_2026"
            clinical_form = (
                project_dir
                / "curation_manifests"
                / "examine"
                / "clinical"
                / "combined"
                / "clinical_form_combined.toml"
            )
            clinical_form.parent.mkdir(parents=True)
            clinical_form.write_text(
                "[clinical_matching]\n"
                'image_name_regex = "*"\n'
                'id_value_regex = ""\n',
                encoding="utf-8",
            )

            result = CliRunner().invoke(
                app,
                ["extract", "baker_2026"],
                env={
                    **os.environ,
                    "IMC_CURATOR_PROJECTS_DIR": str(projects_dir),
                },
            )

            self.assertEqual(result.exit_code, 2)
            self.assertIn(
                "Extraction cannot start because one or more "
                "regular expressions are invalid",
                result.output,
            )
            self.assertIn("image_name_regex", result.output)
            self.assertNotIn("Traceback", result.output)
            self.assertFalse(
                (project_dir / "data" / "raw" / "selected").exists()
            )


if __name__ == "__main__":
    unittest.main()
