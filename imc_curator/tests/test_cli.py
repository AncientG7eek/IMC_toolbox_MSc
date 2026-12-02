from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from typer.testing import CliRunner

from imc_curator.cli import app
from imc_curator.error_handling import handle_user_errors


class CliCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_generate_command_is_visible(self) -> None:
        result = self.runner.invoke(app, ["--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("generate", result.output)
        self.assertNotIn("generate-experiment", result.output)
        self.assertNotIn("plot-multichannel", result.output)
        self.assertIn("Populate a project", result.output)
        self.assertIn("Examine marker", result.output)

    def test_generate_help_works(self) -> None:
        result = self.runner.invoke(app, ["generate", "--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("--output", result.output)

    def test_legacy_generate_experiment_alias_works(self) -> None:
        result = self.runner.invoke(
            app,
            ["generate-experiment", "--help"],
        )

        self.assertEqual(result.exit_code, 0)

    def test_preprocess_command_is_visible(self) -> None:
        result = self.runner.invoke(app, ["--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("preprocess", result.output)

    def test_preprocess_help_works(self) -> None:
        result = self.runner.invoke(app, ["preprocess", "--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("[name]", result.output)
        self.assertIn("--force", result.output)
        self.assertIn("--all", result.output)

    def test_visualize_tiff_help_works(self) -> None:
        result = self.runner.invoke(app, ["visualize-tiff", "--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("--z-index", result.output)
        self.assertIn("--rgb", result.output)
        self.assertIn("--save-channels", result.output)

    def test_finalize_help_includes_purge_raw(self) -> None:
        result = self.runner.invoke(app, ["finalize", "--help"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("--purge-raw", result.output)

    def test_curate_and_finalize_require_project_preprocessing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "demo").mkdir()
            for command in ("curate", "finalize"):
                with self.subTest(command=command):
                    result = self.runner.invoke(
                        app,
                        [command, "demo"],
                        env={
                            **os.environ,
                            "IMC_CURATOR_PROJECTS_DIR": temp_dir,
                            "IMC_CURATOR_CURATED_DATABASE_DIR": temp_dir,
                        },
                    )

                    self.assertEqual(result.exit_code, 2)
                    self.assertIn(
                        "Project images have not been preprocessed",
                        result.output,
                    )
                    self.assertIn(
                        "imc-curator preprocess demo",
                        result.output,
                    )
                    self.assertNotIn("Traceback", result.output)

    def test_project_commands_missing_project_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for command in (
                "inspect",
                "populate",
                "examine",
                "extract",
                "preprocess",
                "curate",
                "finalize",
                "delete-dataset",
            ):
                with self.subTest(command=command):
                    result = self.runner.invoke(
                        app,
                        [command, "missing"],
                        env={
                            **os.environ,
                            "IMC_CURATOR_PROJECTS_DIR": temp_dir,
                        },
                    )

                    self.assertEqual(result.exit_code, 2)
                    self.assertIn(
                        "Project with name 'missing' does not exist",
                        result.output,
                    )
                    self.assertIn(
                        "imc-curator init --source <PATH_OR_URL> "
                        "--name missing",
                        result.output,
                    )
                    self.assertNotIn("Traceback", result.output)

    def test_populate_missing_inspect_manifest_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "baker_2026").mkdir()
            result = self.runner.invoke(
                app,
                ["populate", "baker_2026"],
                env={
                    **os.environ,
                    "IMC_CURATOR_PROJECTS_DIR": temp_dir,
                },
            )

        self.assertEqual(result.exit_code, 2)
        self.assertIn("required workflow manifest is missing", result.output)
        self.assertIn(
            "imc-curator inspect baker_2026",
            result.output,
        )
        self.assertNotIn("Traceback", result.output)

    def test_adapt_unknown_model_is_actionable(self) -> None:
        result = self.runner.invoke(app, ["adapt", "unknown"])

        self.assertEqual(result.exit_code, 2)
        self.assertIn(
            "No adapt module is available for model 'unknown'",
            result.output,
        )
        self.assertIn("immuvis", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_init_invalid_source_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.runner.invoke(
                app,
                [
                    "init",
                    "--source",
                    str(Path(temp_dir, "does-not-exist")),
                    "--name",
                    "demo",
                ],
                env={
                    **os.environ,
                    "IMC_CURATOR_PROJECTS_DIR": temp_dir,
                },
            )

        self.assertEqual(result.exit_code, 2)
        self.assertIn("is not an existing local path", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_generate_missing_curated_table_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.runner.invoke(
                app,
                [
                    "generate",
                    "--output",
                    str(Path(temp_dir, "experiment.csv")),
                ],
                env={
                    **os.environ,
                    "IMC_CURATOR_CURATED_DATABASE_DIR": temp_dir,
                },
            )

        self.assertEqual(result.exit_code, 2)
        self.assertIn(
            "Curated image-clinical table does not exist",
            result.output,
        )
        self.assertIn("Run finalization", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_preprocess_missing_raw_images_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "demo").mkdir()
            result = self.runner.invoke(
                app,
                ["preprocess", "demo"],
                env={
                    **os.environ,
                    "IMC_CURATOR_PROJECTS_DIR": temp_dir,
                    "IMC_CURATOR_CURATED_DATABASE_DIR": temp_dir,
                },
            )

        self.assertEqual(result.exit_code, 2)
        self.assertIn(
            "Raw selected images do not exist",
            result.output,
        )
        self.assertIn("Run extraction first", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_preprocess_requires_project_or_all(self) -> None:
        result = self.runner.invoke(app, ["preprocess"])

        self.assertEqual(result.exit_code, 2)
        self.assertIn("Provide a project name or use --all", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_preprocess_rejects_project_with_all(self) -> None:
        result = self.runner.invoke(
            app,
            ["preprocess", "demo", "--all"],
        )

        self.assertEqual(result.exit_code, 2)
        self.assertIn("not both", result.output)
        self.assertNotIn("Traceback", result.output)

    def test_unexpected_errors_keep_their_traceback(self) -> None:
        def unexpected_command() -> None:
            raise RuntimeError("programming bug")

        with self.assertRaisesRegex(RuntimeError, "programming bug"):
            handle_user_errors(unexpected_command)()


if __name__ == "__main__":
    unittest.main()
