from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from imc_curator.services.discovery.examine.csv_parser import (
    _group_marker_tables,
    _remove_superseded_csv_forms,
    examine_marker_and_clinical_tables,
)
from imc_curator.services.discovery.examine.submodules.panel_assignment import (
    append_assignments,
    load_assignments,
)
from imc_curator.services.discovery.examine.submodules.panel_review_form import (
    create_panel_review,
)


class CsvPanelDedupTests(unittest.TestCase):
    def test_edited_duplicate_form_is_not_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_dir = root / "project"
            marker_dir = project_dir / "metadata/markers/unpacked"
            markers_output_dir = (
                project_dir / "curation_manifests/examine/markers"
            )
            marker_dir.mkdir(parents=True)
            markers_output_dir.mkdir(parents=True)

            panel = pd.DataFrame({"Marker": ["CD3"], "Channel": [1]})
            marker_files = []
            for batch in ("Batch1", "Batch2"):
                marker_file = marker_dir / f"{batch}_panel.csv"
                panel.to_csv(marker_file, index=False)
                marker_files.append(marker_file)
                create_panel_review(
                    panel_id=marker_file.stem,
                    panel_table=panel,
                    source_path=marker_file.relative_to(
                        project_dir
                    ).as_posix(),
                    markers_output_dir=markers_output_dir,
                    project_dir=project_dir,
                    parsed_columns=False,
                )

            edited_form = (
                markers_output_dir
                / "Batch2_panel/markers_form_Batch2_panel.toml"
            )
            edited_form.write_text(
                edited_form.read_text(encoding="utf-8").replace(
                    "name = ''",
                    "name = 'edited'",
                ),
                encoding="utf-8",
            )

            groups, _ = _group_marker_tables(marker_files)
            removed = _remove_superseded_csv_forms(
                markers_output_dir=markers_output_dir,
                project_dir=project_dir,
                groups=groups,
            )

            self.assertEqual(removed, {"Batch1_panel.csv"})
            self.assertFalse((markers_output_dir / "Batch1_panel").exists())
            self.assertTrue((markers_output_dir / "Batch2_panel").exists())

    def test_identical_csv_panels_share_one_form_and_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_dir = root / "project"
            marker_dir = project_dir / "metadata/markers/unpacked"
            image_dir = project_dir / "data/raw/unpacked"
            clinical_dir = project_dir / "metadata/clinical/unpacked"
            output_dir = project_dir / "curation_manifests/examine"
            markers_output_dir = output_dir / "markers"
            marker_dir.mkdir(parents=True)
            image_dir.mkdir(parents=True)
            clinical_dir.mkdir(parents=True)
            markers_output_dir.mkdir(parents=True)

            panel = pd.DataFrame(
                {
                    "Marker": ["CD3", "CD20"],
                    "Channel": [1, 2],
                }
            )
            marker_files = []
            for batch in ("Batch1", "Batch2"):
                marker_file = marker_dir / f"{batch}_panel.csv"
                panel.to_csv(marker_file, index=False)
                marker_files.append(marker_file)
                (image_dir / f"{batch}_001.tiff").touch()

            assignment_path = (
                markers_output_dir / "assign_images_to_panels.toml"
            )
            append_assignments(
                assignment_path,
                {
                    "panel_orphaned.csv": [
                        "data/raw/unpacked/Batch1_001.tiff"
                    ],
                    "Batch2_panel.csv": [
                        "data/raw/unpacked/Batch2_001.tiff"
                    ],
                },
            )

            for marker_file in marker_files:
                create_panel_review(
                    panel_id=marker_file.stem,
                    panel_table=panel,
                    source_path=marker_file.relative_to(
                        project_dir
                    ).as_posix(),
                    markers_output_dir=markers_output_dir,
                    project_dir=project_dir,
                    parsed_columns=False,
                )

            search_config = {
                "categories": {
                    "images": {"destination": str(image_dir)},
                    "marker_metadata": {"destination": str(marker_dir)},
                    "clinical_data": {"destination": str(clinical_dir)},
                }
            }

            with patch(
                "imc_curator.services.discovery.examine.csv_parser."
                "load_search_config",
                return_value=search_config,
            ):
                report = examine_marker_and_clinical_tables(
                    project_dir,
                    output_dir,
                )

            form_paths = list(
                markers_output_dir.glob("panel_*/markers_form_*.toml")
            )
            self.assertEqual(len(form_paths), 1)
            with form_paths[0].open("rb") as form_file:
                form = tomllib.load(form_file)
            self.assertEqual(len(form["source"]["paths"]), 2)

            assignments = load_assignments(assignment_path)
            self.assertNotIn("Batch1_panel.csv", assignments)
            self.assertNotIn("Batch2_panel.csv", assignments)
            self.assertNotIn("panel_orphaned.csv", assignments)
            canonical_entries = [
                values
                for key, values in assignments.items()
                if key.startswith("panel_")
            ]
            self.assertEqual(len(canonical_entries), 1)
            self.assertEqual(
                set(canonical_entries[0]),
                {
                    "data/raw/unpacked/Batch1_001.tiff",
                    "data/raw/unpacked/Batch2_001.tiff",
                },
            )
            self.assertFalse((markers_output_dir / "Batch1_panel").exists())
            self.assertFalse((markers_output_dir / "Batch2_panel").exists())
            self.assertIn("Found 1 marker panel table(s)", report)


if __name__ == "__main__":
    unittest.main()
