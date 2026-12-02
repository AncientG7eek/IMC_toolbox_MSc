from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from imc_curator.errors import CuratorUserError
from imc_curator.tools.visualize_tiff import (
    _tiff_stem,
    infer_output_dir,
    load_multichannel_tiff,
    visualize_tiff,
)


class VisualizeTiffTests(unittest.TestCase):
    def test_infers_project_and_ome_stem(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            projects_dir = root / "projects"
            tiff_path = (
                projects_dir
                / "baker_2026"
                / "data"
                / "raw"
                / "unpacked"
                / "S00T1_ROI2.ome.tiff"
            )
            tiff_path.parent.mkdir(parents=True)
            tiff_path.touch()

            with mock.patch.dict(
                os.environ,
                {"IMC_CURATOR_PROJECTS_DIR": str(projects_dir)},
                clear=False,
            ):
                output_dir = infer_output_dir(tiff_path)

        self.assertEqual(
            output_dir,
            root
            / "visualizations"
            / "baker_2026"
            / "S00T1_ROI2",
        )
        self.assertEqual(_tiff_stem(tiff_path), "S00T1_ROI2")

    def test_default_writes_contact_sheet_without_channel_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            projects_dir = root / "projects"
            tiff_path = (
                projects_dir
                / "demo"
                / "data"
                / "raw"
                / "selected"
                / "image.ome.tiff"
            )
            tiff_path.parent.mkdir(parents=True)
            data = np.arange(3 * 4 * 4, dtype=np.uint16).reshape(3, 4, 4)
            tifffile.imwrite(
                tiff_path,
                data,
                metadata={"axes": "CYX"},
                photometric="minisblack",
                planarconfig="separate",
            )

            with mock.patch.dict(
                os.environ,
                {"IMC_CURATOR_PROJECTS_DIR": str(projects_dir)},
                clear=False,
            ):
                output_dir = visualize_tiff(
                    tiff_path,
                    rgb_channels=(0, 1, 2),
                )

            self.assertEqual(
                output_dir,
                root / "visualizations" / "demo" / "image",
            )
            self.assertTrue((output_dir / "contact_sheet.png").is_file())
            self.assertTrue((output_dir / "rgb_composite.png").is_file())
            self.assertFalse(
                any(output_dir.glob("channel_*.png"))
            )

    def test_save_channels_flag_writes_individual_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            projects_dir = root / "projects"
            tiff_path = (
                projects_dir
                / "demo"
                / "data"
                / "raw"
                / "selected"
                / "image.ome.tiff"
            )
            tiff_path.parent.mkdir(parents=True)
            data = np.arange(3 * 4 * 4, dtype=np.uint16).reshape(3, 4, 4)
            tifffile.imwrite(
                tiff_path,
                data,
                metadata={"axes": "CYX"},
                photometric="minisblack",
                planarconfig="separate",
            )

            with mock.patch.dict(
                os.environ,
                {"IMC_CURATOR_PROJECTS_DIR": str(projects_dir)},
                clear=False,
            ):
                output_dir = visualize_tiff(
                    tiff_path,
                    save_channel_images=True,
                )

            for channel_index in range(3):
                self.assertTrue(
                    (
                        output_dir
                        / f"channel_{channel_index:03d}.png"
                    ).is_file()
                )

    def test_z_index_selects_one_plane(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stack.ome.tiff"
            data = np.arange(2 * 3 * 2 * 2, dtype=np.uint16).reshape(
                2,
                3,
                2,
                2,
            )
            tifffile.imwrite(
                path,
                data,
                metadata={"axes": "ZCYX"},
                photometric="minisblack",
                planarconfig="separate",
            )

            selected = load_multichannel_tiff(path, z_index=1)

        np.testing.assert_array_equal(selected, data[1])
        self.assertEqual(selected.shape, (3, 2, 2))

    def test_rejects_tiff_outside_projects_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            projects_dir = root / "projects"
            projects_dir.mkdir()
            external = root / "external" / "image.tiff"
            external.parent.mkdir()
            external.touch()

            with mock.patch.dict(
                os.environ,
                {"IMC_CURATOR_PROJECTS_DIR": str(projects_dir)},
                clear=False,
            ):
                with self.assertRaisesRegex(
                    CuratorUserError,
                    "outside the configured projects directory",
                ):
                    infer_output_dir(external)


if __name__ == "__main__":
    unittest.main()
