from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from imc_curator.services.discovery.examine.submodules.extract_ome_channels import (
    SCAN_COLUMNS,
    extract_tiff_metadata,
)


class TiffScanMetadataTests(unittest.TestCase):
    def test_without_ome_reports_physical_shape_not_ome_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "plain.tiff"
            with tifffile.TiffWriter(path) as writer:
                writer.write(np.zeros((8, 8), dtype=np.uint16))
                writer.write(np.ones((8, 8), dtype=np.uint16))

            channels, scan = extract_tiff_metadata(path, root)

        self.assertEqual(scan["status"], "ome_found_no_channels")
        self.assertEqual(scan["ome_image_count"], 0)
        self.assertEqual(scan["ome_channel_count"], 0)
        self.assertEqual(scan["series_count"], 2)
        self.assertEqual(scan["page_count"], 2)
        self.assertEqual(scan["first_series_shape"], "[8, 8]")
        self.assertEqual(scan["first_series_axes"], "YX")
        self.assertEqual(scan["ome_size_z"], "")
        self.assertEqual(
            set(SCAN_COLUMNS),
            {
                "tiff_path",
                "status",
                "ome_image_count",
                "ome_channel_count",
                "series_count",
                "page_count",
                "first_series_shape",
                "first_series_axes",
                "ome_size_z",
                "error",
            },
        )


if __name__ == "__main__":
    unittest.main()
