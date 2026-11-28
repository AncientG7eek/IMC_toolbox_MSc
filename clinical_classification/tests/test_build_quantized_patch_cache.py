from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from ruamel.yaml import YAML

class QuantizedPatchCacheTests(unittest.TestCase):
    def test_builds_compressed_patches_and_patch_metadata(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        script = repository / "scripts/build_quantized_patch_cache.py"

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for split in ("train", "test"):
                image_dir = root / f"images/{split}/demo/imgs"
                image_dir.mkdir(parents=True)
                np.save(
                    image_dir / f"{split}-image.npy",
                    np.linspace(0, 4, 2 * 32 * 32, dtype=np.float32).reshape(
                        2, 32, 32
                    ),
                )
            panel_config = {
                "paths": {
                    "train": str(root / "images/train"),
                    "test": str(root / "images/test"),
                },
                "datasets": ["demo"],
                "clip_limits": {"demo": 4.0},
                "markers": {"demo": ["CD3", "CD8"]},
            }

            rows = []
            for split in ("train", "test"):
                for coords in (((0, 0), (16, 16)), ((0, 16), (16, 32))):
                    rows.append(
                        {
                            "dataset": "demo",
                            "feature": "Grade",
                            "patient": "patient-1",
                            "img_path": f"{split}-image.npy",
                            "feature_value": "low",
                            "coords0": str(coords[0]),
                            "coords1": str(coords[1]),
                            "embeddings_file": "",
                            "embedding_idx": -1,
                        }
                    )
            metadata = pd.DataFrame(rows)
            train_meta = root / "train_meta.csv"
            test_meta = root / "test_meta.csv"
            metadata.iloc[:2].to_csv(train_meta, index=False)
            metadata.iloc[2:].to_csv(test_meta, index=False)
            benchmark_config = root / "benchmark.yaml"
            with benchmark_config.open("w") as handle:
                YAML().dump(
                    {
                        "paths": {
                            "train_meta": str(train_meta),
                            "test_meta": str(test_meta),
                            "output_dir": str(root / "results"),
                        },
                        "foundation_model": {
                            "adapter": (
                                "clinical_benchmark.foundation_models.dummy:"
                                "DummyFoundationAdapter"
                            ),
                            "embedding_dim": 4,
                            "options": {
                                "image_roots": {
                                    "train": str(root / "images/train"),
                                    "test": str(root / "images/test"),
                                },
                                "panel_config": panel_config,
                            },
                        },
                        "data": {
                            "datasets": ["demo"],
                            "features": ["Grade"],
                            "label_column": "feature_value",
                            "patient_column": "patient",
                            "crop_size": [16, 16],
                            "enforce_crop_size": True,
                            "image_data_config": {
                                "preprocessing_func": None,
                                "denoising_func": None,
                                "scaling_func": "percentile",
                                "normalization_func": None,
                                "operation_order": ["scaling"],
                                "file_extension": "npy",
                            },
                        },
                    },
                    handle,
                )

            output_dir = root / "patch_cache"
            process = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--config",
                    str(benchmark_config),
                    "--output-dir",
                    str(output_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)

            train = pd.read_csv(output_dir / "train_meta_table.csv", dtype=str)
            patch_path = (
                output_dir
                / "train/demo/imgs"
                / f"{train.iloc[0]['img_path']}.tiff"
            )
            self.assertTrue(patch_path.exists())
            patch = tifffile.imread(patch_path)
            self.assertEqual(patch.shape, (2, 16, 16))
            self.assertEqual(patch.dtype, np.uint8)
            self.assertEqual(train["coords0"].unique().tolist(), ["(0, 0)"])
            self.assertEqual(train["coords1"].unique().tolist(), ["(16, 16)"])

            with (output_dir / "patch_panel_config.yaml").open() as handle:
                panel = YAML().load(handle)
            self.assertEqual(panel["clip_limits"]["demo"], 255.0)
            self.assertTrue((output_dir / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
