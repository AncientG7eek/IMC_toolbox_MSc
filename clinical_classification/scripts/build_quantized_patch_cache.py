#!/usr/bin/env python3
"""Convert clinical source images into quantized 128x128 patch TIFFs.

The output can be used by the existing source-image fine-tuning loader:

* one compressed uint8 TIFF per unique patch coordinate;
* regenerated train/test metadata pointing at those patch TIFFs;
* a matching panel configuration whose scaling bound is 255.

The original preprocessing pipeline from the benchmark config is applied once
before quantization. The generated benchmark config must disable preprocessing,
disable denoising, and retain only percentile scaling.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from ruamel.yaml import YAML
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import ImageBagStore
from clinical_benchmark.engine import load_runtime_config


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a compact uint8 patch cache for foundation-model fine-tuning."
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset to include; repeatable. Defaults to all configured datasets.",
    )
    parser.add_argument(
        "--feature",
        action="append",
        dest="features",
        help="Clinical feature to include; repeatable. Defaults to all configured.",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        help="Process only this many images per dataset/split for a smoke test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    return parser.parse_args(argv)


def _parse_point(value: object) -> tuple[int, int]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (tuple, list)) or len(parsed) != 2:
        raise ValueError(f"Invalid crop coordinate: {value!r}")
    return int(parsed[0]), int(parsed[1])


def _patch_stem(image_stem: str, coords0: tuple[int, int]) -> str:
    return f"{image_stem}__{coords0[0]}_{coords0[1]}"


def _load_split_metadata(
    path: Path,
    split: str,
    datasets: set[str],
    features: set[str],
    label_column: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"dataset", "feature", "img_path", "patient", "coords0", "coords1"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    if label_column not in frame.columns:
        raise ValueError(f"{path} is missing label column: {label_column}")
    frame = frame[
        frame["dataset"].isin(datasets)
        & frame["feature"].isin(features)
        & frame[label_column].str.strip().ne("")
    ].copy()
    frame["source_split"] = split
    return frame


def _save_patch(
    path: Path,
    patch: np.ndarray,
    compression: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.tiff")
    tifffile.imwrite(
        temporary,
        patch,
        photometric="minisblack",
        compression=compression,
        compressionargs={"level": 1} if compression == "zlib" else None,
        metadata=None,
    )
    temporary.replace(path)


def _build_panel_config(
    source_panel_config: dict[str, Any],
    datasets: list[str],
) -> dict[str, Any]:
    return {
        "paths": {
            "train": "train",
            "test": "test",
        },
        "datasets": datasets,
        "clip_limits": {dataset: 255.0 for dataset in datasets},
        "markers": {
            dataset: list(source_panel_config["markers"][dataset])
            for dataset in datasets
        },
    }


def _load_image_runtime(config: BenchmarkConfig):
    """Load only settings needed for source images.

    Building cached patches does not load the encoder or checkpoint. Avoid the
    architecture YAML so this preprocessing step also works while the model
    mount is unavailable.
    """
    runtime = load_runtime_config(config)
    if runtime.panel_config is None:
        raise ValueError(
            "The foundation-model adapter did not provide a panel "
            "configuration."
        )
    return runtime


def build_cache(args: argparse.Namespace) -> int:
    config = BenchmarkConfig.load(args.config)
    runtime = _load_image_runtime(config)
    datasets = list(dict.fromkeys(args.datasets or config.datasets))
    features = list(dict.fromkeys(args.features or config.features))
    dataset_set = set(datasets)
    feature_set = set(features)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise ValueError(
                f"Output directory is not empty: {output_dir}. Use --overwrite."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_frames: dict[str, pd.DataFrame] = {}
    patch_manifest_rows: list[dict[str, object]] = []
    clipping_counts: Counter[str] = Counter()
    expected_height, expected_width = config.crop_size
    data_config = dict(runtime.data_config)

    for split in ("train", "test"):
        source_path = config.train_meta if split == "train" else config.test_meta
        metadata = _load_split_metadata(
            source_path,
            split,
            dataset_set,
            feature_set,
            config.label_column,
        )
        converted_rows: list[pd.DataFrame] = []

        for dataset in datasets:
            dataset_rows = metadata[metadata["dataset"] == dataset]
            if dataset_rows.empty:
                raise ValueError(f"No {split} metadata for dataset {dataset}")
            patch_root = output_dir / split / dataset / "imgs"
            patch_root.mkdir(parents=True, exist_ok=True)
            source_store = ImageBagStore(
                runtime,
                dataset,
                data_config_overrides=data_config,
            )
            source_images = source_store.images[split]
            if not source_images:
                raise FileNotFoundError(
                    f"No images were found for {split}/{dataset}. Check "
                    "that the raw-image mount is available and that the "
                    "adapter image roots are correct."
                )
            image_groups = list(dataset_rows.groupby("img_path", sort=False))
            if args.limit_images is not None:
                image_groups = image_groups[: args.limit_images]
            converted_dataset_rows: list[pd.DataFrame] = []

            for image_path, image_rows in tqdm(
                image_groups,
                desc=f"{split}/{dataset}",
                unit="image",
            ):
                image_stem = Path(image_path).stem
                if image_stem not in source_images:
                    raise FileNotFoundError(
                        f"{split}/{dataset}: image {image_path!r} is absent "
                        "from the adapter image index."
                    )
                image, _channels = source_store.get(image_stem, split)
                image_array = image.numpy()
                height, width = image_array.shape[-2:]

                coordinate_rows = image_rows[
                    ["coords0", "coords1"]
                ].drop_duplicates()
                patch_names: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
                for coords0_text, coords1_text in coordinate_rows.itertuples(
                    index=False
                ):
                    coords0 = _parse_point(coords0_text)
                    coords1 = _parse_point(coords1_text)
                    crop_height = coords1[0] - coords0[0]
                    crop_width = coords1[1] - coords0[1]
                    if (crop_height, crop_width) != (
                        expected_height,
                        expected_width,
                    ):
                        raise ValueError(
                            f"{image_path}: crop {coords0}/{coords1} has shape "
                            f"{(crop_height, crop_width)}, expected "
                            f"{(expected_height, expected_width)}."
                        )
                    if (
                        coords0[0] < 0
                        or coords0[1] < 0
                        or coords1[0] > height
                        or coords1[1] > width
                    ):
                        raise ValueError(
                            f"{image_path}: crop {coords0}/{coords1} exceeds "
                            f"image shape {height}x{width}."
                        )
                    patch_name = _patch_stem(image_stem, coords0)
                    patch_path = patch_root / f"{patch_name}.tiff"
                    patch_float = image_array[
                        :,
                        coords0[0] : coords1[0],
                        coords0[1] : coords1[1],
                    ].astype(np.float32, copy=False)
                    low_count = int((patch_float < 0).sum())
                    high_count = int((patch_float > 1).sum())
                    clipping_counts[split] += low_count + high_count
                    patch_uint8 = np.rint(
                        np.clip(patch_float, 0.0, 1.0) * 255.0
                    ).astype(np.uint8)
                    if not patch_path.exists() or args.overwrite:
                        _save_patch(
                            patch_path,
                            patch_uint8,
                            compression="zlib",
                        )
                    patch_names[(coords0, coords1)] = patch_name
                    patch_manifest_rows.append(
                        {
                            "split": split,
                            "dataset": dataset,
                            "source_img_path": image_path,
                            "coords0": coords0_text,
                            "coords1": coords1_text,
                            "patch_path": str(patch_path),
                            "channels": int(patch_uint8.shape[0]),
                        }
                    )

                rows = image_rows.copy()
                rows["source_img_path"] = image_path
                rows["img_path"] = [
                    patch_names[(_parse_point(a), _parse_point(b))]
                    for a, b in rows[["coords0", "coords1"]].itertuples(
                        index=False
                    )
                ]
                rows["coords0"] = "(0, 0)"
                rows["coords1"] = f"({expected_height}, {expected_width})"
                converted_dataset_rows.append(rows)

            converted_rows.append(pd.concat(converted_dataset_rows, ignore_index=True))
        metadata_frames[split] = pd.concat(converted_rows, ignore_index=True)

    for split, frame in metadata_frames.items():
        frame.to_csv(output_dir / f"{split}_meta_table.csv", index=False)
    pd.DataFrame(patch_manifest_rows).to_csv(
        output_dir / "patch_manifest.csv",
        index=False,
    )

    panel = _build_panel_config(runtime.panel_config, datasets)
    yaml = YAML()
    with (output_dir / "patch_panel_config.yaml").open("w") as handle:
        yaml.dump(panel, handle)

    data_config = {
        "preprocessing_func": None,
        "denoising_func": None,
        "scaling_func": "percentile",
        "normalization_func": None,
        "operation_order": ["scaling"],
        "file_extension": "tiff",
    }
    manifest = {
        "source_config": str(config.config_path),
        "output_dir": str(output_dir),
        "datasets": datasets,
        "features": features,
        "unique_patches": len(patch_manifest_rows),
        "metadata_rows": {
            split: len(frame) for split, frame in metadata_frames.items()
        },
        "clipping_counts": dict(clipping_counts),
        "compression": "tiff zlib level 1",
        "quantization": "uint8: round(clip(preprocessed, 0, 1) * 255)",
        "benchmark_overrides": {
            "panel_config": str(output_dir / "patch_panel_config.yaml"),
            "train_meta": str(output_dir / "train_meta_table.csv"),
            "test_meta": str(output_dir / "test_meta_table.csv"),
            "image_data_config": data_config,
        },
    }
    with (output_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return build_cache(args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
