#!/usr/bin/env python3
"""Build clinical benchmark metadata tables from precomputed patch embeddings.

The input directory is expected to contain matched files such as:

    MODEL_train_image_patches_embeddings_batch_3.npy
    MODEL_train_image_patches_metadata_batch_3.csv

Each metadata row corresponds to the same row index in the NPY array. Clinical
labels are joined from a melted table containing:

    dataset, img_name, feature, value

A dataset-to-feature YAML mapping identifies which melted feature contains the
patient ID. That value is written to an explicit ``patient`` output column.

The output tables are directly usable as ``paths.train_meta`` and
``paths.test_meta`` by ``clinical_benchmark``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from ruamel.yaml import YAML


DEFAULT_MODELS = (
    "ImmuVis-603-beta-768-ma1",
    "ImmuSwin-614-beta-768-ma1",
    "ImmuViT-610-beta-768-ma0",
)
DEFAULT_EMBEDDINGS_DIR = Path("/raid_encrypted/immucan/embeddings")
DEFAULT_CLINICAL_TABLE = Path(
    "/home/kacpie/Git/melted_table/results/melted_table.csv"
)
DEFAULT_PATIENT_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/clinical_patient_features.yaml"
)
EMBEDDING_PATTERN = re.compile(
    r"^(?P<model>.+)_(?P<split>train|test)_"
    r"image_patches_embeddings_batch_(?P<batch>\d+)\.npy$"
)
OUTPUT_COLUMNS = [
    "dataset",
    "feature",
    "patient",
    "img_path",
    "feature_value",
    "coords0",
    "coords1",
    "embeddings_file",
    "embedding_idx",
]


class BuildError(RuntimeError):
    """Raised when an input cannot be converted safely."""


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Join precomputed patch embeddings with melted clinical labels and "
            "create train/test metadata tables."
        )
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=DEFAULT_EMBEDDINGS_DIR,
        help=f"Directory containing NPY and metadata batches (default: {DEFAULT_EMBEDDINGS_DIR}).",
    )
    parser.add_argument(
        "--clinical-table",
        type=Path,
        default=DEFAULT_CLINICAL_TABLE,
        help=f"Melted clinical CSV (default: {DEFAULT_CLINICAL_TABLE}).",
    )
    parser.add_argument(
        "--patient-config",
        type=Path,
        default=DEFAULT_PATIENT_CONFIG,
        help=(
            "YAML mapping dataset -> feature containing the patient ID "
            f"(default: {DEFAULT_PATIENT_CONFIG})."
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help=(
            "Model prefix to include; repeat for multiple models. "
            f"Defaults to: {', '.join(DEFAULT_MODELS)}."
        ),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Clinical dataset to include; repeat for multiple datasets.",
    )
    parser.add_argument(
        "--feature",
        action="append",
        dest="features",
        help=(
            "Clinical feature to include; repeat for multiple features. "
            "If omitted, all non-patient-ID features in the selected datasets "
            "are included."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for generated model-specific tables.",
    )
    parser.add_argument(
        "--join-key",
        choices=("panel-image", "image"),
        default="panel-image",
        help=(
            "Join patch metadata to clinical rows by panel+image or image only. "
            "Use image-only only when image IDs are unique across selected datasets."
        ),
    )
    parser.add_argument(
        "--allow-missing-splits",
        action="store_true",
        help="Allow a model to have only one of train/test available.",
    )
    parser.add_argument(
        "--allow-empty-splits",
        action="store_true",
        help=(
            "Allow a discovered split to produce zero joined rows. By default "
            "this is treated as a join/filter error."
        ),
    )
    parser.add_argument(
        "--strict-pairs",
        action="store_true",
        help="Fail if an embedding batch lacks its corresponding metadata CSV.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite generated tables and manifests if they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate batch pairing and array/metadata row counts without writing tables.",
    )
    return parser.parse_args(argv)


def _normalized_token(value: object) -> str:
    return str(value).strip().casefold()


def _normalize_image_series(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip()
    normalized = normalized.str.replace("\\", "/", regex=False)
    normalized = normalized.str.rsplit("/", n=1).str[-1]
    normalized = normalized.str.replace(
        r"\.(?:tiff?|npy)$",
        "",
        regex=True,
        case=False,
    )
    normalized = normalized.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return normalized


def _discover_batches(
    embeddings_dir: Path,
    models: Iterable[str],
    strict_pairs: bool,
) -> tuple[dict[str, dict[str, list[tuple[int, Path, Path]]]], list[str]]:
    selected_models = set(models)
    discovered: dict[str, dict[str, list[tuple[int, Path, Path]]]] = {
        model: {"train": [], "test": []} for model in selected_models
    }
    warnings: list[str] = []

    for embedding_path in sorted(embeddings_dir.glob("*.npy")):
        match = EMBEDDING_PATTERN.match(embedding_path.name)
        if match is None:
            continue
        model = match.group("model")
        if model not in selected_models:
            continue
        split = match.group("split")
        metadata_name = embedding_path.name.replace(
            "_embeddings_batch_", "_metadata_batch_"
        ).replace(".npy", ".csv")
        metadata_path = embedding_path.with_name(metadata_name)
        if not metadata_path.exists():
            message = f"Missing metadata for embedding batch: {embedding_path}"
            if strict_pairs:
                raise BuildError(message)
            warnings.append(message)
            continue
        discovered[model][split].append(
            (int(match.group("batch")), embedding_path.resolve(), metadata_path.resolve())
        )

    for model in selected_models:
        for split in ("train", "test"):
            discovered[model][split].sort(key=lambda item: item[0])
    return discovered, warnings


def _load_clinical_table(
    path: Path,
    datasets: set[str] | None,
    features: set[str] | None,
    patient_features: dict[str, str],
) -> pd.DataFrame:
    clinical = pd.read_csv(
        path,
        dtype={
            "dataset": "string",
            "img_name": "string",
            "feature": "string",
            "value": "string",
        },
        low_memory=False,
    )
    required = {"dataset", "img_name", "feature", "value"}
    missing = required - set(clinical.columns)
    if missing:
        raise BuildError(
            f"Clinical table is missing columns: {', '.join(sorted(missing))}"
        )

    clinical = clinical[list(required)].copy()
    clinical["dataset_key"] = clinical["dataset"].map(_normalized_token)
    clinical["image_key"] = _normalize_image_series(clinical["img_name"])
    clinical["feature_key"] = clinical["feature"].map(_normalized_token)
    clinical["value"] = clinical["value"].str.strip()
    clinical = clinical[
        clinical["value"].notna()
        & clinical["value"].ne("")
        & clinical["image_key"].notna()
    ]

    if datasets:
        available = set(clinical["dataset_key"])
        missing_datasets = datasets - available
        if missing_datasets:
            raise BuildError(
                "Requested datasets not found: "
                + ", ".join(sorted(missing_datasets))
            )
        clinical = clinical[clinical["dataset_key"].isin(datasets)]

    selected_datasets = set(clinical["dataset_key"].unique())
    missing_patient_features = selected_datasets - set(patient_features)
    if missing_patient_features:
        raise BuildError(
            "No patient-ID feature configured for datasets: "
            + ", ".join(sorted(missing_patient_features))
        )

    patient_tables: list[pd.DataFrame] = []
    patient_feature_keys: dict[str, str] = {}
    for dataset_key in sorted(selected_datasets):
        feature_key = _normalized_token(patient_features[dataset_key])
        patient_feature_keys[dataset_key] = feature_key
        patient_rows = clinical[
            (clinical["dataset_key"] == dataset_key)
            & (clinical["feature_key"] == feature_key)
        ][["dataset_key", "image_key", "value"]].copy()
        if patient_rows.empty:
            raise BuildError(
                f"Configured patient feature {patient_features[dataset_key]!r} "
                f"was not found for dataset {dataset_key!r}."
            )
        patient_rows["patient"] = patient_rows["value"].str.strip()
        patient_rows = patient_rows[
            patient_rows["patient"].notna()
            & patient_rows["patient"].ne("")
        ]
        conflicting = patient_rows.groupby(
            ["dataset_key", "image_key"]
        )["patient"].nunique()
        if (conflicting > 1).any():
            examples = conflicting[conflicting > 1].head(10)
            raise BuildError(
                "An image has multiple patient IDs for its configured patient "
                f"feature in {dataset_key!r}:\n{examples.to_string()}"
            )
        patient_tables.append(
            patient_rows[["dataset_key", "image_key", "patient"]].drop_duplicates()
        )

    patient_map = pd.concat(patient_tables, ignore_index=True)
    clinical = clinical.merge(
        patient_map,
        on=["dataset_key", "image_key"],
        how="left",
        validate="many_to_one",
    )
    for dataset_key, feature_key in patient_feature_keys.items():
        clinical = clinical[
            ~(
                (clinical["dataset_key"] == dataset_key)
                & (clinical["feature_key"] == feature_key)
            )
        ]

    if features:
        available = set(clinical["feature_key"])
        missing_features = features - available
        if missing_features:
            raise BuildError(
                "Requested features not found in selected datasets: "
                + ", ".join(sorted(missing_features))
            )
        clinical = clinical[clinical["feature_key"].isin(features)]

    missing_patients = clinical["patient"].isna() | clinical["patient"].eq("")
    if missing_patients.any():
        examples = clinical.loc[
            missing_patients, ["dataset", "img_name", "feature"]
        ].head(10)
        raise BuildError(
            "Some selected patch labels have no patient ID from the configured "
            f"feature:\n{examples.to_string(index=False)}"
        )

    duplicate_mask = clinical.duplicated(
        ["dataset_key", "image_key", "feature_key"],
        keep=False,
    )
    if duplicate_mask.any():
        examples = clinical.loc[
            duplicate_mask,
            ["dataset", "img_name", "feature", "value"],
        ].head(10)
        raise BuildError(
            "Clinical labels are not unique by dataset/image/feature. Examples:\n"
            + examples.to_string(index=False)
        )
    if clinical.empty:
        raise BuildError("No usable clinical labels remain after filtering.")
    return clinical


def _load_patient_features(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise BuildError(f"Patient-feature config not found: {path}")
    yaml = YAML(typ="safe")
    with path.open("r") as handle:
        raw = yaml.load(handle) or {}
    if not isinstance(raw, dict) or not raw:
        raise BuildError(
            f"Patient-feature config must be a nonempty dataset mapping: {path}"
        )
    result: dict[str, str] = {}
    for dataset, feature in raw.items():
        dataset_key = _normalized_token(dataset)
        feature_name = str(feature).strip()
        if not dataset_key or not feature_name:
            raise BuildError(
                f"Invalid patient-feature entry in {path}: {dataset!r}: {feature!r}"
            )
        result[dataset_key] = feature_name
    return result


def _prepare_clinical_join(
    clinical: pd.DataFrame,
    join_key: str,
) -> tuple[pd.DataFrame, str | None]:
    if join_key == "panel-image":
        return clinical, None

    duplicate_images = clinical.duplicated(["image_key"], keep=False)
    if duplicate_images.any():
        examples = clinical.loc[
            duplicate_images, ["dataset", "img_name", "feature"]
        ].head(10)
        raise BuildError(
            "Image-only join is ambiguous because image IDs occur in multiple "
            "selected datasets. Examples:\n"
            + examples.to_string(index=False)
        )
    return clinical, "image"


def _validate_batch(
    embedding_path: Path,
    metadata_path: Path,
) -> tuple[tuple[int, ...], pd.DataFrame]:
    array = np.load(embedding_path, mmap_mode="r")
    try:
        if array.ndim < 2:
            raise BuildError(
                f"{embedding_path} must have at least two dimensions; "
                f"found shape {array.shape}."
            )
        metadata = pd.read_csv(
            metadata_path,
            dtype=str,
            keep_default_na=False,
            low_memory=False,
        )
        missing = {"img_path", "panel", "coords0", "coords1"} - set(
            metadata.columns
        )
        if missing:
            raise BuildError(
                f"{metadata_path} is missing columns: {', '.join(sorted(missing))}"
            )
        if len(metadata) != int(array.shape[0]):
            raise BuildError(
                f"Row-count mismatch for {embedding_path.name}: "
                f"embeddings={array.shape[0]} metadata={len(metadata)}"
            )
        trailing_shape = tuple(int(value) for value in array.shape[1:])
        return trailing_shape, metadata
    finally:
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()


def _join_batch(
    metadata: pd.DataFrame,
    clinical: pd.DataFrame,
    embedding_path: Path,
    join_key: str,
) -> pd.DataFrame:
    patches = metadata.copy()
    patches["image_key"] = _normalize_image_series(patches["img_path"])
    patches["panel_key"] = patches["panel"].map(_normalized_token)
    patches["embeddings_file"] = str(embedding_path)
    patches["embedding_idx"] = np.arange(len(patches), dtype=np.int64)

    if join_key == "panel-image":
        left_on = ["panel_key", "image_key"]
        right_on = ["dataset_key", "image_key"]
    else:
        left_on = ["image_key"]
        right_on = ["image_key"]

    joined = patches.merge(
        clinical,
        left_on=left_on,
        right_on=right_on,
        how="inner",
        validate="many_to_many",
    )
    if joined.empty:
        return joined
    joined["feature_value"] = joined["value"].astype(str)
    return joined[OUTPUT_COLUMNS]


def _safe_model_dir_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._") or "model"


def _check_output_paths(
    output_dir: Path,
    models: Iterable[str],
    force: bool,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    build_manifest = output_dir / "build_manifest.json"
    if build_manifest.exists() and not force:
        raise BuildError(
            f"Output already exists: {build_manifest}. Use --force to overwrite."
        )
    for model in models:
        model_dir = output_dir / _safe_model_dir_name(model)
        for name in ("train_meta_table.csv", "test_meta_table.csv", "manifest.json"):
            path = model_dir / name
            if path.exists() and not force:
                raise BuildError(
                    f"Output already exists: {path}. Use --force to overwrite."
                )
        paths[model] = model_dir
    return paths


def _write_table_atomically(
    path: Path,
    frame: pd.DataFrame,
    write_header: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if write_header else "a"
    frame.to_csv(path, mode=mode, header=write_header, index=False)


def build_tables(args: argparse.Namespace) -> int:
    embeddings_dir = args.embeddings_dir.expanduser().resolve()
    clinical_path = args.clinical_table.expanduser().resolve()
    patient_config_path = args.patient_config.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    models = list(dict.fromkeys(args.models or DEFAULT_MODELS))
    patient_features = _load_patient_features(patient_config_path)
    datasets = (
        {_normalized_token(value) for value in args.datasets}
        if args.datasets
        else set(patient_features)
    )
    features = (
        {_normalized_token(value) for value in args.features}
        if args.features
        else None
    )

    if not embeddings_dir.is_dir():
        raise BuildError(f"Embeddings directory not found: {embeddings_dir}")
    if not clinical_path.is_file():
        raise BuildError(f"Clinical table not found: {clinical_path}")
    if not (datasets is not None or features is not None):
        print(
            "Warning: no --dataset or --feature filter supplied; all available "
            "clinical labels will be expanded across every matching patch.",
            file=sys.stderr,
        )

    discovered, pair_warnings = _discover_batches(
        embeddings_dir,
        models,
        args.strict_pairs,
    )
    clinical = _load_clinical_table(
        clinical_path,
        datasets,
        features,
        patient_features,
    )
    clinical, effective_join_key = _prepare_clinical_join(clinical, args.join_key)
    if effective_join_key is not None:
        join_key = effective_join_key
    else:
        join_key = args.join_key

    missing_models = [
        model
        for model in models
        if not discovered[model]["train"] and not discovered[model]["test"]
    ]
    if missing_models:
        raise BuildError(
            "No matching embedding batches found for models: "
            + ", ".join(missing_models)
        )

    for model in models:
        if not args.allow_missing_splits:
            missing = [
                split
                for split in ("train", "test")
                if not discovered[model][split]
            ]
            if missing:
                raise BuildError(
                    f"{model} is missing batches for split(s): {', '.join(missing)}. "
                    "Use --allow-missing-splits to write only available splits."
                )

    output_paths = _check_output_paths(output_dir, models, args.force)
    all_manifest: dict[str, Any] = {
        "embeddings_dir": str(embeddings_dir),
        "clinical_table": str(clinical_path),
        "patient_config": str(patient_config_path),
        "patient_features": patient_features,
        "models": models,
        "datasets": sorted(datasets) if datasets else "all",
        "features": sorted(features) if features else "all",
        "join_key": join_key,
        "pair_warnings": pair_warnings,
        "generated": {},
    }

    if args.dry_run:
        for model in models:
            model_info = {}
            trailing_shape: tuple[int, ...] | None = None
            for split in ("train", "test"):
                batches = []
                for batch_number, embedding_path, metadata_path in discovered[
                    model
                ][split]:
                    current_shape, metadata = _validate_batch(
                        embedding_path, metadata_path
                    )
                    if trailing_shape is None:
                        trailing_shape = current_shape
                    elif current_shape != trailing_shape:
                        raise BuildError(
                            f"{model} has inconsistent embedding shapes: "
                            f"{trailing_shape} vs {current_shape} in {embedding_path}"
                        )
                    batches.append(
                        {
                            "batch": batch_number,
                            "embeddings_file": str(embedding_path),
                            "metadata_file": str(metadata_path),
                            "rows": len(metadata),
                            "embedding_shape": list(current_shape),
                        }
                    )
                model_info[split] = batches
            all_manifest["generated"][model] = model_info
        print(json.dumps(all_manifest, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        model_dir = output_paths[model]
        model_dir.mkdir(parents=True, exist_ok=True)
        model_manifest: dict[str, Any] = {
            "model": model,
            "embedding_shape": None,
            "batches": {},
            "rows": {},
            "matched_patch_rows": {},
            "unmatched_patch_rows": {},
            "datasets": {},
            "features": {},
        }
        trailing_shape: tuple[int, ...] | None = None

        for split in ("train", "test"):
            if not discovered[model][split]:
                continue
            output_path = model_dir / f"{split}_meta_table.csv"
            first_write = True
            total_output_rows = 0
            matched_patch_rows = 0
            unmatched_patch_rows = 0
            dataset_counts: Counter[str] = Counter()
            feature_counts: Counter[str] = Counter()
            batches_info: list[dict[str, Any]] = []
            temporary_path = output_path.with_name(
                f".{output_path.name}.{os.getpid()}.tmp"
            )
            temporary_path.unlink(missing_ok=True)
            try:
                for batch_number, embedding_path, metadata_path in discovered[
                    model
                ][split]:
                    current_shape, metadata = _validate_batch(
                        embedding_path, metadata_path
                    )
                    if trailing_shape is None:
                        trailing_shape = current_shape
                    elif current_shape != trailing_shape:
                        raise BuildError(
                            f"{model} has inconsistent embedding shapes: "
                            f"{trailing_shape} vs {current_shape} in {embedding_path}"
                        )

                    joined = _join_batch(
                        metadata,
                        clinical,
                        embedding_path,
                        join_key,
                    )
                    matched_in_batch = (
                        int(joined["embedding_idx"].nunique())
                        if not joined.empty
                        else 0
                    )
                    matched_patch_rows += matched_in_batch
                    unmatched_patch_rows += len(metadata) - matched_in_batch
                    if not joined.empty:
                        dataset_counts.update(joined["dataset"].astype(str))
                        feature_counts.update(joined["feature"].astype(str))
                        _write_table_atomically(
                            temporary_path,
                            joined,
                            write_header=first_write,
                        )
                        first_write = False
                        total_output_rows += len(joined)
                    batches_info.append(
                        {
                            "batch": batch_number,
                            "embeddings_file": str(embedding_path),
                            "metadata_file": str(metadata_path),
                            "input_patch_rows": len(metadata),
                            "matched_patch_rows": matched_in_batch,
                            "output_rows": len(joined),
                            "embedding_shape": list(current_shape),
                        }
                    )

                if first_write:
                    pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(
                        temporary_path, index=False
                    )
                    if not args.allow_empty_splits:
                        raise BuildError(
                            f"{model} produced no {split} rows after joining. "
                            "Check --dataset, --feature, --join-key, and the "
                            "patch panel/image identifiers."
                        )
                os.replace(temporary_path, output_path)
            except Exception:
                temporary_path.unlink(missing_ok=True)
                raise

            model_manifest["batches"][split] = batches_info
            model_manifest["rows"][split] = total_output_rows
            model_manifest["matched_patch_rows"][split] = matched_patch_rows
            model_manifest["unmatched_patch_rows"][split] = unmatched_patch_rows
            model_manifest["datasets"][split] = dict(sorted(dataset_counts.items()))
            model_manifest["features"][split] = dict(sorted(feature_counts.items()))

        model_manifest["embedding_shape"] = (
            list(trailing_shape) if trailing_shape is not None else None
        )
        manifest_path = model_dir / "manifest.json"
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=model_dir,
            prefix=".manifest-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(model_manifest, handle, indent=2)
            temporary_manifest = Path(handle.name)
        os.replace(temporary_manifest, manifest_path)
        all_manifest["generated"][model] = model_manifest
        print(
            f"{model}: train={model_manifest['rows'].get('train', 0)} rows, "
            f"test={model_manifest['rows'].get('test', 0)} rows -> {model_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "build_manifest.json"
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output_dir,
        prefix=".build-manifest-",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(all_manifest, handle, indent=2)
        temporary_manifest = Path(handle.name)
    os.replace(temporary_manifest, manifest_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return build_tables(args)
    except (BuildError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
