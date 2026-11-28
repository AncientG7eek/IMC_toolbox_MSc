"""Runner for classical clinical classification benchmarks."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import BenchmarkTask
from clinical_benchmark.metrics import compute_metrics

from .config import ClassicalBenchmarkConfig
from .cell_masks import extract_cell_mask_tables
from .crop_features import extract_crop_instance_tables
from .features import (
    POOLING_MEMBERS,
    SampleFeatureTable,
    build_joined_mean_tables,
    extract_crop_marker_tables,
    load_cell_feature_tables,
    load_frozen_embedding_tables,
    pool_bag,
)
from .models import EstimatorSpec, build_model_specs, fit_and_predict
from .single_cells import extract_single_cell_tables


METRICS = ("accuracy", "macro_f1", "auc", "average_precision")
SUMMARY_KEYS = [
    "dataset",
    "feature",
    "representation",
    "pooling",
    "model",
]
SUMMARY_COLUMNS = [
    *SUMMARY_KEYS,
    "n_patients",
    "n_folds",
    "mean_accuracy",
    "accuracy_std",
    "mean_macro_f1",
    "macro_f1_std",
    "mean_auc",
    "auc_std",
    "mean_average_precision",
    "average_precision_std",
    "oof_accuracy",
    "oof_macro_f1",
    "oof_auc",
    "oof_average_precision",
    "tuning_statuses",
    "selected_parameters",
    "fit_seconds_total",
]
SKIPPED_COLUMNS = [
    "dataset",
    "feature",
    "representation",
    "pooling",
    "model",
    "reason",
]
FEATURE_MANIFEST_COLUMNS = [
    "dataset",
    "representation",
    "pooling",
    "n_features",
    "n_samples",
    "feature_index",
    "feature_name",
]
SOURCE_CACHE_REPRESENTATIONS = {
    "handcrafted": "handcrafted_crop",
    "cell_masks": "cell_masks",
    "single_cells": "single_cell_features",
}


def _feature_cache_dir(config: ClassicalBenchmarkConfig) -> Path:
    value = config.feature_cache_dir or (config.output_dir / "cache")
    return value.expanduser().resolve()


def _probabilities_to_logits(
    probabilities: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    if num_classes == 2:
        return np.log(clipped[:, 1] / clipped[:, 0])[:, None]
    return np.log(clipped)


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        frame.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        with temporary_path.open("w") as handle:
            json.dump(payload, handle, indent=2, default=str)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _table_matrix(
    table: SampleFeatureTable,
    task: BenchmarkTask,
    pooling: str,
) -> np.ndarray:
    sample_ids = [bag.sample_id for bag in task.bags]
    missing = [
        sample_id for sample_id in sample_ids if sample_id not in table.values
    ]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} feature rows are missing for samples: {preview}"
        )
    dimensions = {
        np.asarray(table.values[sample_id]).ndim for sample_id in sample_ids
    }
    if dimensions == {1}:
        return table.matrix(sample_ids)
    if pooling == "source":
        return table.matrix(sample_ids)
    if dimensions != {2}:
        raise ValueError(
            "Expected one-dimensional fixed-vector rows or two-dimensional "
            f"crop bags, got dimensions {sorted(dimensions)}."
        )
    return np.stack(
        [
            pool_bag(table.values[sample_id], pooling)
            for sample_id in sample_ids
        ]
    ).astype(np.float32, copy=False)


def _prepare_representations(
    base_config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
) -> tuple[
    dict[tuple[str, str], dict[str, SampleFeatureTable]],
    list[str],
    list[dict[str, object]],
]:
    tables: dict[tuple[str, str], dict[str, SampleFeatureTable]] = {}
    warnings: list[str] = []
    manifest: list[dict[str, object]] = []
    feature_cache_dir = _feature_cache_dir(config)
    handcrafted_by_dataset: dict[str, SampleFeatureTable] = {}
    frozen_by_dataset: dict[str, SampleFeatureTable] = {}

    if "handcrafted" in config.representations:
        handcrafted, handcrafted_warnings = extract_crop_marker_tables(
            base_config,
            tasks,
            cache_dir=feature_cache_dir,
            use_cache=config.use_handcrafted_cache,
            cache_only=config.cache_only,
        )
        warnings.extend(handcrafted_warnings)
        handcrafted_by_dataset = handcrafted
        tables[("handcrafted_crop", "source")] = handcrafted
        for dataset, table in handcrafted.items():
            manifest.append(
                {
                    "dataset": dataset,
                    "representation": "handcrafted_crop",
                    "pooling": "source",
                    "n_features": len(table.feature_names),
                    "n_samples": len(table.values),
                }
            )
            for index, feature_name in enumerate(table.feature_names):
                manifest.append(
                    {
                        "dataset": dataset,
                        "representation": "handcrafted_crop",
                        "pooling": "source",
                        "feature_index": index,
                        "feature_name": feature_name,
                    }
                )

    if "cell" in config.representations:
        if not config.cell_feature_files:
            warnings.append(
                "Cell representation requested but no --cell-features file was "
                "provided; true cell composition and spatial features were skipped."
            )
        else:
            cell_tables = load_cell_feature_tables(config.cell_feature_files)
            tables[("cell_features", "source")] = cell_tables
            for dataset, table in cell_tables.items():
                manifest.append(
                    {
                        "dataset": dataset,
                        "representation": "cell_features",
                        "pooling": "source",
                        "n_features": len(table.feature_names),
                        "n_samples": len(table.values),
                    }
                )

    if "cell_masks" in config.representations:
        if not config.cell_mask_dirs and not config.cache_only:
            warnings.append(
                "Cell-mask representation requested but no --cell-mask-dir was "
                "provided; mask-derived cell features were skipped."
            )
        if config.cell_mask_dirs or config.cache_only:
            mask_tables, mask_warnings = extract_cell_mask_tables(
                base_config,
                tasks,
                config.cell_mask_dirs,
                config.cell_mask_maps,
                config.cell_min_area,
                cache_dir=feature_cache_dir,
                use_cache=config.use_handcrafted_cache,
                cache_only=config.cache_only,
            )
            warnings.extend(mask_warnings)
            tables[("cell_masks", "source")] = mask_tables
            for dataset, table in mask_tables.items():
                manifest.append(
                    {
                        "dataset": dataset,
                        "representation": "cell_masks",
                        "pooling": "source",
                        "n_features": len(table.feature_names),
                        "n_samples": len(table.values),
                    }
                )
                for index, feature_name in enumerate(table.feature_names):
                    manifest.append(
                        {
                            "dataset": dataset,
                            "representation": "cell_masks",
                            "pooling": "source",
                            "feature_index": index,
                            "feature_name": feature_name,
                        }
                    )

    if "single_cells" in config.representations:
        if not config.single_cell_sources:
            warnings.append(
                "single_cells representation requested but no "
                "--single-cell-source was provided."
            )
        else:
            single_cell_tables, single_cell_warnings = extract_single_cell_tables(
                base_config,
                tasks,
                config.single_cell_sources,
                config.single_cell_panel or Path("/missing-panel.csv"),
                config.single_cell_image_map or Path("/missing-image-map.csv"),
                config.single_cell_intensity_prefix,
                config.cell_min_area,
                cache_dir=feature_cache_dir,
                use_cache=config.use_handcrafted_cache,
                cache_only=config.cache_only,
            )
            warnings.extend(single_cell_warnings)
            tables[("single_cell_features", "source")] = single_cell_tables
            for dataset, table in single_cell_tables.items():
                manifest.append(
                    {
                        "dataset": dataset,
                        "representation": "single_cell_features",
                        "pooling": "source",
                        "n_features": len(table.feature_names),
                        "n_samples": len(table.values),
                    }
                )
                for index, feature_name in enumerate(table.feature_names):
                    manifest.append(
                        {
                            "dataset": dataset,
                            "representation": "single_cell_features",
                            "pooling": "source",
                            "feature_index": index,
                            "feature_name": feature_name,
                        }
                    )

    if config.require_complete_cache:
        _require_source_feature_tables(tasks, config, tables, warnings)

    if "frozen" in config.representations:
        frozen_by_dataset, frozen_warnings = load_frozen_embedding_tables(
            tasks,
            base_config.embedding_cache_size,
        )
        warnings.extend(frozen_warnings)
        for pooling in config.pooling_sets:
            tables[("frozen_embeddings", pooling)] = frozen_by_dataset
        for dataset, table in frozen_by_dataset.items():
            manifest.append(
                {
                    "dataset": dataset,
                    "representation": "frozen_embeddings",
                    "pooling": "varies",
                    "n_features": len(table.feature_names),
                    "n_samples": len(table.values),
                }
            )

    if "joined" in config.representations:
        joined_tables, joined_warnings = build_joined_mean_tables(
            tasks,
            frozen_by_dataset,
            handcrafted_by_dataset,
        )
        warnings.extend(joined_warnings)
        tables[("frozen_embeddings_handcrafted", "mean")] = joined_tables
        for dataset, table in joined_tables.items():
            manifest.append(
                {
                    "dataset": dataset,
                    "representation": "frozen_embeddings_handcrafted",
                    "pooling": "mean",
                    "n_features": len(table.feature_names),
                    "n_samples": len(table.values),
                }
            )
    if config.require_complete_cache:
        _require_feature_tables(tasks, config, tables, warnings)
    return tables, warnings, manifest


def _require_feature_tables(
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
    tables: dict[tuple[str, str], dict[str, SampleFeatureTable]],
    warnings: list[str],
) -> None:
    datasets = sorted({task.dataset for task in tasks})
    missing: list[str] = []
    requested_representations = [
        representation
        for representation in config.representations
        if representation not in {"cell"}
    ]
    if "frozen" in requested_representations:
        frozen_tables = tables.get(("frozen_embeddings", config.pooling_sets[0]), {})
        for dataset in datasets:
            if dataset not in frozen_tables:
                missing.append(f"frozen/{dataset}")
    if "joined" in requested_representations:
        joined_tables = tables.get(
            ("frozen_embeddings_handcrafted", "mean"),
            {},
        )
        for dataset in datasets:
            table = joined_tables.get(dataset)
            if table is None:
                missing.append(f"joined/{dataset}")
                continue
            expected_samples = {
                bag.sample_id
                for task in tasks
                if task.dataset == dataset
                for bag in task.bags
            }
            absent = expected_samples - set(table.values)
            if absent:
                missing.append(
                    f"joined/{dataset} "
                    f"({len(absent)}/{len(expected_samples)} records missing)"
                )
    missing.extend(_missing_source_tables(tasks, config, tables))
    if missing:
        details = " | ".join(warnings[-5:])
        raise RuntimeError(
            "Required feature caches are incomplete: "
            + ", ".join(missing)
            + (f". Recent warnings: {details}" if details else "")
        )


def _missing_source_tables(
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
    tables: dict[tuple[str, str], dict[str, SampleFeatureTable]],
) -> list[str]:
    datasets = sorted({task.dataset for task in tasks})
    missing: list[str] = []
    for representation in config.representations:
        key = SOURCE_CACHE_REPRESENTATIONS.get(representation)
        if key is None:
            continue
        available = tables.get((key, "source"), {})
        for dataset in datasets:
            table = available.get(dataset)
            if table is None:
                missing.append(f"{representation}/{dataset}")
                continue
            expected_records = {
                (
                    bag.patient_id
                    if representation == "single_cells"
                    else bag.sample_id
                )
                for task in tasks
                if task.dataset == dataset
                for bag in task.bags
            }
            absent_records = expected_records - set(table.values)
            if absent_records:
                missing.append(
                    f"{representation}/{dataset} "
                    f"({len(absent_records)}/{len(expected_records)} "
                    "records missing)"
                )
    return missing


def _require_source_feature_tables(
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
    tables: dict[tuple[str, str], dict[str, SampleFeatureTable]],
    warnings: list[str],
) -> None:
    missing = _missing_source_tables(tasks, config, tables)
    if missing:
        details = " | ".join(warnings[-5:])
        raise RuntimeError(
            "Required feature caches are incomplete: "
            + ", ".join(missing)
            + (f". Recent warnings: {details}" if details else "")
        )


def prepare_feature_cache(
    base_config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
) -> dict[str, object]:
    """Extract source-derived features into a reusable cache and verify them."""

    source_representations = tuple(
        representation
        for representation in config.representations
        if representation in SOURCE_CACHE_REPRESENTATIONS
    )
    prepare_crop_instances = "crop_instances" in config.representations
    if not source_representations and not prepare_crop_instances:
        raise ValueError(
            "Feature preparation requires at least one of: handcrafted, "
            "cell_masks, single_cells, crop_instances."
        )
    preparation_config = replace(
        config,
        representations=source_representations,
        cache_only=False,
        require_complete_cache=not config.allow_partial_source_coverage,
        build_experiment_registry=False,
    )
    if source_representations:
        tables, warnings, manifest = _prepare_representations(
            base_config,
            tasks,
            preparation_config,
        )
    else:
        tables, warnings, manifest = {}, [], []
    crop_instances: dict[str, object] = {}
    if prepare_crop_instances:
        instance_tables, instance_warnings = extract_crop_instance_tables(
            base_config,
            tasks,
            cache_dir=_feature_cache_dir(preparation_config),
            use_cache=preparation_config.use_handcrafted_cache,
            cache_only=False,
        )
        warnings.extend(instance_warnings)
        expected_by_dataset = {
            dataset: {
                bag.sample_id
                for task in tasks
                if task.dataset == dataset
                for bag in task.bags
            }
            for dataset in {task.dataset for task in tasks}
        }
        missing_instances: list[str] = []
        for dataset, expected in expected_by_dataset.items():
            table = instance_tables.get(dataset)
            if table is None:
                missing_instances.append(dataset)
                continue
            absent = expected - set(table.values)
            if absent:
                missing_instances.append(
                    f"{dataset} ({len(absent)}/{len(expected)} records missing)"
                )
            crop_instances[dataset] = {
                "n_samples": len(table.values),
                "n_features_per_crop": len(table.feature_names),
            }
            manifest.append(
                {
                    "dataset": dataset,
                    "representation": "crop_instances",
                    "pooling": "crop",
                    "n_features": len(table.feature_names),
                    "n_samples": len(table.values),
                }
            )
        if missing_instances:
            raise RuntimeError(
                "Required per-crop handcrafted features are incomplete: "
                + ", ".join(missing_instances)
            )
    cache_dir = _feature_cache_dir(preparation_config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "base_config": str(base_config.config_path),
        "representations": list(source_representations),
        "feature_cache_dir": str(cache_dir),
        "tables": {
            f"{representation}/{dataset}": {
                "n_samples": len(table.values),
                "n_features": len(table.feature_names),
            }
            for (representation, _pooling), dataset_tables in tables.items()
            for dataset, table in dataset_tables.items()
        },
        "crop_instances": crop_instances,
        "manifest": manifest,
        "warnings": warnings,
    }
    _atomic_write_json(payload, cache_dir / "feature_cache_manifest.json")
    _atomic_write_csv(
        pd.DataFrame(manifest, columns=FEATURE_MANIFEST_COLUMNS),
        cache_dir / "feature_manifest.csv",
    )
    for warning in warnings:
        print(f"[prepare-features] warning: {warning}", flush=True)
    print(
        f"[prepare-features] verified {len(payload['tables'])} dataset/representation "
        f"tables in {cache_dir}",
        flush=True,
    )
    return payload


def _standard_deviation(values: pd.Series) -> float:
    observed = values.dropna()
    return float(observed.std(ddof=1)) if len(observed) > 1 else 0.0


def _safe_component(value: object) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return normalized or "unnamed"


def _write_experiment_compatible_folds(
    fold_frame: pd.DataFrame,
    output_dir: Path,
    experiment_name: str,
) -> Path:
    """Write a fold layout accepted by results/experiment_summary.py."""

    results_root = output_dir / "experiment_results"
    experiment_dir = results_root / _safe_component(experiment_name)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    if fold_frame.empty:
        return results_root

    compatible = fold_frame.copy()
    compatible["mode"] = np.where(
        compatible["representation"].astype(str).eq("class_prior"),
        "class_prior",
        compatible["representation"].astype(str)
        + "__"
        + compatible["pooling"].astype(str),
    )
    compatible["head"] = compatible["model"].astype(str)
    for mode, group in compatible.groupby("mode", sort=True):
        mode_dir = experiment_dir / _safe_component(mode)
        columns = [
            "mode",
            "head",
            "dataset",
            "feature",
            "fold",
            "n_train",
            "n_eval",
            "accuracy",
            "macro_f1",
            "auc",
            "average_precision",
        ]
        _atomic_write_csv(
            group.loc[:, columns].sort_values(
                ["dataset", "feature", "head", "fold"]
            ),
            mode_dir / "fold_metrics.csv",
        )
    return results_root


def _run_experiment_registry(
    results_root: Path,
    output_dir: Path,
) -> bool:
    """Run the existing neural/classical registry aggregator."""

    summary_script = (
        Path(__file__).resolve().parents[1] / "results" / "experiment_summary.py"
    )
    if not summary_script.is_file():
        print(
            f"[classical] warning: registry script not found: {summary_script}",
            flush=True,
        )
        return False
    command = [
        sys.executable,
        str(summary_script),
        "--results-dir",
        str(results_root),
        "--registry",
        str(output_dir / "experiment_registry.csv"),
        "--summaries-dir",
        str(output_dir),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        print(
            "[classical] warning: experiment registry aggregation failed.",
            flush=True,
        )
        return False
    return True


def _unique_json(values: list[dict[str, object]]) -> str:
    encoded = {
        json.dumps(value, sort_keys=True, default=str)
        for value in values
    }
    return " | ".join(sorted(encoded))


def _summary_row(
    task: BenchmarkTask,
    representation: str,
    pooling: str,
    model_name: str,
    fold_rows: list[dict[str, object]],
    oof_metrics: dict[str, float],
) -> dict[str, object]:
    row: dict[str, object] = {
        "dataset": task.dataset,
        "feature": task.feature,
        "representation": representation,
        "pooling": pooling,
        "model": model_name,
        "n_patients": len(task.bags),
        "n_folds": len(fold_rows),
        "tuning_statuses": " | ".join(
            sorted(
                {
                    str(fold_row["tuning_status"])
                    for fold_row in fold_rows
                }
            )
        ),
        "selected_parameters": _unique_json(
            [
                fold_row["selected_parameters"]
                for fold_row in fold_rows
                if isinstance(fold_row["selected_parameters"], dict)
            ]
        ),
        "fit_seconds_total": float(
            sum(float(fold_row["fit_seconds"]) for fold_row in fold_rows)
        ),
    }
    for metric in METRICS:
        values = pd.Series(
            [float(fold_row[metric]) for fold_row in fold_rows],
            dtype=float,
        )
        row[f"mean_{metric}"] = float(values.dropna().mean())
        row[f"{metric}_std"] = _standard_deviation(values)
        row[f"oof_{metric}"] = float(oof_metrics[metric])
    return row


def _evaluate_configuration(
    task: BenchmarkTask,
    outer_folds: list[tuple[np.ndarray, np.ndarray]],
    features: np.ndarray,
    representation: str,
    pooling: str,
    spec: EstimatorSpec,
    config: ClassicalBenchmarkConfig,
    *,
    fold_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    oof_prediction_rows: list[dict[str, object]],
    skipped_rows: list[dict[str, object]],
) -> None:
    if (
        spec.max_pooled_dimension is not None
        and features.shape[1] > spec.max_pooled_dimension
    ):
        skipped_rows.append(
            {
                "dataset": task.dataset,
                "feature": task.feature,
                "representation": representation,
                "pooling": pooling,
                "model": spec.name,
                "reason": (
                    f"{features.shape[1]} features exceed the "
                    f"{spec.max_pooled_dimension}-feature limit for tree models."
                ),
            }
        )
        return

    print(
        f"[classical] {task.dataset}/{task.feature} "
        f"{representation}/{pooling}/{spec.name}",
        flush=True,
    )
    probabilities_oof = np.full(
        (len(task.bags), len(task.class_names)),
        np.nan,
        dtype=np.float64,
    )
    observed = np.zeros(len(task.bags), dtype=bool)
    current_fold_rows: list[dict[str, object]] = []
    failed_reason: str | None = None
    for fold_index, (train_indices, evaluation_indices) in enumerate(outer_folds):
        try:
            result = fit_and_predict(
                spec,
                features[train_indices],
                task.labels[train_indices],
                np.asarray(task.patient_ids, dtype=str)[train_indices],
                features[evaluation_indices],
                len(task.class_names),
                tune=config.tune,
                inner_folds=config.inner_folds,
                n_jobs=config.n_jobs,
                tuning_seed=config.seed + fold_index,
            )
            logits = _probabilities_to_logits(
                result.probabilities,
                len(task.class_names),
            )
            metrics = compute_metrics(
                task.labels[evaluation_indices],
                logits,
                len(task.class_names),
            )
        except Exception as exc:
            failed_reason = f"fold {fold_index}: {type(exc).__name__}: {exc}"
            break

        probabilities_oof[evaluation_indices] = result.probabilities
        observed[evaluation_indices] = True
        fold_row: dict[str, object] = {
            "dataset": task.dataset,
            "feature": task.feature,
            "representation": representation,
            "pooling": pooling,
            "model": spec.name,
            "fold": fold_index,
            "n_train": len(train_indices),
            "n_eval": len(evaluation_indices),
            "fit_seconds": result.fit_seconds,
            "tuning_status": result.tuning_status,
            "selected_parameters": result.selected_parameters,
            **metrics,
        }
        fold_rows.append(fold_row)
        current_fold_rows.append(fold_row)

    if failed_reason is not None:
        skipped_rows.append(
            {
                "dataset": task.dataset,
                "feature": task.feature,
                "representation": representation,
                "pooling": pooling,
                "model": spec.name,
                "reason": failed_reason,
            }
        )
        print(f"[classical] skipped {spec.name}: {failed_reason}", flush=True)
        return

    if not observed.all():
        skipped_rows.append(
            {
                "dataset": task.dataset,
                "feature": task.feature,
                "representation": representation,
                "pooling": pooling,
                "model": spec.name,
                "reason": "Outer folds did not produce complete OOF predictions.",
            }
        )
        return

    oof_logits = _probabilities_to_logits(
        probabilities_oof,
        len(task.class_names),
    )
    oof_metrics = compute_metrics(
        task.labels,
        oof_logits,
        len(task.class_names),
    )
    summary_rows.append(
        _summary_row(
            task,
            representation,
            pooling,
            spec.name,
            current_fold_rows,
            oof_metrics,
        )
    )
    predictions = np.argmax(probabilities_oof, axis=1)
    for sample_index, bag in enumerate(task.bags):
        prediction_row: dict[str, object] = {
            "dataset": task.dataset,
            "feature": task.feature,
            "representation": representation,
            "pooling": pooling,
            "model": spec.name,
            "sample_id": bag.sample_id,
            "patient_id": bag.patient_id,
            "label": int(task.labels[sample_index]),
            "prediction": int(predictions[sample_index]),
        }
        for class_index in range(len(task.class_names)):
            prediction_row[f"prob_class_{class_index}"] = float(
                probabilities_oof[sample_index, class_index]
            )
        oof_prediction_rows.append(prediction_row)


def run_classical_benchmark(
    base_config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    config: ClassicalBenchmarkConfig,
) -> pd.DataFrame:
    """Run all selected classical models and write the benchmark artifacts."""

    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_specs = build_model_specs(
        config.models,
        class_weight=config.class_weight,
        seed=config.seed,
    )
    representation_tables, warnings, feature_manifest = _prepare_representations(
        base_config,
        tasks,
        config,
    )

    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    oof_prediction_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []

    for task in tasks:
        print(
            f"[classical] {task.dataset}/{task.feature}: "
            f"{len(task.bags)} patients, {len(task.class_names)} classes",
            flush=True,
        )
        outer_folds = list(task.folds(config.num_folds, config.seed))
        prior_spec = next(
            (spec for spec in model_specs if spec.name == "prior"),
            None,
        )
        if prior_spec is not None:
            _evaluate_configuration(
                task,
                outer_folds,
                np.zeros((len(task.bags), 1), dtype=np.float32),
                "class_prior",
                "none",
                prior_spec,
                config,
                fold_rows=fold_rows,
                summary_rows=summary_rows,
                oof_prediction_rows=oof_prediction_rows,
                skipped_rows=skipped_rows,
            )

        for (representation, pooling), dataset_tables in representation_tables.items():
            table = dataset_tables.get(task.dataset)
            if table is None:
                skipped_rows.append(
                    {
                        "dataset": task.dataset,
                        "feature": task.feature,
                        "representation": representation,
                        "pooling": pooling,
                        "model": "all",
                        "reason": "No feature table is available for this dataset.",
                    }
                )
                continue
            try:
                features = _table_matrix(table, task, pooling)
            except (KeyError, ValueError) as exc:
                skipped_rows.append(
                    {
                        "dataset": task.dataset,
                        "feature": task.feature,
                        "representation": representation,
                        "pooling": pooling,
                        "model": "all",
                        "reason": str(exc),
                    }
                )
                continue

            for spec in model_specs:
                if spec.name == "prior":
                    continue
                _evaluate_configuration(
                    task,
                    outer_folds,
                    features,
                    representation,
                    pooling,
                    spec,
                    config,
                    fold_rows=fold_rows,
                    summary_rows=summary_rows,
                    oof_prediction_rows=oof_prediction_rows,
                    skipped_rows=skipped_rows,
                )

    benchmark_table = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    if not benchmark_table.empty:
        benchmark_table = benchmark_table.sort_values(SUMMARY_KEYS).reset_index(
            drop=True
        )
    fold_frame = pd.DataFrame(fold_rows)
    if not fold_frame.empty:
        fold_frame = fold_frame.sort_values(
            [*SUMMARY_KEYS, "fold"]
        ).reset_index(drop=True)
    oof_frame = pd.DataFrame(oof_prediction_rows)
    skipped_frame = pd.DataFrame(skipped_rows, columns=SKIPPED_COLUMNS)
    experiment_results_root = _write_experiment_compatible_folds(
        fold_frame,
        output_dir,
        config.experiment_name,
    )

    _atomic_write_csv(benchmark_table, output_dir / "benchmark_table.csv")
    _atomic_write_csv(fold_frame, output_dir / "fold_metrics.csv")
    _atomic_write_csv(oof_frame, output_dir / "oof_predictions.csv")
    _atomic_write_csv(skipped_frame, output_dir / "skipped_runs.csv")
    _atomic_write_csv(
        pd.DataFrame(feature_manifest, columns=FEATURE_MANIFEST_COLUMNS),
        output_dir / "feature_manifest.csv",
    )
    _atomic_write_json(
        {
            "base_config": str(base_config.config_path),
            "classical_config": asdict(config),
            "models": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameter_grid": spec.parameter_grid,
                    "max_pooled_dimension": spec.max_pooled_dimension,
                }
                for spec in model_specs
            ],
            "pooling_members": {
                name: list(members)
                for name, members in POOLING_MEMBERS.items()
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "warnings": warnings,
            "experiment_name": config.experiment_name,
            "experiment_results_dir": str(experiment_results_root),
        },
        output_dir / "run_metadata.json",
    )
    for warning in warnings:
        print(f"[classical] warning: {warning}", flush=True)
    print(
        f"[classical] wrote {len(benchmark_table)} summary rows to "
        f"{output_dir / 'benchmark_table.csv'}",
        flush=True,
    )
    if config.build_experiment_registry:
        _run_experiment_registry(experiment_results_root, output_dir)
    return benchmark_table
