"""Run gated ABMIL on embedding, per-crop handcrafted, or joined bags."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import BenchmarkTask, load_tasks
from clinical_benchmark.engine import (
    _split_indices,
    _train_head_only,
    resolve_device,
    set_seed,
)
from clinical_benchmark.metrics import compute_metrics, logits_to_predictions

from .benchmark import (
    _atomic_write_csv,
    _atomic_write_json,
    _probabilities_to_logits,
    _run_experiment_registry,
    _write_experiment_compatible_folds,
)
from .crop_features import CropInstanceTable, extract_crop_instance_tables
from .features import SampleFeatureTable, load_frozen_embedding_tables


BAG_REPRESENTATIONS = ("embedding", "crop_handcrafted", "joined")
REGISTRY_REPRESENTATIONS = {
    "embedding": "frozen_embeddings",
    "crop_handcrafted": "handcrafted_crop",
    "joined": "frozen_embeddings_handcrafted",
}
METRICS = ("accuracy", "macro_f1", "auc", "average_precision")


def _bag_collate(batch: list[dict[str, object]]) -> dict[str, object]:
    bags = [item["embeddings"] for item in batch]
    assert all(isinstance(bag, torch.Tensor) for bag in bags)
    max_length = max(int(bag.shape[0]) for bag in bags)
    feature_dim = int(bags[0].shape[1])
    padded = torch.zeros(len(batch), max_length, feature_dim)
    mask = torch.ones(len(batch), max_length, dtype=torch.bool)
    for index, bag in enumerate(bags):
        length = int(bag.shape[0])
        padded[index, :length] = bag
        mask[index, :length] = False
    return {
        "embeddings": padded,
        "mask": mask,
        "labels": torch.tensor(
            [int(item["label"]) for item in batch],
            dtype=torch.long,
        ),
        "sample_ids": [str(item["sample_id"]) for item in batch],
    }


class BagMatrixDataset(Dataset):
    """In-memory variable-size bags with optional train-fold normalization."""

    def __init__(
        self,
        task: BenchmarkTask,
        values: dict[str, np.ndarray],
        indices: np.ndarray,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        cache_size: int = 8,
    ):
        self.task = task
        self.values = values
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = mean
        self.std = std
        self.cache_size = max(0, int(cache_size))
        self._cache: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        bag_index = int(self.indices[index])
        bag = self.task.bags[bag_index]
        embeddings = self._cache.get(bag_index)
        if embeddings is None:
            array = self.values.get(bag.sample_id)
            if array is None:
                raise KeyError(bag.sample_id)
            embeddings = torch.from_numpy(array).float()
            if self.mean is not None and self.std is not None:
                embeddings = (embeddings - self.mean) / self.std
            if self.cache_size > 0:
                self._cache[bag_index] = embeddings
                if len(self._cache) > self.cache_size:
                    self._cache.pop(next(iter(self._cache)))
        return {
            "embeddings": embeddings,
            "label": bag.label,
            "sample_id": bag.sample_id,
        }

    @staticmethod
    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        return _bag_collate(batch)


def _normalization_stats(
    task: BenchmarkTask,
    values: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    chunks = [
        torch.from_numpy(values[task.bags[int(index)].sample_id]).float()
        for index in indices
    ]
    stacked = torch.cat(chunks, dim=0)
    mean = stacked.mean(dim=0)
    std = stacked.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def _prepare_bag_values(
    base_config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    representations: tuple[str, ...],
    feature_cache_dir: Path,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, tuple[str, ...]],
    list[str],
]:
    warnings: list[str] = []
    values_by_representation: dict[str, dict[str, np.ndarray]] = {}
    feature_names: dict[str, tuple[str, ...]] = {}

    frozen_by_dataset: dict[str, SampleFeatureTable] = {}
    if "embedding" in representations or "joined" in representations:
        frozen_by_dataset, frozen_warnings = load_frozen_embedding_tables(
            tasks,
            base_config.embedding_cache_size,
        )
        warnings.extend(frozen_warnings)

    crop_by_dataset: dict[str, CropInstanceTable] = {}
    if "crop_handcrafted" in representations or "joined" in representations:
        crop_by_dataset, crop_warnings = extract_crop_instance_tables(
            base_config,
            tasks,
            feature_cache_dir,
            use_cache=True,
            cache_only=True,
        )
        warnings.extend(crop_warnings)

    if "embedding" in representations:
        values_by_representation["embedding"] = {
            sample_id: array
            for table in frozen_by_dataset.values()
            for sample_id, array in table.values.items()
        }
        feature_names["embedding"] = next(
            (table.feature_names for table in frozen_by_dataset.values()),
            (),
        )
    if "crop_handcrafted" in representations:
        values_by_representation["crop_handcrafted"] = {
            sample_id: array
            for table in crop_by_dataset.values()
            for sample_id, array in table.values.items()
        }
        feature_names["crop_handcrafted"] = next(
            (table.feature_names for table in crop_by_dataset.values()),
            (),
        )
    if "joined" in representations:
        joined_values: dict[str, np.ndarray] = {}
        joined_names: tuple[str, ...] = ()
        for dataset, dataset_tasks in {
            dataset: [task for task in tasks if task.dataset == dataset]
            for dataset in {task.dataset for task in tasks}
        }.items():
            frozen = frozen_by_dataset.get(dataset)
            crops = crop_by_dataset.get(dataset)
            if frozen is None or crops is None:
                continue
            for task in dataset_tasks:
                for bag in task.bags:
                    frozen_bag = frozen.values.get(bag.sample_id)
                    crop_bag = crops.values.get(bag.sample_id)
                    if frozen_bag is None or crop_bag is None:
                        continue
                    if len(frozen_bag) != len(crop_bag):
                        raise ValueError(
                            f"Crop counts differ for {bag.sample_id}: "
                            f"{len(frozen_bag)} embeddings and "
                            f"{len(crop_bag)} handcrafted rows."
                        )
                    joined_values[bag.sample_id] = np.concatenate(
                        [frozen_bag, crop_bag],
                        axis=1,
                    )
            if frozen is not None and crops is not None:
                joined_names = (*frozen.feature_names, *crops.feature_names)
        values_by_representation["joined"] = joined_values
        feature_names["joined"] = joined_names
    return values_by_representation, feature_names, warnings


def run_bag_benchmark(
    base_config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    *,
    output_dir: Path,
    experiment_name: str,
    feature_cache_dir: Path,
    representations: tuple[str, ...],
    device_name: str,
    num_folds: int,
    seed: int,
    num_epochs: int,
    batch_size: int,
) -> pd.DataFrame:
    if any(rep not in BAG_REPRESENTATIONS for rep in representations):
        raise ValueError("Unsupported bag representation.")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_cache_dir = feature_cache_dir.expanduser().resolve()
    values_by_representation, feature_names, warnings = _prepare_bag_values(
        base_config,
        tasks,
        representations,
        feature_cache_dir,
    )
    config = replace(
        base_config,
        head_type="gated_abmil",
        num_folds=num_folds,
        seed=seed,
        num_epochs=num_epochs,
        batch_size=batch_size,
        device=device_name,
    )
    device = resolve_device(device_name)
    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    oof_rows: list[dict[str, object]] = []

    for task in tasks:
        folds = list(task.folds(num_folds, seed))
        for representation in representations:
            values = values_by_representation.get(representation, {})
            if not values:
                warnings.append(
                    f"{representation}/{task.dataset}: no cached bag features."
                )
                continue
            probabilities = np.full(
                (len(task.bags), len(task.class_names)),
                np.nan,
                dtype=np.float64,
            )
            observed = np.zeros(len(task.bags), dtype=bool)
            current_fold_rows: list[dict[str, object]] = []
            failed: str | None = None
            for fold_index, (train_indices, eval_indices) in enumerate(folds):
                set_seed(seed + fold_index)
                fit_indices, inner_indices = _split_indices(
                    task,
                    train_indices,
                    config,
                )
                monitor_indices = (
                    inner_indices if inner_indices is not None else eval_indices
                )
                mean = std = None
                if config.normalization == "cv_train":
                    mean, std = _normalization_stats(task, values, fit_indices)
                train_dataset = BagMatrixDataset(
                    task,
                    values,
                    fit_indices,
                    mean=mean,
                    std=std,
                )
                monitor_dataset = BagMatrixDataset(
                    task,
                    values,
                    monitor_indices,
                    mean=mean,
                    std=std,
                )
                eval_dataset = BagMatrixDataset(
                    task,
                    values,
                    eval_indices,
                    mean=mean,
                    std=std,
                )
                try:
                    result = _train_head_only(
                        train_dataset,
                        monitor_dataset,
                        eval_dataset,
                        len(task.class_names),
                        config,
                        device,
                    )
                    metrics = compute_metrics(
                        result["labels"],
                        result["logits"],
                        len(task.class_names),
                    )
                except Exception as exc:
                    failed = f"fold {fold_index}: {type(exc).__name__}: {exc}"
                    break
                probabilities[eval_indices] = 0.0
                logits = np.asarray(result["logits"])
                if len(task.class_names) == 2:
                    binary_probability = 1.0 / (
                        1.0 + np.exp(-logits.reshape(-1))
                    )
                    probabilities[eval_indices, 1] = binary_probability
                    probabilities[eval_indices, 0] = 1.0 - binary_probability
                else:
                    multiclass_logits = logits.reshape(
                        len(eval_indices),
                        -1,
                    )
                    shifted = multiclass_logits - multiclass_logits.max(
                        axis=1,
                        keepdims=True,
                    )
                    exp_logits = np.exp(shifted)
                    probabilities[eval_indices] = exp_logits / exp_logits.sum(
                        axis=1,
                        keepdims=True,
                    )
                observed[eval_indices] = True
                fold_row = {
                    "representation": representation,
                    "pooling": "bag_abmil",
                    "dataset": task.dataset,
                    "feature": task.feature,
                    "model": "gated_abmil",
                    "fold": fold_index,
                    "n_train": len(train_indices),
                    "n_eval": len(eval_indices),
                    "fit_seconds": 0.0,
                    **metrics,
                }
                fold_rows.append(fold_row)
                current_fold_rows.append(fold_row)
            if failed is not None or not observed.all():
                warnings.append(
                    f"{representation}/{task.dataset}/{task.feature}: "
                    + (failed or "incomplete OOF coverage")
                )
                continue

            oof_logits = _probabilities_to_logits(
                probabilities,
                len(task.class_names),
            )
            oof_metrics = compute_metrics(
                task.labels,
                oof_logits,
                len(task.class_names),
            )
            summary: dict[str, object] = {
                "dataset": task.dataset,
                "feature": task.feature,
                "representation": representation,
                "pooling": "bag_abmil",
                "model": "gated_abmil",
                "n_patients": len(task.bags),
                "n_folds": len(current_fold_rows),
            }
            for metric in METRICS:
                metric_values = pd.Series(
                    [float(row[metric]) for row in current_fold_rows]
                )
                summary[f"mean_{metric}"] = float(metric_values.mean())
                summary[f"{metric}_std"] = (
                    float(metric_values.std(ddof=1))
                    if metric_values.notna().sum() > 1
                    else 0.0
                )
                summary[f"oof_{metric}"] = float(oof_metrics[metric])
            summary_rows.append(summary)
            predictions = logits_to_predictions(
                oof_logits,
                len(task.class_names),
            )
            for sample_index, bag in enumerate(task.bags):
                row: dict[str, object] = {
                    "dataset": task.dataset,
                    "feature": task.feature,
                    "representation": representation,
                    "model": "gated_abmil",
                    "sample_id": bag.sample_id,
                    "patient_id": bag.patient_id,
                    "label": int(task.labels[sample_index]),
                    "prediction": int(predictions[sample_index]),
                }
                for class_index in range(len(task.class_names)):
                    row[f"prob_class_{class_index}"] = float(
                        probabilities[sample_index, class_index]
                    )
                oof_rows.append(row)

    fold_frame = pd.DataFrame(fold_rows)
    if not fold_frame.empty:
        fold_frame = fold_frame.sort_values(
            ["dataset", "feature", "representation", "fold"]
        ).reset_index(drop=True)
    benchmark_table = pd.DataFrame(summary_rows)
    experiment_root = output_dir / "experiment_results"
    if not fold_frame.empty:
        experiment_root = _write_experiment_compatible_folds(
            fold_frame.assign(
                representation=fold_frame["representation"].map(
                    REGISTRY_REPRESENTATIONS
                )
            ),
            output_dir,
            experiment_name,
        )
    _atomic_write_csv(benchmark_table, output_dir / "bag_benchmark_table.csv")
    _atomic_write_csv(fold_frame, output_dir / "fold_metrics.csv")
    _atomic_write_csv(pd.DataFrame(oof_rows), output_dir / "oof_predictions.csv")
    _atomic_write_json(
        {
            "experiment_name": experiment_name,
            "representations": list(representations),
            "feature_names": {
                name: list(names) for name, names in feature_names.items()
            },
            "warnings": warnings,
        },
        output_dir / "bag_run_metadata.json",
    )
    for warning in warnings:
        print(f"[bag-abmil] warning: {warning}", flush=True)
    if not benchmark_table.empty:
        _run_experiment_registry(experiment_root, output_dir)
    return benchmark_table


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run gated ABMIL on frozen embedding/input-source bags."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=BAG_REPRESENTATIONS,
        default=list(BAG_REPRESENTATIONS),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-folds", type=int)
    parser.add_argument("--num-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    base_config = BenchmarkConfig.load(args.config)
    tasks = load_tasks(base_config)
    table = run_bag_benchmark(
        base_config,
        tasks,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        feature_cache_dir=args.feature_cache_dir,
        representations=tuple(args.representations),
        device_name=args.device,
        num_folds=args.num_folds or base_config.num_folds,
        seed=args.seed if args.seed is not None else base_config.seed,
        num_epochs=args.num_epochs or base_config.num_epochs,
        batch_size=args.batch_size or base_config.batch_size,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
