"""Feature representations used by the classical clinical benchmarks."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import (
    BagRecord,
    BenchmarkTask,
    FrozenBagDataset,
    ImageBagDataset,
    ImageBagStore,
)
from clinical_benchmark.runtime import load_runtime_config


POOLING_MEMBERS: dict[str, tuple[str, ...]] = {
    "mean": ("mean",),
    "median": ("median",),
    "max": ("max",),
    "std": ("std",),
    "q90": ("q90",),
    "mean_std": ("mean", "std"),
    "mean_std_q90": ("mean", "std", "q90"),
    "all_stats": ("mean", "median", "max", "std", "q90"),
}


@dataclass
class SampleFeatureTable:
    """Feature values aligned to the canonical patient sample identifiers."""

    values: dict[str, np.ndarray]
    feature_names: tuple[str, ...]

    def matrix(self, sample_ids: Iterable[str]) -> np.ndarray:
        sample_ids = list(sample_ids)
        missing = [sample_id for sample_id in sample_ids if sample_id not in self.values]
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"{len(missing)} feature rows are missing for samples: {preview}"
            )
        return np.stack([self.values[sample_id] for sample_id in sample_ids]).astype(
            np.float32, copy=False
        )


def pool_bag(bag_embeddings: np.ndarray, pooling_set: str) -> np.ndarray:
    """Pool one crop bag into a fixed-length classical feature vector."""

    if pooling_set not in POOLING_MEMBERS:
        raise ValueError(f"Unknown pooling set: {pooling_set}")
    values = np.asarray(bag_embeddings, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional crop bag, got shape {values.shape}."
        )
    if len(values) == 0:
        raise ValueError("Cannot pool an empty crop bag.")

    summaries: list[np.ndarray] = []
    for statistic in POOLING_MEMBERS[pooling_set]:
        if statistic == "mean":
            summaries.append(values.mean(axis=0))
        elif statistic == "median":
            summaries.append(np.median(values, axis=0))
        elif statistic == "max":
            summaries.append(values.max(axis=0))
        elif statistic == "std":
            summaries.append(values.std(axis=0))
        elif statistic == "q90":
            summaries.append(np.quantile(values, 0.9, axis=0))
        else:
            raise AssertionError(statistic)
    return np.concatenate(summaries).astype(np.float32, copy=False)


def _datasets(tasks: Iterable[BenchmarkTask]) -> dict[str, list[BenchmarkTask]]:
    grouped: dict[str, list[BenchmarkTask]] = {}
    for task in tasks:
        grouped.setdefault(task.dataset, []).append(task)
    return grouped


def _unique_bags(tasks: Iterable[BenchmarkTask]) -> tuple[BagRecord, ...]:
    unique: dict[str, BagRecord] = {}
    for task in tasks:
        for bag in task.bags:
            existing = unique.get(bag.sample_id)
            if existing is None:
                unique[bag.sample_id] = bag
                continue
            if existing.crops != bag.crops:
                raise ValueError(
                    f"Conflicting crop bags for sample {bag.sample_id!r}."
                )
    return tuple(unique.values())


def _union_task(bags: tuple[BagRecord, ...], dataset: str) -> BenchmarkTask:
    return BenchmarkTask(
        dataset=dataset,
        feature="union",
        class_names=("0",),
        bags=bags,
        labels=np.zeros(len(bags), dtype=np.int64),
        patient_ids=tuple(bag.patient_id for bag in bags),
    )


def load_frozen_embedding_tables(
    tasks: list[BenchmarkTask],
    embedding_cache_size: int,
) -> tuple[dict[str, SampleFeatureTable], list[str]]:
    """Load each unique patient crop bag once and group tables by dataset."""

    tables: dict[str, SampleFeatureTable] = {}
    warnings: list[str] = []
    for dataset, dataset_tasks in _datasets(tasks).items():
        try:
            bags = _unique_bags(dataset_tasks)
            task = _union_task(bags, dataset)
            dataset_view = FrozenBagDataset(task, cache_size=embedding_cache_size)
            values: dict[str, np.ndarray] = {}
            feature_dim: int | None = None
            for index in range(len(dataset_view)):
                item = dataset_view[index]
                embeddings = item["embeddings"]
                assert isinstance(embeddings, torch.Tensor)
                array = embeddings.float().numpy()
                if feature_dim is None:
                    feature_dim = int(array.shape[1])
                values[str(item["sample_id"])] = array
            if feature_dim is None:
                warnings.append(
                    f"Frozen features skipped for {dataset}: no samples."
                )
                continue
            tables[dataset] = SampleFeatureTable(
                values=values,
                feature_names=tuple(
                    f"foundation_embedding_{index}"
                    for index in range(feature_dim)
                ),
            )
        except (OSError, ValueError) as exc:
            warnings.append(f"Frozen features skipped for {dataset}: {exc}")
    return tables, warnings


def build_joined_mean_tables(
    tasks: list[BenchmarkTask],
    frozen_by_dataset: dict[str, SampleFeatureTable],
    handcrafted_by_dataset: dict[str, SampleFeatureTable],
) -> tuple[dict[str, SampleFeatureTable], list[str]]:
    """Concatenate each bag's mean embedding with patient-level handcrafted stats."""

    tables: dict[str, SampleFeatureTable] = {}
    warnings: list[str] = []
    for dataset, dataset_tasks in _datasets(tasks).items():
        frozen = frozen_by_dataset.get(dataset)
        handcrafted = handcrafted_by_dataset.get(dataset)
        if frozen is None or handcrafted is None:
            warnings.append(
                f"Joined mean features skipped for {dataset}: frozen or "
                "handcrafted features are missing."
            )
            continue
        values: dict[str, np.ndarray] = {}
        for bag in _unique_bags(dataset_tasks):
            frozen_bag = frozen.values.get(bag.sample_id)
            handcrafted_row = handcrafted.values.get(bag.sample_id)
            if frozen_bag is None or handcrafted_row is None:
                continue
            values[bag.sample_id] = np.concatenate(
                [
                    pool_bag(frozen_bag, "mean"),
                    handcrafted_row.astype(np.float32, copy=False),
                ]
            )
        if not values:
            warnings.append(
                f"Joined mean features skipped for {dataset}: no aligned samples."
            )
            continue
        tables[dataset] = SampleFeatureTable(
            values=values,
            feature_names=(
                *frozen.feature_names,
                *handcrafted.feature_names,
            ),
        )
    return tables, warnings


def _safe_name(value: object) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return normalized or "unknown"


def _crop_marker_features(
    crops: torch.Tensor,
    marker_names: list[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute pooled marker statistics from each patient's preprocessed crops."""

    if crops.ndim != 4:
        raise ValueError(f"Expected crop tensor NxCxHxW, got {tuple(crops.shape)}.")
    values = crops.detach().float().permute(1, 0, 2, 3).reshape(
        crops.shape[1], -1
    )
    means = values.mean(dim=1)
    medians = values.median(dim=1).values
    standard_deviations = values.std(dim=1, unbiased=False)
    q10 = torch.quantile(values, 0.10, dim=1)
    q90 = torch.quantile(values, 0.90, dim=1)
    crop_means = crops.detach().float().mean(dim=(2, 3))
    crop_mean_std = (
        crop_means.std(dim=1, unbiased=False)
        if crop_means.shape[1] > 1
        else torch.zeros_like(crop_means[:, 0])
    )

    statistics = {
        "mean": means,
        "median": medians,
        "std": standard_deviations,
        "q10": q10,
        "q90": q90,
        "crop_mean_std": crop_mean_std,
    }
    feature_names: list[str] = []
    chunks: list[np.ndarray] = []
    for statistic in statistics:
        for marker_name in marker_names:
            feature_names.append(
                f"marker_{_safe_name(marker_name)}__{statistic}"
            )
        chunks.append(statistics[statistic].numpy())
    values_array = np.concatenate(chunks).astype(np.float32, copy=False)
    return values_array, tuple(feature_names)


def _path_signature(path: Path | None) -> object:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return str(path)
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def feature_cache_key(
    config: BenchmarkConfig,
    dataset: str,
    bags: tuple[BagRecord, ...],
    runtime: object,
    namespace: str,
    extra: dict[str, object] | None = None,
) -> str:
    """Create a semantic cache key shared across compatible encoder configs."""

    panel_config = getattr(runtime, "panel_config", {})
    panel_markers = (
        panel_config.get("markers", {}).get(dataset)
        if isinstance(panel_config, dict)
        else None
    )
    payload = {
        "namespace": namespace,
        "dataset": dataset,
        "image_data_config": config.image_data_config,
        "runtime_data_config": getattr(runtime, "data_config", {}),
        "panel_markers": panel_markers,
        "tokenizer": getattr(runtime, "tokenizer_config", {}),
        "bags": [
            {
                "sample_id": bag.sample_id,
                "patient_id": bag.patient_id,
                "crops": [
                    (
                        crop.image_name,
                        crop.image_path,
                        crop.split,
                        crop.coords0,
                        crop.coords1,
                    )
                    for crop in bag.crops
                ],
            }
            for bag in bags
        ],
        "extra": extra or {},
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _handcrafted_cache_key(
    config: BenchmarkConfig,
    dataset: str,
    bags: tuple[BagRecord, ...],
    runtime: object,
) -> str:
    return feature_cache_key(
        config,
        dataset,
        bags,
        runtime,
        namespace="handcrafted_crop_markers_v1",
    )


def _load_handcrafted_cache(
    path: Path, expected_samples: set[str]
) -> SampleFeatureTable | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, dtype={"sample_id": "string"})
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    if "sample_id" not in frame.columns:
        return None
    sample_ids = frame["sample_id"].dropna().astype(str).tolist()
    if set(sample_ids) != expected_samples or len(sample_ids) != len(set(sample_ids)):
        return None
    feature_columns = [column for column in frame.columns if column != "sample_id"]
    frame = frame.set_index("sample_id")
    values = {
        sample_id: frame.loc[sample_id, feature_columns].to_numpy(dtype=np.float32)
        for sample_id in sample_ids
    }
    return SampleFeatureTable(values=values, feature_names=tuple(feature_columns))


def _write_handcrafted_cache(
    path: Path,
    table: SampleFeatureTable,
) -> None:
    rows = []
    for sample_id, values in table.values.items():
        row = {"sample_id": sample_id}
        row.update(
            {
                feature_name: float(value)
                for feature_name, value in zip(table.feature_names, values)
            }
        )
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        pd.DataFrame(rows).to_csv(
            temporary_path,
            index=False,
            compression="gzip",
        )
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def extract_crop_marker_tables(
    config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    cache_dir: Path,
    use_cache: bool,
    cache_only: bool = False,
) -> tuple[dict[str, SampleFeatureTable], list[str]]:
    """Extract handcrafted marker statistics, skipping unavailable image data."""

    try:
        runtime = load_runtime_config(config)
        tokenizer_config = runtime.tokenizer_config
        if tokenizer_config is None:
            raise ValueError(
                "The foundation-model adapter did not provide "
                "tokenizer_config."
            )
        marker_by_id = {
            int(channel_id): str(marker)
            for marker, channel_id in tokenizer_config.items()
        }
    except (OSError, ValueError, KeyError) as exc:
        return {}, [f"Handcrafted crop features unavailable: {exc}"]
    tables: dict[str, SampleFeatureTable] = {}
    warnings: list[str] = []
    for dataset, dataset_tasks in _datasets(tasks).items():
        bags = _unique_bags(dataset_tasks)
        cache_key = _handcrafted_cache_key(config, dataset, bags, runtime)
        cache_path = cache_dir / f"crop_marker_features_{dataset}_{cache_key}.csv.gz"
        if use_cache:
            cached = _load_handcrafted_cache(
                cache_path, {bag.sample_id for bag in bags}
            )
            if cached is not None:
                tables[dataset] = cached
                continue
        if cache_only:
            fallback_paths = sorted(
                cache_dir.glob(f"crop_marker_features_{dataset}_*.csv.gz")
            )
            if len(fallback_paths) == 1:
                cached = _load_handcrafted_cache(
                    fallback_paths[0],
                    {bag.sample_id for bag in bags},
                )
                if cached is not None:
                    tables[dataset] = cached
                    continue
            if len(fallback_paths) > 1:
                warnings.append(
                    f"Multiple cached handcrafted tables exist for {dataset}; "
                    "the exact semantic cache key was missing."
                )
            warnings.append(
                f"Cached handcrafted features are missing for {dataset} "
                f"(expected {cache_path})."
            )
            continue

        try:
            store = ImageBagStore(
                runtime,
                dataset,
                data_config_overrides=config.image_data_config,
            )
            dataset_view = ImageBagDataset(_union_task(bags, dataset), store)
            values: dict[str, np.ndarray] = {}
            feature_names: tuple[str, ...] | None = None
            started = time.perf_counter()
            progress_every = max(1, len(dataset_view) // 20)
            for index in range(len(dataset_view)):
                item = dataset_view[index]
                crops = item["crops"]
                channel_ids = item["channel_ids"]
                assert isinstance(crops, torch.Tensor)
                assert isinstance(channel_ids, torch.Tensor)
                marker_names = [
                    marker_by_id.get(int(channel_id), f"channel_{int(channel_id)}")
                    for channel_id in channel_ids.tolist()
                ]
                array, current_names = _crop_marker_features(crops, marker_names)
                if feature_names is None:
                    feature_names = current_names
                elif feature_names != current_names:
                    raise ValueError(
                        f"Marker panels changed between samples in {dataset}."
                    )
                values[str(item["sample_id"])] = array
                if (index + 1) % progress_every == 0 or index + 1 == len(
                    dataset_view
                ):
                    print(
                        f"[prepare-features] handcrafted {dataset}: "
                        f"{index + 1}/{len(dataset_view)} bags "
                        f"({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )
            if not values or feature_names is None:
                warnings.append(
                    f"Handcrafted crop features skipped for {dataset}: no samples."
                )
                continue
            table = SampleFeatureTable(values=values, feature_names=feature_names)
            tables[dataset] = table
            if use_cache:
                _write_handcrafted_cache(cache_path, table)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(
                f"Handcrafted crop features skipped for {dataset}: {exc}"
            )
    return tables, warnings


def load_cell_feature_tables(
    paths: Iterable[Path],
) -> dict[str, SampleFeatureTable]:
    """Load optional wide patient-level cell features.

    Each CSV must contain either ``sample_id`` or both ``dataset`` and
    ``patient``. All remaining numeric columns are used as features.
    """

    grouped: dict[str, list[dict[str, object]]] = {}
    feature_names_by_dataset: dict[str, tuple[str, ...]] = {}
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        frame = pd.read_csv(path)
        if "sample_id" in frame.columns:
            sample_ids = frame["sample_id"].astype("string").astype(str)
        elif {"dataset", "patient"}.issubset(frame.columns):
            sample_ids = (
                frame["dataset"].astype("string").str.strip()
                + ":patient:"
                + frame["patient"].astype("string").str.strip()
            )
        else:
            raise ValueError(
                f"{path} must contain sample_id or dataset and patient columns."
            )
        if sample_ids.isna().any() or sample_ids.astype(str).str.contains(
            r"(?:^|:)patient:(?:nan|<NA>|$)", regex=True
        ).any():
            raise ValueError(f"{path} contains missing sample identifiers.")
        excluded = {"sample_id", "dataset", "patient"}
        candidate_columns = [
            column for column in frame.columns if column not in excluded
        ]
        numeric = frame[candidate_columns].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.loc[:, numeric.notna().any(axis=0)]
        if numeric.shape[1] == 0:
            raise ValueError(f"{path} contains no numeric cell features.")
        feature_names = tuple(str(column) for column in numeric.columns)
        for sample_id, row in zip(sample_ids, numeric.itertuples(index=False)):
            dataset = sample_id.split(":patient:", 1)[0]
            previous = feature_names_by_dataset.get(dataset)
            if previous is None:
                feature_names_by_dataset[dataset] = feature_names
            elif previous != feature_names:
                raise ValueError(
                    f"Cell feature columns differ within dataset {dataset!r}."
                )
            grouped.setdefault(dataset, []).append(
                {"sample_id": sample_id, "values": np.asarray(row, dtype=np.float32)}
            )

    tables: dict[str, SampleFeatureTable] = {}
    for dataset, rows in grouped.items():
        values: dict[str, np.ndarray] = {}
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in values:
                raise ValueError(f"Duplicate cell feature row for {sample_id!r}.")
            values[sample_id] = np.asarray(row["values"], dtype=np.float32)
        tables[dataset] = SampleFeatureTable(
            values=values,
            feature_names=feature_names_by_dataset[dataset],
        )
    return tables
