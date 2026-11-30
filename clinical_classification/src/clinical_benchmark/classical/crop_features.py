"""Per-crop handcrafted marker features for bag-level MIL models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import (
    BenchmarkTask,
    ImageBagDataset,
    ImageBagStore,
)
from clinical_benchmark.runtime import load_runtime_config

from .features import (
    SampleFeatureTable,
    _datasets,
    _safe_name,
    _unique_bags,
    _union_task,
    feature_cache_key,
)


@dataclass(frozen=True)
class CropInstanceTable:
    values: dict[str, np.ndarray]
    feature_names: tuple[str, ...]


def crop_marker_instance_features(
    crops: torch.Tensor,
    marker_names: list[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return one row of marker-distribution statistics per crop."""

    if crops.ndim != 4:
        raise ValueError(f"Expected NxCxHxW crops, got {tuple(crops.shape)}.")
    if crops.shape[1] != len(marker_names):
        raise ValueError(
            f"Crop tensor has {crops.shape[1]} channels but "
            f"{len(marker_names)} markers were supplied."
        )
    pixel_values = crops.detach().float().permute(1, 0, 2, 3).reshape(
        crops.shape[1],
        crops.shape[0],
        -1,
    )
    statistics = (
        ("mean", pixel_values.mean(dim=2)),
        ("median", pixel_values.median(dim=2).values),
        ("std", pixel_values.std(dim=2, unbiased=False)),
        ("q10", torch.quantile(pixel_values, 0.10, dim=2)),
        ("q90", torch.quantile(pixel_values, 0.90, dim=2)),
    )
    matrices = [
        values.transpose(0, 1).numpy().astype(np.float32, copy=False)
        for _name, values in statistics
    ]
    feature_names = tuple(
        f"marker_{_safe_name(marker_name)}__{statistic}"
        for statistic, _values in statistics
        for marker_name in marker_names
    )
    return np.concatenate(matrices, axis=1), feature_names


def _cache_path(
    config: BenchmarkConfig,
    dataset: str,
    bags: tuple[object, ...],
    runtime: object,
    cache_dir: Path,
) -> Path:
    key = feature_cache_key(
        config,
        dataset,
        bags,  # type: ignore[arg-type]
        runtime,
        namespace="crop_marker_instances_v1",
    )
    return cache_dir / f"crop_marker_instances_{dataset}_{key}.npz"


def _load_cache(path: Path) -> CropInstanceTable | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            sample_ids = archive["sample_ids"].astype(str)
            lengths = archive["lengths"].astype(np.int64)
            values = archive["values"]
            feature_names = tuple(archive["feature_names"].astype(str))
    except (OSError, ValueError, KeyError):
        return None
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    rows = {
        sample_id: values[offsets[index] : offsets[index + 1]]
        for index, sample_id in enumerate(sample_ids)
    }
    return CropInstanceTable(values=rows, feature_names=feature_names)


def _write_cache(path: Path, table: CropInstanceTable) -> None:
    sample_ids = tuple(table.values)
    lengths = np.asarray(
        [len(table.values[sample_id]) for sample_id in sample_ids],
        dtype=np.int64,
    )
    values = (
        np.concatenate([table.values[sample_id] for sample_id in sample_ids])
        if sample_ids
        else np.empty((0, len(table.feature_names)), dtype=np.float32)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp{path.suffix}")
    try:
        np.savez_compressed(
            temporary,
            sample_ids=np.asarray(sample_ids, dtype=str),
            lengths=lengths,
            values=values,
            feature_names=np.asarray(table.feature_names),
        )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def extract_crop_instance_tables(
    config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    cache_dir: Path,
    use_cache: bool,
    cache_only: bool,
) -> tuple[dict[str, CropInstanceTable], list[str]]:
    """Extract per-crop marker statistics for every benchmark dataset."""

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
        return {}, [f"Per-crop handcrafted features unavailable: {exc}"]
    tables: dict[str, CropInstanceTable] = {}
    warnings: list[str] = []
    for dataset, dataset_tasks in _datasets(tasks).items():
        bags = _unique_bags(dataset_tasks)
        cache_path = _cache_path(config, dataset, bags, runtime, cache_dir)
        if use_cache:
            cached = _load_cache(cache_path)
            if cached is not None:
                tables[dataset] = cached
                continue
        if cache_only:
            warnings.append(
                f"Cached per-crop handcrafted features are missing for {dataset}: "
                f"{cache_path}"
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
                array, current_names = crop_marker_instance_features(
                    crops,
                    marker_names,
                )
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
                        f"[prepare-features] crop_instances {dataset}: "
                        f"{index + 1}/{len(dataset_view)} bags "
                        f"({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )
            if feature_names is None or not values:
                warnings.append(
                    f"Per-crop handcrafted features skipped for {dataset}: "
                    "no samples."
                )
                continue
            table = CropInstanceTable(
                values=values,
                feature_names=feature_names,
            )
            tables[dataset] = table
            if use_cache:
                _write_cache(cache_path, table)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(
                f"Per-crop handcrafted features skipped for {dataset}: {exc}"
            )
    return tables, warnings
