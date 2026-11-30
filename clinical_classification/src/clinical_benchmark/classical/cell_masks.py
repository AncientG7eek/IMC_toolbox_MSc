"""Automatic patient-level features from labelled IMC cell masks."""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tifffile
import torch
from skimage.filters import threshold_otsu
from sklearn.neighbors import NearestNeighbors

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import (
    BagRecord,
    BenchmarkTask,
    ImageBagStore,
)
from clinical_benchmark.runtime import load_runtime_config

from .features import (
    SampleFeatureTable,
    _datasets,
    _path_signature,
    _safe_name,
    _unique_bags,
    feature_cache_key,
)


MASK_SUFFIXES = {".tif", ".tiff", ".png"}
ARCHIVE_SUFFIXES = {".zip"}
MASK_NAME_SUFFIXES = (
    "_ilastik_s2_probabilitiescells_mask",
    "_probabilitiescells_mask",
    "_probabilities_cells_mask",
    "_cells_mask",
    "_cellmask",
    "_cell_mask",
    "_mask",
)


def _normalize_image_key(value: object) -> str:
    name = Path(str(value).strip().replace("\\", "/")).name.casefold()
    for suffix in (".tiff", ".tif", ".png", ".ome"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _mask_aliases(stem: str) -> set[str]:
    aliases = {stem}
    for suffix in MASK_NAME_SUFFIXES:
        if stem.endswith(suffix):
            aliases.add(stem[: -len(suffix)].rstrip("_-"))
            break
    return aliases


def _extract_archive_masks(
    archive_path: Path,
    extraction_root: Path,
) -> list[Path]:
    extracted: list[Path] = []
    archive_dir = extraction_root / archive_path.stem
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member_path = Path(info.filename)
            if (
                info.is_dir()
                or member_path.is_absolute()
                or ".." in member_path.parts
                or member_path.suffix.casefold() not in MASK_SUFFIXES
                or "mask" not in member_path.stem.casefold()
            ):
                continue
            destination = archive_dir / member_path
            if (
                destination.exists()
                and destination.stat().st_size == info.file_size
            ):
                extracted.append(destination)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = destination.with_name(
                f"{destination.name}.tmp"
            )
            try:
                with archive.open(info) as source, temporary_path.open(
                    "wb"
                ) as output:
                    shutil.copyfileobj(source, output)
                temporary_path.replace(destination)
            except Exception:
                temporary_path.unlink(missing_ok=True)
                raise
            extracted.append(destination)
    return extracted


def _mask_index(
    mask_dirs: Iterable[Path],
    extraction_root: Path | None = None,
) -> tuple[dict[str, Path], list[str]]:
    index: dict[str, list[Path]] = {}
    warnings: list[str] = []
    for raw_dir in mask_dirs:
        mask_dir = Path(raw_dir).expanduser().resolve()
        if not mask_dir.is_dir():
            warnings.append(f"Cell-mask directory not found: {mask_dir}")
            continue
        for path in mask_dir.rglob("*"):
            if path.is_file() and path.suffix.casefold() in ARCHIVE_SUFFIXES:
                if extraction_root is None:
                    warnings.append(
                        f"Mask archive was not extracted: {path}"
                    )
                    continue
                try:
                    archive_paths = _extract_archive_masks(
                        path,
                        extraction_root,
                    )
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    warnings.append(
                        f"Could not read mask archive {path}: {exc}"
                    )
                    continue
                for archive_path in archive_paths:
                    for alias in _mask_aliases(
                        _normalize_image_key(archive_path.name)
                    ):
                        index.setdefault(alias, []).append(
                            archive_path.resolve()
                        )
            elif (
                path.is_file()
                and path.suffix.casefold() in MASK_SUFFIXES
                and "mask" in path.stem.casefold()
            ):
                for alias in _mask_aliases(
                    _normalize_image_key(path.name)
                ):
                    index.setdefault(alias, []).append(path.resolve())

    resolved: dict[str, Path] = {}
    for stem, paths in index.items():
        unique_paths = sorted(set(paths))
        if len(unique_paths) == 1:
            resolved[stem] = unique_paths[0]
        else:
            warnings.append(
                f"Cell masks for image stem {stem!r} are ambiguous: "
                + ", ".join(str(path) for path in unique_paths)
            )
    return resolved, warnings


def _is_path_like(value: object) -> bool:
    text = str(value).strip()
    return (
        "/" in text
        or "\\" in text
        or Path(text).suffix.casefold() in (MASK_SUFFIXES | ARCHIVE_SUFFIXES)
    )


def _looks_like_mask_value(value: object) -> bool:
    return "mask" in _normalize_image_key(value)


def _is_image_mapping_column(column: str) -> bool:
    normalized = column.casefold()
    return any(
        token in normalized
        for token in (
            "image",
            "file",
            "path",
            "filename",
            "source",
            "target",
            "new",
            "old",
        )
    )


def _candidate_mask_stems(value: object) -> list[str]:
    stem = _normalize_image_key(value)
    candidates = [stem]
    bases = [stem]
    for suffix in ("fullstack", "full_stack", "image"):
        if stem.endswith(suffix):
            bases.append(stem[: -len(suffix)].rstrip("_-"))
    for base in bases:
        if base.endswith("cellmask"):
            candidates.append(base)
            continue
        candidates.extend(
            [
                f"{base}_cellmask",
                f"{base}_cell_mask",
                f"{base}_mask",
                f"{base}_labels",
                f"{base}_cp_masks",
            ]
        )
    return list(dict.fromkeys(candidates))


def _apply_mask_maps(
    mask_maps: Iterable[Path],
    masks_by_stem: dict[str, Path],
) -> tuple[dict[str, Path], list[str]]:
    """Resolve renamed source images through one or more mapping tables."""

    aliases: dict[str, Path] = {}
    warnings: list[str] = []
    for raw_path in mask_maps:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            warnings.append(f"Cell-mask mapping CSV not found: {path}")
            continue
        try:
            mapping = pd.read_csv(path, dtype=str)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            warnings.append(f"Cell-mask mapping CSV could not be read: {exc}")
            continue

        for row_index, row in mapping.iterrows():
            populated = {
                str(column): str(value).strip()
                for column, value in row.items()
                if pd.notna(value) and str(value).strip()
            }
            mask_path: Path | None = None
            mask_stem: str | None = None
            for column, value in populated.items():
                normalized_column = column.casefold()
                if (
                    "mask" not in normalized_column
                    and not _looks_like_mask_value(value)
                ):
                    continue
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = path.parent / candidate
                if (
                    candidate.is_file()
                    and candidate.suffix.casefold() in MASK_SUFFIXES
                ):
                    mask_path = candidate.resolve()
                    mask_stem = _normalize_image_key(candidate.name)
                    break

            if mask_path is None:
                candidates: list[tuple[str, Path]] = []
                for column, value in populated.items():
                    if not (
                        _is_path_like(value)
                        or value.casefold().startswith("mb")
                        or value.isdigit()
                        or _is_image_mapping_column(column)
                    ):
                        continue
                    for stem in _candidate_mask_stems(value):
                        if stem in masks_by_stem:
                            candidates.append((stem, masks_by_stem[stem]))
                unique_candidates = {
                    str(candidate): (stem, candidate)
                    for stem, candidate in candidates
                }
                if len(unique_candidates) == 1:
                    mask_stem, mask_path = next(
                        iter(unique_candidates.values())
                    )
                elif len(unique_candidates) > 1:
                    warnings.append(
                        f"{path} row {row_index} has ambiguous mask candidates: "
                        + ", ".join(sorted({stem for stem, _ in candidates}))
                    )
                    continue

            if mask_path is None or mask_stem is None:
                warnings.append(
                    f"{path} row {row_index} could not be linked to a cell mask."
                )
                continue

            masks_by_stem.setdefault(mask_stem, mask_path)
            for column, value in populated.items():
                if _looks_like_mask_value(value):
                    continue
                if not (
                    _is_path_like(value)
                    or value.casefold().startswith("mb")
                    or value.isdigit()
                    or _is_image_mapping_column(column)
                ):
                    continue
                aliases[_normalize_image_key(value)] = mask_path
    return aliases, warnings


def _crop_region(
    shape: tuple[int, int],
    crops: list[tuple[tuple[int, int], tuple[int, int]]],
) -> np.ndarray:
    region = np.zeros(shape, dtype=bool)
    for coords0, coords1 in crops:
        top, left = coords0
        bottom, right = coords1
        region[
            max(0, top) : min(shape[0], bottom),
            max(0, left) : min(shape[1], right),
        ] = True
    return region


def _optional_quantile(
    values: np.ndarray,
    quantile: float,
) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.quantile(values, quantile))


def _positive_threshold(values: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    if len(np.unique(values)) < 2:
        return float(values[0])
    return float(threshold_otsu(values))


def _cache_key(
    config: BenchmarkConfig,
    dataset: str,
    bags: tuple[BagRecord, ...],
    runtime: object,
    mask_dirs: tuple[Path, ...],
    mask_maps: tuple[Path, ...],
    minimum_cell_area: int,
) -> str:
    return feature_cache_key(
        config,
        dataset,
        bags,
        runtime,
        namespace="cell_mask_features_v1",
        extra={
            "minimum_cell_area": minimum_cell_area,
            "mask_dirs": [str(Path(path).expanduser().resolve()) for path in mask_dirs],
            "mask_maps": [
                {
                    "path": str(Path(path).expanduser().resolve()),
                    "stat": _path_signature(path),
                }
                for path in mask_maps
            ],
        },
    )


def _load_cache(
    path: Path,
    expected_samples: set[str],
) -> SampleFeatureTable | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, dtype={"sample_id": "string"})
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    sample_ids = frame["sample_id"].dropna().astype(str).tolist()
    if set(sample_ids) != expected_samples or len(sample_ids) != len(set(sample_ids)):
        return None
    feature_columns = [column for column in frame.columns if column != "sample_id"]
    frame = frame.set_index("sample_id")
    return SampleFeatureTable(
        values={
            sample_id: frame.loc[sample_id, feature_columns].to_numpy(
                dtype=np.float32
            )
            for sample_id in sample_ids
        },
        feature_names=tuple(feature_columns),
    )


def _write_cache(path: Path, table: SampleFeatureTable) -> None:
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


def extract_cell_mask_tables(
    config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    mask_dirs: tuple[Path, ...],
    mask_maps: tuple[Path, ...],
    minimum_cell_area: int,
    cache_dir: Path,
    use_cache: bool,
    cache_only: bool = False,
) -> tuple[dict[str, SampleFeatureTable], list[str]]:
    """Extract patient-level features from labelled TIFF/PNG cell masks."""

    if cache_only:
        masks_by_stem: dict[str, Path] = {}
        warnings: list[str] = []
    else:
        masks_by_stem, warnings = _mask_index(
            mask_dirs,
            cache_dir / "mask_archives",
        )
        aliases, mapping_warnings = _apply_mask_maps(mask_maps, masks_by_stem)
        masks_by_stem.update(aliases)
        warnings.extend(mapping_warnings)
        if not masks_by_stem:
            warnings.append("No TIFF/PNG cell masks were found.")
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
        warnings.append(f"Cell-mask features unavailable: {exc}")
        return {}, warnings
    tables: dict[str, SampleFeatureTable] = {}
    for dataset, dataset_tasks in _datasets(tasks).items():
        bags = _unique_bags(dataset_tasks)
        cache_key = _cache_key(
            config,
            dataset,
            bags,
            runtime,
            mask_dirs,
            mask_maps,
            minimum_cell_area,
        )
        cache_path = cache_dir / f"cell_mask_features_{dataset}_{cache_key}.csv.gz"
        if use_cache:
            cached = _load_cache(cache_path, {bag.sample_id for bag in bags})
            if cached is not None:
                tables[dataset] = cached
                continue
        if cache_only:
            fallback_paths = sorted(
                cache_dir.glob(f"cell_mask_features_{dataset}_*.csv.gz")
            )
            if len(fallback_paths) == 1:
                cached = _load_cache(
                    fallback_paths[0],
                    {bag.sample_id for bag in bags},
                )
                if cached is not None:
                    tables[dataset] = cached
                    continue
            if len(fallback_paths) > 1:
                warnings.append(
                    f"Multiple cached cell-mask tables exist for {dataset}; "
                    "the exact semantic cache key was missing."
                )
            warnings.append(
                f"Cached cell-mask features are missing for {dataset} "
                f"(expected {cache_path})."
            )
            continue
        if not masks_by_stem:
            warnings.append(
                f"Cell-mask features skipped for {dataset}: no masks were indexed."
            )
            continue

        try:
            store = ImageBagStore(
                runtime,
                dataset,
                data_config_overrides=config.image_data_config,
            )
            values: dict[str, np.ndarray] = {}
            feature_names: tuple[str, ...] | None = None
            started = time.perf_counter()
            progress_every = max(1, len(bags) // 20)
            for bag_index, bag in enumerate(bags):
                patient_values, patient_names = _patient_cell_features(
                    store,
                    masks_by_stem,
                    bag,
                    marker_by_id,
                    minimum_cell_area,
                )
                if feature_names is None:
                    feature_names = patient_names
                elif feature_names != patient_names:
                    raise ValueError(f"Cell feature columns changed within {dataset}.")
                values[bag.sample_id] = patient_values
                if (bag_index + 1) % progress_every == 0 or bag_index + 1 == len(
                    bags
                ):
                    print(
                        f"[prepare-features] cell_masks {dataset}: "
                        f"{bag_index + 1}/{len(bags)} bags "
                        f"({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )
            if feature_names is None or not values:
                warnings.append(
                    f"Cell-mask features skipped for {dataset}: no usable bags."
                )
                continue
            table = SampleFeatureTable(values=values, feature_names=feature_names)
            tables[dataset] = table
            if use_cache:
                _write_cache(cache_path, table)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Cell-mask features skipped for {dataset}: {exc}")
    return tables, warnings


def _patient_cell_features(
    store: ImageBagStore,
    masks_by_stem: dict[str, Path],
    bag: BagRecord,
    marker_by_id: dict[int, str],
    minimum_cell_area: int = 0,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Combine image-level cell observations into one patient feature vector."""

    crops_by_image: dict[
        tuple[str, str],
        list[tuple[tuple[int, int], tuple[int, int]]],
    ] = {}
    for crop in bag.crops:
        if crop.image_name is None or crop.split is None:
            raise ValueError(f"{bag.sample_id} has a crop without image metadata.")
        crops_by_image.setdefault((crop.split, crop.image_name), []).append(
            (crop.coords0, crop.coords1)
        )

    expression_parts: list[np.ndarray] = []
    positive_parts: list[np.ndarray] = []
    area_parts: list[np.ndarray] = []
    nearest_parts: list[np.ndarray] = []
    count_parts: list[np.ndarray] = []
    neighborhood_parts: list[np.ndarray] = []
    total_crop_area = 0
    marker_names: list[str] | None = None

    for (split, image_name), crops in crops_by_image.items():
        mask_path = masks_by_stem.get(_normalize_image_key(image_name))
        if mask_path is None:
            raise FileNotFoundError(
                f"No cell mask found for image stem {Path(image_name).stem!r}."
            )
        image, channel_ids = store.get(image_name, split)
        current_markers = [
            marker_by_id.get(int(channel_id), f"channel_{int(channel_id)}")
            for channel_id in channel_ids.tolist()
        ]
        if marker_names is None:
            marker_names = current_markers
        elif marker_names != current_markers:
            raise ValueError(f"Marker panels differ within patient bag {bag.sample_id}.")
        mask = np.squeeze(tifffile.imread(mask_path))
        try:
            components = _image_cell_components(
                image,
                mask,
                marker_names,
                crops,
                minimum_cell_area,
            )
        except ValueError as exc:
            if "No labelled cells" in str(exc):
                continue
            raise
        expression_parts.append(components["expression"])
        positive_parts.append(components["positive"])
        area_parts.append(components["areas"])
        nearest_parts.append(components["nearest"])
        count_parts.append(components["local_counts"])
        neighborhood_parts.append(components["neighborhood"])
        total_crop_area += int(components["crop_area"])

    if not expression_parts or marker_names is None:
        raise ValueError(f"No usable cells were found for {bag.sample_id}.")
    expression = np.concatenate(expression_parts, axis=0)
    positive = np.concatenate(positive_parts, axis=0)
    areas = np.concatenate(area_parts)
    nearest = np.concatenate(nearest_parts)
    finite_nearest = nearest[np.isfinite(nearest)]
    if len(finite_nearest):
        nearest_mean = float(np.mean(finite_nearest))
        nearest_median = float(np.median(finite_nearest))
        nearest_std = float(np.std(finite_nearest))
        nearest_q90 = _optional_quantile(finite_nearest, 0.90)
    else:
        nearest_mean = float("nan")
        nearest_median = float("nan")
        nearest_std = float("nan")
        nearest_q90 = float("nan")
    local_counts = np.concatenate(count_parts)
    neighborhood = np.nanmean(
        np.stack(neighborhood_parts, axis=0),
        axis=0,
    )

    feature_names = [
        "cell_count",
        "cell_density_per_1000px",
        "cell_area_mean",
        "cell_area_median",
        "cell_area_std",
        "cell_area_q10",
        "cell_area_q90",
        "nearest_neighbor_distance_mean",
        "nearest_neighbor_distance_median",
        "nearest_neighbor_distance_std",
        "nearest_neighbor_distance_q90",
        "local_neighbor_count_mean",
        "local_neighbor_count_std",
    ]
    values = [
        float(len(areas)),
        float(len(areas) / max(total_crop_area, 1) * 1000.0),
        float(areas.mean()),
        float(np.median(areas)),
        float(areas.std()),
        _optional_quantile(areas, 0.10),
        _optional_quantile(areas, 0.90),
        nearest_mean,
        nearest_median,
        nearest_std,
        nearest_q90,
        float(local_counts.mean()),
        float(local_counts.std()),
    ]

    for marker_index, marker_name in enumerate(marker_names):
        prefix = f"marker_{_safe_name(marker_name)}"
        marker_expression = expression[:, marker_index]
        feature_names.extend(
            [
                f"{prefix}_cell_expression_mean",
                f"{prefix}_cell_expression_median",
                f"{prefix}_cell_expression_q90",
                f"{prefix}_positive_cell_fraction",
                f"{prefix}_positive_neighbor_fraction",
            ]
        )
        values.extend(
            [
                float(marker_expression.mean()),
                float(np.median(marker_expression)),
                _optional_quantile(marker_expression, 0.90),
                float(positive[:, marker_index].mean()),
                float(neighborhood[marker_index]),
            ]
        )

    for first_index in range(len(marker_names)):
        for second_index in range(first_index + 1, len(marker_names)):
            first = positive[:, first_index]
            second = positive[:, second_index]
            if first.std() == 0 or second.std() == 0:
                correlation = float("nan")
            else:
                correlation = float(np.corrcoef(first, second)[0, 1])
            feature_names.append(
                "marker_"
                f"{_safe_name(marker_names[first_index])}__"
                f"{_safe_name(marker_names[second_index])}__"
                "positive_correlation"
            )
            values.append(correlation)
    return np.asarray(values, dtype=np.float32), tuple(feature_names)


def _image_cell_components(
    image: torch.Tensor,
    mask: np.ndarray,
    marker_names: list[str],
    crops: list[tuple[tuple[int, int], tuple[int, int]]],
    minimum_cell_area: int = 0,
) -> dict[str, np.ndarray | int]:
    """Return per-cell observations for one image without patient aggregation."""

    if image.ndim != 3:
        raise ValueError(f"Expected image CxHxW, got {tuple(image.shape)}.")
    mask = np.squeeze(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, got {mask.shape}.")
    if tuple(mask.shape) != tuple(image.shape[-2:]):
        raise ValueError("Cell-mask and image dimensions do not match.")
    if image.shape[0] != len(marker_names):
        raise ValueError(
            f"Image has {image.shape[0]} channels but {len(marker_names)} "
            "marker names were supplied."
        )
    if np.issubdtype(mask.dtype, np.bool_):
        raise ValueError(
            "The cell mask must contain instance labels, not one binary foreground."
        )
    if not np.issubdtype(mask.dtype, np.integer):
        rounded = np.rint(mask)
        if not np.allclose(mask, rounded):
            raise ValueError("The cell mask must contain integer label values.")
        mask = rounded
    labels = mask.astype(np.int64, copy=False)
    selected_region = _crop_region(tuple(labels.shape), crops)
    selected_labels = np.unique(labels[selected_region])
    selected_labels = selected_labels[selected_labels > 0]
    if len(selected_labels) == 0:
        raise ValueError("No labelled cells fall inside the configured crops.")

    flat_labels = labels.ravel()
    positive_pixels = flat_labels > 0
    unique_labels, inverse = np.unique(
        flat_labels[positive_pixels],
        return_inverse=True,
    )
    positions = np.searchsorted(unique_labels, selected_labels)
    selected_cells = np.zeros(len(unique_labels), dtype=bool)
    selected_cells[positions] = True
    areas = np.bincount(inverse, minlength=len(unique_labels))[selected_cells]
    if minimum_cell_area > 0:
        selected_cells &= (
            np.bincount(inverse, minlength=len(unique_labels))
            >= minimum_cell_area
        )
        areas = np.bincount(inverse, minlength=len(unique_labels))[
            selected_cells
        ]
        if len(areas) == 0:
            raise ValueError(
                "No labelled cells meet the minimum area of "
                f"{minimum_cell_area} pixels."
            )

    image_values = image.detach().float().cpu().numpy()
    expression = np.empty((len(selected_labels), len(marker_names)), dtype=np.float64)
    for channel_index in range(len(marker_names)):
        sums = np.bincount(
            inverse,
            weights=image_values[channel_index].ravel()[positive_pixels],
            minlength=len(unique_labels),
        )
        expression[:, channel_index] = (
            sums[selected_cells] / areas
        )

    coordinates = np.nonzero(positive_pixels.reshape(labels.shape))
    y_sums = np.bincount(
        inverse,
        weights=coordinates[0].astype(np.float64),
        minlength=len(unique_labels),
    )
    x_sums = np.bincount(
        inverse,
        weights=coordinates[1].astype(np.float64),
        minlength=len(unique_labels),
    )
    centroids = np.stack(
        [y_sums[selected_cells] / areas, x_sums[selected_cells] / areas],
        axis=1,
    )
    if len(areas) > 1:
        distances = (
            NearestNeighbors(n_neighbors=2)
            .fit(centroids)
            .kneighbors(centroids, return_distance=True)[0][:, 1]
        )
        radius = max(float(np.nanmedian(distances)) * 3.0, 1.0)
        neighbor_indices = (
            NearestNeighbors(radius=radius)
            .fit(centroids)
            .radius_neighbors(centroids, return_distance=False)
        )
        local_counts = np.asarray(
            [max(0, len(indices) - 1) for indices in neighbor_indices],
            dtype=np.float64,
        )
    else:
        distances = np.array([np.nan], dtype=np.float64)
        neighbor_indices = [np.array([0], dtype=np.int64)]
        local_counts = np.zeros(1, dtype=np.float64)

    positive = np.column_stack(
        [
            expression[:, marker_index]
            > _positive_threshold(expression[:, marker_index])
            for marker_index in range(len(marker_names))
        ]
    )
    neighborhood = np.full(len(marker_names), np.nan, dtype=np.float64)
    for marker_index in range(len(marker_names)):
        marker_positive = positive[:, marker_index]
        fractions = []
        for cell_index in np.flatnonzero(marker_positive):
            neighbors = neighbor_indices[cell_index]
            neighbors = neighbors[neighbors != cell_index]
            if len(neighbors):
                fractions.append(float(marker_positive[neighbors].mean()))
        neighborhood[marker_index] = float(np.mean(fractions)) if fractions else 0.0

    return {
        "expression": expression,
        "positive": positive,
        "areas": areas.astype(np.float64),
        "nearest": distances,
        "local_counts": local_counts,
        "neighborhood": neighborhood,
        "crop_area": int(selected_region.sum()),
    }
