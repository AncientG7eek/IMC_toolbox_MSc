"""Patient-level features from CellProfiler single-cell tables."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import BagRecord, BenchmarkTask

from .cell_masks import _optional_quantile, _positive_threshold
from .features import SampleFeatureTable, _safe_name


@dataclass
class CellObservation:
    markers: np.ndarray
    areas: np.ndarray
    x: np.ndarray
    y: np.ndarray
    phenotypes: np.ndarray
    flags: np.ndarray
    crop_area: int


@dataclass
class ObservationSummary:
    expression: np.ndarray
    positive: np.ndarray
    areas: np.ndarray
    nearest: np.ndarray
    local_counts: np.ndarray
    neighborhood: np.ndarray
    phenotypes: np.ndarray
    flags: np.ndarray
    crop_area: int


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("*", "").strip().strip(",").strip()
    if text.casefold() in {"nan", "<na>", "none"}:
        return ""
    return re.sub(r"\s+", " ", text)


def _read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    """Read CellProfiler CSVs exported with UTF-8 or Windows/Latin-1 text."""

    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _discover_sources(
    sources: Iterable[Path],
) -> tuple[list[Path], list[tuple[Path, Path]]]:
    danenberg_files: list[Path] = []
    cords_pairs: dict[Path, Path] = {}
    for raw_source in sources:
        source = Path(raw_source).expanduser().resolve()
        candidates: list[Path] = []
        if source.is_dir():
            candidates.extend(source.glob("*.csv"))
        elif source.is_file():
            candidates.append(source)
        else:
            continue
        for path in candidates:
            if path.name.startswith("."):
                continue
            if path.name.casefold() == "singlecells.csv":
                danenberg_files.append(path)
            elif path.stem.casefold().endswith("_cells"):
                prefix = path.stem[: -len("_Cells")]
                image_path = path.with_name(f"{prefix}_Image.csv")
                if image_path.is_file():
                    cords_pairs[path.resolve()] = image_path.resolve()
    return sorted(set(danenberg_files)), sorted(cords_pairs.items())


def _load_panel_markers(panel_path: Path) -> tuple[list[str], list[str]]:
    if not panel_path.is_file():
        raise FileNotFoundError(f"Panel CSV not found: {panel_path}")
    panel = _read_csv(panel_path)
    panel.columns = [_clean_text(column) for column in panel.columns]
    metal_column = next(
        (
            column
            for column in panel.columns
            if column.casefold() == "metal tag"
        ),
        None,
    )
    if metal_column is None:
        raise ValueError("Cords panel CSV has no 'Metal Tag' column.")
    target_column = next(
        (
            column
            for column in panel.columns
            if column.casefold() == "clean_target"
        ),
        None,
    )
    if target_column is None:
        target_column = next(
            (
                column
                for column in panel.columns
                if column.casefold() == "target"
            ),
            None,
        )
    if target_column is None:
        raise ValueError("Cords panel CSV has no Target or Clean_Target column.")

    markers: list[str] = []
    metals: list[str] = []
    seen_metals: set[str] = set()
    for _, row in panel.iterrows():
        metal = _clean_text(row[metal_column])
        marker = _clean_text(row[target_column])
        if not metal or metal in seen_metals or not marker:
            continue
        seen_metals.add(metal)
        metals.append(metal)
        markers.append(marker)
    warnings: list[str] = []
    if len(markers) != 43:
        warnings.append(
            f"Expected 43 unique cords panel channels, found {len(markers)}."
        )
    return markers, warnings


def _result_path_map(
    image_map_path: Path,
) -> dict[str, str]:
    frame = _read_csv(image_map_path)
    required = {"tiff_path", "new_path"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{image_map_path} must contain tiff_path and new_path columns."
        )
    if "dataset" in frame.columns:
        frame = frame[frame["dataset"].astype(str).str.casefold() == "cords"]
    result: dict[str, str] = {}
    for old_path, new_path in zip(frame["tiff_path"], frame["new_path"]):
        old_name = Path(str(old_path))
        match = re.search(
            r"_ac(\d+)(?:-cleaned_markers)?\.ome\.tiff$",
            old_name.name,
            flags=re.IGNORECASE,
        )
        if match is None:
            continue
        key = f"{old_name.parent.name}_ac{int(match.group(1)):03d}"
        result[key] = str(new_path)
    return result


def _image_crop_lookup(
    tasks: list[BenchmarkTask],
) -> dict[str, tuple[str, list[tuple[tuple[int, int], tuple[int, int]]]]]:
    lookup: dict[str, tuple[str, list[tuple[tuple[int, int], tuple[int, int]]]]] = {}
    for task in tasks:
        for bag in task.bags:
            crops_by_image: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}
            for crop in bag.crops:
                image_path = crop.image_path or crop.image_name
                if image_path is not None:
                    crops_by_image.setdefault(image_path, []).append(
                        (crop.coords0, crop.coords1)
                    )
            for image_path, crops in crops_by_image.items():
                keys = {
                    str(Path(image_path)),
                    Path(image_path).stem,
                }
                for key in keys:
                    lookup[key] = (bag.patient_id, crops)
    return lookup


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


def _filter_to_crops(
    observation: CellObservation,
    crops: list[tuple[tuple[int, int], tuple[int, int]]],
) -> tuple[CellObservation, int]:
    if not crops or len(observation.x) == 0:
        return observation, observation.crop_area
    max_x = max(
        int(np.ceil(np.nanmax(observation.x))) + 1,
        max(right for _, (_, right) in crops),
    )
    max_y = max(
        int(np.ceil(np.nanmax(observation.y))) + 1,
        max(bottom for _, (bottom, _) in crops),
    )
    region = _crop_region((max_y, max_x), crops)
    x_index = np.clip(np.rint(observation.x).astype(int), 0, max_x - 1)
    y_index = np.clip(np.rint(observation.y).astype(int), 0, max_y - 1)
    selected = region[y_index, x_index]
    filtered = CellObservation(
        markers=observation.markers[selected],
        areas=observation.areas[selected],
        x=observation.x[selected],
        y=observation.y[selected],
        phenotypes=observation.phenotypes[selected],
        flags=observation.flags[selected],
        crop_area=int(region.sum()),
    )
    return filtered, int(region.sum())


def _summarize_observation(
    observation: CellObservation,
    minimum_cell_area: int,
) -> ObservationSummary | None:
    selected = observation.areas >= minimum_cell_area
    if not selected.any():
        return None
    markers = observation.markers[selected]
    areas = observation.areas[selected]
    points = np.column_stack(
        [observation.y[selected], observation.x[selected]]
    )
    if len(points) > 1:
        distances = (
            NearestNeighbors(n_neighbors=2)
            .fit(points)
            .kneighbors(points, return_distance=True)[0][:, 1]
        )
        radius = max(float(np.nanmedian(distances)) * 3.0, 1.0)
        neighbor_indices = (
            NearestNeighbors(radius=radius)
            .fit(points)
            .radius_neighbors(points, return_distance=False)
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
            markers[:, marker_index]
            > _positive_threshold(markers[:, marker_index])
            for marker_index in range(markers.shape[1])
        ]
    )
    neighborhood = np.zeros(markers.shape[1], dtype=np.float64)
    for marker_index in range(markers.shape[1]):
        marker_positive = positive[:, marker_index]
        fractions: list[float] = []
        for cell_index in np.flatnonzero(marker_positive):
            neighbors = neighbor_indices[cell_index]
            neighbors = neighbors[neighbors != cell_index]
            if len(neighbors):
                fractions.append(float(marker_positive[neighbors].mean()))
        neighborhood[marker_index] = (
            float(np.mean(fractions)) if fractions else 0.0
        )
    return ObservationSummary(
        expression=markers,
        positive=positive,
        areas=areas,
        nearest=distances,
        local_counts=local_counts,
        neighborhood=neighborhood,
        phenotypes=observation.phenotypes[selected],
        flags=observation.flags[selected],
        crop_area=observation.crop_area,
    )


def _patient_feature_vector(
    observations: list[ObservationSummary],
    marker_names: list[str],
    phenotype_names: list[str],
    flag_names: list[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    expression = np.concatenate([item.expression for item in observations], axis=0)
    positive = np.concatenate([item.positive for item in observations], axis=0)
    areas = np.concatenate([item.areas for item in observations])
    nearest = np.concatenate([item.nearest for item in observations])
    local_counts = np.concatenate([item.local_counts for item in observations])
    neighborhood = np.nanmean(
        np.stack([item.neighborhood for item in observations], axis=0),
        axis=0,
    )
    phenotypes = np.concatenate(
        [item.phenotypes for item in observations]
    ).astype(str)
    flags = np.concatenate([item.flags for item in observations], axis=0)
    crop_area = sum(item.crop_area for item in observations)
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
        float(len(areas) / max(crop_area, 1) * 1000.0),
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
    for phenotype in phenotype_names:
        feature_names.append(f"cell_phenotype_{_safe_name(phenotype)}_fraction")
        values.append(float(np.mean(phenotypes == phenotype)))
    for flag_index, flag_name in enumerate(flag_names):
        feature_names.append(f"cell_flag_{_safe_name(flag_name)}_fraction")
        values.append(float(flags[:, flag_index].mean()))

    for first_index in range(len(marker_names)):
        for second_index in range(first_index + 1, len(marker_names)):
            first = positive[:, first_index]
            second = positive[:, second_index]
            correlation = (
                float("nan")
                if first.std() == 0 or second.std() == 0
                else float(np.corrcoef(first, second)[0, 1])
            )
            feature_names.append(
                "marker_"
                f"{_safe_name(marker_names[first_index])}__"
                f"{_safe_name(marker_names[second_index])}__"
                "positive_correlation"
            )
            values.append(correlation)
    return np.asarray(values, dtype=np.float32), tuple(feature_names)


def _danenberg_table(
    path: Path,
    tasks: list[BenchmarkTask],
    minimum_cell_area: int,
) -> tuple[SampleFeatureTable | None, list[str]]:
    columns = _read_csv(path, nrows=0).columns.tolist()
    required = {
        "ImageNumber",
        "metabric_id",
        "Location_Center_X",
        "Location_Center_Y",
        "AreaShape_Area",
    }
    missing = required - set(columns)
    if missing:
        return None, [f"{path} is missing columns: {', '.join(sorted(missing))}"]
    excluded = {
        *required,
        "ObjectNumber",
        "cellPhenotype",
        "ImageNumber",
    }
    flag_names = [column for column in columns if column.startswith("is_")]
    marker_names = [
        column
        for column in columns
        if column not in excluded and column not in flag_names
    ]
    selected_columns = [
        *required,
        "cellPhenotype",
        *flag_names,
        *marker_names,
    ]
    frame = _read_csv(path, usecols=selected_columns, low_memory=False)
    frame = frame.dropna(
        subset=["metabric_id", "Location_Center_X", "Location_Center_Y"]
    )
    for column in ["Location_Center_X", "Location_Center_Y", "AreaShape_Area"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in marker_names:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["AreaShape_Area"])
    phenotypes = sorted(frame["cellPhenotype"].fillna("unknown").unique())
    patient_bags: dict[str, BagRecord] = {
        bag.patient_id: bag
        for task in tasks
        if task.dataset == "danenberg"
        for bag in task.bags
    }
    values: dict[str, np.ndarray] = {}
    feature_names: tuple[str, ...] | None = None
    for patient_id, patient_frame in frame.groupby("metabric_id", sort=False):
        patient_key = str(patient_id)
        bag = patient_bags.get(patient_key)
        crops = [
            (crop.coords0, crop.coords1)
            for crop in bag.crops
        ] if bag else []
        observations: list[ObservationSummary] = []
        for _, image_frame in patient_frame.groupby("ImageNumber", sort=False):
            observation = CellObservation(
                markers=image_frame[marker_names].to_numpy(dtype=np.float64),
                areas=image_frame["AreaShape_Area"].to_numpy(dtype=np.float64),
                x=image_frame["Location_Center_X"].to_numpy(dtype=np.float64),
                y=image_frame["Location_Center_Y"].to_numpy(dtype=np.float64),
                phenotypes=image_frame["cellPhenotype"].fillna("unknown").to_numpy(),
                flags=image_frame[flag_names].fillna(0).to_numpy(dtype=np.float64),
                crop_area=0,
            )
            observation, _ = _filter_to_crops(observation, crops)
            summary = _summarize_observation(observation, minimum_cell_area)
            if summary is not None:
                observations.append(summary)
        if not observations:
            continue
        vector, names = _patient_feature_vector(
            observations,
            marker_names,
            phenotypes,
            flag_names,
        )
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise ValueError("Danenberg single-cell feature columns changed.")
        values[patient_key] = vector
    if feature_names is None:
        return None, ["No usable Danenberg single-cell rows were found."]
    return SampleFeatureTable(values=values, feature_names=feature_names), []


def _derive_cords_image_key(
    metadata_acname: str,
    fullstack_filename: str,
) -> str | None:
    match = re.search(r"_a(\d+)_ac(?:_full)?", fullstack_filename)
    if match is None:
        return None
    acname = re.sub(r"_s\d+$", "", metadata_acname, flags=re.IGNORECASE)
    return f"{acname}_ac{int(match.group(1)):03d}"


def _tma_token(value: str) -> str | None:
    match = re.search(
        r"TMA[_ ](\d+)[_ ]([ABC])(?:$|[_ ])",
        str(value),
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return f"{int(match.group(1))}_{match.group(2).upper()}"


def _cords_table(
    pairs: list[tuple[Path, Path]],
    tasks: list[BenchmarkTask],
    panel_path: Path,
    image_map_path: Path,
    intensity_prefix: str,
    minimum_cell_area: int,
) -> tuple[SampleFeatureTable | None, list[str]]:
    warnings: list[str] = []
    marker_names, panel_warnings = _load_panel_markers(panel_path)
    warnings.extend(panel_warnings)
    new_paths = _result_path_map(image_map_path)
    image_lookup = _image_crop_lookup(tasks)
    patient_observations: dict[str, list[ObservationSummary]] = {}
    diagnostics: Counter[str] = Counter()
    unmatched_keys: list[str] = []
    for file_index, (cells_path, images_path) in enumerate(pairs, start=1):
        expected_tma = _tma_token(cells_path.name)
        cells_header = _read_csv(cells_path, nrows=0).columns
        image_header = _read_csv(images_path, nrows=0).columns
        intensity_columns = [
            column
            for column in cells_header
            if column.startswith(intensity_prefix)
        ]
        channel_columns: dict[int, str] = {}
        for column in intensity_columns:
            match = re.search(r"_c(\d+)$", column)
            if match:
                channel_columns[int(match.group(1))] = column
        if len(channel_columns) < len(marker_names):
            warnings.append(
                f"{cells_path} has {len(channel_columns)} intensity channels; "
                f"panel has {len(marker_names)} markers."
            )
        selected_columns = [
            "ImageNumber",
            "AreaShape_Area",
            "Location_Center_X",
            "Location_Center_Y",
            *[
                channel_columns[index]
                for index in range(1, len(marker_names) + 1)
                if index in channel_columns
            ],
        ]
        cells = _read_csv(
            cells_path,
            usecols=selected_columns,
            low_memory=False,
        )
        image_columns = [
            column
            for column in ("ImageNumber", "FileName_FullStack", "Metadata_acname")
            if column in image_header
        ]
        images = _read_csv(images_path, usecols=image_columns)
        acquisition_path = cells_path.with_name(
            f"{cells_path.stem[: -len('_Cells')]}_acquisition_metadata.csv"
        )
        acquisition_batches: dict[int, str] = {}
        if acquisition_path.is_file():
            acquisition_columns = _read_csv(
                acquisition_path,
                nrows=0,
            ).columns
            acquisition_columns = [
                column
                for column in ("id", "source_path")
                if column in acquisition_columns
            ]
            if len(acquisition_columns) == 2:
                acquisition = _read_csv(
                    acquisition_path,
                    usecols=acquisition_columns,
                )
                for _, acquisition_row in acquisition.iterrows():
                    source_path = str(
                        acquisition_row["source_path"]
                    ).replace("\\", "/")
                    acquisition_batches[int(acquisition_row["id"])] = (
                        Path(source_path).parent.name
                    )
        image_rows = {
            int(row["ImageNumber"]): row
            for _, row in images.iterrows()
        }
        for image_number, image_cells in cells.groupby("ImageNumber", sort=False):
            diagnostics["images"] += 1
            image_row = image_rows.get(int(image_number))
            if image_row is None:
                diagnostics["missing_image_csv_row"] += 1
                continue
            metadata_batch = str(image_row.get("Metadata_acname", ""))
            acquisition_batch = acquisition_batches.get(int(image_number))
            batch_name = metadata_batch
            if (
                expected_tma
                and _tma_token(metadata_batch) != expected_tma
                and _tma_token(acquisition_batch or "") == expected_tma
            ):
                batch_name = str(acquisition_batch)
            key = _derive_cords_image_key(
                batch_name,
                str(image_row.get("FileName_FullStack", "")),
            )
            new_path = new_paths.get(key or "")
            if new_path is None and acquisition_batch:
                fallback_key = _derive_cords_image_key(
                    acquisition_batch,
                    str(image_row.get("FileName_FullStack", "")),
                )
                new_path = new_paths.get(fallback_key or "")
                if new_path is not None:
                    key = fallback_key
            if key is None:
                diagnostics["missing_old_image_key"] += 1
                continue
            if not new_path:
                diagnostics["missing_new_path"] += 1
                if len(unmatched_keys) < 10:
                    unmatched_keys.append(key)
                continue
            lookup = (
                image_lookup.get(str(Path(new_path))) if new_path else None
            )
            if lookup is None and new_path:
                lookup = image_lookup.get(Path(new_path).stem)
            if lookup is None:
                diagnostics["missing_clinical_patient"] += 1
                if len(unmatched_keys) < 10:
                    unmatched_keys.append(key)
                continue
            patient_id, crops = lookup
            marker_matrix = np.column_stack(
                [
                    pd.to_numeric(
                        image_cells[channel_columns[index]],
                        errors="coerce",
                    ).to_numpy()
                    for index in range(1, len(marker_names) + 1)
                    if index in channel_columns
                ]
            )
            if marker_matrix.shape[1] != len(marker_names):
                diagnostics["marker_channel_mismatch"] += 1
                continue
            observation = CellObservation(
                markers=marker_matrix,
                areas=pd.to_numeric(
                    image_cells["AreaShape_Area"],
                    errors="coerce",
                ).to_numpy(),
                x=pd.to_numeric(
                    image_cells["Location_Center_X"],
                    errors="coerce",
                ).to_numpy(),
                y=pd.to_numeric(
                    image_cells["Location_Center_Y"],
                    errors="coerce",
                ).to_numpy(),
                phenotypes=np.full(len(image_cells), "unknown", dtype=object),
                flags=np.zeros((len(image_cells), 0), dtype=np.float64),
                crop_area=0,
            )
            valid = (
                np.isfinite(observation.areas)
                & np.isfinite(observation.x)
                & np.isfinite(observation.y)
            )
            observation = CellObservation(
                markers=observation.markers[valid],
                areas=observation.areas[valid],
                x=observation.x[valid],
                y=observation.y[valid],
                phenotypes=observation.phenotypes[valid],
                flags=observation.flags[valid],
                crop_area=0,
            )
            observation, _ = _filter_to_crops(observation, crops)
            if len(observation.x) == 0:
                diagnostics["no_cells_inside_crops"] += 1
                continue
            summary = _summarize_observation(observation, minimum_cell_area)
            if summary is not None:
                diagnostics["accepted_images"] += 1
                patient_observations.setdefault(patient_id, []).append(summary)
            else:
                diagnostics["no_cells_after_area_filter"] += 1
        if file_index % 25 == 0 or file_index == len(pairs):
            print(
                f"[prepare-features] single_cells cords files "
                f"{file_index}/{len(pairs)}",
                flush=True,
            )
    values: dict[str, np.ndarray] = {}
    feature_names: tuple[str, ...] | None = None
    for patient_id, observations in patient_observations.items():
        vector, names = _patient_feature_vector(
            observations,
            marker_names,
            ["unknown"],
            [],
        )
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise ValueError("Cords single-cell feature columns changed.")
        values[patient_id] = vector
    if feature_names is None:
        details = ", ".join(
            f"{key}={value}" for key, value in sorted(diagnostics.items())
        )
        return None, warnings + [
            "No usable cords single-cell rows were found"
            + (f" ({details})." if details else ".")
            + (
                " Example unmatched keys: " + ", ".join(unmatched_keys)
                if unmatched_keys
                else ""
            )
        ]
    return SampleFeatureTable(values=values, feature_names=feature_names), warnings


def _cache_key(
    sources: tuple[Path, ...],
    panel_path: Path,
    image_map_path: Path,
    intensity_prefix: str,
    minimum_cell_area: int,
) -> str:
    payload = {
        "schema_version": "single_cells_v5",
        "sources": [
            {
                "path": str(path.expanduser().resolve()),
                "mtime_ns": path.stat().st_mtime_ns
                if path.exists()
                else None,
                "size": path.stat().st_size if path.exists() else None,
            }
            for path in sources
        ],
        "panel": {
            "path": str(panel_path),
            "mtime_ns": panel_path.stat().st_mtime_ns
            if panel_path.exists()
            else None,
        },
        "image_map": {
            "path": str(image_map_path),
            "mtime_ns": image_map_path.stat().st_mtime_ns
            if image_map_path.exists()
            else None,
        },
        "intensity_prefix": intensity_prefix,
        "minimum_cell_area": minimum_cell_area,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def _load_cache(path: Path) -> SampleFeatureTable | None:
    if not path.exists():
        return None
    try:
        frame = _read_csv(path, dtype={"sample_id": "string"})
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    sample_ids = frame["sample_id"].dropna().astype(str).tolist()
    if len(sample_ids) != len(set(sample_ids)):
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
                name: float(value)
                for name, value in zip(table.feature_names, values)
            }
        )
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        pd.DataFrame(rows).to_csv(
            temporary,
            index=False,
            compression="gzip",
        )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def extract_single_cell_tables(
    config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    sources: tuple[Path, ...],
    panel_path: Path,
    image_map_path: Path,
    intensity_prefix: str,
    minimum_cell_area: int,
    cache_dir: Path,
    use_cache: bool,
    cache_only: bool,
) -> tuple[dict[str, SampleFeatureTable], list[str]]:
    del config
    danenberg_files, cords_pairs = _discover_sources(sources)
    warnings: list[str] = []
    if not danenberg_files and not cords_pairs:
        return {}, ["No Danenberg SingleCells.csv or cords *_Cells.csv files found."]
    cache_token = _cache_key(
        sources,
        panel_path,
        image_map_path,
        intensity_prefix,
        minimum_cell_area,
    )

    tables: dict[str, SampleFeatureTable] = {}
    for dataset in sorted({task.dataset for task in tasks}):
        expected = {
            bag.patient_id
            for task in tasks
            if task.dataset == dataset
            for bag in task.bags
        }
        dataset_path = (
            cache_dir / f"single_cell_features_{dataset}_{cache_token}.csv.gz"
        )
        if use_cache:
            cached = _load_cache(dataset_path)
            if cached is not None:
                tables[dataset] = cached
        if cache_only and dataset not in tables:
            warnings.append(
                f"Cached single-cell features are missing for {dataset}: "
                f"{dataset_path}"
            )
    if cache_only:
        return tables, warnings
    if len(tables) == len({task.dataset for task in tasks}):
        return tables, warnings

    danenberg_frames: list[SampleFeatureTable] = []
    for path in danenberg_files:
        table, table_warnings = _danenberg_table(
            path,
            [task for task in tasks if task.dataset == "danenberg"],
            minimum_cell_area,
        )
        warnings.extend(table_warnings)
        if table is not None:
            danenberg_frames.append(table)
    if danenberg_frames:
        combined_values: dict[str, np.ndarray] = {}
        names = danenberg_frames[0].feature_names
        for table in danenberg_frames:
            if table.feature_names != names:
                raise ValueError("Danenberg single-cell files have different columns.")
            combined_values.update(table.values)
        tables["danenberg"] = SampleFeatureTable(combined_values, names)

    if cords_pairs:
        cords, cords_warnings = _cords_table(
            cords_pairs,
            tasks,
            panel_path,
            image_map_path,
            intensity_prefix,
            minimum_cell_area,
        )
        warnings.extend(cords_warnings)
        if cords is not None:
            tables["cords"] = cords
    if use_cache and tables:
        for dataset, table in tables.items():
            dataset_expected = {
                bag.patient_id
                for task in tasks
                if task.dataset == dataset
                for bag in task.bags
            }
            dataset_path = (
                cache_dir
                / f"single_cell_features_{dataset}_{cache_token}.csv.gz"
            )
            if table.values:
                _write_cache(dataset_path, table)
            missing = dataset_expected - set(table.values)
            extra = set(table.values) - dataset_expected
            if missing:
                warnings.append(
                    f"single_cells/{dataset} is missing {len(missing)} of "
                    f"{len(dataset_expected)} clinical patients."
                )
            if extra:
                warnings.append(
                    f"single_cells/{dataset} contains {len(extra)} patients "
                    "outside the clinical task cohort."
                )
    return tables, warnings
