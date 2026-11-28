"""Clinical profile manifests and image-bag datasets for EDoctor."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import Dataset

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import ImageBagStore
from clinical_benchmark.foundation_models.base import FoundationRuntime

from .schema import EdoctorSchema, IGNORE_INDEX


def _parse_point(value: object) -> tuple[int, int]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (tuple, list)) or len(parsed) != 2:
        raise ValueError(f"Invalid crop coordinate: {value!r}")
    return int(parsed[0]), int(parsed[1])


@dataclass(frozen=True)
class ProfileCrop:
    coords0: tuple[int, int]
    coords1: tuple[int, int]
    embeddings_file: str | None
    embedding_idx: int | None


@dataclass(frozen=True)
class EdoctorProfile:
    sample_id: str
    dataset: str
    split: str
    img_path: str
    patient_id: str | None
    crops: tuple[ProfileCrop, ...]
    labels: dict[str, int]


@dataclass(frozen=True)
class EdoctorProfiles:
    profiles: tuple[EdoctorProfile, ...]
    schema: EdoctorSchema

    def __len__(self) -> int:
        return len(self.profiles)

    def folds(
        self,
        num_folds: int,
        seed: int,
        primary_feature: str,
        align_by_dataset: bool = False,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        labels = np.asarray(
            [profile.labels.get(primary_feature, IGNORE_INDEX) for profile in self.profiles]
        )
        valid = labels != IGNORE_INDEX
        if valid.sum() < 2:
            raise ValueError(
                f"Primary EDoctor feature {primary_feature!r} has too few labels."
            )
        groups = np.asarray(
            [
                (
                    f"{profile.dataset}:{profile.patient_id}"
                    if profile.patient_id
                    else profile.sample_id
                )
                for profile in self.profiles
            ]
        )
        if align_by_dataset:
            datasets = np.asarray(
                [profile.dataset for profile in self.profiles],
                dtype=str,
            )
            assignments = np.full(len(self.profiles), -1, dtype=np.int64)
            fold_counts: list[int] = []
            for dataset in sorted(set(datasets)):
                dataset_indices = np.flatnonzero(datasets == dataset)
                dataset_labels = labels[dataset_indices]
                dataset_groups = groups[dataset_indices]
                unique_dataset, counts_dataset = np.unique(
                    dataset_labels,
                    return_counts=True,
                )
                if len(unique_dataset) < 2:
                    raise ValueError(
                        f"Dataset {dataset!r} has fewer than two classes."
                    )
                actual_dataset_folds = min(
                    num_folds,
                    int(counts_dataset.min()),
                    len(dataset_indices),
                )
                if actual_dataset_folds < 2:
                    raise ValueError(
                        f"Dataset {dataset!r} has too few samples for aligned folds."
                    )
                all_patients_known = all(
                    self.profiles[int(index)].patient_id
                    for index in dataset_indices
                )
                splitter = (
                    StratifiedGroupKFold(
                        n_splits=actual_dataset_folds,
                        shuffle=True,
                        random_state=seed,
                    )
                    if all_patients_known
                    else StratifiedKFold(
                        n_splits=actual_dataset_folds,
                        shuffle=True,
                        random_state=seed,
                    )
                )
                split_args = (
                    (np.zeros(len(dataset_indices)), dataset_labels, dataset_groups)
                    if all_patients_known
                    else (np.zeros(len(dataset_indices)), dataset_labels)
                )
                for fold, (_train, evaluation) in enumerate(
                    splitter.split(*split_args)
                ):
                    assignments[dataset_indices[evaluation]] = fold
                fold_counts.append(actual_dataset_folds)
            if len(set(fold_counts)) != 1:
                raise ValueError(
                    "Datasets have different numbers of aligned folds: "
                    f"{dict(zip(sorted(set(datasets)), fold_counts))}"
                )
            for fold in range(fold_counts[0]):
                yield (
                    np.flatnonzero(assignments != fold),
                    np.flatnonzero(assignments == fold),
                )
            return

        unique, counts = np.unique(labels[valid], return_counts=True)
        if len(unique) < 2:
            raise ValueError(
                f"Primary EDoctor feature {primary_feature!r} has fewer than "
                "two observed classes."
            )
        min_count = int(counts.min())
        actual_folds = min(num_folds, min_count, int(valid.sum()))
        if actual_folds < 2:
            train_idx, val_idx = train_test_split(
                np.arange(len(self.profiles)),
                test_size=0.1,
                random_state=seed,
                shuffle=True,
            )
            yield train_idx, val_idx
            return

        all_patients_known = all(profile.patient_id for profile in self.profiles)
        if all_patients_known:
            splitter = StratifiedGroupKFold(
                n_splits=actual_folds,
                shuffle=True,
                random_state=seed,
            )
            yield from splitter.split(np.zeros(len(labels)), labels, groups)
        else:
            splitter = StratifiedKFold(
                n_splits=actual_folds,
                shuffle=True,
                random_state=seed,
            )
            yield from splitter.split(np.zeros(len(labels)), labels)


def _resolve_path(value: str | None, base: Path) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _crop_refs(group: pd.DataFrame) -> tuple[ProfileCrop, ...]:
    crops: list[ProfileCrop] = []
    seen = set()
    for row in group.itertuples(index=False):
        key = (
            getattr(row, "embeddings_file", None),
            getattr(row, "embedding_idx", None),
            str(row.coords0),
            str(row.coords1),
        )
        if key in seen:
            continue
        seen.add(key)
        embedding_file = (
            str(row.embeddings_file)
            if hasattr(row, "embeddings_file") and pd.notna(row.embeddings_file)
            else None
        )
        embedding_idx = (
            int(row.embedding_idx)
            if hasattr(row, "embedding_idx") and pd.notna(row.embedding_idx)
            else None
        )
        crops.append(
            ProfileCrop(
                coords0=_parse_point(row.coords0),
                coords1=_parse_point(row.coords1),
                embeddings_file=embedding_file,
                embedding_idx=embedding_idx,
            )
        )
    return tuple(crops)


def _labels_from_row(
    row: pd.Series,
    schema: EdoctorSchema,
    sample_id: str,
) -> dict[str, int]:
    labels: dict[str, int] = {}
    for feature in schema.feature_names:
        value = row.get(feature)
        if pd.isna(value) or str(value).strip() == "":
            continue
        normalized = str(value)
        mapping = schema.class_maps[feature]
        if normalized not in mapping:
            raise ValueError(
                f"Unknown {feature!r} class {normalized!r} for {sample_id}."
            )
        labels[feature] = mapping[normalized]
    if not labels:
        raise ValueError(f"Profile {sample_id} has no EDoctor feature labels.")
    return labels


def _load_metadata_profiles(
    config: BenchmarkConfig,
    schema: EdoctorSchema,
    label_sources: dict[str, str],
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], pd.DataFrame]]:
    rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    source_to_schema = {source: feature for feature, source in label_sources.items()}
    source_features = set(label_sources.values())
    usecols = [
        "dataset",
        "img_path",
        "coords0",
        "coords1",
        "embeddings_file",
        "embedding_idx",
        "feature",
        "feature_value",
    ]
    for path, split in ((config.train_meta, "train"), (config.test_meta, "test")):
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
            chunk = chunk[
                chunk["dataset"].astype(str).isin(config.datasets)
                & chunk["feature"].astype(str).isin(source_features)
            ].copy()
            if chunk.empty:
                continue
            chunk["_split"] = split
            for (dataset, img_path), group in chunk.groupby(
                ["dataset", "img_path"], sort=False
            ):
                key = (str(dataset), split, str(img_path))
                grouped.setdefault(key, []).append(group)

    for (dataset, split, img_path), parts in grouped.items():
        group = pd.concat(parts, ignore_index=True)
        values = (
            group.drop_duplicates("feature", keep="first")
            .set_index("feature")["feature_value"]
            .to_dict()
        )
        profile_row: dict[str, object] = {
            "sample_id": f"{dataset}:{img_path}",
            "dataset": dataset,
            "split": split,
            "img_path": img_path,
            "patient_id": np.nan,
        }
        for source, value in values.items():
            schema_feature = source_to_schema.get(str(source))
            if schema_feature is not None:
                profile_row[schema_feature] = value
        rows.append(profile_row)
    return pd.DataFrame(rows), grouped


def load_profiles(
    config: BenchmarkConfig,
    schema: EdoctorSchema,
) -> EdoctorProfiles:
    """Load image-level profiles and crop bags from a profile CSV or metadata."""

    settings = config.edoctor
    base = config.config_path.parent
    profile_path = _resolve_path(settings.get("profile_table"), base)
    label_sources = {
        str(feature): str(source)
        for feature, source in (settings.get("label_sources") or {}).items()
    }
    for feature in schema.feature_names:
        label_sources.setdefault(feature, feature)

    if profile_path is None:
        profile_table, grouped = _load_metadata_profiles(config, schema, label_sources)
    else:
        profile_table = pd.read_csv(profile_path)
        grouped = {}

    required = {"dataset", "img_path", "split"}
    missing = required - set(profile_table.columns)
    if missing:
        raise ValueError(
            "EDoctor profile table is missing columns: " + ", ".join(sorted(missing))
        )

    metadata_columns = set(
        pd.read_csv(config.train_meta, nrows=0).columns
    )
    use_patient_matching = (
        "patient" in metadata_columns
        and "patient_id" in profile_table.columns
    )

    def profile_key(row) -> tuple[str, ...]:
        patient = getattr(row, "patient_id", None)
        if (
            use_patient_matching
            and patient is not None
            and not pd.isna(patient)
            and str(patient).strip()
        ):
            return str(row.dataset), str(patient)
        return str(row.dataset), str(row.split), str(row.img_path)

    wanted = {profile_key(row) for row in profile_table.itertuples(index=False)}
    if not grouped:
        usecols = [
            column
            for column in (
                "dataset",
                "patient",
                "img_path",
                "coords0",
                "coords1",
                "embeddings_file",
                "embedding_idx",
            )
            if column in metadata_columns
        ]
        group_columns = ["dataset", "img_path"]
        if "patient" in usecols:
            group_columns.append("patient")
        for path, split in ((config.train_meta, "train"), (config.test_meta, "test")):
            for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
                chunk = chunk[chunk["dataset"].astype(str).isin(config.datasets)]
                chunk["_split"] = split
                for values, group in chunk.groupby(group_columns, sort=False):
                    values_by_column = dict(zip(group_columns, values))
                    patient = values_by_column.get("patient")
                    img_path = values_by_column["img_path"]
                    dataset = values_by_column["dataset"]
                    key = (
                        (str(dataset), str(patient))
                        if use_patient_matching
                        and pd.notna(patient)
                        and str(patient).strip()
                        else (str(dataset), split, str(img_path))
                    )
                    if key in wanted:
                        grouped.setdefault(key, []).append(group)

    profiles: list[EdoctorProfile] = []
    for row in profile_table.itertuples(index=False):
        dataset = str(getattr(row, "dataset"))
        split = str(getattr(row, "split"))
        img_path = str(getattr(row, "img_path"))
        if dataset not in config.datasets:
            continue
        key = profile_key(row)
        parts = grouped.get(key)
        if not parts:
            continue
        sample_id = str(
            getattr(row, "sample_id", f"{dataset}:{img_path}")
        )
        patient_id = getattr(row, "patient_id", None)
        if pd.isna(patient_id):
            patient_id = None
        else:
            patient_id = str(patient_id)
        labels = _labels_from_row(pd.Series(row._asdict()), schema, sample_id)
        crops = _crop_refs(pd.concat(parts, ignore_index=True))
        if not crops:
            continue
        profiles.append(
            EdoctorProfile(
                sample_id=sample_id,
                dataset=dataset,
                split=split,
                img_path=img_path,
                patient_id=patient_id,
                crops=crops,
                labels=labels,
            )
        )
    primary_feature = str(
        settings.get("primary_feature", schema.roots[0])
    )
    profiles = [
        profile
        for profile in profiles
        if primary_feature in profile.labels
    ]
    if not profiles:
        raise ValueError(
            "No EDoctor profiles with the primary feature could be matched to "
            "crop metadata."
        )
    return EdoctorProfiles(tuple(profiles), schema)


class EdoctorImageDataset(Dataset):
    """Load image bags and multi-feature labels for EDoctor training."""

    def __init__(
        self,
        profiles: EdoctorProfiles,
        runtime: FoundationRuntime,
        indices: np.ndarray | None = None,
    ):
        self.profiles = profiles
        self.indices = (
            np.arange(len(profiles))
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.stores: dict[str, ImageBagStore] = {}
        for profile in profiles.profiles:
            if profile.dataset not in self.stores:
                self.stores[profile.dataset] = ImageBagStore(
                    runtime,
                    profile.dataset,
                    data_config_overrides={},
                )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        profile = self.profiles.profiles[int(self.indices[index])]
        store = self.stores[profile.dataset]
        image, channel_ids = store.get(profile.img_path, profile.split)
        height, width = image.shape[-2:]
        crops: list[torch.Tensor] = []
        for crop_ref in profile.crops:
            top, left = crop_ref.coords0
            bottom, right = crop_ref.coords1
            if bottom > height or right > width:
                raise ValueError(
                    f"Crop {crop_ref.coords0}/{crop_ref.coords1} exceeds "
                    f"{height}x{width} "
                    f"for {profile.sample_id}."
                )
            crops.append(
                image[:, top:bottom, left:right]
            )
        return {
            "sample_id": profile.sample_id,
            "crops": torch.stack(crops),
            "channel_ids": channel_ids,
            "labels": profile.labels,
        }

    @staticmethod
    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        return {
            "sample_ids": [str(item["sample_id"]) for item in batch],
            "bags": [item["crops"] for item in batch],
            "channel_ids": [item["channel_ids"] for item in batch],
            "labels": [item["labels"] for item in batch],
        }


def collate_targets(
    label_dicts: list[dict[str, int]],
    schema: EdoctorSchema,
) -> dict[str, torch.Tensor]:
    return {
        feature: torch.tensor(
            [labels.get(feature, IGNORE_INDEX) for labels in label_dicts],
            dtype=torch.long,
        )
        for feature in schema.feature_names
    }


class EdoctorEmbeddingDataset(Dataset):
    """In-memory crop-embedding bags for frozen EDoctor training."""

    def __init__(
        self,
        profiles: EdoctorProfiles,
        embeddings: tuple[torch.Tensor, ...],
        indices: np.ndarray | None = None,
    ):
        if len(embeddings) != len(profiles):
            raise ValueError("One embedding bag is required per EDoctor profile.")
        self.profiles = profiles
        self.embeddings = embeddings
        self.indices = (
            np.arange(len(profiles))
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        profile_index = int(self.indices[index])
        profile = self.profiles.profiles[profile_index]
        return {
            "sample_id": profile.sample_id,
            "embeddings": self.embeddings[profile_index],
            "labels": profile.labels,
        }

    @staticmethod
    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        embeddings = [item["embeddings"] for item in batch]
        max_len = max(value.shape[0] for value in embeddings)
        dim = embeddings[0].shape[1]
        padded = embeddings[0].new_zeros(len(batch), max_len, dim)
        mask = torch.ones(len(batch), max_len, dtype=torch.bool)
        for row, value in enumerate(embeddings):
            length = value.shape[0]
            padded[row, :length] = value
            mask[row, :length] = False
        return {
            "sample_ids": [str(item["sample_id"]) for item in batch],
            "embeddings": padded,
            "mask": mask,
            "labels": [item["labels"] for item in batch],
        }
