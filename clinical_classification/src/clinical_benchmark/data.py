"""Metadata, crop bags, and datasets shared by both benchmark modes."""

from __future__ import annotations

import ast
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import isqrt
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms.functional import crop as tensor_crop

from .config import BenchmarkConfig
from .foundation_models.base import FoundationRuntime


@dataclass(frozen=True)
class CropRef:
    coords0: tuple[int, int]
    coords1: tuple[int, int]
    embeddings_file: str | None = None
    embedding_idx: int | None = None
    image_name: str | None = None
    image_path: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class BagRecord:
    sample_id: str
    dataset: str
    split: str
    image_name: str
    image_path: str | None
    patient_id: str
    label: int
    label_value: str
    crops: tuple[CropRef, ...]


@dataclass(frozen=True)
class BenchmarkTask:
    dataset: str
    feature: str
    class_names: tuple[str, ...]
    bags: tuple[BagRecord, ...]
    labels: np.ndarray
    patient_ids: tuple[str, ...]

    def folds(
        self, num_folds: int, seed: int
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        patient_ids = np.asarray(self.patient_ids, dtype=str)
        if len(patient_ids) != len(self.labels):
            raise ValueError("patient_ids must align with task labels.")
        unique_patients, encoded_patients = np.unique(
            patient_ids, return_inverse=True
        )
        patient_labels = np.empty(len(unique_patients), dtype=np.int64)
        for encoded_patient in range(len(unique_patients)):
            labels_for_patient = self.labels[encoded_patients == encoded_patient]
            if len(np.unique(labels_for_patient)) != 1:
                raise ValueError(
                    f"Patient {unique_patients[encoded_patient]} has conflicting labels."
                )
            patient_labels[encoded_patient] = labels_for_patient[0]

        class_counts = np.bincount(
            patient_labels, minlength=len(self.class_names)
        )
        min_class_count = int(class_counts.min()) if len(class_counts) else 0
        if (
            len(self.class_names) >= 2
            and min_class_count >= 2
            and len(unique_patients) >= 2
        ):
            actual_folds = min(num_folds, min_class_count, len(unique_patients))
            splitter = StratifiedGroupKFold(
                n_splits=actual_folds, shuffle=True, random_state=seed
            )
            yield from splitter.split(
                np.zeros(len(self.labels)),
                self.labels,
                groups=patient_ids,
            )
            return

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.1,
            random_state=seed,
        )
        yield from splitter.split(
            np.zeros(len(self.labels)),
            self.labels,
            groups=patient_ids,
        )


def _parse_point(value: object) -> tuple[int, int]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (tuple, list)) or len(parsed) != 2:
        raise ValueError(f"Invalid crop coordinate point: {value!r}")
    return int(parsed[0]), int(parsed[1])


_PATCH_GRID_POSITION = re.compile(r"__(\d+)_(\d+)$")


def _limit_crop_refs(
    crop_refs: list[CropRef],
    max_crops: int | None,
) -> list[CropRef]:
    """Select the legacy GridCrop central square when a cap is requested."""

    if max_crops is None or len(crop_refs) <= max_crops:
        return crop_refs

    positions: list[tuple[int, int]] = []
    for crop_ref in crop_refs:
        match = _PATCH_GRID_POSITION.search(crop_ref.image_name or "")
        if match is None:
            positions = []
            break
        positions.append((int(match.group(1)), int(match.group(2))))

    if positions:
        rows = sorted({row for row, _column in positions})
        columns = sorted({column for _row, column in positions})
        side = min(isqrt(max_crops), len(rows), len(columns))
        if side > 0:
            row_start = (len(rows) - side) // 2
            column_start = (len(columns) - side) // 2
            selected_rows = set(rows[row_start : row_start + side])
            selected_columns = set(
                columns[column_start : column_start + side]
            )
            selected = [
                crop_ref
                for crop_ref, (row, column) in zip(crop_refs, positions)
                if row in selected_rows and column in selected_columns
            ]
            if selected:
                return selected

    # Preserve spatial coverage for metadata that does not encode grid position.
    indices = np.linspace(
        0,
        len(crop_refs) - 1,
        num=min(max_crops, len(crop_refs)),
        dtype=np.int64,
    )
    return [crop_refs[int(index)] for index in indices]


def _normalize_identifier(value: object) -> str:
    normalized = str(value).strip()
    if re.fullmatch(r"\d+\.0", normalized):
        return normalized[:-2]
    return normalized


def _first_present(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _load_meta_table(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["_split"] = split
    return frame


def load_tasks(config: BenchmarkConfig) -> list[BenchmarkTask]:
    """Build patient-level tasks with one patch bag per patient."""

    train = _load_meta_table(config.train_meta, "train")
    test = _load_meta_table(config.test_meta, "test")
    pooled = pd.concat([train, test], ignore_index=True, sort=False)

    required = {"dataset", "feature", "img_path"}
    missing = required - set(pooled.columns)
    if missing:
        raise ValueError(
            "Metadata is missing required columns: " + ", ".join(sorted(missing))
        )

    label_column = config.label_column
    if label_column not in pooled.columns:
        fallback = "value" if "value" in pooled.columns else None
        if fallback is None:
            raise ValueError(
                f"Label column '{label_column}' was not found in the metadata."
            )
        label_column = fallback

    patient_column = config.patient_column
    if patient_column not in pooled.columns:
        if config.require_patient_grouping:
            raise ValueError(
                f"Patient column '{patient_column}' was not found in the metadata. "
                "Regenerate the metadata with patient IDs or set "
                "data.require_patient_grouping to false explicitly."
            )
        patient_column = None

    tasks: list[BenchmarkTask] = []
    for dataset in config.datasets:
        for feature in config.features:
            frame = pooled[
                (pooled["dataset"].astype(str) == dataset)
                & (pooled["feature"].astype(str) == feature)
            ].copy()
            if frame.empty:
                continue

            frame = frame.dropna(subset=[label_column])
            if frame.empty:
                continue
            frame[label_column] = frame[label_column].astype(str)

            image_labels = (
                frame.groupby("img_path", sort=False)[label_column]
                .first()
                .astype(str)
            )
            unique_classes, counts = np.unique(
                image_labels.to_numpy(), return_counts=True
            )
            frequencies = counts / counts.sum()
            keep_classes = {
                label
                for label, frequency in zip(unique_classes, frequencies)
                if frequency >= config.min_class_fraction
            }
            image_labels = image_labels[image_labels.isin(keep_classes)]
            if len(image_labels) < 2:
                continue

            class_names = tuple(sorted(image_labels.unique()))
            class_to_index = {name: index for index, name in enumerate(class_names)}
            frame = frame[frame["img_path"].isin(image_labels.index)]

            image_path_col = _first_present(
                frame, ("image_paths", "image_path", "full_image_path")
            )
            has_coords = {"coords0", "coords1"}.issubset(frame.columns)
            if config.enforce_crop_size and not has_coords:
                raise ValueError(
                    "Crop-size enforcement requires coords0 and coords1."
                )
            if patient_column is None:
                frame["_patient_id"] = frame["img_path"].astype(str)
                grouping_column = "_patient_id"
            else:
                missing_patients = (
                    frame[patient_column].isna()
                    | frame[patient_column].astype(str).str.strip().eq("")
                )
                if missing_patients.any():
                    raise ValueError(
                        f"{int(missing_patients.sum())} rows in {dataset}/{feature} "
                        f"have missing patient IDs in '{patient_column}'."
                    )
                frame["_patient_id"] = frame[patient_column].map(
                    _normalize_identifier
                )
                grouping_column = "_patient_id"

            bags: list[BagRecord] = []
            for raw_patient_id, patient_group in frame.groupby(
                grouping_column, sort=False
            ):
                patient_id = _normalize_identifier(raw_patient_id)
                patient_label_values = (
                    patient_group[label_column].dropna().astype(str).unique()
                )
                if len(patient_label_values) != 1:
                    raise ValueError(
                        f"Patient {patient_id} has missing or conflicting labels "
                        f"in {dataset}/{feature}."
                    )
                label_value = str(patient_label_values[0])
                label = class_to_index[label_value]

                crop_refs: list[CropRef] = []
                seen: set[object] = set()
                split_values: list[str] = []
                source_image_column = (
                    "source_img_path"
                    if "source_img_path" in patient_group.columns
                    else "img_path"
                )
                for _source_image_id, image_group in patient_group.groupby(
                    source_image_column, sort=False
                ):
                    split = str(image_group["_split"].iloc[0])
                    split_values.append(split)
                    image_crop_refs: list[CropRef] = []
                    image_path = (
                        str(image_group[source_image_column].iloc[0])
                        if pd.notna(image_group[source_image_column].iloc[0])
                        else str(image_group["img_path"].iloc[0])
                    )
                    if image_path_col is not None:
                        configured_image_path = image_group[image_path_col].iloc[0]
                        if pd.notna(configured_image_path):
                            image_path = str(configured_image_path)
                    for row in image_group.itertuples(index=False):
                        patch_image_name = str(getattr(row, "img_path"))
                        if has_coords:
                            coords0 = _parse_point(getattr(row, "coords0"))
                            coords1 = _parse_point(getattr(row, "coords1"))
                            if config.enforce_crop_size:
                                crop_height = coords1[0] - coords0[0]
                                crop_width = coords1[1] - coords0[1]
                                if (crop_height, crop_width) != config.crop_size:
                                    raise ValueError(
                                        f"Crop {coords0}/{coords1} for "
                                        f"{patch_image_name} "
                                        f"has shape {(crop_height, crop_width)}; "
                                        f"expected {config.crop_size}."
                                    )
                            crop_key: object = (
                                patch_image_name,
                                coords0,
                                coords1,
                            )
                        else:
                            coords0 = (0, 0)
                            coords1 = (0, 0)
                            crop_key = (
                                patch_image_name,
                                getattr(row, "embeddings_file", None),
                                getattr(row, "embedding_idx", None),
                            )
                        if crop_key in seen:
                            continue
                        seen.add(crop_key)

                        embedding_file = (
                            str(getattr(row, "embeddings_file"))
                            if hasattr(row, "embeddings_file")
                            and pd.notna(getattr(row, "embeddings_file"))
                            else None
                        )
                        embedding_idx = (
                            int(getattr(row, "embedding_idx"))
                            if hasattr(row, "embedding_idx")
                            and pd.notna(getattr(row, "embedding_idx"))
                            else None
                        )
                        image_crop_refs.append(
                            CropRef(
                                coords0=coords0,
                                coords1=coords1,
                                embeddings_file=embedding_file,
                                embedding_idx=embedding_idx,
                                image_name=patch_image_name,
                                image_path=image_path,
                                split=split,
                            )
                        )
                    crop_refs.extend(
                        _limit_crop_refs(
                            image_crop_refs,
                            config.max_crops_per_image,
                        )
                    )

                if not crop_refs:
                    continue

                bags.append(
                    BagRecord(
                        sample_id=f"{dataset}:patient:{patient_id}",
                        dataset=dataset,
                        split=split_values[0],
                        image_name=patient_id,
                        image_path=None,
                        patient_id=patient_id,
                        label=label,
                        label_value=label_value,
                        crops=tuple(crop_refs),
                    )
                )

            if not bags:
                continue
            labels = np.asarray([bag.label for bag in bags], dtype=np.int64)
            tasks.append(
                BenchmarkTask(
                    dataset=dataset,
                    feature=feature,
                    class_names=class_names,
                    bags=tuple(bags),
                    labels=labels,
                    patient_ids=tuple(bag.patient_id for bag in bags),
                )
            )
    return tasks


def _collate_embeddings(
    batch: list[dict[str, object]]
) -> dict[str, object]:
    embeddings = [item["embeddings"] for item in batch]
    assert all(isinstance(value, torch.Tensor) for value in embeddings)
    max_len = max(value.shape[0] for value in embeddings)
    embedding_dim = embeddings[0].shape[1]

    padded = torch.zeros(len(batch), max_len, embedding_dim)
    mask = torch.ones(len(batch), max_len, dtype=torch.bool)
    for index, value in enumerate(embeddings):
        length = value.shape[0]
        padded[index, :length] = value
        mask[index, :length] = False

    return {
        "embeddings": padded,
        "mask": mask,
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "sample_ids": [str(item["sample_id"]) for item in batch],
    }


class FrozenBagDataset(Dataset):
    """Load precomputed crop embeddings exactly as the paper ABMIL runner does."""

    _ARRAY_CACHE: dict[str, np.ndarray] = {}

    def __init__(
        self,
        task: BenchmarkTask,
        indices: np.ndarray | None = None,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        cache_size: int = 8,
    ):
        self.task = task
        self.indices = (
            np.arange(len(task.bags), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.mean = mean
        self.std = std
        self.cache_size = max(0, int(cache_size))
        self._bag_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    def __len__(self) -> int:
        return len(self.indices)

    @classmethod
    def _load_array(cls, path: str) -> np.ndarray:
        array = cls._ARRAY_CACHE.get(path)
        if array is None:
            array = np.load(path, mmap_mode="r")
            cls._ARRAY_CACHE[path] = array
        return array

    @staticmethod
    def _reduce(array: np.ndarray) -> np.ndarray:
        if array.ndim == 4:
            return array.mean(axis=(2, 3))
        if array.ndim == 3:
            return array.mean(axis=2)
        if array.ndim != 2:
            return array.reshape(array.shape[0], array.shape[1], -1).mean(axis=-1)
        return array

    def _load_bag(self, bag: BagRecord) -> torch.Tensor:
        chunks: list[np.ndarray] = []
        for crop_ref in bag.crops:
            if crop_ref.embeddings_file is None or crop_ref.embedding_idx is None:
                raise ValueError(
                    f"{bag.sample_id} lacks precomputed embedding metadata. "
                    "Use fine-tuning mode with pixel crops instead."
                )
            array = self._load_array(crop_ref.embeddings_file)
            chunks.append(
                np.asarray(
                    self._reduce(
                        np.asarray(array[int(crop_ref.embedding_idx)])[None, ...]
                    )
                )[0]
            )
        embeddings = np.stack(chunks).astype(np.float32, copy=False)
        if self.mean is not None and self.std is not None:
            embeddings = (embeddings - self.mean[None, :]) / self.std[None, :]
        return torch.from_numpy(embeddings)

    def __getitem__(self, index: int) -> dict[str, object]:
        bag_index = int(self.indices[index])
        bag = self.task.bags[bag_index]
        embeddings = (
            self._bag_cache.pop(bag_index, None)
            if self.cache_size > 0
            else None
        )
        if embeddings is None:
            embeddings = self._load_bag(bag)
        if self.cache_size > 0:
            self._bag_cache[bag_index] = embeddings
            while len(self._bag_cache) > self.cache_size:
                self._bag_cache.popitem(last=False)
        return {
            "embeddings": embeddings,
            "label": bag.label,
            "sample_id": bag.sample_id,
        }

    @classmethod
    def collate(cls, batch: list[dict[str, object]]) -> dict[str, object]:
        return _collate_embeddings(batch)


class TensorBagDataset(Dataset):
    """Bag dataset backed by embeddings already resident in CPU memory."""

    def __init__(
        self,
        task: BenchmarkTask,
        embeddings: tuple[torch.Tensor, ...],
        indices: np.ndarray | None = None,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
    ):
        if len(embeddings) != len(task.bags):
            raise ValueError("One embedding tensor is required for every task bag.")
        self.task = task
        self.embeddings = embeddings
        self.indices = (
            np.arange(len(task.bags), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        bag_index = int(self.indices[index])
        bag = self.task.bags[bag_index]
        embeddings = self.embeddings[bag_index].float()
        if self.mean is not None and self.std is not None:
            embeddings = (embeddings - self.mean[None, :]) / self.std[None, :]
        return {
            "embeddings": embeddings,
            "label": bag.label,
            "sample_id": bag.sample_id,
        }

    @staticmethod
    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        return _collate_embeddings(batch)


def compute_zscore_stats(
    dataset: FrozenBagDataset, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    for index in np.asarray(train_indices, dtype=np.int64):
        rows.append(dataset[int(index)]["embeddings"].numpy())
    if not rows:
        raise ValueError("Cannot compute z-score statistics without embeddings.")
    stacked = np.concatenate(rows, axis=0)
    mean = stacked.mean(axis=0)
    std = np.maximum(stacked.std(axis=0), 1e-6)
    return mean, std


class ImageBagStore:
    """Resolve preprocessed full images through the foundation-model adapter."""

    def __init__(
        self,
        runtime: FoundationRuntime,
        dataset: str,
        data_config_overrides: dict[str, object] | None = None,
    ):
        if data_config_overrides:
            runtime = replace(
                runtime,
                data_config={
                    **runtime.data_config,
                    **data_config_overrides,
                },
            )
        self.runtime = runtime
        self.adapter = runtime.adapter
        self.dataset = dataset
        self.images: dict[str, dict[str, Path]] = {}
        self._index: dict[tuple[str, str], str] = {}
        for split in ("train", "test"):
            split_images = self.adapter.list_images(
                runtime,
                split,
                dataset,
            )
            self.images[split] = split_images
            for image_stem, image_path in split_images.items():
                key = (split, Path(image_stem).stem)
                if key in self._index:
                    raise ValueError(f"Duplicate image stem in {split}: {image_path}")
                self._index[key] = image_stem

    def get(
        self,
        image_name: str,
        split: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = (split, Path(image_name).stem)
        image_stem = self._index.get(key)
        if image_stem is None:
            raise FileNotFoundError(
                f"Image {image_name!r} from the {split} split was not "
                "found by the foundation-model adapter. Available images: "
                f"{sorted(self.images[split])}"
            )
        return self.adapter.load_image(
            self.runtime,
            split,
            self.dataset,
            image_stem,
        )


class ImageBagDataset(Dataset):
    """Crop a preprocessed full image into the bag defined by metadata coords."""

    def __init__(
        self,
        task: BenchmarkTask,
        store: ImageBagStore,
        indices: np.ndarray | None = None,
    ):
        self.task = task
        self.store = store
        self.indices = (
            np.arange(len(task.bags), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        bag = self.task.bags[int(self.indices[index])]
        crops: list[torch.Tensor] = []
        loaded_images: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        channel_ids: torch.Tensor | None = None

        for crop_ref in bag.crops:
            if (
                crop_ref.image_name is None
                or crop_ref.split is None
            ):
                raise ValueError(
                    f"Crop for {bag.sample_id} lacks its source image or split."
                )
            image_key = (crop_ref.split, crop_ref.image_name)
            if image_key not in loaded_images:
                loaded_images[image_key] = self.store.get(
                    crop_ref.image_name,
                    crop_ref.split,
                )
            image, current_channel_ids = loaded_images[image_key]
            if channel_ids is None:
                channel_ids = current_channel_ids
            elif current_channel_ids is None:
                raise ValueError(
                    f"Images in patient bag {bag.sample_id} mix adapters "
                    "with and without channel IDs."
                )
            elif not torch.equal(channel_ids, current_channel_ids):
                raise ValueError(
                    f"Images in patient bag {bag.sample_id} use different marker panels."
                )
            height, width = image.shape[-2:]
            top, left = crop_ref.coords0
            bottom, right = crop_ref.coords1
            if bottom > height or right > width:
                raise ValueError(
                    f"Crop {crop_ref.coords0}/{crop_ref.coords1} exceeds "
                    f"image size {height}x{width} for {bag.sample_id}."
                )
            crops.append(
                tensor_crop(image, top, left, bottom - top, right - left)
            )

        if not crops:
            raise ValueError(f"No crops found for {bag.sample_id}.")
        return {
            "crops": torch.stack(crops),
            "channel_ids": channel_ids,
            "label": bag.label,
            "sample_id": bag.sample_id,
        }

    @staticmethod
    def collate(batch: list[dict[str, object]]) -> dict[str, object]:
        return {
            "bags": [item["crops"] for item in batch],
            "channel_ids": [item["channel_ids"] for item in batch],
            "labels": torch.tensor(
                [item["label"] for item in batch], dtype=torch.long
            ),
            "sample_ids": [item["sample_id"] for item in batch],
        }
