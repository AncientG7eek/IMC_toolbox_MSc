"""Clinical taxonomy schema used by EDoctor."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import torch
from ruamel.yaml import YAML


IGNORE_INDEX = -100


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    classes: tuple[str, ...]
    parents: tuple[str, ...] = ()
    allowed_classes: dict[str, tuple[str, ...]] | None = None
    conditional_head: bool = False
    loss_weight: float = 1.0

    @property
    def class_to_index(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.classes)}

    @property
    def allowed_keys(self) -> tuple[str, ...]:
        return tuple(sorted((self.allowed_classes or {}).keys()))

    def combo_key(self, parent_values: Iterable[str]) -> str:
        return "|".join(str(value) for value in parent_values)

    def classes_for_parents(self, parent_values: Iterable[str]) -> tuple[str, ...]:
        if not self.parents:
            return self.classes
        values = tuple(str(value) for value in parent_values)
        key = self.combo_key(values)
        if self.allowed_classes is None:
            return self.classes
        return self.allowed_classes.get(key, ())

    def allowed_mask(self, parent_values: Iterable[str]) -> torch.Tensor:
        mask = torch.zeros(len(self.classes), dtype=torch.bool)
        indexes = self.class_to_index
        for name in self.classes_for_parents(parent_values):
            mask[indexes[name]] = True
        return mask


class EdoctorSchema:
    """Directed acyclic feature graph with explicit valid child classes."""

    def __init__(self, features: dict[str, FeatureSpec]):
        if not features:
            raise ValueError("EDoctor schema must contain at least one feature.")
        self.features = features
        self.feature_names = tuple(features)
        self._validate()
        self.order = self._topological_order()
        self.class_maps = {
            name: spec.class_to_index for name, spec in self.features.items()
        }
        self.inverse_class_maps = {
            name: {index: value for value, index in mapping.items()}
            for name, mapping in self.class_maps.items()
        }

    @classmethod
    def load(cls, path: str | Path) -> "EdoctorSchema":
        yaml = YAML(typ="safe")
        with Path(path).expanduser().open("r") as handle:
            raw = yaml.load(handle) or {}
        if not isinstance(raw, dict) or "features" not in raw:
            raise ValueError("EDoctor schema YAML must contain a 'features' mapping.")
        return cls.from_dict(raw["features"])

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EdoctorSchema":
        features: dict[str, FeatureSpec] = {}
        for name, values in raw.items():
            if not isinstance(values, dict) or not values.get("classes"):
                raise ValueError(f"Feature {name!r} must define a non-empty classes list.")
            classes = tuple(str(value) for value in values["classes"])
            if len(set(classes)) != len(classes):
                raise ValueError(f"Feature {name!r} contains duplicate classes.")
            allowed = values.get("allowed_classes")
            if allowed is not None:
                allowed = {
                    str(parent): tuple(str(value) for value in child_classes)
                    for parent, child_classes in allowed.items()
                }
            features[name] = FeatureSpec(
                name=name,
                classes=classes,
                parents=tuple(str(parent) for parent in values.get("parents", ())),
                allowed_classes=allowed,
                conditional_head=bool(values.get("conditional_head", False)),
                loss_weight=float(values.get("loss_weight", 1.0)),
            )
        return cls(features)

    def _validate(self) -> None:
        for name, spec in self.features.items():
            class_index = spec.class_to_index
            for parent in spec.parents:
                if parent not in self.features:
                    raise ValueError(f"{name!r} refers to unknown parent {parent!r}.")
                if parent == name:
                    raise ValueError(f"Feature {name!r} cannot be its own parent.")
            if spec.conditional_head and not spec.parents:
                raise ValueError(
                    f"Root feature {name!r} cannot use conditional_head=True."
                )
            for key, child_classes in (spec.allowed_classes or {}).items():
                values = key.split("|")
                if len(spec.parents) == 1:
                    values = [key]
                if len(values) != len(spec.parents):
                    raise ValueError(
                        f"Allowed key {key!r} for {name!r} must contain "
                        f"{len(spec.parents)} values separated by '|'."
                    )
                for parent, value in zip(spec.parents, values):
                    if value not in self.features[parent].class_to_index:
                        raise ValueError(
                            f"Unknown parent value {value!r} for {parent!r}."
                        )
                unknown = set(child_classes) - set(class_index)
                if unknown:
                    raise ValueError(
                        f"Allowed child classes for {name!r}/{key!r} are undefined: "
                        f"{sorted(unknown)}"
                    )

    def _topological_order(self) -> tuple[str, ...]:
        resolved: list[str] = []
        remaining = set(self.features)
        while remaining:
            ready = sorted(
                name
                for name in remaining
                if all(parent in resolved for parent in self.features[name].parents)
            )
            if not ready:
                raise ValueError("EDoctor feature graph contains a cycle.")
            resolved.extend(ready)
            remaining.difference_update(ready)
        return tuple(resolved)

    @property
    def roots(self) -> tuple[str, ...]:
        return tuple(name for name in self.order if not self.features[name].parents)

    def parent_indexes(
        self,
        name: str,
        labels: dict[str, torch.Tensor],
        fallback: dict[str, torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        spec = self.features[name]
        if not spec.parents:
            return [], torch.ones_like(next(iter(labels.values())), dtype=torch.bool)
        parent_indexes: list[torch.Tensor] = []
        valid: torch.Tensor | None = None
        for parent in spec.parents:
            parent_values = labels.get(parent)
            if parent_values is None and fallback is not None:
                parent_values = fallback.get(parent)
            if parent_values is None:
                raise ValueError(f"Missing parent prediction for {name!r}: {parent!r}.")
            parent_indexes.append(parent_values)
            current_valid = parent_values != IGNORE_INDEX
            valid = current_valid if valid is None else valid & current_valid
        assert valid is not None
        return parent_indexes, valid

    def conditional_keys(self, name: str) -> tuple[str, ...]:
        spec = self.features[name]
        if spec.allowed_classes is not None:
            return tuple(sorted(spec.allowed_classes))
        if not spec.parents:
            return ()
        return tuple(
            spec.combo_key(values)
            for values in product(
                *(self.features[parent].classes for parent in spec.parents)
            )
        )

    def mask_from_indexes(
        self,
        name: str,
        parent_indexes: list[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, list[str]]:
        spec = self.features[name]
        if not spec.parents:
            all_mask = torch.ones(
                batch_size, len(spec.classes), dtype=torch.bool, device=device
            )
            return all_mask, ["__root__"] * batch_size

        # Parent values vary by sample, so build the mask row by row.
        rows: list[torch.Tensor] = []
        keys: list[str] = []
        for row in range(batch_size):
            values = []
            row_valid = True
            for parent, parent_index in zip(spec.parents, parent_indexes):
                index = int(parent_index[row].item())
                if index == IGNORE_INDEX:
                    row_valid = False
                    values.append("")
                else:
                    values.append(self.inverse_class_maps[parent][index])
            if row_valid:
                rows.append(spec.allowed_mask(values).to(device))
                keys.append(spec.combo_key(values))
            else:
                rows.append(
                    torch.zeros(len(spec.classes), dtype=torch.bool, device=device)
                )
                keys.append("__missing__")
        return torch.stack(rows), keys

    def decode_labels(
        self,
        feature: str,
        indexes: torch.Tensor,
    ) -> list[str | None]:
        inverse = self.inverse_class_maps[feature]
        return [
            None if int(index.item()) == IGNORE_INDEX else inverse[int(index.item())]
            for index in indexes
        ]
