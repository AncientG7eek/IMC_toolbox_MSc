"""Configuration loading for frozen-versus-fine-tuned clinical experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from clinical_benchmark.foundation_models.base import (
    FoundationModelSpec,
)


def _resolve_path(value: str | None, base_dir: Path) -> Path | None:
    if value is None:
        return None
    expanded = os.path.expandvars(str(value))
    if "$" in expanded:
        raise ValueError(
            f"Unresolved environment variable in path: {value}"
        )
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping.")
    return value


def _parse_crop_size(value: object) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError("data.crop_size must be one integer or a two-value sequence.")


@dataclass(frozen=True)
class BenchmarkConfig:
    config_path: Path
    checkpoint: Path | None
    architecture_config: Path | None
    train_meta: Path
    test_meta: Path
    output_dir: Path
    datasets: tuple[str, ...]
    features: tuple[str, ...]
    panel_config: Path | None = None
    tokenizer_config: Path | None = None
    label_column: str = "feature_value"
    patient_column: str = "patient"
    require_patient_grouping: bool = True
    crop_size: tuple[int, int] = (128, 128)
    enforce_crop_size: bool = True
    min_class_fraction: float = 0.05
    device: str = "cuda"
    seed: int = 42
    num_folds: int = 10
    fold_limit: int | None = None
    batch_size: int = 16
    encoder_batch_size: int = 8
    marker_batch_size: int | None = None
    num_epochs: int = 100
    patience: int = 100
    normalization: str = "cv_train"
    frozen_source: str = "precomputed"
    head_type: str = "gated_abmil"
    head_hidden_dim: int = 256
    head_num_heads: int = 8
    head_dropout: float = 0.0
    classifier_hidden_dims: tuple[int, ...] = ()
    logreg_c: float = 1.0
    logreg_max_iter: int = 5000
    logreg_class_weight: str | None = None
    logreg_solver: str = "lbfgs"
    logreg_standardize: bool = True
    head_lr: float = 1e-4
    encoder_lr: float = 1e-5
    weight_decay: float = 1e-4
    freeze_encoder_epochs: int = 1
    precision: str = "fp32"
    encoder_optimizer: str = "adamw"
    gradient_checkpointing: bool = True
    gradient_clip_norm: float = 1.0
    strict_checkpoint: bool = True
    inner_val_fraction: float = 0.0
    max_crops_per_image: int | None = None
    image_data_config: dict[str, Any] = field(default_factory=dict)
    num_workers: int = 0
    embedding_cache_size: int = 8
    comet: dict[str, Any] = field(default_factory=dict)
    embedding_cache: dict[str, Any] = field(default_factory=dict)
    edoctor: dict[str, Any] = field(default_factory=dict)
    edoctor_zero_shot: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    foundation_model: FoundationModelSpec | None = None

    def __post_init__(self) -> None:
        if not self.datasets:
            raise ValueError("At least one dataset must be configured.")
        if not self.features:
            raise ValueError("At least one clinical feature must be configured.")
        if not self.patient_column:
            raise ValueError("data.patient_column cannot be empty.")
        if len(self.crop_size) != 2 or any(
            dimension < 1 for dimension in self.crop_size
        ):
            raise ValueError("data.crop_size must contain two positive integers.")
        if not 0.0 <= self.min_class_fraction <= 1.0:
            raise ValueError("data.min_class_fraction must be in [0, 1].")
        if self.num_folds < 2:
            raise ValueError("experiment.num_folds must be at least 2.")
        if self.fold_limit is not None and not (
            1 <= self.fold_limit <= self.num_folds
        ):
            raise ValueError(
                "experiment.fold_limit must be between 1 and num_folds."
            )
        if self.batch_size < 1:
            raise ValueError("experiment.batch_size must be a positive integer.")
        if self.encoder_batch_size < 1:
            raise ValueError(
                "experiment.encoder_batch_size must be a positive integer."
            )
        if (
            self.marker_batch_size is not None
            and self.marker_batch_size < 1
        ):
            raise ValueError(
                "experiment.marker_batch_size must be positive or null."
            )
        if self.num_workers < 0:
            raise ValueError("experiment.num_workers cannot be negative.")
        if self.num_epochs < 1:
            raise ValueError("experiment.num_epochs must be positive.")
        if self.patience < 1:
            raise ValueError("experiment.patience must be positive.")
        if self.head_hidden_dim < 1:
            raise ValueError("head.hidden_dim must be positive.")
        if self.head_num_heads < 1:
            raise ValueError("head.num_heads must be positive.")
        if not 0.0 <= self.head_dropout <= 1.0:
            raise ValueError("head.dropout must be in [0, 1].")
        if any(dimension < 1 for dimension in self.classifier_hidden_dims):
            raise ValueError("head.classifier_hidden_dims must be positive.")
        if self.logreg_c <= 0:
            raise ValueError("head.logreg_c must be positive.")
        if self.logreg_max_iter < 1:
            raise ValueError("head.logreg_max_iter must be positive.")
        if self.logreg_class_weight not in {None, "balanced"}:
            raise ValueError("head.logreg_class_weight must be null or 'balanced'.")
        if self.logreg_solver not in {"lbfgs", "liblinear", "newton-cg", "saga"}:
            raise ValueError("Unsupported head.logreg_solver.")
        if not 0.0 <= self.inner_val_fraction < 1.0:
            raise ValueError("validation.inner_val_fraction must be in [0, 1).")
        if (
            self.max_crops_per_image is not None
            and self.max_crops_per_image < 1
        ):
            raise ValueError("data.max_crops_per_image must be positive.")
        if self.embedding_cache_size < 0:
            raise ValueError("experiment.embedding_cache_size cannot be negative.")

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkConfig":
        config_path = Path(path).expanduser().resolve()
        yaml = YAML(typ="safe")
        with config_path.open("r") as handle:
            raw = yaml.load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError("Benchmark configuration must be a YAML mapping.")

        paths = _section(raw, "paths")
        data = _section(raw, "data")
        experiment = _section(raw, "experiment")
        head = _section(raw, "head")
        optimization = _section(raw, "optimization")
        validation = _section(raw, "validation")
        comet = _section(raw, "comet")
        embedding_cache = _section(raw, "embedding_cache")
        edoctor = _section(raw, "edoctor")
        edoctor_zero_shot = _section(raw, "edoctor_zero_shot")
        if not edoctor and raw.get("edotor"):
            edoctor = _section(raw, "edotor")
        base_dir = config_path.parent

        required_paths = ("train_meta", "test_meta")
        missing = [key for key in required_paths if not paths.get(key)]
        if missing:
            raise ValueError(f"Missing required path values: {', '.join(missing)}")

        output_value = paths.get("output_dir", "clinical_benchmark/results")
        output_dir = _resolve_path(output_value, base_dir)
        assert output_dir is not None

        datasets = tuple(data.get("datasets") or ())
        features = tuple(data.get("features") or ())
        if not datasets:
            raise ValueError("At least one dataset must be configured.")
        if not features:
            raise ValueError("At least one clinical feature must be configured.")

        normalization = str(data.get("normalization", "cv_train"))
        if normalization not in {"none", "cv_train"}:
            raise ValueError("data.normalization must be 'none' or 'cv_train'.")
        frozen_source = str(data.get("frozen_source", "precomputed"))
        if frozen_source not in {"precomputed", "live"}:
            raise ValueError("data.frozen_source must be 'precomputed' or 'live'.")

        head_type = str(head.get("type", "gated_abmil"))
        if head_type not in {"linear", "gated_abmil", "logistic_regression"}:
            raise ValueError(
                "head.type must be 'linear', 'gated_abmil', or "
                "'logistic_regression'."
            )

        inner_val_fraction = float(validation.get("inner_val_fraction", 0.0))
        if not 0.0 <= inner_val_fraction < 1.0:
            raise ValueError("validation.inner_val_fraction must be in [0, 1).")

        precision = str(optimization.get("precision", "fp32"))
        if precision not in {"auto", "fp16", "bf16", "fp32"}:
            raise ValueError("optimization.precision must be auto, fp16, bf16, or fp32.")
        encoder_optimizer = str(optimization.get("encoder_optimizer", "adamw"))
        if encoder_optimizer not in {"adamw", "sgd"}:
            raise ValueError("optimization.encoder_optimizer must be adamw or sgd.")

        classifier_hidden_dims = tuple(
            int(value) for value in head.get("classifier_hidden_dims", ())
        )

        foundation_raw = _section(raw, "foundation_model")
        adapter = str(foundation_raw.get("adapter", "")).strip()
        checkpoint_value = (
            foundation_raw.get("checkpoint")
            or paths.get("checkpoint")
        )
        architecture_config_value = (
            foundation_raw.get("config")
            or paths.get("architecture_config")
        )
        checkpoint = _resolve_path(checkpoint_value, base_dir)
        architecture_config = _resolve_path(
            architecture_config_value,
            base_dir,
        )
        panel_config_value = (
            paths.get("panel_config")
            or foundation_raw.get("panel_config")
        )
        if panel_config_value is None:
            default_panel = base_dir / "all_panels_config.yaml"
            panel_config_value = str(default_panel) if default_panel.exists() else None
        tokenizer_config_value = (
            paths.get("tokenizer_config")
            or foundation_raw.get("tokenizer_config")
        )
        if tokenizer_config_value is None:
            default_tokenizer = base_dir / "all_markers_tokenizer.yaml"
            tokenizer_config_value = (
                str(default_tokenizer) if default_tokenizer.exists() else None
            )
        panel_config = _resolve_path(panel_config_value, base_dir)
        tokenizer_config = _resolve_path(tokenizer_config_value, base_dir)
        train_meta = _resolve_path(paths["train_meta"], base_dir)
        test_meta = _resolve_path(paths["test_meta"], base_dir)
        assert train_meta and test_meta

        foundation_options = dict(
            foundation_raw.get("options") or {}
        )
        for option_key in ("panel_config", "tokenizer_config"):
            option_value = foundation_options.get(option_key)
            if option_value and not isinstance(option_value, dict):
                foundation_options[option_key] = str(
                    _resolve_path(option_value, base_dir)
                )
        if panel_config is not None:
            foundation_options["panel_config"] = str(panel_config)
        if tokenizer_config is not None:
            foundation_options["tokenizer_config"] = str(tokenizer_config)
        embedding_dim_value = foundation_raw.get("embedding_dim")
        foundation_spec = FoundationModelSpec(
            adapter=adapter,
            checkpoint=checkpoint,
            config=architecture_config,
            embedding_dim=(
                int(embedding_dim_value)
                if embedding_dim_value is not None
                else None
            ),
            options=foundation_options,
        )

        known = {
            "paths",
            "data",
            "foundation_model",
            "experiment",
            "head",
            "optimization",
            "validation",
            "comet",
            "embedding_cache",
            "edoctor",
            "edotor",
            "edoctor_zero_shot",
        }
        extra = {key: value for key, value in raw.items() if key not in known}

        return cls(
            config_path=config_path,
            checkpoint=checkpoint,
            architecture_config=architecture_config,
            panel_config=panel_config,
            tokenizer_config=tokenizer_config,
            train_meta=train_meta,
            test_meta=test_meta,
            output_dir=output_dir,
            datasets=datasets,
            features=features,
            label_column=str(data.get("label_column", "feature_value")),
            patient_column=str(data.get("patient_column", "patient")),
            require_patient_grouping=bool(
                data.get("require_patient_grouping", True)
            ),
            crop_size=_parse_crop_size(data.get("crop_size", (128, 128))),
            enforce_crop_size=bool(data.get("enforce_crop_size", True)),
            min_class_fraction=float(data.get("min_class_fraction", 0.05)),
            device=str(experiment.get("device", "cuda")),
            seed=int(experiment.get("seed", 42)),
            num_folds=int(experiment.get("num_folds", 10)),
            fold_limit=(
                int(experiment["fold_limit"])
                if experiment.get("fold_limit") is not None
                else None
            ),
            batch_size=int(experiment.get("batch_size", 16)),
            encoder_batch_size=int(experiment.get("encoder_batch_size", 8)),
            marker_batch_size=(
                int(experiment["marker_batch_size"])
                if experiment.get("marker_batch_size") is not None
                else None
            ),
            num_epochs=int(experiment.get("num_epochs", 100)),
            patience=int(experiment.get("patience", 100)),
            normalization=normalization,
            frozen_source=frozen_source,
            head_type=head_type,
            head_hidden_dim=int(head.get("hidden_dim", 256)),
            head_num_heads=int(head.get("num_heads", 8)),
            head_dropout=float(head.get("dropout", 0.0)),
            classifier_hidden_dims=classifier_hidden_dims,
            logreg_c=float(head.get("logreg_c", 1.0)),
            logreg_max_iter=int(head.get("logreg_max_iter", 5000)),
            logreg_class_weight=head.get("logreg_class_weight"),
            logreg_solver=str(head.get("logreg_solver", "lbfgs")),
            logreg_standardize=bool(head.get("logreg_standardize", True)),
            head_lr=float(optimization.get("head_lr", 1e-4)),
            encoder_lr=float(optimization.get("encoder_lr", 1e-5)),
            weight_decay=float(optimization.get("weight_decay", 1e-4)),
            freeze_encoder_epochs=int(optimization.get("freeze_encoder_epochs", 1)),
            precision=precision,
            encoder_optimizer=encoder_optimizer,
            gradient_checkpointing=bool(
                optimization.get("gradient_checkpointing", True)
            ),
            gradient_clip_norm=float(optimization.get("gradient_clip_norm", 1.0)),
            strict_checkpoint=bool(
                optimization.get("strict_checkpoint", True)
            ),
            inner_val_fraction=inner_val_fraction,
            max_crops_per_image=(
                int(data["max_crops_per_image"])
                if data.get("max_crops_per_image") is not None
                else None
            ),
            image_data_config=dict(data.get("image_data_config") or {}),
            num_workers=int(experiment.get("num_workers", 0)),
            embedding_cache_size=int(experiment.get("embedding_cache_size", 8)),
            comet=dict(comet),
            embedding_cache=dict(embedding_cache),
            edoctor=dict(edoctor),
            edoctor_zero_shot=dict(edoctor_zero_shot),
            extra=extra,
            foundation_model=foundation_spec,
        )
