"""Frozen and fine-tuned foundation-model training engine for EDoctor."""

from __future__ import annotations

import copy
import gc
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.engine import (
    _amp_context,
    _amp_dtype,
    _append_log,
    _cpu_state_dict,
    _encode_crops,
    load_encoder,
    resolve_device,
    set_seed,
)
from clinical_benchmark.embedding_cache import EmbeddingCache
from clinical_benchmark.data import FrozenBagDataset
from clinical_benchmark.foundation_models.base import (
    EncoderHandle,
    FoundationRuntime,
)
from clinical_benchmark.metrics import classification_loss, targets_for_loss
from clinical_benchmark.runtime import load_runtime_config

from .head import (
    EdoctorMILHead,
    GatedABMILMILHead,
    GatedABMILMultiTaskHead,
)
from .losses import edoctor_loss
from .probabilities import save_probability_archive
from .profiles import (
    EdoctorEmbeddingDataset,
    EdoctorImageDataset,
    EdoctorProfiles,
    collate_targets,
    load_profiles,
)
from .schema import EdoctorSchema, IGNORE_INDEX


def _resolve_path(value: str | None, base: Path) -> Path:
    if not value:
        raise ValueError("EDoctor schema path is required in the 'edoctor' section.")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _build_head(
    schema: EdoctorSchema,
    embedding_dim: int,
    settings: dict[str, Any],
) -> torch.nn.Module:
    head_type = str(settings.get("head_type", "edoctor"))
    if head_type == "gated_abmil":
        return GatedABMILMILHead(
            schema=schema,
            embedding_dim=embedding_dim,
            hidden_dim=int(settings.get("abmil_hidden_dim", 256)),
            num_heads=int(settings.get("abmil_heads", 8)),
            dropout=float(settings.get("dropout", 0.0)),
        )
    if head_type == "gated_abmil_multitask":
        return GatedABMILMultiTaskHead(
            schema=schema,
            embedding_dim=embedding_dim,
            hidden_dim=int(settings.get("abmil_hidden_dim", 256)),
            num_heads=int(settings.get("abmil_heads", 8)),
        )
    if head_type != "edoctor":
        raise ValueError(f"Unsupported EDoctor head type: {head_type}")
    return EdoctorMILHead(
        schema=schema,
        embedding_dim=embedding_dim,
        attention_hidden_dim=int(settings.get("attention_hidden_dim", 128)),
        attention_heads=int(settings.get("attention_heads", 4)),
        context_dim=int(settings.get("context_dim", 64)),
        hidden_dim=int(settings.get("hidden_dim", 256)),
        dropout=float(settings.get("dropout", 0.0)),
    )


def _known_parent_indices(
    targets: dict[str, torch.Tensor],
    schema: EdoctorSchema,
    known_parents: tuple[str, ...],
) -> dict[str, torch.Tensor] | None:
    if not known_parents:
        return None
    indexes = {}
    for name in known_parents:
        if name not in schema.features:
            raise ValueError(f"Unknown known-parent feature: {name!r}")
        if name not in targets:
            raise ValueError(f"Known-parent label is missing: {name!r}")
        value = targets[name]
        if torch.any(value == IGNORE_INDEX):
            raise ValueError(f"Known-parent label contains missing values: {name!r}")
        indexes[name] = value
    return indexes


def _feature_loss_weights(known_parents: tuple[str, ...]) -> dict[str, float]:
    return {name: 0.0 for name in known_parents}


def _move_targets(
    targets: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in targets.items()}


@torch.no_grad()
def _load_precomputed_profile_embeddings(
    profiles: EdoctorProfiles,
    log,
) -> tuple[torch.Tensor, ...]:
    arrays: dict[str, np.ndarray] = {}
    embeddings: list[torch.Tensor] = []
    for profile in profiles.profiles:
        chunks = []
        for crop in profile.crops:
            if crop.embeddings_file is None or crop.embedding_idx is None:
                raise ValueError(
                    f"Profile {profile.sample_id} lacks precomputed embedding references."
                )
            array = arrays.get(crop.embeddings_file)
            if array is None:
                array = np.load(crop.embeddings_file, mmap_mode="r")
                arrays[crop.embeddings_file] = array
            reduced = FrozenBagDataset._reduce(
                np.asarray(array[int(crop.embedding_idx)])[None, ...]
            )[0]
            chunks.append(np.asarray(reduced, dtype=np.float32))
        embeddings.append(torch.from_numpy(np.stack(chunks)))
    log(f"Loaded precomputed 603 embeddings for {len(embeddings)} EDoctor profiles")
    return tuple(embeddings)


def _split_fit_monitor(
    profiles: EdoctorProfiles,
    train_indices: np.ndarray,
    primary_feature: str,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if fraction <= 0:
        return train_indices, None
    labels = np.asarray(
        [
            profiles.profiles[int(index)].labels.get(primary_feature, IGNORE_INDEX)
            for index in train_indices
        ]
    )
    valid = labels != IGNORE_INDEX
    counts = pd.Series(labels[valid]).value_counts()
    stratify = labels if not counts.empty and counts.min() >= 2 else None
    fit, monitor = train_test_split(
        train_indices,
        test_size=fraction,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return fit, monitor


@torch.no_grad()
def _extract_profile_embeddings(
    encoder: EncoderHandle,
    profiles: EdoctorProfiles,
    runtime: FoundationRuntime,
    config: BenchmarkConfig,
    device: torch.device,
    log,
    cache: EmbeddingCache,
) -> tuple[torch.Tensor, ...]:
    encoder.model.eval()
    by_id: dict[str, torch.Tensor] = {}
    for dataset_name in sorted({profile.dataset for profile in profiles.profiles}):
        subset = EdoctorProfiles(
            tuple(
                profile
                for profile in profiles.profiles
                if profile.dataset == dataset_name
            ),
            profiles.schema,
        )
        sample_ids = [profile.sample_id for profile in subset.profiles]
        payload = {
            "schema_version": 2,
            "kind": "edoctor_crop_embeddings",
            "dataset": dataset_name,
            "adapter": runtime.adapter.name,
            "adapter_key": runtime.adapter.cache_key(runtime),
            "model_spec": {
                "adapter": runtime.spec.adapter,
                "checkpoint": str(runtime.spec.checkpoint or ""),
                "config": str(runtime.spec.config or ""),
                "embedding_dim": runtime.spec.embedding_dim,
                "options": runtime.spec.options,
            },
            "tokenizer_config": runtime.tokenizer_config,
            "panel_config": runtime.panel_config,
            "data_config": runtime.data_config,
            "profiles": sorted(
                (
                    profile.sample_id,
                    profile.split,
                    profile.img_path,
                    tuple(
                        (
                            crop.coords0,
                            crop.coords1,
                            crop.embeddings_file,
                            crop.embedding_idx,
                        )
                        for crop in profile.crops
                    ),
                )
                for profile in subset.profiles
            ),
        }
        cache_key = cache.key_from_payload(payload)
        cached = cache.load(cache_key, sample_ids)
        if cached is not None:
            by_id.update(zip(sample_ids, cached))
            continue

        dataset = EdoctorImageDataset(subset, runtime)
        loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=dataset.collate,
            multiprocessing_context="spawn" if config.num_workers > 0 else None,
            persistent_workers=config.num_workers > 0,
            prefetch_factor=2 if config.num_workers > 0 else None,
        )
        embeddings: list[torch.Tensor] = []
        for batch in tqdm(
            loader,
            desc=f"EDoctor frozen embeddings {dataset_name}",
            unit="batch",
        ):
            bags = [bag.to(device, dtype=torch.float32) for bag in batch["bags"]]
            channels = [
                value.to(device) if value is not None else None
                for value in batch["channel_ids"]
            ]
            for bag_embeddings, channel_ids in zip(bags, channels):
                embeddings.append(
                    _encode_crops(
                        encoder,
                        bag_embeddings,
                        channel_ids,
                        chunk_size=config.encoder_batch_size,
                    ).cpu()
                )
        cache.save(cache_key, sample_ids, tuple(embeddings))
        by_id.update(zip(sample_ids, embeddings))
        log(f"Computed EDoctor embeddings for {dataset_name}: {len(embeddings)}")

    return tuple(by_id[profile.sample_id] for profile in profiles.profiles)


def _evaluate_heads(
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    schema: EdoctorSchema,
    teacher_forcing: bool,
    known_parents: tuple[str, ...] = (),
) -> tuple[float, list[dict[str, Any]]]:
    head.eval()
    losses = []
    records = []
    with torch.no_grad():
        for batch in loader:
            embeddings = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            targets = _move_targets(
                collate_targets(batch["labels"], schema), device
            )
            parent_indices = _known_parent_indices(
                targets,
                schema,
                known_parents,
            )
            with _amp_context(device, "fp32"):
                supervised = head(
                    embeddings,
                    mask=mask,
                    targets=targets,
                    teacher_forcing=True,
                    parent_indices=parent_indices,
                )
                loss, _details = edoctor_loss(
                    supervised,
                    targets,
                    schema,
                    feature_weights=_feature_loss_weights(known_parents),
                )
                outputs = (
                    supervised
                    if teacher_forcing
                    else head(
                        embeddings,
                        mask=mask,
                        teacher_forcing=False,
                        parent_indices=parent_indices,
                    )
                )
            losses.append(float(loss.item()))
            for row, sample_id in enumerate(batch["sample_ids"]):
                joint_log_probability = 0.0
                record = {"sample_id": sample_id}
                for feature in schema.feature_names:
                    actual = int(targets[feature][row].item())
                    predicted = int(outputs["predictions"][feature][row].item())
                    probability = float(
                        outputs["probabilities"][feature][row, predicted].item()
                    )
                    record[f"actual_{feature}"] = (
                        schema.inverse_class_maps[feature].get(actual)
                    )
                    record[f"predicted_{feature}"] = schema.inverse_class_maps[
                        feature
                    ].get(predicted)
                    record[f"probability_{feature}"] = probability
                    record[f"__probabilities_{feature}"] = (
                        outputs["probabilities"][feature][row].cpu().tolist()
                    )
                    joint_log_probability += float(np.log(max(probability, 1e-12)))
                record["joint_log_probability"] = joint_log_probability
                records.append(record)
    return float(np.mean(losses)), records


def _evaluate_images(
    encoder: EncoderHandle,
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    schema: EdoctorSchema,
    known_parents: tuple[str, ...] = (),
) -> tuple[float, list[dict[str, Any]]]:
    encoder.model.eval()
    head.eval()
    losses = []
    records = []
    with torch.no_grad():
        for batch in loader:
            targets = _move_targets(
                collate_targets(batch["labels"], schema), device
            )
            for row, (bag, channel_ids) in enumerate(
                zip(batch["bags"], batch["channel_ids"])
            ):
                encoded = _encode_crops(
                    encoder,
                    bag.to(device, dtype=torch.float32),
                    (
                        (
                            channel_ids.to(device)
                            if channel_ids is not None
                            else None
                        )
                        if channel_ids is not None
                        else None
                    ),
                    chunk_size=8,
                )
                row_targets = {
                    feature: value[row : row + 1]
                    for feature, value in targets.items()
                }
                parent_indices = _known_parent_indices(
                    row_targets,
                    schema,
                    known_parents,
                )
                outputs = head(
                    encoded.unsqueeze(0),
                    targets=row_targets,
                    teacher_forcing=True,
                    parent_indices=parent_indices,
                )
                loss, _details = edoctor_loss(
                    outputs,
                    row_targets,
                    schema,
                    feature_weights=_feature_loss_weights(known_parents),
                )
                losses.append(float(loss.item()))
                inference = head(
                    encoded.unsqueeze(0),
                    teacher_forcing=False,
                    parent_indices=parent_indices,
                )
                joint_log_probability = 0.0
                record = {"sample_id": batch["sample_ids"][row]}
                for feature in schema.feature_names:
                    actual = int(row_targets[feature][0].item())
                    predicted = int(inference["predictions"][feature][0].item())
                    record[f"actual_{feature}"] = schema.inverse_class_maps[
                        feature
                    ].get(actual)
                    record[f"predicted_{feature}"] = schema.inverse_class_maps[
                        feature
                    ].get(predicted)
                    probability = float(
                        inference["probabilities"][feature][0, predicted].item()
                    )
                    record[f"probability_{feature}"] = probability
                    record[f"__probabilities_{feature}"] = (
                        inference["probabilities"][feature][0].cpu().tolist()
                    )
                    joint_log_probability += float(np.log(max(probability, 1e-12)))
                record["joint_log_probability"] = joint_log_probability
                records.append(record)
    return float(np.mean(losses)), records


def _train_frozen(
    profiles: EdoctorProfiles,
    embeddings: tuple[torch.Tensor, ...],
    schema: EdoctorSchema,
    config: BenchmarkConfig,
    device: torch.device,
    settings: dict[str, Any],
    external_loader: DataLoader | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    oof_records: list[dict[str, Any]] = []
    external_records: list[dict[str, Any]] = []
    primary = str(settings.get("primary_feature", schema.roots[0]))
    known_parents = tuple(str(value) for value in settings.get("known_parents", ()))
    embedding_dim = int(embeddings[0].shape[1])

    for fold, (outer_train, outer_eval) in enumerate(
        profiles.folds(
            config.num_folds,
            config.seed,
            primary,
            align_by_dataset=bool(
                settings.get("align_folds_by_dataset", False)
            ),
        )
    ):
        set_seed(config.seed + fold)
        fit_idx, monitor_idx = _split_fit_monitor(
            profiles,
            outer_train,
            primary,
            config.inner_val_fraction,
            config.seed,
        )
        monitor_idx = outer_eval if monitor_idx is None else monitor_idx
        fit_dataset = EdoctorEmbeddingDataset(profiles, embeddings, fit_idx)
        monitor_dataset = EdoctorEmbeddingDataset(profiles, embeddings, monitor_idx)
        eval_dataset = EdoctorEmbeddingDataset(profiles, embeddings, outer_eval)
        kwargs = {
            "batch_size": config.batch_size,
            "num_workers": 0,
            "collate_fn": EdoctorEmbeddingDataset.collate,
        }
        fit_loader = DataLoader(fit_dataset, shuffle=True, **kwargs)
        monitor_loader = DataLoader(monitor_dataset, shuffle=False, **kwargs)
        eval_loader = DataLoader(eval_dataset, shuffle=False, **kwargs)

        head = _build_head(schema, embedding_dim, settings).to(device)
        optimizer = torch.optim.Adam(
            head.parameters(), lr=config.head_lr
        )
        best_loss = float("inf")
        best_state = copy.deepcopy(head.state_dict())
        best_epoch = -1
        patience = 0
        for epoch in range(config.num_epochs):
            head.train()
            train_losses = []
            for batch in fit_loader:
                embeddings_batch = batch["embeddings"].to(device)
                mask = batch["mask"].to(device)
                targets = _move_targets(
                    collate_targets(batch["labels"], schema), device
                )
                parent_indices = _known_parent_indices(
                    targets,
                    schema,
                    known_parents,
                )
                optimizer.zero_grad(set_to_none=True)
                outputs = head(
                    embeddings_batch,
                    mask=mask,
                    targets=targets,
                    teacher_forcing=True,
                    parent_indices=parent_indices,
                )
                loss, _details = edoctor_loss(
                    outputs,
                    targets,
                    schema,
                    feature_weights=_feature_loss_weights(known_parents),
                )
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            monitor_loss, _ = _evaluate_heads(
                head,
                monitor_loader,
                device,
                schema,
                teacher_forcing=True,
                known_parents=known_parents,
            )
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_state = copy.deepcopy(head.state_dict())
                best_epoch = epoch
                patience = 0
            else:
                patience += 1
                if patience >= config.patience:
                    break

        head.load_state_dict(best_state)
        eval_loss, records = _evaluate_heads(
            head,
            eval_loader,
            device,
            schema,
            teacher_forcing=False,
            known_parents=known_parents,
        )
        for record in records:
            record["fold"] = fold
            oof_records.append(record)
        if external_loader is not None:
            _external_loss, external = _evaluate_heads(
                head,
                external_loader,
                device,
                schema,
                teacher_forcing=False,
                known_parents=known_parents,
            )
            for record in external:
                record["fold"] = fold
                record["training_fold"] = fold
                external_records.append(record)
        fold_rows.append(
            {
                "fold": fold,
                "n_train": len(fit_idx),
                "n_eval": len(outer_eval),
                "loss": eval_loss,
                "best_epoch": best_epoch,
            }
        )
    return fold_rows, oof_records, external_records


def _train_finetuned(
    profiles: EdoctorProfiles,
    schema: EdoctorSchema,
    config: BenchmarkConfig,
    runtime: Any,
    device: torch.device,
    settings: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    oof_records: list[dict[str, Any]] = []
    primary = str(settings.get("primary_feature", schema.roots[0]))
    known_parents = tuple(str(value) for value in settings.get("known_parents", ()))
    base_dataset = EdoctorImageDataset(profiles, runtime)
    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "collate_fn": base_dataset.collate,
        "multiprocessing_context": "spawn" if config.num_workers > 0 else None,
        "persistent_workers": config.num_workers > 0,
        "prefetch_factor": 2 if config.num_workers > 0 else None,
    }

    for fold, (outer_train, outer_eval) in enumerate(
        profiles.folds(
            config.num_folds,
            config.seed,
            primary,
            align_by_dataset=bool(
                settings.get("align_folds_by_dataset", False)
            ),
        )
    ):
        set_seed(config.seed + fold)
        fit_idx, monitor_idx = _split_fit_monitor(
            profiles,
            outer_train,
            primary,
            config.inner_val_fraction,
            config.seed,
        )
        monitor_idx = outer_eval if monitor_idx is None else monitor_idx
        fit_loader = DataLoader(
            Subset(base_dataset, fit_idx.tolist()), shuffle=True, **loader_kwargs
        )
        monitor_loader = DataLoader(
            Subset(base_dataset, monitor_idx.tolist()), shuffle=False, **loader_kwargs
        )
        eval_loader = DataLoader(
            Subset(base_dataset, outer_eval.tolist()), shuffle=False, **loader_kwargs
        )

        encoder = load_encoder(config, runtime, device)
        head = _build_head(
            schema,
            int(encoder.embedding_dim),
            settings,
        ).to(device)
        encoder_frozen = config.freeze_encoder_epochs > 0
        for parameter in encoder.model.parameters():
            parameter.requires_grad = not encoder_frozen
        head_optimizer = torch.optim.Adam(head.parameters(), lr=config.head_lr)
        encoder_optimizer = (
            torch.optim.SGD(
                encoder.model.parameters(),
                lr=config.encoder_lr,
                momentum=0.9,
                weight_decay=config.weight_decay,
            )
            if config.encoder_optimizer == "sgd"
            else torch.optim.AdamW(
                encoder.model.parameters(),
                lr=config.encoder_lr,
                weight_decay=config.weight_decay,
            )
        )
        optimizers = [head_optimizer, encoder_optimizer]
        amp_dtype = _amp_dtype(device, config.precision)
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=device.type == "cuda" and amp_dtype == torch.float16,
        )
        best_loss = float("inf")
        best_state = {
            "encoder": _cpu_state_dict(encoder.model),
            "head": copy.deepcopy(head.state_dict()),
        }
        best_epoch = -1
        patience = 0

        for epoch in range(config.num_epochs):
            if encoder_frozen and epoch >= config.freeze_encoder_epochs:
                encoder_frozen = False
                for parameter in encoder.model.parameters():
                    parameter.requires_grad = True
            encoder.model.train(mode=not encoder_frozen)
            head.train()
            train_losses = []
            for batch in fit_loader:
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                targets = _move_targets(
                    collate_targets(batch["labels"], schema), device
                )
                n_bags = len(batch["bags"])
                batch_loss = 0.0
                for row, (bag, channel_ids) in enumerate(
                    zip(batch["bags"], batch["channel_ids"])
                ):
                    row_targets = {
                        feature: value[row : row + 1]
                        for feature, value in targets.items()
                    }
                    parent_indices = _known_parent_indices(
                        row_targets,
                        schema,
                        known_parents,
                    )
                    with _amp_context(device, config.precision):
                        if encoder_frozen:
                            with torch.no_grad():
                                encoded = _encode_crops(
                                    encoder,
                                    bag.to(device, dtype=torch.float32),
                                    (
                                        channel_ids.to(device)
                                        if channel_ids is not None
                                        else None
                                    ),
                                    chunk_size=config.encoder_batch_size,
                                )
                        else:
                            encoded = _encode_crops(
                                encoder,
                                bag.to(device, dtype=torch.float32),
                                (
                                    channel_ids.to(device)
                                    if channel_ids is not None
                                    else None
                                ),
                                chunk_size=config.encoder_batch_size,
                            )
                        outputs = head(
                            encoded.unsqueeze(0),
                            targets=row_targets,
                            teacher_forcing=True,
                            parent_indices=parent_indices,
                        )
                        loss, _details = edoctor_loss(
                            outputs,
                            row_targets,
                            schema,
                            feature_weights=_feature_loss_weights(
                                known_parents
                            ),
                        )
                    scaler.scale(loss / n_bags).backward()
                    batch_loss += float(loss.item()) / n_bags
                for optimizer in optimizers:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    itertools.chain(
                        encoder.model.parameters(),
                        head.parameters(),
                    ),
                    config.gradient_clip_norm,
                )
                for optimizer in optimizers:
                    scaler.step(optimizer)
                scaler.update()
                train_losses.append(batch_loss)

            monitor_loss, _ = _evaluate_images(
                encoder,
                head,
                monitor_loader,
                device,
                schema,
                known_parents=known_parents,
            )
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_state = {
                    "encoder": _cpu_state_dict(encoder.model),
                    "head": copy.deepcopy(head.state_dict()),
                }
                best_epoch = epoch
                patience = 0
            else:
                patience += 1
                if patience >= config.patience:
                    break

        encoder.model.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])
        eval_loss, records = _evaluate_images(
            encoder,
            head,
            eval_loader,
            device,
            schema,
            known_parents=known_parents,
        )
        for record in records:
            record["fold"] = fold
            oof_records.append(record)
        fold_rows.append(
            {
                "fold": fold,
                "n_train": len(fit_idx),
                "n_eval": len(outer_eval),
                "loss": eval_loss,
                "best_epoch": best_epoch,
            }
        )
        del encoder, head, optimizers
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return fold_rows, oof_records


def _metrics_from_oof(
    records: list[dict[str, Any]],
    schema: EdoctorSchema,
) -> pd.DataFrame:
    from sklearn.metrics import accuracy_score, f1_score

    frame = pd.DataFrame(records)
    rows = []
    for feature in schema.feature_names:
        spec = schema.features[feature]
        actual = frame[f"actual_{feature}"]
        predicted = frame[f"predicted_{feature}"]
        valid = actual.notna() & predicted.notna()
        if not valid.any():
            continue
        rows.append(
            {
                "feature": feature,
                "scope": "overall",
                "parent_values": "",
                "n": int(valid.sum()),
                "accuracy": float(
                    accuracy_score(actual[valid], predicted[valid])
                ),
                "macro_f1": float(
                    f1_score(
                        actual[valid],
                        predicted[valid],
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
        if spec.parents:
            parent_values = frame[
                [f"actual_{parent}" for parent in spec.parents]
            ]
            parent_valid = parent_values.notna().all(axis=1)
            grouped = parent_values[parent_valid].groupby(
                list(parent_values.columns), dropna=True
            )
            for values, group in grouped:
                if not isinstance(values, tuple):
                    values = (values,)
                group_mask = pd.Series(False, index=frame.index)
                group_mask.loc[group.index] = True
                mask = valid & group_mask
                if not mask.any():
                    continue
                rows.append(
                    {
                        "feature": feature,
                        "scope": "conditional",
                        "parent_values": "|".join(map(str, values)),
                        "n": int(mask.sum()),
                        "accuracy": float(
                            accuracy_score(actual[mask], predicted[mask])
                        ),
                        "macro_f1": float(
                            f1_score(
                                actual[mask],
                                predicted[mask],
                                average="macro",
                                zero_division=0,
                            )
                        ),
                    }
                )

    complete = pd.Series(True, index=frame.index)
    for feature in schema.feature_names:
        complete &= frame[f"actual_{feature}"].notna()
        complete &= frame[f"predicted_{feature}"].notna()
    if complete.any():
        exact = np.ones(int(complete.sum()), dtype=bool)
        for feature in schema.feature_names:
            exact &= (
                frame.loc[complete, f"actual_{feature}"].to_numpy()
                == frame.loc[complete, f"predicted_{feature}"].to_numpy()
            )
        rows.append(
            {
                "feature": "__complete_path__",
                "scope": "overall",
                "parent_values": "",
                "n": int(complete.sum()),
                "accuracy": float(exact.mean()),
                "macro_f1": float("nan"),
            }
        )
    rows.append(
        {
            "feature": "__joint_log_probability__",
            "scope": "overall",
            "parent_values": "",
            "n": len(frame),
            "accuracy": float(frame["joint_log_probability"].mean()),
            "macro_f1": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def _registry_fold_metrics(
    records: list[dict[str, Any]],
    schema: EdoctorSchema,
    target_feature: str,
    dataset_name: str,
    head_name: str,
    mode: str,
) -> pd.DataFrame:
    """Convert EDoctor OOF predictions to the neural registry schema."""

    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        roc_auc_score,
    )

    frame = pd.DataFrame(records)
    classes = schema.features[target_feature].classes
    class_to_index = {name: index for index, name in enumerate(classes)}
    rows = []
    for fold, group in frame.groupby("fold", sort=True):
        valid = (
            group[f"actual_{target_feature}"].notna()
            & group[f"predicted_{target_feature}"].notna()
        )
        if not valid.any():
            continue
        actual_names = group.loc[valid, f"actual_{target_feature}"].astype(str)
        predicted_names = group.loc[
            valid, f"predicted_{target_feature}"
        ].astype(str)
        actual = actual_names.map(class_to_index)
        predicted = predicted_names.map(class_to_index)
        probabilities = np.asarray(
            group.loc[valid, f"__probabilities_{target_feature}"].tolist(),
            dtype=float,
        )
        metric_row = {
            "mode": mode,
            "head": head_name,
            "dataset": dataset_name,
            "feature": target_feature,
            "fold": int(fold),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(
                f1_score(
                    actual,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "auc": float("nan"),
            "average_precision": float("nan"),
        }
        try:
            if len(classes) == 2:
                metric_row["auc"] = float(
                    roc_auc_score(actual, probabilities[:, 1])
                )
                metric_row["average_precision"] = float(
                    average_precision_score(actual, probabilities[:, 1])
                )
            else:
                metric_row["auc"] = float(
                    roc_auc_score(
                        actual,
                        probabilities,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                metric_row["average_precision"] = float(
                    average_precision_score(
                        np.eye(len(classes))[actual],
                        probabilities,
                        average="macro",
                    )
                )
        except ValueError:
            pass
        rows.append(metric_row)
    return pd.DataFrame(rows)


def run_edoctor(
    config: BenchmarkConfig,
    mode: str = "both",
) -> None:
    settings = dict(config.edoctor)
    if not settings:
        raise ValueError("No 'edoctor' configuration section found.")
    schema_path = _resolve_path(settings.get("schema"), config.config_path.parent)
    schema = EdoctorSchema.load(schema_path)
    profiles = load_profiles(config, schema)
    primary = str(settings.get("primary_feature", schema.roots[0]))
    experiment_name = str(settings.get("experiment_name", "edoctor"))
    output_dir = config.output_dir / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    run_log = output_dir / "run.log"
    _append_log(
        run_log,
        f"=== EDOCTOR START mode={mode} profiles={len(profiles)} ===",
    )
    device = resolve_device(config.device)
    set_seed(config.seed)
    use_precomputed = config.frozen_source == "precomputed"
    runtime = (
        None
        if mode == "frozen" and use_precomputed
        else load_runtime_config(config)
    )
    embedding_cache = (
        EmbeddingCache(
            config.embedding_cache,
            logger=lambda message: _append_log(run_log, message),
        )
        if not use_precomputed
        else None
    )
    target_feature = str(settings.get("target_feature", settings.get("primary_feature", schema.roots[0])))
    if target_feature not in schema.features:
        raise ValueError(f"Unknown EDoctor target feature: {target_feature}")
    dataset_name = str(
        settings.get(
            "registry_dataset",
            config.datasets[0] if len(config.datasets) == 1 else "all",
        )
    )
    head_name = str(settings.get("head", "edoctor"))

    frozen_metrics = None
    finetuned_metrics = None
    if mode in {"frozen", "both"}:
        mode_dir = output_dir / "frozen"
        mode_dir.mkdir(parents=True, exist_ok=True)
        if use_precomputed:
            embeddings = _load_precomputed_profile_embeddings(
                profiles,
                lambda message: _append_log(run_log, message),
            )
        else:
            assert runtime is not None and embedding_cache is not None
            encoder = load_encoder(config, runtime, device)
            embeddings = _extract_profile_embeddings(
                encoder,
                profiles,
                runtime,
                config,
                device,
                lambda message: _append_log(run_log, message),
                embedding_cache,
            )
            del encoder
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        folds, oof, _external = _train_frozen(
            profiles, embeddings, schema, config, device, settings
        )
        pd.DataFrame(folds).to_csv(mode_dir / "folds.csv", index=False)
        oof_frame = pd.DataFrame(oof)
        save_probability_archive(
            oof,
            schema,
            mode_dir / "oof_probabilities.npz",
        )
        registry_folds = _registry_fold_metrics(
            oof,
            schema,
            target_feature,
            dataset_name,
            head_name,
            "frozen",
        )
        registry_folds.to_csv(mode_dir / "fold_metrics.csv", index=False)
        oof_frame.drop(
            columns=[
                column
                for column in oof_frame.columns
                if column.startswith("__probabilities_")
            ],
            errors="ignore",
        ).to_csv(mode_dir / "oof_predictions.csv", index=False)
        frozen_metrics = _metrics_from_oof(oof, schema)
        frozen_metrics.to_csv(mode_dir / "feature_metrics.csv", index=False)

    if mode in {"finetune", "both"}:
        mode_dir = output_dir / "finetune"
        mode_dir.mkdir(parents=True, exist_ok=True)
        assert runtime is not None
        folds, oof = _train_finetuned(
            profiles, schema, config, runtime, device, settings
        )
        pd.DataFrame(folds).to_csv(mode_dir / "folds.csv", index=False)
        oof_frame = pd.DataFrame(oof)
        save_probability_archive(
            oof,
            schema,
            mode_dir / "oof_probabilities.npz",
        )
        registry_folds = _registry_fold_metrics(
            oof,
            schema,
            target_feature,
            dataset_name,
            head_name,
            "finetune",
        )
        registry_folds.to_csv(mode_dir / "fold_metrics.csv", index=False)
        oof_frame.drop(
            columns=[
                column
                for column in oof_frame.columns
                if column.startswith("__probabilities_")
            ],
            errors="ignore",
        ).to_csv(mode_dir / "oof_predictions.csv", index=False)
        finetuned_metrics = _metrics_from_oof(oof, schema)
        finetuned_metrics.to_csv(mode_dir / "feature_metrics.csv", index=False)
    if frozen_metrics is not None and finetuned_metrics is not None:
        comparison = frozen_metrics.merge(
            finetuned_metrics,
            on=["feature", "scope", "parent_values", "n"],
            suffixes=("_frozen", "_finetune"),
        )
        comparison["accuracy_delta"] = (
            comparison["accuracy_finetune"] - comparison["accuracy_frozen"]
        )
        comparison["macro_f1_delta"] = (
            comparison["macro_f1_finetune"] - comparison["macro_f1_frozen"]
        )
        comparison.to_csv(
            output_dir / "edoctor_comparison.csv", index=False
        )
    _append_log(run_log, "=== EDOCTOR COMPLETED ===")
