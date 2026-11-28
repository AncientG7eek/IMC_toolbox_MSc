"""Training and evaluation engines for controlled ImmuVis comparisons."""

from __future__ import annotations

import copy
import csv
import gc
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import BenchmarkConfig
from .foundation_models.base import (
    EncoderHandle,
    FoundationRuntime,
)
from .foundation_models.registry import load_adapter
from .comet_logging import CometTracker, redact_secrets
from .embedding_cache import EmbeddingCache
from .data import (
    BenchmarkTask,
    FrozenBagDataset,
    ImageBagDataset,
    ImageBagStore,
    TensorBagDataset,
    compute_zscore_stats,
)
from .heads import build_head
from .metrics import (
    classification_loss,
    compute_metrics,
    logits_to_predictions,
    targets_for_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _amp_dtype(device: torch.device, precision: str) -> torch.dtype | None:
    if device.type != "cuda" or precision == "fp32":
        return None
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "auto": (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        ),
    }[precision]


def _amp_context(device: torch.device, precision: str):
    dtype = _amp_dtype(device, precision)
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _append_log(path: Path, message: str) -> None:
    print(message, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(message + "\n")


def load_runtime_config(config: BenchmarkConfig) -> FoundationRuntime:
    """Load the configured external foundation-model runtime."""
    spec = config.foundation_model
    if spec is None:
        raise ValueError(
            "No foundation_model configuration found. Add a "
            "foundation_model section with an adapter."
        )
    adapter = load_adapter(spec.adapter)
    return adapter.load_runtime(spec, config)


def load_encoder(
    config: BenchmarkConfig,
    runtime: FoundationRuntime,
    device: torch.device,
) -> EncoderHandle:
    model = runtime.adapter.load_model(runtime, device)
    return EncoderHandle(
        model=model,
        adapter=runtime.adapter,
        runtime=runtime,
        embedding_dim=runtime.adapter.embedding_dim(model),
    )


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _split_indices(
    task: BenchmarkTask,
    train_indices: np.ndarray,
    config: BenchmarkConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    if config.inner_val_fraction <= 0:
        return train_indices, None

    labels = task.labels[train_indices]
    class_counts = np.bincount(labels, minlength=len(task.class_names))
    stratify = labels if class_counts.min() >= 2 else None
    fit_indices, inner_indices = train_test_split(
        train_indices,
        test_size=config.inner_val_fraction,
        random_state=config.seed,
        shuffle=True,
        stratify=stratify,
    )
    return fit_indices, inner_indices


def _head_forward(
    head: torch.nn.Module,
    embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    logits, _pooled = head(embeddings, mask)
    return logits


def _finite_loss_value(loss: torch.Tensor) -> float:
    value = float(loss.detach().float().item())
    if not np.isfinite(value):
        raise FloatingPointError(
            f"Non-finite training loss encountered: {value}"
        )
    return value


@torch.no_grad()
def _evaluate_embeddings(
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    head.eval()
    loss_fn = classification_loss(num_classes)
    losses: list[float] = []
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    sample_ids: list[str] = []

    for batch in loader:
        embeddings = batch["embeddings"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)
        logits = _head_forward(head, embeddings, mask)
        loss = loss_fn(logits, targets_for_loss(labels, num_classes))
        losses.append(float(loss.item()))
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        sample_ids.extend(batch["sample_ids"])

    logits_np = np.concatenate(all_logits)
    labels_np = np.concatenate(all_labels)
    return float(np.mean(losses)), logits_np, labels_np, sample_ids


def _train_head_only(
    train_dataset: torch.utils.data.Dataset,
    monitor_dataset: torch.utils.data.Dataset,
    evaluation_dataset: torch.utils.data.Dataset,
    num_classes: int,
    config: BenchmarkConfig,
    device: torch.device,
) -> dict[str, Any]:
    if config.head_type == "logistic_regression":
        return _train_logistic_regression(
            train_dataset,
            monitor_dataset,
            evaluation_dataset,
            num_classes,
            config,
        )

    collate_fn = getattr(train_dataset, "collate", FrozenBagDataset.collate)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    monitor_loader = DataLoader(
        monitor_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    embedding_dim = int(train_dataset[0]["embeddings"].shape[1])
    head = build_head(
        head_type=config.head_type,
        input_dim=embedding_dim,
        num_classes=num_classes,
        hidden_dim=config.head_hidden_dim,
        num_heads=config.head_num_heads,
        dropout=config.head_dropout,
        classifier_hidden_dims=config.classifier_hidden_dims,
    ).to(device)

    optimizer = torch.optim.Adam(head.parameters(), lr=config.head_lr)
    loss_fn = classification_loss(num_classes)
    best_loss = float("inf")
    best_state = copy.deepcopy(head.state_dict())
    best_epoch = -1
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(config.num_epochs):
        head.train()
        train_losses: list[float] = []
        for batch in train_loader:
            embeddings = batch["embeddings"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = _head_forward(head, embeddings, mask)
            loss = loss_fn(logits, targets_for_loss(labels, num_classes))
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        monitor_loss, _, _, _ = _evaluate_embeddings(
            head, monitor_loader, device, num_classes
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(train_losses)),
                "monitor_loss": monitor_loss,
            }
        )
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                break

    head.load_state_dict(best_state)
    eval_loss, logits, labels, sample_ids = _evaluate_embeddings(
        head, evaluation_loader, device, num_classes
    )
    return {
        "logits": logits,
        "labels": labels,
        "sample_ids": sample_ids,
        "loss": eval_loss,
        "best_epoch": best_epoch,
        "best_monitor_loss": best_loss,
        "history": history,
    }


def _pooled_dataset_arrays(
    dataset: torch.utils.data.Dataset,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    for index in range(len(dataset)):
        item = dataset[index]
        embeddings = item["embeddings"]
        assert isinstance(embeddings, torch.Tensor)
        features.append(embeddings.float().mean(dim=0).numpy())
        labels.append(int(item["label"]))
        sample_ids.append(str(item["sample_id"]))
    return (
        np.stack(features).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        sample_ids,
    )


def _logreg_probabilities(
    classifier: LogisticRegression,
    features: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    probabilities = np.full(
        (len(features), num_classes),
        1e-7,
        dtype=np.float64,
    )
    fitted_probabilities = classifier.predict_proba(features)
    for fitted_index, class_index in enumerate(classifier.classes_):
        probabilities[:, int(class_index)] = fitted_probabilities[:, fitted_index]
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _probabilities_to_logits(
    probabilities: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    if num_classes == 2:
        return np.log(clipped[:, 1] / clipped[:, 0])[:, None]
    return np.log(clipped)


def _train_logistic_regression(
    train_dataset: torch.utils.data.Dataset,
    monitor_dataset: torch.utils.data.Dataset,
    evaluation_dataset: torch.utils.data.Dataset,
    num_classes: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    train_features, train_labels, _ = _pooled_dataset_arrays(train_dataset)
    monitor_features, monitor_labels, _ = _pooled_dataset_arrays(monitor_dataset)
    evaluation_features, evaluation_labels, sample_ids = _pooled_dataset_arrays(
        evaluation_dataset
    )
    if len(np.unique(train_labels)) < 2:
        raise ValueError(
            "Logistic regression requires at least two classes in every training fold."
        )

    if config.logreg_standardize:
        mean = train_features.mean(axis=0)
        std = np.maximum(train_features.std(axis=0), 1e-6)
        train_features = (train_features - mean) / std
        monitor_features = (monitor_features - mean) / std
        evaluation_features = (evaluation_features - mean) / std

    classifier = LogisticRegression(
        C=config.logreg_c,
        class_weight=config.logreg_class_weight,
        max_iter=config.logreg_max_iter,
        random_state=config.seed,
        solver=config.logreg_solver,
    )
    classifier.fit(train_features, train_labels)

    train_probabilities = _logreg_probabilities(
        classifier, train_features, num_classes
    )
    monitor_probabilities = _logreg_probabilities(
        classifier, monitor_features, num_classes
    )
    evaluation_probabilities = _logreg_probabilities(
        classifier, evaluation_features, num_classes
    )
    train_loss = float(
        log_loss(
            train_labels,
            train_probabilities,
            labels=np.arange(num_classes),
        )
    )
    monitor_loss = float(
        log_loss(
            monitor_labels,
            monitor_probabilities,
            labels=np.arange(num_classes),
        )
    )
    evaluation_loss = float(
        log_loss(
            evaluation_labels,
            evaluation_probabilities,
            labels=np.arange(num_classes),
        )
    )
    logits = _probabilities_to_logits(evaluation_probabilities, num_classes)
    iterations = int(
        np.max(np.atleast_1d(classifier.n_iter_))
    )
    return {
        "logits": logits,
        "labels": evaluation_labels,
        "sample_ids": sample_ids,
        "loss": evaluation_loss,
        "best_epoch": 0,
        "best_monitor_loss": monitor_loss,
        "history": [
            {
                "epoch": 0.0,
                "train_loss": train_loss,
                "monitor_loss": monitor_loss,
                "iterations": float(iterations),
                "c": float(config.logreg_c),
            }
        ],
    }


def _train_frozen_fold(
    task: BenchmarkTask,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    config: BenchmarkConfig,
    device: torch.device,
) -> dict[str, Any]:
    fit_indices, inner_indices = _split_indices(task, train_indices, config)
    monitor_indices = inner_indices if inner_indices is not None else evaluation_indices

    mean = std = None
    if config.normalization == "cv_train":
        raw_train = FrozenBagDataset(
            task,
            fit_indices,
            cache_size=config.embedding_cache_size,
        )
        mean, std = compute_zscore_stats(raw_train, np.arange(len(raw_train)))

    train_dataset = FrozenBagDataset(
        task,
        fit_indices,
        mean=mean,
        std=std,
        cache_size=config.embedding_cache_size,
    )
    monitor_dataset = FrozenBagDataset(
        task,
        monitor_indices,
        mean=mean,
        std=std,
        cache_size=config.embedding_cache_size,
    )
    evaluation_dataset = FrozenBagDataset(
        task,
        evaluation_indices,
        mean=mean,
        std=std,
        cache_size=config.embedding_cache_size,
    )
    return _train_head_only(
        train_dataset,
        monitor_dataset,
        evaluation_dataset,
        len(task.class_names),
        config,
        device,
    )


def _pad_encoded_bags(
    encoded: list[torch.Tensor],
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(value.shape[0] for value in encoded)
    embedding_dim = encoded[0].shape[1]
    padded = torch.zeros(
        len(encoded),
        max_len,
        embedding_dim,
        dtype=encoded[0].dtype,
        device=encoded[0].device,
    )
    mask = torch.ones(
        len(encoded), max_len, dtype=torch.bool, device=encoded[0].device
    )
    for index, value in enumerate(encoded):
        length = value.shape[0]
        padded[index, :length] = value
        mask[index, :length] = False
    if mean is not None and std is not None:
        padded = (padded - mean[None, None, :]) / std[None, None, :]
    return padded, mask


def _encode_crops(
    encoder: EncoderHandle,
    images: torch.Tensor,
    channel_ids: torch.Tensor | None,
    chunk_size: int,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    if channel_ids is not None and channel_ids.ndim == 1:
        channel_ids = channel_ids.unsqueeze(0).expand(images.shape[0], -1)
    for start in range(0, images.shape[0], chunk_size):
        stop = start + chunk_size
        output = encoder.adapter.encode(
            encoder.model,
            images[start:stop],
            (
                channel_ids[start:stop]
                if channel_ids is not None
                else None
            ),
        )
        chunks.append(output)
    return torch.cat(chunks, dim=0)


def _encode_image_batch(
    encoder: EncoderHandle,
    batch: dict[str, object],
    device: torch.device,
    chunk_size: int,
) -> list[torch.Tensor]:
    bags = [value.to(device, dtype=torch.float32) for value in batch["bags"]]
    raw_channel_ids = list(batch["channel_ids"])
    if any(value is None for value in raw_channel_ids):
        if not all(value is None for value in raw_channel_ids):
            raise ValueError(
                "A batch cannot mix bags with and without channel IDs."
            )
        channel_ids = None
    else:
        channel_ids = [value.to(device) for value in raw_channel_ids]
    lengths = [value.shape[0] for value in bags]
    flat_images = torch.cat(bags, dim=0)
    flat_channels = None
    if channel_ids is not None:
        flat_channels = torch.repeat_interleave(
            torch.stack(channel_ids, dim=0),
            torch.tensor(lengths, device=device),
            dim=0,
        )
    crop_embeddings = _encode_crops(
        encoder,
        flat_images,
        flat_channels,
        chunk_size=chunk_size,
    )
    return list(torch.split(crop_embeddings, lengths, dim=0))


@torch.no_grad()
def _image_zscore_stats(
    encoder: EncoderHandle,
    loader: DataLoader,
    device: torch.device,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoder.model.eval()
    chunks: list[torch.Tensor] = []
    for batch in loader:
        encoded = _encode_image_batch(encoder, batch, device, chunk_size)
        chunks.extend(value.cpu() for value in encoded)
    stacked = torch.cat(chunks, dim=0)
    mean = stacked.mean(dim=0)
    std = stacked.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


@torch.no_grad()
def _extract_live_embeddings(
    encoder: EncoderHandle,
    task: BenchmarkTask,
    config: BenchmarkConfig,
    runtime: FoundationRuntime,
    device: torch.device,
    cache: EmbeddingCache,
) -> tuple[torch.Tensor, ...]:
    """Compute one frozen crop-embedding bag per image before head training."""

    sample_ids = [bag.sample_id for bag in task.bags]
    cache_key = cache.cache_key(task, runtime)
    cached = cache.load(cache_key, sample_ids)
    if cached is not None:
        return cached

    store = ImageBagStore(
        runtime,
        task.dataset,
        data_config_overrides=config.image_data_config,
    )
    dataset = ImageBagDataset(task, store)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=ImageBagDataset.collate,
        multiprocessing_context=(
            "spawn" if config.num_workers > 0 else None
        ),
        persistent_workers=config.num_workers > 0,
        prefetch_factor=2 if config.num_workers > 0 else None,
    )
    encoder.model.eval()
    embeddings: list[torch.Tensor] = []
    for batch in tqdm(
        loader,
        desc=f"live-frozen {task.dataset}/{task.feature}",
        unit="batch",
    ):
        encoded = _encode_image_batch(
            encoder, batch, device, config.encoder_batch_size
        )
        embeddings.extend(value.cpu() for value in encoded)
    if len(embeddings) != len(task.bags):
        raise RuntimeError(
            f"Computed {len(embeddings)} embedding bags for {len(task.bags)} images."
        )
    result = tuple(embeddings)
    cache.save(cache_key, sample_ids, result)
    return result


def _train_frozen_live_fold(
    task: BenchmarkTask,
    embeddings: tuple[torch.Tensor, ...],
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    config: BenchmarkConfig,
    device: torch.device,
) -> dict[str, Any]:
    fit_indices, inner_indices = _split_indices(task, train_indices, config)
    monitor_indices = inner_indices if inner_indices is not None else evaluation_indices

    mean = std = None
    if config.normalization == "cv_train":
        fit_dataset = TensorBagDataset(task, embeddings, fit_indices)
        train_embeddings = torch.cat(
            [fit_dataset[index]["embeddings"] for index in range(len(fit_dataset))],
            dim=0,
        )
        mean = train_embeddings.mean(dim=0)
        std = train_embeddings.std(dim=0, unbiased=False).clamp_min(1e-6)

    train_dataset = TensorBagDataset(
        task, embeddings, fit_indices, mean=mean, std=std
    )
    monitor_dataset = TensorBagDataset(
        task, embeddings, monitor_indices, mean=mean, std=std
    )
    evaluation_dataset = TensorBagDataset(
        task, embeddings, evaluation_indices, mean=mean, std=std
    )
    return _train_head_only(
        train_dataset,
        monitor_dataset,
        evaluation_dataset,
        len(task.class_names),
        config,
        device,
    )


@torch.no_grad()
def _evaluate_images(
    encoder: EncoderHandle,
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
    chunk_size: int,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    encoder.model.eval()
    head.eval()
    loss_fn = classification_loss(num_classes)
    loss_values: list[float] = []
    logits_values: list[np.ndarray] = []
    label_values: list[np.ndarray] = []
    sample_ids: list[str] = []

    for batch in loader:
        labels = batch["labels"].to(device)
        for bag_index, (bag, channel_ids) in enumerate(
            zip(batch["bags"], batch["channel_ids"])
        ):
            encoded = _encode_crops(
                encoder,
                bag.to(device, dtype=torch.float32),
                channel_ids.to(device),
                chunk_size=chunk_size,
            )
            embeddings, mask = _pad_encoded_bags([encoded], mean, std)
            label = labels[bag_index : bag_index + 1]
            logits = _head_forward(head, embeddings, mask)
            loss = loss_fn(logits, targets_for_loss(label, num_classes))
            loss_values.append(float(loss.item()))
            logits_values.append(logits.cpu().numpy())
            label_values.append(label.cpu().numpy())
            sample_ids.append(batch["sample_ids"][bag_index])

    return (
        float(np.mean(loss_values)),
        np.concatenate(logits_values),
        np.concatenate(label_values),
        sample_ids,
    )


def _train_finetuned_fold(
    task: BenchmarkTask,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    config: BenchmarkConfig,
    runtime: FoundationRuntime,
    device: torch.device,
    epoch_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    fold_started = time.perf_counter()
    fit_indices, inner_indices = _split_indices(task, train_indices, config)
    monitor_indices = inner_indices if inner_indices is not None else evaluation_indices

    store = ImageBagStore(
        runtime,
        task.dataset,
        data_config_overrides=config.image_data_config,
    )
    train_dataset = ImageBagDataset(task, store, fit_indices)
    monitor_dataset = ImageBagDataset(task, store, monitor_indices)
    evaluation_dataset = ImageBagDataset(task, store, evaluation_indices)

    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "collate_fn": ImageBagDataset.collate,
        "multiprocessing_context": (
            "spawn" if config.num_workers > 0 else None
        ),
        "persistent_workers": config.num_workers > 0,
        "prefetch_factor": 2 if config.num_workers > 0 else None,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    monitor_loader = DataLoader(monitor_dataset, shuffle=False, **loader_kwargs)
    evaluation_loader = DataLoader(
        evaluation_dataset, shuffle=False, **loader_kwargs
    )

    encoder = load_encoder(config, runtime, device)
    mean = std = None
    if config.normalization == "cv_train":
        mean_cpu, std_cpu = _image_zscore_stats(
            encoder,
            train_loader,
            device,
            config.encoder_batch_size,
        )
        mean = mean_cpu.to(device)
        std = std_cpu.to(device)

    embedding_dim = int(encoder.embedding_dim)
    num_classes = len(task.class_names)
    head = build_head(
        head_type=config.head_type,
        input_dim=embedding_dim,
        num_classes=num_classes,
        hidden_dim=config.head_hidden_dim,
        num_heads=config.head_num_heads,
        dropout=config.head_dropout,
        classifier_hidden_dims=config.classifier_hidden_dims,
    ).to(device)

    encoder_frozen = config.freeze_encoder_epochs > 0
    for parameter in encoder.model.parameters():
        parameter.requires_grad = not encoder_frozen
    head_optimizer = torch.optim.Adam(
        head.parameters(),
        lr=config.head_lr,
    )
    if config.encoder_optimizer == "sgd":
        encoder_optimizer = torch.optim.SGD(
            encoder.model.parameters(),
            lr=config.encoder_lr,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    else:
        encoder_optimizer = torch.optim.AdamW(
            encoder.model.parameters(),
            lr=config.encoder_lr,
            weight_decay=config.weight_decay,
        )
    optimizers = [head_optimizer, encoder_optimizer]
    amp_dtype = _amp_dtype(device, config.precision)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and amp_dtype == torch.float16,
    )
    loss_fn = classification_loss(num_classes)
    best_loss = float("inf")
    best_state = {
        "encoder": _cpu_state_dict(encoder.model),
        "head": copy.deepcopy(head.state_dict()),
    }
    best_epoch = -1
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(config.num_epochs):
        epoch_started = time.perf_counter()
        if encoder_frozen and epoch >= config.freeze_encoder_epochs:
            encoder_frozen = False
            for parameter in encoder.model.parameters():
                parameter.requires_grad = True

        encoder.model.train(mode=not encoder_frozen)
        head.train()
        active_optimizers = (
            [head_optimizer] if encoder_frozen else optimizers
        )
        train_losses: list[float] = []
        for batch in train_loader:
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            batch_loss = 0.0
            n_bags = len(batch["bags"])
            for bag_index, (bag, channel_ids) in enumerate(
                zip(batch["bags"], batch["channel_ids"])
            ):
                with _amp_context(device, config.precision):
                    if encoder_frozen:
                        with torch.no_grad():
                            encoded = _encode_crops(
                                encoder,
                                bag.to(device, dtype=torch.float32),
                                channel_ids.to(device),
                                chunk_size=config.encoder_batch_size,
                            )
                    else:
                        encoded = _encode_crops(
                            encoder,
                            bag.to(device, dtype=torch.float32),
                            channel_ids.to(device),
                            chunk_size=config.encoder_batch_size,
                        )
                    embeddings, mask = _pad_encoded_bags([encoded], mean, std)
                    label = labels[bag_index : bag_index + 1]
                    logits = _head_forward(head, embeddings, mask)
                    loss = loss_fn(logits, targets_for_loss(label, num_classes))
                loss_value = _finite_loss_value(loss)
                scaler.scale(loss / n_bags).backward()
                batch_loss += loss_value / n_bags
            if config.gradient_clip_norm > 0:
                for optimizer in active_optimizers:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.model.parameters()) + list(head.parameters()),
                    max_norm=config.gradient_clip_norm,
                )
            for optimizer in active_optimizers:
                scaler.step(optimizer)
            scaler.update()
            train_losses.append(batch_loss)

        monitor_loss, _, _, _ = _evaluate_images(
            encoder,
            head,
            monitor_loader,
            device,
            num_classes,
            mean,
            std,
            config.encoder_batch_size,
        )
        epoch_row = {
            "epoch": float(epoch),
            "train_loss": float(np.mean(train_losses)),
            "monitor_loss": monitor_loss,
            "encoder_frozen": float(encoder_frozen),
            "epoch_seconds": float(time.perf_counter() - epoch_started),
        }
        history.append(epoch_row)
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_state = {
                "encoder": _cpu_state_dict(encoder.model),
                "head": copy.deepcopy(head.state_dict()),
            }
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch_callback is not None:
            epoch_callback(epoch_row)
        if patience_counter >= config.patience:
            break

    encoder.model.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    eval_loss, logits, labels, sample_ids = _evaluate_images(
        encoder,
        head,
        evaluation_loader,
        device,
        num_classes,
        mean,
        std,
        config.encoder_batch_size,
    )
    return {
        "logits": logits,
        "labels": labels,
        "sample_ids": sample_ids,
        "loss": eval_loss,
        "best_epoch": best_epoch,
        "best_monitor_loss": best_loss,
        "history": history,
        "duration_seconds": float(time.perf_counter() - fold_started),
    }


def _save_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_fold_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        pd.DataFrame(rows).to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _paired_delta_statistics(
    values: np.ndarray,
    seed: int,
) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {
            "delta_mean": float("nan"),
            "delta_std": float("nan"),
            "delta_ci95_low": float("nan"),
            "delta_ci95_high": float("nan"),
            "paired_signflip_p": float("nan"),
            "finetune_wins": 0.0,
            "folds": 0.0,
        }

    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    bootstrap_means = rng.choice(
        values, size=(10_000, len(values)), replace=True
    ).mean(axis=1)
    ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])

    if len(values) <= 15:
        combinations = 1 << len(values)
        signs = np.asarray(
            [
                [
                    1.0 if (mask >> index) & 1 else -1.0
                    for index in range(len(values))
                ]
                for mask in range(combinations)
            ]
        )
        permuted = (signs @ values) / len(values)
    else:
        signs = rng.choice((-1.0, 1.0), size=(10_000, len(values)))
        permuted = (signs @ values) / len(values)
    p_value = float(
        np.mean(np.abs(permuted) >= abs(observed) - 1e-12)
    )

    return {
        "delta_mean": observed,
        "delta_std": (
            float(values.std(ddof=1)) if len(values) > 1 else 0.0
        ),
        "delta_ci95_low": float(ci_low),
        "delta_ci95_high": float(ci_high),
        "paired_signflip_p": p_value,
        "finetune_wins": float((values > 0).sum()),
        "folds": float(len(values)),
    }


def run_benchmark(
    config: BenchmarkConfig,
    tasks: list[BenchmarkTask],
    mode: str,
) -> pd.DataFrame:
    """Run one benchmark mode and write fold/OOF predictions and summaries."""

    if mode not in {"frozen", "finetune"}:
        raise ValueError(f"Unsupported benchmark mode: {mode}")
    if mode == "finetune" and config.head_type == "logistic_regression":
        raise ValueError(
            "logistic_regression is a frozen probe and cannot jointly train "
            "the encoder. Use --mode frozen or choose another head."
        )

    set_seed(config.seed)
    device = resolve_device(config.device)
    runtime = (
        load_runtime_config(config)
        if mode == "finetune"
        or (mode == "frozen" and config.frozen_source == "live")
        else None
    )
    mode_dir = config.output_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    run_log = mode_dir / "run.log"
    _append_log(
        run_log,
        f"=== START mode={mode} frozen_source={config.frozen_source} ===",
    )
    _append_log(run_log, f"Output directory: {mode_dir}")
    embedding_cache = EmbeddingCache(
        config.embedding_cache,
        logger=lambda message: _append_log(run_log, message),
    )
    config_snapshot = redact_secrets(config.__dict__)
    with (mode_dir / "resolved_config.json").open("w") as handle:
        json.dump(config_snapshot, handle, indent=2)
    comet = CometTracker(config, mode, mode_dir, config_snapshot)

    summary_rows: list[dict[str, Any]] = []
    for task in tasks:
        task_name = f"{task.dataset}__{task.feature}".replace("/", "_")
        task_dir = mode_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        oof_logits: np.ndarray | None = None
        observed = np.zeros(len(task.bags), dtype=bool)
        live_embeddings: tuple[torch.Tensor, ...] | None = None
        if mode == "frozen" and config.frozen_source == "live":
            assert runtime is not None
            _append_log(
                run_log,
                f"[{task.dataset}/{task.feature}] computing live frozen "
                f"embeddings for {len(task.bags)} images",
            )
            live_encoder = load_encoder(config, runtime, device)
            live_embeddings = _extract_live_embeddings(
                live_encoder,
                task,
                config,
                runtime,
                device,
                embedding_cache,
            )
            del live_encoder
            _append_log(
                run_log,
                f"[{task.dataset}/{task.feature}] live frozen embeddings complete",
            )

        for fold_index, (train_indices, evaluation_indices) in enumerate(
            task.folds(config.num_folds, config.seed)
        ):
            if (
                config.fold_limit is not None
                and fold_index >= config.fold_limit
            ):
                break
            history_path = task_dir / f"fold_{fold_index}_history.csv"
            epoch_history: list[dict[str, Any]] = []

            def log_finetune_epoch(epoch_row: dict[str, Any]) -> None:
                epoch_history.append(epoch_row)
                _save_history(history_path, epoch_history)
                epoch_number = int(epoch_row["epoch"]) + 1
                _append_log(
                    run_log,
                    f"[{task.dataset}/{task.feature}] fold {fold_index} "
                    f"epoch {epoch_number}/{config.num_epochs}: "
                    f"train_loss={epoch_row['train_loss']:.6f} "
                    f"monitor_loss={epoch_row['monitor_loss']:.6f} "
                    f"time={epoch_row['epoch_seconds']:.1f}s "
                    f"encoder_frozen={bool(epoch_row['encoder_frozen'])}",
                )
                comet.log_epoch(
                    task.dataset,
                    task.feature,
                    fold_index,
                    epoch_row,
                )

            _append_log(
                run_log,
                f"[{task.dataset}/{task.feature}] fold {fold_index}: "
                f"train={len(train_indices)} eval={len(evaluation_indices)}",
            )
            set_seed(config.seed + fold_index)
            history_logged_incrementally = False
            if mode == "frozen" and config.frozen_source == "precomputed":
                result = _train_frozen_fold(
                    task,
                    train_indices,
                    evaluation_indices,
                    config,
                    device,
                )
            elif mode == "frozen":
                assert live_embeddings is not None
                result = _train_frozen_live_fold(
                    task,
                    live_embeddings,
                    train_indices,
                    evaluation_indices,
                    config,
                    device,
                )
            else:
                assert runtime is not None
                result = _train_finetuned_fold(
                    task,
                    train_indices,
                    evaluation_indices,
                    config,
                    runtime,
                    device,
                    epoch_callback=log_finetune_epoch,
                )
                history_logged_incrementally = True

            num_classes = len(task.class_names)
            metrics = compute_metrics(
                result["labels"], result["logits"], num_classes
            )
            _append_log(
                run_log,
                f"[{task.dataset}/{task.feature}] fold {fold_index} complete: "
                f"macro_f1={metrics['macro_f1']:.4f} "
                f"auc={metrics['auc']:.4f} best_epoch={result['best_epoch']}",
            )
            comet.log_fold(
                task.dataset,
                task.feature,
                fold_index,
                metrics,
                result["history"],
                log_history=not history_logged_incrementally,
            )
            summary_rows.append(
                {
                    "mode": mode,
                    "head": config.head_type,
                    "dataset": task.dataset,
                    "feature": task.feature,
                    "fold": fold_index,
                    "n_train": len(train_indices),
                    "n_eval": len(evaluation_indices),
                    "loss": result["loss"],
                    "best_epoch": result["best_epoch"],
                    "duration_seconds": result.get("duration_seconds", np.nan),
                    **metrics,
                }
            )
            _save_fold_metrics(mode_dir / "fold_metrics.csv", summary_rows)
            _save_history(
                history_path, result["history"]
            )

            fold_logits = np.asarray(result["logits"])
            if oof_logits is None:
                oof_logits = np.full(
                    (len(task.bags), fold_logits.shape[-1]),
                    np.nan,
                    dtype=np.float32,
                )
            oof_logits[evaluation_indices] = fold_logits
            observed[evaluation_indices] = True

        del live_embeddings
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        assert oof_logits is not None
        predictions = logits_to_predictions(oof_logits, len(task.class_names))
        oof_frame = pd.DataFrame(
            {
                "sample_id": [bag.sample_id for bag in task.bags],
                "label": task.labels,
                **{
                    f"logit_{index}": oof_logits[:, index]
                    for index in range(oof_logits.shape[1])
                },
                "prediction": predictions,
                "observed": observed,
            }
        )
        oof_frame.to_csv(task_dir / "oof_predictions.csv", index=False)
        oof_metrics = compute_metrics(
            task.labels[observed],
            oof_logits[observed],
            len(task.class_names),
        )
        pd.DataFrame(
            [
                {
                    "mode": mode,
                    "head": config.head_type,
                    "dataset": task.dataset,
                    "feature": task.feature,
                    "n_patients": int(observed.sum()),
                    **oof_metrics,
                }
            ]
        ).to_csv(task_dir / "oof_summary.csv", index=False)
        comet.log_task_outputs(task_dir)

    result_frame = pd.DataFrame(summary_rows)
    _save_fold_metrics(mode_dir / "fold_metrics.csv", summary_rows)
    comet.log_asset(str(mode_dir / "fold_metrics.csv"))
    comet.log_frame(f"{mode}_fold_metrics", result_frame)
    comet.end()
    return result_frame


def run_both_modes(
    config: BenchmarkConfig, tasks: list[BenchmarkTask]
) -> None:
    if config.head_type == "logistic_regression":
        raise ValueError(
            "The logistic-regression probe is supported only in frozen mode; "
            "there is no equivalent joint encoder-fine-tuning arm."
        )
    frozen = run_benchmark(config, tasks, "frozen")
    finetuned = run_benchmark(config, tasks, "finetune")

    comparison_keys = ["dataset", "feature", "fold"]
    combined = frozen.merge(
        finetuned,
        on=comparison_keys,
        suffixes=("_frozen", "_finetune"),
    )
    for metric in ("accuracy", "macro_f1", "auc", "average_precision"):
        combined[f"{metric}_delta"] = (
            combined[f"{metric}_finetune"] - combined[f"{metric}_frozen"]
        )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(config.output_dir / "paired_fold_comparison.csv", index=False)

    metric_columns = ["accuracy", "macro_f1", "auc", "average_precision"]
    summary_rows = []
    for (dataset, feature), group in combined.groupby(["dataset", "feature"]):
        row: dict[str, Any] = {"dataset": dataset, "feature": feature}
        for metric in metric_columns:
            values = group[f"{metric}_delta"].dropna()
            row[f"{metric}_frozen_mean"] = float(
                group[f"{metric}_frozen"].mean()
            )
            row[f"{metric}_finetune_mean"] = float(
                group[f"{metric}_finetune"].mean()
            )
            row[f"{metric}_delta_mean"] = float(values.mean())
            row[f"{metric}_delta_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            row[f"{metric}_finetune_wins"] = int((values > 0).sum())
            row[f"{metric}_folds"] = int(len(values))
            stats = _paired_delta_statistics(values, config.seed)
            row[f"{metric}_delta_ci95_low"] = stats["delta_ci95_low"]
            row[f"{metric}_delta_ci95_high"] = stats["delta_ci95_high"]
            row[f"{metric}_paired_signflip_p"] = stats["paired_signflip_p"]
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        config.output_dir / "paired_fold_summary.csv", index=False
    )
