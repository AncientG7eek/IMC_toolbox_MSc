"""Metric helpers shared by frozen and fine-tuned experiments."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)


def classification_loss(num_classes: int) -> torch.nn.Module:
    if num_classes == 2:
        return torch.nn.BCEWithLogitsLoss()
    return torch.nn.CrossEntropyLoss()


def targets_for_loss(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    return labels.float().unsqueeze(1) if num_classes == 2 else labels


def logits_to_probabilities(
    logits: np.ndarray, num_classes: int
) -> np.ndarray:
    if num_classes == 2:
        logits = logits.reshape(-1)
        return 1.0 / (1.0 + np.exp(-logits))
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def logits_to_predictions(logits: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 2:
        return (logits_to_probabilities(logits, num_classes) >= 0.5).astype(int)
    return np.argmax(logits, axis=1)


def compute_metrics(
    labels: np.ndarray,
    logits: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    logits = np.asarray(logits)
    predictions = logits_to_predictions(logits, num_classes)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }

    try:
        if num_classes == 2:
            probabilities = logits_to_probabilities(logits, num_classes)
            metrics["auc"] = float(roc_auc_score(labels, probabilities))
            metrics["average_precision"] = float(
                average_precision_score(labels, probabilities)
            )
        else:
            probabilities = logits_to_probabilities(logits, num_classes)
            metrics["auc"] = float(
                roc_auc_score(
                    labels,
                    probabilities,
                    multi_class="ovr",
                    average="macro",
                )
            )
            metrics["average_precision"] = float(
                average_precision_score(
                    np.eye(num_classes)[labels],
                    probabilities,
                    average="macro",
                )
            )
    except ValueError:
        metrics["auc"] = float("nan")
        metrics["average_precision"] = float("nan")
    return metrics
