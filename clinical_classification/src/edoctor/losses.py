"""Training losses for hierarchical EDoctor outputs."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .schema import EdoctorSchema, IGNORE_INDEX


def edoctor_loss(
    outputs: dict[str, dict[str, torch.Tensor]],
    targets: dict[str, torch.Tensor],
    schema: EdoctorSchema,
    feature_weights: dict[str, float] | None = None,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Masked multi-task cross-entropy with optional per-feature weights."""

    losses: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    total: torch.Tensor | None = None
    for name in schema.order:
        spec = schema.features[name]
        target = targets.get(name)
        if target is None:
            continue
        valid = target != IGNORE_INDEX
        for parent in spec.parents:
            parent_target = targets.get(parent)
            if parent_target is not None:
                valid &= parent_target != IGNORE_INDEX
        if valid.any():
            allowed = outputs["masks"][name].gather(
                1, target.clamp_min(0).unsqueeze(1)
            ).squeeze(1)
            invalid_targets = valid & ~allowed
            if invalid_targets.any():
                raise ValueError(
                    f"Target class for {name!r} is invalid under its parent labels "
                    f"for samples {torch.where(invalid_targets)[0].tolist()}."
                )
        masks[name] = valid
        if not valid.any():
            continue
        feature_loss = F.cross_entropy(
            outputs["logits"][name][valid],
            target[valid],
            label_smoothing=label_smoothing,
        )
        weight = (
            float(feature_weights[name])
            if feature_weights and name in feature_weights
            else spec.loss_weight
        )
        weighted = feature_loss * weight
        losses[name] = feature_loss.detach()
        total = weighted if total is None else total + weighted
    if total is None:
        total = torch.tensor(
            0.0,
            device=next(iter(outputs["logits"].values())).device,
            requires_grad=True,
        )
    return total, {
        "total": total.detach(),
        "features": losses,
        "valid_masks": masks,
    }
