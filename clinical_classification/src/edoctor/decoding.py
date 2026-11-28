"""Greedy and beam decoding for valid EDoctor diagnosis paths."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .head import EdoctorHead
from .schema import EdoctorSchema, IGNORE_INDEX


@dataclass(frozen=True)
class DiagnosisPath:
    labels: dict[str, str]
    log_probability: float


def greedy_decode(
    head: EdoctorHead,
    bag_vectors: torch.Tensor,
) -> dict[str, str]:
    with torch.no_grad():
        outputs = head(bag_vectors, teacher_forcing=False)
    return {
        name: head.schema.inverse_class_maps[name][
            int(outputs["predictions"][name][0].item())
        ]
        for name in head.schema.order
    }


def beam_decode(
    head: EdoctorHead,
    bag_vector: torch.Tensor,
    beam_width: int = 3,
) -> list[DiagnosisPath]:
    if bag_vector.ndim == 1:
        bag_vector = bag_vector.unsqueeze(0)
    beams: list[tuple[dict[str, int], float]] = [({}, 0.0)]

    with torch.no_grad():
        for feature in head.schema.order:
            spec = head.schema.features[feature]
            expansions: list[tuple[dict[str, int], float]] = []
            for labels, path_log_probability in beams:
                if any(parent not in labels for parent in spec.parents):
                    continue
                parent_indices = {
                    parent: torch.tensor(
                        [labels[parent]], dtype=torch.long, device=bag_vector.device
                    )
                    for parent in spec.parents
                }
                logits, _probabilities, mask = head.feature_logits(
                    feature,
                    bag_vector,
                    parent_indices=parent_indices,
                )
                log_probabilities = torch.log_softmax(logits[0], dim=-1)
                valid_indexes = torch.where(mask[0])[0]
                if valid_indexes.numel() == 0:
                    continue
                count = min(beam_width, valid_indexes.numel())
                values, indexes = log_probabilities[valid_indexes].topk(count)
                for value, index in zip(values.tolist(), indexes.tolist()):
                    expanded = dict(labels)
                    expanded[feature] = int(valid_indexes[index].item())
                    expansions.append(
                        (expanded, path_log_probability + float(value))
                    )
            expansions.sort(key=lambda item: item[1], reverse=True)
            beams = expansions[:beam_width]
            if not beams:
                raise RuntimeError(f"No valid EDoctor paths after feature {feature!r}.")

    return [
        DiagnosisPath(
            labels={
                name: head.schema.inverse_class_maps[name][index]
                for name, index in labels.items()
            },
            log_probability=log_probability,
        )
        for labels, log_probability in beams
    ]
