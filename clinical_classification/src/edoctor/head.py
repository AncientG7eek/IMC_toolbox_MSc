"""Hierarchical and parent-conditioned EDoctor classification heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from abmil.models.ABMIL.gated_abmil import GatedABMIL
from clinical_benchmark.heads import PaperGatedABMILHead

from .schema import EdoctorSchema, IGNORE_INDEX


class AttentionPooler(nn.Module):
    """Gated multi-head attention pooling over variable-size MIL bags."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_heads: int = 1):
        super().__init__()
        self.num_heads = num_heads
        self.input_dim = input_dim
        self.V = nn.Linear(input_dim, hidden_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.W = nn.Linear(hidden_dim, num_heads)

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.W(
            torch.tanh(self.V(embeddings)) * torch.sigmoid(self.U(embeddings))
        )
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1), -torch.inf)
        weights = torch.softmax(scores, dim=1).transpose(1, 2)
        pooled = torch.bmm(weights, embeddings)
        return pooled.reshape(pooled.shape[0], -1), weights


class EdoctorHead(nn.Module):
    """Multi-feature classifier conditioned on previously predicted parents.

    Inputs are already pooled bag representations with shape ``(B, E)``.
    Targets and predictions are dictionaries mapping feature name to class
    indexes with shape ``(B,)``.
    """

    def __init__(
        self,
        schema: EdoctorSchema,
        input_dim: int,
        context_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.schema = schema
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.class_embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(len(spec.classes), context_dim)
                for name, spec in schema.features.items()
            }
        )
        self.context_projections = nn.ModuleDict()
        self.feature_encoders = nn.ModuleDict()
        self.shared_outputs = nn.ModuleDict()
        self.conditional_outputs = nn.ModuleDict()

        for name, spec in schema.features.items():
            if spec.parents:
                self.context_projections[name] = nn.Sequential(
                    nn.Linear(context_dim * len(spec.parents), context_dim),
                    nn.GELU(),
                )
            encoder_dim = input_dim + (context_dim if spec.parents else 0)
            layers: list[nn.Module] = [
                nn.Linear(encoder_dim, hidden_dim),
                nn.GELU(),
            ]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            self.feature_encoders[name] = nn.Sequential(*layers)
            self.shared_outputs[name] = nn.Linear(hidden_dim, len(spec.classes))
            if spec.conditional_head:
                self.conditional_outputs[name] = nn.ModuleDict(
                    {
                        key: nn.Linear(hidden_dim, len(spec.classes))
                        for key in schema.conditional_keys(name)
                    }
                )

    def _parent_indexes(
        self,
        name: str,
        batch_size: int,
        device: torch.device,
        targets: dict[str, torch.Tensor] | None,
        predictions: dict[str, torch.Tensor],
        parent_indices: dict[str, torch.Tensor] | None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        spec = self.schema.features[name]
        if not spec.parents:
            return [], torch.ones(batch_size, dtype=torch.bool, device=device)
        if parent_indices is not None or targets is not None or predictions:
            labels = dict(predictions)
            if targets is not None:
                labels.update(targets)
            if parent_indices is not None:
                labels.update(parent_indices)
            indexes = []
            for parent in spec.parents:
                if parent not in labels:
                    raise ValueError(
                        f"Missing parent prediction for {name!r}: {parent!r}."
                    )
                indexes.append(labels[parent])
            valid = torch.ones_like(indexes[0], dtype=torch.bool)
            for value in indexes:
                valid &= value != IGNORE_INDEX
            return indexes, valid
        raise ValueError(f"Missing parent prediction for {name!r}.")

    def _context(
        self,
        name: str,
        parent_indexes: list[torch.Tensor],
    ) -> torch.Tensor:
        spec = self.schema.features[name]
        if not spec.parents:
            raise ValueError(f"Root feature {name!r} has no parent context.")
        embeddings = []
        for parent, indexes in zip(spec.parents, parent_indexes):
            safe = indexes.clamp_min(0)
            value = self.class_embeddings[parent](safe)
            value = value * (indexes != IGNORE_INDEX).unsqueeze(-1)
            embeddings.append(value)
        context = torch.cat(embeddings, dim=-1)
        return self.context_projections[name](context)

    def feature_logits(
        self,
        name: str,
        bag_vectors: torch.Tensor,
        parent_indices: dict[str, torch.Tensor] | None = None,
        targets: dict[str, torch.Tensor] | None = None,
        predictions: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        predictions = predictions or {}
        parent_indexes, valid = self._parent_indexes(
            name,
            bag_vectors.shape[0],
            bag_vectors.device,
            targets,
            predictions,
            parent_indices,
        )
        spec = self.schema.features[name]
        if spec.parents:
            context = self._context(name, parent_indexes)
            features = torch.cat([bag_vectors, context], dim=-1)
        else:
            features = bag_vectors
        hidden = self.feature_encoders[name](features)
        logits = self.shared_outputs[name](hidden)

        if spec.conditional_head and spec.parents:
            masks, keys = self.schema.mask_from_indexes(
                name, parent_indexes, bag_vectors.shape[0], bag_vectors.device
            )
            conditional = torch.empty_like(logits)
            for key, output in self.conditional_outputs[name].items():
                selected = torch.tensor(
                    [value == key for value in keys],
                    dtype=torch.bool,
                    device=bag_vectors.device,
                )
                if selected.any():
                    conditional[selected] = output(hidden[selected])
            fallback = torch.tensor(
                [key not in self.conditional_outputs[name] for key in keys],
                dtype=torch.bool,
                device=bag_vectors.device,
            )
            if fallback.any():
                conditional[fallback] = logits[fallback]
            logits = conditional
        else:
            masks, _keys = self.schema.mask_from_indexes(
                name, parent_indexes, bag_vectors.shape[0], bag_vectors.device
            )

        valid = valid & masks.any(dim=1)
        masks = masks & valid.unsqueeze(1)
        masked_logits = logits.masked_fill(~masks, -torch.inf)
        safe_logits = torch.where(
            valid.unsqueeze(1),
            masked_logits,
            torch.zeros_like(masked_logits),
        )
        probabilities = torch.softmax(safe_logits, dim=-1)
        probabilities = probabilities * valid.unsqueeze(1)
        return masked_logits, probabilities, masks

    def forward(
        self,
        bag_vectors: torch.Tensor,
        targets: dict[str, torch.Tensor] | None = None,
        teacher_forcing: bool = True,
        parent_indices: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        logits: dict[str, torch.Tensor] = {}
        probabilities: dict[str, torch.Tensor] = {}
        predictions: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        for name in self.schema.order:
            feature_logits, feature_probabilities, feature_mask = self.feature_logits(
                name,
                bag_vectors,
                parent_indices=parent_indices,
                targets=targets if teacher_forcing else None,
                predictions=predictions,
            )
            logits[name] = feature_logits
            probabilities[name] = feature_probabilities
            masks[name] = feature_mask
            predictions[name] = feature_logits.argmax(dim=-1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "predictions": predictions,
            "masks": masks,
        }


class EdoctorMILHead(nn.Module):
    """Attention pooling followed by an EDoctor hierarchical classifier."""

    def __init__(
        self,
        schema: EdoctorSchema,
        embedding_dim: int,
        attention_hidden_dim: int = 128,
        attention_heads: int = 4,
        context_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.pooler = AttentionPooler(
            embedding_dim,
            hidden_dim=attention_hidden_dim,
            num_heads=attention_heads,
        )
        pooled_dim = embedding_dim * attention_heads
        self.classifier = EdoctorHead(
            schema,
            input_dim=pooled_dim,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
        targets: dict[str, torch.Tensor] | None = None,
        teacher_forcing: bool = True,
        parent_indices: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        pooled, attention = self.pooler(embeddings, mask)
        outputs = self.classifier(
            pooled,
            targets=targets,
            teacher_forcing=teacher_forcing,
            parent_indices=parent_indices,
        )
        outputs["bag_vectors"] = pooled
        outputs["attention"] = attention
        return outputs


class GatedABMILMILHead(nn.Module):
    """Paper gated ABMIL adapted to EDoctor's single-feature output format."""

    def __init__(
        self,
        schema: EdoctorSchema,
        embedding_dim: int,
        *,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        classifier_hidden_dims: tuple[int, ...] = (),
    ):
        super().__init__()
        if len(schema.features) != 1:
            raise ValueError("Gated ABMIL requires a single-feature schema.")
        self.feature = schema.feature_names[0]
        self.num_classes = len(schema.features[self.feature].classes)
        self.model = PaperGatedABMILHead(
            input_dim=embedding_dim,
            num_classes=self.num_classes,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            classifier_hidden_dims=classifier_hidden_dims,
            dropout=dropout,
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
        targets: dict[str, torch.Tensor] | None = None,
        teacher_forcing: bool = True,
        parent_indices: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        del targets, teacher_forcing, parent_indices
        logits, bag_vectors = self.model(embeddings, mask=mask)
        if self.num_classes == 2:
            logits = torch.cat([-0.5 * logits, 0.5 * logits], dim=-1)
        probabilities = torch.softmax(logits, dim=-1)
        feature_mask = torch.ones(
            embeddings.shape[0],
            self.num_classes,
            dtype=torch.bool,
            device=embeddings.device,
        )
        return {
            "logits": {self.feature: logits},
            "probabilities": {self.feature: probabilities},
            "predictions": {self.feature: logits.argmax(dim=-1)},
            "masks": {self.feature: feature_mask},
            "bag_vectors": bag_vectors,
        }


class GatedABMILMultiTaskHead(nn.Module):
    """Shared gated-ABMIL representation with independent feature heads."""

    def __init__(
        self,
        schema: EdoctorSchema,
        embedding_dim: int,
        *,
        hidden_dim: int = 256,
        num_heads: int = 8,
    ):
        super().__init__()
        self.schema = schema
        self.pooler = GatedABMIL(
            emb_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            classifier=nn.Identity(),
            learnable_values=False,
        )
        pooled_dim = embedding_dim * num_heads
        self.outputs = nn.ModuleDict(
            {
                name: nn.Linear(pooled_dim, len(spec.classes))
                for name, spec in schema.features.items()
            }
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
        targets: dict[str, torch.Tensor] | None = None,
        teacher_forcing: bool = True,
        parent_indices: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        del targets, teacher_forcing
        _identity, bag_vectors = self.pooler(embeddings, mask=mask)
        logits: dict[str, torch.Tensor] = {}
        probabilities: dict[str, torch.Tensor] = {}
        predictions: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}

        for name in self.schema.order:
            spec = self.schema.features[name]
            feature_logits = self.outputs[name](bag_vectors)
            if spec.parents:
                labels = dict(predictions)
                if parent_indices is not None:
                    labels.update(parent_indices)
                indexes = []
                for parent in spec.parents:
                    if parent not in labels:
                        raise ValueError(
                            f"Missing parent prediction for {name!r}: {parent!r}."
                        )
                    indexes.append(labels[parent])
                feature_mask, _keys = self.schema.mask_from_indexes(
                    name,
                    indexes,
                    embeddings.shape[0],
                    embeddings.device,
                )
                feature_logits = feature_logits.masked_fill(
                    ~feature_mask,
                    -torch.inf,
                )
            else:
                feature_mask = torch.ones(
                    embeddings.shape[0],
                    len(spec.classes),
                    dtype=torch.bool,
                    device=embeddings.device,
                )
            feature_probabilities = torch.softmax(feature_logits, dim=-1)
            logits[name] = feature_logits
            probabilities[name] = feature_probabilities
            predictions[name] = feature_logits.argmax(dim=-1)
            masks[name] = feature_mask

        return {
            "logits": logits,
            "probabilities": probabilities,
            "predictions": predictions,
            "masks": masks,
            "bag_vectors": bag_vectors,
        }
