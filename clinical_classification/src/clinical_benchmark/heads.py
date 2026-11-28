"""Classification heads used by both the frozen and fine-tuned benchmarks."""

from __future__ import annotations

import torch
import torch.nn as nn

from abmil.models.ABMIL.gated_abmil import GatedABMIL


def _masked_mean(embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = (~mask).unsqueeze(-1).to(dtype=embeddings.dtype)
    return (embeddings * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class MeanPoolLinearHead(nn.Module):
    """Mean-pool a variable-size bag of crop embeddings and apply an MLP."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: tuple[int, ...] = (),
        dropout: float = 0.0,
    ):
        super().__init__()
        output_dim = 1 if num_classes == 2 else num_classes
        dims = [input_dim, *hidden_dims, output_dim]
        layers: list[nn.Module] = []
        for index, (in_dim, out_dim) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(in_dim, out_dim))
            if index < len(dims) - 2:
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.classifier = nn.Sequential(*layers)

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.zeros(
                embeddings.shape[:2], dtype=torch.bool, device=embeddings.device
            )
        pooled = _masked_mean(embeddings, mask)
        return self.classifier(pooled), pooled


class PaperGatedABMILHead(nn.Module):
    """Adapter around the paper's exact multi-head gated ABMIL implementation."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_heads: int = 8,
        classifier_hidden_dims: tuple[int, ...] = (),
        dropout: float = 0.0,
    ):
        super().__init__()
        output_dim = 1 if num_classes == 2 else num_classes
        self.num_classes = num_classes

        dims = [num_heads * input_dim, *classifier_hidden_dims, output_dim]
        classifier_layers: list[nn.Module] = []
        for index, (in_dim, out_dim) in enumerate(zip(dims, dims[1:])):
            classifier_layers.append(nn.Linear(in_dim, out_dim))
            if index < len(dims) - 2:
                classifier_layers.append(nn.ReLU())
                if dropout > 0:
                    classifier_layers.append(nn.Dropout(dropout))

        self.abmil = GatedABMIL(
            emb_dim=input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            classifier=nn.Sequential(*classifier_layers),
            learnable_values=False,
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.abmil(embeddings, mask=mask)

    def attention_weights(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.abmil.compute_attention(embeddings, mask=mask)


def build_head(
    head_type: str,
    input_dim: int,
    num_classes: int,
    hidden_dim: int = 256,
    num_heads: int = 8,
    dropout: float = 0.0,
    classifier_hidden_dims: tuple[int, ...] = (),
) -> nn.Module:
    if head_type == "linear":
        return MeanPoolLinearHead(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=classifier_hidden_dims,
            dropout=dropout,
        )
    if head_type == "gated_abmil":
        return PaperGatedABMILHead(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            classifier_hidden_dims=classifier_hidden_dims,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported head type: {head_type}")
