"""Contract between clinical experiments and an external foundation model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch


@dataclass(frozen=True)
class FoundationModelSpec:
    """User-provided foundation model configuration."""

    adapter: str
    checkpoint: Path | None = None
    config: Path | None = None
    embedding_dim: int | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class FoundationRuntime:
    """Adapter-owned runtime state shared by the clinical experiment code."""

    adapter: "FoundationModelAdapter"
    spec: FoundationModelSpec
    panel_config: dict[str, Any] | None = None
    tokenizer_config: dict[str, Any] | None = None
    data_config: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class EncoderHandle:
    """A loaded foundation model and its adapter."""

    model: torch.nn.Module
    adapter: "FoundationModelAdapter"
    runtime: FoundationRuntime
    embedding_dim: int


class FoundationModelAdapter(ABC):
    """Implement this class in the external foundation-model package.

    The clinical benchmark owns patient grouping, heads, losses, metrics and
    reporting. The adapter owns the model architecture, checkpoint format,
    image preprocessing and image/embedding loading.
    """

    name: str = ""

    @abstractmethod
    def load_runtime(
        self,
        spec: FoundationModelSpec,
        benchmark_config: Any,
    ) -> FoundationRuntime:
        """Load model-side configuration needed by the clinical runner."""

    @abstractmethod
    def load_model(
        self,
        runtime: FoundationRuntime,
        device: torch.device,
    ) -> torch.nn.Module:
        """Load the foundation model and its weights."""

    @abstractmethod
    def embedding_dim(self, model: torch.nn.Module) -> int:
        """Return the dimensionality of the crop embeddings."""

    @abstractmethod
    def list_images(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
    ) -> dict[str, Path]:
        """Return image-stem to image-path mappings for a split."""

    @abstractmethod
    def load_image(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
        image_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Load and preprocess one full image.

        Returns a ``C x H x W`` tensor and optional marker/channel IDs.
        """

    @abstractmethod
    def encode(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        channel_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode a batch of crops into ``B x D`` embeddings.

        The method must remain differentiable for fine-tuning.
        """

    def trainable_parameters(
        self,
        model: torch.nn.Module,
    ) -> Iterable[torch.nn.Parameter]:
        """Return parameters that may be updated during fine-tuning."""
        return model.parameters()

    def cache_key(self, runtime: FoundationRuntime) -> str:
        """Return a stable identity for embedding-cache invalidation."""
        checkpoint = (
            str(runtime.spec.checkpoint)
            if runtime.spec.checkpoint is not None
            else ""
        )
        return f"{self.name}:{checkpoint}:{runtime.spec.config or ''}"
