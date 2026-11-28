"""Foundation-model adapter contract and registry."""

from clinical_benchmark.foundation_models.base import (
    EncoderHandle,
    FoundationModelAdapter,
    FoundationModelSpec,
    FoundationRuntime,
)
from clinical_benchmark.foundation_models.registry import load_adapter


__all__ = [
    "EncoderHandle",
    "FoundationModelAdapter",
    "FoundationModelSpec",
    "FoundationRuntime",
    "load_adapter",
]
