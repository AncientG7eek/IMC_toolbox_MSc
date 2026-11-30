"""Foundation-model runtime loading shared by neural and classical modules."""

from __future__ import annotations

from .config import BenchmarkConfig
from .foundation_models.base import FoundationRuntime
from .foundation_models.registry import load_adapter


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
