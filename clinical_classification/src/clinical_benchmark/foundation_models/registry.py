"""Load foundation-model adapters by dotted path."""

from __future__ import annotations

import importlib

from clinical_benchmark.foundation_models.base import (
    FoundationModelAdapter,
)


def load_adapter(adapter: str) -> FoundationModelAdapter:
    """Instantiate an adapter from ``package.module:ClassName``."""
    value = str(adapter or "").strip()
    if not value:
        raise ValueError(
            "No foundation-model adapter configured. Set "
            "foundation_model.adapter to "
            "'package.module:AdapterClass'."
        )

    if ":" not in value:
        raise ValueError(
            "Foundation-model adapter must use the form "
            "'package.module:AdapterClass'."
        )

    module_name, class_name = value.split(":", 1)
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name, None)

    if adapter_class is None:
        raise ImportError(
            f"{module_name!r} does not define {class_name!r}."
        )

    instance = adapter_class()
    if not isinstance(instance, FoundationModelAdapter):
        raise TypeError(
            f"{value} must inherit from FoundationModelAdapter."
        )
    return instance
