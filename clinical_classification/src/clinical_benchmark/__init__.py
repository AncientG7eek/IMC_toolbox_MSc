"""Clinical classification benchmarks for pluggable foundation-model encoders."""

# Import Comet before torch/sklearn so its optional integration hooks can be
# registered cleanly. Automatic Comet logging remains disabled in CometTracker.
try:
    import comet_ml as _comet_ml  # noqa: F401
except ImportError:
    _comet_ml = None

from .config import BenchmarkConfig
from .data import BenchmarkTask, FrozenBagDataset, ImageBagDataset, load_tasks

__all__ = [
    "BenchmarkConfig",
    "BenchmarkTask",
    "FrozenBagDataset",
    "ImageBagDataset",
    "load_tasks",
]
