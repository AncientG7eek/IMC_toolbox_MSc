"""Classical and shallow learning baselines for clinical IMC benchmarks."""

from .benchmark import prepare_feature_cache, run_classical_benchmark
from .config import ClassicalBenchmarkConfig

__all__ = [
    "ClassicalBenchmarkConfig",
    "prepare_feature_cache",
    "run_classical_benchmark",
]
