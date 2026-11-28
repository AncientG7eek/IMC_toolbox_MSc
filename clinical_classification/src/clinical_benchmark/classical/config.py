"""Runtime configuration for the classical clinical benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


POOLING_SET_NAMES = (
    "mean",
    "median",
    "max",
    "std",
    "q90",
    "mean_std",
    "mean_std_q90",
    "all_stats",
)
REPRESENTATION_NAMES = (
    "frozen",
    "handcrafted",
    "cell",
    "cell_masks",
    "single_cells",
    "joined",
    "crop_instances",
)


@dataclass(frozen=True)
class ClassicalBenchmarkConfig:
    """Settings that do not belong to the neural benchmark configuration."""

    output_dir: Path
    models: tuple[str, ...]
    experiment_name: str = "classical_baseline"
    pooling_sets: tuple[str, ...] = ("mean", "all_stats")
    representations: tuple[str, ...] = ("frozen", "handcrafted")
    cell_feature_files: tuple[Path, ...] = ()
    cell_mask_dirs: tuple[Path, ...] = ()
    cell_mask_maps: tuple[Path, ...] = ()
    cell_min_area: int = 10
    single_cell_sources: tuple[Path, ...] = ()
    single_cell_panel: Path | None = None
    single_cell_image_map: Path | None = None
    single_cell_intensity_prefix: str = (
        "Intensity_MeanIntensityCorrected_FullStackFiltered_c"
    )
    num_folds: int = 10
    seed: int = 42
    tune: bool = True
    inner_folds: int = 3
    n_jobs: int = -1
    class_weight: str | None = None
    feature_cache_dir: Path | None = None
    use_handcrafted_cache: bool = True
    cache_only: bool = False
    require_complete_cache: bool = False
    allow_partial_source_coverage: bool = False
    build_experiment_registry: bool = True

    def __post_init__(self) -> None:
        if not self.experiment_name.strip():
            raise ValueError("experiment_name cannot be empty.")
        if not self.models:
            raise ValueError("At least one classical model must be selected.")
        if not self.pooling_sets:
            raise ValueError("At least one pooling set must be selected.")
        if not self.representations:
            raise ValueError("At least one representation must be selected.")
        invalid_pooling = set(self.pooling_sets) - set(POOLING_SET_NAMES)
        if invalid_pooling:
            raise ValueError(
                "Unsupported pooling sets: " + ", ".join(sorted(invalid_pooling))
            )
        invalid_representations = set(self.representations) - set(
            REPRESENTATION_NAMES
        )
        if invalid_representations:
            raise ValueError(
                "Unsupported representations: "
                + ", ".join(sorted(invalid_representations))
            )
        if self.num_folds < 2:
            raise ValueError("num_folds must be at least 2.")
        if self.inner_folds < 2:
            raise ValueError("inner_folds must be at least 2.")
        if self.class_weight not in {None, "balanced"}:
            raise ValueError("class_weight must be null or 'balanced'.")
        if self.cell_min_area < 0:
            raise ValueError("cell_min_area cannot be negative.")
