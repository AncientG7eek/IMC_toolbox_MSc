"""Command-line entry point for classical clinical benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import load_tasks

from .benchmark import prepare_feature_cache, run_classical_benchmark
from .config import (
    POOLING_SET_NAMES,
    REPRESENTATION_NAMES,
    ClassicalBenchmarkConfig,
)
from .models import available_model_names


def _parse_args() -> argparse.Namespace:
    default_output = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(
        description=(
            "Run classical, shallow, and pooled-feature baselines using the "
            "clinical benchmark tasks and patient-grouped folds."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Existing clinical_benchmark YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"Artifact directory (default: {default_output}).",
    )
    parser.add_argument(
        "--experiment-name",
        help=(
            "Name used in experiment_results/ and the registry. Defaults to "
            "the benchmark config name with a _classical suffix."
        ),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Restrict to a dataset (repeatable).",
    )
    parser.add_argument(
        "--feature",
        action="append",
        help="Restrict to a clinical feature (repeatable).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=available_model_names(),
        default=list(available_model_names()),
        help="Classical models to run.",
    )
    parser.add_argument(
        "--pooling",
        nargs="+",
        choices=POOLING_SET_NAMES,
        default=["mean", "all_stats"],
        help="Frozen-embedding bag summaries.",
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=REPRESENTATION_NAMES,
        default=["frozen", "handcrafted"],
        help=(
            "Feature sources. handcrafted is skipped automatically when source "
            "images are unavailable."
        ),
    )
    parser.add_argument(
        "--cell-features",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional wide CSV with sample_id, or dataset and patient, followed "
            "by numeric cell-composition/spatial features (repeatable)."
        ),
    )
    parser.add_argument(
        "--cell-mask-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Directory tree containing labelled TIFF/PNG cell masks named by "
            "source-image stem (repeatable)."
        ),
    )
    parser.add_argument(
        "--cell-mask-map",
        type=Path,
        action="append",
        default=[],
        help=(
            "CSV mapping source-image paths/names to old mask paths or mask "
            "filename stems (repeatable)."
        ),
    )
    parser.add_argument(
        "--cell-min-area",
        type=int,
        default=10,
        help=(
            "Discard segmented cells smaller than this many pixels "
            "(default: 10)."
        ),
    )
    parser.add_argument(
        "--single-cell-source",
        type=Path,
        action="append",
        default=[],
        help=(
            "Danenberg SingleCells.csv, a cords *_Cells.csv, or a directory "
            "containing those files (repeatable)."
        ),
    )
    parser.add_argument(
        "--single-cell-panel",
        type=Path,
        help="Cords CellProfiler panel.csv used for its c1..cN channels.",
    )
    parser.add_argument(
        "--single-cell-image-map",
        type=Path,
        help="Full-image mapping CSV linking old cords paths to new paths.",
    )
    parser.add_argument(
        "--single-cell-intensity-prefix",
        default="Intensity_MeanIntensityCorrected_FullStackFiltered_c",
        help="Prefix for cords CellProfiler intensity columns.",
    )
    parser.add_argument(
        "--tune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use nested patient-grouped hyperparameter search.",
    )
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=3,
        help="Maximum inner grouped folds used for tuning.",
    )
    parser.add_argument("--num-folds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="none",
    )
    parser.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache extracted handcrafted crop-marker features.",
    )
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        help=(
            "Shared cache directory for handcrafted and cell-mask features. "
            "Defaults to <output-dir>/cache."
        ),
    )
    parser.add_argument(
        "--prepare-features-only",
        action="store_true",
        help=(
            "Extract and validate the requested source-derived features, then "
            "exit without fitting models."
        ),
    )
    parser.add_argument(
        "--require-feature-cache",
        "--cache-only",
        dest="require_feature_cache",
        action="store_true",
        help=(
            "Never extract source-derived features. Fail if a requested cache "
            "table is missing."
        ),
    )
    parser.add_argument(
        "--allow-partial-source-coverage",
        action="store_true",
        help=(
            "Allow preparation and model runs when a source-derived feature "
            "table covers only part of the clinical cohort. Missing datasets "
            "or representations are skipped and recorded."
        ),
    )
    parser.add_argument(
        "--build-experiment-registry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Generate experiment_summary-compatible folds, experiment_registry.csv, "
            "and aggregate summary CSVs."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print tasks and model selection without fitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    base_config = BenchmarkConfig.load(args.config)
    replacements = {}
    if args.dataset:
        replacements["datasets"] = tuple(args.dataset)
    if args.feature:
        replacements["features"] = tuple(args.feature)
    if args.num_folds is not None:
        replacements["num_folds"] = args.num_folds
    if args.seed is not None:
        replacements["seed"] = args.seed
    if replacements:
        base_config = replace(base_config, **replacements)

    tasks = load_tasks(base_config)
    if not tasks:
        raise SystemExit("No usable clinical tasks were found.")
    print(f"[classical] config: {base_config.config_path}")
    for task in tasks:
        print(
            f"[classical] {task.dataset}/{task.feature}: "
            f"{len(task.bags)} patients, classes={list(task.class_names)}"
        )
    if args.dry_run:
        print(f"[classical] models: {', '.join(args.models)}")
        print(f"[classical] pooling: {', '.join(args.pooling)}")
        print(
            f"[classical] representations: {', '.join(args.representations)}"
        )
        return

    class_weight = None if args.class_weight == "none" else "balanced"
    single_cell_panel = args.single_cell_panel
    if single_cell_panel is None:
        for source in args.single_cell_source:
            candidate = (
                source / "panel.csv"
                if source.is_dir()
                else source.parent / "panel.csv"
            )
            if candidate.is_file():
                single_cell_panel = candidate
                break
    single_cell_image_map = args.single_cell_image_map
    if single_cell_image_map is None and args.cell_mask_map:
        single_cell_image_map = args.cell_mask_map[0]
    experiment_name = args.experiment_name
    if experiment_name is None:
        config_name = base_config.config_path.stem
        if config_name.startswith("clinical_benchmark_"):
            config_name = config_name.removeprefix("clinical_benchmark_")
        experiment_name = f"{config_name}_classical"
    config = ClassicalBenchmarkConfig(
        output_dir=args.output_dir,
        models=tuple(args.models),
        experiment_name=experiment_name,
        pooling_sets=tuple(args.pooling),
        representations=tuple(args.representations),
        cell_feature_files=tuple(args.cell_features),
        cell_mask_dirs=tuple(args.cell_mask_dir),
        cell_mask_maps=tuple(args.cell_mask_map),
        cell_min_area=args.cell_min_area,
        single_cell_sources=tuple(args.single_cell_source),
        single_cell_panel=single_cell_panel,
        single_cell_image_map=single_cell_image_map,
        single_cell_intensity_prefix=args.single_cell_intensity_prefix,
        num_folds=base_config.num_folds,
        seed=base_config.seed,
        tune=args.tune,
        inner_folds=args.inner_folds,
        n_jobs=args.n_jobs,
        class_weight=class_weight,
        feature_cache_dir=args.feature_cache_dir,
        use_handcrafted_cache=args.cache,
        cache_only=args.require_feature_cache,
        require_complete_cache=(
            args.require_feature_cache
            and not args.allow_partial_source_coverage
        ),
        allow_partial_source_coverage=args.allow_partial_source_coverage,
        build_experiment_registry=args.build_experiment_registry,
    )
    if args.prepare_features_only:
        prepare_feature_cache(base_config, tasks, config)
        print(f"[prepare-features] cache: {_feature_cache_hint(config)}")
        return
    run_classical_benchmark(base_config, tasks, config)
    print(f"[classical] results: {config.output_dir}")


def _feature_cache_hint(config: ClassicalBenchmarkConfig) -> Path:
    value = config.feature_cache_dir or (config.output_dir / "cache")
    return value.expanduser().resolve()


if __name__ == "__main__":
    main()
