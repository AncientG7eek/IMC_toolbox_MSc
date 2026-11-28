"""Command-line entry point for clinical benchmark experiments."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .config import BenchmarkConfig
from .data import load_tasks
from .engine import run_benchmark, run_both_modes


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare frozen foundation-model embeddings with end-to-end encoder "
            "fine-tuning under a shared clinical classification protocol."
        )
    )
    parser.add_argument("--config", required=True, help="Benchmark YAML config")
    parser.add_argument(
        "--mode",
        choices=("frozen", "finetune", "both"),
        default="frozen",
        help=(
            "frozen uses precomputed paper embeddings; finetune trains on image "
            "crops; both runs the matched pair"
        ),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Restrict to a dataset (repeatable)",
    )
    parser.add_argument(
        "--feature",
        action="append",
        help="Restrict to a clinical feature (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the benchmark tasks without training",
    )
    parser.add_argument("--output-dir", help="Override paths.output_dir")
    parser.add_argument(
        "--head",
        choices=("linear", "gated_abmil", "logistic_regression"),
        help="Override the classification head",
    )
    parser.add_argument("--patient-column")
    parser.add_argument(
        "--require-patient-grouping",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--crop-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument(
        "--enforce-crop-size",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--normalization",
        choices=("none", "cv_train"),
        help="Override crop-embedding normalization",
    )
    parser.add_argument(
        "--frozen-source",
        choices=("precomputed", "live"),
        help=(
            "Frozen mode input: paper precomputed embeddings or embeddings "
            "computed live from the loaded encoder and source images"
        ),
    )
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--freeze-encoder-epochs", type=int)
    parser.add_argument(
        "--precision",
        choices=("auto", "fp16", "bf16", "fp32"),
    )
    parser.add_argument(
        "--encoder-optimizer",
        choices=("adamw", "sgd"),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--comet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Comet ML logging",
    )
    parser.add_argument("--comet-project", help="Override comet.project_name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--num-folds", type=int)
    parser.add_argument(
        "--fold-limit",
        type=int,
        help="Run only the first N folds of the configured split.",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--encoder-batch-size",
        type=int,
        help="Maximum number of crops passed through the encoder at once",
    )
    parser.add_argument(
        "--marker-batch-size",
        type=int,
        help="Maximum marker channels processed by the marker-agnostic encoder",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--inner-val-fraction", type=float)
    parser.add_argument("--max-crops-per-image", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()
    config = BenchmarkConfig.load(args.config)
    if args.dataset:
        config = replace(config, datasets=tuple(args.dataset))
    if args.feature:
        config = replace(config, features=tuple(args.feature))
    replacements = {}
    config_key_aliases = {
        "head": "head_type",
        "epochs": "num_epochs",
    }
    for key in (
        "output_dir",
        "head",
        "patient_column",
        "require_patient_grouping",
        "crop_size",
        "enforce_crop_size",
        "device",
        "normalization",
        "frozen_source",
        "head_lr",
        "encoder_lr",
        "freeze_encoder_epochs",
        "precision",
        "encoder_optimizer",
        "gradient_checkpointing",
        "epochs",
        "patience",
        "num_folds",
        "fold_limit",
        "batch_size",
        "encoder_batch_size",
        "marker_batch_size",
        "seed",
        "num_workers",
        "inner_val_fraction",
        "max_crops_per_image",
    ):
        value = getattr(args, key)
        if value is not None:
            config_key = config_key_aliases.get(key, key)
            if key == "output_dir":
                value = Path(value).expanduser().resolve()
            if key == "crop_size":
                value = tuple(value)
            replacements[config_key] = value
    if replacements:
        config = replace(config, **replacements)
    if args.comet is not None or args.comet_project is not None:
        comet_config = dict(config.comet)
        if args.comet is not None:
            comet_config["enabled"] = args.comet
        if args.comet_project is not None:
            comet_config["project_name"] = args.comet_project
        config = replace(config, comet=comet_config)

    tasks = load_tasks(config)
    if not tasks:
        raise SystemExit(
            "No usable dataset/feature combinations were found after label "
            "filtering. Check the metadata paths, label column, and selected tasks."
        )

    if args.dry_run:
        print("=== DRY RUN ===")
        print(f"Config: {config.config_path}")
        print(f"Frozen source: {config.frozen_source}")

    print("Clinical benchmark tasks:")
    for task in tasks:
        class_counts = {
            name: int((task.labels == index).sum())
            for index, name in enumerate(task.class_names)
        }
        print(
            f"  {task.dataset}/{task.feature}: "
            f"{len(task.bags)} images, classes={class_counts}"
        )

    if args.dry_run:
        print("=== DRY RUN COMPLETED ===")
        return
    if args.mode == "both":
        run_both_modes(config, tasks)
    else:
        run_benchmark(config, tasks, args.mode)
    print(f"Results written to: {config.output_dir}")


if __name__ == "__main__":
    main()
