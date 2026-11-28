"""Command-line entry point for EDoctor experiments."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from clinical_benchmark.config import BenchmarkConfig

from .engine import run_edoctor
from .profiles import load_profiles
from .schema import EdoctorSchema


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train hierarchical EDoctor clinical classifiers with frozen "
            "foundation-model embeddings."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode",
        choices=("frozen", "finetune", "both"),
        default="both",
    )
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--schema")
    parser.add_argument("--profile-table")
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--experiment-name")
    parser.add_argument("--head-label")
    parser.add_argument(
        "--head-type",
        choices=("edoctor", "gated_abmil", "gated_abmil_multitask"),
        default="edoctor",
    )
    parser.add_argument(
        "--known-parent",
        action="append",
        default=[],
        help="Schema feature supplied as known context instead of predicted.",
    )
    parser.add_argument(
        "--align-folds-by-dataset",
        action="store_true",
        help="Use the same per-dataset fold assignment in pooled training.",
    )
    parser.add_argument("--target-feature")
    parser.add_argument("--primary-feature")
    parser.add_argument("--registry-dataset")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = BenchmarkConfig.load(args.config)
    if args.dataset:
        config = replace(config, datasets=tuple(args.dataset))

    settings = dict(config.edoctor)
    if not settings and not args.schema:
        raise SystemExit("The benchmark YAML must contain an 'edoctor' section.")
    if args.schema:
        settings["schema"] = args.schema
    if args.profile_table:
        settings["profile_table"] = args.profile_table
    if args.experiment_name:
        settings["experiment_name"] = args.experiment_name
    if args.head_label:
        settings["head"] = args.head_label
    if args.head_type:
        settings["head_type"] = args.head_type
    if args.known_parent:
        settings["known_parents"] = tuple(args.known_parent)
    if args.align_folds_by_dataset:
        settings["align_folds_by_dataset"] = True
    if args.target_feature:
        settings["target_feature"] = args.target_feature
    if args.primary_feature:
        settings["primary_feature"] = args.primary_feature
    if args.registry_dataset:
        settings["registry_dataset"] = args.registry_dataset
    config = replace(config, edoctor=settings)
    if args.output_dir:
        config = replace(config, output_dir=Path(args.output_dir).expanduser().resolve())
    if args.device:
        config = replace(config, device=args.device)

    base = config.config_path.parent
    schema_value = settings.get("schema")
    if not schema_value:
        raise SystemExit("edoctor.schema is required.")
    schema_path = Path(schema_value).expanduser()
    if not schema_path.is_absolute():
        schema_path = (base / schema_path).resolve()
    schema = EdoctorSchema.load(schema_path)
    profiles = load_profiles(config, schema)

    print(f"EDoctor profiles: {len(profiles)}")
    print(f"Feature order: {' -> '.join(schema.order)}")
    counts: dict[str, int] = {}
    for profile in profiles.profiles:
        counts[profile.dataset] = counts.get(profile.dataset, 0) + 1
    print(f"Profiles by dataset: {counts}")
    if args.dry_run:
        print("=== EDOCTOR DRY RUN COMPLETED ===")
        return
    run_edoctor(config, mode=args.mode)


if __name__ == "__main__":
    main()
