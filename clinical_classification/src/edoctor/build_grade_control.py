"""Build known-tissue and matched gated-ABMIL Grade control experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ruamel.yaml import YAML

from clinical_benchmark.config import BenchmarkConfig


def build_grade_control_suite(
    config_path: Path,
    *,
    source_suite: Path,
    output_dir: Path,
) -> Path:
    BenchmarkConfig.load(config_path)
    source_suite = source_suite.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    yaml = YAML()
    schema_dir = output_dir / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    for target in ("binary", "grade3"):
        profile_table = source_suite / f"profiles_{target}.csv"
        shared_schema = source_suite / "schemas" / f"cross_shared_{target}.yaml"
        flat_schema = source_suite / "schemas" / f"flat_{target}.yaml"
        for path in (profile_table, shared_schema, flat_schema):
            if not path.is_file():
                raise FileNotFoundError(path)
        shared_data = yaml.load(shared_schema)
        shared_features = shared_data["features"]
        multitask_schema = schema_dir / f"multitask_{target}.yaml"
        with multitask_schema.open("w") as handle:
            yaml.dump(
                {
                    "features": {
                        "tissue_type": {
                            **shared_features["tissue_type"],
                            "loss_weight": 0.0,
                        },
                        "disease_type": shared_features["disease_type"],
                        "grade": {
                            "classes": shared_features["grade"]["classes"],
                        },
                    }
                },
                handle,
            )

        rows.append(
            {
                "experiment": f"603_Conv_edoctor_known_tissue_shared_{target}",
                "datasets": "danenberg|cords",
                "profile_table": str(profile_table),
                "schema": str(shared_schema),
                "primary_feature": "grade",
                "target_feature": "grade",
                "head_label": "edoctor_shared_known_tissue",
                "registry_dataset": "all",
                "head_type": "edoctor",
                "known_parents": "tissue_type",
                "align_folds_by_dataset": "true",
                "description": (
                    f"Shared {target} Grade head with clinically known tissue"
                ),
            }
        )
        for variant, schema in (
            ("flat", flat_schema),
            ("shared", shared_schema),
            (
                "conditional",
                source_suite / "schemas" / f"cross_conditional_{target}.yaml",
            ),
        ):
            rows.append(
                {
                    "experiment": (
                        f"603_Conv_edoctor_aligned_{target}_{variant}"
                    ),
                    "datasets": "danenberg|cords",
                    "profile_table": str(profile_table),
                    "schema": str(schema),
                    "primary_feature": "grade",
                    "target_feature": "grade",
                    "head_label": f"edoctor_{variant}",
                    "registry_dataset": "all",
                    "head_type": "edoctor",
                    "known_parents": "",
                    "align_folds_by_dataset": "true",
                    "description": (
                        f"Pooled {target} {variant} model using the same "
                        "per-dataset folds as tissue-only models"
                    ),
                }
            )
        for scope, datasets, registry_dataset in (
            ("all", "danenberg|cords", "all"),
            ("danenberg", "danenberg", "danenberg"),
            ("cords", "cords", "cords"),
        ):
            align_folds = "true" if scope == "all" else "false"
            rows.append(
                {
                    "experiment": (
                        f"603_Conv_grade_abmil_{target}_{scope}"
                    ),
                    "datasets": datasets,
                    "profile_table": str(profile_table),
                    "schema": str(flat_schema),
                    "primary_feature": "grade",
                    "target_feature": "grade",
                    "head_label": "gated_abmil",
                    "registry_dataset": registry_dataset,
                    "head_type": "gated_abmil",
                    "known_parents": "",
                    "align_folds_by_dataset": align_folds,
                    "description": (
                        f"Paper gated ABMIL {target} Grade on EDoctor "
                        f"{scope} profiles and folds"
                    ),
                }
            )
            rows.append(
                {
                    "experiment": (
                        f"603_Conv_grade_abmil_multitask_{target}_{scope}"
                    ),
                    "datasets": datasets,
                    "profile_table": str(profile_table),
                    "schema": str(multitask_schema),
                    "primary_feature": "grade",
                    "target_feature": "grade",
                    "head_label": "gated_abmil_multitask",
                    "registry_dataset": registry_dataset,
                    "head_type": "gated_abmil_multitask",
                    "known_parents": "tissue_type",
                    "align_folds_by_dataset": align_folds,
                    "description": (
                        f"Gated ABMIL with independent {target} disease and "
                        f"Grade heads on EDoctor {scope} profiles and folds"
                    ),
                }
            )

    manifest = output_dir / "suite_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--source-suite",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_suite"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "clinical_benchmark/results/edoctor_grade_control_aligned"
        ),
    )
    args = parser.parse_args()
    print(
        build_grade_control_suite(
            args.config,
            source_suite=args.source_suite,
            output_dir=args.output_dir,
        )
    )


if __name__ == "__main__":
    main()
