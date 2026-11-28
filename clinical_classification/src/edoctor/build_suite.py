"""Prepare profile tables, schemas, and manifest for the EDoctor experiment suite."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from ruamel.yaml import YAML

from clinical_benchmark.config import BenchmarkConfig


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().casefold()).strip("_")


def _grade_binary(value: str) -> str | None:
    normalized = str(value).replace(".0", "")
    if normalized in {"1", "2"}:
        return "low_or_intermediate"
    if normalized == "3":
        return "high"
    return None


def _grade_three(value: str) -> str | None:
    normalized = str(value).replace(".0", "")
    if normalized in {"1", "2", "3"}:
        return f"grade_{normalized}"
    return None


def _load_profiles(config: BenchmarkConfig) -> pd.DataFrame:
    features = {"Grade", "PAM50", "DX.name"}
    usecols = ["dataset", "feature", "feature_value", "patient", "img_path"]
    values: dict[tuple[str, str], dict[str, object]] = {}
    for path, split in ((config.train_meta, "train"), (config.test_meta, "test")):
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
            chunk = chunk[
                chunk["dataset"].astype(str).isin({"danenberg", "cords"})
                & chunk["feature"].astype(str).isin(features)
            ]
            for row in chunk.itertuples(index=False):
                patient = str(row.patient)
                if not patient or patient.casefold() == "nan":
                    patient = str(row.img_path)
                key = (str(row.dataset), patient)
                record = values.setdefault(key, {"_splits": set()})
                record["_splits"].add(split)
                feature = str(row.feature)
                if feature not in record:
                    record[feature] = str(row.feature_value)

    rows = []
    pam50_map = {
        "Luminal A": "breast_luminal_a",
        "Luminal B": "breast_luminal_b",
        "Basal": "breast_basal",
        "HER2": "breast_her2",
        "Normal-like": "breast_normal_like",
    }
    cords_map = {
        "Adenocarcinoma": "lung_adenocarcinoma",
        "Squamous cell carcinoma": "lung_squamous",
    }
    for (dataset, patient), labels in values.items():
        grade_value = labels.get("Grade")
        grade = None if grade_value is None else str(grade_value)
        if not grade:
            continue
        if dataset == "danenberg":
            subtype = pam50_map.get(labels.get("PAM50", ""))
            tissue = "breast"
            patient_id = patient
        elif dataset == "cords":
            subtype = cords_map.get(labels.get("DX.name", ""))
            tissue = "lung"
            patient_id = patient
        else:
            continue
        if not subtype:
            continue
        binary = _grade_binary(grade)
        three = _grade_three(grade)
        if binary is None or three is None:
            continue
        rows.append(
            {
                "sample_id": f"{dataset}:patient:{patient}",
                "dataset": dataset,
                "split": (
                    "both"
                    if labels["_splits"] == {"train", "test"}
                    else next(iter(labels["_splits"]))
                ),
                "img_path": patient,
                "patient_id": patient_id,
                "tissue_type": tissue,
                "disease_type": subtype,
                "grade_binary": binary,
                "grade": three,
            }
        )
    return pd.DataFrame(rows)


def _write_schema(
    path: Path,
    *,
    scope: str,
    grade_column: str,
    grade_classes: list[str],
    conditional: bool,
) -> str:
    yaml = YAML()
    if scope == "flat":
        features = {
            grade_column: {
                "classes": grade_classes,
            }
        }
    elif scope == "danenberg":
        features = {
            "disease_type": {
                "classes": [
                    "breast_luminal_a",
                    "breast_luminal_b",
                    "breast_basal",
                    "breast_her2",
                    "breast_normal_like",
                ]
            },
            grade_column: {
                "parents": ["disease_type"],
                "conditional_head": conditional,
                "classes": grade_classes,
            },
        }
    elif scope == "cords":
        features = {
            "disease_type": {
                "classes": ["lung_adenocarcinoma", "lung_squamous"],
            },
            grade_column: {
                "parents": ["disease_type"],
                "conditional_head": conditional,
                "classes": grade_classes,
            },
        }
    elif scope == "cross":
        features = {
            "tissue_type": {"classes": ["breast", "lung"]},
            "disease_type": {
                "parents": ["tissue_type"],
                "classes": [
                    "breast_luminal_a",
                    "breast_luminal_b",
                    "breast_basal",
                    "breast_her2",
                    "breast_normal_like",
                    "lung_adenocarcinoma",
                    "lung_squamous",
                ],
                "allowed_classes": {
                    "breast": [
                        "breast_luminal_a",
                        "breast_luminal_b",
                        "breast_basal",
                        "breast_her2",
                        "breast_normal_like",
                    ],
                    "lung": ["lung_adenocarcinoma", "lung_squamous"],
                },
            },
            grade_column: {
                "parents": ["tissue_type", "disease_type"],
                "conditional_head": conditional,
                "classes": grade_classes,
            },
        }
    else:
        raise ValueError(f"Unknown schema scope: {scope}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        yaml.dump({"features": features}, handle)
    return next(name for name in features if "grade" in name)


def _experiment(
    name: str,
    datasets: str,
    profile: Path,
    schema: Path,
    primary: str,
    target: str,
    head: str,
    description: str,
) -> dict[str, str]:
    return {
        "experiment": f"603_Conv_{name}",
        "datasets": datasets,
        "profile_table": str(profile),
        "schema": str(schema),
        "primary_feature": primary,
        "target_feature": target,
        "head_label": head,
        "registry_dataset": datasets if "|" not in datasets else "all",
        "description": description,
    }


def build_suite_from_config(
    config: BenchmarkConfig,
    output_dir: Path,
) -> Path:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = _load_profiles(config)
    if profiles.empty:
        raise ValueError("No Danenberg/CORDS diagnostic profiles were constructed.")
    binary = profiles.drop(columns=["grade"]).rename(
        columns={"grade_binary": "grade"}
    )
    binary_path = output_dir / "profiles_binary.csv"
    three_path = output_dir / "profiles_grade3.csv"
    binary.to_csv(binary_path, index=False)
    profiles.drop(columns=["grade_binary"]).to_csv(three_path, index=False)

    schema_dir = output_dir / "schemas"
    binary_classes = ["low_or_intermediate", "high"]
    grade3_classes = ["grade_1", "grade_2", "grade_3"]
    experiments = []

    flat_schema = schema_dir / "flat_binary.yaml"
    _write_schema(
        flat_schema,
        scope="flat",
        grade_column="grade",
        grade_classes=binary_classes,
        conditional=False,
    )
    experiments.append(
        _experiment(
            "edoctor_flat_binary",
            "danenberg|cords",
            binary_path,
            flat_schema,
            "grade",
            "grade",
            "edoctor_flat",
            "Flat binary Grade baseline without hierarchical parent context",
        )
    )
    experiments.extend(
        [
            _experiment(
                "edoctor_danenberg_flat_binary",
                "danenberg",
                binary_path,
                flat_schema,
                "grade",
                "grade",
                "edoctor_flat",
                "Flat binary Grade baseline for Danenberg",
            ),
            _experiment(
                "edoctor_cords_flat_binary",
                "cords",
                binary_path,
                flat_schema,
                "grade",
                "grade",
                "edoctor_flat",
                "Flat binary Grade baseline for CORDS",
            ),
        ]
    )

    for scope, datasets in (
        ("cross", "danenberg|cords"),
        ("danenberg", "danenberg"),
        ("cords", "cords"),
    ):
        for conditional in (False, True):
            mode = "conditional" if conditional else "shared"
            schema = schema_dir / f"{scope}_{mode}_binary.yaml"
            _write_schema(
                schema,
                scope=scope,
                grade_column="grade",
                grade_classes=binary_classes,
                conditional=conditional,
            )
            experiments.append(
                _experiment(
                    f"edoctor_{scope}_{mode}_binary",
                    datasets,
                    binary_path,
                    schema,
                    "grade",
                    "grade",
                    f"edoctor_{mode}",
                    f"{scope} hierarchy with {mode} Grade head, binary Grade",
                )
            )

    flat_grade3_schema = schema_dir / "flat_grade3.yaml"
    _write_schema(
        flat_grade3_schema,
        scope="flat",
        grade_column="grade",
        grade_classes=grade3_classes,
        conditional=False,
    )
    experiments.extend(
        [
            _experiment(
                "edoctor_cross_flat_grade3",
                "danenberg|cords",
                three_path,
                flat_grade3_schema,
                "grade",
                "grade",
                "edoctor_flat",
                "Flat three-class Grade baseline across cohorts",
            ),
            _experiment(
                "edoctor_danenberg_flat_grade3",
                "danenberg",
                three_path,
                flat_grade3_schema,
                "grade",
                "grade",
                "edoctor_flat",
                "Flat three-class Grade baseline for Danenberg",
            ),
            _experiment(
                "edoctor_cords_flat_grade3",
                "cords",
                three_path,
                flat_grade3_schema,
                "grade",
                "grade",
                "edoctor_flat",
                "Flat three-class Grade baseline for CORDS",
            ),
        ]
    )

    for scope, datasets in (
        ("cross", "danenberg|cords"),
        ("danenberg", "danenberg"),
        ("cords", "cords"),
    ):
        for conditional in (False, True):
            mode = "conditional" if conditional else "shared"
            schema = schema_dir / f"{scope}_{mode}_grade3.yaml"
            _write_schema(
                schema,
                scope=scope,
                grade_column="grade",
                grade_classes=grade3_classes,
                conditional=conditional,
            )
            experiments.append(
                _experiment(
                    f"edoctor_{scope}_{mode}_grade3",
                    datasets,
                    three_path,
                    schema,
                    "grade",
                    "grade",
                    f"edoctor_{mode}",
                    f"{scope} hierarchy with {mode} Grade head, three-class Grade",
                )
            )

    manifest = pd.DataFrame(experiments)
    manifest_path = output_dir / "suite_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    yaml = YAML()
    with (output_dir / "suite_metadata.yaml").open("w") as handle:
        yaml.dump(
            {
                "base_config": str(config.config_path.resolve()),
                "profiles": int(len(profiles)),
                "experiments": len(experiments),
                "mode": "frozen",
            },
            handle,
        )
    return manifest_path


def build_suite(config_path: Path, output_dir: Path) -> Path:
    return build_suite_from_config(
        BenchmarkConfig.load(config_path),
        output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = build_suite(args.config, args.output_dir)
    print(manifest)


if __name__ == "__main__":
    main()
