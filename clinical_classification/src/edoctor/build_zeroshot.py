"""Prepare matched Danenberg/CORDS training and Jackson zero-shot experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ruamel.yaml import YAML

from clinical_benchmark.config import BenchmarkConfig


DISEASE_CLASSES = [
    "HR+HER2-",
    "HR+HER2+",
    "HR-HER2+",
    "HR-HER2-",
    "lung_adenocarcinoma",
    "lung_squamous",
]


def _binary_grade(value: object) -> str | None:
    grade = str(value).replace(".0", "")
    if grade in {"1", "2"}:
        return "low_or_intermediate"
    if grade == "3":
        return "high"
    return None


def _three_grade(value: object) -> str | None:
    grade = str(value).replace(".0", "")
    return f"grade_{grade}" if grade in {"1", "2", "3"} else None


def _breast_group(er: object, her2: object) -> str | None:
    er_value = str(er).strip().casefold()
    her2_value = str(her2).strip().casefold()
    hr_positive = er_value in {"pos", "positive", "true"}
    hr_negative = er_value in {"neg", "negative", "false"}
    her2_positive = her2_value in {"true", "positive", "1"}
    her2_negative = her2_value in {"false", "negative", "0"}
    if not (hr_positive or hr_negative) or not (
        her2_positive or her2_negative
    ):
        return None
    return (
        ("HR+" if hr_positive else "HR-")
        + ("HER2+" if her2_positive else "HER2-")
    )


def _load_train_profiles(
    benchmark: BenchmarkConfig,
) -> pd.DataFrame:
    usecols = ["dataset", "patient", "feature", "feature_value"]
    frame = pd.concat(
        [
            pd.read_csv(benchmark.train_meta, usecols=usecols),
            pd.read_csv(benchmark.test_meta, usecols=usecols),
        ],
        ignore_index=True,
    )
    frame = frame[
        frame["dataset"].astype(str).isin({"danenberg", "cords"})
    ]
    values: dict[tuple[str, str], dict[str, str]] = {}
    for row in frame.itertuples(index=False):
        key = (str(row.dataset), str(row.patient))
        values.setdefault(key, {}).setdefault(str(row.feature), str(row.feature_value))

    rows = []
    for (dataset, patient), labels in values.items():
        grade = labels.get("Grade")
        if grade is None:
            continue
        if dataset == "danenberg":
            disease = _breast_group(
                labels.get("ERStatus"),
                labels.get("ERBB2_pos"),
            )
            tissue = "breast"
        else:
            disease = {
                "Adenocarcinoma": "lung_adenocarcinoma",
                "Squamous cell carcinoma": "lung_squamous",
            }.get(labels.get("DX.name"))
            tissue = "lung"
        if disease is None:
            continue
        rows.append(
            {
                "sample_id": f"{dataset}:patient:{patient}",
                "dataset": dataset,
                "split": "both",
                "img_path": patient,
                "patient_id": patient,
                "tissue_type": tissue,
                "disease_type": disease,
                "grade_binary": _binary_grade(grade),
                "grade": _three_grade(grade),
            }
        )
    return pd.DataFrame(rows)


def _load_external_profiles(paths: list[Path]) -> pd.DataFrame:
    usecols = ["dataset", "patient", "feature", "feature_value"]
    frame = pd.concat(
        [pd.read_csv(path, usecols=usecols) for path in paths],
        ignore_index=True,
    )
    values: dict[tuple[str, str], dict[str, str]] = {}
    for row in frame.itertuples(index=False):
        key = (str(row.dataset), str(row.patient))
        values.setdefault(key, {}).setdefault(str(row.feature), str(row.feature_value))
    rows = []
    for (dataset, patient), labels in values.items():
        grade = labels.get("grade")
        disease = labels.get("clinical_type")
        if disease == "TripleNeg":
            disease = "HR-HER2-"
        if grade is None or disease not in DISEASE_CLASSES:
            continue
        rows.append(
            {
                "sample_id": f"{dataset}:patient:{patient}",
                "dataset": dataset,
                "split": "external",
                "img_path": patient,
                "patient_id": patient,
                "tissue_type": "breast",
                "disease_type": disease,
                "grade_binary": _binary_grade(grade),
                "grade": _three_grade(grade),
            }
        )
    return pd.DataFrame(rows)


def _write_schema(
    path: Path,
    *,
    target: str,
    variant: str,
) -> None:
    grade_classes = (
        ["low_or_intermediate", "high"]
        if target == "binary"
        else ["grade_1", "grade_2", "grade_3"]
    )
    features = {
        "grade": {"classes": grade_classes}
    }
    if variant == "multitask_abmil":
        features = {
            "tissue_type": {
                "classes": ["breast", "lung"],
                "loss_weight": 0.0,
            },
            "disease_type": {
                "parents": ["tissue_type"],
                "classes": DISEASE_CLASSES,
                "allowed_classes": {
                    "breast": DISEASE_CLASSES[:4],
                    "lung": DISEASE_CLASSES[4:],
                },
            },
            "grade": {"classes": grade_classes},
        }
    elif variant != "flat":
        features = {
            "tissue_type": {"classes": ["breast", "lung"]},
            "disease_type": {
                "parents": ["tissue_type"],
                "classes": DISEASE_CLASSES,
                "allowed_classes": {
                    "breast": DISEASE_CLASSES[:4],
                    "lung": DISEASE_CLASSES[4:],
                },
            },
            "grade": {
                "parents": ["tissue_type", "disease_type"],
                "conditional_head": variant == "conditional",
                "classes": grade_classes,
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        YAML().dump({"features": features}, handle)


def build_zero_shot_suite(
    config_path: Path,
    output_dir: Path,
) -> Path:
    output_dir = output_dir.expanduser().resolve()
    benchmark = BenchmarkConfig.load(config_path)
    settings = benchmark.edoctor_zero_shot
    if not settings:
        raise ValueError("Missing edoctor_zero_shot configuration section.")
    output_dir.mkdir(parents=True, exist_ok=True)
    train = _load_train_profiles(benchmark)
    external_paths = [
        Path(settings["external_train_meta"]).expanduser(),
        Path(settings["external_test_meta"]).expanduser(),
    ]
    external = _load_external_profiles(external_paths)
    if train.empty or external.empty:
        raise ValueError("Zero-shot train or external profiles are empty.")

    train_binary = train.drop(columns=["grade"]).rename(
        columns={"grade_binary": "grade"}
    )
    train_grade3 = train.drop(columns=["grade_binary"])
    external_binary = external.drop(columns=["grade"]).rename(
        columns={"grade_binary": "grade"}
    )
    external_grade3 = external.drop(columns=["grade_binary"])
    paths = {
        "train_binary": output_dir / "train_binary.csv",
        "train_grade3": output_dir / "train_grade3.csv",
        "external_binary": output_dir / "external_binary.csv",
        "external_grade3": output_dir / "external_grade3.csv",
    }
    train_binary.to_csv(paths["train_binary"], index=False)
    train_grade3.to_csv(paths["train_grade3"], index=False)
    external_binary.to_csv(paths["external_binary"], index=False)
    external_grade3.to_csv(paths["external_grade3"], index=False)

    experiments = []
    for target in ("binary", "grade3"):
        for training_scope in ("pooled", "danenberg"):
            for variant in (
                "flat",
                "shared",
                "conditional",
                "shared_known_tissue",
                "gated_abmil",
                "gated_abmil_multitask",
            ):
                schema_variant = {
                    "shared_known_tissue": "shared",
                    "gated_abmil": "flat",
                    "gated_abmil_multitask": "multitask_abmil",
                }.get(variant, variant)
                schema = output_dir / "schemas" / f"{target}_{variant}.yaml"
                _write_schema(
                    schema,
                    target=target,
                    variant=schema_variant,
                )
                head_type = {
                    "gated_abmil": "gated_abmil",
                    "gated_abmil_multitask": "gated_abmil_multitask",
                }.get(variant, "edoctor")
                known_parents = (
                    "tissue_type"
                    if variant
                    in {"shared_known_tissue", "gated_abmil_multitask"}
                    else ""
                )
                head_label = {
                    "gated_abmil": "gated_abmil",
                    "gated_abmil_multitask": "gated_abmil_multitask",
                }.get(variant, f"edoctor_{variant}")
                experiment_prefix = (
                    "603_Conv_grade"
                    if variant.startswith("gated_abmil")
                    else "603_Conv_edoctor"
                )
                experiments.append(
                    {
                        "experiment": (
                            f"{experiment_prefix}_zeroshot_"
                            f"{training_scope}_{target}_{variant}"
                        ),
                        "target": target,
                        "training_scope": training_scope,
                        "training_datasets": (
                            "danenberg|cords"
                            if training_scope == "pooled"
                            else "danenberg"
                        ),
                        "align_folds_by_dataset": (
                            training_scope == "pooled"
                        ),
                        "variant": variant,
                        "head_label": head_label,
                        "head_type": head_type,
                        "known_parents": known_parents,
                        "train_profile_table": str(paths[f"train_{target}"]),
                        "external_profile_table": str(
                            paths[f"external_{target}"]
                        ),
                        "schema": str(schema),
                        "external_dataset": str(
                            settings["external_dataset"]
                        ),
                        "external_train_meta": str(external_paths[0]),
                        "external_test_meta": str(external_paths[1]),
                    }
                )
    manifest = output_dir / "suite_manifest.csv"
    pd.DataFrame(experiments).to_csv(manifest, index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(build_zero_shot_suite(args.config, args.output_dir))


if __name__ == "__main__":
    main()
