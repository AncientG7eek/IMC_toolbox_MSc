"""Train EDoctor on Danenberg/CORDS and evaluate zero-shot on Jackson-Basel."""

from __future__ import annotations

import argparse
import gc
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.engine import resolve_device, set_seed

from .engine import (
    _load_precomputed_profile_embeddings,
    _registry_fold_metrics,
    _train_frozen,
)
from .probabilities import save_probability_archive
from .profiles import EdoctorEmbeddingDataset, load_profiles
from .schema import EdoctorSchema


def _resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    config_candidate = (base / path).resolve()
    if config_candidate.exists():
        return config_candidate
    return (Path.cwd() / path).resolve()


def _model_summary(
    fold_metrics: pd.DataFrame,
    experiment: str,
    target: str,
    variant: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "experiment": experiment,
        "target": target,
        "variant": variant,
        "external_dataset": "jackson-basel",
        "n_training_folds": int(len(fold_metrics)),
    }
    for metric in ("accuracy", "macro_f1", "auc", "average_precision"):
        row[f"mean_{metric}"] = float(fold_metrics[metric].mean())
        row[f"std_{metric}"] = float(fold_metrics[metric].std(ddof=1))
    return row


def _as_bool(value: object) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes"}


def run_experiment(
    config: BenchmarkConfig,
    manifest: pd.DataFrame,
    index: int,
    dry_run: bool = False,
    output_root_override: Path | None = None,
) -> None:
    row = manifest.iloc[index]
    base = config.config_path.parent
    schema_path = _resolve(row["schema"], base)
    external_settings = dict(config.edoctor_zero_shot)
    output_root = (
        output_root_override.expanduser().resolve()
        if output_root_override is not None
        else _resolve(
            external_settings.get(
                "output_dir",
                "clinical_benchmark/results/edoctor_zeroshot",
            ),
            base,
        )
    )
    experiment_dir = output_root / "results" / str(row["experiment"])
    experiment_dir.mkdir(parents=True, exist_ok=True)

    schema = EdoctorSchema.load(schema_path)
    head_type = str(row.get("head_type", "edoctor"))
    known_parents_value = row.get("known_parents", "")
    known_parents = (
        ()
        if pd.isna(known_parents_value) or not str(known_parents_value).strip()
        else tuple(
            value.strip()
            for value in str(known_parents_value).split("|")
            if value.strip()
        )
    )
    training_datasets = tuple(
        value.strip()
        for value in str(row["training_datasets"]).split("|")
        if value.strip()
    )
    align_folds = _as_bool(row.get("align_folds_by_dataset", False))
    common = {
        "schema": str(schema_path),
        "primary_feature": "grade",
        "target_feature": "grade",
        "experiment_name": str(row["experiment"]),
        "head": str(row["head_label"]),
        "head_type": head_type,
        "known_parents": known_parents,
        "align_folds_by_dataset": align_folds,
        "registry_dataset": str(row["external_dataset"]),
    }
    train_config = replace(
        config,
        datasets=training_datasets,
        edoctor={
            **common,
            "profile_table": str(row["train_profile_table"]),
        },
        inner_val_fraction=float(
            external_settings.get("validation_fraction", 0.15)
        ),
    )
    train_profiles = load_profiles(train_config, schema)

    external_config = replace(
        config,
        datasets=(str(row["external_dataset"]),),
        train_meta=Path(str(row["external_train_meta"])),
        test_meta=Path(str(row["external_test_meta"])),
        edoctor={
            **common,
            "profile_table": str(row["external_profile_table"]),
        },
    )
    external_profiles = load_profiles(external_config, schema)
    if dry_run:
        print(f"Experiment: {row['experiment']}")
        print(f"Training profiles: {len(train_profiles)}")
        print(f"External profiles: {len(external_profiles)}")
        print(f"Head type: {head_type}")
        print(f"Known parents: {known_parents}")
        print("=== ZERO-SHOT DRY RUN COMPLETED ===")
        return

    train_embeddings = _load_precomputed_profile_embeddings(
        train_profiles,
        lambda message: None,
    )
    external_embeddings = _load_precomputed_profile_embeddings(
        external_profiles,
        lambda message: None,
    )
    external_dataset = EdoctorEmbeddingDataset(
        external_profiles,
        external_embeddings,
    )
    external_loader = DataLoader(
        external_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=EdoctorEmbeddingDataset.collate,
    )

    device = resolve_device(config.device)
    set_seed(config.seed)
    training_folds, heldout_folds, external_records = _train_frozen(
        train_profiles,
        train_embeddings,
        schema,
        train_config,
        device,
        {
            **external_settings,
            "primary_feature": "grade",
            "target_feature": "grade",
            "head": str(row["head_label"]),
            "head_type": head_type,
            "known_parents": known_parents,
            "align_folds_by_dataset": align_folds,
        },
        external_loader=external_loader,
    )
    if not external_records:
        raise RuntimeError(f"No external predictions for {row['experiment']}.")

    external_folds = _registry_fold_metrics(
        external_records,
        schema,
        target_feature="grade",
        dataset_name=str(row["external_dataset"]),
        head_name=str(row["head_label"]),
        mode="frozen",
    )
    external_folds.to_csv(
        experiment_dir / "external_fold_metrics.csv",
        index=False,
    )
    save_probability_archive(
        external_records,
        schema,
        experiment_dir / "external_probabilities.npz",
    )
    pd.DataFrame(external_records).drop(
        columns=[
            column
            for column in pd.DataFrame(external_records).columns
            if column.startswith("__probabilities_")
        ],
        errors="ignore",
    ).to_csv(experiment_dir / "external_predictions.csv", index=False)
    pd.DataFrame(training_folds).to_csv(
        experiment_dir / "training_folds.csv",
        index=False,
    )
    pd.DataFrame(heldout_folds).to_csv(
        experiment_dir / "heldout_folds.csv",
        index=False,
    )
    summary = _model_summary(
        external_folds,
        str(row["experiment"]),
        str(row["target"]),
        str(row["variant"]),
    )
    pd.DataFrame([summary]).to_csv(
        experiment_dir / "external_model_summary.csv",
        index=False,
    )
    del train_embeddings, external_embeddings
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    config = BenchmarkConfig.load(args.config)
    run_experiment(
        config,
        pd.read_csv(args.manifest),
        args.index,
        dry_run=args.dry_run,
        output_root_override=args.output_root,
    )


if __name__ == "__main__":
    main()
